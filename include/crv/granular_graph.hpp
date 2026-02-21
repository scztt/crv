#pragma once

// ══════════════════════════════════════════════════════════════════════════════
// Granular Synthesis — Full Graph Definition
//
// This file defines the complete functional graph for granular synthesis.
// The graph is dimensionless: block shape (grains × time) is injected at
// evaluation time via with_options<rows, cols>.
//
// Axis convention: rows = grains, cols = time samples.
//
// Some primitives referenced here are assumed but not yet implemented:
//   - n::read_1d<mode>(memory, positions)       [Phase 3]
//   - n::read_2d<col_mode, row_mode>(...)       [Phase 7]
//   - sparse_vector<T, width>                    [Phase 1]
//   - pan_linear / pan_equal_power               [Phase 2]
//   - subgraph_scatter_sum                       [Phase 6]
//
// Everything else uses existing infrastructure.
// ══════════════════════════════════════════════════════════════════════════════

#include <crv/basic_types.hpp>
#include <crv/compile_time_values.hpp>
#include <crv/graph/digraph.hpp>
#include <crv/graph/memory.hpp>
#include <crv/interpolation.hpp>
#include <crv/node_syntax.hpp>

namespace crv::granular
{

namespace n = nodes;
using namespace digraph;

// ══════════════════════════════════════════════════════════════════════════════
//  Grain parameter tag specs
// ══════════════════════════════════════════════════════════════════════════════
//
// Each grain has its own start_pos, rate, duration, amp, pan.
// These are stored as block_memory<T> with rows=max_grains, cols=1, col_stride=0.
// When subgraph_sum evaluates a batch of M grains, load_simd<M, 1> loads an
// M×1 column vector that broadcasts across time (cols).

namespace grain
{
constexpr auto audio_buf   = tag_spec{ type_code_v<block_memory<float>>, options{ tag_v<struct audio_buf_tag> } };
constexpr auto window_buf  = tag_spec{ type_code_v<block_memory<float>>, options{ tag_v<struct window_buf_tag> } };
constexpr auto start_pos   = tag_spec{ type_code_v<block_memory<float>>, options{ tag_v<struct start_pos_tag> } };
constexpr auto rate        = tag_spec{ type_code_v<block_memory<float>>, options{ tag_v<struct rate_tag> } };
constexpr auto duration    = tag_spec{ type_code_v<block_memory<float>>, options{ tag_v<struct duration_tag> } };
constexpr auto amp         = tag_spec{ type_code_v<block_memory<float>>, options{ tag_v<struct amp_tag> } };
constexpr auto pan         = tag_spec{ type_code_v<block_memory<float>>, options{ tag_v<struct pan_tag> } };
constexpr auto time_offset = tag_spec{ type_code_v<block_memory<float>>, options{ tag_v<struct time_offset_tag> } };
} // namespace grain

// ══════════════════════════════════════════════════════════════════════════════
//  Phase 3 — read_1d: 1D interpolated buffer read (composition of existing nodes)
// ══════════════════════════════════════════════════════════════════════════════
//
// read_1d<mode>(memory, positions) wraps:
//   1. clamp positions to [clamp_before, buf_width - 1 - clamp_after]
//   2. compute_interp_indices_1d → (indices_Nx, fracs_Nx)
//   3. load_n_unclamped at row=0, col=indices_Nx
//   4. interp_fold_1d → result
//
// This is the same pattern as create_interp_graph with row_mode=none, row_taps=1,
// but parameterized by runtime buffer width via property access.

template <interpolation::interp_mode mode = interpolation::interp_mode::linear, typename T = float>
constexpr auto read_1d(auto memory, auto positions)
{
    constexpr auto buf_cols = n::cast<T>(n::property(memory, props::cols));

    // Clamp to valid range for this interpolation mode
    constexpr T clamp_lo        = T(interpolation::clamp_before_v<mode>);
    constexpr T clamp_hi_offset = T(1 + interpolation::clamp_after_v<mode>);
    constexpr auto clamped      = n::clamp(positions, n::constant<clamp_lo>(), buf_cols - n::constant<clamp_hi_offset>());

    // Compute tap indices and fractional weights
    constexpr auto decomp             = n::compute_interp_indices_1d(clamped, cv<mode>);
    const auto [indices_Nx, fracs_Nx] = n::decompose(decomp, cv<2>);

    // Load from row 0 at computed column indices
    constexpr auto row_zero  = n::constant<size_t(0)>();
    constexpr auto values_Nx = n::load_n_unclamped(memory, row_zero, indices_Nx);

    // Fused Horner fold → single-row result
    return n::interp_fold_1d(values_Nx, fracs_Nx, cv<mode>);
}

// ══════════════════════════════════════════════════════════════════════════════
//  Phase 4 — Single grain graph (mono output)
// ══════════════════════════════════════════════════════════════════════════════
//
// One grain: reads audio at fractional positions, applies window envelope,
// masks by alive status, scales by amplitude.
//
// Inputs (per-grain, broadcast from M×1 → M×N):
//   grain::audio_buf     — block_memory<float> for the audio source
//   grain::window_buf    — block_memory<float> for the window shape
//   grain::start_pos     — float, start position in samples
//   grain::rate          — float, playback rate (1.0 = normal, 0.5 = half-speed)
//   grain::duration      — float, grain duration in samples
//   grain::amp           — float, amplitude multiplier
//   grain::time_offset   — float, global time when this grain was triggered (samples)
//
// Output: M×N block of mono audio (rows=grains, cols=time samples)
//
// The cursor's col_offset provides the current block's time position.
// local_time = (global_time - grain_time_offset) where
//   global_time = col_offset + [0, 1, 2, ..., cols-1]
//
// This graph is "dimensionless" — M and N are injected by with_options<M, N>.

template <
    interpolation::interp_mode audio_interp  = interpolation::interp_mode::cubic,
    interpolation::interp_mode window_interp = interpolation::interp_mode::linear, typename T = float>
constexpr auto make_single_grain_graph()
{
    return make_graph(
        []() consteval
        {
            // ── Time computation ──
            // global_time: 1×N ramp of sample indices for this block
            auto cursor      = n::cursor();
            auto col_offset  = n::cast<T>(n::property(cursor, props::col_offset));
            auto cols        = n::property(cursor, props::cols);
            auto global_time = col_offset + n::steps<T, axis::col>(cv<T(0)>, cv<T(1)>, cols);

            // local_time: per-grain elapsed time since trigger (M×N after broadcast)
            // time_offset is M×1, global_time is 1×N → broadcast to M×N
            auto local_time = global_time - n::input(grain::time_offset);

            // ── Audio read ──
            // Position in the source buffer = start_pos + local_time * rate
            auto audio_pos = n::input(grain::start_pos) + local_time * n::input(grain::rate);
            auto audio     = read_1d<audio_interp, T>(n::input(grain::audio_buf), audio_pos);

            // ── Window read ──
            // Phase = local_time / duration → [0, 1] over grain lifetime
            // Scale phase to window buffer length for lookup
            auto window_phase = local_time / n::input(grain::duration);
            auto window_len   = n::cast<T>(n::property(n::input(grain::window_buf), props::cols));
            auto window_pos   = window_phase * window_len;
            auto window       = read_1d<window_interp, T>(n::input(grain::window_buf), window_pos);

            // ── Alive mask ──
            // 1.0 when 0 <= local_time < duration, 0.0 otherwise
            // Masks expired and not-yet-triggered grains
            auto is_alive = n::cast<T>(n::in_range(local_time, cv<T(0)>, n::input(grain::duration)));

            // ── Final mono output ──
            return is_alive * audio * window * n::input(grain::amp);
        });
}

// ══════════════════════════════════════════════════════════════════════════════
//  Phase 5 — Multi-grain mono summation (using existing subgraph_sum)
// ══════════════════════════════════════════════════════════════════════════════
//
// N grain slots evaluated in batches, summed to mono output.
// subgraph_sum handles:
//   - Batch size selection (up to max_rows grains per batch)
//   - Per-batch graph evaluation (rows=batch_size, cols=time)
//   - fold_sum<axis::row> to reduce M×N → 1×N per batch
//   - Accumulate across batches
//
// The grain parameter arrays (start_pos, rate, etc.) are block_memory<float>
// with row dimension = max_grains. subgraph_sum's hoisted_range iterates
// row_offset from 0..active_count, and the graph_visitor loads the appropriate
// slice of parameters via load_simd<batch_rows, 1>.
//
// count = number of active grains (runtime value, up to max_grains).

template <
    u64 max_grains = 64, u64 max_cols = 64, interpolation::interp_mode audio_interp = interpolation::interp_mode::cubic,
    interpolation::interp_mode window_interp = interpolation::interp_mode::linear, typename T = float>
constexpr auto make_mono_granular_graph()
{
    // The inner grain graph: single grain outputs M×N mono audio
    // (M and N determined per-batch by subgraph_sum)
    constexpr auto grain_output = []() consteval
    {
        auto cursor      = n::cursor();
        auto col_offset  = n::cast<T>(n::property(cursor, props::col_offset));
        auto cols        = n::property(cursor, props::cols);
        auto global_time = col_offset + n::steps<T, axis::col>(cv<T(0)>, cv<T(1)>, cols);

        auto local_time = global_time - n::input(grain::time_offset);

        auto audio_pos = n::input(grain::start_pos) + local_time * n::input(grain::rate);
        auto audio     = read_1d<audio_interp, T>(n::input(grain::audio_buf), audio_pos);

        auto window_phase = local_time / n::input(grain::duration);
        auto window_len   = n::cast<T>(n::property(n::input(grain::window_buf), props::cols));
        auto window_pos   = window_phase * window_len;
        auto window       = read_1d<window_interp, T>(n::input(grain::window_buf), window_pos);

        auto is_alive = n::cast<T>(n::in_range(local_time, cv<T(0)>, n::input(grain::duration)));

        return is_alive * audio * window * n::input(grain::amp);
    }();

    // Wrap in subgraph_sum: iterates over active grain count,
    // evaluates grain_output in batches, sums rows → 1×N mono output
    constexpr auto count  = n::input(grain::active_count);
    constexpr auto cursor = n::cursor();
    constexpr auto sum    = n::subgraph_sum<max_grains, max_cols, T>(count, cursor, grain_output)();

    return make_graph(sum);
}

// ══════════════════════════════════════════════════════════════════════════════
//  Phase 6 — Panned multichannel output (subgraph_scatter_sum)
// ══════════════════════════════════════════════════════════════════════════════
//
// This phase replaces fold_sum<axis::row> with sparse scatter-accumulate.
// Each grain outputs {mono_signal, pan_position}. The accumulator applies
// a pan law to convert pan_position → sparse_vector<T, 2> (for linear/
// equal-power panning), then scatter-adds the weighted signal into a
// channels×time output buffer.
//
// The grain graph returns a structured pair via a tuple node.
// The accumulator destructures it.
//
// This requires:
//   - sparse_vector<T, width> type              [Phase 1]
//   - pan_linear / pan_equal_power functions     [Phase 2]
//   - subgraph_scatter_sum (new accumulator)     [Phase 6]
//
// Design sketch (not yet compilable — depends on Phase 1-2 primitives):

/*

// Pan law enumeration — selects weight computation strategy
enum class pan_law { linear, equal_power };

// The grain graph returns both signal and pan position
template <interpolation::interp_mode audio_interp = interpolation::interp_mode::cubic,
          interpolation::interp_mode window_interp = interpolation::interp_mode::linear,
          typename T = float>
constexpr auto make_panned_grain_output()
{
    auto cursor      = n::cursor();
    auto col_offset  = n::cast<T>(n::property(cursor, props::col_offset));
    auto cols        = n::property(cursor, props::cols);
    auto global_time = col_offset + n::steps<T, axis::col>(cv<T(0)>, cv<T(1)>, cols);

    auto local_time = global_time - n::input(grain::time_offset);

    // Audio read
    auto audio_pos = n::input(grain::start_pos) + local_time * n::input(grain::rate);
    auto audio = read_1d<audio_interp, T>(n::input(grain::audio_buf), audio_pos);

    // Window read
    auto window_phase = local_time / n::input(grain::duration);
    auto window_len   = n::cast<T>(n::property(n::input(grain::window_buf), props::cols));
    auto window_pos   = window_phase * window_len;
    auto window = read_1d<window_interp, T>(n::input(grain::window_buf), window_pos);

    // Alive mask
    auto is_alive = n::cast<T>(n::in_range(local_time, cv<T(0)>, n::input(grain::duration)));

    // Mono signal: M×N
    auto signal = is_alive * audio * window * n::input(grain::amp);

    // Pan position: M×1 (constant per grain over time)
    // Loaded from grain::pan which is block_memory with col_stride=0
    auto pan_pos = n::input(grain::pan);

    // Return structured pair — the accumulator destructures this
    return n::as_properties<panned_output>(signal, pan_pos);
}

// Panned output property type
struct panned_output_signal_tag;
struct panned_output_pan_tag;
constexpr auto signal_spec = tag_spec{ type_code_v<void>, options{ tag_v<panned_output_signal_tag> } };
constexpr auto pan_spec    = tag_spec{ type_code_v<void>, options{ tag_v<panned_output_pan_tag> } };
using panned_output = properties<signal_spec, pan_spec>;


// The full panned multi-grain graph
//
// subgraph_scatter_sum replaces subgraph_sum's fold_sum<row> with:
//   for each grain g in batch:
//     sv = pan_law(pan_pos.row(g), num_channels)   → sparse_vector<T, 2>
//     accumulator[sv.offset]     += sv.values[0] * signal.row(g)
//     accumulator[sv.offset + 1] += sv.values[1] * signal.row(g)
//
// Output shape: channels × time (e.g. 2×64 for stereo at 64 samples/block)

template <u64 max_grains = 64, u64 max_cols = 64, size_t num_channels = 2,
          pan_law law = pan_law::equal_power,
          interpolation::interp_mode audio_interp = interpolation::interp_mode::cubic,
          interpolation::interp_mode window_interp = interpolation::interp_mode::linear,
          typename T = float>
constexpr auto make_panned_granular_graph()
{
    constexpr auto grain_output = make_panned_grain_output<audio_interp, window_interp, T>();

    constexpr auto count  = n::input(grain::active_count);
    constexpr auto cursor = n::cursor();

    // subgraph_scatter_sum<max_grains, max_cols, num_channels, law, T>
    //   (count, cursor, grain_output)
    //
    // For each batch of grains:
    //   1. Evaluate grain_output → {signal: M×N, pan_pos: M×1}
    //   2. For each grain row g:
    //        sv = compute_pan_weights<law>(pan_pos[g], num_channels)
    //        → sparse_vector<T, 2> with {offset, {w0, w1}}
    //   3. scatter_add:
    //        output[offset,     col] += w0 * signal[g, col]  for all cols
    //        output[offset + 1, col] += w1 * signal[g, col]  for all cols
    //
    // Result: block<T, num_channels, cols>

    constexpr auto sum = n::subgraph_scatter_sum<max_grains, max_cols, num_channels, law, T>(
        count, cursor, grain_output)();

    return make_graph(sum);
}

*/

// ══════════════════════════════════════════════════════════════════════════════
//  Convenience aliases
// ══════════════════════════════════════════════════════════════════════════════

// Mono output, cubic audio interpolation, linear window interpolation
template <typename T = float>
constexpr auto single_grain_graph = make_single_grain_graph<interpolation::interp_mode::cubic, interpolation::interp_mode::linear, T>();

// For the future: aliases for different configurations
// template <typename T = float>
// constexpr auto single_grain_linear = make_single_grain_graph<
//     interpolation::interp_mode::linear,
//     interpolation::interp_mode::linear, T>();
//
// template <typename T = float>
// constexpr auto single_grain_nearest = make_single_grain_graph<
//     interpolation::interp_mode::none,
//     interpolation::interp_mode::none, T>();

// ══════════════════════════════════════════════════════════════════════════════
//  Evaluation helper — run the grain graph for a block of samples
// ══════════════════════════════════════════════════════════════════════════════
//
// Usage:
//   auto inputs = grain_inputs_t::make(audio_mem, window_mem, ...);
//   auto result = evaluate_grain_block<1, 64>(inputs, single_grain_graph<float>, 0, col_offset);
//   // result: block<float, 1, 64> (single grain) or block<float, M, 64> (M grains)

template <size_t rows, size_t cols, typename inputs_t, typename graph_t>
auto evaluate_grain_block(inputs_t const& inputs, graph_t const& graph, size_t row_offset, size_t col_offset)
{
    auto visitor = graph_visitor<rows, cols, inputs_t const&>{ inputs, row_offset, col_offset };
    return visit_fold(visitor, with_options<cv<rows>, cv<cols>>(graph));
}

} // namespace crv::granular
