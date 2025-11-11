#pragma once

#include <basic_types.hpp>
#include <compile_time_values.hpp>
#include <graph/digraph.hpp>
#include <graph/graph_processing.hpp>
#include <graph/memory.hpp>
#include <graph_helpers.hpp>
#include <interpolation.hpp>
#include <meta_iterator.hpp>
#include <node_syntax.hpp>
#include <overload.hpp>
#include <string_conversions.hpp>
#include <util/Macros.h>
#include <util/transformations.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>

namespace phs
{

namespace n = nodes;

template <typename inputs_t>
auto run_graph(inputs_t const& inputs, auto const& graph, is_cv_any auto rows, is_cv_any auto cols)
{
    auto visitor = graph_visitor<1, 4, inputs_t const&>{ inputs, 0, 0 };
    return visit_fold(visitor, with_options<rows, cols>(graph));
}

namespace inputs
{
constexpr auto audio_in_1 = tag_spec{ type_code_v<block_memory<float>>, options{ tag_v<struct audio_in_1_tag> } };
constexpr auto audio_in_2 = tag_spec{ type_code_v<block_memory<float>>, options{ tag_v<struct audio_in_2_tag> } };
constexpr auto multiplier = tag_spec{ type_code_v<float>, options{ tag_v<struct multiplier_tag> } };
constexpr auto scale      = tag_spec{ type_code_v<has_scale>, options{ tag_v<struct scale_tag> } };
constexpr auto cursor     = tag_spec{ type_code_v<phs::cursor>, options{ tag_v<struct cursor_tag> } };
}; // namespace inputs

constexpr size_t memory_size            = 64;
constexpr size_t SAMPLE_RATE            = 44100;
constexpr size_t AUDIO_DURATION_SECONDS = 10;
constexpr size_t TOTAL_SAMPLES          = SAMPLE_RATE * AUDIO_DURATION_SECONDS;
constexpr size_t AUDIO_WIDTH            = 512;
constexpr size_t AUDIO_HEIGHT           = (TOTAL_SAMPLES + AUDIO_WIDTH - 1) / AUDIO_WIDTH;

template <typename T = float, size_t simd_cols>
auto create_linear_interpolation_graph()
{
    using namespace nodes;

    constexpr auto cursor = n::input(inputs::cursor);
    constexpr auto scale  = n::input(inputs::scale);

    // 1. Compile floating point indices
    constexpr auto row_indices = n::steps<T, axis::col>(
        n::property(cursor, props::row_offset) * n::property(scale, props::rows_f), cv<0>, n::property(cursor, props::cols));
    constexpr auto col_indices = n::steps<T, axis::col>(
        n::property(cursor, props::col_offset) * n::property(scale, props::cols_f), n::property(scale, props::cols_f),
        n::property(cursor, props::cols));

    // 1b. Clamp float positions BEFORE floor — guarantees floor and floor+1 are in bounds
    //     This eliminates per-index clamping in load_n
    constexpr auto clamped_row_indices = n::clamp(row_indices, cv<T(0)>, cv<T(AUDIO_HEIGHT - 2)>);
    constexpr auto clamped_col_indices = n::clamp(col_indices, cv<T(0)>, cv<T(AUDIO_WIDTH - 2)>);

    // 2. Compute integer read positions and fractional amounts (4 corners for bilinear)
    constexpr auto interpolation = n::compute_interpolation_indices(clamped_row_indices, clamped_col_indices);
    const auto [corrected_row_idx_block, corrected_col_idx_block, corrected_row_frac_block, corrected_col_frac_block] =
        n::decompose<4>(interpolation);

    // 3. Load values for all read positions (unclamped — positions already guaranteed valid)
    constexpr auto values = n::load_n_unclamped(n::input(inputs::audio_in_1), corrected_row_idx_block, corrected_col_idx_block);

    // 4. Apply fractional amounts
    constexpr auto result = n::bilinear_fold<1, simd_cols>(values, corrected_row_frac_block, corrected_col_frac_block);

    return make_graph(result);
}

// Backwards compat alias
template <typename T = float, size_t simd_cols>
auto create_interpolation_graph()
{
    return create_linear_interpolation_graph<T, simd_cols>();
}

template <typename T = float, size_t simd_cols>
auto create_cubic_interpolation_graph()
{
    using namespace nodes;

    constexpr auto cursor = n::input(inputs::cursor);
    constexpr auto scale  = n::input(inputs::scale);

    // 1. Compute floating point column indices (same as linear)
    constexpr auto row_indices = n::steps<T, axis::col>(
        n::property(cursor, props::row_offset) * n::property(scale, props::rows_f), cv<0>, n::property(cursor, props::cols));
    constexpr auto col_indices = n::steps<T, axis::col>(
        n::property(cursor, props::col_offset) * n::property(scale, props::cols_f), n::property(scale, props::cols_f),
        n::property(cursor, props::cols));

    // 1b. Clamp float positions BEFORE floor — guarantees taps at [-1,0,+1,+2] are in bounds
    constexpr auto clamped_col_indices = n::clamp(col_indices, cv<T(1)>, cv<T(AUDIO_WIDTH - 3)>);

    // 2. Compute cubic indices: 4 taps per position at offsets [-1, 0, +1, +2]
    constexpr auto cubic_indices = n::compute_cubic_indices_1d(clamped_col_indices);
    const auto [col_idx_4x, col_frac_4x] = n::decompose<2>(cubic_indices);

    // Row indices: replicate 4x with zero offsets (all rows are same for 1D)
    constexpr auto row_base    = n::cast<int64_t>(row_indices);
    constexpr auto row_idx_4x  = n::replicate_4x(row_base);

    // 3. Load values at all 4 tap positions (unclamped — positions already guaranteed valid)
    constexpr auto values = n::load_n_unclamped(n::input(inputs::audio_in_1), row_idx_4x, col_idx_4x);

    // 4. Apply Catmull-Rom cubic interpolation
    constexpr auto result = n::cubic_fold_1d<1, simd_cols>(values, col_frac_4x);

    return make_graph(result);
}

__attribute__((always_inline)) inline float naive_bilinear_interpolation(
    const float* audio_data, size_t width, size_t height, float row_pos, float col_pos)
{
    // Clamp positions to valid range
    row_pos = std::max(0.0f, std::min(row_pos, static_cast<float>(height - 2)));
    col_pos = std::max(0.0f, std::min(col_pos, static_cast<float>(width - 2)));

    // Get integer and fractional parts
    int row_int    = static_cast<int>(std::floor(row_pos));
    int col_int    = static_cast<int>(std::floor(col_pos));
    float row_frac = row_pos - row_int;
    float col_frac = col_pos - col_int;

    // Get the 4 corner values
    float v00 = audio_data[row_int * width + col_int];
    float v01 = audio_data[row_int * width + col_int + 1];
    float v10 = audio_data[(row_int + 1) * width + col_int];
    float v11 = audio_data[(row_int + 1) * width + col_int + 1];

    // Bilinear interpolation
    float val_0  = v00 * (1.0f - col_frac) + v01 * col_frac;
    float val_1  = v10 * (1.0f - col_frac) + v11 * col_frac;
    float result = val_0 * (1.0f - row_frac) + val_1 * row_frac;

    return result;
}

__attribute__((always_inline)) inline void naive_interpolation_throughput(
    std::span<const float> audio_data, std::span<float> audio_data_out, size_t sample_count, float interpolation_factor)
{
    for (size_t i = 0; i < sample_count; ++i)
    {
        // Convert linear sample index to 2D position with interpolation factor
        float linear_pos = i * interpolation_factor;
        float row_pos    = std::floor(linear_pos / AUDIO_WIDTH);
        float col_pos    = std::fmod(linear_pos, AUDIO_WIDTH);

        float sample      = naive_bilinear_interpolation(audio_data.data(), AUDIO_WIDTH, AUDIO_HEIGHT, row_pos, col_pos);
        audio_data_out[i] = sample;
    }
}

// Core throughput loop — graph must be created by the caller, outside the timed path
template <typename GraphT>
__attribute__((always_inline)) inline void simd_interpolation_throughput_impl(
    std::span<const float> audio_data, std::span<float> audio_data_out, size_t sample_count, float interpolation_factor,
    is_cv<u32> auto simd_rows, is_cv<u32> auto simd_cols, GraphT const& graph)
{
    const auto memory = block_memory<float>::make(audio_data.data(), cv<0>, cv<AUDIO_HEIGHT>, cv<AUDIO_WIDTH>, cv<AUDIO_WIDTH>, cv<1>);

    size_t processed = 0;
    while (processed < sample_count)
    {
        float row_offset = cv<0>;
        float col_offset = processed;

        using inputs_t    = properties<inputs::cursor, inputs::audio_in_1, inputs::scale>;
        auto graph_inputs = inputs_t::make(
            cursor::make(simd_rows, simd_cols, row_offset, col_offset), memory,
            has_scale::make(interpolation_factor, interpolation_factor));

        auto block_result = run_graph(graph_inputs, graph, simd_rows, simd_cols);

        for (size_t i = 0; i < simd_cols; ++i)
        {
            audio_data_out[processed + i] += block_result[0, i];
        }

        processed += simd_cols;
    }
}

// Convenience wrappers that create the graph — for use in tests/correctness code (not benchmarks)
__attribute__((always_inline)) inline void simd_interpolation_throughput(
    std::span<const float> audio_data, std::span<float> audio_data_out, size_t sample_count, float interpolation_factor,
    is_cv<u32> auto simd_rows, is_cv<u32> auto simd_cols)
{
    auto graph = create_interpolation_graph<float, simd_cols>();
    simd_interpolation_throughput_impl(audio_data, audio_data_out, sample_count, interpolation_factor, simd_rows, simd_cols, graph);
}

__attribute__((always_inline)) inline void benchmark_simd_throughput(
    std::span<const float> audio_data, std::span<float> audio_out_data, size_t sample_count, float factor, is_cv<u64> auto simd_cols)
{
    simd_interpolation_throughput(audio_data, audio_out_data, sample_count, factor, cv<1u>, simd_cols);
}

__attribute__((always_inline)) inline void simd_cubic_interpolation_throughput(
    std::span<const float> audio_data, std::span<float> audio_data_out, size_t sample_count, float interpolation_factor,
    is_cv<u32> auto simd_rows, is_cv<u32> auto simd_cols)
{
    auto graph = create_cubic_interpolation_graph<float, simd_cols>();
    simd_interpolation_throughput_impl(audio_data, audio_data_out, sample_count, interpolation_factor, simd_rows, simd_cols, graph);
}

__attribute__((always_inline)) inline void benchmark_simd_cubic_throughput(
    std::span<const float> audio_data, std::span<float> audio_out_data, size_t sample_count, float factor, is_cv<u64> auto simd_cols)
{
    simd_cubic_interpolation_throughput(audio_data, audio_out_data, sample_count, factor, cv<1u>, simd_cols);
}

inline std::unique_ptr<float[]> create_test_audio_data()
{
    auto audio_data = std::make_unique<float[]>(AUDIO_HEIGHT * AUDIO_WIDTH);

    uint32_t seed = 42;
    for (size_t i = 0; i < AUDIO_HEIGHT * AUDIO_WIDTH; ++i)
    {
        seed          = seed * 1103515245 + 12345;
        audio_data[i] = static_cast<float>(seed) / static_cast<float>(UINT32_MAX) * 2.0f - 1.0f;
    }

    return audio_data;
}

} // namespace phs
