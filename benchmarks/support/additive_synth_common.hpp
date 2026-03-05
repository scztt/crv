///////////////////////////////////////////////////////
// Shared additive-synth setup for benchmarks AND asm-dump probes.
///////////////////////////////////////////////////////
//
// Defines:
//   - test parameters (count, fundamental, ...)
//   - props (the tag_spec namespace used by partial_graph + inputs)
//   - inputs_t (the properties bundle)
//   - tables (sine lookup tables used by the cv<false> branch)
//   - naive_additive_synth() (the reference scalar implementation)
//   - make_partial_graph() (returns the graph node for one voice's contribution)
//
// Both performance_benchmarks.cpp (Catch2 benchmarks) and the asm-probe
// functions consume this. Keeping it header-only so the asm dump sees the
// inlined definitions.

#pragma once

#include <crv/basic_types.hpp>
#include <crv/compile_time_values.hpp>
#include <crv/graph/digraph.hpp>
#include <crv/graph/graph_processing.hpp>
#include <crv/graph/memory.hpp>
#include <crv/hoist.hpp>
#include <crv/math.hpp>
#include <crv/node_syntax.hpp>
#include <crv/properties.hpp>
#include <crv/simd/all.hpp>
#include <crv/util/property_definitions.hpp>

#include <array>
#include <cstddef>

namespace crv::props
{
constexpr auto count          = tag_spec{ type_code_v<int>, options{ tag_v<struct count_tag> } };
constexpr auto fundamental    = tag_spec{ type_code_v<float>, options{ tag_v<struct fundamental_tag> } };
constexpr auto formant_freq   = tag_spec{ type_code_v<float>, options{ tag_v<struct formant_freq_tag> } };
constexpr auto formant_width  = tag_spec{ type_code_v<float>, options{ tag_v<struct formant_width_tag> } };
constexpr auto formant_amp    = tag_spec{ type_code_v<float>, options{ tag_v<struct formant_amp_tag> } };
constexpr auto formant_detune = tag_spec{ type_code_v<float>, options{ tag_v<struct formant_detune_tag> } };
} // namespace crv::props

namespace additive_synth
{

// Number of samples produced by one benchmark / probe call.
constexpr std::size_t output_samples = 1024;

constexpr int test_count             = 64;
constexpr double test_fundamental    = 40.0;
constexpr double test_formant_freq   = 1200.0;
constexpr double test_formant_width  = 2200.0;
constexpr double test_formant_amp    = 1.0;
constexpr double test_formant_detune = 5.0;

using inputs_t = crv::properties<
    crv::props::count, crv::props::fundamental, crv::props::formant_freq, crv::props::formant_width, crv::props::formant_amp,
    crv::props::formant_detune>;

// Sine lookup tables (used only by the cv<false>/table branch of make_partial_graph).
struct tables
{
    static constexpr std::size_t big_table_size = 44100 * 2;

    static const std::array<double, 512>& sine_table()
    {
        static const std::array<double, 512> t = []()
        {
            std::array<double, 512> result{};
            for (std::size_t i = 0; i < result.size(); ++i)
            {
                result[i] = crv::math::sin<crv::math::sin_algo::poly>((static_cast<double>(i) / 1024.0) * 2.0 * crv::math::pi);
            }
            return result;
        }();
        return t;
    }

    static const std::array<double, big_table_size>& big_table()
    {
        static const std::array<double, big_table_size> t = []()
        {
            std::array<double, big_table_size> result{};
            for (std::size_t i = 0; i < result.size(); ++i)
            {
                result[i] = crv::math::sin<crv::math::sin_algo::poly>((static_cast<double>(i) / 1024.0) * 2.0 * crv::math::pi);
            }
            return result;
        }();
        return t;
    }
};

template <std::size_t block_size>
__attribute__((noinline)) inline void naive_synth_block(
    double* out, std::size_t block_offset, int count, double fundamental, double formant_freq, double formant_width, double formant_amp,
    double formant_detune)
{
    // Per-block voice-constant recompute -- matches the graph's per-outer-
    // block recompute, so per-iteration work and live state are equivalent.
    const double formant_freq_min = formant_freq - (formant_width / 2.0);
    const double formant_freq_max = formant_freq + (formant_width / 2.0);
    const double width            = formant_freq_max - formant_freq_min;
    const double width_sq         = width * width;
    const double coeff_quad       = -4.0 / width_sq;
    const double coeff_linear     = 4.0 * (formant_freq_min + formant_freq_max) / width_sq;
    const double coeff_const      = -4.0 * formant_freq_min * formant_freq_max / width_sq;

    for (std::size_t s = 0; s < block_size; ++s)
    {
        double sample_sum = 0.0;
        const double time = static_cast<double>(block_offset + s) / 44100.0;

        for (int voice = 0; voice < count; ++voice)
        {
            const double freq          = fundamental * (1.0 + voice);
            const double formant_curve = coeff_quad * freq * freq + coeff_linear * freq + coeff_const;
            const double amp           = formant_amp * formant_curve;
            const double detune_amount = formant_detune * formant_curve;
            const double detuned_freq  = freq + detune_amount;
            const double phase         = detuned_freq * time;
            const double sine_value    = crv::math::sin<crv::math::sin_algo::fast>(phase);
            sample_sum += amp * sine_value;
        }

        out[block_offset + s] = sample_sum;
    }
}

template <std::size_t block_size>
inline auto naive_additive_synth_blocked(
    int count, double fundamental, double formant_freq, double formant_width, double formant_amp, double formant_detune)
    -> std::array<double, output_samples>
{
    static_assert(output_samples % block_size == 0, "block_size must evenly divide output_samples");

    std::array<double, output_samples> result{};
    for (std::size_t block = 0; block < output_samples; block += block_size)
    {
        naive_synth_block<block_size>(result.data(), block, count, fundamental, formant_freq, formant_width, formant_amp, formant_detune);
    }
    return result;
}

// Build the per-voice partial graph node. use_sine_approx selects between
// sin-approx (cv<true>, what we benchmark) and table lookup (cv<false>).
//
// `out_axis` controls the layout of the final R×C result block. Either layout
// is consumed correctly by `subgraph_sum` (the row/col fold handles both):
//   axis::col (default) -> samples pack into adjacent SIMD lanes
//                          (works well for voice_block == 1, sample_block > 1)
//   axis::row           -> voices pack into adjacent SIMD lanes
//                          (works well for voice_block > 1)
template <auto use_sine_approx = crv::cv<true>, crv::axis out_axis = crv::axis::col>
inline constexpr auto make_partial_graph()
{
    namespace n = crv::nodes;
    using namespace crv;

    auto fundamental    = n::input<0>();
    auto formant_freq   = n::input<1>();
    auto formant_width  = n::input<2>();
    auto formant_amp    = n::input<3>();
    auto formant_detune = n::input<4>();

    auto cursor     = n::cursor();
    auto rows       = n::property(cursor, props::rows);
    auto cols       = n::property(cursor, props::cols);
    auto row_offset = n::property(cursor, props::row_offset);
    auto col_offset = n::property(cursor, props::col_offset);
    auto row_steps  = n::steps<double, axis::row>(row_offset, n::constant<1>(), rows);
    auto col_steps  = n::steps<double, axis::col>(col_offset, n::constant<1>(), cols);

    auto freqs = fundamental * (n::constant<1>() + row_steps);

    auto formant_freq_min = formant_freq - (formant_width / n::constant<2.0>());
    auto formant_freq_max = formant_freq + (formant_width / n::constant<2.0>());

    auto width         = formant_freq_max - formant_freq_min;
    auto formant_curve = n::polynomial(
        freqs, n::n(cv<-4>) / (width * width), n::n(cv<4>) * (formant_freq_min + formant_freq_max) / (width * width),
        (n::n(cv<-4>) * formant_freq_min) * formant_freq_max / (width * width));
    auto amps          = formant_amp * formant_curve;
    auto detune        = formant_detune * formant_curve;
    auto detuned_freqs = freqs + detune;

    if constexpr (use_sine_approx)
    {
        // Phase formula must match naive's `detuned_freq * (sample_idx / 44100)`
        // -- no implicit pi factor here. (Neither side represents a physical
        // frequency; this is just a deterministic-but-arbitrary sine waveform
        // generator for benchmarking.)
        if constexpr (out_axis == axis::row)
        {
            auto phase = n::broadcast_mul_row(detuned_freqs, col_steps) / n::n(cv<44100.0>);
            auto sig   = n::sin_fast(phase);
            return n::broadcast_mul_row(amps, sig);
        }
        else
        {
            auto phase = n::broadcast_mul(detuned_freqs, col_steps) / n::n(cv<44100.0>);
            auto sig   = n::sin_fast(phase);
            return n::broadcast_mul(amps, sig);
        }
    }
    else
    {
        auto phase     = n::broadcast_mul(detuned_freqs, col_steps + n::n(cv<10000.0>)) / n::n(cv<44100.0>);
        auto int_phase = n::cast<std::size_t>(phase);

        auto sig = make_node(
            [](auto phase_val)
            {
                return simd::for_each(
                    [&](auto index)
                    {
                        return tables::big_table()[index % tables::big_table_size];
                    },
                    unwrap_value(phase_val));
            },
            int_phase);
        (void)amps;
        return sig;
    }
}

} // namespace additive_synth
