#pragma once

#include <crv/basic_types.hpp>
#include <crv/compile_time_values.hpp>
#include <crv/graph/digraph.hpp>
#include <crv/graph/graph_processing.hpp>
#include <crv/graph/memory.hpp>
#include <crv/interpolation.hpp>
#include <crv/meta_iterator.hpp>
#include <crv/node_syntax.hpp>
#include <crv/string_conversions.hpp>
#include <crv/util/Macros.h>
#include <graph_helpers.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>

namespace crv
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
constexpr auto cursor     = tag_spec{ type_code_v<crv::cursor>, options{ tag_v<struct cursor_tag> } };
}; // namespace inputs

constexpr size_t memory_size            = 64;
constexpr size_t SAMPLE_RATE            = 44100;
constexpr size_t AUDIO_DURATION_SECONDS = 10;
constexpr size_t TOTAL_SAMPLES          = SAMPLE_RATE * AUDIO_DURATION_SECONDS;
constexpr size_t AUDIO_WIDTH            = 512;
constexpr size_t AUDIO_HEIGHT           = (TOTAL_SAMPLES + AUDIO_WIDTH - 1) / AUDIO_WIDTH;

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

// ══════════════════════════════════════════════════════════════════════════════
// Generalized per-dimension interpolation graph builder
// ══════════════════════════════════════════════════════════════════════════════

template <
    typename T = float, size_t simd_cols, interpolation::interp_mode col_mode = interpolation::interp_mode::cubic,
    interpolation::interp_mode row_mode = interpolation::interp_mode::none, size_t buf_height = AUDIO_HEIGHT,
    size_t buf_width = AUDIO_WIDTH>
auto create_interp_graph()
{
    using namespace nodes;

    constexpr size_t col_taps = interpolation::tap_count_v<col_mode>;
    constexpr size_t row_taps = interpolation::tap_count_v<row_mode>;

    constexpr auto cursor = n::input(inputs::cursor);
    constexpr auto scale  = n::input(inputs::scale);
    constexpr auto mem    = n::input(inputs::audio_in_1);

    // ── Column indices + weights ──
    constexpr auto col_positions = n::steps<T, axis::col>(
        n::property(cursor, props::col_offset) * n::property(scale, props::cols_f), n::property(scale, props::cols_f),
        n::property(cursor, props::cols));
    constexpr auto clamped_cols = n::clamp(
        col_positions, cv<T(interpolation::clamp_before_v<col_mode>)>, cv<T(buf_width - 1 - interpolation::clamp_after_v<col_mode>)>);
    constexpr auto col_decomp            = n::compute_interp_indices_1d(clamped_cols, cv<col_mode>);
    const auto [col_idx_Nx, col_frac_Nx] = n::decompose(col_decomp, cv<2>);

    // ── Row indices + fracs ──
    constexpr auto row_positions = n::steps<T, axis::col>(
        n::property(cursor, props::row_offset) * n::property(scale, props::rows_f), cv<0>, n::property(cursor, props::cols));
    constexpr auto clamped_rows = n::clamp(
        row_positions, cv<T(interpolation::clamp_before_v<row_mode>)>, cv<T(buf_height - 1 - interpolation::clamp_after_v<row_mode>)>);
    constexpr auto row_decomp            = n::compute_interp_indices_1d(clamped_rows, cv<row_mode>);
    const auto [row_idx_Mx, row_frac_Mx] = n::decompose(row_decomp, cv<2>);

    // ── For each row tap: load col taps, fused Horner fold along columns ──
    // Then stack row results, fused Horner fold along rows
    if constexpr (row_taps == 1)
    {
        // Single row tap: just load and col-fold, no row interpolation
        constexpr auto row_tap = n::extract_every_Nth(row_idx_Mx, cv<1>, cv<0>);
        constexpr auto row_Nx  = n::replicate_Nx(row_tap, cv<col_taps>);
        constexpr auto values  = n::load_n_unclamped(mem, row_Nx, col_idx_Nx);
        constexpr auto result  = n::interp_fold_1d(values, col_frac_Nx, cv<col_mode>);
        return make_graph(result);
    }
    else if constexpr (row_taps == 2)
    {
        constexpr auto r0_idx = n::replicate_Nx(n::extract_every_Nth(row_idx_Mx, cv<2>, cv<0>), cv<col_taps>);
        constexpr auto r1_idx = n::replicate_Nx(n::extract_every_Nth(row_idx_Mx, cv<2>, cv<1>), cv<col_taps>);

        constexpr auto cr0 = n::interp_fold_1d(n::load_n_unclamped(mem, r0_idx, col_idx_Nx), col_frac_Nx, cv<col_mode>);
        constexpr auto cr1 = n::interp_fold_1d(n::load_n_unclamped(mem, r1_idx, col_idx_Nx), col_frac_Nx, cv<col_mode>);

        constexpr auto stacked = n::stack_Nx(cv<2>, cr0, cr1);
        constexpr auto result  = n::interp_fold_1d(stacked, row_frac_Mx, cv<row_mode>);
        return make_graph(result);
    }
    else if constexpr (row_taps == 4)
    {
        constexpr auto r0_idx = n::replicate_Nx(n::extract_every_Nth(row_idx_Mx, cv<4>, cv<0>), cv<col_taps>);
        constexpr auto r1_idx = n::replicate_Nx(n::extract_every_Nth(row_idx_Mx, cv<4>, cv<1>), cv<col_taps>);
        constexpr auto r2_idx = n::replicate_Nx(n::extract_every_Nth(row_idx_Mx, cv<4>, cv<2>), cv<col_taps>);
        constexpr auto r3_idx = n::replicate_Nx(n::extract_every_Nth(row_idx_Mx, cv<4>, cv<3>), cv<col_taps>);

        constexpr auto cr0 = n::interp_fold_1d(n::load_n_unclamped(mem, r0_idx, col_idx_Nx), col_frac_Nx, cv<col_mode>);
        constexpr auto cr1 = n::interp_fold_1d(n::load_n_unclamped(mem, r1_idx, col_idx_Nx), col_frac_Nx, cv<col_mode>);
        constexpr auto cr2 = n::interp_fold_1d(n::load_n_unclamped(mem, r2_idx, col_idx_Nx), col_frac_Nx, cv<col_mode>);
        constexpr auto cr3 = n::interp_fold_1d(n::load_n_unclamped(mem, r3_idx, col_idx_Nx), col_frac_Nx, cv<col_mode>);

        constexpr auto stacked = n::stack_Nx(cv<4>, cr0, cr1, cr2, cr3);
        constexpr auto result  = n::interp_fold_1d(stacked, row_frac_Mx, cv<row_mode>);
        return make_graph(result);
    }
}

// Convenience aliases
template <typename T = float, size_t simd_cols>
auto create_interp_cubic_1d()
{
    return create_interp_graph<T, simd_cols, interpolation::interp_mode::cubic, interpolation::interp_mode::none, 1, AUDIO_WIDTH>();
}

template <typename T = float, size_t simd_cols>
auto create_interp_bicubic()
{
    return create_interp_graph<
        T, simd_cols, interpolation::interp_mode::cubic, interpolation::interp_mode::cubic, AUDIO_HEIGHT, AUDIO_WIDTH>();
}

template <typename T = float, size_t simd_cols>
auto create_interp_cubic_linear()
{
    return create_interp_graph<
        T, simd_cols, interpolation::interp_mode::cubic, interpolation::interp_mode::linear, AUDIO_HEIGHT, AUDIO_WIDTH>();
}

template <typename T = float, size_t simd_cols>
auto create_interp_bilinear()
{
    return create_interp_graph<
        T, simd_cols, interpolation::interp_mode::linear, interpolation::interp_mode::linear, AUDIO_HEIGHT, AUDIO_WIDTH>();
}

// ── Naive scalar 1D cubic (column-only, single row) ──

__attribute__((always_inline)) inline float naive_cubic_1d_interpolation(const float* audio_data, size_t width, float col_pos)
{
    col_pos = std::max(1.0f, std::min(col_pos, static_cast<float>(width - 3)));

    int col_int    = static_cast<int>(std::floor(col_pos));
    float col_frac = col_pos - static_cast<float>(col_int);

    float a = audio_data[col_int - 1];
    float b = audio_data[col_int];
    float c = audio_data[col_int + 1];
    float d = audio_data[col_int + 2];

    float t  = col_frac;
    float t2 = t * t;
    float t3 = t2 * t;
    return 0.5f * (2.0f * b + (-a + c) * t + (2.0f * a - 5.0f * b + 4.0f * c - d) * t2 + (-a + 3.0f * b - 3.0f * c + d) * t3);
}

__attribute__((always_inline)) inline void naive_cubic_1d_interpolation_throughput(
    std::span<const float> audio_data, std::span<float> audio_data_out, size_t sample_count, float interpolation_factor)
{
    for (size_t i = 0; i < sample_count; ++i)
    {
        float col_pos     = i * interpolation_factor;
        audio_data_out[i] = naive_cubic_1d_interpolation(audio_data.data(), AUDIO_WIDTH, col_pos);
    }
}

// Scalar Catmull-Rom helper for 4 values
__attribute__((always_inline)) inline float catmull_rom(float a, float b, float c, float d, float t)
{
    float t2 = t * t;
    float t3 = t2 * t;
    return 0.5f * (2.0f * b + (-a + c) * t + (2.0f * a - 5.0f * b + 4.0f * c - d) * t2 + (-a + 3.0f * b - 3.0f * c + d) * t3);
}

__attribute__((always_inline)) inline float naive_bicubic_interpolation(
    const float* audio_data, size_t width, size_t height, float row_pos, float col_pos)
{
    // Clamp positions so taps at [-1,0,+1,+2] are in bounds
    row_pos = std::max(1.0f, std::min(row_pos, static_cast<float>(height - 3)));
    col_pos = std::max(1.0f, std::min(col_pos, static_cast<float>(width - 3)));

    int row_int    = static_cast<int>(std::floor(row_pos));
    int col_int    = static_cast<int>(std::floor(col_pos));
    float row_frac = row_pos - static_cast<float>(row_int);
    float col_frac = col_pos - static_cast<float>(col_int);

    // Cubic interpolate 4 rows along columns, then cubic interpolate results along rows
    float row_results[4];
    for (int ri = -1; ri <= 2; ++ri)
    {
        float a             = audio_data[(row_int + ri) * width + (col_int - 1)];
        float b             = audio_data[(row_int + ri) * width + (col_int)];
        float c             = audio_data[(row_int + ri) * width + (col_int + 1)];
        float d             = audio_data[(row_int + ri) * width + (col_int + 2)];
        row_results[ri + 1] = catmull_rom(a, b, c, d, col_frac);
    }

    return catmull_rom(row_results[0], row_results[1], row_results[2], row_results[3], row_frac);
}

__attribute__((always_inline)) inline void naive_bicubic_interpolation_throughput(
    std::span<const float> audio_data, std::span<float> audio_data_out, size_t sample_count, float interpolation_factor)
{
    for (size_t i = 0; i < sample_count; ++i)
    {
        float linear_pos = i * interpolation_factor;
        float row_pos    = std::floor(linear_pos / AUDIO_WIDTH);
        float col_pos    = std::fmod(linear_pos, AUDIO_WIDTH);

        audio_data_out[i] = naive_bicubic_interpolation(audio_data.data(), AUDIO_WIDTH, AUDIO_HEIGHT, row_pos, col_pos);
    }
}

// ── Generalized throughput wrappers for correctness testing ──

template <
    interpolation::interp_mode col_mode, interpolation::interp_mode row_mode, size_t buf_height = AUDIO_HEIGHT,
    size_t buf_width = AUDIO_WIDTH>
__attribute__((always_inline)) inline void gen_interp_throughput(
    std::span<const float> audio_data, std::span<float> audio_data_out, size_t sample_count, float interpolation_factor,
    is_cv<u32> auto simd_rows, is_cv<u32> auto simd_cols)
{
    auto graph = create_interp_graph<float, simd_cols, col_mode, row_mode, buf_height, buf_width>();
    simd_interpolation_throughput_impl(audio_data, audio_data_out, sample_count, interpolation_factor, simd_rows, simd_cols, graph);
}

template <
    interpolation::interp_mode col_mode, interpolation::interp_mode row_mode, size_t buf_height = AUDIO_HEIGHT,
    size_t buf_width = AUDIO_WIDTH>
__attribute__((always_inline)) inline void benchmark_gen_interp_throughput(
    std::span<const float> audio_data, std::span<float> audio_out_data, size_t sample_count, float factor, is_cv<u64> auto simd_cols)
{
    gen_interp_throughput<col_mode, row_mode, buf_height, buf_width>(audio_data, audio_out_data, sample_count, factor, cv<1u>, simd_cols);
}

// ── Naive scalar reference for cubic+linear (cubic cols, linear rows) ──

__attribute__((always_inline)) inline float naive_cubic_linear_interpolation(
    const float* audio_data, size_t width, size_t height, float row_pos, float col_pos)
{
    // Clamp cols for cubic ([-1,0,+1,+2] taps)
    col_pos = std::max(1.0f, std::min(col_pos, static_cast<float>(width - 3)));
    // Clamp rows for linear ([0,+1] taps)
    row_pos = std::max(0.0f, std::min(row_pos, static_cast<float>(height - 2)));

    int row_int    = static_cast<int>(std::floor(row_pos));
    int col_int    = static_cast<int>(std::floor(col_pos));
    float row_frac = row_pos - static_cast<float>(row_int);
    float col_frac = col_pos - static_cast<float>(col_int);

    // Cubic interpolate 2 rows along columns, then linear interpolate along rows
    float row_results[2];
    for (int ri = 0; ri <= 1; ++ri)
    {
        float a         = audio_data[(row_int + ri) * width + (col_int - 1)];
        float b         = audio_data[(row_int + ri) * width + (col_int)];
        float c         = audio_data[(row_int + ri) * width + (col_int + 1)];
        float d         = audio_data[(row_int + ri) * width + (col_int + 2)];
        row_results[ri] = catmull_rom(a, b, c, d, col_frac);
    }

    return row_results[0] * (1.0f - row_frac) + row_results[1] * row_frac;
}

__attribute__((always_inline)) inline void naive_cubic_linear_interpolation_throughput(
    std::span<const float> audio_data, std::span<float> audio_data_out, size_t sample_count, float interpolation_factor)
{
    for (size_t i = 0; i < sample_count; ++i)
    {
        float linear_pos = i * interpolation_factor;
        float row_pos    = std::floor(linear_pos / AUDIO_WIDTH);
        float col_pos    = std::fmod(linear_pos, AUDIO_WIDTH);

        audio_data_out[i] = naive_cubic_linear_interpolation(audio_data.data(), AUDIO_WIDTH, AUDIO_HEIGHT, row_pos, col_pos);
    }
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

} // namespace crv
