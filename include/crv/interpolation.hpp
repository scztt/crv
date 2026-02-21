#pragma once

#include <crv/basic_types.hpp>
#include <crv/compile_time_values.hpp>
#include <crv/graph/graph_processing.hpp>
#include <crv/math.hpp>
#include <crv/simd/all.hpp>
#include <crv/util/apply.hpp>
#include <crv/util/iterate.hpp>
#include <crv/util/property_definitions.hpp>

namespace crv::interpolation
{

// Interpolation methods
enum class method
{
    nearest,
    linear,
    cubic
};

// Helper to compute cubic interpolation coefficient
constexpr auto cubic_weight(auto t, auto a, auto b, auto c, auto d)
{
    // Catmull-Rom cubic interpolation
    // P(t) = 0.5 * (2*b + (-a + c)*t + (2*a - 5*b + 4*c - d)*t^2 + (-a + 3*b - 3*c + d)*t^3)
    auto t2 = t * t;
    auto t3 = t2 * t;

    return 0.5 * (2 * b + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t2 + (-a + 3 * b - 3 * c + d) * t3);
}

// Single-direction linear interpolation
template <axis dir, size_t columns>
constexpr auto linear_1d = [](const auto& memory, auto row_offset, auto column_offsets)
{
    using value_t  = std::decay_t<decltype(memory[0, 0])>;
    using vector_t = simd::vector<value_t, columns>;

    auto col_starts = apply::vector_cast<i64>(column_offsets);
    auto col_ends   = col_starts + cv<1>;
    auto fractions  = column_offsets - apply::vector_cast<double>(col_starts);

    auto v0_scale = (cv<1.0> - fractions);
    auto v0s      = iterated<columns>(
        [&]<size_t... Is>()
        {
            return vector_t{ apply::at(v0_scale, Is) * memory[row_offset, apply::at(col_starts, Is)]... };
        })();

    constexpr auto zero = simd::vector_filled<columns>(0.0);
    if (apply::vector_equals(fractions, zero))
    {
        return v0s;
    }

    auto v1_scale = fractions;
    auto v1s      = iterated<columns>(
        [&]<size_t... Is>()
        {
            return vector_t{ apply::at(v1_scale, Is) * memory[row_offset, apply::at(col_ends, Is)]... };
        })();

    vector_t result = v0s + v1s;
    return result;
};

// Single-direction cubic interpolation
template <axis dir, size_t columns>
constexpr auto cubic_1d = [](const auto& memory, auto row_offset, auto column_offsets)
{
    using value_t  = std::decay_t<decltype(memory[0, 0])>;
    using vector_t = simd::vector<value_t, columns>;

    auto pos_1 = apply::vector_cast<i64>(column_offsets);
    auto pos_0 = pos_1 - cv<1>;
    auto pos_2 = pos_1 + cv<1>;
    auto pos_3 = pos_1 + cv<2>;

    auto fractions = column_offsets - apply::vector_cast<double>(pos_0);

    auto v0 = iterated<columns>(
        [&]<size_t... Is>()
        {
            return vector_t{ memory[row_offset, apply::at(pos_0, Is)]... };
        })();
    auto v1 = iterated<columns>(
        [&]<size_t... Is>()
        {
            return vector_t{ memory[row_offset, apply::at(pos_1, Is)]... };
        })();
    auto v2 = iterated<columns>(
        [&]<size_t... Is>()
        {
            return vector_t{ memory[row_offset, apply::at(pos_2, Is)]... };
        })();
    auto v3 = iterated<columns>(
        [&]<size_t... Is>()
        {
            return vector_t{ memory[row_offset, apply::at(pos_3, Is)]... };
        })();

    // Cubic interpolation using Catmull-Rom
    return cubic_weight(fractions, v0, v1, v2, v3);
};

template <typename T>
constexpr auto sszz = sizeof(std::remove_cvref_t<decltype(unwrap_value(std::declval<T>())[0])>)
                      / sizeof(std::remove_cvref_t<decltype(unwrap_value(std::declval<T>())[0])>);

// Bilinear interpolation - composed from two linear 1D interpolations
template <auto rows, auto cols>
constexpr auto bilinear = [](const auto& memory, auto row_positions, auto col_positions)
{
    using value_t  = std::decay_t<decltype(memory[0, 0])>;
    using vector_t = simd::block<value_t, rows, cols, axis::col>;

    auto row_starts = apply::vector_cast<i64>(row_positions);
    auto row_ends   = row_starts + cv<1>;
    auto row_frac   = row_positions - apply::vector_cast<double>(row_starts);

    // Interpolate in row direction at both columns
    auto row_0_scale = (cv<1.0> - row_frac);
    auto v_at_row_0  = iterated<rows>(
        [&]<size_t... Is>()
        {
            return vector_t{ (
                apply::at(row_0_scale, Is) * linear_1d<axis::col, cols>(memory, apply::at(row_starts, Is), col_positions))... };
        })();

    auto row_1_scale = row_frac;
    auto v_at_row_1  = iterated<rows>(
        [&]<size_t... Is>()
        {
            return vector_t{ (apply::at(row_1_scale, Is) * linear_1d<axis::col, cols>(memory, apply::at(row_ends, Is), col_positions))... };
        })();

    // Final interpolation in column direction
    return v_at_row_0 + v_at_row_1;
};

// Bicubic interpolation - composed from multiple cubic 1D interpolations
template <auto rows, auto cols>
constexpr auto bicubic = [](const auto& memory, auto row_positions, auto col_positions)
{
    using value_t  = std::decay_t<decltype(memory[0, 0])>;
    using vector_t = simd::block<value_t, rows, cols, axis::col>;

    auto pos_1 = apply::vector_cast<i64>(row_positions);
    auto pos_0 = pos_1 - cv<1>;
    auto pos_2 = pos_1 + cv<1>;
    auto pos_3 = pos_1 + cv<2>;

    auto fractions_simd = row_positions - apply::vector_cast<double>(pos_0);
    static_assert(simd::vector_size_v<decltype(fractions_simd)> == 1);
    auto fractions = apply::at(fractions_simd, 0);

    auto v0 = iterated<rows>(
        [&]<size_t... Is>()
        {
            return vector_t{ cubic_1d<axis::col, cols>(memory, apply::at(pos_0, Is), col_positions)... };
        })();
    auto v1 = iterated<rows>(
        [&]<size_t... Is>()
        {
            return vector_t{ cubic_1d<axis::col, cols>(memory, apply::at(pos_1, Is), col_positions)... };
        })();
    auto v2 = iterated<rows>(
        [&]<size_t... Is>()
        {
            return vector_t{ cubic_1d<axis::col, cols>(memory, apply::at(pos_2, Is), col_positions)... };
        })();
    auto v3 = iterated<rows>(
        [&]<size_t... Is>()
        {
            return vector_t{ cubic_1d<axis::col, cols>(memory, apply::at(pos_3, Is), col_positions)... };
        })();

    // Final cubic interpolation in column direction
    return cubic_weight(fractions, v0, v1, v2, v3);
};

// Generic interpolated load that uses bilinear by default
// Could be extended to take interpolation method as template paramter
template <size_t Rows, size_t Cols, method method_v = method::linear>
constexpr auto interpolated_load = [](const auto& memory, auto position)
{
    using value_t = double;
    simd::block<value_t, Rows, Cols, axis::col> result;

    auto row_scale = position.prop(props::rows_f);
    auto col_scale = position.prop(props::cols_f);

    if constexpr (method_v == method::linear)
    {
        // Bilinear interpolation
        auto row_offsets = position[props::row_offset_f] + (row_scale * simd::steps_v<value_t, Rows>);
        auto col_offsets = position[props::col_offset_f] + (col_scale * simd::steps_v<value_t, Cols>);

        auto tapped = bilinear<Rows, Cols>(memory, row_offsets, col_offsets);
        return tapped;
    }
    else if constexpr (method_v == method::cubic)
    {
        auto row_offsets = position[props::row_offset_f] + (row_scale * simd::steps_v<value_t, Rows>);
        auto col_offsets = position[props::col_offset_f] + (col_scale * simd::steps_v<value_t, Cols>);

        auto tapped = bicubic<Rows, Cols>(memory, row_offsets, col_offsets);
        return tapped;
    }
    else
    {

        [&]<size_t... RowIs>(std::index_sequence<RowIs...>)
        {
            (
                [&]<size_t... ColIs>(auto, std::index_sequence<ColIs...>)
                {
                    if constexpr (method_v == method::nearest)
                    {
                        // // Nearest neighbor interpolation
                        // auto element_pos = has_offset_f::make(row_idx * row_scale + position[props::row_offset_f], col_idx * col_scale +
                        // position[props::col_offset_f]); auto r           = math::round(element_pos[props::row_offset_f]); auto c =
                        // math::round(element_pos[props::col_offset_f]); auto max_r       = memory.prop(props::rows) - cv<1>; auto max_c =
                        // memory.prop(props::cols) - cv<1>; auto r_clamped   = math::min(r, max_r); auto c_clamped   = math::min(c, max_c);

                        // auto tapped = memory[r_clamped, c_clamped];

                        // (result.set(row_index, ColIs, tapped[ColIs]), ...);
                    }
                    else // cubic
                    {
                        // Bicubic interpolation
                        // auto row_offset = row_idx * row_scale + position[props::row_offset_f];
                        // auto col_offset = col_idx * col_scale + position[props::col_offset_f];
                        // auto offset     = has_offset_f::make(row_offset, col_offset);

                        // result.set(row_index, col_idx, bicubic(memory, offset));
                    }
                }(cv<RowIs>, std::make_index_sequence<Cols>{}),
                ...);
        }(std::make_index_sequence<Rows>{});

        return result;
    }
};

// Generic interpolation pipeline utilities
// These functions operate directly on simd::blocks

// Create a sequence of values along an axis (like numpy arange)
template <typename T, size_t rows, size_t cols>
__attribute__((always_inline)) constexpr auto steps_col(T start, T step)
{
    auto row = simd::steps_v<T, cols> * step + start;
    return simd::block<T, rows, cols, axis::col>{ row };
}

template <typename T, size_t rows, size_t cols>
__attribute__((always_inline)) constexpr auto steps_row(T start, T step)
{
    auto col = simd::steps_v<T, rows> * step + start;
    return simd::block<T, rows, cols, axis::row>{ col };
}

// Replicate each value to 4 values with offsets (PURE BROADCASTING!)
template <typename T, size_t rows, size_t cols, axis ax>
__attribute__((always_inline, flatten)) constexpr auto replicate_4x_with_offsets(
    const simd::block<T, rows, cols, ax>& input, auto offset0, auto offset1, auto offset2, auto offset3)
{
    // Create a 4×1 offset vector: [offset0, offset1, offset2, offset3]
    simd::block<T, 4, 1, ax> offsets{};
    offsets.set(0, 0, static_cast<T>(offset0));
    offsets.set(1, 0, static_cast<T>(offset1));
    offsets.set(2, 0, static_cast<T>(offset2));
    offsets.set(3, 0, static_cast<T>(offset3));

    // Create a 1×cols "row" for each input row, then broadcast with 4×1 offsets
    simd::block<T, rows * 4, cols, ax> result{};

    for (size_t input_row = 0; input_row < rows; ++input_row)
    {
        // Extract this row as 1×cols
        simd::block<T, 1, cols, ax> row_vec{};
        for (size_t c = 0; c < cols; ++c)
        {
            row_vec.set(0, c, input[input_row, c]);
        }

        // Broadcast add: 1×cols + 4×1 → 4×cols for this group
        auto broadcasted = simd::broadcast_add(row_vec, offsets);

        // Copy into result at the right position
        for (size_t r = 0; r < 4; ++r)
        {
            for (size_t c = 0; c < cols; ++c)
            {
                result.set(input_row * 4 + r, c, broadcasted[r, c]);
            }
        }
    }

    return result;
}

// Replicate each value to 4 identical values
template <typename T, size_t rows, size_t cols, axis ax>
constexpr auto replicate_4x(const simd::block<T, rows, cols, ax>& input)
{
    return replicate_4x_with_offsets(input, cv<T(0)>, cv<T(0)>, cv<T(0)>, cv<T(0)>);
}

// Extract every 4th value starting at offset N (OPTIMIZED)
template <size_t offset, typename T, size_t rows, size_t cols, axis ax>
constexpr auto extract_every_4th(const simd::block<T, rows, cols, ax>& input)
{
    static_assert(rows % 4 == 0, "Input rows must be divisible by 4");
    static_assert(offset < 4, "Offset must be less than 4");

    constexpr size_t output_rows = rows / 4;
    simd::block<T, output_rows, cols, ax> result{};

    // Direct vectorized extraction (compiler should optimize this well)
    for (size_t r = 0; r < output_rows; ++r)
    {
        for (size_t c = 0; c < cols; ++c)
        {
            result.set(r, c, input[r * 4 + offset, c]);
        }
    }

    return result;
}

// // Load multiple values based on index blocks
// template <typename T, size_t memory_rows, size_t memory_cols, size_t idx_rows, size_t idx_cols, axis memory_ax, axis idx_ax>
// constexpr auto load_n(const simd::block<T, memory_rows, memory_cols, memory_ax>& memory, const simd::block<int64_t, idx_rows, idx_cols,
// idx_ax>& row_indices, const simd::block<int64_t, idx_rows, idx_cols, idx_ax>& col_indices)
// {
//     auto clamped_rows = math::clamp(row_indices.value, cv<0.0>, row_indices.value);
//     auto clamped_cols = math::clamp(col_indices.value, cv<0.0>, row_indices.value);

//     return iterated_make<simd::block<T, idx_rows, idx_cols, idx_ax>, idx_rows, idx_cols>(
//         [&]<size_t r, size_t c>()
//         {
//             auto row_idx = static_cast<size_t>(row_indices[r, c]);
//             auto col_idx = static_cast<size_t>(col_indices[r, c]);

//             // Clamp to valid bounds
//             row_idx = (row_idx < memory_rows) ? row_idx : memory_rows - 1;
//             col_idx = (col_idx < memory_cols) ? col_idx : memory_cols - 1;

//             return memory[row_idx, col_idx];
//         });
// }

// Function 1: Compute interpolation indices and fractions (OPTIMIZED)
// Input: simd::block<double, rows, cols> of floating point positions
// Output: tuple of 4 simd::blocks for bilinear interpolation
template <size_t rows, size_t cols, axis ax>
__attribute__((always_inline)) constexpr auto compute_interpolation_indices(const auto& row_positions, const auto& col_positions)
{
    using value_t = float;

    // Integer parts (floor) - use vectorized operations instead of iteration
    auto row_base = simd::block_cast<int64_t>(row_positions);
    auto col_base = simd::block_cast<int64_t>(col_positions);

    // Create the 4 corner indices by replicating and offsetting
    // Each position becomes 4 positions arranged as:
    // (r, c), (r, c+1), (r+1, c), (r+1, c+1)
    auto row_indices = replicate_4x_with_offsets(row_base, cv<int64_t(0)>, cv<int64_t(0)>, cv<int64_t(1)>, cv<int64_t(1)>);
    auto col_indices = replicate_4x_with_offsets(col_base, cv<int64_t(0)>, cv<int64_t(1)>, cv<int64_t(0)>, cv<int64_t(1)>);

    static_assert(row_indices.rows == rows * 4, "Row indices must have 4x the number of rows");
    static_assert(col_indices.cols == cols, "Column indices must have 4x the number of rows");

    // Now we can use vectorized subtraction
    auto row_fracs = row_positions - simd::block_cast<value_t>(row_base);
    auto col_fracs = col_positions - simd::block_cast<value_t>(col_base);

    // Replicate fractions to match the 4x expanded size
    auto row_frac_block = replicate_4x(row_fracs);
    auto col_frac_block = replicate_4x(col_fracs);

    return std::make_tuple(row_indices, col_indices, row_frac_block, col_frac_block);
}

// Function 2: Fold interpolated values back to original size
// Input: simd::block<T, rows*4, cols> of loaded values and fraction blocks
// Output: simd::block<T, rows, cols> of interpolated values
template <typename T, size_t rows, size_t cols, axis ax>
__attribute__((always_inline)) constexpr auto bilinear_fold(const auto& values_4x, const auto& row_fracs, auto& col_fracs)
{
    // Values are arranged as groups of 4:
    // [val_00, val_01, val_10, val_11] for each output position

    // Extract the 4 corners for each position
    auto val_00 = extract_every_4th<0>(values_4x);
    auto val_01 = extract_every_4th<1>(values_4x);
    auto val_10 = extract_every_4th<2>(values_4x);
    auto val_11 = extract_every_4th<3>(values_4x);

    // Get unique fractions (every 4th value since they're replicated)
    auto row_frac = extract_every_4th<0>(row_fracs);
    auto col_frac = extract_every_4th<0>(col_fracs);

    // Bilinear interpolation using vectorized operations (MUCH FASTER)
    // Compute (1.0 - fractions) vectorized
    auto inv_row_frac = simd::block<T, rows, cols, ax>{ T(1) } - row_frac;
    auto inv_col_frac = simd::block<T, rows, cols, ax>{ T(1) } - col_frac;

    // Bilinear interpolation formula using vectorized operations
    auto val_0        = val_00 * inv_col_frac + val_01 * col_frac;
    auto val_1        = val_10 * inv_col_frac + val_11 * col_frac;
    auto interpolated = val_0 * inv_row_frac + val_1 * row_frac;

    // Convert to result type if needed
    // if constexpr (std::is_same_v<T, double>) {
    //     return interpolated;
    // } else {
    //     simd::block<T, rows, cols, ax> result{};
    //     for (size_t r = 0; r < rows; ++r) {
    //         for (size_t c = 0; c < cols; ++c) {
    //             result.set(r, c, static_cast<T>(interpolated[r, c]));
    //         }
    //     }
    //     return result;
    // }
    return interpolated;
}

// ══════════════════════════════════════════════════════════════════════════════
// Generalized N-tap interpolation primitives
// ══════════════════════════════════════════════════════════════════════════════

// interp_mode: per-dimension interpolation choice
enum class interp_mode
{
    none, // 1 tap:  no interpolation
    linear, // 2 taps: linear blend
    cubic // 4 taps: Catmull-Rom cubic
};

// Traits for each mode
template <interp_mode mode>
struct interp_traits;

template <>
struct interp_traits<interp_mode::none>
{
    static constexpr size_t tap_count    = 1;
    static constexpr size_t clamp_before = 0;
    static constexpr size_t clamp_after  = 0;

    static constexpr auto index_offsets()
    {
        return simd::steps_v<int64_t, 1>;
    }
};

template <>
struct interp_traits<interp_mode::linear>
{
    static constexpr size_t tap_count    = 2;
    static constexpr size_t clamp_before = 0;
    static constexpr size_t clamp_after  = 1;

    static constexpr auto index_offsets()
    {
        return simd::steps_v<int64_t, 2>;
    }
};

template <>
struct interp_traits<interp_mode::cubic>
{
    static constexpr size_t tap_count    = 4;
    static constexpr size_t clamp_before = 1;
    static constexpr size_t clamp_after  = 2;

    static constexpr auto index_offsets()
    {
        return simd::steps_v<int64_t, 4> - int64_t(1);
    }
};

template <interp_mode mode>
inline constexpr size_t tap_count_v = interp_traits<mode>::tap_count;

template <interp_mode mode>
inline constexpr size_t clamp_before_v = interp_traits<mode>::clamp_before;

template <interp_mode mode>
inline constexpr size_t clamp_after_v = interp_traits<mode>::clamp_after;

// ── Generalized replicate/extract/stack for arbitrary N ──

// Replicate each value to N values with offsets (concatenated: all offset-0 rows, then all offset-1 rows, etc.)
template <size_t N, typename T, size_t rows, size_t cols, axis ax, typename offset_t>
__attribute__((always_inline, flatten)) constexpr auto replicate_Nx_with_offsets(
    const simd::block<T, rows, cols, ax>& input, const simd::vector<offset_t, N>& offsets)
{
    simd::block<T, rows * N, cols, ax> result{};

    for (size_t i = 0; i < N; ++i)
    {
        for (size_t r = 0; r < rows; ++r)
        {
            for (size_t c = 0; c < cols; ++c)
            {
                result.set(i * rows + r, c, input[r, c] + static_cast<T>(offsets[i]));
            }
        }
    }

    return result;
}

// Replicate block N times (concatenated: N copies of the block)
template <size_t N, typename T, size_t rows, size_t cols, axis ax>
constexpr auto replicate_Nx(const simd::block<T, rows, cols, ax>& input)
{
    simd::block<T, rows * N, cols, ax> result{};

    for (size_t i = 0; i < N; ++i)
    {
        for (size_t r = 0; r < rows; ++r)
        {
            for (size_t c = 0; c < cols; ++c)
            {
                result.set(i * rows + r, c, input[r, c]);
            }
        }
    }

    return result;
}

// Extract the Nth contiguous slice from a concatenated block
// With concatenated layout, slice `offset` starts at row `offset * (rows/N)`
template <size_t N, size_t offset, typename T, size_t rows, size_t cols, axis ax>
constexpr auto extract_every_Nth(const simd::block<T, rows, cols, ax>& input)
{
    static_assert(rows % N == 0, "Input rows must be divisible by N");
    static_assert(offset < N, "Offset must be less than N");

    constexpr size_t output_rows = rows / N;
    return input.template slice<output_rows, cols>(offset * output_rows, 0);
}

// Concatenate N blocks into one block with N× rows (block 0 first, then block 1, etc.)
template <size_t N, typename T, size_t rows, size_t cols, axis ax>
__attribute__((always_inline)) constexpr auto stack_Nx(const std::array<simd::block<T, rows, cols, ax>, N>& blocks)
{
    simd::block<T, rows * N, cols, ax> result{};

    for (size_t i = 0; i < N; ++i)
    {
        for (size_t r = 0; r < rows; ++r)
        {
            for (size_t c = 0; c < cols; ++c)
            {
                result.set(i * rows + r, c, blocks[i][r, c]);
            }
        }
    }

    return result;
}

// ── Unified index computation for any interp_mode ──

template <interp_mode mode, size_t rows, size_t cols, axis ax>
__attribute__((always_inline)) constexpr auto compute_interp_indices_1d(const auto& positions)
{
    constexpr size_t N     = tap_count_v<mode>;
    constexpr auto offsets = interp_traits<mode>::index_offsets();

    auto base = simd::block_cast<int64_t>(positions);

    // Expand base indices to N taps with mode-specific offsets
    auto indices = replicate_Nx_with_offsets<N>(base, offsets);

    // Fraction: pos - floor(pos)
    auto fracs    = positions - simd::block_cast<float>(base);
    auto fracs_Nx = replicate_Nx<N>(fracs);

    return std::make_tuple(indices, fracs_Nx);
}

// ── Fused Horner fold: evaluate interpolation as polynomial in t directly on values ──

// interp_fold_1d: given N loaded tap values (concatenated) and fraction t,
// evaluate the interpolation polynomial in Horner form.
// This avoids materializing separate weight vectors.
template <interp_mode mode, typename T, size_t rows_Nx, size_t cols, axis ax>
__attribute__((always_inline)) constexpr auto interp_fold_1d(
    const simd::block<T, rows_Nx, cols, ax>& values_Nx, const simd::block<T, rows_Nx, cols, ax>& fracs_Nx)
{
    constexpr size_t N    = tap_count_v<mode>;
    constexpr size_t rows = rows_Nx / N;
    static_assert(rows_Nx == rows * N);

    // Extract the base fraction (first slice — all N copies are identical)
    auto t = fracs_Nx.template slice<rows, cols>(0, 0);

    if constexpr (mode == interp_mode::none)
    {
        // Single tap: just return the value
        return values_Nx.template slice<rows, cols>(0, 0);
    }
    else if constexpr (mode == interp_mode::linear)
    {
        // Two taps a,b: result = a + (b - a) * t  (Horner: polynomial(t, b-a, a))
        auto a = values_Nx.template slice<rows, cols>(0, 0);
        auto b = values_Nx.template slice<rows, cols>(rows, 0);
        return a + (b - a) * t;
    }
    else if constexpr (mode == interp_mode::cubic)
    {
        // Four taps a,b,c,d: Catmull-Rom
        // P(t) = 0.5 * (2b + (-a+c)*t + (2a-5b+4c-d)*t² + (-a+3b-3c+d)*t³)
        // Horner: 0.5 * (((-a+3b-3c+d)*t + (2a-5b+4c-d))*t + (-a+c))*t + 2b)
        auto a = values_Nx.template slice<rows, cols>(0, 0);
        auto b = values_Nx.template slice<rows, cols>(rows, 0);
        auto c = values_Nx.template slice<rows, cols>(rows * 2, 0);
        auto d = values_Nx.template slice<rows, cols>(rows * 3, 0);

        // Horner: 0.5 * (((-a+3b-3c+d)*t + (2a-5b+4c-d))*t + (-a+c))*t + 2b)
        auto c3     = b * T(3) - a - c * T(3) + d;
        auto c2     = a + a - b * T(5) + c * T(4) - d;
        auto c1     = c - a;
        auto c0     = b + b;
        auto result = ((c3 * t + c2) * t + c1) * t + c0;
        result      = result * T(0.5);

        return result;
    }
}

} // namespace crv::interpolation