#pragma once

#include "util/apply_values.hpp"
#include <basic_types.hpp>
#include <numerics.hpp>
#include <simd/block.hpp>
#include <simd/vector_functions.hpp>

// ==============================================================================
//                           SIMD BLOCK FUNCTIONS
// ==============================================================================

namespace simd
{

namespace detail
{
// ==============================================================================
//                           BLOCK CONCATENATION OPERATIONS
// ==============================================================================

// Horizontal concatenation
template <typename T, size_t rows, size_t cols1, size_t cols2, axis in_axis>
inline auto hcat(const block<T, rows, cols1, in_axis>& left, const block<T, rows, cols2, in_axis>& right)
{
    vector<T, rows*(cols1 + cols2)> result;

    if constexpr (in_axis == axis::row)
    {
        for (size_t r = 0; r < rows; ++r)
        {
            for (size_t c = 0; c < cols1; ++c)
            {
                result[r * (cols1 + cols2) + c] = left.at(r, c);
            }
            for (size_t c = 0; c < cols2; ++c)
            {
                result[r * (cols1 + cols2) + cols1 + c] = right.at(r, c);
            }
        }
    }
    else
    {
        auto left_row  = block<T, rows, cols1, axis::row>(left);
        auto right_row = block<T, rows, cols2, axis::row>(right);
        return block<T, rows, cols1 + cols2, in_axis>(left.raw(), right.raw());
    }

    return block<T, rows, cols1 + cols2, in_axis>(result);
}

// Vertical concatenation
template <typename T, size_t rows1, size_t rows2, size_t cols, axis axis>
inline auto vcat(const block<T, rows1, cols, axis>& top, const block<T, rows2, cols, axis>& bottom) -> block<T, rows1 + rows2, cols, axis>
{
    vector<T, (rows1 + rows2) * cols> result;

    if constexpr (axis == axis::col)
    {
        // Column-major: copy column by column
        for (size_t c = 0; c < cols; ++c)
        {
            for (size_t r = 0; r < rows1; ++r)
            {
                result[c * (rows1 + rows2) + r] = top.at(r, c);
            }
            for (size_t r = 0; r < rows2; ++r)
            {
                result[c * (rows1 + rows2) + rows1 + r] = bottom.at(r, c);
            }
        }
    }
    else
    {
        // Row-major: convert to column-major, concatenate, convert back
        auto top_col    = block<T, rows1, cols, axis::col>(top);
        auto bottom_col = block<T, rows2, cols, axis::col>(bottom);
        auto result_col = vcat(top_col, bottom_col);
        return block<T, rows1 + rows2, cols, axis>(result_col);
    }

    return block<T, rows1 + rows2, cols, axis>(result);
}

// ==============================================================================
//                           BLOCK SLICING OPERATIONS
// ==============================================================================

template <typename T, size_t src_rows, size_t src_cols, size_t slice_rows, size_t slice_cols, axis axis>
inline auto slice(const block<T, src_rows, src_cols, axis>& source, size_t start_row, size_t start_col) -> block<T, slice_rows, slice_cols, axis>
{
    static_assert(slice_rows <= src_rows, "Slice rows must not exceed source rows");
    static_assert(slice_cols <= src_cols, "Slice cols must not exceed source cols");

    vector<T, slice_rows * slice_cols> result;

    if constexpr (axis == axis::col)
    {
        for (size_t r = 0; r < slice_rows; ++r)
        {
            for (size_t c = 0; c < slice_cols; ++c)
            {
                result[r * slice_cols + c] = source.at(start_row + r, start_col + c);
            }
        }
    }
    else
    {
        for (size_t c = 0; c < slice_cols; ++c)
        {
            for (size_t r = 0; r < slice_rows; ++r)
            {
                result[c * slice_rows + r] = source.at(start_row + r, start_col + c);
            }
        }
    }

    return block<T, slice_rows, slice_cols, axis>(result);
}

// ==============================================================================
//                           BLOCK TRANSPOSE OPERATIONS
// ==============================================================================

template <typename T, size_t rows, size_t cols, axis axis_v>
inline auto transpose_block(const block<T, rows, cols, axis_v>& input_block)
{
    constexpr axis target_axis = (axis_v == axis::row) ? axis::col : axis::row;
    auto transposed_vec        = transpose<T, rows, cols>(input_block.raw());
    return block<T, cols, rows, target_axis>(transposed_vec);
}

template <typename T, size_t rows, size_t cols, axis axis_v>
inline auto transpose_block_values(const block<T, rows, cols, axis_v>& input_block)
{
    auto result = transpose_block(input_block);
    return block<T, rows, cols, axis_v>{ result.raw() };
}

// ==============================================================================
//                           FOR_EACH OPERATIONS
// ==============================================================================

template <typename first_t, typename... rest_t>
concept same_shape_blocks = ((first_t::rows == rest_t::rows) && ...) && ((first_t::cols == rest_t::cols) && ...) && ((first_t::storage_axis == rest_t::storage_axis) && ...);

template <typename func_t, same_shape_blocks... blocks_t>
decltype(auto) for_each(func_t function, blocks_t... blocks)
{
    using block_t = typename std::common_type<blocks_t...>::type;
    simd::vector<typename block_t::value_type, block_t::rows * block_t::cols> values;
    for (u32 i = 0; i < block_t::rows * block_t::cols; ++i)
    {
        values[i] = function(blocks.value[i]...);
    }
    return block_t{ values };
}

// ==============================================================================
//                           BROADCASTING OPERATIONS
// ==============================================================================

// Generic broadcasting operation: 1×N op M×1 → M×N
template <typename row_t, typename col_t, typename Op>
constexpr auto broadcast_op(const row_t& row_vec, const col_t& col_vec, Op op)
{
    using result_t = block<typename row_t::value_type, row_t::cols, col_t::rows, axis::col>;
    result_t result{};

    for (size_t row = 0; row < result_t::rows; ++row)
    {
        for (size_t col = 0; col < result_t::cols; ++col)
        {
            auto row_val = row_vec[0, col];
            auto col_val = col_vec[row, 0];
            result.set(row, col, op(row_val, col_val));
        }
    }

    return result;
}

// Operation functors
namespace ops
{
constexpr auto add = [](auto a, auto b)
{
    return a + b;
};
constexpr auto sub = [](auto a, auto b)
{
    return a - b;
};
constexpr auto mul = [](auto a, auto b)
{
    return a * b;
};
constexpr auto div = [](auto a, auto b)
{
    return a / b;
};
constexpr auto mod = [](auto a, auto b)
{
    return a % b;
};
} // namespace ops

// Convenience functions for common operations
constexpr auto broadcast_add(const auto& row_vec, const auto& col_vec)
{
    return broadcast_op(row_vec, col_vec, ops::add);
}

constexpr auto broadcast_mul(const auto& row_vec, const auto& col_vec)
{
    return broadcast_op(row_vec, col_vec, ops::mul);
}

constexpr auto broadcast_sub(const auto& row_vec, const auto& col_vec)
{
    return broadcast_op(row_vec, col_vec, ops::sub);
}

constexpr auto broadcast_div(const auto& row_vec, const auto& col_vec)
{
    return broadcast_op(row_vec, col_vec, ops::div);
}

} // namespace detail

///////////////////////////////////////////////////////
// PUBLIC API
///////////////////////////////////////////////////////

namespace ops = detail::ops;

using detail::broadcast_add;
using detail::for_each;
using detail::hcat;
using detail::slice;
using detail::transpose_block;
using detail::transpose_block_values;
using detail::vcat;

using detail::broadcast_add;
using detail::broadcast_div;
using detail::broadcast_mul;
using detail::broadcast_sub;

} // namespace simd