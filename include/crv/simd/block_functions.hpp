#pragma once

#include <crv/basic_types.hpp>
#include <crv/compile_time_values.hpp>
#include <crv/numerics.hpp>
#include <crv/simd/block.hpp>
#include <crv/simd/vector_functions.hpp>

///////////////////////////////////////////////////////
// SIMD BLOCK FUNCTIONS
///////////////////////////////////////////////////////

namespace crv::simd
{

namespace detail

{
///////////////////////////////////////////////////////
// BLOCK CONCATENATION OPERATIONS
///////////////////////////////////////////////////////

// Horizontal concatenation
template <typename T, size_t rows, size_t cols1, size_t cols2, axis in_axis>
inline auto hcat(const block<T, rows, cols1, in_axis>& left, const block<T, rows, cols2, in_axis>& right)
{
    vector<T, rows*(cols1 + cols2)> result;

    if constexpr (in_axis == axis::col)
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
        for (int i = 0; i < left.size(); ++i)
        {
            result[i] = left.raw()[i];
        }
        for (int i = 0; i < right.size(); ++i)
        {
            result[i + left.size()] = right.raw()[i];
        }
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
        for (int i = 0; i < top.size(); ++i)
        {
            result[i] = top.raw()[i];
        }
        for (int i = 0; i < bottom.size(); ++i)
        {
            result[i + top.size()] = bottom.raw()[i];
        }
    }
    else
    {
        for (size_t c = 0; c < cols; ++c)
        {
            auto total_rows = (rows1 + rows2);
            for (size_t r = 0; r < rows1; ++r)
            {
                result[c * total_rows + r] = top.at(r, c);
            }
            for (size_t r = 0; r < rows2; ++r)
            {
                result[c * total_rows + rows1 + r] = bottom.at(r, c);
            }
        }
    }

    return block<T, rows1 + rows2, cols, axis>(result);
}

///////////////////////////////////////////////////////
// BLOCK SLICING OPERATIONS
///////////////////////////////////////////////////////

template <typename T, size_t src_rows, size_t src_cols, size_t slice_rows, size_t slice_cols, axis axis>
inline auto slice(const block<T, src_rows, src_cols, axis>& source, size_t start_row, size_t start_col)
    -> block<T, slice_rows, slice_cols, axis>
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

///////////////////////////////////////////////////////
// BLOCK TRANSPOSE OPERATIONS
///////////////////////////////////////////////////////

template <typename T, size_t rows, size_t cols, axis axis_v>
inline auto transpose_block(const block<T, rows, cols, axis_v>& input_block)
{
    // SUBTLE: if we transpose a 2x4 block stored by col, we can return a 4x2 by row and keep the same memory.
    constexpr auto new_axis = (axis_v == axis::col) ? axis::row : axis::col;
    return block<T, cols, rows, new_axis>(input_block.raw());
}

template <typename T, size_t rows, size_t cols, axis axis_v>
inline auto transpose_block_memory(const block<T, rows, cols, axis_v>& input_block)
{
    constexpr auto new_axis = (axis_v == axis::col) ? axis::row : axis::col;
    return block<T, rows, cols, new_axis>{ input_block };
}

///////////////////////////////////////////////////////
// FOR_EACH OPERATIONS
///////////////////////////////////////////////////////

template <typename first_t, typename... rest_t>
concept same_shape_blocks = ((first_t::rows == rest_t::rows) && ...) && ((first_t::cols == rest_t::cols) && ...)
                            && ((first_t::storage_axis == rest_t::storage_axis) && ...);

template <typename func_t, same_shape_blocks... blocks_t>
auto for_each(func_t function, blocks_t... blocks) -> decltype(auto)
{
    using block_t = std::common_type_t<blocks_t...>;
    simd::vector<typename block_t::value_type, block_t::rows * block_t::cols> values;
    for (u32 i = 0; i < block_t::rows * block_t::cols; ++i)
    {
        values[i] = function(blocks.value[i]...);
    }
    return block_t{ values };
}

///////////////////////////////////////////////////////
// BROADCASTING OPERATIONS
///////////////////////////////////////////////////////

// Elementwise broadcasting op. Result shape is the per-axis max of the inputs.
//
// Allowed shape combinations (either arg order):
//   same shape       ->  same shape    (elementwise, degenerate broadcast)
//   1×N  with  M×1   ->  M×N           (outer product)
//   M×N  with  1×N   ->  M×N           (row vector broadcast across rows)
//   M×N  with  M×1   ->  M×N           (col vector broadcast across cols)
//
// Anything else is rejected as UB-prone -- be explicit at the call site instead.
//
// `out_axis` controls the storage layout of the result. Default is axis::col
// (samples-along-contiguous-memory). Pass axis::row to get a voice-vectorized
// layout where adjacent rows pack into adjacent SIMD lanes.
template <axis out_axis = axis::col, typename a_t, typename b_t, typename op_t>
constexpr auto broadcast_op(const a_t& a, const b_t& b, op_t op)
{
    constexpr size_t result_rows = a_t::rows > b_t::rows ? a_t::rows : b_t::rows;
    constexpr size_t result_cols = a_t::cols > b_t::cols ? a_t::cols : b_t::cols;

    constexpr bool is_same_shape        = (a_t::rows == b_t::rows && a_t::cols == b_t::cols);
    constexpr bool is_outer_product     = (a_t::rows == 1 && b_t::cols == 1) || (a_t::cols == 1 && b_t::rows == 1);
    constexpr bool is_row_vec_broadcast = (a_t::rows > 1 && a_t::cols > 1 && b_t::rows == 1 && b_t::cols == a_t::cols)
                                          || (b_t::rows > 1 && b_t::cols > 1 && a_t::rows == 1 && a_t::cols == b_t::cols);
    constexpr bool is_col_vec_broadcast = (a_t::rows > 1 && a_t::cols > 1 && b_t::cols == 1 && b_t::rows == a_t::rows)
                                          || (b_t::rows > 1 && b_t::cols > 1 && a_t::cols == 1 && a_t::rows == b_t::rows);
    static_assert(
        is_same_shape || is_outer_product || is_row_vec_broadcast || is_col_vec_broadcast,
        "Invalid broadcast shapes. Allowed: same-shape elementwise, 1×N×M×1 (outer), "
        "M×N×1×N (row broadcast), M×N×M×1 (col broadcast).");

    using result_t = block<typename a_t::value_type, result_rows, result_cols, out_axis>;
    result_t result{};

    for (size_t row = 0; row < result_rows; ++row)
    {
        for (size_t col = 0; col < result_cols; ++col)
        {
            result.set(row, col, op(a[row % a_t::rows, col % a_t::cols], b[row % b_t::rows, col % b_t::cols]));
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

constexpr auto less_than = [](const auto& a, const auto& b)
{
    return a < b;
};

constexpr auto less_than_equal = [](const auto& a, const auto& b)
{
    return a <= b;
};

constexpr auto greater_than = [](const auto& a, const auto& b)
{
    return a > b;
};

constexpr auto greater_than_equal = [](const auto& a, const auto& b)
{
    return a >= b;
};

} // namespace ops

template <axis out_axis = axis::col>
constexpr auto broadcast_add(const auto& row_vec, const auto& col_vec)
{
    return broadcast_op<out_axis>(row_vec, col_vec, ops::add);
}

template <axis out_axis = axis::col>
constexpr auto broadcast_mul(const auto& row_vec, const auto& col_vec)
{
    return broadcast_op<out_axis>(row_vec, col_vec, ops::mul);
}

template <axis out_axis = axis::col>
constexpr auto broadcast_sub(const auto& row_vec, const auto& col_vec)
{
    return broadcast_op<out_axis>(row_vec, col_vec, ops::sub);
}

template <axis out_axis = axis::col>
constexpr auto broadcast_div(const auto& row_vec, const auto& col_vec)
{
    return broadcast_op<out_axis>(row_vec, col_vec, ops::div);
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
using detail::transpose_block_memory;
using detail::vcat;

using detail::broadcast_add;
using detail::broadcast_div;
using detail::broadcast_mul;
using detail::broadcast_sub;

} // namespace crv::simd