#pragma once

#include <compile_time_values.hpp>
#include <graph/graph_processing.hpp>
#include <simd/all.hpp>

#include <cassert>
#include <cstddef>
#include <tuple>

namespace phs
{

// Forward declarations
template <typename T>
using ptr_diff = std::ptrdiff_t;

template <typename T>
struct mem_span
{
    T* start;
    ptr_diff<T> step;
    ptr_diff<T> size;
};

template <typename Start_T, typename Size_T>
struct span
{
    Start_T start;
    Size_T size;
};

namespace props
{
constexpr auto total_rows     = tag_spec{ type_code_v<u64>, options{ tag_v<struct total_rows_tag> } };
constexpr auto total_cols     = tag_spec{ type_code_v<u64>, options{ tag_v<struct total_cols_tag> } };
constexpr auto used_rows      = tag_spec{ type_code_v<u64>, options{ tag_v<struct used_rows_tag> } };
constexpr auto used_cols      = tag_spec{ type_code_v<u64>, options{ tag_v<struct used_cols_tag> } };
constexpr auto block_rows     = tag_spec{ type_code_v<u64>, options{ tag_v<struct block_rows_tag> } };
constexpr auto block_cols     = tag_spec{ type_code_v<u64>, options{ tag_v<struct block_cols_tag> } };
constexpr auto blocks_per_row = tag_spec{ type_code_v<u64>, options{ tag_v<struct blocks_per_row_tag> } };
constexpr auto blocks_per_col = tag_spec{ type_code_v<u64>, options{ tag_v<struct blocks_per_col_tag> } };
constexpr auto major_axis     = tag_spec{ type_code_v<axis>, options{ tag_v<struct major_axis_tag> } };
}; // namespace props

template <typename T>
struct memory_layout_mixin
{
    using value_type = T;

    template <typename derived_t>
    struct block_memory
    {
        constexpr auto derived()
        {
            return static_cast<derived_t*>(this);
        }
        constexpr auto derived() const
        {
            return static_cast<derived_t const*>(this);
        }

        // Scalar access: ptr, x, y -> ptr
        constexpr T* operator()(T* ptr, auto x, auto y) const
        {
            assert(x < derived()->prop(props::used_cols));
            assert(y < derived()->prop(props::used_rows));

            auto offset = calculate_offset(x, y);
            return ptr + offset;
        }

        // SIMD block access: ptr, simd::block x, simd::block y -> simd::block of ptrs
        template <typename X_T, typename Y_T, size_t rows, size_t cols, axis block_axis>
        constexpr auto operator()(T* ptr, const simd::block<X_T, rows, cols, block_axis>& x, const simd::block<Y_T, rows, cols, block_axis>& y) const
        {
            // TODO: Add proper vectorized bounds checking
            auto offsets = calculate_offset(x, y);

            // Convert offsets to pointers
            simd::block<T, rows, cols, block_axis> result;
            for (size_t r = 0; r < rows; ++r)
            {
                for (size_t c = 0; c < cols; ++c)
                {
                    result.set(r, c, *(ptr + unwrap_value(offsets)[r, c]));
                }
            }

            return result;
        }

        // Span access returning simd::block of specified size
        template <size_t result_rows, size_t result_cols, axis result_axis = axis::col>
        constexpr auto load_block(T* ptr, auto row_offset, auto col_offset) const -> simd::block<T, result_rows, result_cols, result_axis>
        {
            // Assert that result block is large enough to hold the spans
            assert(row_offset + result_rows <= derived()->prop(props::used_rows));
            assert(col_offset + result_cols <= derived()->prop(props::used_cols));

            static_assert(is_cv_any<decltype(derived()->prop(props::major_axis))>, "Major axis property must be a constant value at compile time");
            // @TODO can we ditch this branch? but i guess we want this to be runtime variant too...
            if (derived()->prop(props::major_axis) == axis::row)
            {
                simd::block<T, result_rows, result_cols, axis::row> result;

                // Fill the portion of the block covered by the spans
                for (auto col = 0; col < result_cols; ++col)
                {
                    for (auto row = 0; row < result_rows; ++row)
                    {
                        auto final_col = col + col_offset;
                        auto final_row = row + row_offset;
                        result.set(row, col, *(*derived())(ptr, final_col, final_row));
                    }
                }

                return result;
            }
            else
            {
                simd::block<T, result_rows, result_cols, axis::col> result;

                // Fill the portion of the block covered by the spans
                for (auto row = 0; row < result_rows; ++row)
                {
                    for (auto col = 0; col < result_cols; ++col)
                    {
                        auto final_col = col + col_offset;
                        auto final_row = row + row_offset;
                        result.set(row, col, *(*derived())(ptr, final_row, final_col));
                    }
                }

                return result;
            }
        }

    private:
        // Core memory offset calculation accounting for block structure
        // Works on both scalars and simd::blocks
        constexpr auto calculate_offset(auto x, auto y) const
        {
            auto block_cols     = derived()->prop(props::block_cols);
            auto block_rows     = derived()->prop(props::block_rows);
            auto blocks_per_row = derived()->prop(props::blocks_per_row);
            auto blocks_per_col = derived()->prop(props::blocks_per_col);

            // Which block are we in?
            auto block_x = x / block_cols;
            auto block_y = y / block_rows;

            // Position  within the block
            auto in_block_x = x % block_cols;
            auto in_block_y = y % block_rows;

            auto axis_value = derived()->prop(props::major_axis);

            if (axis_value == axis::row)
            {
                // Row-major: blocks laid out row-wise, within block is row-major
                auto block_offset        = (block_y * blocks_per_row + block_x) * (block_rows * block_cols);
                auto within_block_offset = in_block_y * block_cols + in_block_x;
                return block_offset + within_block_offset;
            }
            else
            {
                // Column-major: blocks laid out column-wise, within block is column-major
                auto block_offset        = (block_x * blocks_per_col + block_y) * (block_rows * block_cols);
                auto within_block_offset = in_block_x * block_rows + in_block_y;
                return block_offset + within_block_offset;
            }
        }

    public:
        // Span access for x - must specify result block size
        template <size_t result_rows, size_t result_cols, axis result_axis = axis::row, typename Start_T, typename Size_T>
        constexpr auto operator()(T* ptr, const span<Start_T, Size_T>& x_span, auto y) const
        {
            return (*this).template operator()<result_rows, result_cols, result_axis>(ptr, x_span, span<std::remove_cvref_t<decltype(y)>, std::remove_cvref_t<decltype(cv<1>)>>{ y, cv<1> });
        }

        // Span access for y - must specify result block size
        template <size_t result_rows, size_t result_cols, axis result_axis = axis::row, typename Start_T, typename Size_T>
        constexpr auto operator()(T* ptr, auto x, const span<Start_T, Size_T>& y_span) const
        {
            return (*this).template operator()<result_rows, result_cols, result_axis>(ptr, span<std::remove_cvref_t<decltype(x)>, std::remove_cvref_t<decltype(cv<1>)>>{ x, cv<1> }, y_span);
        }
    };

    static constexpr auto option = mixin_option_v<block_memory>;
};

template <typename T>
using memory_layout = properties<memory_layout_mixin<T>::option, props::total_rows, props::total_cols, props::used_rows, props::used_cols, props::block_rows, props::block_cols, props::blocks_per_row, props::blocks_per_col, props::major_axis>;

namespace
{
using evaporated = decltype(memory_layout<float>::make(cv<10u>, cv<8u>, cv<8u>, cv<6u>, cv<1u>, cv<1u>, cv<8u>, cv<10u>, cv<axis::row>));

// Individual property asserts to debug which one is not constant
using prop_total_rows = decltype(property<props::total_rows>::make(cv<10u>));
static_assert(sizeof(prop_total_rows) == 1, "total_rows should be size 1");

using prop_total_cols = decltype(property<props::total_cols>::make(cv<8u>));
static_assert(sizeof(prop_total_cols) == 1, "total_cols should be size 1");

using prop_used_rows = decltype(property<props::used_rows>::make(cv<8u>));
static_assert(sizeof(prop_used_rows) == 1, "used_rows should be size 1");

using prop_used_cols = decltype(property<props::used_cols>::make(cv<6u>));
static_assert(sizeof(prop_used_cols) == 1, "used_cols should be size 1");

using prop_block_rows = decltype(property<props::block_rows>::make(cv<1u>));
static_assert(sizeof(prop_block_rows) == 1, "block_rows should be size 1");

using prop_block_cols = decltype(property<props::block_cols>::make(cv<1u>));
static_assert(sizeof(prop_block_cols) == 1, "block_cols should be size 1");

using prop_blocks_per_row = decltype(property<props::blocks_per_row>::make(cv<8u>));
static_assert(sizeof(prop_blocks_per_row) == 1, "blocks_per_row should be size 1");

using prop_blocks_per_col = decltype(property<props::blocks_per_col>::make(cv<10u>));
static_assert(sizeof(prop_blocks_per_col) == 1, "blocks_per_col should be size 1");

using prop_major_axis = decltype(property<props::major_axis>::make(cv<axis::row>));
static_assert(sizeof(prop_major_axis) == 1, "major_axis should be size 1");

static_assert(sizeof(evaporated) == 1, "Full memory_layout should be size 1");
} // namespace

} // namespace phs