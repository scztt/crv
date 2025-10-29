#pragma once

#include <basic_types.hpp>
#include <simd/vector.hpp>
#include <simd/vector_functions.hpp>
#include <util/iterate.hpp>

#include <cassert>
#include <cstddef>
#include <initializer_list>
#include <type_traits>

// ==============================================================================
//                           AXIS ENUM
// ==============================================================================

namespace simd
{
namespace detail
{

// ==============================================================================
//                           SIMD BLOCK CLASS
// ==============================================================================

template <typename T, size_t rows_v, size_t cols_v, axis axis_v>
    requires(std::is_arithmetic_v<T> && rows_v > 0 && cols_v > 0)
struct block
{
    static constexpr auto rows         = rows_v;
    static constexpr auto cols         = cols_v;
    static constexpr auto storage_axis = axis_v;
    static constexpr auto total_size   = rows * cols;

    simd::vector<T, rows * cols> value;

    // Constructors
    block()                        = default;
    block(const block&)            = default;
    block(block&&)                 = default;
    block& operator=(const block&) = default;
    block& operator=(block&&)      = default;
    ~block()                       = default;

    explicit block(const simd::vector<T, rows * cols>& v) : value(v)
    {
    }
    explicit block(simd::vector<T, rows * cols>&& v) : value(std::move(v))
    {
    }

    // Fill constructor
    explicit block(T fill_value) : value(simd::vector_filled<rows * cols>(fill_value))
    {
    }

    constexpr block(std::array<std::array<T, cols>, rows> row_values)
    {
        size_t index = 0;
        if constexpr (axis_v == axis::col)
        {
            iterated_call<rows, cols>(
                [&](auto row_index, auto col_index)
                {
                    value[index++] = row_values[row_index][col_index];
                });
        }
        else
        {
            iterated_call<cols, rows>(
                [&](auto col_index, auto row_index)
                {
                    value[index++] = row_values[row_index][col_index];
                });
        }
    }

    // Nested initializer list constructor - runtime size checking
    block(std::initializer_list<std::initializer_list<T>> nested_init)
    {
        assert(nested_init.size() == rows && "Wrong number of rows in initializer list");

        if constexpr (axis_v == axis::col)
        {
            auto row_it = nested_init.begin();
            // Row-major storage
            for (size_t r = 0; r < rows; ++r, ++row_it)
            {
                assert(row_it->size() == cols && "Wrong number of columns in initializer list");
                auto col_it = row_it->begin();
                for (size_t c = 0; c < cols; ++c, ++col_it)
                {
                    auto v              = *col_it;
                    value[r * cols + c] = v;
                }
            }
        }
        else
        {
            // Row-major storage
            auto row_it = nested_init.begin();
            for (size_t r = 0; r < rows; ++r, ++row_it)
            {
                assert(row_it->size() == cols && "Wrong number of columns in initializer list");
                auto col_it = row_it->begin();
                for (size_t c = 0; c < cols; ++c, ++col_it)
                {
                    auto v              = *col_it;
                    value[c * rows + r] = v;
                }
            }
        }
    }

    template <size_t R, size_t C>
        requires(R == rows && C == cols)
    constexpr block(const T (&arrays)[R][C])
    {
        size_t index = 0;
        if constexpr (axis_v == axis::col)
        {
            iterated_call<rows, cols>(
                [&](auto row_index, auto col_index)
                {
                    value[index++] = arrays[row_index][col_index];
                });
        }
        else
        {
            iterated_call<cols, rows>(
                [&](auto col_index, auto row_index)
                {
                    value[index++] = arrays[row_index][col_index];
                });
        }
    }

    static constexpr auto size()
    {
        return rows * cols;
    }

    // Raw simd access
    const simd::vector<T, rows * cols>& raw() const
    {
        return value;
    }
    simd::vector<T, rows * cols>& raw()
    {
        return value;
    }

    // Mutable raw access
    T* mutable_raw()
    {
        return reinterpret_cast<T*>(&value);
    }

    // 2D access
    T at(size_t row, size_t col) const
    {
        if constexpr (axis_v == axis::col)
        {
            return static_cast<T>(value[row * cols + col]);
        }
        else
        {
            return static_cast<T>(value[col * rows + row]);
        }
    }

    T operator[](size_t row, size_t col) const
    {
        return at(row, col);
    }

    void set(size_t row, size_t col, T val)
    {
        if constexpr (axis_v == axis::col)
        {
            value[row * cols + col] = val;
        }
        else
        {
            value[col * rows + row] = val;
        }
    }

    // 2D slice method - delegate to simd operators
    template <size_t slice_rows, size_t slice_cols>
    inline auto slice(size_t start_row, size_t start_col) const -> block<T, slice_rows, slice_cols, axis_v>;

    // Convenience proxy for mutable access
    struct element_proxy
    {
        block& block;
        size_t row, col;

        element_proxy(struct block& b, size_t r, size_t c) : block(b), row(r), col(c)
        {
        }

        operator T() const
        {
            return block[row, col];
        }

        element_proxy& operator=(T val)
        {
            block.set(row, col, val);
            return *this;
        }
    };

    element_proxy at(size_t row, size_t col)
    {
        return element_proxy(*this, row, col);
    }

    // Convenience operators
    T operator()(size_t row, size_t col) const
    {
        return at(row, col);
    }
    element_proxy operator()(size_t row, size_t col)
    {
        return at(row, col);
    }

    // Type aliases
    using value_type = T;

    // Flop constructor - converts from opposite axis
    template <axis other_axis>
    block(const block<T, rows, cols, other_axis>& other)
        requires(other_axis != axis_v)
        : value(simd::transpose_vector<T, rows, cols, other_axis>(other.value))
    {
    }
};

template <typename new_value_t, typename block_t>
constexpr auto block_cast(block_t block)
{
    using value_t = typename block_t::value_type;
    if constexpr (std::is_same_v<new_value_t, value_t>)
    {
        return block;
    }
    else
    {
        using result_t = detail::block<new_value_t, block_t::rows, block_t::cols, block_t::storage_axis>;
        auto result    = result_t{ simd::cast<new_value_t, block_t::rows * block_t::cols>(block.value) };
        return result;
    }
}

// Implementation of slice method (needs to be after block definition)
template <typename T, size_t rows_v, size_t cols_v, axis axis_v>
    requires(std::is_arithmetic_v<T> && rows_v > 0 && cols_v > 0)
template <size_t slice_rows, size_t slice_cols>
inline auto block<T, rows_v, cols_v, axis_v>::slice(size_t start_row, size_t start_col) const -> block<T, slice_rows, slice_cols, axis_v>
{
    static_assert(slice_rows <= rows_v, "Slice rows must not exceed source rows");
    static_assert(slice_cols <= cols_v, "Slice cols must not exceed source cols");

    simd::vector<T, slice_rows * slice_cols> result;

    if constexpr (axis_v == axis::col)
    {
        for (size_t r = 0; r < slice_rows; ++r)
        {
            for (size_t c = 0; c < slice_cols; ++c)
            {
                result[r * slice_cols + c] = this->at(start_row + r, start_col + c);
            }
        }
    }
    else
    {
        for (size_t c = 0; c < slice_cols; ++c)
        {
            for (size_t r = 0; r < slice_rows; ++r)
            {
                result[c * slice_rows + r] = this->at(start_row + r, start_col + c);
            }
        }
    }

    return block<T, slice_rows, slice_cols, axis_v>(result);
}

template <typename T>
struct is_block_impl : std::false_type
{
};

template <typename T, size_t rows, size_t cols, axis axis>
struct is_block_impl<block<T, rows, cols, axis>> : std::true_type
{
};

template <typename T>
concept is_block = detail::is_block_impl<std::remove_cvref_t<T>>::value;

template <is_block target_t, is_block input_t>
auto match_layout(const input_t& input)
{
    if constexpr (target_t::storage_axis == input_t::storage_axis)
    {
        return input;
    }
    else
    {
        return transpose_block_memory(input);
    }
}

} // namespace detail

// ==============================================================================
//                           TYPE TRAITS AND CONCEPTS
// ==============================================================================

// Forward declare simd::block as alias for block
using detail::block;
using detail::block_cast;
using detail::match_layout;

using detail::is_block;

} // namespace simd
