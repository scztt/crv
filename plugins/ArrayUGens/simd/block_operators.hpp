#pragma once

#include <concepts/is.hpp>
#include <ostream>
#include <simd/all.hpp>
#include <string_conversions.hpp>
#include <type_traits>

// ==============================================================================
//                           SIMD BLOCK OPERATORS
// ==============================================================================
namespace phs::simd::detail
{

// @TODO: Improve behavior with compile time values - this might be tricky!

template <typename backup_t, typename _t>
using vec_type = std::conditional_t<std::is_same_v<std::remove_cvref_t<_t>, bool>, backup_t, _t>;

// Generic operator application for simd::block and scalar
template <auto Op, typename T, size_t rows_v, size_t cols_v, axis axis_v, is_arithmetic scalar_t>
auto apply_operator(simd::block<T, rows_v, cols_v, axis_v> block, scalar_t scalar)
{
    using result_t        = vec_type<T, unwrapped_type<decltype(Op(std::declval<T>(), std::declval<scalar_t>()))>>;
    constexpr size_t size = rows_v * cols_v;

    auto vec_block  = maybe_broadcast<result_t, size>(unwrap_value(block.value));
    auto vec_scalar = maybe_broadcast<result_t, size>(unwrap_value(scalar));

    return simd::block<result_t, rows_v, cols_v, axis_v>(Op(vec_block, vec_scalar));
}

// Generic operator application for scalar and simd::block
template <auto Op, is_arithmetic scalar_t, typename T, size_t rows_v, size_t cols_v, axis axis_v>
auto apply_operator(scalar_t scalar, simd::block<T, rows_v, cols_v, axis_v> block)
{
    using result_t        = vec_type<T, unwrapped_type<decltype(Op(std::declval<scalar_t>(), std::declval<T>()))>>;
    constexpr size_t size = rows_v * cols_v;

    auto vec_scalar = maybe_broadcast<result_t, size>(unwrap_value(scalar));
    auto vec_block  = maybe_broadcast<result_t, size>(unwrap_value(block.value));

    return simd::block<result_t, rows_v, cols_v, axis_v>(Op(vec_scalar, vec_block));
}

template <simd::is_block type>
auto operator+(type const& lhs, type const& rhs)
{
    return type{ lhs.value + rhs.value };
}

template <simd::is_block type>
auto operator-(type lhs, type rhs)
{
    return type{ lhs.value - rhs.value };
}

template <simd::is_block type>
auto operator*(type lhs, type rhs)
{
    return type{ lhs.value * rhs.value };
}

template <simd::is_block type>
auto simd_mul(type lhs, type rhs)
{
    return type{ lhs.value * rhs.value };
}

template <simd::is_block type>
auto operator/(type lhs, type rhs)
{
    return type{ lhs.value / rhs.value };
}

template <simd::is_block type>
    requires requires(typename type::value_type a, typename type::value_type b) { a % b; }
auto operator%(type lhs, type rhs)
{
    return type{ lhs.value % rhs.value };
}

template <simd::is_block type>
auto operator&(type lhs, type rhs)
{
    return type{ lhs.value & rhs.value };
}

template <simd::is_block type>
auto operator|(type lhs, type rhs)
{
    return type{ lhs.value | rhs.value };
}

template <simd::is_block type>
auto operator^(type lhs, type rhs)
{
    return type{ lhs.value ^ rhs.value };
}

template <simd::is_block type>
auto operator>>(type lhs, type rhs)
{
    return type{ lhs.value >> rhs.value };
}

// Unary operators
template <simd::is_block type>
auto operator-(type operand)
{
    return type{ -operand.value };
}

template <simd::is_block type>
auto operator~(type operand)
{
    return type{ ~operand.value };
}

template <simd::is_block type>
auto operator!(type operand)
{
    return type{ !operand.value };
}

// Comparison operators
template <simd::is_block type>
auto operator==(const type& lhs, const type& rhs)
{
    // For simd::blocks, we need element-wise comparison
    for (size_t i = 0; i < type::total_size; ++i)
    {
        if (lhs.value[i] != rhs.value[i])
        {
            return false;
        }
    }
    return true;
}

template <simd::is_block type>
auto operator!=(type const& lhs, type const& rhs)
{
    return !(lhs == rhs);
}

template <simd::is_block lhs_t, simd::is_block rhs_t>
    requires(lhs_t::rows == rhs_t::rows && lhs_t::cols == rhs_t::cols)
auto operator+(lhs_t lhs, rhs_t rhs)
{
    using result_t = decltype(lhs.value[0] + rhs.value[0]);
    return simd::block_cast<result_t>(lhs) + match_layout<lhs_t>(simd::block_cast<result_t>(rhs));
}

template <simd::is_block lhs_t, simd::is_block rhs_t>
    requires(lhs_t::rows == rhs_t::rows && lhs_t::cols == rhs_t::cols)
auto operator-(lhs_t lhs, rhs_t rhs)
{
    using result_t = decltype(lhs.value[0] - rhs.value[0]);
    return simd::block_cast<result_t>(lhs) - match_layout<lhs_t>(simd::block_cast<result_t>(rhs));
}

template <simd::is_block lhs_t, simd::is_block rhs_t>
    requires(lhs_t::rows == rhs_t::rows && lhs_t::cols == rhs_t::cols)
auto operator*(lhs_t lhs, rhs_t rhs)
{
    using result_t = decltype(lhs.value[0] * rhs.value[0]);
    return simd::block_cast<result_t>(lhs) * match_layout<lhs_t>(simd::block_cast<result_t>(rhs));
}

template <simd::is_block lhs_t, simd::is_block rhs_t>
    requires(lhs_t::rows == rhs_t::rows && lhs_t::cols == rhs_t::cols)
auto operator/(lhs_t lhs, rhs_t rhs)
{
    using result_t = decltype(lhs.value[0] / rhs.value[0]);
    return simd::block_cast<result_t>(lhs) / match_layout<lhs_t>(simd::block_cast<result_t>(rhs));
}

template <simd::is_block lhs_t, simd::is_block rhs_t>
    requires(lhs_t::rows == rhs_t::rows && lhs_t::cols == rhs_t::cols)
            && requires(typename lhs_t::value_type a, typename rhs_t::value_type b) { a % b; }
auto operator%(lhs_t lhs, rhs_t rhs)
{
    using result_t = decltype(lhs.value[0] % rhs.value[0]);
    return simd::block_cast<result_t>(lhs) % match_layout<lhs_t>(simd::block_cast<result_t>(rhs));
}

// ==============================================================================
//                           SCALAR OPERATIONS
// ==============================================================================

template <is_arithmetic scalar_t, typename T, size_t rows_v, size_t cols_v, axis axis_v>
auto operator+(simd::block<T, rows_v, cols_v, axis_v> value, scalar_t scalar)
{
    return apply_operator<simd::ops::add>(value, scalar);
}

template <is_arithmetic scalar_t, typename T, size_t rows_v, size_t cols_v, axis axis_v>
auto operator+(scalar_t scalar, simd::block<T, rows_v, cols_v, axis_v> value)
{
    return apply_operator<simd::ops::add>(scalar, value);
}

template <is_arithmetic scalar_t, typename T, size_t rows_v, size_t cols_v, axis axis_v>
auto operator-(simd::block<T, rows_v, cols_v, axis_v> value, scalar_t scalar)
{
    return apply_operator<simd::ops::sub>(value, scalar);
}

template <is_arithmetic scalar_t, typename T, size_t rows_v, size_t cols_v, axis axis_v>
auto operator-(scalar_t scalar, simd::block<T, rows_v, cols_v, axis_v> value)
{
    return apply_operator<simd::ops::sub>(scalar, value);
}

template <is_arithmetic scalar_t, typename T, size_t rows_v, size_t cols_v, axis axis_v>
auto operator*(simd::block<T, rows_v, cols_v, axis_v> value, scalar_t scalar)
{
    return apply_operator<simd::ops::mul>(value, scalar);
}

template <is_arithmetic scalar_t, typename T, size_t rows_v, size_t cols_v, axis axis_v>
auto operator*(scalar_t scalar, simd::block<T, rows_v, cols_v, axis_v> value)
{
    return apply_operator<simd::ops::mul>(scalar, value);
}

template <is_arithmetic scalar_t, typename T, size_t rows_v, size_t cols_v, axis axis_v>
auto operator/(simd::block<T, rows_v, cols_v, axis_v> value, scalar_t scalar)
{
    return apply_operator<simd::ops::div>(value, scalar);
}

template <is_arithmetic scalar_t, typename T, size_t rows_v, size_t cols_v, axis axis_v>
auto operator/(scalar_t scalar, simd::block<T, rows_v, cols_v, axis_v> value)
{
    return apply_operator<simd::ops::div>(scalar, value);
}

template <is_arithmetic scalar_t, typename T, size_t rows_v, size_t cols_v, axis axis_v>
auto operator%(simd::block<T, rows_v, cols_v, axis_v> value, scalar_t scalar)
{
    return apply_operator<simd::ops::mod>(value, scalar);
}

template <is_arithmetic scalar_t, typename T, size_t rows_v, size_t cols_v, axis axis_v>
auto operator%(scalar_t scalar, simd::block<T, rows_v, cols_v, axis_v> value)
{
    return apply_operator<simd::ops::mod>(scalar, value);
}

template <is_arithmetic scalar_t, typename T, size_t rows_v, size_t cols_v, axis axis_v>
auto operator<(scalar_t scalar, simd::block<T, rows_v, cols_v, axis_v> value)
{
    return apply_operator<simd::ops::less_than>(scalar, value);
}

template <is_arithmetic scalar_t, typename T, size_t rows_v, size_t cols_v, axis axis_v>
auto operator<=(simd::block<T, rows_v, cols_v, axis_v> value, scalar_t scalar)
{
    return apply_operator<simd::ops::less_than_equal>(value, scalar);
}

template <is_arithmetic scalar_t, typename T, size_t rows_v, size_t cols_v, axis axis_v>
auto operator>(scalar_t scalar, simd::block<T, rows_v, cols_v, axis_v> value)
{
    return apply_operator<simd::ops::greater_than>(scalar, value);
}

template <is_arithmetic scalar_t, typename T, size_t rows_v, size_t cols_v, axis axis_v>
auto operator>=(simd::block<T, rows_v, cols_v, axis_v> value, scalar_t scalar)
{
    return apply_operator<simd::ops::greater_than_equal>(value, scalar);
}

template <typename T, size_t rows, size_t cols, axis axis_v>
std::ostream& operator<<(std::ostream& os, const simd::block<T, rows, cols, axis_v>& block)
{
    return os << string_conversions::to_string_compact(block);
}

} // namespace phs::simd::detail
