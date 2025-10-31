#pragma once

#include <basic_types.hpp>
#include <compile_time_values.hpp>
#include <simd/block.hpp>
#include <simd/vector.hpp>
#include <util/apply_values.hpp>

namespace phs::apply
{

namespace detail
{

template <typename t>
constexpr auto vector_cast = [](auto vec)
{
    constexpr auto size = simd::vector_size_v<std::remove_cvref_t<decltype(vec)>>;

    using target_t = simd::vector<t, size>;
    return [&]<size_t... Is>(std::index_sequence<Is...>)
    {
        return target_t{ static_cast<t>(vec[Is])... };
    }(std::make_index_sequence<size>{});
};

constexpr auto at = [](auto const& item, auto index)
{
    return item[index];
};

template <typename t>
constexpr auto cast = [](auto value)
{
    return static_cast<t>(value);
};

template <typename... ts>
constexpr bool all_integral = (std::is_integral_v<std::remove_cvref_t<ts>> && ...);

template <typename... ts>
constexpr bool all_float = (std::is_floating_point_v<std::remove_cvref_t<ts>> && ...);

constexpr auto vector_equals = [](auto const& a, auto const& b)
{
    constexpr auto size = simd::vector_size_v<std::remove_cvref_t<decltype(a)>>;

    bool result = true;
    for (size_t i = 0; i < size; ++i)
    {
        if (a[i] != b[i])
        {
            result = false;
            break;
        }
    }
    return result;
};

constexpr auto clip = [](auto value, auto min_value, auto max_value)
{
    using result_t = std::remove_cvref_t<decltype(value)>;

    if (value < min_value)
    {
        return static_cast<result_t>(min_value);
    }
    else if (value > max_value)
    {
        return static_cast<result_t>(max_value);
    }
    else
    {
        return static_cast<result_t>(value);
    }
};

template <typename func_t, simd::is_block type>
constexpr auto block_apply = [](func_t func, type block)
{
    constexpr auto rows = type::rows;
    constexpr auto cols = type::cols;

    return [&]<size_t... RowsIs>(std::index_sequence<RowsIs...>)
    {
        (
            [&]<size_t... ColsIs>(auto row, std::index_sequence<ColsIs...>)
            {
                (func(block.at(row, ColsIs)), ...);
            }(cv<RowsIs>, std::make_index_sequence<cols>{}),
            ...);
    }(std::make_index_sequence<rows>{});
};

} // namespace detail

constexpr auto vector_equals = apply_values<detail::vector_equals>;
constexpr auto at            = apply_values<detail::at>;
constexpr auto clip          = apply_values<detail::clip>;

template <typename t>
constexpr auto cast = apply_values<detail::cast<t>>;

template <typename t>
constexpr auto vector_cast = apply_values<detail::vector_cast<t>>;

template <typename func_t, simd::is_block type>
constexpr auto block_apply = detail::block_apply<func_t, type>;

}; // namespace phs::apply
