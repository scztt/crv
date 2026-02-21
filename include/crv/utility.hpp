#pragma once

#include <crv/compile_time_values.hpp>
#include <crv/graph/graph_processing.hpp>
#include <crv/tag.hpp>

#include <tuple>
#include <type_traits>
#include <utility>

namespace crv
{

template <typename tuple_a_t, typename tuple_b_t>
constexpr auto multiply_coefficients_pure(const tuple_a_t& a, const tuple_b_t& b);

template <typename tuple_a_t, typename tuple_b_t, size_t... Powers>
constexpr auto generate_result_coefficients(const tuple_a_t& a, const tuple_b_t& b, std::index_sequence<Powers...>);

template <size_t Power, typename tuple_a_t, typename tuple_b_t>
constexpr auto compute_coefficient_for_power(const tuple_a_t& a, const tuple_b_t& b);

template <size_t Power, typename tuple_a_t, typename tuple_b_t, size_t... Is>
constexpr auto compute_coefficient_impl(const tuple_a_t a, const tuple_b_t b, std::index_sequence<Is...>);

template <size_t Power, size_t I, size_t J, typename tuple_a_t, typename tuple_b_t>
constexpr auto add_if_power_matches(const tuple_a_t a, const tuple_b_t b);

template <size_t Power, size_t I, typename tuple_a_t, typename tuple_b_t, size_t... Js>
constexpr auto compute_coefficient_impl_2(const tuple_a_t a, const tuple_b_t b, std::index_sequence<Js...>);

template <typename F, typename... tuples_t>
constexpr auto apply_elementwise(const F& f, const tuples_t&... tuples)
{
    constexpr auto size = std::tuple_size_v<std::decay_t<std::tuple_element_t<0, std::tuple<tuples_t...>>>>;
    return apply_elementwise_impl(f, std::make_index_sequence<size>{}, tuples...);
}

template <size_t Is, typename F, typename... tuples_t>
constexpr auto apply_elementwise_impl_one(const F& f, const tuples_t&... tuples)
{
    return std::apply(f, std::forward_as_tuple(std::get<Is>(tuples)...));
}

template <typename F, size_t... Is, typename... tuples_t>
constexpr auto apply_elementwise_impl(const F& f, std::index_sequence<Is...>, const tuples_t&... tuples)
{
    return std::make_tuple(apply_elementwise_impl_one<Is>(f, tuples...)...);
}

template <size_t N, typename T>
constexpr auto fill_tuple(T value)
{
    return [=]<size_t... Is>(std::index_sequence<Is...>)
    {
        return std::make_tuple(((void)Is, value)...);
    }(std::make_index_sequence<N>{});
}

template <typename func_t, typename... As, typename... Bs>
constexpr auto merge_tuples_t_equal(func_t func, std::tuple<As...> a, std::tuple<Bs...> b)
{
    static_assert(sizeof...(As) == sizeof...(Bs));
    return apply_elementwise(func, a, b);
}

template <typename func_t, typename... As, typename... Bs>
constexpr auto merge_tuples_t(func_t func, std::tuple<As...> a, std::tuple<Bs...> b)
{
    if constexpr (sizeof...(As) == sizeof...(Bs))
    {
        return merge_tuples_t_equal(func, a, b);
    }
    else if constexpr (sizeof...(As) > sizeof...(Bs))
    {
        using value_t = std::remove_cvref_t<decltype(std::get<0>(a))>::value_t;
        return merge_tuples_t_equal(func, a, std::tuple_cat(b, fill_tuple<sizeof...(As) - sizeof...(Bs)>(cv<value_t{ 0 }>)));
    }
    else if constexpr (sizeof...(As) < sizeof...(Bs))
    {
        using value_t = std::remove_cvref_t<decltype(std::get<0>(a))>::value_t;
        return merge_tuples_t_equal(func, std::tuple_cat(a, fill_tuple<sizeof...(Bs) - sizeof...(As)>(cv<value_t{ 0 }>)), b);
    }
}

template <typename... As, typename... Bs>
constexpr auto add_tuples(const std::tuple<As...>& a, const std::tuple<Bs...>& b)
{
    constexpr auto opts = options<no_tag{}, cv<mixin_options::callable>>{};
    constexpr auto add =
        cv<[](const auto&... args)
           {
               return (args + ...);
           },
           opts>;
    return merge_tuples_t(add, a, b);
}

template <typename... As, typename... Bs>
constexpr auto sub_tuples(const std::tuple<As...>& a, const std::tuple<Bs...>& b)
{
    constexpr auto opts = options<no_tag{}, cv<mixin_options::callable>>{};
    constexpr auto sub =
        cv<[](const auto&... args)
           {
               return (args - ...);
           },
           opts>;
    return merge_tuples_t(sub, a, b);
}

template <typename... As, typename... Bs>
constexpr auto mul_tuples(std::tuple<As...> a, std::tuple<Bs...> b)
{
    return multiply_coefficients_pure(a, b);
}

template <typename... As, typename... Bs>
constexpr auto div_tuples(std::tuple<As...> a, std::tuple<Bs...> b)
{
    constexpr auto opts = options<no_tag{}, cv<mixin_options::callable>>{};
    auto divide =
        cv<[](auto a, auto b)
           {
               return a / b;
           },
           opts>;
    constexpr auto result =
        cross_merge_tuples_t_impl<0>(divide, a, b, std::make_index_sequence<sizeof...(As)>{}, std::make_index_sequence<sizeof...(Bs)>{});
}

template <typename tuple_a_t, typename tuple_b_t>
constexpr auto multiply_coefficients_pure(const tuple_a_t& a, const tuple_b_t& b)
{
    constexpr auto size_a      = std::tuple_size_v<tuple_a_t>;
    constexpr auto size_b      = std::tuple_size_v<tuple_b_t>;
    constexpr auto result_size = size_a + size_b - 1;

    return generate_result_coefficients(a, b, std::make_index_sequence<result_size>{});
}

template <typename tuple_a_t, typename tuple_b_t, size_t... Powers>
constexpr auto generate_result_coefficients(const tuple_a_t& a, const tuple_b_t& b, std::index_sequence<Powers...>)
{
    return std::make_tuple(compute_coefficient_for_power<Powers>(a, b)...);
}

template <size_t Power, typename tuple_a_t, typename tuple_b_t>
constexpr auto compute_coefficient_for_power(const tuple_a_t& a, const tuple_b_t& b)
{
    constexpr auto size_a = std::tuple_size_v<tuple_a_t>;

    return compute_coefficient_impl<Power>(a, b, std::make_index_sequence<size_a>{});
}

template <size_t Power, typename tuple_a_t, typename tuple_b_t, size_t... Is>
constexpr auto compute_coefficient_impl(const tuple_a_t a, const tuple_b_t b, std::index_sequence<Is...>)
{
    constexpr auto size_b = std::tuple_size_v<tuple_b_t>;
    return (compute_coefficient_impl_2<Power, Is>(a, b, std::make_index_sequence<size_b>{}) + ...);
}

template <size_t Power, size_t I, typename tuple_a_t, typename tuple_b_t, size_t... Js>
constexpr auto compute_coefficient_impl_2(const tuple_a_t a, const tuple_b_t b, std::index_sequence<Js...>)
{
    // Sum all products where i+j = Power
    return (add_if_power_matches<Power, I, Js>(a, b) + ...);
}

template <size_t Power, size_t I, size_t J, typename tuple_a_t, typename tuple_b_t>
constexpr auto add_if_power_matches(const tuple_a_t a, const tuple_b_t b)
{
    if constexpr (I + J == Power)
    {
        return std::get<I>(a) * std::get<J>(b);
    }
    else
    {
        using result_t        = std::remove_cvref_t<decltype(std::get<I>(a) * std::get<J>(b))>;
        constexpr auto result = cv<result_t{}>;
        // print_vals<'b', Power, I, J, I + J == Power, result.get()>();
        return result;
    }
}

} // namespace crv