#pragma once

#include <graph_processing.hpp>

#include <tuple>
#include <type_traits>
#include <utility>

template <typename TupleA, typename TupleB>
constexpr auto multiply_coefficients_pure(const TupleA& a, const TupleB& b);

template <typename TupleA, typename TupleB, size_t... Powers>
constexpr auto generate_result_coefficients(const TupleA& a, const TupleB& b, std::index_sequence<Powers...>);

template <size_t Power, typename TupleA, typename TupleB>
constexpr auto compute_coefficient_for_power(const TupleA& a, const TupleB& b);

template <size_t Power, typename TupleA, typename TupleB, size_t... Is>
constexpr auto compute_coefficient_impl(const TupleA a, const TupleB b, std::index_sequence<Is...>);

template <size_t Power, size_t I, size_t J, typename TupleA, typename TupleB>
constexpr auto add_if_power_matches(const TupleA a, const TupleB b);

template <size_t Power, size_t I, typename TupleA, typename TupleB, size_t... Js>
constexpr auto compute_coefficient_impl_2(const TupleA a, const TupleB b, std::index_sequence<Js...>);
template <typename F, typename... Tuples>
constexpr auto apply_elementwise(const F& f, const Tuples&... tuples)
{
    constexpr auto size = std::tuple_size_v<std::decay_t<std::tuple_element_t<0, std::tuple<Tuples...>>>>;
    return apply_elementwise_impl(f, std::make_index_sequence<size>{}, tuples...);
}

template <size_t Is, typename F, typename... Tuples>
constexpr auto apply_elementwise_impl_one(const F& f, const Tuples&... tuples)
{
    return std::apply(f, std::forward_as_tuple(std::get<Is>(tuples)...));
}

template <typename F, size_t... Is, typename... Tuples>
constexpr auto apply_elementwise_impl(const F& f, std::index_sequence<Is...>, const Tuples&... tuples)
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

template <typename Func, typename... As, typename... Bs>
constexpr auto merge_tuples_equal(Func func, std::tuple<As...> a, std::tuple<Bs...> b)
{
    static_assert(sizeof...(As) == sizeof...(Bs));
    return apply_elementwise(func, a, b);
}

template <typename Func, typename... As, typename... Bs>
constexpr auto merge_tuples(Func func, std::tuple<As...> a, std::tuple<Bs...> b)
{
    if constexpr (sizeof...(As) == sizeof...(Bs))
    {
        return merge_tuples_equal(func, a, b);
    }
    else if constexpr (sizeof...(As) > sizeof...(Bs))
    {
        using ValueT = std::remove_cvref_t<decltype(std::get<0>(a))>::value_t;
        return merge_tuples_equal(func, a, std::tuple_cat(b, fill_tuple<sizeof...(As) - sizeof...(Bs)>(cv<ValueT{ 0 }>)));
    }
    else if constexpr (sizeof...(As) < sizeof...(Bs))
    {
        using ValueT = std::remove_cvref_t<decltype(std::get<0>(a))>::value_t;
        return merge_tuples_equal(func, std::tuple_cat(a, fill_tuple<sizeof...(Bs) - sizeof...(As)>(cv<ValueT{ 0 }>)), b);
    }
}

template <typename... As, typename... Bs>
constexpr auto add_tuples(const std::tuple<As...>& a, const std::tuple<Bs...>& b)
{
    constexpr auto callable_opts = options<no_tag{}, cv<mixin_options::callable>>{};
    constexpr auto add =
        cv<[](const auto&... args)
           {
               return (args + ...);
           },
           callable_opts>;
    return merge_tuples(add, a, b);
}

template <typename... As, typename... Bs>
constexpr auto sub_tuples(const std::tuple<As...>& a, const std::tuple<Bs...>& b)
{
    constexpr auto callable_opts = options<no_tag{}, cv<mixin_options::callable>>{};
    constexpr auto sub =
        cv<[](const auto&... args)
           {
               return (args - ...);
           },
           callable_opts>;
    return merge_tuples(sub, a, b);
}

template <typename... As, typename... Bs>
constexpr auto mul_tuples(std::tuple<As...> a, std::tuple<Bs...> b)
{
    constexpr auto callable_opts = options<no_tag{}, cv<mixin_options::callable>>{};
    auto multiply =
        cv<[](auto a, auto b)
           {
               return a * b;
           },
           callable_opts>;
    return multiply_coefficients_pure(a, b);
}

template <typename... As, typename... Bs>
constexpr auto div_tuples(std::tuple<As...> a, std::tuple<Bs...> b)
{
    constexpr auto callable_opts = options<no_tag{}, cv<mixin_options::callable>>{};
    auto divide =
        cv<[](auto a, auto b)
           {
               return a / b;
           },
           callable_opts>;
    constexpr auto result = cross_merge_tuples_impl<0>(divide, a, b, std::make_index_sequence<sizeof...(As)>{}, std::make_index_sequence<sizeof...(Bs)>{});
}

template <typename TupleA, typename TupleB>
constexpr auto multiply_coefficients_pure(const TupleA& a, const TupleB& b)
{
    constexpr auto size_a      = std::tuple_size_v<TupleA>;
    constexpr auto size_b      = std::tuple_size_v<TupleB>;
    constexpr auto result_size = size_a + size_b - 1;

    return generate_result_coefficients(a, b, std::make_index_sequence<result_size>{});
}

template <typename TupleA, typename TupleB, size_t... Powers>
constexpr auto generate_result_coefficients(const TupleA& a, const TupleB& b, std::index_sequence<Powers...>)
{
    return std::make_tuple(compute_coefficient_for_power<Powers>(a, b)...);
}

template <size_t Power, typename TupleA, typename TupleB>
constexpr auto compute_coefficient_for_power(const TupleA& a, const TupleB& b)
{
    constexpr auto size_a = std::tuple_size_v<TupleA>;

    return compute_coefficient_impl<Power>(a, b, std::make_index_sequence<size_a>{});
}

template <size_t Power, typename TupleA, typename TupleB, size_t... Is>
constexpr auto compute_coefficient_impl(const TupleA a, const TupleB b, std::index_sequence<Is...>)
{
    constexpr auto size_b = std::tuple_size_v<TupleB>;
    return (compute_coefficient_impl_2<Power, Is>(a, b, std::make_index_sequence<size_b>{}) + ...);
}

template <size_t Power, size_t I, typename TupleA, typename TupleB, size_t... Js>
constexpr auto compute_coefficient_impl_2(const TupleA a, const TupleB b, std::index_sequence<Js...>)
{
    // Sum all products where i+j = Power
    return (add_if_power_matches<Power, I, Js>(a, b) + ...);
}

template <size_t Power, size_t I, size_t J, typename TupleA, typename TupleB>
constexpr auto add_if_power_matches(const TupleA a, const TupleB b)
{
    if constexpr (I + J == Power)
    {
        return std::get<I>(a) * std::get<J>(b);
    }
    else
    {
        using ResultT         = std::remove_cvref_t<decltype(std::get<I>(a) * std::get<J>(b))>;
        constexpr auto result = cv<ResultT{}>;
        // print_vals<'b', Power, I, J, I + J == Power, result.get()>();
        return result;
    }
}

inline void static_test_2()
{
    constexpr auto a = std::make_tuple(cv<0.0>, cv<1.0>);
    constexpr auto b = std::make_tuple(cv<3.0>, cv<5.0>);

    auto c = add_tuples(a, b);
    static_assert(is_constant_value<decltype(std::get<0>(c))>);

    auto d = multiply_coefficients_pure(std::make_tuple(cv<1.0>, cv<2.0>, cv<3.0>), std::make_tuple(cv<4.0>, cv<5.0>, cv<6.0>));
    static_assert(std::tuple_size_v<decltype(d)> == 5);
    static_assert(is_constant_value<decltype(std::get<0>(d))>);

    // TODO: Fix polynomial multiplication - currently broken
    // static_assert(4.0 == std::get<0>(d));
    using T = decltype(cv<3.0> * cv<1.0>);

    constexpr auto t  = T{};
    constexpr auto a1 = std::make_tuple(cv<1.0>, cv<2.0>);
    constexpr auto b1 = std::make_tuple(cv<3.0>, cv<4.0>);
    auto result       = multiply_coefficients_pure(a1, b1);

    // TODO: Fix polynomial multiplication - currently broken
    // static_assert(3.0 == std::get<0>(result));
    // static_assert(10.0 == std::get<1>(result));
    // static_assert(8.0 == std::get<2>(result));
}
