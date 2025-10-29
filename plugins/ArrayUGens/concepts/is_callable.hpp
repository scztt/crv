#pragma once

#include <concepts>
#include <tuple>
#include <utility>

// -- a sink that can bind to both lvalues and rvalues, but only to object types
// (avoids some “poison pill” constraints on certain call operators)
struct any_lref
{
    template <class T>
        requires(!std::is_void_v<T>)
    constexpr operator T&() const noexcept; // NOLINT
};

struct any_rref
{
    template <class T>
        requires(!std::is_void_v<T>)
    constexpr operator T&&() const noexcept; // NOLINT
};

// Pack builder for N arguments alternating & / && to match ref-qualified operator()s
template <std::size_t... I>
constexpr auto make_any_args(std::index_sequence<I...>) -> std::tuple<std::conditional_t<(I % 2 == 0), any_lref, any_rref>...>;

template <std::size_t N>
using any_args_t = decltype(make_any_args(std::make_index_sequence<N>{}));

// Test “is invocable with N arbitrary args” WITHOUT std::invocable/libc++ machinery.
template <class F, std::size_t N>
constexpr bool invocable_with_n()
{
    return []<std::size_t... I>(std::index_sequence<I...>) -> bool
    {
        // Use a requires-expression to avoid the __builtin_invoke path.
        return requires(F&& f, std::tuple_element_t<I, any_args_t<N>>... xs) {
            { std::forward<F>(f)(static_cast<std::tuple_element_t<I, any_args_t<N>>>(xs)...) };
        };
    }(std::make_index_sequence<N>{});
}

// Final concept: true if there exists SOME arity in 0..Max that matches.
template <class F, std::size_t Max = 8>
concept has_call_operator_any = invocable_with_n<F, 0>() || invocable_with_n<F, 1>() || invocable_with_n<F, 2>() || invocable_with_n<F, 3>() || invocable_with_n<F, 4>() || invocable_with_n<F, 5>() || invocable_with_n<F, 6>() || invocable_with_n<F, 7>() || invocable_with_n<F, Max>();
