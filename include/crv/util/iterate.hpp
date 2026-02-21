#pragma once

#include <crv/basic_types.hpp>
#include <crv/compile_time_values.hpp>

#include <cstddef>
#include <utility>

namespace crv
{

// Helper to reverse parameter packs
template <size_t... Is>
constexpr auto reverse_sequence(std::index_sequence<Is...>)
{
    constexpr size_t N = sizeof...(Is);
    return std::index_sequence<(N - 1 - Is)...>{};
}

template <size_t... Steps>
constexpr auto reverse_steps()
{
    constexpr size_t N             = sizeof...(Steps);
    constexpr size_t steps_array[] = { Steps... };
    return []<size_t... Is>(std::index_sequence<Is...>)
    {
        return std::index_sequence<steps_array[sizeof...(Steps) - 1 - Is]...>{};
    }(std::make_index_sequence<N>{});
}

template <typename func_t>
constexpr auto reversed(func_t function)
{
    return [function](auto&&... args)
    {
        return [&]<size_t... Is>(std::index_sequence<Is...>)
        {
            constexpr size_t N = sizeof...(args);
            auto arg_tuple     = std::forward_as_tuple(std ::forward<decltype(args)>(args)...);
            // Actually reverse the order: N-1-Is instead of Is
            return function(std::get<N - 1 - Is>(std::move(arg_tuple))...);
        }(std::make_index_sequence<sizeof...(args)>{});
    };
}
template <size_t Steps, size_t... OtherSteps, typename F>
constexpr auto iterated(F&& function)
{
    if constexpr (sizeof...(OtherSteps) == 0)
    {
        return [function = std::forward<F>(function)](auto... args)
        {
            return [&]<size_t... Is>(std::index_sequence<Is...>)
            {
                return function.template operator()<Is...>(std::forward<decltype(args)>(args)...);
            }(std::make_index_sequence<Steps>{});
        };
    }
    else
    {
        return [function = std::forward<F>(function)](auto... args)
        {
            return [&]<size_t... Is>(std::index_sequence<Is...>)
            {
                auto inner_func = function.template operator()<Is...>(std::forward<decltype(args)>(args)...);
                return iterated<OtherSteps...>(std::forward<decltype(inner_func)>(inner_func));
            }(std::make_index_sequence<Steps>{});
        };
    }
}

// Internal implementation with original order
template <size_t First, size_t... Rest, typename F>
__attribute__((always_inline, flatten)) constexpr void iterated_call_impl(F&& function)
{
    if constexpr (sizeof...(Rest) == 0)
    {
        // Base case: single dimension, call function with each cv<> value
        [&]<size_t... Is>(std::index_sequence<Is...>)
        {
            (function(cv<Is>), ...);
        }(std::make_index_sequence<First>{});
    }
    else
    {
        // Recursive case: iterate through first dimension, recurse for rest
        [&]<size_t... Is>(std::index_sequence<Is...>)
        {
            (
                [&]()
                {
                    iterated_call_impl<Rest...>(
                        [&](auto... rest_cvs)
                        {
                            function(rest_cvs..., cv<Is>);
                        });
                }(),
                ...);
        }(std::make_index_sequence<First>{});
    }
}

// Version that calls a function with cv<> values for each dimension index (with reversed steps)
template <size_t... Steps, typename F>
__attribute__((always_inline, flatten)) constexpr void iterated_call(F&& function)
{
    // Reverse the steps for better memory layout
    []<size_t... ReversedSteps>(std::index_sequence<ReversedSteps...>, F&& func)
    {
        iterated_call_impl<ReversedSteps...>(std::forward<F>(func));
    }(reverse_steps<Steps...>(), std::forward<F>(function));
}

// Helper for flattening nested results from iterated()
template <typename T>
constexpr auto flatten_result(T&& result)
{
    if constexpr (std::is_invocable_v<T>)
    {
        // It's a callable, call it and flatten the result
        return flatten_result(result());
    }
    else
    {
        // It's a value, return as-is
        return result;
    }
}

// Utility 1: Create a flat type_t with all results from iterated() iteration
template <typename type_t, size_t... Steps, typename F>
constexpr auto iterated_flat(F&& function)
{
    // Use existing iterated function to get nested structure
    auto nested_result = iterated<Steps...>(std::forward<F>(function));

    // For now, return conceptual structure
    // In practice, you'd need to recursively extract all values from nested_result
    // and flatten them into a single type_t{...}

    // @TODO: implement actual flattening logic
    return type_t{ /* flattened results would go here */ };
}

// Utility 2: Create a nested type_t structure matching iteration dimensions
template <typename type_t, size_t... Steps, typename F>
__attribute__((always_inline, flatten)) constexpr auto iterated_make(F&& function)
{
    type_t result{};
    iterated_call<Steps...>(
        [&](auto i, auto j)
        {
            result.set(i, j, function.template operator()<i, j>());
        });
    return result;

    // if constexpr (sizeof...(Steps) == 2)
    // {
    //     // 2D case - direct unroll for common 4x4 case
    //     type_t result{};

    //     // Get the step values at compile time
    //     constexpr auto step_tuple = std::make_tuple(Steps...);
    //     constexpr size_t rows     = std::get<0>(step_tuple);
    //     constexpr size_t cols     = std::get<1>(step_tuple);

    //     if constexpr (false && rows == 4 && cols == 4)
    //     {
    //         // Fully unrolled 4x4 case for maximum performance
    //         result.set(cv<0>, cv<0>, function.template operator()<0, 0>());
    //         result.set(cv<0>, cv<1>, function.template operator()<0, 1>());
    //         result.set(cv<0>, cv<2>, function.template operator()<0, 2>());
    //         result.set(cv<0>, cv<3>, function.template operator()<0, 3>());

    //         result.set(cv<1>, cv<0>, function.template operator()<1, 0>());
    //         result.set(cv<1>, cv<1>, function.template operator()<1, 1>());
    //         result.set(cv<1>, cv<2>, function.template operator()<1, 2>());
    //         result.set(cv<1>, cv<3>, function.template operator()<1, 3>());

    //         result.set(cv<2>, cv<0>, function.template operator()<2, 0>());
    //         result.set(cv<2>, cv<1>, function.template operator()<2, 1>());
    //         result.set(cv<2>, cv<2>, function.template operator()<2, 2>());
    //         result.set(cv<2>, cv<3>, function.template operator()<2, 3>());

    //         result.set(cv<3>, cv<0>, function.template operator()<3, 0>());
    //         result.set(cv<3>, cv<1>, function.template operator()<3, 1>());
    //         result.set(cv<3>, cv<2>, function.template operator()<3, 2>());
    //         result.set(cv<3>, cv<3>, function.template operator()<3, 3>());
    //     }
    //     else
    //     {
    //         // Fall back to iterated_call for other sizes
    //     }
    //     return result;
    // }
    // else if constexpr (sizeof...(Steps) == 1)
    // {
    //     // Single dimension case
    //     constexpr size_t size = (Steps * ...);
    //     return [&]<size_t... Is>(std::index_sequence<Is...>)
    //     {
    //         // For 1D simd::block, create single row
    //         return type_t{ { function.template operator()<Is>()... } };
    //     }(std::make_index_sequence<size>{});
    // }
    // else
    // {
    //     // Multi-dimensional - recursive case
    //     return [&]<size_t First, size_t... Rest>()
    //     {
    //         return [&]<size_t... Is>(std::index_sequence<Is...>)
    //         {
    //             return type_t{ iterated_make<type_t, Rest...>(
    //                 [&]<size_t... Js>()
    //                 {
    //                     return function.template operator()<Is, Js...>();
    //                 })... };
    //         }(std::make_index_sequence<First>{});
    //     }.template operator()<Steps...>();
    // }
}

} // namespace crv