#pragma once

#include "basic_types.hpp"
#include "compile_time_values.hpp"

#include <cstddef>
#include <utility>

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

// Version that calls a function with cv<> values for each dimension index
template <size_t... Steps, typename F>
constexpr void iterated_call(F&& function)
{
    // Use a helper to recursively build and execute the calls
    [&]<size_t First, size_t... Rest>()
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
                        iterated_call<Rest...>(
                            [&](auto... rest_cvs)
                            {
                                function(cv<Is>, rest_cvs...);
                            });
                    }(),
                    ...);
            }(std::make_index_sequence<First>{});
        }
    }.template operator()<Steps...>();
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
constexpr auto iterated_make(F&& function)
{
    if constexpr (sizeof...(Steps) == 2)
    {
        // 2D case - use iterated_call to build simd_block
        type_t result{};
        iterated_call<Steps...>(
            [&](auto i, auto j)
            {
                result.set(i, j, function.template operator()<i, j>());
            });
        return result;
    }
    else if constexpr (sizeof...(Steps) == 1)
    {
        // Single dimension case
        constexpr size_t size = (Steps * ...);
        return [&]<size_t... Is>(std::index_sequence<Is...>)
        {
            // For 1D simd_block, create single row
            return type_t{ { function.template operator()<Is>()... } };
        }(std::make_index_sequence<size>{});
    }
    else
    {
        // Multi-dimensional - recursive case
        return [&]<size_t First, size_t... Rest>()
        {
            return [&]<size_t... Is>(std::index_sequence<Is...>)
            {
                return type_t{ iterated_make<type_t, Rest...>(
                    [&]<size_t... Js>()
                    {
                        return function.template operator()<Is, Js...>();
                    })... };
            }(std::make_index_sequence<First>{});
        }.template operator()<Steps...>();
    }
}
