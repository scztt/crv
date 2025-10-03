#pragma once

#include <array>
#include <cassert>
#include <optional>
#include <tuple>
#include <type_traits>

// Base case - we've checked all tuple indices
template <std::size_t I, typename Tuple, typename F, typename... Args>
constexpr auto apply_filtered_impl(const Tuple&, const std::array<std::size_t, 0>&, F&& f, Args&&... args)
{
    return f(std::forward<Args>(args)...);
}

// Recursive case - check if current index matches any in our array
template <std::size_t TupleI = 0, size_t IndexI = 0, typename Tuple, typename F, typename TF, std::size_t IndicesCount, typename... Args>
constexpr auto apply_filtered_impl(const Tuple& t, const std::array<std::size_t, IndicesCount>& indices, F&& f, TF&& then_f, Args&&... args)
{
    if constexpr (IndexI >= IndicesCount)
    {
        // We've processed all possible indices, apply the function
        if constexpr (std::is_invocable_v<F, Args...>)
        {
            return then_f(f(std::forward<Args>(args)...));
        }
        else
        {
            static_assert(false && "Function is not invocable with the selected arguments");
        }
    }
    else
    {
        if (TupleI == indices[IndexI])
        {
            return apply_filtered_impl<0, IndexI + 1>(t, indices, std::forward<F>(f), std::forward<TF>(then_f), std::forward<Args>(args)..., std::get<TupleI>(t));
        }
        else
        {
            // No match, skip this element
            if constexpr (TupleI + 1 >= std::tuple_size_v<Tuple>)
            {
                // assert(false && "Index out of bounds in apply_filtered_impl");
                // return std::void_t<>();
            }
            else
            {
                // Continue to next tuple index
                return apply_filtered_impl<TupleI + 1, IndexI>(t, indices, std::forward<F>(f), std::forward<TF>(then_f), std::forward<Args>(args)...);
            }
        }
    }
}

template <typename F, typename Tuple, std::size_t N>
constexpr auto apply_filtered(const Tuple& t, const std::array<std::size_t, N>& indices, F&& f, auto&& then_f)
{
    return apply_filtered_impl(t, indices, std::forward<F>(f), std::forward<decltype(then_f)>(then_f));
}
