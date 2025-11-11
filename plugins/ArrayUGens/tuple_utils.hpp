#pragma once

#include <array>
#include <cassert>
#include <tuple>
#include <type_traits>

namespace phs
{

// Base case - we've checked all tuple indices
template <std::size_t I, typename tuple_t, typename F, typename... args_t>
constexpr auto apply_filtered_impl(const tuple_t&, const std::array<std::size_t, 0>&, F&& f, args_t&&... args)
{
    return f(std::forward<args_t>(args)...);
}

// Recursive case - check if current index matches any in our array
template <
    std::size_t tuple_index = 0, size_t index = 0, typename tuple_t, typename F, typename TF, std::size_t indices_count, typename... args_t>
constexpr auto apply_filtered_impl(
    const tuple_t& t, const std::array<std::size_t, indices_count>& indices, F&& f, TF&& then_f, args_t&&... args)
{
    if constexpr (index >= indices_count)
    {
        // We've processed all possible indices, apply the function
        if constexpr (std::is_invocable_v<F, args_t...>)
        {
            return then_f(f(std::forward<args_t>(args)...));
        }
        else
        {
            static_assert(false && "Function is not invocable with the selected arguments");
        }
    }
    else
    {
        if (tuple_index == indices[index])
        {
            return apply_filtered_impl<0, index + 1>(
                t, indices, std::forward<F>(f), std::forward<TF>(then_f), std::forward<args_t>(args)..., std::get<tuple_index>(t));
        }
        else
        {
            // No match, skip this element
            if constexpr (tuple_index + 1 >= std::tuple_size_v<tuple_t>)
            {
                // assert(false && "Index out of bounds in apply_filtered_impl");
                // return std::void_t<>();
            }
            else
            {
                // Continue to next tuple index
                return apply_filtered_impl<tuple_index + 1, index>(
                    t, indices, std::forward<F>(f), std::forward<TF>(then_f), std::forward<args_t>(args)...);
            }
        }
    }
}

template <typename F, typename tuple_t, std::size_t N>
constexpr auto apply_filtered(const tuple_t& t, const std::array<std::size_t, N>& indices, F&& f, auto&& then_f)
{
    return apply_filtered_impl(t, indices, std::forward<F>(f), std::forward<decltype(then_f)>(then_f));
}

// Helper to check if a node ID is already in a tuple
template <uid target_id, typename... node_types_t>
constexpr auto tuple_contains_id(const std::tuple<node_types_t...>&) -> bool
{
    return ((node_types_t::id == target_id) || ...);
}

template <typename T, typename... Ts>
constexpr auto tuple_contains_id(T target, const std::tuple<Ts...>& nodes)
{
    return std::apply(
        [&](auto... nodes)
        {
            constexpr auto all = [](auto t, auto... ns)
            {
                return ((t.id == ns.id) || ...);
            };
            return apply_values<all>(target, nodes...);
        },
        nodes);
}

// Helper to add a node to tuple only if not already present
template <typename node_type_t, typename current_tuple_t>
constexpr auto add_if_unique(current_tuple_t current, node_type_t target)
{
    if constexpr (tuple_contains_id(target, current))
    {
        return current;
    }
    else
    {
        return std::tuple_cat(current, std::make_tuple(target));
    }
}

} // namespace phs