#pragma once

#include "node_syntax.hpp"
#include <graph/digraph.hpp>

using namespace phs;

template <auto options>
struct apply_shape_visitor
{
    template <typename T>
        requires(digraph::is_node_with_options<T>)
    auto operator()(T value, auto... inputs) const
    {
        return value.template make<options>();
    }

    template <typename T>
        requires(!digraph::is_node_with_options<T>)
    auto operator()(T value, auto...) const
    {
        return value;
    }
};

template <size_t rows, size_t cols, typename inputs_tuple_t>
struct graph_visitor
{
    inputs_tuple_t inputs;
    size_t row_offset;
    size_t col_offset;

    // Position input handling
    auto operator()(nodes::is_cursor_input_tag auto) const
    {
        return cursor::make(cv<rows>, cv<cols>, row_offset, col_offset);
    }

    // Input node with index
    auto operator()(is_input_token auto node) const -> decltype(auto)
    {
        constexpr size_t index = decltype(node)::index;
        return std::get<index>(inputs);
    }

    // Named input node with tag_spec
    auto operator()(is_tag_spec auto spec) const -> decltype(auto)
    {
        return inputs[spec];
    }

    // Operation node - handle custom ops that have operator()
    template <typename func_t, typename... inputs_t>
        requires(std::is_invocable_v<std::remove_cvref_t<func_t>, inputs_t...>)
    auto operator()(func_t&& value, inputs_t&&... input_values) const
    {
        return value(std::forward<decltype(input_values)>(input_values)...);
    }

    // Everything else - constants and values
    template <typename value_t, typename... inputs_t>
        requires(!std::is_invocable_v<std::remove_cvref_t<value_t>, inputs_t...>)
    auto operator()(value_t value, inputs_t... input_values) const
    {
        static_assert(sizeof...(input_values) == 0, "Unhandled node type in graph processing");
        if constexpr (sizeof...(input_values) > 0)
        {
            value(input_values...); // An error here indicates that the function at this node can't be called with the arguments being passed!
        }
        return value;
    }
};

template <auto rows, auto cols>
constexpr auto with_shape(auto&& g)
{
    using option_t         = properties<props::rows, props::cols>;
    constexpr auto options = option_t::make(rows, cols);
    return visit_flow_transform(apply_shape_visitor<options>{}, std::forward<decltype(g)>(g));
}
