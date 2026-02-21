#pragma once

#include <crv/basic_types.hpp>
#include <crv/graph/digraph.hpp>
#include <crv/node_syntax.hpp>

namespace crv
{

template <auto options>
struct apply_options
{
    template <typename T>
        requires(digraph::is_node_with_options<T>)
    constexpr auto operator()(T value, auto...) const
    {
        return value.template make<options>();
    }

    template <typename T>
        requires(!digraph::is_node_with_options<T>)
    constexpr auto operator()(T value, auto...) const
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

    // Operation node
    template <typename func_t, typename... inputs_t>
        requires(std::is_invocable_v<std::remove_cvref_t<func_t>, inputs_t...>)
    auto operator()(func_t& value, inputs_t&&... input_values) const
    {
        return value(fwd(input_values)...);
    }

    // Everything else - constants and values
    template <typename value_t, is_no_state... states>
    auto operator()(value_t value, states...) const
        requires(!requires { value(); })
    {
        // static_assert(sizeof...(input_values) == 0, "Unhandled node type in graph processing");
        // if constexpr (sizeof...(input_values) > 0)
        // {
        //     value(input_values...); // An error here indicates that the function at this node can't be called with the arguments being
        //     passed!
        // }
        return value;
    }
};

template <size_t rows, size_t cols, typename inputs_tuple_t>
struct stateful_graph_visitor
{
    inputs_tuple_t inputs;
    size_t row_offset;
    size_t col_offset;

    // Position input handling
    auto operator()(nodes::is_cursor_input_tag auto, no_state) const
    {
        return std::tuple{ cursor::make(cv<rows>, cv<cols>, row_offset, col_offset), no_state_v };
    }

    // Input node with index
    auto operator()(is_input_token auto node, no_state) const -> decltype(auto)
    {
        constexpr size_t index = decltype(node)::index;
        return std::tuple{ std::get<index>(inputs), no_state_v };
    }

    // Named input node with tag_spec
    auto operator()(is_tag_spec auto spec, no_state) const -> decltype(auto)
    {
        return std::tuple{ inputs[spec], no_state_v };
    }

    // Stateless node: dont pass in empty state, and send and empty state back
    template <typename func_t, typename... inputs_t>
    auto operator()(func_t& value, no_state, inputs_t&&... input_values) const
        requires(requires { value(fwd(input_values)...); })
    {
        auto&& result = value(fwd(input_values)...);
        return std::tuple{ fwd(result), no_state_v };
    }

    // Operation node
    template <typename func_t, typename... inputs_t>
    auto operator()(func_t& value, inputs_t&&... input_values) const
        requires(requires { value(fwd(input_values)...); })
    {
        return value(fwd(input_values)...);
    }

    // Every other non-callable: constants and values
    template <typename value_t, is_no_state... states_t>
    auto operator()(value_t value, states_t...) const
        requires(!requires { value(); })
    {
        return std::tuple{ value, no_state_v };
    }
};

constexpr auto initial_state_visitor = [](auto node, auto... inputs)
{
    if constexpr (requires { node.initial_state(inputs...); })
    {
        return node.initial_state(inputs...);
    }
    else
    {
        return no_state_v;
    }
};

template <auto rows, auto cols>
constexpr auto with_options(auto&& g)
{
    using option_t         = properties<props::rows, props::cols>;
    constexpr auto options = option_t::make(rows, cols);
    return visit_fold_transform(apply_options<options>{}, std::forward<decltype(g)>(g));
}

} // namespace crv