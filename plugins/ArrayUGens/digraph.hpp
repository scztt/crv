#pragma once

//
// DIGRAPH - Constexpr Directed Graph Library
//
// A compile-time directed graph library featuring:
// - Generic Node container with automatic ID generation
// - Unlimited input support for all operations
// - Constexpr graph analysis and transformation
// - Lazy evaluation visitor pattern
// - Parallel graph generation for metadata
//

#include "compile_time_values.hpp"
#include "counter.hpp"
#include "hash_fold.hpp"
#include "tuple_utils.hpp"
#include "type_lookup.hpp"

#include <cassert>
#include <iostream>
#include <tuple>
#include <type_traits>
#include <utility>

namespace digraph
{

using Id = decltype(unique_id<void>());

template <auto Value, Id... Inputs>
struct Node;

namespace detail
{
// Helper to check if a node ID is already in a tuple
template <Id target_id, typename... NodeTypes>
constexpr bool tuple_contains_id(const std::tuple<NodeTypes...>&)
{
    return ((NodeTypes::id == target_id) || ...);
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
template <typename NodeType, typename CurrentTuple>
constexpr auto add_if_unique(CurrentTuple current, NodeType target)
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

// Forward declaration for recursive dependency collection
template <typename NodeType, typename VisitedTuple>
constexpr auto collect_deps_with_visited(NodeType output_node, VisitedTuple visited);

} // namespace detail

////////////////////////////////////////////////////////////
// CORE NODE TYPE
template <auto Value, Id... Inputs>
struct Node
{
    static constexpr auto value           = Value;
    static constexpr Id id                = hash_fold(unique_id<Node>(), Inputs...);
    static constexpr auto writer_instance = writer<id, Node>{};

    template <size_t I>
    static constexpr auto input_id    = Inputs...[I];
    static constexpr auto input_count = sizeof...(Inputs);

    constexpr Node(auto...)
    {
    }
};

// Node with mixin hash - for creating parallel graphs
template <auto Value, Id MixinHash, Id... Inputs>
struct NodeWithMixin
{
    static constexpr auto value           = Value;
    static constexpr Id id                = hash_fold(unique_id<NodeWithMixin>(), MixinHash, Inputs...);
    static constexpr auto writer_instance = writer<id, NodeWithMixin>{};

    template <size_t I>
    static constexpr auto input_id    = Inputs...[I];
    static constexpr auto input_count = sizeof...(Inputs);

    constexpr NodeWithMixin(auto...)
    {
    }
};

template <Id node_id>
using node_from_id_t = typename decltype(get(reader<node_id>{}))::type;

template <auto Value, Id... Inputs>
using node = Node<Value, Inputs...>;

constexpr auto v = cv<1>;

template <auto Value, Id... Inputs>
constexpr auto cv_node = cv<node<Value, Inputs...>{}>;

namespace detail
{
// Helper to generate reader count versions of input nodes
template <typename OutputNode, std::size_t... Is, auto Value, Id... Inputs>
constexpr auto generate_input_reader_versions(std::index_sequence<Is...>, Node<Value, Inputs...> original_node, OutputNode root_for_analysis)
{
    auto make_input_reader_version = [original_node, root_for_analysis]<std::size_t I>()
    {
        constexpr auto input_id = original_node.template input_id<I>;
        using InputType         = node_from_id_t<input_id>;
        return generate_reader_count_graph(InputType{}, root_for_analysis);
    };

    return std::make_tuple(make_input_reader_version.template operator()<Is>()...);
}

// Recursive helper to thread visited set through inputs sequentially
template <std::size_t I, std::size_t Total, typename VisitedTuple, typename NodeType>
constexpr auto collect_input_deps_recursive(NodeType output_node, VisitedTuple visited)
{
    if constexpr (I >= Total)
    {
        return visited;
    }
    else
    {

        // Process input I and recurse for the next input
        constexpr auto input_id = unwrap_value(output_node).template input_id<I>;
        using InputType         = node_from_id_t<input_id>;
        auto with_current_input = collect_deps_with_visited(InputType{}, visited);
        return collect_input_deps_recursive<I + 1, Total>(output_node, with_current_input);
    }
}

// Helper to collect dependencies from all inputs generically, threading visited set sequentially
template <typename VisitedTuple, typename NodeType>
constexpr auto collect_all_input_deps_sequential(NodeType output_node, VisitedTuple visited)
{
    constexpr auto input_count = unwrap_value(output_node).input_count;
    if constexpr (input_count == 0)
    {
        return visited;
    }
    else
    {

        return collect_input_deps_recursive<0, input_count>(output_node, visited);
    }
}
} // namespace detail

////////////////////////////////////////////////////////////
// CONSTRUCTION HELPERS

// Helper to create NodeWithMixin with input values
template <auto Value, Id MixinHash, typename... NodeTypes>
constexpr auto node_with_mixin(NodeTypes...)
{
    return NodeWithMixin<Value, MixinHash, NodeTypes::id...>{};
}

////////////////////////////////////////////////////////////
// GRAPH ANALYSIS

// Recursive dependency collection with deduplication
template <typename NodeType, typename VisitedTuple>
constexpr auto detail::collect_deps_with_visited(NodeType output_node, VisitedTuple visited)
{
    // If already visited, return current visited set
    constexpr bool visited_already = tuple_contains_id(output_node, visited);
    if constexpr (visited_already)
    {
        return visited;
    }

    if constexpr (unwrap_value(output_node).input_count == 0)
    {
        // Leaf node - add to visited
        return add_if_unique(visited, output_node);
    }
    else
    {
        // Generic case - collect dependencies from all inputs sequentially
        auto with_all_inputs = detail::collect_all_input_deps_sequential(output_node, visited);
        return add_if_unique(with_all_inputs, output_node);
    }
}

// Main entry point - collects all dependent nodes in topological order without duplicates
template <typename OutputNode>
constexpr auto collect_dependent_nodes(OutputNode output_node)
{
    return detail::collect_deps_with_visited(output_node, std::tuple{});
}

// Count how many times a node is referenced by other nodes in the graph
template <typename OutputNode>
constexpr int count_readers_for_node(Id target_id, OutputNode output_node)
{
    constexpr auto all_nodes = collect_dependent_nodes(output_node);

    auto count_in_node = []<typename NodeType>(Id target_id, NodeType) -> int
    {
        constexpr auto input_count = NodeType::input_count;
        if constexpr (input_count == 0)
        {
            return 0;
        }
        else
        {
            // Generic count using index sequence
            return [target_id]<std::size_t... Is>(std::index_sequence<Is...>) -> int
            {
                return ((NodeType::template input_id<Is> == target_id ? 1 : 0) + ...);
            }(std::make_index_sequence<input_count>{});
        }
    };

    return [&]<std::size_t... Is>(std::index_sequence<Is...>)
    {
        return (count_in_node(target_id, std::tuple_element_t<Is, decltype(all_nodes)>{}) + ...);
    }(std::make_index_sequence<std::tuple_size_v<decltype(all_nodes)>>{});
}

////////////////////////////////////////////////////////////
// GRAPH TRANSFORMATION

// Generate a parallel reader count graph - now supports N inputs generically
template <auto Value, Id... Inputs, typename OutputNode>
constexpr auto generate_reader_count_graph(Node<Value, Inputs...> original_node, OutputNode root_for_analysis)
{
    constexpr int reader_count = count_readers_for_node(original_node.id, root_for_analysis);

    if constexpr (sizeof...(Inputs) == 0)
    {
        // Leaf node - no inputs
        return node_with_mixin<reader_count, original_node.id>();
    }
    else
    {
        // Generic case - generate reader count versions for all inputs
        constexpr auto input_count = sizeof...(Inputs);
        auto input_reader_versions = detail::generate_input_reader_versions(std::make_index_sequence<input_count>{}, original_node, root_for_analysis);

        // Apply the tuple to node_with_mixin
        return std::apply(
            [original_node, reader_count](auto... input_versions)
            {
                return node_with_mixin<reader_count, original_node.id>(input_versions...);
            },
            input_reader_versions);
    }
}

////////////////////////////////////////////////////////////
// VISITORS

namespace detail
{

template <std::size_t I = 0, class Tuple>
constexpr std::optional<std::size_t> find_node_index_impl(auto target_id, Tuple&& order)
{
    if constexpr (I >= std::tuple_size_v<std::remove_reference_t<Tuple>>)
    {
        return std::nullopt;
    }
    else
    {
        constexpr auto is_current = apply_values<[](auto node, auto target_id)
                                                 {
                                                     return node.id == target_id;
                                                 }>(std::get<I>(order), target_id);

        if constexpr (is_current)
        {
            return I;
        }

        return tuple_find_index_if<I + 1>(target_id, std::forward<Tuple>(order));
    }
}

// Find the index of a node ID in the execution order tuple
template <typename ExecutionOrder, std::size_t... Is>
constexpr auto find_node_index_impl(auto target_id, ExecutionOrder order, std::index_sequence<Is...>) -> std::size_t
{
    return std::apply(
        [&](auto... nodes)
        {
            constexpr auto find_node_impl = [](auto target_id, auto... nodes)
            {
                size_t result = -1;
                ((nodes.id == target_id ? (result = Is) : 0) + ...);
                return result;
            };
            return apply_values<find_node_impl>(target_id, nodes...);
        },
        order);
    // ((std::tuple_element_t<Is, ExecutionOrder>::id == target_id ? (result = Is) : 0), ...);
    // return ((std::tuple_element_t<Is, ExecutionOrder>::id == target_id ? Is : result) + ...);
}

// template <Id target_id, typename ExecutionOrder>
// constexpr std::size_t find_node_index(ExecutionOrder order)
// {
//     return find_node_index_impl<>(order, std::make_index_sequence<std::tuple_size_v<ExecutionOrder>>{});
// }

template <typename ExecutionOrder>
constexpr auto find_node_index(auto target_id, ExecutionOrder order)
{
    return find_node_index_impl(target_id, order, std::make_index_sequence<std::tuple_size_v<ExecutionOrder>>{});
}

// Visitor implementation that executes nodes in pre-computed order
template <typename VisitFunc, typename ExecutionOrder, typename ResultsTuple, std::size_t CurrentIndex>
constexpr auto visit_node_impl(VisitFunc visitor, ExecutionOrder execution_order, ResultsTuple current_results)
{
    if constexpr (CurrentIndex >= std::tuple_size_v<ExecutionOrder>)
    {
        return current_results;
    }
    else
    {
        // Process the current node
        constexpr auto current_node = std::get<CurrentIndex>(execution_order);
        using current_node_t        = unwrapped_type<std::remove_cvref_t<decltype(current_node)>>;

        if constexpr (unwrap_value(current_node).input_count == 0)
        {
            // Leaf node - just call visitor with value
            constexpr auto node_value = apply_values<[](auto n)
                                                     {
                                                         return n.value;
                                                     }>(current_node);

            const auto result = visitor(node_value);
            auto new_results  = std::tuple_cat(current_results, std::make_tuple(result));
            return visit_node_impl<VisitFunc, ExecutionOrder, decltype(new_results), CurrentIndex + 1>(visitor, execution_order, new_results);
        }
        else
        {
            // Non-leaf node - collect all input values and pass them directly
            constexpr auto input_indices = [current_results, execution_order, current_node]<std::size_t... Is>(std::index_sequence<Is...>)
            {
                auto get_input_at_index = [current_results, execution_order, current_node]<std::size_t I>()
                {
                    constexpr auto get_input_id = [](current_node_t const& n)
                    {
                        return n.template input_id<I>;
                    };
                    auto input_id    = apply_values<get_input_id>(current_node);
                    auto input_index = detail::find_node_index(input_id, execution_order);
                    return input_index;
                };

                return std::make_tuple(get_input_at_index.template operator()<Is>()...);
            }(std::make_index_sequence<unwrap_value(current_node).input_count>{});

            constexpr int foo = std::get<0>(input_indices);

            constexpr auto result = [&]<auto... Is>(std::index_sequence<Is...>)
            {
                return [&](auto... inputs)
                {
                    constexpr auto get_node_value = [](current_node_t const& n)
                    {
                        return n.value;
                    };

                    constexpr auto node_value = apply_values<get_node_value>(current_node);

                    return visitor(node_value, inputs...);
                }(std::get<std::get<Is>(input_indices)>(current_results)...);
            }(std::make_index_sequence<std::tuple_size_v<decltype(input_indices)>>{});

            auto new_results = std::tuple_cat(current_results, std::make_tuple(result));
            return visit_node_impl<VisitFunc, ExecutionOrder, decltype(new_results), CurrentIndex + 1>(visitor, execution_order, new_results);

            // return apply_filtered(
            //     current_results,
            //     input_indices,
            //     [&visitor, &current_node](auto... inputs)
            //     {
            //         constexpr auto get_node_value = [](current_node_t const& n)
            //         {
            //             return n.value;
            //         };
            //         constexpr auto node_value = apply_values<get_node_value>(current_node);
            //         return visitor(node_value, inputs...);
            //     },
            //     [&](auto result)
            //     {
            //         auto new_results = std::tuple_cat(current_results, std::make_tuple(result));
            //         return visit_node_impl<VisitFunc, ExecutionOrder, decltype(new_results), CurrentIndex + 1>(visitor, execution_order, new_results);
            // });
        }
    }
}

const std::tuple empty;

constexpr auto n1      = Node<1>{};
constexpr auto n2      = Node<2, n1.id>{};
constexpr auto n3      = Node<3, n1.id>{};
constexpr auto n_tuple = add_if_unique(add_if_unique(add_if_unique(add_if_unique(empty, n1), n2), n3), n1);
static_assert(std::tuple_size_v<decltype(n_tuple)> == 3);
static_assert(!is_constant_value<std::tuple_element_t<0, decltype(n_tuple)>>);

constexpr auto cv_empty   = std::tuple<>{};
constexpr auto cv_n1      = cv<Node<1>{}>;
constexpr auto cv_n2      = cv<Node<2, n1.id>{}>;
constexpr auto cv_n3      = cv<Node<3, n1.id>{}>;
constexpr auto cv_n_tuple = add_if_unique(add_if_unique(add_if_unique(empty, cv_n1), cv_n2), cv_n3);
static_assert(std::tuple_size_v<decltype(cv_n_tuple)> == 3);
static_assert(is_constant_value<std::tuple_element_t<0, decltype(cv_n_tuple)>>);

} // namespace detail

////////////////////////////////////////////////////////////
// PARALLEL GRAPH VISITOR
// Visits N graphs with same shape simultaneously, passing node values to visitor
// Visitor signature: (value1, value2, ..., valueN) -> result_value
// Returns new graph with same shape where each node's value is the visitor result

// Helper to extract single result or return tuple as-is
template <typename T>
auto extract_result_if_single(T&& tuple)
{
    if constexpr (std::tuple_size_v<std::decay_t<T>> == 1)
    {
        return std::get<0>(std::forward<T>(tuple));
    }
    else
    {
        return std::forward<T>(tuple);
    }
}

// Forward declaration for visit_node_next
template <auto visitor, typename ExecutionOrders, typename ResultsTuple>
auto visit_node_next(ExecutionOrders execution_orders, ResultsTuple results_tuple);

template <auto visitor, typename... OutputNodes>
auto visit_node(OutputNodes... output_nodes)
{
    using first_node_t = std::remove_cvref_t<std::tuple_element_t<0, std::tuple<OutputNodes...>>>;
    static_assert(((std::remove_cvref_t<OutputNodes>::input_count == first_node_t::input_count) && ...), "All nodes must have the same input count (same graph shape)");

    // Step 1: Get execution order from each output node individually
    // This gives us: (execution_order_A, execution_order_B, execution_order_C)
    // To get all nodes at position N: std::get<N>(std::get<OutputIndex>(execution_orders))
    constexpr auto execution_orders = std::make_tuple(collect_dependent_nodes(output_nodes)...);

    // Step 2: Start with EMPTY results tuple
    constexpr auto empty_results = std::tuple<>{};

    // Step 3: Pass to visit_node_next to get FULL results tuple
    auto full_results = visit_node_next<visitor>(execution_orders, empty_results);

    // Step 4: Extract results for the requested output nodes
    // The final result is the last element of full_results (corresponding to the output nodes)
    constexpr auto final_step_index = std::tuple_size_v<decltype(full_results)> - 1;
    auto result_tuple               = std::make_tuple(std::get<final_step_index>(full_results));

    // Step 5: Return single result for single node, tuple for multiple nodes
    return extract_result_if_single(std::move(result_tuple));
}

template <auto visitor, typename ExecutionOrders, typename ResultsTuple>
auto visit_node_next(ExecutionOrders execution_orders, ResultsTuple results_tuple)
{
    constexpr auto current_index = std::tuple_size_v<ResultsTuple>;

    // Get the length of the first execution order to know total steps
    constexpr auto first_execution_order = std::get<0>(execution_orders);
    constexpr auto total_nodes           = std::tuple_size_v<decltype(first_execution_order)>;

    if constexpr (current_index >= total_nodes)
    {
        // Base case: all nodes processed, return full results tuple
        return results_tuple;
    }
    else
    {
        // Get the nodes at current_index from each execution order
        // This gives us the tuple of corresponding nodes from all output graphs
        auto current_node_tuple = std::apply(
            [current_index](auto... exec_orders)
            {
                return std::make_tuple(std::get<current_index>(exec_orders)...);
            },
            execution_orders);

        auto first_current_node = std::get<0>(current_node_tuple);

        // Call visitor with just the node values from each graph
        using visitor_t   = std::remove_cvref_t<decltype(visitor)>;
        const auto result = std::apply(
            [&](auto... nodes)
            {
                constexpr auto result = visitor(decltype(nodes)::value...);
                // return [&]<auto... Is>(std::integer_sequence<Id, Is...>)
                // {
                //     return Node<result, std::get<detail::find_node_index<first_current_node.template input_id<Is>>(current_node_tuple)>(results_tuple).id...>{};
                // }(std::make_integer_sequence<Id, first_current_node.input_count>());
                return Node<result>{};
            },
            current_node_tuple);

        auto new_results = std::tuple_cat(results_tuple, std::make_tuple(result));

        return visit_node_next<visitor>(execution_orders, new_results);
    }
}

////////////////////////////////////////////////////////////
// FLOW VISITOR
// Visits one graph in execution order, passing computed input values directly to visitor
// Visitor signature: (value) -> result_value for leaf nodes
//                   (value, input1, input2, ..., inputN) -> result_value for non-leaf nodes
// Returns the result of visiting the output node

template <typename VisitFunc, typename OutputNode>
constexpr auto visit_flow(VisitFunc visitor, OutputNode output_node)
{
    // Get execution order for the single graph
    const auto execution_order = collect_dependent_nodes(output_node);

    // Start with empty results and process all nodes
    const auto full_results = detail::visit_node_impl<VisitFunc, decltype(execution_order), std::tuple<>, 0>(visitor, execution_order, std::tuple<>{});

    // Return the result of the final node (output node)
    // static_assert(4 == std ::tuple_size_v<decltype(full_results)>, "Results tuple should not be empty");
    const auto final_index = std::tuple_size_v<decltype(full_results)> - 1;
    return std::get<final_index>(full_results);
}

static constexpr auto testit()
{
    constexpr auto cv_n4 = cv<Node<4, detail::cv_n2.get().id, detail::cv_n3.get().id>{}>;
    constexpr auto mult  = cv<100>;

    return visit_flow(
        [=](const auto value, auto... inputs)
        {
            return (mult * value) + (inputs + ... + cv<0>);
        },
        cv_n4);
};

static_assert(is_constant_value<decltype(testit())>);
static_assert(1100 == testit());

} // namespace digraph