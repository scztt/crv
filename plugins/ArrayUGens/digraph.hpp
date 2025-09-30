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

#include "counter.hpp"
#include "hash_fold.hpp"
#include "type_lookup.hpp"

#include <cassert>
#include <map>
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

// Helper to add a node to tuple only if not already present
template <typename NodeType, typename CurrentTuple>
constexpr auto add_if_unique(CurrentTuple current, NodeType node)
{
    if constexpr (tuple_contains_id<NodeType::id>(current))
    {
        return current; // Already present, don't add
    }
    else
    {
        return std::tuple_cat(current, std::make_tuple(node));
    }
}

// Forward declaration for recursive dependency collection
template <typename VisitedTuple, auto Value, Id... Inputs>
constexpr auto collect_deps_with_visited(::digraph::Node<Value, Inputs...> output_node, VisitedTuple visited);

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

    constexpr Node(auto...) {}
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

    constexpr NodeWithMixin(auto...) {}
};

template <Id node_id>
using node_from_id_t = typename decltype(get(reader<node_id>{}))::type;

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
template <std::size_t I, std::size_t Total, typename VisitedTuple, auto Value, Id... Inputs>
constexpr auto collect_input_deps_recursive(Node<Value, Inputs...> output_node, VisitedTuple visited)
{
    if constexpr (I >= Total)
    {
        // Base case: processed all inputs
        return visited;
    }
    else
    {
        // Process input I and recurse for the next input
        constexpr auto input_id = output_node.template input_id<I>;
        using InputType         = node_from_id_t<input_id>;
        auto with_current_input = collect_deps_with_visited(InputType{}, visited);
        return collect_input_deps_recursive<I + 1, Total>(output_node, with_current_input);
    }
}

// Helper to collect dependencies from all inputs generically, threading visited set sequentially
template <typename VisitedTuple, auto Value, Id... Inputs>
constexpr auto collect_all_input_deps_sequential(Node<Value, Inputs...> output_node, VisitedTuple visited)
{
    if constexpr (sizeof...(Inputs) == 0)
    {
        return visited;
    }
    else
    {
        // Use recursive template to process all inputs sequentially
        return collect_input_deps_recursive<0, sizeof...(Inputs)>(output_node, visited);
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
template <typename VisitedTuple, auto Value, Id... Inputs>
constexpr auto detail::collect_deps_with_visited(::digraph::Node<Value, Inputs...> output_node, VisitedTuple visited)
{
    using NodeType = Node<Value, Inputs...>;

    // If already visited, return current visited set
    if constexpr (tuple_contains_id<NodeType::id>(visited))
    {
        return visited;
    }

    if constexpr (sizeof...(Inputs) == 0)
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
            return [target_id]<std::size_t... Is>(std::index_sequence<Is...>) -> int { return ((NodeType::template input_id<Is> == target_id ? 1 : 0) + ...); }(std::make_index_sequence<input_count>{});
        }
    };

    return [&]<std::size_t... Is>(std::index_sequence<Is...>) { return (count_in_node(target_id, std::tuple_element_t<Is, decltype(all_nodes)>{}) + ...); }(std::make_index_sequence<std::tuple_size_v<decltype(all_nodes)>>{});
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
        return std::apply([original_node, reader_count](auto... input_versions) { return node_with_mixin<reader_count, original_node.id>(input_versions...); }, input_reader_versions);
    }
}

////////////////////////////////////////////////////////////
// VISITORS

namespace detail
{
// Find the index of a node ID in the execution order tuple
template <Id target_id, typename ExecutionOrder, std::size_t... Is>
constexpr std::size_t find_node_index_impl(ExecutionOrder, std::index_sequence<Is...>)
{
    std::size_t result = 0;
    ((std::tuple_element_t<Is, ExecutionOrder>::id == target_id ? (result = Is) : 0), ...);
    return result;
}

template <Id target_id, typename ExecutionOrder>
constexpr std::size_t find_node_index(ExecutionOrder order)
{
    return find_node_index_impl<target_id>(order, std::make_index_sequence<std::tuple_size_v<ExecutionOrder>>{});
}

// Visitor implementation that executes nodes in pre-computed order
template <typename VisitFunc, typename ExecutionOrder, typename ResultsTuple, std::size_t CurrentIndex>
auto visit_node_impl(VisitFunc visitor, ExecutionOrder execution_order, ResultsTuple current_results)
{
    if constexpr (CurrentIndex >= std::tuple_size_v<ExecutionOrder>)
    {
        // Base case: all nodes processed, return final results
        return current_results;
    }
    else
    {
        // Process the current node
        using CurrentNode           = std::tuple_element_t<CurrentIndex, ExecutionOrder>;
        constexpr auto current_node = CurrentNode{};

        if constexpr (CurrentNode::input_count == 0)
        {
            // Leaf node - just call visitor with value
            auto result      = visitor(current_node.value);
            auto new_results = std::tuple_cat(current_results, std::make_tuple(result));
            return visit_node_impl<VisitFunc, ExecutionOrder, decltype(new_results), CurrentIndex + 1>(visitor, execution_order, new_results);
        }
        else
        {
            // Non-leaf node - collect all input values and pass them directly
            auto input_values = [current_results, execution_order, current_node]<std::size_t... Is>(std::index_sequence<Is...>)
            {
                auto get_input_at_index = [current_results, execution_order, current_node]<std::size_t I>()
                {
                    constexpr auto input_id    = current_node.template input_id<I>;
                    constexpr auto input_index = find_node_index<input_id>(execution_order);
                    return std::get<input_index>(current_results);
                };
                return std::make_tuple(get_input_at_index.template operator()<Is>()...);
            }(std::make_index_sequence<CurrentNode::input_count>{});

            auto result = std::apply([&visitor, &current_node](auto... inputs) {
                return visitor(current_node.value, inputs...);
            }, input_values);
            
            auto new_results = std::tuple_cat(current_results, std::make_tuple(result));
            return visit_node_impl<VisitFunc, ExecutionOrder, decltype(new_results), CurrentIndex + 1>(visitor, execution_order, new_results);
        }
    }
}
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
template <typename VisitFunc, typename ExecutionOrders, typename ResultsTuple>
auto visit_node_next(VisitFunc visitor, ExecutionOrders execution_orders, ResultsTuple results_tuple);

template <typename VisitFunc, typename... OutputNodes>
auto visit_node(VisitFunc visitor, OutputNodes... output_nodes)
{
    using FirstNodeType = std::remove_cvref_t<std::tuple_element_t<0, std::tuple<OutputNodes...>>>;
    static_assert(((std::remove_cvref_t<OutputNodes>::input_count == FirstNodeType::input_count) && ...), "All nodes must have the same input count (same graph shape)");

    // Step 1: Get execution order from each output node individually
    // This gives us: (execution_order_A, execution_order_B, execution_order_C)
    // To get all nodes at position N: std::get<N>(std::get<OutputIndex>(execution_orders))
    constexpr auto execution_orders = std::make_tuple(collect_dependent_nodes(output_nodes)...);

    // Step 2: Start with EMPTY results tuple
    constexpr auto empty_results = std::tuple<>{};

    // Step 3: Pass to visit_node_next to get FULL results tuple
    auto full_results = visit_node_next(visitor, execution_orders, empty_results);

    // Step 4: Extract results for the requested output nodes
    // The final result is the last element of full_results (corresponding to the output nodes)
    constexpr auto final_step_index = std::tuple_size_v<decltype(full_results)> - 1;
    auto result_tuple               = std::make_tuple(std::get<final_step_index>(full_results));

    // Step 5: Return single result for single node, tuple for multiple nodes
    return extract_result_if_single(std::move(result_tuple));
}

template <typename VisitFunc, typename ExecutionOrders, typename ResultsTuple>
auto visit_node_next(VisitFunc visitor, ExecutionOrders execution_orders, ResultsTuple results_tuple)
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
        auto current_node_tuple = std::apply([current_index](auto... exec_orders) { return std::make_tuple(std::get<current_index>(exec_orders)...); }, execution_orders);

        // Call visitor with just the node values from each graph
        auto result = std::apply([&visitor](auto... nodes) { return visitor(nodes.value...); }, current_node_tuple);

        // Append result to current results tuple
        auto new_results = std::tuple_cat(results_tuple, std::make_tuple(result));

        // Recursively call visit_node_next with updated results
        return visit_node_next(visitor, execution_orders, new_results);
    }
}

////////////////////////////////////////////////////////////
// FLOW VISITOR
// Visits one graph in execution order, passing computed input values directly to visitor
// Visitor signature: (value) -> result_value for leaf nodes
//                   (value, input1, input2, ..., inputN) -> result_value for non-leaf nodes
// Returns the result of visiting the output node

template <typename VisitFunc, typename OutputNode>
auto visit_flow(VisitFunc visitor, OutputNode output_node)
{
    // Get execution order for the single graph
    constexpr auto execution_order = collect_dependent_nodes(output_node);
    
    // Start with empty results and process all nodes
    auto full_results = detail::visit_node_impl<VisitFunc, decltype(execution_order), std::tuple<>, 0>(
        visitor, execution_order, std::tuple<>{}
    );
    
    // Return the result of the final node (output node)
    constexpr auto final_index = std::tuple_size_v<decltype(full_results)> - 1;
    return std::get<final_index>(full_results);
}

} // namespace digraph