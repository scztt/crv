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

// Project includes
#include "compile_time_values.hpp"
#include "counter.hpp"
#include "hash_fold.hpp"
#include "type_lookup.hpp"

// Standard library includes
#include <cassert>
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

template <typename T, size_t Size>
constexpr auto array_contains(T const& target, const std::array<T, Size>& arr)
{
    return std::apply(
        [&](auto... elements)
        {
            return ((target == elements) || ...);
        },
        arr);
};

// Overload for tuples
template <typename T, typename... Ts>
constexpr auto array_contains(T const& target, const std::tuple<Ts...>& tup)
{
    return std::apply(
        [&](auto... elements)
        {
            return ((target == unwrap_value(elements)) || ...);
        },
        tup);
};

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

class const_ref_wrapper
{
    const void* ptr_            = nullptr;
    const std::type_info* type_ = nullptr;

public:
    template <typename T>
    const_ref_wrapper(const T& ref) : ptr_(&ref), type_(&typeid(T))
    {
    }

    template <typename T>
    const T& get() const
    {
        if (type_ != &typeid(T))
        {
            throw std::bad_cast();
        }
        return *static_cast<const T*>(ptr_);
    }

    const void* raw_ptr() const
    {
        return ptr_;
    }
    const std::type_info& type() const
    {
        return *type_;
    }
};

template <auto Value, Id... Inputs>
struct Node
{
    static constexpr auto value           = Value;
    static constexpr Id type_id           = hash_fold(unique_id<Node>(), Inputs...);
    static constexpr auto writer_instance = writer<type_id, Node>{};

    static constexpr auto id = type_id;

    template <size_t I>
    static constexpr auto input_id    = Inputs...[I];
    static constexpr auto input_count = sizeof...(Inputs);
    static constexpr std::array<Id, input_count> input_ids{ Inputs... };

    template <size_t I>
    static constexpr auto input_at() -> Id
    {
        return input_id<I>;
    }

    constexpr Node(auto...)
    {
    }
};

template <typename... NodeTypes>
struct graph
{
    const std::tuple<NodeTypes...> nodes;

    static constexpr auto size()
    {
        return sizeof...(NodeTypes);
    }

    constexpr auto output_node() const
    {
        return std::get<sizeof...(NodeTypes) - 1>(nodes);
    }

    explicit constexpr graph(std::tuple<NodeTypes...> n) : nodes{ std::move(n) }
    {
    }
};

template <typename OutputNode>
constexpr auto make_graph(OutputNode output_node)
{
    return graph{ collect_dependent_nodes(std::move(output_node)) };
}

template <typename T>
constexpr Id make_type_id()
{
    using base_t = std::remove_cvref_t<T>;
    return unique_id<base_t>();
}

constexpr auto cv_hash_fold = cv_func<[](auto... values)
                                      {
                                          return hash_fold(values...);
                                      }>;

template <typename T>
constexpr auto make_instance_id(T&& value)
{
    if constexpr (requires { value.id; })
    {
        return value.id;
    }
    else
    {

        using base_t           = std::remove_cvref_t<T>;
        constexpr auto type_id = cv<make_type_id<T>()>;

        if constexpr (is_empty_v<base_t>)
        {
            return type_id;
        }
        else
        {
            constexpr auto calc_id = cv_func<[](auto type_id, auto value)
                                             {
                                                 if constexpr (requires { value.id; })
                                                 {
                                                     return cv_hash_fold(type_id, value.id);
                                                 }
                                                 else
                                                 {
                                                     return cv_hash_fold(type_id, value);
                                                 };
                                             }>;
            return calc_id(type_id, value);
        }
    }
}

template <typename value_t, typename id_t, typename... input_ids_t>
struct CNode
{
    const value_t value;
    const id_t id;
    const std::tuple<input_ids_t...> input_ids;

    static constexpr auto input_count = sizeof...(input_ids_t);

    template <size_t I>
    constexpr auto input_at() const -> Id
    {
        static_assert(I < input_count);
        return unwrap_value(std::get<I>(input_ids));
    }

    constexpr CNode(value_t value, auto const&... input_ids) : value(std::move(value)), id{ cv_hash_fold(make_instance_id(value), input_ids...) }, input_ids{ input_ids... }
    {
    }

    constexpr CNode() : value{}, id{}, input_ids{ input_ids_t{}... }
    {
    }
};

constexpr auto make_node(auto value, auto... inputs)
{
    const auto node_id = cv_hash_fold(make_instance_id(value), make_instance_id(inputs)...);
    // static_assert(is_constant_value<decltype(make_instance_id(value))>);
    // static_assert((is_constant_value<decltype(make_instance_id(inputs))> && ...));
    // static_assert(is_constant_value<decltype(node_id)>);

    using instance_t = CNode<std::remove_cvref_t<decltype(value)>, std::remove_cvref_t<decltype(node_id)>, std::remove_cvref_t<decltype(make_instance_id(inputs))>...>;

    const auto node = instance_t{ value, make_instance_id(inputs)... };
    // static_assert(node.id == node_id);

    if constexpr (is_constant_value<decltype(node.id)> || VALID_AS_TEMPLATE_ARGUMENT(node.id))
    {
        constexpr auto writer_instance = writer<unwrap_value(node.id), instance_t>{};
        return node;
    }
    else
    {
        // static_assert(VALID_AS_TEMPLATE_ARGUMENT(node.id), "Node ID must be a valid template argument (integral or enum type)");
        return node;
    }
}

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
        using actual_node_t = std::remove_cvref_t<decltype(output_node)>;

        // Process input I and recurse for the next input
        // static_assert(is_constant_value<actual_node_t> || is_empty_v<decltype(unwrap_value(output_node))>, "NodeType must be a constant value for constexpr input collection");
        constexpr auto input_id = apply_values<[](auto n)
                                               {
                                                   return n.template input_at<I>();
                                               }>(output_node);
        static_assert(is_constant_value<decltype(input_id)>);

        if constexpr (is_constant_value<decltype(input_id)>)
        {
            using InputType = node_from_id_t<input_id.get()>;

            auto with_current_input = collect_deps_with_visited(InputType{}, visited);
            return collect_input_deps_recursive<I + 1, Total>(output_node, with_current_input);
        }
        else if constexpr (std::is_empty_v<node_from_id_t<input_id.get()>>)
        {
            // InputType is empty, so we can just construct it and proceed
            using InputType         = node_from_id_t<input_id.get()>;
            auto with_current_input = collect_deps_with_visited(cv<InputType{}>, visited);
            return collect_input_deps_recursive<I + 1, Total>(output_node, with_current_input);
        }
        else
        {
            using InputType = node_from_id_t<input_id>; // Dummy type to trigger static_assert
            static_assert(!is_constant_value<InputType>, "constexpr collecting of inputs is only possible with const values");
            return InputType{};
        }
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
    const bool visited_already = tuple_contains_id(output_node, visited);
    if constexpr (visited_already)
    {
        return visited;
    }

    if constexpr (decltype(unwrap_value(output_node))::input_count == 0)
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

    return std::apply(
        [&](auto... nodes)
        {
            auto count_if_contains = [](Id tid, auto node)
            {
                return detail::array_contains(tid, node.input_ids) ? 1 : 0;
            };

            return (apply_values<count_if_contains>(target_id, nodes) + ...);
        },
        all_nodes);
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
    size_t result = static_cast<size_t>(-1);
    std::apply(
        [&](auto... nodes)
        {
            auto get_id = [](auto&& node)
            {
                if constexpr (requires { node.id; })
                {
                    return node.id;
                }
                else if constexpr (requires { node.get(); })
                {
                    return node.get().id;
                }
                else
                {
                    return decltype(target_id){};
                }
            };
            ((get_id(nodes) == target_id ? (result = Is) : -1), ...);
        },
        order);
    return result;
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

        const auto current_results_size = std::tuple_size_v<decltype(current_results)>;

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
            constexpr auto input_indices = [execution_order, current_node]<std::size_t... Is>(std::index_sequence<Is...>)
            {
                auto get_input_at_index = [execution_order, current_node]<std::size_t I>()
                {
                    auto get_input_id = [](current_node_t const& n)
                    {
                        return n.template input_at<I>();
                    };
                    constexpr auto input_id    = apply_values<get_input_id>(current_node);
                    constexpr auto input_index = detail::find_node_index(input_id, execution_order);

                    static_assert(input_index < current_results_size, "Input index out of bounds");

                    return input_index;
                };

                return std::make_tuple(get_input_at_index.template operator()<Is>()...);
            }(std::make_index_sequence<unwrap_value(current_node).input_count>{});

            const auto result = [&]<size_t... Is>(std::index_sequence<Is...>)
            {
                return [&]<size_t... Js>(std::index_sequence<Js...>)
                {
                    constexpr auto get_node_value = [](current_node_t const& n)
                    {
                        return n.value;
                    };

                    constexpr auto node_value = apply_values<get_node_value>(current_node);

                    return visitor(node_value, std::get<Js>(current_results)...);
                }(std::integer_sequence<size_t, std::get<Is>(input_indices)...>{});
            }(std::make_index_sequence<std::tuple_size_v<decltype(input_indices)>>{});

            const auto new_results = std::tuple_cat(current_results, std::make_tuple(result));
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

// const std::tuple empty;

// constexpr auto n1      = Node<1>{};
// constexpr auto n2      = Node<2, n1.id>{};
// constexpr auto n3      = Node<3, n1.id>{};
// constexpr auto n_tuple = add_if_unique(add_if_unique(add_if_unique(add_if_unique(empty, n1), n2), n3), n1);
// static_assert(std::tuple_size_v<decltype(n_tuple)> == 3);
// static_assert(!is_constant_value<std::tuple_element_t<0, decltype(n_tuple)>>);

// constexpr auto cv_empty   = std::tuple<>{};
// constexpr auto cv_n1      = cv<Node<1>{}>;
// constexpr auto cv_n2      = cv<Node<2, n1.id>{}>;
// constexpr auto cv_n3      = cv<Node<3, n1.id>{}>;
// constexpr auto cv_n_tuple = add_if_unique(add_if_unique(add_if_unique(empty, cv_n1), cv_n2), cv_n3);
// static_assert(std::tuple_size_v<decltype(cv_n_tuple)> == 3);
// static_assert(is_constant_value<std::tuple_element_t<0, decltype(cv_n_tuple)>>);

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
auto visit_node_next(ExecutionOrders execution_orders, ResultsTuple results_tuple);

template <typename VisitFunc, typename... Graphs>
auto visit_node(VisitFunc visitor, Graphs... graphs)
{
    // Step 1: Get execution order from each output node individually
    // This gives us: (execution_order_A, execution_order_B, execution_order_C)
    // To get all nodes at position N: std::get<N>(std::get<OutputIndex>(execution_orders))

    constexpr auto execution_orders = std::make_tuple(graphs.nodes...);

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
        auto current_node_tuple = std::apply(
            [current_index](auto... exec_orders)
            {
                return std::make_tuple(std::get<current_index>(exec_orders)...);
            },
            execution_orders);

        auto first_current_node = std::get<0>(current_node_tuple);

        // Call visitor with just the node values from each graph
        const auto result = std::apply(
            [&](auto... nodes)
            {
                constexpr auto visit = [](auto visitor, auto... inputs)
                {
                    return visitor(inputs.value...);
                };

                const auto result = apply_values<visit>(visitor, nodes...);

                if constexpr (is_constant_value<decltype(result)>)
                {
                    return Node<result>{};
                }
                else
                {
                    return make_node(result); // @TODO also feed in inputs!
                }
            },
            current_node_tuple);

        auto new_results = std::tuple_cat(results_tuple, std::make_tuple(result));

        return visit_node_next(visitor, execution_orders, new_results);
    }
}

////////////////////////////////////////////////////////////
// FLOW VISITOR
// Visits one graph in execution order, passing computed input values directly to visitor
// Visitor signature: (value) -> result_value for leaf nodes
//                   (value, input1, input2, ..., inputN) -> result_value for non-leaf nodes
// Returns the result of visiting the output node

template <typename VisitFunc, typename Graph>
constexpr auto visit_flow(VisitFunc visitor, Graph graph)
{
    // Start with empty results and process all nodes
    const auto full_results = detail::visit_node_impl<VisitFunc, decltype(graph.nodes), std::tuple<>, 0>(visitor, graph.nodes, std::tuple<>{});

    // Return the result of the final node (output node)
    // static_assert(4 == std ::tuple_size_v<decltype(full_results)>, "Results tuple should not be empty");
    const auto final_index = std::tuple_size_v<decltype(full_results)> - 1;
    return std::get<final_index>(full_results);
}

// Test code removed - was referencing undefined cv_n2 and cv_n3

} // namespace digraph