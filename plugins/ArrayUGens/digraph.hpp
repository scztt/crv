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

#include <compile_time_values.hpp>
#include <counter.hpp>
#include <hash_fold.hpp>
#include <type_lookup.hpp>

#include <cassert>
#include <functional>
#include <tuple>
#include <typeinfo>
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

template <size_t... Indices>
struct NodeIndexList
{
    static constexpr auto index_count = sizeof...(Indices);

    template <size_t i>
    static constexpr auto index_at() -> size_t
    {
        if constexpr (sizeof...(Indices) == 0)
        {
            static_assert(i < 1, "Index out of bounds for empty NodeIndexList");
            return 0; // Never reached due to static_assert
        }
        else
        {
            static_assert(i < sizeof...(Indices), "Index out of bounds");
            static constexpr auto indices = std::array{ Indices... };
            return indices[i];
        }
    }
};

template <typename T, auto inputs_v, auto outputs_v>
struct NodeDescription
{
    using node_type = T;
    T value;
    static constexpr auto input_indices  = inputs_v;
    static constexpr auto output_indices = outputs_v;

    static constexpr size_t input_count  = decltype(input_indices)::index_count;
    static constexpr size_t output_count = decltype(output_indices)::index_count;

    constexpr NodeDescription(T value) : value{ std::move(value) }
    {
    }

    template <typename NewT>
    static constexpr auto with_new_value(NewT v)
    {
        return NodeDescription<NewT, inputs_v, outputs_v>{ std::move(v) };
    }

    template <size_t I>
    static constexpr decltype(auto) input_at()
    {
        return decltype(inputs_v)::template index_at<I>();
    }
};

// Helper to extract the Ith NodeDescription's input count
template <size_t I, typename... NodeDescs>
struct get_input_count
{
    static constexpr size_t value = std::tuple_element_t<I, std::tuple<NodeDescs...>>::input_count;
};

// Helper to extract the Ith NodeDescription's output count
template <size_t I, typename... NodeDescs>
struct get_output_count
{
    static constexpr size_t value = std::tuple_element_t<I, std::tuple<NodeDescs...>>::output_count;
};

template <typename... NodeDescriptions>
struct graph
{
    static constexpr size_t node_count = sizeof...(NodeDescriptions);

    // Store the node descriptions which contain both the node values and the index arrays
    const std::tuple<NodeDescriptions...> node_descriptions;

    explicit constexpr graph(std::tuple<NodeDescriptions...> descs) : node_descriptions{ std::move(descs) }
    {
    }

    explicit constexpr graph(NodeDescriptions... descs) : node_descriptions{ descs... }
    {
    }

    static constexpr auto size()
    {
        return node_count;
    }

    constexpr auto output_node() const
    {
        return std::get<node_count - 1>(node_descriptions);
    }

    constexpr auto output() const
    {
        return output_node().value;
    }

    constexpr auto leaf_nodes() const
    {
        return [&]<size_t... Is>(std::index_sequence<Is...>)
        {
            return std::tuple_cat((get_input_count<Is, NodeDescriptions...>::value == 0 ? std::make_tuple(std::ref(std::get<Is>(node_descriptions))) : std::tuple<>{})...);
        }(std::make_index_sequence<node_count>{});
    }

    template <size_t I>
    constexpr auto get_node() const
    {
        return std::get<I>(node_descriptions).node_value;
    }

    template <size_t I>
    constexpr auto inputs() const
    {
        return std::get<I>(node_descriptions).input_indices;
    }

    template <size_t I>
    constexpr auto outputs() const
    {
        return std::get<I>(node_descriptions).output_indices;
    }
};

template <typename... NodeDescriptions>
graph(NodeDescriptions...) -> graph<NodeDescriptions...>;

namespace detail
{
// Helper to extract ID from different node types
template <typename T>
constexpr Id get_node_id()
{
    if constexpr (requires { T::id; } && std::is_same_v<std::remove_const_t<decltype(T::id)>, Id>)
    {
        // Node has static id
        return T::id;
    }
    else if constexpr (requires { typename T::id_t; })
    {
        // CNode has id as a type parameter
        using id_type = typename T::id_t;
        if constexpr (is_constant_value<id_type>)
        {
            return unwrap_value(id_type{});
        }
        else
        {
            // If id_t is not a constant_value, it might be an Id directly
            return id_type{};
        }
    }
    else if constexpr (requires { T{}.id; })
    {
        // CNode might have id as instance member - try to get it from default constructed instance
        // This only works if the id is compile-time constant
        return T{}.id;
    }
    else
    {
        static_assert(sizeof(T) == 0, "Unknown node type");
        return Id{};
    }
}

// Helper to find the index of a node with given ID in a tuple
template <Id target_id, size_t I = 0, typename... NodeTypes>
constexpr size_t find_node_index_impl()
{
    if constexpr (I >= sizeof...(NodeTypes))
    {
        return SIZE_MAX; // Not found
    }
    else
    {
        using NodeType    = std::tuple_element_t<I, std::tuple<NodeTypes...>>;
        constexpr auto id = get_node_id<std::remove_cvref_t<decltype(unwrap_value(std::declval<NodeType>()))>>();
        if constexpr (id == target_id)
        {
            return I;
        }
        else
        {
            return find_node_index_impl<target_id, I + 1, NodeTypes...>();
        }
    }
}

// Helper to check if a node type references another
template <typename Node, Id target_id>
constexpr bool node_references()
{
    using NodeType = std::remove_cvref_t<decltype(unwrap_value(std::declval<Node>()))>;
    return []<size_t... Is>(std::index_sequence<Is...>)
    {
        return ((NodeType::template static_input_at<Is>() == target_id) || ...);
    }(std::make_index_sequence<NodeType::input_count>{});
}

// Count how many nodes reference a given node as input
template <size_t target_idx, typename... NodeTypes>
constexpr size_t count_outputs_for_node(const std::tuple<NodeTypes...>& nodes)
{
    constexpr Id target_id = unwrap_value(unwrap_value(std::get<target_idx>(nodes)).id);

    return []<size_t... Is>(std::index_sequence<Is...>)
    {
        return ((Is != target_idx && node_references<std::tuple_element_t<Is, std::tuple<NodeTypes...>>, target_id>() ? 1 : 0) + ...);
    }(std::index_sequence_for<NodeTypes...>{});
}

// Helper to compute a single input index
template <size_t I, typename NodeTypeUnwrapped, typename... AllNodeTypes>
struct compute_input_index
{
    static constexpr size_t value = []()
    {
        if constexpr (I < NodeTypeUnwrapped::input_count)
        {
            constexpr Id input_id = NodeTypeUnwrapped::template static_input_at<I>();
            return detail::find_node_index_impl<input_id, 0, AllNodeTypes...>();
        }
        else
        {
            return SIZE_MAX;
        }
    }();
};

// Build a single NodeDescription from a node and its position in the tuple
template <size_t node_idx, typename NodeType, typename... AllNodeTypes>
constexpr auto make_node_description(NodeType node, const std::tuple<AllNodeTypes...>&)
{
    constexpr size_t input_count = unwrap_value(node).input_count;

    // Fill input indices - since Node types have compile-time input IDs,
    // we need to extract them from the type rather than the value
    using NodeTypeUnwrapped = std::remove_cvref_t<decltype(unwrap_value(node))>;

    constexpr auto input_indices = [&]<size_t... Is>(std::index_sequence<Is...>)
    {
        return NodeIndexList<compute_input_index<Is, NodeTypeUnwrapped, AllNodeTypes...>::value...>{};
    }(std::make_index_sequence<input_count>{});

    // Output indices will be filled in a second pass
    const auto value = unwrap_value(node).value;
    return NodeDescription<decltype(value), input_indices, NodeIndexList<>{}>{ value };
}

// Operator+ for concatenating index_sequences
template <size_t... As, size_t... Bs>
constexpr auto operator+(std::index_sequence<As...>, std::index_sequence<Bs...>)
{
    return std::index_sequence<As..., Bs...>{};
}

// Helper to compute output indices for a node at compile time
template <size_t target_idx, typename... NodeTypes>
constexpr auto compute_output_indices()
{
    using TargetNode       = std::remove_cvref_t<decltype(unwrap_value(std::declval<std::tuple_element_t<target_idx, std::tuple<NodeTypes...>>>()))>;
    constexpr Id target_id = get_node_id<TargetNode>();

    return []<size_t... Is>(std::index_sequence<Is...>)
    {
        // For each index, include it if it references the target
        constexpr auto filtered = ((Is != target_idx && node_references<std::tuple_element_t<Is, std::tuple<NodeTypes...>>, target_id>() ? std::index_sequence<Is>{} : std::index_sequence<>{}) + ...);

        return []<size_t... OutIs>(std::index_sequence<OutIs...>)
        {
            return NodeIndexList<OutIs...>{};
        }(filtered);
    }(std::index_sequence_for<NodeTypes...>{});
}

// First pass: Build NodeDescriptions with only input indices
template <typename... NodeTypes, size_t... Is>
constexpr auto build_initial_descriptions(const std::tuple<NodeTypes...>& nodes, std::index_sequence<Is...>)
{
    return std::make_tuple(make_node_description<Is>(std::get<Is>(nodes), nodes)...);
}

// Helper to check if a description has target_idx in its inputs
template <size_t target_idx, typename Desc>
constexpr bool has_input()
{
    if constexpr (Desc::input_indices.index_count == 0)
    {
        return false;
    }
    else
    {
        return []<size_t... InIs>(std::index_sequence<InIs...>)
        {
            return ((Desc::input_indices.template index_at<InIs>() == target_idx) || ...);
        }(std::make_index_sequence<Desc::input_indices.index_count>{});
    }
}

// Helper to filter indices based on boolean pack
template <typename IndexSeq, bool... IncludeIndex>
struct filter_indices_helper;

template <size_t... Is, bool... IncludeIndex>
struct filter_indices_helper<std::index_sequence<Is...>, IncludeIndex...>
{
    static constexpr auto filter_one = []<size_t I, bool Include>()
    {
        if constexpr (Include)
        {
            return std::index_sequence<I>{};
        }
        else
        {
            return std::index_sequence<>{};
        }
    };

    static constexpr auto value = []()
    {
        using empty_seq         = std::index_sequence<>;
        constexpr auto filtered = (empty_seq{} + ... + filter_one.template operator()<Is, IncludeIndex>());

        return []<size_t... OutIs>(std::index_sequence<OutIs...>)
        {
            return NodeIndexList<OutIs...>{};
        }(filtered);
    }();
};

// Helper to find which nodes reference a given node index
template <size_t target_idx, typename... Descs>
constexpr auto find_output_indices_for()
{
    return filter_indices_helper<std::index_sequence_for<Descs...>, (has_input<target_idx, Descs>())...>::value;
}

// Second pass: Add output indices to each description
template <typename... Descs, size_t... Is>
constexpr auto add_output_indices(const std::tuple<Descs...>& initial_descs, std::index_sequence<Is...>)
{
    return std::make_tuple(
        []<size_t I>(const auto& desc)
        {
            constexpr auto output_indices = find_output_indices_for<I, Descs...>();

            return NodeDescription<typename std::tuple_element_t<I, std::tuple<Descs...>>::node_type, std::remove_cvref_t<decltype(desc.input_indices)>{}, output_indices>{ desc.value };
        }.template operator()<Is>(std::get<Is>(initial_descs))...);
}

// Main function to build all NodeDescriptions
template <typename... NodeTypes>
constexpr auto build_node_descriptions(const std::tuple<NodeTypes...>& nodes)
{
    // First pass: build with inputs only
    auto initial = build_initial_descriptions(nodes, std::index_sequence_for<NodeTypes...>{});

    // Second pass: add outputs
    return add_output_indices(initial, std::index_sequence_for<NodeTypes...>{});
}
} // namespace detail

template <typename OutputNode>
constexpr auto make_graph(OutputNode output_node)
{
    auto nodes        = collect_dependent_nodes(std::move(output_node));
    auto descriptions = detail::build_node_descriptions(nodes);

    return graph{ std::move(descriptions) };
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

    template <size_t I>
    static constexpr auto static_input_at() -> Id
    {
        static_assert(I < input_count);
        using id_at_t = std::tuple_element<I, decltype(input_ids)>::type;
        static_assert(is_constant_value<id_at_t>);
        return unwrap_value(id_at_t{});
    }

    constexpr CNode(value_t value, auto const&... input_ids) : value(std::move(value)), id{ cv_hash_fold(make_instance_id(value), input_ids...) }, input_ids{ input_ids... }
    {
    }

    constexpr CNode() : value{}, id{}, input_ids{ input_ids_t{}... }
    {
    }
};

template <typename T>
struct is_cnode_impl : std::false_type
{
};

template <typename... Ts>
struct is_cnode_impl<CNode<Ts...>> : std::true_type
{
};

template <typename T>
concept is_cnode = is_cnode_impl<std::remove_cvref_t<T>>::value;

template <is_cnode rhs_t, is_cnode lhs_t>
constexpr auto operator+(lhs_t const& lhs, rhs_t const& rhs)
{
    constexpr auto add_func = [](auto unwrapped_a, auto unwrapped_b)
    {
        return unwrapped_a + unwrapped_b;
    };
    return make_node(add_func, lhs, rhs);
}

template <is_cnode rhs_t, is_cnode lhs_t>
constexpr auto operator-(lhs_t const& lhs, rhs_t const& rhs)
{
    return make_node(
        [](auto a, auto b) -> decltype(a - b)
        {
            return a - b;
        },
        lhs,
        rhs);
}

template <is_cnode rhs_t, is_cnode lhs_t>
constexpr auto operator*(lhs_t const& lhs, rhs_t const& rhs)
{
    constexpr auto mul_func = [](auto unwrapped_a, auto unwrapped_b)
    {
        return unwrapped_a * unwrapped_b;
    };
    return make_node(mul_func, lhs, rhs);
}

template <is_cnode rhs_t, is_cnode lhs_t>
constexpr auto operator/(const lhs_t& lhs, rhs_t const& rhs)
{
    return make_node(
        cv_func<
            [](auto a, auto b) -> decltype(a / b)
            {
                return a / b;
            }>,
        lhs,
        rhs);
}

constexpr auto make_node(auto value, auto... inputs)
{
    using input_t = std::remove_cvref_t<decltype(value)>;
    if constexpr (is_cnode<input_t>)
    {
        return value;
    }
    else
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
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-variable"
            constexpr auto writer_instance = writer<unwrap_value(node.id), instance_t>{};
#pragma clang diagnostic pop
            return node;
        }
        else
        {
            // static_assert(VALID_AS_TEMPLATE_ARGUMENT(node.id), "Node ID must be a valid template argument (integral or enum type)");
            return node;
        }
    }
}

template <template <auto...> typename node_value_t, auto... other_values>
struct node_with_options
{
    static constexpr auto is_cursor_dependent_node = true;

    template <auto options>
    constexpr auto make()
    {
        return node_value_t<options, other_values...>{};
    }
};

template <typename T>
concept is_node_with_options = requires { T::is_cursor_dependent_node; };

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

    if constexpr (unwrapped_type<decltype(output_node)>::input_count == 0)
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
// OLD version with std::optional removed - see the newer implementation below
template <typename ExecutionOrder, std::size_t... Is>
constexpr auto find_node_index_impl(auto target_id, ExecutionOrder order, std::index_sequence<Is...>) -> std::size_t
{
    constexpr size_t INVALID_INDEX = SIZE_MAX;
    size_t result                  = INVALID_INDEX;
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
            ((get_id(nodes) == target_id ? (result = Is) : INVALID_INDEX), ...);
        },
        order);
    return result;
}

template <typename ExecutionOrder>
constexpr auto find_node_index(auto target_id, ExecutionOrder order)
{
    return find_node_index_impl(target_id, order, std::make_index_sequence<std::tuple_size_v<ExecutionOrder>>{});
}

} // namespace detail

// Helper for recursive graph visiting
template <typename VisitFunc, size_t I, typename GraphsTuple, typename ProcessedNodesTuple>
auto visit_graph_impl(VisitFunc visitor, GraphsTuple graphs_tuple, ProcessedNodesTuple processed_nodes)
{
    constexpr size_t node_count = std::tuple_element_t<0, GraphsTuple>::node_count;

    if constexpr (I >= node_count)
    {
        // We've processed all nodes, return the transformed graph
        return graph{ processed_nodes };
    }
    else
    {
        // Get node descriptions from all graphs
        auto get_desc = [&]<typename G>(G&& g) -> auto&
        {
            return std::get<I>(g.node_descriptions);
        };

        // Apply visitor to all graph nodes at position I
        auto result = std::apply(
            [&](auto&&... graphs)
            {
                return visitor(get_desc(graphs).value...);
            },
            graphs_tuple);

        // Get the first graph's node description for structure info
        auto& first_desc   = get_desc(std::get<0>(graphs_tuple));
        using first_desc_t = std::remove_cvref_t<decltype(first_desc)>;

        // Create new node description with transformed value
        auto result_node = first_desc_t::with_new_value(result);

        // Add to processed nodes and recurse
        auto new_processed = std::tuple_cat(processed_nodes, std::make_tuple(result_node));
        return visit_graph_impl<VisitFunc, I + 1>(visitor, graphs_tuple, new_processed);
    }
}

// PARALLEL GRAPH VISITOR
// Visits N graphs with same shape simultaneously, passing node values to visitor
// Since all graphs have the same structure, we can process nodes in order
template <typename VisitFunc, typename... Graphs>
auto visit_graph(VisitFunc visitor, Graphs... graphs)
{
    static_assert(sizeof...(Graphs) > 0, "At least one graph required");

    // Start recursive processing with empty processed nodes
    return visit_graph_impl<VisitFunc, 0>(visitor, std::make_tuple(graphs...), std::tuple<>{});
}

////////////////////////////////////////////////////////////
// FLOW VISITOR
// Visits one graph in execution order, passing computed input values directly to visitor
// Visitor signature: (value) -> result_value for leaf nodes
//                   (value, input1, input2, ..., inputN) -> result_value for non-leaf nodes
// Returns the result of visiting the output node

// Helper to process nodes recursively
template <typename VisitFunc, typename Graph, size_t I, typename CurrentResults>
constexpr auto visit_flow_inputs_impl(VisitFunc visitor, Graph graph, CurrentResults current_results = std::tuple<>{})
{
    if constexpr (I >= graph.node_count)
    {
        return current_results;
    }
    else
    {

        // Get the node description from graph
        const auto desc = std::get<I>(graph.node_descriptions);

        auto result = [&]<size_t... InIs>(std::index_sequence<InIs...>)
        {
            constexpr auto f = [](auto visitor, auto node_value, auto... input_values)
            {
                return visitor(node_value, input_values...);
            };
            // return apply_values<f>(visitor, desc.value, std::get<desc.input_indices.template index_at<InIs>()>(current_results)...);
            return f(visitor, desc.value, std::get<desc.input_indices.template index_at<InIs>()>(current_results)...);
        }(std::make_index_sequence<decltype(desc.input_indices)::index_count>{});

        auto new_results = std::tuple_cat(current_results, std::make_tuple(result));
        return visit_flow_inputs_impl<VisitFunc, Graph, I + 1>(visitor, graph, new_results);
    }
}

template <typename VisitFunc, typename Graph, size_t I, typename CurrentResults>
constexpr auto visit_flow_outputs_impl(VisitFunc visitor, Graph graph, CurrentResults current_results = std::tuple<>{})
{
    if constexpr (I < 0)
    {
        return current_results;
    }
    else
    {

        // Get the node description from graph
        const auto desc = std::get<I>(graph.node_descriptions);

        auto result = [&]<size_t... Is>(std::index_sequence<Is...>)
        {
            constexpr auto f = [](auto visitor, auto node_value, auto... input_values)
            {
                return visitor(node_value, input_values...);
            };
            // return apply_values<f>(visitor, desc.value, std::get<desc.output_indices.template index_at<Is>()>(current_results)...);
            return f(visitor, desc.value, std::get<desc.output_indices.template index_at<Is>()>(current_results)...);
        }(std::make_index_sequence<decltype(desc.input_indices)::index_count>{});

        auto new_results = std::tuple_cat(current_results, std::make_tuple(result));
        return visit_flow_outputs_impl<VisitFunc, Graph, I - 1>(visitor, graph, new_results);
    }
}

template <typename VisitFunc, typename Graph>
constexpr auto visit_flow(VisitFunc visitor, Graph graph)
{
    auto all_results = visit_flow_inputs_impl<VisitFunc, Graph, 0>(visitor, graph, std::tuple<>{});
    return std::get<graph.node_count - 1>(all_results);
}

template <typename VisitFunc, typename Graph>
constexpr auto visit_flow_transform(VisitFunc visitor, Graph in_graph)
{
    auto all_results = visit_flow_inputs_impl<VisitFunc, Graph, 0>(visitor, in_graph, std::tuple<>{});
    auto new_graph   = [&]<size_t... Is>(std::index_sequence<Is...>)
    {
        return graph{ NodeDescription<std::tuple_element_t<Is, decltype(all_results)>, std::get<Is>(in_graph.node_descriptions).input_indices, std::get<Is>(in_graph.node_descriptions).output_indices>{ std::get<Is>(std::move(all_results)) }... };
    }(std::make_index_sequence<in_graph.node_count>{});

    return new_graph;
}

template <typename VisitFunc, typename Graph>
constexpr auto visit_flow_reverse(VisitFunc visitor, Graph graph)
{
    auto all_results = visit_flow_outputs_impl<VisitFunc, Graph, graph.node_count - 1>(visitor, graph);
    return std::get<graph.node_count - 1>(all_results);
}

template <typename VisitFunc, typename Graph>
constexpr auto visit_flow_transform_outputs(VisitFunc visitor, Graph in_graph)
{
    auto all_results = visit_flow_outputs_impl<VisitFunc, Graph, in_graph.node_count - 1>(visitor, in_graph);
    auto new_graph   = std::apply(
        [&]<size_t... Is>(std::index_sequence<Is...>)
        {
            return graph(NodeDescription(std::get<in_graph.node_count - Is>(all_results), std::get<Is>(in_graph.node_descriptions).input_indices, std::get<Is>(in_graph.node_descriptions).output_indices)...);
        },
        std::make_index_sequence<in_graph.node_count>{});

    return new_graph;
}

// Test code removed - was referencing undefined cv_n2 and cv_n3

} // namespace digraph