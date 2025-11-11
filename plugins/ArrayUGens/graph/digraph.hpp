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
#include <simd/all.hpp>
#include <tuple_utils.hpp>
#include <type_lookup.hpp>
#include <type_traits>
#include <util/forward_move.hpp>

#include <cassert>
#include <functional>
#include <tuple>
#include <typeinfo>
#include <utility>

namespace phs
{

namespace digraph
{

namespace detail
{

// Forward declaration for recursive dependency collection
template <typename node_type_t, typename visited_tuple_t>
constexpr auto collect_deps_with_visited(node_type_t output_node, visited_tuple_t visited);

} // namespace detail

////////////////////////////////////////////////////////////
// CORE NODE TYPE

class const_ref_wrapper
{
    const void* ptr_            = nullptr;
    const std::type_info* type_ = nullptr;

public:
    template <typename T>
    const_ref_wrapper(const T& ref)
        : ptr_(&ref),
          type_(&typeid(T))
    {
    }

    template <typename T>
    auto get() const -> const T&
    {
        if (type_ != &typeid(T))
        {
            throw std::bad_cast();
        }
        return *static_cast<const T*>(ptr_);
    }

    [[nodiscard]] auto raw_ptr() const -> const void*
    {
        return ptr_;
    }
    [[nodiscard]] auto type() const -> const std::type_info&
    {
        return *type_;
    }
};

template <size_t... indices_v>
struct node_index_list
{
    static constexpr auto index_count = sizeof...(indices_v);

    template <size_t i>
    static constexpr auto index_at() -> size_t
    {
        if constexpr (sizeof...(indices_v) == 0)
        {
            static_assert(i < 1, "Index out of bounds for empty NodeIndexList");
            return 0; // Never reached due to static_assert
        }
        else
        {
            static_assert(i < sizeof...(indices_v), "Index out of bounds");
            static constexpr auto indices = std::array{ indices_v... };
            return indices[i];
        }
    }
};

template <typename T, auto inputs_v, auto outputs_v>
struct node_description
{
    using node_type = T;
    T value;

    static constexpr auto input_indices  = inputs_v;
    static constexpr auto output_indices = outputs_v;

    static constexpr size_t input_count  = decltype(input_indices)::index_count;
    static constexpr size_t output_count = decltype(output_indices)::index_count;

    constexpr node_description(T value)
        : value{ std::move(value) }
    {
    }

    // [[nodiscard]] constexpr auto id() const -> uid
    // {
    //     return hash_fold(
    //         value.id,
    //         std::apply(
    //             [](auto... idx)
    //             {
    //                 return hash_hold(idx...);
    //             },
    //             inputs_v.values),
    //         std::apply(
    //             [](auto... idx)
    //             {
    //                 return hash_fold(idx...);
    //             },
    //             outputs_v.values));
    // }

    template <typename NewT>
    static constexpr auto with_new_value(NewT v)
    {
        return node_description<NewT, inputs_v, outputs_v>{ std::move(v) };
    }

    template <size_t I>
    static constexpr decltype(auto) input_at()
    {
        return decltype(inputs_v)::template index_at<I>();
    }
};

// Helper to extract the Ith NodeDescription's input count
template <size_t I, typename... node_descs_t>
struct get_input_count
{
    static constexpr size_t value = std::tuple_element_t<I, std::tuple<node_descs_t...>>::input_count;
};

// Helper to extract the Ith NodeDescription's output count
template <size_t I, typename... node_descs_t>
struct get_output_count
{
    static constexpr size_t value = std::tuple_element_t<I, std::tuple<node_descs_t...>>::output_count;
};

template <typename... node_descriptions_t>
auto make_graph(node_descriptions_t... descs);

template <typename... node_descriptions_t>
struct graph
{
    static constexpr size_t node_count = sizeof...(node_descriptions_t);

    using descriptions_tuple_t = std::tuple<node_descriptions_t...>;

    // Store the node descriptions which contain both the node values and the index arrays
    std::tuple<node_descriptions_t...> node_descriptions;

    // [[nodiscard]] constexpr auto id() const -> uid
    // {
    //     return std::apply(
    //         [](auto&&... descs)
    //         {
    //             return hash_fold(descs.id()...);
    //         },
    //         node_descriptions);
    // }

    explicit constexpr graph(std::tuple<node_descriptions_t...> descs)
        : node_descriptions{ std::move(descs) }
    {
    }

    explicit constexpr graph(node_descriptions_t... descs)
        : node_descriptions{ descs... }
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
        return iterated<node_count>(
            [&]<size_t... idx>()
            {
                return std::tuple_cat(
                    (get_input_count<idx, node_descriptions_t...>::value == 0 ? std::make_tuple(std::ref(std::get<idx>(node_descriptions)))
                                                                              : std::tuple<>{})...);
            })();
    }

    template <size_t I>
    constexpr auto get_node() const
    {
        return std::get<I>(node_descriptions).node_value;
    }

    template <typename... values_t>
    constexpr auto with_new_values(values_t... values) const
    {
        static_assert(sizeof...(values_t) == node_count, "Number of new values must match number of nodes in graph");

        return iterated<node_count>(
            [&]<size_t... index>()
            {
                return make_graph(std::get<index>(node_descriptions).with_new_value(std::move(values))...);
            })();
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

    template <size_t I>
    constexpr auto at() const -> const auto&
    {
        return std::get<I>(node_descriptions);
    }

    template <size_t I>
    constexpr auto at() -> auto&
    {
        return std::get<I>(node_descriptions);
    }
};

template <typename... node_descriptions_t>
auto make_graph(node_descriptions_t... descs)
{
    return graph<node_descriptions_t...>{ std::move(descs)... };
}

template <typename... node_descriptions_t>
graph(node_descriptions_t...) -> graph<node_descriptions_t...>;

namespace detail
{
// Helper to extract ID from different node types
template <typename T>
constexpr auto get_node_id() -> uid
{
    if constexpr (requires { T::id; } && std::is_same_v<std::remove_const_t<decltype(T::id)>, uid>)
    {
        // Node has static id
        return T::id;
    }
    else if constexpr (requires { typename T::id_t; })
    {
        // CNode has id as a type parameter
        using id_type = typename T::id_t;
        if constexpr (is_cv_any<id_type>)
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
        return uid{};
    }
}

// Helper to find the index of a node with given ID in a tuple
template <uid target_id, size_t I = 0, typename... NodeTypes>
constexpr auto find_node_index_impl() -> size_t
{
    if constexpr (I >= sizeof...(NodeTypes))
    {
        return SIZE_MAX; // Not found
    }
    else
    {
        using node_type   = std::tuple_element_t<I, std::tuple<NodeTypes...>>;
        constexpr auto id = get_node_id<std::remove_cvref_t<decltype(unwrap_value(std::declval<node_type>()))>>();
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

// Helper to compute a single input index
template <size_t I, typename node_type_unwrapped_t, typename... all_node_types_t>
struct compute_input_index
{
    static constexpr size_t value = []()
    {
        if constexpr (I < node_type_unwrapped_t::input_count)
        {
            constexpr uid input_id = node_type_unwrapped_t::template static_input_at<I>();
            return detail::find_node_index_impl<input_id, 0, all_node_types_t...>();
        }
        else
        {
            return SIZE_MAX;
        }
    }();
};

// Build a single NodeDescription from a node and its position in the tuple
template <size_t node_idx, typename node_type_t, typename... all_node_types_t>
constexpr auto make_node_description(node_type_t node, const std::tuple<all_node_types_t...>&)
{
    constexpr size_t input_count = unwrap_value(node).input_count;

    // Fill input indices - since Node types have compile-time input IDs,
    // we need to extract them from the type rather than the value
    using node_type_unwrapped = std::remove_cvref_t<decltype(unwrap_value(node))>;

    constexpr auto input_indices = iterated<input_count>(
        [&]<size_t... idx>()
        {
            return node_index_list<compute_input_index<idx, node_type_unwrapped, all_node_types_t...>::value...>{};
        })();

    // Output indices will be filled in a second pass
    const auto value = unwrap_value(node).value;
    return node_description<decltype(value), input_indices, node_index_list<>{}>{ value };
}

// Operator+ for concatenating index_sequences
template <size_t... As, size_t... Bs>
constexpr auto operator+(std::index_sequence<As...>, std::index_sequence<Bs...>)
{
    return std::index_sequence<As..., Bs...>{};
}

// Helper to compute output indices for a node at compile time
template <size_t target_idx, typename... node_types_t>
constexpr auto compute_output_indices()
{
    using target_node =
        std::remove_cvref_t<decltype(unwrap_value(std::declval<std::tuple_element_t<target_idx, std::tuple<node_types_t...>>>()))>;
    constexpr uid target_id = get_node_id<target_node>();

    return iterated<sizeof...(node_types_t)>(
        [&]<size_t... idx>()
        {
            // For each index, include it if it references the target
            constexpr auto filtered =
                ((idx != target_idx && node_references<std::tuple_element_t<idx, std::tuple<node_types_t...>>, target_id>()
                      ? std::index_sequence<idx>{}
                      : std::index_sequence<>{})
                 + ...);

            return []<size_t... out_idx>(std::index_sequence<out_idx...>)
            {
                return node_index_list<out_idx...>{};
            }(filtered);
        })();
}

// First pass: Build NodeDescriptions with only input indices
template <typename... node_types_t, size_t... idx>
constexpr auto build_initial_descriptions(const std::tuple<node_types_t...>& nodes, std::index_sequence<idx...>)
{
    return std::make_tuple(make_node_description<idx>(std::get<idx>(nodes), nodes)...);
}

// Helper to check if a description has target_idx in its inputs
template <size_t target_idx, typename desc_t>
constexpr auto has_input() -> bool
{
    if constexpr (desc_t::input_indices.index_count == 0)
    {
        return false;
    }
    else
    {
        return iterated<desc_t::input_indices.index_count>(
            [&]<size_t... InIs>()
            {
                return ((desc_t::input_indices.template index_at<InIs>() == target_idx) || ...);
            })();
    }
}

// Helper to filter indices based on boolean pack
template <typename index_seq_t, bool... include_index>
struct filter_indices_helper;

template <size_t... filter_idx, bool... include_index>
struct filter_indices_helper<std::index_sequence<filter_idx...>, include_index...>
{
    static constexpr auto filter_one = []<size_t idx, bool include>()
    {
        if constexpr (include)
        {
            return std::index_sequence<idx>{};
        }
        else
        {
            return std::index_sequence<>{};
        }
    };

    static constexpr auto value = []()
    {
        using empty_seq         = std::index_sequence<>;
        constexpr auto filtered = (empty_seq{} + ... + filter_one.template operator()<filter_idx, include_index>());

        return []<size_t... OutIs>(std::index_sequence<OutIs...>)
        {
            return node_index_list<OutIs...>{};
        }(filtered);
    }();
};

// Helper to find which nodes reference a given node index
template <size_t target_idx, typename... descs_t>
constexpr auto find_output_indices_for()
{
    return filter_indices_helper<std::index_sequence_for<descs_t...>, (has_input<target_idx, descs_t>())...>::value;
}

// Second pass: Add output indices to each description
template <typename... descs_t, size_t... Is>
constexpr auto add_output_indices(const std::tuple<descs_t...>& initial_descs, std::index_sequence<Is...>)
{
    return std::make_tuple(
        []<size_t I>(const auto& desc)
        {
            constexpr auto output_indices = find_output_indices_for<I, descs_t...>();

            return node_description<
                typename std::tuple_element_t<I, std::tuple<descs_t...>>::node_type, std::remove_cvref_t<decltype(desc.input_indices)>{},
                output_indices>{ desc.value };
        }.template operator()<Is>(std::get<Is>(initial_descs))...);
}

// Main function to build all NodeDescriptions
template <typename... node_types_t>
constexpr auto build_node_descriptions(const std::tuple<node_types_t...>& nodes)
{
    // First pass: build with inputs only
    auto initial = build_initial_descriptions(nodes, std::index_sequence_for<node_types_t...>{});

    // Second pass: add outputs
    return add_output_indices(initial, std::index_sequence_for<node_types_t...>{});
}
} // namespace detail

template <typename _t>
concept is_graph_lambda = requires(_t f) {
    { f() };
};

template <typename output_node_t>
constexpr auto make_graph(output_node_t output_node)
{
    if constexpr (is_graph_lambda<output_node_t>)
    {
        return make_graph(output_node());
    }
    else
    {
        auto nodes        = detail::collect_deps_with_visited(std::move(output_node), std::tuple{});
        auto descriptions = detail::build_node_descriptions(nodes);

        return graph{ std::move(descriptions) };
    }
}

template <typename T>
constexpr auto make_type_id() -> uid
{
    using base_t = std::remove_cvref_t<T>;
    return unique_id<base_t>();
}

constexpr auto cv_hash_fold = cv_func<[](auto... values)
                                      {
                                          return hash_fold(values...);
                                      }>;

template <typename T>
constexpr auto make_instance_id(T value)
{
    if constexpr (requires { value.id(); })
    {
        return value.id();
    }
    else if constexpr (requires { value.id; })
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
                                                 if constexpr (requires { value.id(); })
                                                 {
                                                     return cv_hash_fold(type_id, value.id());
                                                 }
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

template <typename value_t, uid... input_ids_t>
// requires(std::is_empty_v<value_t>) // @TODO: this need to also check if MEMBERS are empty also
struct node
{
    const value_t value;

    constexpr static uid id = unique_id<node>();
    static constexpr std::tuple input_ids{ input_ids_t... };
    static constexpr auto input_count = sizeof...(input_ids_t);

    template <size_t I>
    [[nodiscard]] constexpr auto input_at() const -> uid
    {
        static_assert(I < input_count);
        return unwrap_value(std::get<I>(input_ids));
    }

    template <size_t I>
    static constexpr auto static_input_at() -> uid
    {
        static_assert(I < input_count);
        return std::get<I>(input_ids);
    }
};

template <typename T>
struct is_node_impl : std::false_type
{
};

template <typename Ts, auto... Ids>
struct is_node_impl<node<Ts, Ids...>> : std::true_type
{
};

template <typename T>
concept is_node = is_node_impl<std::remove_cvref_t<T>>::value;

template <is_node rhs_t, is_node lhs_t>
constexpr auto operator+(lhs_t const& lhs, rhs_t const& rhs)
{
    constexpr auto add_func = [](auto unwrapped_a, auto unwrapped_b)
    {
        return unwrapped_a + unwrapped_b;
    };
    return make_node(add_func, lhs, rhs);
}

template <is_node rhs_t, is_node lhs_t>
constexpr auto operator-(lhs_t const& lhs, rhs_t const& rhs)
{
    return make_node(
        [](auto a, auto b) -> decltype(a - b)
        {
            return a - b;
        },
        lhs, rhs);
}

template <is_node rhs_t, is_node lhs_t>
constexpr auto operator*(lhs_t const& lhs, rhs_t const& rhs)
{
    constexpr auto mul_func = [](auto unwrapped_a, auto unwrapped_b)
    {
        return unwrapped_a * unwrapped_b;
    };
    return make_node(mul_func, lhs, rhs);
}

template <is_node rhs_t, is_node lhs_t>
constexpr auto operator/(const lhs_t& lhs, rhs_t const& rhs)
{
    return make_node(
        cv_func<
            [](auto a, auto b) -> decltype(a / b)
            {
                return a / b;
            }>,
        lhs, rhs);
}

constexpr auto make_node(auto value, auto... inputs)
{
    using input_t = std::remove_cvref_t<decltype(value)>;
    if constexpr (is_node<input_t>)
    {
        static_assert(sizeof...(inputs) == 0, "Cannot wrap a node with additional inputs");
        return value;
    }
    else
    {
        auto new_node = node<input_t, make_instance_id(inputs)...>{ std::move(value) };

        // IMPORTANT: Store the node id, so we can recall the type later.
        [[maybe_unused]] constexpr auto writer_instance = writer<unwrap_value(new_node.id), decltype(new_node)>{};

        return new_node;
    }
}

template <template <auto...> typename node_value_t>
struct node_with_options
{
    static constexpr auto is_node_with_options = true;

    template <typename... args_t>
    struct with_args_impl
    {
        static constexpr auto is_node_with_options = true;

        with_args_impl(args_t... args)
            : args{ std::move(args)... }
        {
        }

        std::tuple<args_t...> args;

        template <auto options>
        constexpr auto make()
        {
            return std::apply(
                [&](auto&&... unpacked_args)
                {
                    return node_value_t<options>{ fwd(unpacked_args)... };
                },
                args);
        }
    };

    template <typename... args_t>
    static auto with_args(args_t&&... args)
    {
        return with_args_impl<args_t...>{ fwd(args)... };
    }

    template <auto options>
    constexpr auto make()
    {
        return node_value_t<options>{};
    }
};

template <typename T>
concept is_node_with_options = requires { T::is_node_with_options; };

template <uid node_id>
using node_from_id_t = typename decltype(get(reader<node_id>{}))::type;

namespace detail
{
// Recursive helper to thread visited set through inputs sequentially
template <std::size_t index, std::size_t total, typename visited_tuple_t, typename node_type_t>
constexpr auto collect_input_deps_recursive(node_type_t output_node, visited_tuple_t visited)
{
    if constexpr (index >= total)
    {
        return visited;
    }
    else
    {
        // Process input I and recurse for the next input
        constexpr auto input_id = apply_values<[](auto n)
                                               {
                                                   return n.template input_at<index>();
                                               }>(output_node);

        // static_assert(is_cv_any<decltype(input_id)>);

        if constexpr (is_cv_any<decltype(input_id)>)
        {
            using input_type = node_from_id_t<input_id.get()>;

            auto with_current_input = collect_deps_with_visited(input_type{}, visited);
            return collect_input_deps_recursive<index + 1, total>(output_node, with_current_input);
        }
        else if constexpr (std::is_empty_v<node_from_id_t<unwrap_value(input_id)>>)
        {
            // InputType is empty, so we can just construct it and proceed
            using input_type        = node_from_id_t<input_id.get()>;
            auto with_current_input = collect_deps_with_visited(cv<input_type{}>, visited);
            return collect_input_deps_recursive<index + 1, total>(output_node, with_current_input);
        }
        else
        {
            using input_type = node_from_id_t<input_id>; // Dummy type to trigger static_assert
            static_assert(!is_cv_any<input_type>, "constexpr collecting of inputs is only possible with const values");
            return input_type{};
        }
    }
}

// Helper to collect dependencies from all inputs generically, threading visited set sequentially
template <typename visited_tuple_t, typename node_type_t>
constexpr auto collect_all_input_deps_sequential(node_type_t output_node, visited_tuple_t visited)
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
// GRAPH ANALYSIS

// Recursive dependency collection with deduplication
template <typename node_type_t, typename visited_tuple_t>
constexpr auto detail::collect_deps_with_visited(node_type_t output_node, visited_tuple_t visited)
{
    // If already visited, return current visited set
    constexpr bool visited_already = tuple_contains_id(output_node, visited);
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

////////////////////////////////////////////////////////////
// GRAPH TRANSFORMATION

////////////////////////////////////////////////////////////
// VISITORS

// Helper for recursive graph visiting
template <typename visit_func_t, size_t I, typename graphs_tuple_t, typename processed_nodes_tuple_t>
auto visit_map_impl(visit_func_t visitor, graphs_tuple_t graphs_tuple, processed_nodes_tuple_t processed_nodes)
{
    constexpr size_t node_count = std::tuple_element_t<0, graphs_tuple_t>::node_count;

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
        return visit_map_impl<visit_func_t, I + 1>(visitor, graphs_tuple, new_processed);
    }
}

// PARALLEL GRAPH VISITOR
// Visits N graphs with same shape simultaneously, passing node values to visitor
// Since all graphs have the same structure, we can process nodes in order
template <typename visit_func_t, typename... graphs_t>
auto visit_map(visit_func_t visitor, graphs_t... graphs)
{
    static_assert(sizeof...(graphs_t) > 0, "At least one graph required");

    // Start recursive processing with empty processed nodes
    return visit_map_impl<visit_func_t, 0>(visitor, std::make_tuple(graphs...), std::tuple<>{});
}

////////////////////////////////////////////////////////////
// FOLD VISITOR
// Visits one graph in execution order, passing computed input values directly to visitor
// Visitor signature: (value) -> result_value for leaf nodes
//                   (value, input1, input2, ..., inputN) -> result_value for non-leaf nodes
// Returns the result of visiting the output node
//
// Fork-point aware traversal:
// - Nodes with output_count > 1 ("fork points") are computed once and stored.
// - Nodes with output_count <= 1 are computed inline via pure recursion.
// - Recursion stops at fork points and reads from a dense storage tuple.
// - A compile-time map translates node index → storage slot index.
// - The storage tuple contains ONLY fork-point results (no monostate padding).
// - Recursion depth = longest chain between fork points.

// Helper: is node I a fork point (multiple readers)?
template <size_t I, typename graph_t>
constexpr bool is_fork_point_v = std::tuple_element_t<I, typename std::remove_cvref_t<graph_t>::descriptions_tuple_t>::output_count > 1;

// Compile-time map from node index → dense storage slot index.
// Fork points get sequential slot indices; non-fork nodes get size_t(-1).
template <typename graph_t>
struct fork_point_map
{
    static constexpr size_t N       = std::remove_cvref_t<graph_t>::node_count;
    static constexpr size_t no_slot = static_cast<size_t>(-1);

    std::array<size_t, N> node_to_slot{};
    size_t fork_count = 0;

    constexpr fork_point_map()
    {
        using raw_t = std::remove_cvref_t<graph_t>;
        // Walk descriptions tuple at compile time via index sequence
        [&]<size_t... Is>(std::index_sequence<Is...>)
        {
            (
                [&]()
                {
                    if constexpr (std::tuple_element_t<Is, typename raw_t::descriptions_tuple_t>::output_count > 1)
                    {
                        node_to_slot[Is] = fork_count++;
                    }
                    else
                    {
                        node_to_slot[Is] = no_slot;
                    }
                }(),
                ...);
        }(std::make_index_sequence<N>{});
    }

    constexpr bool is_fork(size_t node_index) const
    {
        return node_to_slot[node_index] != no_slot;
    }
    constexpr size_t slot(size_t node_index) const
    {
        return node_to_slot[node_index];
    }
};

// Recursive inline computation that stops at fork points (reads from dense storage).
template <size_t I, auto fork_map>
constexpr auto visit_fold_inline(auto& visitor, auto&& graph, auto& results)
{
    auto& desc = std::get<I>(graph.node_descriptions);

    return iterated<desc.input_indices.index_count>(
        [&]<size_t... InIs>()
        {
            return visitor(
                desc.value,
                [&]() -> decltype(auto)
                {
                    constexpr size_t input_index = desc.input_indices.template index_at<InIs>();
                    if constexpr (fork_map.is_fork(input_index))
                    {
                        return std::get<fork_map.slot(input_index)>(results);
                    }
                    else
                    {
                        return visit_fold_inline<input_index, fork_map>(visitor, fwd(graph), results);
                    }
                }()...);
        })();
}

// Forward iteration: only fork points are computed and stored (dense tuple).
template <size_t I, auto fork_map, typename results_t = std::monostate>
constexpr auto visit_fold_inputs_fork(auto& visitor, auto&& graph, results_t results = std::monostate{})
{
    constexpr auto accumulate = [](auto&& results, auto&& result)
    {
        if constexpr (std::is_same_v<std::monostate, std::remove_cvref_t<decltype(results)>>)
        {
            return std::make_tuple(std::move(result));
        }
        else
        {
            return std::tuple_cat(std::move(results), std::make_tuple(std::move(result)));
        }
    };

    if constexpr (I >= fork_map.N)
    {
        return results;
    }
    else if constexpr (!fork_map.is_fork(I))
    {
        // Not a fork point: skip entirely
        return visit_fold_inputs_fork<I + 1, fork_map>(visitor, fwd(graph), std::move(results));
    }
    else
    {
        // Fork point: compute via inline recursion (stops at earlier fork points in storage)
        auto result = visit_fold_inline<I, fork_map>(visitor, fwd(graph), results);

        auto new_results = accumulate(std::move(results), std::move(result));
        return visit_fold_inputs_fork<I + 1, fork_map>(visitor, fwd(graph), std::move(new_results));
    }
}

template <typename visit_func_t, typename graph_t>
constexpr auto visit_fold(visit_func_t&& visitor, graph_t&& graph)
{
    using graph_raw_t     = std::remove_cvref_t<graph_t>;
    constexpr auto output = graph_raw_t::node_count - 1;

    constexpr auto fork_map = fork_point_map<graph_raw_t>{};

    if constexpr (fork_map.fork_count == 0)
    {
        // No fork points: pure recursion, no storage overhead at all
        auto visitor_ref = visitor;
        std::monostate no_storage;
        return visit_fold_inline<output, fork_map>(visitor_ref, fwd(graph), no_storage);
    }
    else
    {
        // Has fork points: compute fork-point results first, then inline the output
        auto visitor_ref  = visitor;
        auto fork_results = visit_fold_inputs_fork<0, fork_map>(visitor_ref, fwd(graph));

        // Now compute the output node using stored fork-point results
        if constexpr (fork_map.is_fork(output))
        {
            return std::get<fork_map.slot(output)>(fork_results);
        }
        else
        {
            return visit_fold_inline<output, fork_map>(visitor_ref, fwd(graph), fork_results);
        }
    }
}

// ── visit_fold_all: returns all node results (needs accumulation) ──
// Uses fork-point-aware forward iteration for computing each node,
// but stores ALL results (not just fork points) for visit_fold_all/transform.

template <size_t I, typename visit_func_t, typename graph_t, typename results_t = std::monostate>
constexpr auto visit_fold_inputs_all(
    visit_func_t&& visitor, graph_t&& graph, auto&& accumulate_result, auto&& get_result, results_t results = std::monostate{})
{
    if constexpr (I >= graph.node_count)
    {
        return results;
    }
    else
    {
        auto& desc = std::get<I>(graph.node_descriptions);

        auto result = iterated<desc.input_indices.index_count>(
            [&]<size_t... InIs>()
            {
                constexpr auto f = [](auto&& visitor, auto&& node_value, auto&&... input_values)
                {
                    return visitor(fwd(node_value), fwd(input_values)...);
                };

                return f(visitor, desc.value, get_result.template operator()<desc.input_indices.template index_at<InIs>()>(results)...);
            })();

        auto new_results = accumulate_result(std::move(results), std::move(result));

        return visit_fold_inputs_all<I + 1>(fwd(visitor), fwd(graph), fwd(accumulate_result), fwd(get_result), std::move(new_results));
    }
}

template <size_t index, typename visit_func_t, typename graph_t, typename results_t = std::monostate>
constexpr auto visit_fold_outputs_impl(
    visit_func_t&& visitor, graph_t&& graph, auto&& accumulate_result, auto&& get_result, results_t results = std::monostate{})
{
    if constexpr (index < 0)
    {
        return results;
    }
    else
    {
        const auto& desc = std::get<index>(graph.node_descriptions);

        auto result = iterated<desc.output_indices.index_count>(
            [&]<size_t... out_index>()
            {
                constexpr auto f = [](auto&& visitor, auto&& node_value, auto&&... output_values)
                {
                    return visitor(fwd(node_value), fwd(output_values)...);
                };

                return f(
                    visitor, desc.value, get_result.template operator()<desc.input_indices.template index_at<out_index>()>(results)...);
            })();

        auto new_results = accumulate_result(std::move(results), std::move(result));

        return visit_fold_outputs_impl<index - 1>(
            fwd(visitor), fwd(graph), fwd(accumulate_result), fwd(get_result), std::move(new_results));
    }
}

constexpr auto get_from_tuple = []<size_t index>(auto& results)
{
    return std::get<index>(results);
};

constexpr auto accumulate_tuple = [](auto&& results, auto&& result)
{
    if constexpr (std::is_same_v<std::monostate, std::remove_cvref_t<decltype(results)>>)
    {
        return std::make_tuple(std::move(result));
    }
    else
    {
        return std::tuple_cat(std::move(results), std::make_tuple(std::move(result)));
    }
};

constexpr auto get_from_pair_tuple = []<size_t index>(auto& results)
{
    return std::get<index>(std::get<0>(results)); // Get from left tuple
};

constexpr auto accumulate_pair_tuple = [](auto&& results, auto&& result_pair)
{
    if constexpr (std::is_same_v<std::monostate, std::remove_cvref_t<decltype(results)>>)
    {
        return std::make_tuple(std::make_tuple(std::get<0>(std::move(result_pair))), std::make_tuple(std::get<1>(std::move(result_pair))));
    }
    else
    {
        return std::make_tuple(
            std::tuple_cat(std::move(std::get<0>(results)), std::make_tuple(std::get<0>(std::move(result_pair)))),
            std::tuple_cat(std::move(std::get<1>(results)), std::make_tuple(std::get<1>(std::move(result_pair)))));
    }
};

template <typename visit_func_t, typename graph_t>
constexpr auto visit_fold_all(visit_func_t&& visitor, graph_t&& graph)
{
    auto all_results = visit_fold_inputs_all<0>(fwd(visitor), fwd(graph), accumulate_tuple, get_from_tuple);
    return all_results;
}

template <typename visit_func_t, typename graph_t>
constexpr auto visit_fold_transform(visit_func_t&& visitor, graph_t&& in_graph)
{
    auto all_results = visit_fold_inputs_all<0>(fwd(visitor), fwd(in_graph), accumulate_tuple, get_from_tuple);

    auto new_graph = iterated<in_graph.node_count>(
        [&]<size_t... Is>()
        {
            return graph{ node_description<
                std::tuple_element_t<Is, decltype(all_results)>, std::get<Is>(in_graph.node_descriptions).input_indices,
                std::get<Is>(in_graph.node_descriptions).output_indices>{ std::get<Is>(std::move(all_results)) }... };
        })();

    return new_graph;
}

template <typename visit_func_t, typename graph_t>
constexpr auto visit_fold_reverse(visit_func_t&& visitor, graph_t&& graph)
{
    auto all_results = visit_fold_outputs_impl<graph.node_count - 1>(fwd(visitor), fwd(graph), accumulate_tuple, get_from_tuple);
    return std::get<graph.node_count - 1>(all_results);
}

template <typename visit_func_t, typename graph_t>
constexpr auto visit_fold_transform_outputs(visit_func_t&& visitor, graph_t&& in_graph)
{
    auto all_results = visit_fold_outputs_impl<in_graph.node_count - 1>(fwd(visitor), fwd(in_graph), accumulate_tuple, get_from_tuple);
    auto new_graph   = iterated<in_graph.node_count>(
        [&]<size_t... Is>()
        {
            return graph(node_description(
                std::get<in_graph.node_count - Is>(all_results), std::get<Is>(in_graph.node_descriptions).input_indices,
                std::get<Is>(in_graph.node_descriptions).output_indices)...);
        })();

    return new_graph;
}

template <typename visit_func_t, typename graph_t>
constexpr auto visit_fold_pair(visit_func_t&& visitor, graph_t&& graph)
{
    auto all_results = visit_fold_inputs_all<0>(fwd(visitor), fwd(graph), accumulate_pair_tuple, get_from_pair_tuple);
    return std::make_pair(std::get<graph.node_count - 1>(std::get<0>(all_results)), std::get<1>(all_results));
}

constexpr auto get_from_stateful_tuple = []<size_t index>(auto& results)
{
    return std::get<index>(std::get<0>(results)); // Get from left tuple (results)
};

constexpr auto accumulate_stateful_tuple = [](auto&& results, auto&& result_pair)
{
    if constexpr (std::is_same_v<std::monostate, std::remove_cvref_t<decltype(results)>>)
    {
        return std::make_tuple(std::make_tuple(std::get<0>(std::move(result_pair))), std::make_tuple(std::get<1>(std::move(result_pair))));
    }
    else
    {
        return std::make_tuple(
            std::tuple_cat(std::move(std::get<0>(results)), std::make_tuple(std::get<0>(std::move(result_pair)))),
            std::tuple_cat(std::move(std::get<1>(results)), std::make_tuple(std::get<1>(std::move(result_pair)))));
    }
};

template <size_t I, typename visit_func_t, typename graph_t, typename results_t = std::monostate, typename... state_graphs_t>
constexpr auto visit_fold_stateful_impl(
    visit_func_t&& visitor, graph_t&& graph, auto&& accumulate_result, auto&& get_result, results_t results,
    state_graphs_t&&... state_graphs)
{
    if constexpr (I >= graph.node_count)
    {
        return results;
    }
    else
    {
        auto& desc = std::get<I>(graph.node_descriptions);

        auto result = iterated<desc.input_indices.index_count>(
            [&]<size_t... InIs>()
            {
                constexpr auto f = [](auto&& visitor, auto&& node_value, auto&&... state_values, auto&&... input_values)
                {
                    return visitor(fwd(state_values)..., fwd(node_value), fwd(input_values)...);
                };

                return f(
                    visitor, desc.value, std::get<I>(state_graphs.node_descriptions).value...,
                    get_result.template operator()<desc.input_indices.template index_at<InIs>()>(results)...);
            })();

        auto new_results = accumulate_result(std::move(results), std::move(result));

        return visit_fold_stateful_impl<I + 1>(
            fwd(visitor), fwd(graph), fwd(accumulate_result), fwd(get_result), std::move(new_results), fwd(state_graphs)...);
    }
}

template <typename visit_func_t, typename graph_t, typename... state_graphs_t>
constexpr auto visit_fold_stateful(visit_func_t&& visitor, graph_t&& graph, state_graphs_t&&... state_graphs)
{
    auto all_results = visit_fold_stateful_impl<0>(
        fwd(visitor), fwd(graph), accumulate_stateful_tuple, get_from_stateful_tuple, std::monostate{}, fwd(state_graphs)...);

    // Create new state graph from the state tuple
    auto state_graph = std::apply(
        [&](auto&&... state_values)
        {
            return graph.with_new_values(fwd(state_values)...);
        },
        std::get<1>(std::move(all_results)));

    return std::make_pair(std::get<graph.node_count - 1>(std::get<0>(all_results)), std::move(state_graph));
}

} // namespace digraph

} // namespace phs