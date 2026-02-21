#pragma once

#include <crv/graph/digraph.hpp>

#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

// ══════════════════════════════════════════════════════════════════════════════
//  Pipe/placeholder syntax for graph construction
//
//  Core machinery lives in crv::graph_pipe.
//  User-facing operators (_, comma, >>) live in crv::graph_sugar.
//
//  Usage:
//    using namespace crv::graph_sugar;
//    auto out = nodeA >> n::clip(_, cv<0>, cv<1>) >> n::sin(_);
// ══════════════════════════════════════════════════════════════════════════════

namespace crv::graph_pipe
{

// ── Placeholder tag ──

struct auto_placeholder
{
};

template <typename T>
concept is_placeholder = std::is_same_v<std::remove_cvref_t<T>, auto_placeholder>;

template <typename... Args>
constexpr bool has_placeholder_v = (is_placeholder<Args> || ...);

// ── Compile-time placeholder index computation ──

template <typename Tuple, size_t I>
consteval size_t count_placeholders_before()
{
    if constexpr (I == 0)
        return 0;
    else
        return count_placeholders_before<Tuple, I - 1>() + is_placeholder<std::tuple_element_t<I - 1, Tuple>>;
}

// ── Deferred: a function call with holes to be filled later ──

template <typename Func, typename... Args>
struct deferred
{
    Func func;
    std::tuple<Args...> args;

    static constexpr size_t arity = (0 + ... + is_placeholder<Args>);

    constexpr auto operator()(auto&&... inputs) const
    {
        auto input_tuple = std::make_tuple(fwd(inputs)...);
        return resolve(input_tuple, std::index_sequence_for<Args...>{});
    }

private:
    template <typename InputTuple, size_t... Is>
    constexpr auto resolve(InputTuple const& input_tuple, std::index_sequence<Is...>) const
    {
        return func(resolve_one<Is>(input_tuple, std::get<Is>(args))...);
    }

    template <size_t I, typename InputTuple, typename Arg>
    constexpr auto resolve_one(InputTuple const& input_tuple, Arg const& arg) const
    {
        if constexpr (is_placeholder<Arg>)
        {
            constexpr size_t input_index = count_placeholders_before<std::tuple<Args...>, I>();
            return std::get<input_index>(input_tuple);
        }
        else
        {
            return arg;
        }
    }
};

// ── Deferred detection ──

template <typename T>
struct is_deferred_impl : std::false_type
{
};

template <typename F, typename... A>
struct is_deferred_impl<deferred<F, A...>> : std::true_type
{
};

template <typename T>
concept is_deferred_v = is_deferred_impl<std::remove_cvref_t<T>>::value;

// ── deferrable: wraps a callable to auto-detect placeholders ──

template <typename Func>
struct deferrable
{
    Func func;

    constexpr auto operator()(auto... args) const
    {
        if constexpr (has_placeholder_v<decltype(args)...>)
            return deferred<Func, decltype(args)...>{ func, std::make_tuple(args...) };
        else
            return func(args...);
    }
};

template <typename Func>
constexpr auto make_deferrable(Func f)
{
    return deferrable<Func>{ f };
}

// ── Pipe input bundle (for multi-arg piping via comma operator) ──

template <typename... Nodes>
struct pipe_input
{
    std::tuple<Nodes...> nodes;
};

template <typename T>
struct is_pipe_input_impl : std::false_type
{
};

template <typename... Ns>
struct is_pipe_input_impl<pipe_input<Ns...>> : std::true_type
{
};

template <typename T>
concept is_pipe_input = is_pipe_input_impl<std::remove_cvref_t<T>>::value;

} // namespace crv::graph_pipe

// ══════════════════════════════════════════════════════════════════════════════
//  graph_sugar namespace: _, comma, >>
//  Users opt-in with `using namespace crv::graph_sugar;`
// ══════════════════════════════════════════════════════════════════════════════

namespace crv::graph_sugar
{

using namespace crv::graph_pipe;

constexpr auto_placeholder _{};

// Comma: build pipe_input bundles.
// Constrained: at least one side must be a digraph node or existing pipe_input.
template <typename lhs_t, typename rhs_t>
    requires(!is_placeholder<lhs_t>) && (!is_placeholder<rhs_t>)
                && (digraph::is_node<std::remove_cvref_t<lhs_t>> || is_pipe_input<lhs_t> || digraph::is_node<std::remove_cvref_t<rhs_t>>)
constexpr auto operator,(lhs_t&& a, rhs_t&& b)
{
    if constexpr (is_pipe_input<std::remove_cvref_t<lhs_t>>)
    {
        return pipe_input{ std::tuple_cat(a.nodes, std::make_tuple(fwd(b))) };
    }
    else
    {
        return pipe_input{ std::make_tuple(fwd(a), fwd(b)) };
    }
}

// >> : single node >> deferred
template <typename Node, typename F, typename... A>
    requires digraph::is_node<std::remove_cvref_t<Node>>
constexpr auto operator>>(Node&& input, deferred<F, A...> const& def)
{
    return def(fwd(input));
}

// >> : pipe_input >> deferred (multi-input)
template <typename... Nodes, typename F, typename... A>
constexpr auto operator>>(pipe_input<Nodes...> const& input, deferred<F, A...> const& def)
{
    return std::apply(
        [&](auto const&... nodes)
        {
            return def(nodes...);
        },
        input.nodes);
}

} // namespace crv::graph_sugar
