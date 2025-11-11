#pragma once

// ══════════════════════════════════════════════════════════════════════════════
// SKETCH: Pipe/placeholder syntax for graph construction
//
// Target syntax (with `using namespace graph_sugar;`):
//
//   auto A   = n::sin(now);
//   auto B   = n::saw(now);
//   auto Mod = (A, B) >> n::ring_mod(_, _);
//   auto Out = Mod
//       >> n::comb(_, 0.25, 0.4)
//       >> n::lpf(_, 450);
//
// Key ideas:
//   - _ (auto_placeholder) in a node function's args makes it return a
//     `deferred` instead of evaluating immediately
//   - deferred is a lambda with holes — placeholders mark where inputs go
//   - (A, B) uses comma operator to build a pipe_input bundle
//   - >> applies the bundle to the deferred, filling placeholders left-to-right
//   - Chaining works because each step returns a node that feeds the next
//   - _, comma operator, and >> live in `graph_sugar` namespace to avoid pollution
// ══════════════════════════════════════════════════════════════════════════════

#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

// ══════════════════════════════════════════════════════════════════════════════
//  Minimal node representation (placeholder for real node type)
// ══════════════════════════════════════════════════════════════════════════════

static size_t next_id = 0;

struct node
{
    size_t id;
    const char* name;

    node(const char* n)
        : id(next_id++),
          name(n)
    {
    }
};

// ══════════════════════════════════════════════════════════════════════════════
//  Placeholder
// ══════════════════════════════════════════════════════════════════════════════

struct auto_placeholder {};

// ══════════════════════════════════════════════════════════════════════════════
//  Compile-time placeholder counting
// ══════════════════════════════════════════════════════════════════════════════

// Count placeholders in a tuple up to index I
template <typename Tuple, size_t I>
consteval size_t count_placeholders_before()
{
    if constexpr (I == 0)
        return 0;
    else
        return count_placeholders_before<Tuple, I - 1>()
             + std::is_same_v<std::remove_cvref_t<std::tuple_element_t<I - 1, Tuple>>, auto_placeholder>;
}

// ══════════════════════════════════════════════════════════════════════════════
//  Deferred node call
// ══════════════════════════════════════════════════════════════════════════════

template <typename Func, typename... Args>
struct deferred
{
    Func func;
    std::tuple<Args...> args;

    static constexpr size_t arity =
        (0 + ... + std::is_same_v<std::remove_cvref_t<Args>, auto_placeholder>);

    template <typename... Inputs>
    auto operator()(Inputs&&... inputs) const
    {
        auto input_tuple = std::make_tuple(std::forward<Inputs>(inputs)...);
        return resolve(input_tuple, std::index_sequence_for<Args...>{});
    }

private:
    template <typename InputTuple, size_t... Is>
    auto resolve(InputTuple const& input_tuple, std::index_sequence<Is...>) const
    {
        return func(resolve_one<Is>(input_tuple, std::get<Is>(args))...);
    }

    template <size_t I, typename InputTuple, typename Arg>
    auto resolve_one(InputTuple const& input_tuple, Arg const& arg) const
    {
        if constexpr (std::is_same_v<std::remove_cvref_t<Arg>, auto_placeholder>)
        {
            constexpr size_t input_index =
                count_placeholders_before<std::tuple<Args...>, I>();
            return std::get<input_index>(input_tuple);
        }
        else
        {
            return arg;
        }
    }
};

// ══════════════════════════════════════════════════════════════════════════════
//  Placeholder detection
// ══════════════════════════════════════════════════════════════════════════════

template <typename... Args>
constexpr bool has_placeholder_v =
    (std::is_same_v<std::remove_cvref_t<Args>, auto_placeholder> || ...);

// ══════════════════════════════════════════════════════════════════════════════
//  make_deferrable — generic wrapper that auto-detects placeholders
// ══════════════════════════════════════════════════════════════════════════════
//
// Wraps any callable so that:
//   - If called with no placeholders → calls immediately
//   - If called with any _ args → returns a deferred that fills holes later
//
// Usage:
//   constexpr auto saw = make_deferrable([](auto x) { return node("saw"); });
//   saw(now);   // immediate
//   saw(_);     // deferred

template <typename Func>
struct deferrable
{
    Func func;

    constexpr auto operator()(auto... args) const
    {
        if constexpr (has_placeholder_v<decltype(args)...>)
            return deferred{ func, std::make_tuple(args...) };
        else
            return func(args...);
    }
};

template <typename Func>
constexpr auto make_deferrable(Func f) { return deferrable<Func>{ f }; }

// ══════════════════════════════════════════════════════════════════════════════
//  Node definitions — one line per node
// ══════════════════════════════════════════════════════════════════════════════

namespace n
{

constexpr auto sin      = make_deferrable([](auto x)                    { return node("sin"); });
constexpr auto saw      = make_deferrable([](auto x)                    { return node("saw"); });
constexpr auto ring_mod = make_deferrable([](auto a, auto b)            { return node("ring_mod"); });
constexpr auto comb     = make_deferrable([](auto in, auto d, auto fb)  { return node("comb"); });
constexpr auto lpf      = make_deferrable([](auto in, auto cut)         { return node("lpf"); });

} // namespace n

// ══════════════════════════════════════════════════════════════════════════════
//  Pipe input bundle
// ══════════════════════════════════════════════════════════════════════════════

template <typename... Nodes>
struct pipe_input
{
    std::tuple<Nodes...> nodes;
};

// ══════════════════════════════════════════════════════════════════════════════
//  graph_sugar namespace — _, comma, and >> operators
//  Use `using namespace graph_sugar;` to opt in
// ══════════════════════════════════════════════════════════════════════════════

namespace graph_sugar
{

// The placeholder
constexpr auto_placeholder _{};

// Comma operator: builds a pipe_input bundle from multiple nodes
template <typename A, typename B>
    requires (!std::is_same_v<std::remove_cvref_t<A>, auto_placeholder>)
          && (!std::is_same_v<std::remove_cvref_t<B>, auto_placeholder>)
auto operator,(A&& a, B&& b)
{
    if constexpr (requires { a.nodes; })
        return pipe_input{ std::tuple_cat(a.nodes, std::make_tuple(std::forward<B>(b))) };
    else
        return pipe_input{ std::make_tuple(std::forward<A>(a), std::forward<B>(b)) };
}

// >> operator: pipe_input >> deferred (multi-input)
template <typename... Nodes, typename Func, typename... Args>
auto operator>>(pipe_input<Nodes...> const& input, deferred<Func, Args...> const& def)
{
    return std::apply(
        [&](auto const&... nodes) { return def(nodes...); },
        input.nodes);
}

// >> operator: node >> deferred (single-input chaining)
template <typename Func, typename... Args>
auto operator>>(node const& input, deferred<Func, Args...> const& def)
{
    return def(input);
}

} // namespace graph_sugar

// ══════════════════════════════════════════════════════════════════════════════
//  Example usage
// ══════════════════════════════════════════════════════════════════════════════

inline void pipe_syntax_example()
{
    using namespace graph_sugar;

    auto now = node("now");

    auto A   = n::sin(now);
    auto B   = n::saw(now);

    auto Mod = (A, B) >> n::ring_mod(_, _);

    auto Out = Mod
        >> n::comb(_, 0.25, 0.4)
        >> n::lpf(_, 450);

    (void)Out;
}
