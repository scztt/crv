// ============================================================================
// Example 4: Directed graphs
// ============================================================================
//
// A `graph` is a description of a DAG of operations. Each node has a value
// (a constant, or a callable that combines inputs) and a list of input nodes
// referred to by unique id. The id system means re-using a node by name
// re-uses the same node in the graph, not a copy.
//
// Once you have a graph, you can:
//
//   visit_fold(visitor, graph)         -- depth-first, visit each node with
//                                          its inputs' results. Returns the
//                                          output node's result.
//   visit_fold_all(visitor, graph)     -- same, but returns a tuple of every
//                                          node's result (one entry per node).
//   visit_fold_transform(visitor, g)   -- same, returns a new graph whose
//                                          values are the visitor's outputs.
//   visit_fold_stateful(...)           -- nodes return (value, new_state)
//                                          pairs; states form a parallel graph.
//   visit_map(visitor, g1, g2, ...)    -- visit each node in lockstep across
//                                          matching graphs (zip).
//
// The graph SHAPE is fixed at compile time. What runs at each node, the
// visitor pattern, and what the values mean -- all of that is yours.
// ============================================================================

#include <basic_types.hpp>
#include <compile_time_values.hpp>
#include <graph/digraph.hpp>

#include <cstdio>

using namespace phs;
using namespace phs::digraph;

namespace example_04
{

// A visitor that interprets the graph as arithmetic:
//   - leaf nodes return their `value` directly
//   - operator-built nodes have a lambda as value -> call it on inputs
//   - any node we built with make_node(int, inputs...) treats `value` as a
//     scalar and (here) just sums the inputs (ignoring value)
//
// For the simple constant-only graph below, we just pass values through.
auto arithmetic = [](auto value, auto... inputs) consteval
{
    if constexpr (sizeof...(inputs) == 0)
    {
        return value;
    }
    else if constexpr (requires { value(inputs...); })
    {
        // value is a callable (from operator+/-/* on nodes)
        return value(inputs...);
    }
    else
    {
        // value is a scalar; ignore it and sum inputs
        return (inputs + ...);
    }
};

void run()
{
    std::printf("=== Example 4: directed graphs ===\n\n");

    // ------------------------------------------------------------------------
    // 1.  Build a simple graph from constants.
    //
    //     make_node(value, inputs...) creates a node whose `value` is the
    //     first arg and whose inputs are the remaining nodes.
    //
    //     make_graph(output_node) walks the dependency graph from `output`
    //     and builds a description.
    // ------------------------------------------------------------------------
    constexpr auto chain = make_graph(
        []() consteval
        {
            auto A = make_node(cv<2>);
            auto B = make_node(cv<3>);
            auto C = make_node(cv<10>, A);    // distinct value types -> distinct nodes
            auto D = make_node(cv<20>, B);
            return make_node(cv<30>, C, D);
        });

    constexpr auto chain_result = visit_fold(arithmetic, chain);
    static_assert(unwrap_value(chain_result) == 5);  // visitor passes inputs through, sums at root
    std::printf("Linear chain A=2, B=3 -> visit_fold sums to %d\n",
                static_cast<int>(unwrap_value(chain_result)));

    // ------------------------------------------------------------------------
    // 2.  Diamond graph: A is shared.
    //
    //     Each `make_node` produces a node whose id is derived from its TYPE.
    //     Two nodes with the same value type AND the same input ids end up
    //     with the same id -- they ARE the same node. We give B and C distinct
    //     value types (cv<11> vs cv<12>) so they stay separate.
    // ------------------------------------------------------------------------
    constexpr auto diamond = make_graph(
        []() consteval
        {
            auto A = make_node(cv<10>);
            auto B = make_node(cv<11>, A);
            auto C = make_node(cv<12>, A);
            return make_node(cv<13>, B, C);
        });

    constexpr auto diamond_result = visit_fold(arithmetic, diamond);
    static_assert(unwrap_value(diamond_result) == 20);  // A reaches output twice
    std::printf("Diamond  A=10 -> B,C -> output = %d (graph has %zu nodes)\n",
                static_cast<int>(unwrap_value(diamond_result)), diamond.size());

    // ------------------------------------------------------------------------
    // 3.  Operator-built graphs. node + node returns a new node whose value
    //     is the addition lambda. Lets you write DSP-flavored code:
    // ------------------------------------------------------------------------
    constexpr auto expression = make_graph(
        []() consteval
        {
            auto a = make_node(cv<6>);
            auto b = make_node(cv<7>);
            return a * b + a;            // (6 * 7) + 6 = 48
        });

    constexpr auto expr_result = visit_fold(arithmetic, expression);
    static_assert(unwrap_value(expr_result) == 48);
    std::printf("a * b + a       (a=6, b=7) = %d\n",
                static_cast<int>(unwrap_value(expr_result)));

    // ------------------------------------------------------------------------
    // 4.  visit_fold_transform: produce a NEW graph whose values are the
    //     visitor's outputs.  The result has the same shape, but each node's
    //     `value` is whatever the visitor returned for it.
    //
    //     Tagging every node with its computed integer value.
    // ------------------------------------------------------------------------
    auto tagged = visit_fold_transform(
        [](auto value, auto... inputs) consteval
        {
            if constexpr (sizeof...(inputs) == 0) return value;
            else if constexpr (requires { value(inputs...); }) return value(inputs...);
            else return (inputs + ...);
        },
        diamond);

    std::printf("\nvisit_fold_transform: same-shape graph, each node's value relabeled\n");
    std::printf("  new root value = %d\n",
                static_cast<int>(unwrap_value(tagged.output_node().value)));

    // ------------------------------------------------------------------------
    // 5.  Inspecting the graph: size, output value.
    //
    //     Each node has a uid based on its TYPE -- two structurally identical
    //     nodes have the same id, which is why diamond's A is shared.
    // ------------------------------------------------------------------------
    std::printf("\nGraph inspection (diamond):\n");
    std::printf("  size = %zu nodes\n", diamond.size());

    std::printf("\n");
}

} // namespace example_04
