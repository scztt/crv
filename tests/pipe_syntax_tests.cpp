#include <basic_types.hpp>
#include <compile_time_values.hpp>
#include <graph/digraph.hpp>
#include <graph/graph_processing.hpp>
#include <graph_helpers.hpp>
#include <graph_pipe.hpp>
#include <node_syntax.hpp>
#include <util/Macros.h>

THIRD_PARTY_INCLUDES_BEGIN
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
THIRD_PARTY_INCLUDES_END

#include <cmath>

using namespace phs;
using namespace digraph;
using namespace phs::graph_sugar;
using Catch::Approx;
namespace n = phs::nodes;

// Evaluate a graph at given dimensions, returning the unwrapped result block.
template <size_t rows, size_t cols, typename graph_t>
auto eval_graph(const graph_t& graph, size_t row_offset = 0, size_t col_offset = 0)
{
    auto empty_inputs = std::tuple{};
    auto visitor      = graph_visitor<rows, cols, decltype(empty_inputs)>{ empty_inputs, row_offset, col_offset };
    return unwrap_value(visit_fold(visitor, with_options<rows, cols>(graph)));
}

// ==============================================================================
//  Pipe syntax tests
// ==============================================================================

TEST_CASE("Placeholder detection", "[pipe]")
{
    using namespace phs::graph_pipe;

    STATIC_REQUIRE(has_placeholder_v<auto_placeholder>);
    STATIC_REQUIRE(has_placeholder_v<int, auto_placeholder, float>);
    STATIC_REQUIRE_FALSE(has_placeholder_v<int, float, double>);
}

TEST_CASE("Deferred creation from node calls with placeholder", "[pipe]")
{
    // Calling a deferrable node with _ should produce a deferred, not a node
    auto deferred_clamp = n::clamp(_, cv<0>, cv<1>);
    STATIC_REQUIRE(graph_pipe::is_deferred_v<decltype(deferred_clamp)>);

    // Calling sin with placeholder
    auto deferred_sin = n::sin(_);
    STATIC_REQUIRE(graph_pipe::is_deferred_v<decltype(deferred_sin)>);
}

TEST_CASE("Single pipe: node >> deferred", "[pipe]")
{
    // Build a graph: generate steps [0..3], then clamp to [0, 2]
    constexpr auto cursor = n::cursor();
    constexpr auto steps  = n::steps<float, axis::col>(cv<0.0f>, cv<1.0f>, n::property(cursor, props::cols));

    // Pipe syntax: steps >> clamp(_, 0, 2)
    constexpr auto clamped = steps >> n::clamp(_, cv<0.0f>, cv<2.0f>);
    constexpr auto graph   = make_graph(clamped);

    auto result = eval_graph<1, 4>(graph);

    // Steps produce [0, 1, 2, 3], clamped to [0, 2] => [0, 1, 2, 2]
    CHECK(result[0, 0] == Approx(0.0f));
    CHECK(result[0, 1] == Approx(1.0f));
    CHECK(result[0, 2] == Approx(2.0f));
    CHECK(result[0, 3] == Approx(2.0f));
}

TEST_CASE("Chained pipes: node >> f(_) >> g(_)", "[pipe]")
{
    // Generate steps, clamp, then apply sin
    constexpr auto cursor = n::cursor();
    constexpr auto steps  = n::steps<float, axis::col>(cv<0.0f>, cv<0.25f>, n::property(cursor, props::cols));

    // Chain: steps >> clamp to [0, 0.5] >> sin
    constexpr auto result_node = steps >> n::clamp(_, cv<0.0f>, cv<0.5f>) >> n::sin(_);
    constexpr auto graph       = make_graph(result_node);

    auto result = eval_graph<1, 4>(graph);

    // Steps [0, 0.25, 0.5, 0.75] -> clamp [0, 0.25, 0.5, 0.5] -> sin
    CHECK(result[0, 0] == Approx(std::sin(0.0f)));
    CHECK(result[0, 1] == Approx(std::sin(0.25f)));
    CHECK(result[0, 2] == Approx(std::sin(0.5f)));
    CHECK(result[0, 3] == Approx(std::sin(0.5f))); // clamped then sin
}

TEST_CASE("Pipe produces same result as direct call", "[pipe]")
{
    constexpr auto cursor = n::cursor();
    constexpr auto steps  = n::steps<float, axis::col>(cv<0.0f>, cv<1.0f>, n::property(cursor, props::cols));

    // Direct call
    constexpr auto direct = n::sin(steps);
    // Pipe call
    constexpr auto piped = steps >> n::sin(_);

    constexpr auto graph_direct = make_graph(direct);
    constexpr auto graph_piped  = make_graph(piped);

    auto result_direct = eval_graph<1, 4>(graph_direct);
    auto result_piped  = eval_graph<1, 4>(graph_piped);

    for (size_t i = 0; i < 4; ++i)
    {
        CHECK(result_direct[0, i] == Approx(result_piped[0, i]));
    }
}

TEST_CASE("Fast variant works with pipe", "[pipe]")
{
    constexpr auto cursor = n::cursor();
    constexpr auto phase  = n::steps<float, axis::col>(cv<0.0f>, cv<0.1f>, n::property(cursor, props::cols));

    constexpr auto result_node = phase >> n::sin_fast(_);
    constexpr auto graph       = make_graph(result_node);

    auto result = eval_graph<1, 4>(graph);

    // Fast sin should be close to std::sin but not exact
    CHECK(result[0, 0] == Approx(std::sin(0.0f)).margin(0.01f));
    CHECK(result[0, 1] == Approx(std::sin(0.1f)).margin(0.01f));
}
