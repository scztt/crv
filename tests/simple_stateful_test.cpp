#include <catch2/catch_test_macros.hpp>
#include <graph_helpers.hpp>

using namespace phs;
using namespace digraph;

TEST_CASE("Simple visit_flow_pair test", "[graph][stateful]")
{
    // Test the basic pair functionality without state graphs
    constexpr auto graph = make_graph(
        []() consteval
        {
            auto input   = make_node(cv<5>);
            auto doubler = make_node(
                [](int x)
                {
                    return std::make_pair(x * 2, x + 100);
                },
                input);
            return doubler;
        });

    auto [result, states] = visit_fold_pair(
        [](auto node, auto... inputs)
        {
            if constexpr (std::is_invocable_v<decltype(node), decltype(inputs)...>)
            {
                return node(inputs...);
            }
            else
            {
                return std::make_pair(node, 0);
            }
        },
        graph);

    REQUIRE(result == 10); // 5 * 2
    REQUIRE(std::get<0>(states) == 0); // State from input (0)
    REQUIRE(std::get<1>(states) == 105); // State from doubler (5 + 100)
}