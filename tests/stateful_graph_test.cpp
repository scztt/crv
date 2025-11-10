#include "graph_helpers.hpp"
#include <node_syntax.hpp>

THIRD_PARTY_INCLUDES_BEGIN
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
THIRD_PARTY_INCLUDES_END

using namespace phs;
using namespace digraph;

// Simple state struct to track a counter
struct counter_state
{
    int count = 0;

    constexpr counter_state(int initial = 0)
        : count(initial)
    {
    }

    constexpr auto operator==(const counter_state& other) const -> bool
    {
        return count == other.count;
    }
};

// Stateful operation that increments its state and adds the count to the input
struct stateful_increment_node
{
    static constexpr auto initial_state(auto... inputs)
    {
        return counter_state{ 0 };
    }

    constexpr auto operator()(counter_state state) const
    {
        counter_state new_state{ state.count + 1 };
        int result = new_state.count;
        return std::make_pair(result, new_state);
    }
};

struct stateful_accumulate_node
{
    static constexpr auto initial_state(auto... inputs)
    {
        return counter_state{ 0 };
    }

    constexpr auto operator()(counter_state state, int value) const
    {
        counter_state new_state{ state.count + value };
        return std::make_pair(new_state.count, new_state);
    }
};

TEST_CASE("Stateful graph processing", "[graph][stateful]")
{
    namespace n = phs::nodes;

    // Create nodes that call their stateful functions with initial state
    auto inc1              = make_node(stateful_increment_node{});
    auto accum             = make_node(stateful_accumulate_node{}, inc1);
    auto stateless         = accum + n::constant<1>();
    auto computation_graph = make_graph(stateless);

    SECTION("10 iterations")
    {
        auto initial_states = digraph::visit_fold_transform(initial_state_visitor, computation_graph);

    STATIC_CHECK(std::is_same_v<decltype(initial_states.at<0>().value), counter_state>);
        STATIC_CHECK(std::is_same_v<decltype(initial_states.at<1>().value), counter_state>);
        STATIC_CHECK(std::is_same_v<decltype(initial_states.at<2>().value), no_state>);

        auto visitor = stateful_graph_visitor<2, 2, std::tuple<>>{ std::tuple{}, 0, 0 };

        for (int i = 0; i < 10; ++i)
        {
            auto [result, states] = visit_fold_stateful(visitor, computation_graph, initial_states);

            CHECK(result == 1 + (i + 1) * (i + 2) / 2); // Sum of first (i+1) integers

            initial_states = states;
        }
        auto [result1, states1] = visit_fold_stateful(visitor, computation_graph, initial_states);

        CHECK(result1 == 67);
        CHECK(states1.template at<0>().value.count == 11);
        CHECK(states1.at<1>().value.count == 66);
    }
}

TEST_CASE("Node iterators")
{
}