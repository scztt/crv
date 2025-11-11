#include <compile_time_values.hpp>
#include <graph/digraph.hpp>
#include <util/Macros.h>

THIRD_PARTY_INCLUDES_BEGIN
#include <catch2/catch_test_macros.hpp>
THIRD_PARTY_INCLUDES_END

using namespace phs;
using namespace phs::digraph;

////////////////////////////////////////////////////////////
// BASIC NODE AND GRAPH CONSTRUCTION TESTS

TEST_CASE("Basic node construction with make_node", "[graph][construction]")
{
    // Leaf nodes
    constexpr auto A = make_node(cv<1>);
    constexpr auto B = make_node(cv<2>);

    // Nodes with dependencies
    constexpr auto C = make_node(cv<3>, A);
    constexpr auto D = make_node(cv<4>, A, B);
    constexpr auto E = make_node(cv<5>, C, D);

    // Verify input counts
    STATIC_CHECK(A.input_count == 0);
    STATIC_CHECK(B.input_count == 0);
    STATIC_CHECK(C.input_count == 1);
    STATIC_CHECK(D.input_count == 2);
    STATIC_CHECK(E.input_count == 2);

    // Verify node IDs are unique
    STATIC_CHECK(A.id != B.id);
    STATIC_CHECK(B.id != C.id);
    STATIC_CHECK(C.id != D.id);
    STATIC_CHECK(D.id != E.id);

    // Verify input IDs are stored correctly
    STATIC_CHECK(C.template input_at<0>() == A.id);
    STATIC_CHECK(D.template input_at<0>() == A.id);
    STATIC_CHECK(D.template input_at<1>() == B.id);
    STATIC_CHECK(E.template input_at<0>() == C.id);
    STATIC_CHECK(E.template input_at<1>() == D.id);
}

TEST_CASE("Graph construction with make_graph", "[graph][construction]")
{
    // Create a diamond-shaped graph: A -> B,C -> D
    constexpr auto graph = make_graph(
        []() consteval
        {
            auto A = make_node(cv<100>);
            auto B = make_node(cv<200>, A);
            auto C = make_node(cv<300>, A);
            auto D = make_node(cv<400>, B, C);
            return D;
        });

    STATIC_CHECK(graph.size() == 4);

    constexpr auto output = graph.output_node();
    STATIC_CHECK(output.value == 400);
}

TEST_CASE("Linear chain graph", "[graph][construction]")
{
    constexpr auto graph = make_graph(
        []() consteval
        {
            auto A = make_node(cv<1>);
            auto B = make_node(cv<2>, A);
            auto C = make_node(cv<3>, B);
            auto D = make_node(cv<4>, C);
            return D;
        });

    STATIC_CHECK(graph.size() == 4);
}

TEST_CASE("Tree-shaped graph", "[graph][construction]")
{
    // Create a tree: A -> B,C; B -> D,E; C -> F,G
    constexpr auto A = make_node(cv<1>);
    constexpr auto B = make_node(cv<2>, A);
    constexpr auto C = make_node(cv<3>, A);
    constexpr auto D = make_node(cv<4>, B);
    constexpr auto E = make_node(cv<5>, B);
    constexpr auto F = make_node(cv<6>, C);
    constexpr auto G = make_node(cv<7>, C);

    // Create separate graphs for each leaf
    constexpr auto graph_d = make_graph(D);
    constexpr auto graph_e = make_graph(E);
    constexpr auto graph_f = make_graph(F);
    constexpr auto graph_g = make_graph(G);

    STATIC_CHECK(graph_d.size() == 3); // A, B, D
    STATIC_CHECK(graph_e.size() == 3); // A, B, E
    STATIC_CHECK(graph_f.size() == 3); // A, C, F
    STATIC_CHECK(graph_g.size() == 3); // A, C, G
}

////////////////////////////////////////////////////////////
// VISIT_FLOW TESTS

TEST_CASE("visit_fold with simple computation", "[graph][visitor]")
{
    // Create computation graph
    constexpr auto graph = make_graph(
        []() consteval
        {
            auto A = make_node(cv<5>);
            auto B = make_node(cv<3>);
            auto C = make_node(
                [](int x, int y)
                {
                    return x + y;
                },
                A, B);
            return C;
        });

    // Visitor that adds inputs
    auto compute_visitor = [](auto value, auto... inputs) consteval -> int
    {
        if constexpr (sizeof...(inputs) == 0)
        {
            return value;
        }
        else
        {
            return (inputs + ...);
        }
    };

    constexpr auto result = visit_fold(compute_visitor, graph);

    CHECK(result == 8); // 5 + 3
}

TEST_CASE("visit_fold with chained operations", "[graph][visitor]")
{
    // Create: A=2, B=3, C=A*2, D=B*2, E=C+D

    constexpr auto graph = make_graph(
        []() consteval
        {
            auto A = make_node(cv<2>);
            auto B = make_node(cv<3>);
            auto C = make_node(cv<0>, A); // Will be 2*2 = 4
            auto D = make_node(cv<0>, B); // Will be 3*2 = 6
            auto E = make_node(cv<0>, C, D); // Will be 4+6 = 10

            return E;
        });

    auto compute_visitor = [](auto value, auto... inputs) consteval -> int
    {
        if constexpr (sizeof...(inputs) == 0)
        {
            return value;
        }
        else if constexpr (sizeof...(inputs) == 1)
        {
            // Double single input
            return ((inputs * 2), ...);
        }
        else
        {
            // Add multiple inputs
            return (inputs + ...);
        }
    };

    constexpr auto result = visit_fold(compute_visitor, graph);

    CHECK(result == 10);
}

TEST_CASE("visit_fold with diamond graph", "[graph][visitor]")
{
    // Diamond: A -> B,C -> D
    constexpr auto graph = make_graph(
        []() consteval
        {
            auto A = make_node(cv<10>);
            auto B = make_node(cv<0>, A);
            auto C = make_node(cv<0>, A);
            auto D = make_node(cv<0>, B, C);
            return D;
        });

    auto identity_visitor = [](auto value, auto... inputs) consteval -> int
    {
        if constexpr (sizeof...(inputs) == 0)
        {
            return value;
        }
        else
        {
            return (inputs + ...);
        }
    };

    constexpr auto result = visit_fold(identity_visitor, graph);

    CHECK(result == 20);
}

////////////////////////////////////////////////////////////
// VISIT_NODE TESTS (PARALLEL GRAPHS)

TEST_CASE("visit_graph with two simple graphs", "[graph][visitor]")
{
    // Create two independent graphs
    constexpr auto A1 = make_node(cv<10>);
    constexpr auto A2 = make_node(cv<20>);

    constexpr auto graph1 = make_graph(A1);
    constexpr auto graph2 = make_graph(A2);

    // Visitor that adds values from both graphs
    auto add_visitor = [](auto... values)
    {
        if constexpr (sizeof...(values) == 0)
        {
            return 0;
        }
        else
        {
            return (values + ...);
        }
    };

    auto result = visit_map(add_visitor, graph1, graph2);

    CHECK(result.output() == 30); // 10 + 20
}

TEST_CASE("visit_graph with matching graph structures", "[graph][visitor]")
{
    // Create two graphs with same structure
    constexpr auto graph1 = make_graph(
        []() consteval
        {
            auto A1 = make_node(cv<1>);
            auto B1 = make_node(cv<2>, A1);
            auto C1 = make_node(cv<3>, B1);
            return C1;
        });

    constexpr auto graph2 = make_graph(
        []()
        {
            constexpr auto A2 = make_node(cv<10>);
            constexpr auto B2 = make_node(cv<20>, A2);
            constexpr auto C2 = make_node(cv<30>, B2);

            return C2;
        });

    // Check graph structure
    STATIC_CHECK(graph1.size() == 3);
    STATIC_CHECK(graph2.size() == 3);

    // Visitor that multiplies corresponding nodes
    [[maybe_unused]] auto multiply_visitor = [](auto... values)
    {
        if constexpr (sizeof...(values) == 0)
        {
            return 1;
        }
        else
        {
            return (values * ...);
        }
    };

    // TODO: Fix visit_graph for complex graphs
    // auto result = visit_graph(multiply_visitor, graph1, graph2);
    // CHECK(result == 90); // 3 * 30
}

////////////////////////////////////////////////////////////
// EDGE CASES

TEST_CASE("Single node graph", "[graph][edge_case]")
{
    constexpr auto A     = make_node(cv<42>);
    constexpr auto graph = make_graph(A);

    STATIC_CHECK(graph.size() == 1);

    auto identity = [](auto value, auto...) consteval
    {
        return value;
    };
    constexpr auto result = visit_fold(identity, graph);

    CHECK(result == 42);
}

TEST_CASE("Node with many inputs", "[graph][edge_case]")
{
    constexpr auto A = make_node(cv<1>);
    constexpr auto B = make_node(cv<2>);
    constexpr auto C = make_node(cv<3>);
    constexpr auto D = make_node(cv<4>);
    constexpr auto E = make_node(cv<5>);

    // Node with 5 inputs
    constexpr auto F = make_node(cv<0>, A, B, C, D, E);

    STATIC_CHECK(F.input_count == 5);
    STATIC_CHECK(F.template input_at<0>() == A.id);
    STATIC_CHECK(F.template input_at<1>() == B.id);
    STATIC_CHECK(F.template input_at<2>() == C.id);
    STATIC_CHECK(F.template input_at<3>() == D.id);
    STATIC_CHECK(F.template input_at<4>() == E.id);

    constexpr auto graph = make_graph(F);
    STATIC_CHECK(graph.size() == 6);
}

TEST_CASE("Complex graph with shared dependencies", "[graph][complex]")
{
    // Create a more complex graph
    constexpr auto graph = make_graph(
        []() consteval
        {
            auto input1  = make_node(cv<5>);
            auto input2  = make_node(cv<3>);
            auto shared  = make_node(cv<2>, input1);
            auto branch1 = make_node(cv<0>, shared, input2);
            auto branch2 = make_node(cv<0>, shared, input1);
            auto output  = make_node(cv<0>, branch1, branch2);

            return output;
        });

    // Graph should contain all 6 nodes
    STATIC_CHECK(graph.size() == 6);
}

////////////////////////////////////////////////////////////
// GRAPH TRANSFORMATION TESTS

TEST_CASE("Graph visitor patterns", "[graph][patterns]")
{
    SECTION("Computation chain with accumulation")
    {
        constexpr auto graph = make_graph(
            []() consteval
            {
                auto start = make_node(cv<1>);
                auto step1 = make_node(cv<0>, start);
                auto step2 = make_node(cv<0>, step1);
                auto step3 = make_node(cv<0>, step2);
                return step3;
            });

        auto accumulator = [](auto value, auto... inputs) consteval -> int
        {
            if constexpr (sizeof...(inputs) == 0)
            {
                return value;
            }
            else
            {
                return value + (inputs + ...);
            }
        };

        constexpr auto result = visit_fold(accumulator, graph);
        CHECK(result == 1); // 0 + (0 + (0 + 1))
    }

    SECTION("Branching computation")
    {
        constexpr auto graph = make_graph(
            []() consteval
            {
                auto root  = make_node(cv<10>);
                auto left  = make_node(cv<5>, root);
                auto right = make_node(cv<3>, root);
                auto merge = make_node(cv<0>, left, right);

                return merge;
            });

        auto multiplier = [](auto value, auto... inputs) consteval -> int
        {
            if constexpr (sizeof...(inputs) == 0)
            {
                return value;
            }
            else if constexpr (sizeof...(inputs) == 1)
            {
                return value + ((inputs * 2), ...);
            }
            else
            {
                return (inputs * ...);
            }
        };

        constexpr auto result = visit_fold(multiplier, graph);
        CHECK(result == 23 * 25); // left * right where left = 5 + (10*2), right = 3 + (10*2)
    }
}
