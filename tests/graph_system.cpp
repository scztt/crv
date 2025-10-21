#include <digraph.hpp>
#include <util/Macros.h>

THIRD_PARTY_INCLUDES_BEGIN
#include <catch2/catch_test_macros.hpp>
THIRD_PARTY_INCLUDES_END

using namespace digraph;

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
    STATIC_REQUIRE(A.input_count == 0);
    STATIC_REQUIRE(B.input_count == 0);
    STATIC_REQUIRE(C.input_count == 1);
    STATIC_REQUIRE(D.input_count == 2);
    STATIC_REQUIRE(E.input_count == 2);

    // Verify node IDs are unique
    STATIC_REQUIRE(A.id != B.id);
    STATIC_REQUIRE(B.id != C.id);
    STATIC_REQUIRE(C.id != D.id);
    STATIC_REQUIRE(D.id != E.id);

    // Verify input IDs are stored correctly
    STATIC_REQUIRE(C.template input_at<0>() == A.id);
    STATIC_REQUIRE(D.template input_at<0>() == A.id);
    STATIC_REQUIRE(D.template input_at<1>() == B.id);
    STATIC_REQUIRE(E.template input_at<0>() == C.id);
    STATIC_REQUIRE(E.template input_at<1>() == D.id);
}

TEST_CASE("Graph construction with make_graph", "[graph][construction]")
{
    // Create a diamond-shaped graph: A -> B,C -> D
    constexpr auto A = make_node(cv<100>);
    constexpr auto B = make_node(cv<200>, A);
    constexpr auto C = make_node(cv<300>, A);
    constexpr auto D = make_node(cv<400>, B, C);

    constexpr auto graph = make_graph(D);

    // Verify graph contains all nodes
    STATIC_REQUIRE(graph.size() == 4);

    // Verify output node is D
    constexpr auto output = graph.output_node();
    STATIC_REQUIRE(output.value == 400);
}

TEST_CASE("Linear chain graph", "[graph][construction]")
{
    // Create a linear chain: A -> B -> C -> D
    constexpr auto A = make_node(cv<1>);
    constexpr auto B = make_node(cv<2>, A);
    constexpr auto C = make_node(cv<3>, B);
    constexpr auto D = make_node(cv<4>, C);

    constexpr auto graph = make_graph(D);

    STATIC_REQUIRE(graph.size() == 4);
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

    STATIC_REQUIRE(graph_d.size() == 3); // A, B, D
    STATIC_REQUIRE(graph_e.size() == 3); // A, B, E
    STATIC_REQUIRE(graph_f.size() == 3); // A, C, F
    STATIC_REQUIRE(graph_g.size() == 3); // A, C, G
}

////////////////////////////////////////////////////////////
// VISIT_FLOW TESTS

TEST_CASE("visit_flow with simple computation", "[graph][visitor]")
{
    // Create computation graph
    constexpr auto A = make_node(cv<5>);
    constexpr auto B = make_node(cv<3>);
    constexpr auto C = make_node(cv<0>, A, B); // Will compute A + B

    constexpr auto graph = make_graph(C);

    // Visitor that adds inputs
    auto compute_visitor = [](auto value, auto... inputs) -> int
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

    auto result = visit_flow(compute_visitor, graph);

    REQUIRE(result == 8); // 5 + 3
}

TEST_CASE("visit_flow with chained operations", "[graph][visitor]")
{
    // Create: A=2, B=3, C=A*2, D=B*2, E=C+D
    constexpr auto A = make_node(cv<2>);
    constexpr auto B = make_node(cv<3>);
    constexpr auto C = make_node(cv<0>, A); // Will be 2*2 = 4
    constexpr auto D = make_node(cv<0>, B); // Will be 3*2 = 6
    constexpr auto E = make_node(cv<0>, C, D); // Will be 4+6 = 10

    constexpr auto graph = make_graph(E);

    auto compute_visitor = [](auto value, auto... inputs) -> int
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

    auto result = visit_flow(compute_visitor, graph);

    REQUIRE(result == 10);
}

TEST_CASE("visit_flow with diamond graph", "[graph][visitor]")
{
    // Diamond: A -> B,C -> D
    constexpr auto A = make_node(cv<10>);
    constexpr auto B = make_node(cv<0>, A); // Will be 10
    constexpr auto C = make_node(cv<0>, A); // Will be 10
    constexpr auto D = make_node(cv<0>, B, C); // Will be 10+10 = 20

    constexpr auto graph = make_graph(D);

    auto identity_visitor = [](auto value, auto... inputs) -> int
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

    auto result = visit_flow(identity_visitor, graph);

    REQUIRE(result == 20);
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

    auto result = visit_graph(add_visitor, graph1, graph2);

    REQUIRE(result.output() == 30); // 10 + 20
}

TEST_CASE("visit_graph with matching graph structures", "[graph][visitor]")
{
    // Create two graphs with same structure
    constexpr auto A1 = make_node(cv<1>);
    constexpr auto B1 = make_node(cv<2>, A1);
    constexpr auto C1 = make_node(cv<3>, B1);

    constexpr auto A2 = make_node(cv<10>);
    constexpr auto B2 = make_node(cv<20>, A2);
    constexpr auto C2 = make_node(cv<30>, B2);

    constexpr auto graph1 = make_graph(C1);
    constexpr auto graph2 = make_graph(C2);

    // Check graph structure
    STATIC_REQUIRE(graph1.size() == 3);
    STATIC_REQUIRE(graph2.size() == 3);

    // Visitor that multiplies corresponding nodes
    auto multiply_visitor = [](auto... values)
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
    // REQUIRE(result == 90); // 3 * 30
}

////////////////////////////////////////////////////////////
// READER COUNT ANALYSIS

TEST_CASE("count_readers_for_node", "[graph][analysis]")
{
    // Diamond graph for reader analysis
    constexpr auto A = make_node(cv<1>);
    constexpr auto B = make_node(cv<2>, A);
    constexpr auto C = make_node(cv<3>, A);
    constexpr auto D = make_node(cv<4>, B, C);

    constexpr auto graph = make_graph(D);
    (void)graph;

    // Count how many times each node is referenced
    constexpr auto a_readers = count_readers_for_node(A.id, D);
    constexpr auto b_readers = count_readers_for_node(B.id, D);
    constexpr auto c_readers = count_readers_for_node(C.id, D);
    constexpr auto d_readers = count_readers_for_node(D.id, D);

    STATIC_REQUIRE(a_readers == 2); // A is used by B and C
    STATIC_REQUIRE(b_readers == 1); // B is used by D
    STATIC_REQUIRE(c_readers == 1); // C is used by D
    STATIC_REQUIRE(d_readers == 0); // D is not used by anyone
}

////////////////////////////////////////////////////////////
// EDGE CASES

TEST_CASE("Single node graph", "[graph][edge_case]")
{
    constexpr auto A     = make_node(cv<42>);
    constexpr auto graph = make_graph(A);

    STATIC_REQUIRE(graph.size() == 1);

    auto identity = [](auto value, auto...)
    {
        return value;
    };
    auto result = visit_flow(identity, graph);

    REQUIRE(result == 42);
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

    STATIC_REQUIRE(F.input_count == 5);
    STATIC_REQUIRE(F.template input_at<0>() == A.id);
    STATIC_REQUIRE(F.template input_at<1>() == B.id);
    STATIC_REQUIRE(F.template input_at<2>() == C.id);
    STATIC_REQUIRE(F.template input_at<3>() == D.id);
    STATIC_REQUIRE(F.template input_at<4>() == E.id);

    constexpr auto graph = make_graph(F);
    STATIC_REQUIRE(graph.size() == 6);
}

TEST_CASE("Complex graph with shared dependencies", "[graph][complex]")
{
    // Create a more complex graph
    constexpr auto input1  = make_node(cv<5>);
    constexpr auto input2  = make_node(cv<3>);
    constexpr auto shared  = make_node(cv<2>, input1);
    constexpr auto branch1 = make_node(cv<0>, shared, input2);
    constexpr auto branch2 = make_node(cv<0>, shared, input1);
    constexpr auto output  = make_node(cv<0>, branch1, branch2);

    constexpr auto graph = make_graph(output);

    // Graph should contain all 6 nodes
    STATIC_REQUIRE(graph.size() == 6);

    // Shared node should be referenced twice
    constexpr auto shared_readers = count_readers_for_node(shared.id, output);
    STATIC_REQUIRE(shared_readers == 2);
}

////////////////////////////////////////////////////////////
// GRAPH TRANSFORMATION TESTS

TEST_CASE("Graph visitor patterns", "[graph][patterns]")
{
    SECTION("Computation chain with accumulation")
    {
        constexpr auto start = make_node(cv<1>);
        constexpr auto step1 = make_node(cv<0>, start);
        constexpr auto step2 = make_node(cv<0>, step1);
        constexpr auto step3 = make_node(cv<0>, step2);

        constexpr auto graph = make_graph(step3);

        auto accumulator = [](auto value, auto... inputs) -> int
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

        auto result = visit_flow(accumulator, graph);
        REQUIRE(result == 1); // 0 + (0 + (0 + 1))
    }

    SECTION("Branching computation")
    {
        constexpr auto root  = make_node(cv<10>);
        constexpr auto left  = make_node(cv<5>, root);
        constexpr auto right = make_node(cv<3>, root);
        constexpr auto merge = make_node(cv<0>, left, right);

        constexpr auto graph = make_graph(merge);

        auto multiplier = [](auto value, auto... inputs) -> int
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

        auto result = visit_flow(multiplier, graph);
        REQUIRE(result == 23 * 25); // left * right where left = 5 + (10*2), right = 3 + (10*2)
    }
}
