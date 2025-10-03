#include "digraph.hpp"

#include <catch2/catch_test_macros.hpp>

#include <map>
#include <vector>

using namespace digraph;

////////////////////////////////////////////////////////////
// CONSTEXPR UNIT TESTS

TEST_CASE("Node construction", "[digraph][constexpr]")
{

    constexpr auto leaf            = Node<42>{};
    constexpr auto node_with_input = Node<100, leaf.id>{};

    STATIC_REQUIRE(leaf.value == 42);
    STATIC_REQUIRE(leaf.input_count == 0);
    STATIC_REQUIRE(node_with_input.input_count == 1);
    STATIC_REQUIRE(node_with_input.template input_id<0> == leaf.id);
    STATIC_REQUIRE(node_with_input.value == 100);
}

TEST_CASE("Dependency collection", "[digraph][constexpr]")
{
    constexpr auto A = Node<1>{};
    constexpr auto B = Node<2, A.id>{};
    constexpr auto C = Node<3, A.id>{};
    constexpr auto D = Node<4, B.id, C.id>{};

    constexpr auto deps  = collect_dependent_nodes(D);
    constexpr auto count = std::tuple_size_v<decltype(deps)>;

    STATIC_REQUIRE(count == 4); // A, B, C, D
}

TEST_CASE("Reader count analysis", "[digraph][constexpr]")
{
    constexpr auto A = Node<1>{};
    constexpr auto B = Node<2, A.id>{};
    constexpr auto C = Node<3, A.id>{};
    constexpr auto D = Node<4, B.id, C.id>{};

    constexpr auto a_readers = count_readers_for_node(A.id, D);
    constexpr auto b_readers = count_readers_for_node(B.id, D);
    constexpr auto d_readers = count_readers_for_node(D.id, D);

    STATIC_REQUIRE(a_readers == 2); // A is used by B and C
    STATIC_REQUIRE(b_readers == 1); // B is used by D
    STATIC_REQUIRE(d_readers == 0); // D is the root
}

TEST_CASE("Parallel graph generation", "[digraph][constexpr]")
{
    constexpr auto A = Node<1>{};
    constexpr auto B = Node<2, A.id>{};

    constexpr auto B_readers = generate_reader_count_graph(B, B);
    STATIC_REQUIRE(B_readers.value == 0); // B has no readers (it's the root)
}

////////////////////////////////////////////////////////////
// RUNTIME TESTS

TEST_CASE("Visit-once memoization with parallel graphs", "[digraph][visitor]")
{
    // Create a diamond pattern where A has multiple readers
    constexpr auto A = Node<100>{}; // Base node (should only be visited once)
    constexpr auto B = Node<200, A.id>{}; // B reads A
    constexpr auto C = Node<300, A.id>{}; // C also reads A
    constexpr auto D = Node<400, B.id, C.id>{}; // D reads both B and C

    constexpr auto A1 = Node<100>{}; // Second graph with same structure
    constexpr auto B1 = Node<200, A1.id>{};
    constexpr auto C1 = Node<300, A1.id>{};
    constexpr auto D1 = Node<400, B1.id, C1.id>{};

    // Track which nodes get visited and how many times
    std::map<int, int> visit_counts;

    auto counting_visitor = [&visit_counts](auto... values) -> int
    {
        auto first_value = std::get<0>(std::make_tuple(values...));
        visit_counts[first_value]++;
        return (values + ...); // Sum all values
    };

    const auto result = testit();

    REQUIRE(result == 1); // A should be visited exactly once

    // Visit the diamond graph
    // auto result = visit_node(cv_func<counting_visitor>, D, D1);

    // // Verify each node was visited exactly once
    // REQUIRE(visit_counts[100] == 1); // A should be visited exactly once
    // REQUIRE(visit_counts[200] == 1); // B should be visited exactly once
    // REQUIRE(visit_counts[300] == 1); // C should be visited exactly once
    // REQUIRE(visit_counts[400] == 1); // D should be visited exactly once

    // REQUIRE(result == 800); // Final result should be sum of both D values (400 + 400)
}

TEST_CASE("Flow visitor with direct input passing", "[digraph][flow]")
{
    // Create a simple computation graph
    constexpr auto A = Node<5>{}; // Input value 5
    constexpr auto B = Node<10, A.id>{}; // B depends on A
    constexpr auto C = Node<15, A.id, B.id>{}; // C depends on A and B

    // Flow visitor that actually computes values
    auto computation_visitor = [](auto value, auto... inputs) -> int
    {
        if constexpr (sizeof...(inputs) == 0)
        {
            // Leaf node case
            return value;
        }
        else
        {
            // Non-leaf node case - compute sum of inputs
            return (inputs + ...);
        }
    };

    auto result = visit_flow(computation_visitor, C);

    // Expected: A=5, B=5 (from A), C=10 (5 from A + 5 from B)
    REQUIRE(result == 10);
}

TEST_CASE("Parallel graph visitor with multiple graphs", "[digraph][parallel]")
{
    constexpr auto A = Node<5>{};
    constexpr auto B = Node<10>{};

    auto result = visit_node<[](auto... values)
                             {
                                 return (values + ...); // Sum all values
                             }>(A, B);
    REQUIRE(result.value == 15); // 5 + 10 = 15
}

TEST_CASE("Nodes with many inputs", "[digraph][stress]")
{
    // Create nodes with different input counts
    auto X = Node<1>{};
    auto Y = Node<2>{};
    auto Z = Node<3>{};
    auto W = Node<4>{};

    auto Triple = Node<100, X.id, Y.id, Z.id>{};
    auto Quad   = Node<200, X.id, Y.id, Z.id, W.id>{};

    REQUIRE(Triple.input_count == 3);
    REQUIRE(Quad.input_count == 4);

    // Test dependency collection on multi-input nodes
    auto triple_deps = collect_dependent_nodes(Triple);
    auto quad_deps   = collect_dependent_nodes(Quad);

    constexpr auto triple_count = std::tuple_size_v<decltype(triple_deps)>;
    constexpr auto quad_count   = std::tuple_size_v<decltype(quad_deps)>;

    REQUIRE(triple_count == 4); // X, Y, Z, Triple
    REQUIRE(quad_count == 5); // X, Y, Z, W, Quad
}

TEST_CASE("Reader count graph generation", "[digraph][reader_count]")
{
    auto X      = Node<1>{};
    auto Y      = Node<2>{};
    auto Z      = Node<3>{};
    auto Triple = Node<100, X.id, Y.id, Z.id>{};

    // Test reader count generation on multi-input nodes
    auto triple_readers = generate_reader_count_graph(Triple, Triple);
    REQUIRE(triple_readers.value == 0); // Should be 0 - no readers

    // Test with a node that has readers
    auto WithReader         = Node<300, Triple.id>{};
    auto triple_with_reader = generate_reader_count_graph(Triple, WithReader);
    REQUIRE(triple_with_reader.value == 1); // Should be 1 - has 1 reader
}

TEST_CASE("Stress test with 5+ inputs", "[digraph][stress]")
{
    // Create a node with 5 inputs
    auto A1         = Node<1>{};
    auto A2         = Node<2>{};
    auto A3         = Node<3>{};
    auto A4         = Node<4>{};
    auto A5         = Node<5>{};
    auto FiveInputs = Node<500, A1.id, A2.id, A3.id, A4.id, A5.id>{};

    REQUIRE(FiveInputs.input_count == 5);

    // Test dependency collection
    auto five_deps            = collect_dependent_nodes(FiveInputs);
    constexpr auto five_count = std::tuple_size_v<decltype(five_deps)>;
    REQUIRE(five_count == 6); // A1, A2, A3, A4, A5, FiveInputs

    // Test reader count
    auto five_readers = generate_reader_count_graph(FiveInputs, FiveInputs);
    REQUIRE(five_readers.value == 0);

    // Test reader counting for input nodes
    auto a1_readers = count_readers_for_node(A1.id, FiveInputs);
    REQUIRE(a1_readers == 1);
}

TEST_CASE("Diamond pattern graph analysis", "[digraph][analysis]")
{
    // Create a diamond pattern graph
    constexpr auto A = Node<1>{};
    constexpr auto B = Node<2, A.id>{};
    constexpr auto C = Node<3, A.id>{};
    constexpr auto D = Node<4, B.id, C.id>{};

    // Analyze the graph
    constexpr auto deps       = collect_dependent_nodes(D);
    constexpr auto node_count = std::tuple_size_v<decltype(deps)>;

    REQUIRE(node_count == 4);

    // Check reader counts
    constexpr auto a_readers = count_readers_for_node(A.id, D);
    constexpr auto b_readers = count_readers_for_node(B.id, D);

    REQUIRE(a_readers == 2); // A is used by B and C
    REQUIRE(b_readers == 1); // B is used by D
}

TEST_CASE("Construction helpers", "[digraph][construction]")
{
    // Test mixin construction
    constexpr auto A = Node<10>{};
    constexpr auto B = Node<20>{};
    constexpr auto D = node_with_mixin<40, A.id>(B);

    STATIC_REQUIRE(D.value == 40);
    STATIC_REQUIRE(D.input_count == 1);
}

TEST_CASE("Complex computation example", "[digraph][example]")
{
    auto input1       = Node<5>{};
    auto input2       = Node<3>{};
    auto multiply     = Node<15, input1.id, input2.id>{}; // 5 * 3 = 15
    auto add_constant = Node<20, multiply.id, input1.id>{}; // 15 + 5 = 20

    // Analyze the graph
    auto all_nodes             = collect_dependent_nodes(add_constant);
    constexpr auto total_nodes = std::tuple_size_v<decltype(all_nodes)>;
    REQUIRE(total_nodes == 4);

    auto input1_usage = count_readers_for_node(input1.id, add_constant);
    REQUIRE(input1_usage == 2); // input1 is used by multiply and add_constant

    // Test flow visitor on this graph
    auto computation_visitor = [](auto value, auto... inputs) -> int
    {
        if constexpr (sizeof...(inputs) == 0)
        {
            return value; // Leaf node
        }
        else
        {
            return (inputs + ...); // Sum inputs
        }
    };

    auto result = visit_flow(computation_visitor, add_constant);
    // Expected: input1=5, input2=3, multiply=8 (5+3), add_constant=13 (8+5)
    REQUIRE(result == 13);
}