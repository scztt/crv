#include <crv/basic_types.hpp>
#include <crv/compile_time_values.hpp>
#include <crv/graph/digraph.hpp>
#include <crv/util/Macros.h>

THIRD_PARTY_INCLUDES_BEGIN
#include <catch2/catch_test_macros.hpp>
THIRD_PARTY_INCLUDES_END

using namespace crv;
using namespace crv::digraph;

///////////////////////////////////////////////////////
// Node + graph construction
///////////////////////////////////////////////////////

TEST_CASE("make_node: input count and id wiring", "[digraph][construction]")
{
    constexpr auto A = make_node(cv<1>);
    constexpr auto B = make_node(cv<2>);
    constexpr auto C = make_node(cv<3>, A);
    constexpr auto D = make_node(cv<4>, A, B);
    constexpr auto E = make_node(cv<5>, C, D);

    STATIC_CHECK(A.input_count == 0);
    STATIC_CHECK(C.input_count == 1);
    STATIC_CHECK(D.input_count == 2);
    STATIC_CHECK(E.input_count == 2);

    // Distinct nodes have distinct ids.
    STATIC_CHECK(A.id != B.id);
    STATIC_CHECK(C.id != D.id);

    // Inputs are stored by id, in order.
    STATIC_CHECK(D.template input_at<0>() == A.id);
    STATIC_CHECK(D.template input_at<1>() == B.id);
    STATIC_CHECK(E.template input_at<0>() == C.id);
    STATIC_CHECK(E.template input_at<1>() == D.id);
}

TEST_CASE("make_graph: diamond, size, output node", "[digraph][construction]")
{
    constexpr auto graph = make_graph(
        []() consteval
        {
            auto A = make_node(cv<100>);
            auto B = make_node(cv<200>, A);
            auto C = make_node(cv<300>, A);
            return make_node(cv<400>, B, C); // D
        });

    STATIC_CHECK(graph.size() == 4); // A, B, C, D -- A is shared
    STATIC_CHECK(graph.output_node().value == 400);
}

TEST_CASE("make_graph: linear chain", "[digraph][construction]")
{
    constexpr auto graph = make_graph(
        []() consteval
        {
            auto A = make_node(cv<1>);
            auto B = make_node(cv<2>, A);
            auto C = make_node(cv<3>, B);
            return make_node(cv<4>, C);
        });

    STATIC_CHECK(graph.size() == 4);
}

TEST_CASE("make_graph: tree with shared root", "[digraph][construction]")
{
    // A is shared by B and C; each leaf produces its own 3-node graph.
    constexpr auto A = make_node(cv<1>);
    constexpr auto B = make_node(cv<2>, A);
    constexpr auto C = make_node(cv<3>, A);
    constexpr auto D = make_node(cv<4>, B);
    constexpr auto F = make_node(cv<6>, C);

    STATIC_CHECK(make_graph(D).size() == 3); // A, B, D
    STATIC_CHECK(make_graph(F).size() == 3); // A, C, F
}

TEST_CASE("make_graph: single node", "[digraph][construction]")
{
    constexpr auto graph = make_graph(make_node(cv<42>));
    STATIC_CHECK(graph.size() == 1);
}

///////////////////////////////////////////////////////
// visit_fold: depth-first traversal that delivers each node's inputs' results
///////////////////////////////////////////////////////

TEST_CASE("visit_fold: sum of two leaves", "[digraph][visit_fold]")
{
    constexpr auto graph = make_graph(
        []() consteval
        {
            auto A = make_node(cv<5>);
            auto B = make_node(cv<3>);
            return make_node(cv<0>, A, B);
        });

    constexpr auto sum_visitor = [](auto value, auto... inputs) consteval -> int
    {
        if constexpr (sizeof...(inputs) == 0)
            return value;
        else
            return (inputs + ...);
    };

    STATIC_CHECK(visit_fold(sum_visitor, graph) == 8);
}

TEST_CASE("visit_fold: diamond delivers shared node's result twice", "[digraph][visit_fold]")
{
    constexpr auto graph = make_graph(
        []() consteval
        {
            auto A = make_node(cv<10>);
            auto B = make_node(cv<0>, A);
            auto C = make_node(cv<0>, A);
            return make_node(cv<0>, B, C);
        });

    constexpr auto pass_through = [](auto value, auto... inputs) consteval -> int
    {
        if constexpr (sizeof...(inputs) == 0)
            return value;
        else
            return (inputs + ...);
    };

    STATIC_CHECK(visit_fold(pass_through, graph) == 20); // A reaches the root via B and C
}

TEST_CASE("visit_fold: input_token + cv_func for external inputs", "[digraph][visit_fold][inputs]")
{
    // An input_token<N> is a placeholder leaf -- the visitor decides what to
    // substitute. Here we pull from a runtime tuple of values.
    constexpr auto graph = make_graph(
        []() consteval
        {
            auto in_1 = make_node(input_token<0>{});
            auto in_2 = make_node(input_token<1>{});
            return make_node(
                cv_func<[](float a, float b)
                        {
                            return a * b;
                        }>,
                in_1, in_2);
        });

    STATIC_CHECK(graph.size() == 3);

    const float a   = 3.0f;
    const float b   = 4.0f;
    const auto args = std::make_tuple(std::ref(a), std::ref(b));

    auto result = visit_fold(
        [&](auto value, auto... inputs) -> float
        {
            if constexpr (sizeof...(inputs) == 0)
            {
                if constexpr (is_input_token<decltype(value)>)
                    return std::get<decltype(value)::index>(args);
                else
                    return static_cast<float>(value);
            }
            else if constexpr (std::is_invocable_v<decltype(value), decltype(inputs)...>)
            {
                return value(inputs...);
            }
            else
            {
                return static_cast<float>(value);
            }
        },
        graph);

    CHECK(result == a * b);
}

///////////////////////////////////////////////////////
// visit_map: visit corresponding nodes across multiple graphs
///////////////////////////////////////////////////////

TEST_CASE("visit_map: sum outputs of two independent graphs", "[digraph][visit_map]")
{
    constexpr auto g1 = make_graph(make_node(cv<10>));
    constexpr auto g2 = make_graph(make_node(cv<20>));

    auto adder = [](auto... values)
    {
        return (values + ... + 0);
    };

    auto result = visit_map(adder, g1, g2);
    CHECK(result.output() == 30);
}
