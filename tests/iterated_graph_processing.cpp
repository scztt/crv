#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <basic_types.hpp>
#include <compile_time_values.hpp>
#include <graph/digraph.hpp>
#include <graph/graph_processing.hpp>
#include <graph/memory.hpp>
#include <graph_helpers.hpp>
#include <meta_iterator.hpp>
#include <node_syntax.hpp>
#include <overload.hpp>
#include <type_traits>
#include <util/Macros.h>
#include <util/apply.hpp>
#include <util/transformations.hpp>

using namespace phs;
using namespace digraph;

constexpr auto simd_rows = 1;
constexpr auto simd_cols = 4;
using block_t            = simd::block<double, simd_rows, simd_cols, axis::col>;

template <typename func_t, typename state_t>
struct iterator
{
    iterator(func_t f, state_t s)
        : func{ f },
          state{ std::move(s) }
    {
    }

    std::remove_cvref_t<func_t> func;
    std::remove_cvref_t<state_t> state;

    auto operator()(auto... inputs)
    {
        auto [value, current_state] = func(inputs..., std::move(state));

        state = std::move(current_state);
        return value;
    }
};

template <typename type>
concept has_state = requires(type t) {
    { t.initial_state() };
};

constexpr auto iterator_visitor = [](auto value, auto...)
{
    if constexpr (has_state<decltype(value)>)
    {
        return iterator{ value, value.initial_state() };
    }
    else
    {
        return value;
    }
};

namespace phs::props
{
constexpr auto c1 = tag_spec{ type_code_v<double>, options{ tag_v<struct c1_tag> } };
constexpr auto c2 = tag_spec{ type_code_v<double>, options{ tag_v<struct c2_tag> } };
constexpr auto c3 = tag_spec{ type_code_v<double>, options{ tag_v<struct c3_tag> } };
} // namespace phs::props

using inputs = properties<props::c1, props::c2, props::c3>;

template <size_t steps>
__attribute__((noinline)) auto test_reference_polynomial(auto inputs)
{
    asm volatile("" : "+m"(inputs) : : "memory");
    namespace n = nodes;

    const auto graph = with_options<simd_rows, simd_cols>(make_graph(
        []() consteval
        {
            auto c = n::cursor();
            auto x = n::steps<double>(n::property(c, props::col_offset), cv<1>, n::property(c, props::cols));
            return (n::input(props::c3) * (x * x)) + (n::input(props::c2) * x) + n::input(props::c1);
        }));

    // PROCSS
    std::array<double, steps> result{};

    for (size_t col_offset = 0; col_offset < steps; col_offset += simd_cols)
    {
        auto result_slice = visit_fold(graph_visitor<1, 4, decltype(inputs)>{ inputs, 0, col_offset }, graph);
        for (size_t c = 0; c < simd_cols; ++c)
        {
            result[col_offset + c] = unwrap_value(result_slice)[0, c];
        }
    };

    return result;
}

template <size_t steps>
__attribute__((noinline)) auto test_optimized_polynomial(auto inputs)
{
    asm volatile("" : "+m"(inputs) : : "memory");
    namespace n = nodes;

    const auto graph = with_options<simd_rows, simd_cols>(make_graph(
        []() consteval
        {
            auto c = n::cursor();
            auto x = n::steps<double>(n::property(c, props::col_offset), cv<1>, n::property(c, props::cols));
            return n::polynomial(x, n::input(props::c3), n::input(props::c2), n::input(props::c1));
        }));

    // PROCSS
    std::array<double, steps> result{};

    for (size_t col_offset = 0; col_offset < steps; col_offset += simd_cols)
    {
        auto result_slice = visit_fold(graph_visitor<1, 4, decltype(inputs)>{ inputs, 0, col_offset }, graph);
        for (size_t c = 0; c < simd_cols; ++c)
        {
            result[col_offset + c] = unwrap_value(result_slice)[0, c];
        }
    };

    return result;
}

template <size_t steps>
__attribute__((noinline)) auto test_optimized_polynomial_simple(auto inputs)
{
    asm volatile("" : "+m"(inputs) : : "memory");
    namespace n = nodes;

    constexpr auto graph = with_options<simd_rows, simd_cols>(make_graph(
        []() consteval
        {
            auto c = n::cursor();
            auto x = n::steps<double>(n::property(c, props::col_offset), cv<1>, n::property(c, props::cols));
            return n::polynomial(x, n::input(props::c3), n::constant<0.0>());
        }));

    // PROCSS
    std::array<double, steps> result{};

    for (size_t col_offset = 0; col_offset < steps; col_offset += simd_cols)
    {
        auto result_slice = visit_fold(graph_visitor<1, 4, decltype(inputs)>{ inputs, 0, col_offset }, graph);
        for (size_t c = 0; c < simd_cols; ++c)
        {
            result[col_offset + c] = unwrap_value(result_slice)[0, c];
        }
    };

    return result;
}

template <size_t steps>
__attribute__((noinline)) auto test_reference_polynomial_simple(auto inputs)
{
    asm volatile("" : "+m"(inputs) : : "memory");
    namespace n = nodes;

    const auto graph = with_options<simd_rows, simd_cols>(make_graph(
        []() consteval
        {
            auto c = n::cursor();
            auto x = n::steps<double>(n::property(c, props::col_offset), cv<1>, n::property(c, props::cols));
            return x * n::input(props::c3);
        }));

    // PROCSS
    std::array<double, steps> result{};

    for (size_t col_offset = 0; col_offset < steps; col_offset += simd_cols)
    {
        auto result_slice = visit_fold(graph_visitor<1, 4, decltype(inputs)>{ inputs, 0, col_offset }, graph);
        for (size_t c = 0; c < simd_cols; ++c)
        {
            result[col_offset + c] = unwrap_value(result_slice)[0, c];
        }
    };

    return result;
}

TEST_CASE("Graph with iterator calculations", "[graph_processing][simd]")
{
    SECTION("Benchmark polynomials")
    {
        auto c1 = rand() % 10 / 5.0;
        auto c2 = rand() % 10 / 5.0;
        auto c3 = rand() % 10 / 5.0;

        auto inputs = inputs::make(c1, c2, c3);

        BENCHMARK("Reference polynomial calculation")
        {
            return test_reference_polynomial<1024>(inputs);
        };

        BENCHMARK("optimized polynomial calculation")
        {
            return test_optimized_polynomial<1024>(inputs);
        };

        BENCHMARK("Reference simple polynomial calculation")
        {
            return test_optimized_polynomial_simple<1024>(inputs);
        };

        BENCHMARK("optimized simple polynomial calculation")
        {
            return test_reference_polynomial_simple<1024>(inputs);
        };
    }

    auto c_3 = 1.0 / 1024.0;
    auto c_2 = -1.0 / 16.0;
    auto c_1 = 1.0;

    auto inputs = inputs::make(c_1, c_2, c_3);

    SECTION("Compare optimized polynomia vs exact polynomial")
    {

        SECTION("Complex polynomial output")
        {
            auto expected = test_reference_polynomial<68>(inputs);
            auto result   = test_optimized_polynomial<68>(inputs);

            CHECK(result[0] == 1);
            CHECK(result[10] == c_3 * 10 * 10 + c_2 * 10 + c_1);
            CHECK(result[64] == 1);

            for (size_t i = 0; i < 64; ++i)
            {
                INFO("Result index: " << i);
                CHECK_THAT(result[i], Catch::Matchers::WithinRel(expected[i], 1e-10));
            }
        }

        SECTION("Simple polynomial output")
        {
            auto expected = test_reference_polynomial_simple<68>(inputs);
            auto result   = test_optimized_polynomial_simple<68>(inputs);

            CHECK(result[0] == 0);
            CHECK(result[10] == 10 * c_3);
            CHECK(result[64] == 64 * c_3);

            for (size_t i = 0; i < 64; ++i)
            {
                INFO("Result index: " << i);
                CHECK_THAT(result[i], Catch::Matchers::WithinRel(expected[i], 1e-10));
            }
        }
    }
}