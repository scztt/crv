#include <basic_types.hpp>
#include <compile_time_values.hpp>
#include <digraph.hpp>
#include <graph_processing.hpp>
#include <meta_iterator.hpp>
#include <ni_overload.hpp>
#include <util/Macros.h>

THIRD_PARTY_INCLUDES_BEGIN
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
THIRD_PARTY_INCLUDES_END

#include <array>
#include <tuple>

using namespace digraph;
using namespace Catch::Matchers;

namespace
{
template <typename T, size_t Rows, size_t Cols, axis Layout>
struct SIMDBlockMatcher : Catch::Matchers::MatcherBase<simd_block<T, Rows, Cols, Layout>>
{
    simd_block<T, Rows, Cols, Layout> expected;
    T tolerance;

    SIMDBlockMatcher(const simd_block<T, Rows, Cols, Layout>& exp, T tol = T(1e-6)) : expected(exp), tolerance(tol)
    {
    }

    bool match(const simd_block<T, Rows, Cols, Layout>& actual) const override
    {
        for (size_t r = 0; r < Rows; ++r)
        {
            for (size_t c = 0; c < Cols; ++c)
            {
                if (std::abs(actual(r, c) - expected(r, c)) > tolerance)
                {
                    return false;
                }
            }
        }
        return true;
    }

    std::string describe() const override
    {
        return "approximately equals the expected SIMD block within tolerance " + Catch::Detail::stringify(expected);
    }
};

template <typename T, size_t Rows, size_t Cols, axis Layout>
auto ApproximatelyEquals(const simd_block<T, Rows, Cols, Layout>& expected, T tolerance = T(1e-6))
{
    return SIMDBlockMatcher<T, Rows, Cols, Layout>(expected, tolerance);
}

} // namespace

namespace Catch
{

template <typename T, size_t Rows, size_t Cols, axis Layout>
struct StringMaker<simd_block<T, Rows, Cols, Layout>>
{
    static std::string convert(const simd_block<T, Rows, Cols, Layout>& block)
    {
        std::ostringstream oss;
        oss << "simd_block<" << typeid(T).name() << ", " << Rows << ", " << Cols << ", " << (Layout == axis::row ? "row" : "col") << "> { ";
        for (size_t r = 0; r < Rows; ++r)
        {
            oss << "{ ";
            for (size_t c = 0; c < Cols; ++c)
            {
                oss << block(r, c);
                if (c < Cols - 1)
                    oss << ", ";
            }
            oss << " }";
            if (r < Rows - 1)
                oss << ", ";
        }
        oss << " }";
        return oss.str();
    }
};

}; // namespace Catch

namespace ops
{
constexpr auto add = cv_func<[](auto x, auto y)
                             {
                                 return x + y;
                             }>;

constexpr auto sub = cv_func<[](auto x, auto y)
                             {
                                 return x - y;
                             }>;

constexpr auto mul = cv_func<[](auto x, auto y)
                             {
                                 return x * y;
                             }>;

constexpr auto div = cv_func<[](auto x, auto y)
                             {
                                 return x / y;
                             }>;

constexpr auto neg = cv_func<[](auto x)
                             {
                                 return -x;
                             }>;

template <size_t Rows, size_t Cols>
constexpr auto load = cv_func<[](auto obj, auto position)
                              {
                                  return obj.template load_simd<Rows, Cols>(position[props::row_offset], position[props::col_offset]);
                              }>;
} // namespace ops

struct position_input_tag
{
};

template <typename T>
concept is_position_input_tag = std::is_same_v<std::remove_cvref_t<T>, position_input_tag>;

constexpr auto make_inputs(auto const&... inputs)
{
    return std::make_tuple<decltype(inputs)...>(inputs...);
}

TEST_CASE("Graph with block_memory SIMD inputs", "[graph_processing][simd]")
{
    // Allocate memory for SIMD inputs
    alignas(32) std::array<double, 16> input_data_1;
    alignas(32) std::array<double, 16> input_data_2;

    // Fill with test data
    for (size_t i = 0; i < 16; ++i)
    {
        input_data_1[i] = static_cast<double>(i + 1); // 1, 2, 3, ..., 16
        input_data_2[i] = static_cast<double>((i + 1) * 0.5f); // 0.5, 1, 1.5, ..., 8
    }

    constexpr auto simd_rows = 1;
    constexpr auto simd_cols = 4;
    using block_t            = simd_block<double, simd_rows, simd_cols, axis::col>;

    // Create a diamond pattern graph with two input tokens
    constexpr auto position     = make_node(position_input_tag{});
    constexpr auto input_1      = make_node(input_token<0>{});
    constexpr auto input_2      = make_node(input_token<1>{});
    constexpr auto input_3      = make_node(input_token<2>{});
    constexpr auto load_1       = make_node(ops::load<simd_rows, simd_cols>, input_1, position);
    constexpr auto load_2       = make_node(ops::load<simd_rows, simd_cols>, input_2, position);
    constexpr auto multiply     = make_node(ops::mul, load_1, load_2);
    constexpr auto add          = make_node(ops::add, load_1, load_2);
    constexpr auto subtract     = make_node(ops::sub, multiply, add);
    constexpr auto div          = make_node(ops::div, subtract, multiply);
    constexpr auto final_output = make_node(ops::mul, div, input_3);

    constexpr auto graph = make_graph(final_output);

    SECTION("Diamond pattern with SIMD input values")
    {
        const auto memory_1   = block_memory<double>::make(input_data_1.data(), cv<0>, cv<4>, cv<4>, cv<4>, cv<1>);
        const auto memory_2   = block_memory<double>::make(input_data_2.data(), cv<0>, cv<4>, cv<4>, cv<4>, cv<1>);
        const auto multiplier = 1.0;

        auto inputs = make_inputs(memory_1, memory_2, multiplier);

        auto process_graph_simd = [&inputs, &graph](size_t row, size_t col) -> block_t
        {
            auto visitor = overload(
                [&]<is_position_input_tag T>(T)
                {
                    return has_offset::make(row, col);
                },

                // Input node
                [&]<is_input_token V>(V) -> decltype(auto)
                {
                    constexpr size_t index = V::index;
                    return std::get<index>(inputs);
                },

                // operation node
                []<typename F, typename... Is>
                    requires(std::is_invocable_v<F, Is...>)
                (F value, Is... inputs)
                {
                    return value(inputs...);
                },

                // everything else
                [](auto value, auto... inputs)
                {
                    static_assert(sizeof...(inputs) == 0, "Unhandled node type in graph processing");
                    return value;
                });

            return visit_flow(visitor, graph);
        };

        // Test with different offsets
        SECTION("Row 0, Column 0")
        {
            auto result   = process_graph_simd(0, 0);
            auto expected = block_t{ { -2.0, -0.5, 0.0, 0.25 } };
            REQUIRE_THAT(result, ApproximatelyEquals(expected, 1e-15));
        }

        SECTION("Row 1, Column 2")
        {
            auto result   = process_graph_simd(1, 0);
            auto expected = block_t{ { 0.4, 0.5, 0.571429, 0.625 } };
            REQUIRE_THAT(result, ApproximatelyEquals(expected, 1e-6));
        }

        SECTION("Row 2, Column 1")
        {
            auto result   = process_graph_simd(2, 0);
            auto expected = block_t{ { 0.666667, 0.7, 0.727273, 0.75 } };
            REQUIRE_THAT(result, ApproximatelyEquals(expected, 1e-6));
        }

        SECTION("Row 3, Column 3")
        {
            auto result   = process_graph_simd(3, 0);
            auto expected = block_t{ { 0.769231, 0.785714, 0.8, 0.8125 } };
            REQUIRE_THAT(result, ApproximatelyEquals(expected, 1e-6));
        }
    }
}
