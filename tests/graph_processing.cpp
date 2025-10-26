#include <basic_types.hpp>
#include <compile_time_values.hpp>
#include <digraph.hpp>
#include <graph_processing.hpp>
#include <meta_iterator.hpp>
#include <node_syntax.hpp>
#include <overload.hpp>
#include <util/Macros.h>
#include <util/transformations.hpp>

THIRD_PARTY_INCLUDES_BEGIN
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
THIRD_PARTY_INCLUDES_END

template <typename T>
concept is_position_input_tag = std::is_same_v<std::remove_cvref_t<T>, nodes::position_input_tag>;

// Visitor struct to replace overload pattern
template <typename InputsTuple>
struct graph_visitor
{
    InputsTuple inputs;
    size_t row;
    size_t col;

    // Position input handling
    template <typename T>
        requires(is_position_input_tag<T>)
    auto operator()(T) const
    {
        return has_offset::make(row, col);
    }

    // Input node with index
    template <typename V>
        requires(is_input_token<V>)
    auto operator()(V) const -> decltype(auto)
    {
        constexpr size_t index = V::index;
        return std::get<index>(inputs);
    }

    // Named input node with tag_spec
    template <typename T>
        requires(is_tag_spec<T>)
    auto operator()(T spec) const -> decltype(auto)
    {
        return inputs[spec];
    }

    // Operation node - handle custom ops that have operator()
    template <typename F, typename... Is>
        requires(std::is_invocable_v<std::remove_cvref_t<F>, Is...>)
    auto operator()(F value, Is... input_values) const
    {
        return value(input_values...);
    }

    // Everything else - constants and values
    template <typename V, typename... Is>
        requires(!std::is_invocable_v<std::remove_cvref_t<V>, Is...>)
    auto operator()(V value, Is... input_values) const
    {
        static_assert(sizeof...(input_values) == 0, "Unhandled node type in graph processing");
        if constexpr (sizeof...(input_values) > 0)
        {
            value(input_values...); // An error here indicates that the function at this node can't be called with the arguments being passed!
        }
        return unwrap_value(value);
    }
};

// Factory function for creating visitor
template <typename Inputs>
auto make_visitor(Inputs const& inputs, size_t row, size_t col)
{
    return graph_visitor<Inputs const&>{ inputs, row, col };
}

#include <array>
#include <cmath>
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
template <size_t Rows, size_t Cols>
constexpr auto load = cv_func<[](auto obj, auto position)
                              {
                                  return obj.template load_simd<Rows, Cols>(position[props::row_offset], position[props::col_offset]);
                              }>;

} // namespace ops

constexpr auto make_inputs(auto const&... inputs)
{
    return std::make_tuple<decltype(inputs)...>(inputs...);
}

// Define input tag specs
namespace inputs
{
constexpr auto audio_in_1 = tag_spec{ type_code_v<block_memory<double>>, options{ tag_v<struct audio_in_1_tag> } };
constexpr auto audio_in_2 = tag_spec{ type_code_v<block_memory<double>>, options{ tag_v<struct audio_in_2_tag> } };
constexpr auto multiplier = tag_spec{ type_code_v<double>, options{ tag_v<struct multiplier_tag> } };
constexpr auto scale      = tag_spec{ type_code_v<has_scale>, options{ tag_v<struct scale_tag> } };
}; // namespace inputs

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

    // make_visitor is now defined globally above

    SECTION("Diamond pattern with SIMD input values")
    {
        const auto memory_1   = block_memory<double>::make(input_data_1.data(), cv<0>, cv<4>, cv<4>, cv<4>, cv<1>);
        const auto memory_2   = block_memory<double>::make(input_data_2.data(), cv<0>, cv<4>, cv<4>, cv<4>, cv<1>);
        const auto multiplier = cv<1.0>;

        // Create a diamond pattern graph with two input tokens using new syntax
        namespace n = nodes;

        constexpr auto load_1       = n::load<simd_rows, simd_cols>(n::input(inputs::audio_in_1), n::position());
        constexpr auto load_2       = n::load<simd_rows, simd_cols>(n::input(inputs::audio_in_2), n::position());
        constexpr auto multiply     = load_1 * load_2;
        constexpr auto add          = load_1 + load_2;
        constexpr auto subtract     = multiply - add;
        constexpr auto div          = subtract / multiply;
        constexpr auto final_output = div * n::input(inputs::multiplier);

        constexpr auto graph = make_graph(final_output);

        auto inputs = properties<inputs::audio_in_1, inputs::audio_in_2, inputs::multiplier>::make(std::move(memory_1), std::move(memory_2), multiplier);

        auto process_graph_simd = [&](size_t row, size_t col) -> block_t
        {
            return visit_flow(make_visitor(inputs, row, col), graph);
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

    // Named inputs test commented out for now - complex property system issues
    // SECTION("Graph with named inputs")
    // {
    //     // TODO: Fix property system to handle block_memory references properly
    // }

    SECTION("Basic interpolated load")
    {
        const auto memory_1   = block_memory<double>::make(input_data_1.data(), cv<0>, cv<4>, cv<4>, cv<4>, cv<1>);
        const auto memory_2   = block_memory<double>::make(input_data_2.data(), cv<0>, cv<4>, cv<4>, cv<4>, cv<1>);
        const auto multiplier = 1.0;

        namespace n = nodes;

        // Use bidirectional interpolation for the main interpolated load operation
        constexpr auto interp_load_1 = interpolated_load<simd_rows, simd_cols>(n::input(inputs::audio_in_1), n::position(), n::input(inputs::scale));
        constexpr auto interp_load_2 = interpolated_load<simd_rows, simd_cols>(n::input(inputs::audio_in_2), n::position(), n::input(inputs::scale));
        constexpr auto multiply      = interp_load_1 * interp_load_2;
        constexpr auto add           = interp_load_1 + interp_load_2;
        constexpr auto subtract      = multiply - add;
        constexpr auto div           = subtract / multiply;
        constexpr auto final_output  = div * n::input(inputs::multiplier);

        constexpr auto graph = make_graph(final_output);

        using inputs_t = properties<inputs::audio_in_1, inputs::audio_in_2, inputs::multiplier, inputs::scale>;

        SECTION("Row 0, Column 0, scale=1.0")
        {
            auto inputs = inputs_t::make(std::move(memory_1), std::move(memory_2), multiplier, has_scale::make(cv<1.0>, cv<1.0>));

            auto process_graph_simd = [&](size_t row, size_t col) -> block_t
            {
                return visit_flow(make_visitor(inputs, row, col), graph);
            };

            auto result   = process_graph_simd(0, 0);
            auto expected = block_t{ { -2.0, -0.5, 0.0, 0.25 } };
            REQUIRE_THAT(result, ApproximatelyEquals(expected, 1e-15));
        }

        SECTION("Row 0, Column 0, scale=0.5")
        {

            auto inputs = inputs_t::make(std::move(memory_1), std::move(memory_2), multiplier, has_scale::make(cv<0.5>, cv<0.5>));

            auto process_graph_simd = [&](size_t row, size_t col) -> block_t
            {
                return visit_flow(make_visitor(inputs, row, col), graph);
            };

            auto result   = process_graph_simd(0, 0);
            auto expected = block_t{ { -2.0, -1.0, -0.5, -0.2 } };
            REQUIRE_THAT(result, ApproximatelyEquals(expected, 1e-15));
        }

        SECTION("Row 0, Column 0, scale=0.0")
        {
            auto inputs = inputs_t::make(std::move(memory_1), std::move(memory_2), multiplier, has_scale::make(cv<0.0>, cv<0.0>));

            auto process_graph_simd = [&](size_t row, size_t col) -> block_t
            {
                return visit_flow(make_visitor(inputs, row, col), graph);
            };

            auto result   = process_graph_simd(0, 0);
            auto expected = block_t{ { -2.0, -2.0, -2.0, -2.0 } };
            REQUIRE_THAT(result, ApproximatelyEquals(expected, 1e-15));
        }

        SECTION("Row 0, Column 0, scale=1.0")
        {
            auto inputs = inputs_t::make(std::move(memory_1), std::move(memory_2), multiplier, has_scale::make(cv<3.0>, cv<1.0>));

            auto process_graph_simd = [&](size_t row, size_t col) -> block_t
            {
                return visit_flow(make_visitor(inputs, row, col), graph);
            };

            auto result_1   = process_graph_simd(0, 0);
            auto expected_1 = block_t{ { -2.0, -0.5, 0.0, 0.25 } };
            REQUIRE_THAT(result_1, ApproximatelyEquals(expected_1, 1e-15));

            auto result_2   = process_graph_simd(1, 0);
            auto expected_2 = block_t{ { 0.769231, 0.785714, 0.8, 0.8125 } };
            REQUIRE_THAT(result_2, ApproximatelyEquals(expected_2, 1e-6));
        }

        SECTION("Row 0, Column 0, scale=1/100")
        {
            auto inputs = inputs_t::make(std::move(memory_1), std::move(memory_2), multiplier, has_scale::make(cv<0.01f>, cv<0.01f>));

            auto process_graph_simd = [&](size_t row, size_t col) -> block_t
            {
                return visit_flow(make_visitor(inputs, row, col), graph);
            };

            auto result = process_graph_simd(2, 2);
            CHECK(result[0, 0] == Catch::Approx(-1.72727273281448124));
        }
    }

    // Interpolated load with named inputs also commented out
    // SECTION("Interpolated load with named inputs")
    // {
    //     // TODO: Fix property system to handle block_memory references properly
    // }
}

TEST_CASE("Graph node operations", "[graph_processing][nodes]")
{
    namespace n = nodes;

    // make_visitor is now defined globally above

    SECTION("Property accessor node")
    {
        // Create a graph that extracts the row offset
        constexpr auto position_input = n::position();
        constexpr auto row_value      = n::property<props::row_offset>(position_input);
        constexpr auto graph          = make_graph(row_value);

        // Process using make_visitor pattern
        auto inputs        = std::make_tuple();
        auto process_graph = [&](size_t row, size_t col)
        {
            return visit_flow(make_visitor(inputs, row, col), graph);
        };

        auto result = process_graph(5, 10);
        REQUIRE(unwrap_value(result) == 5);
    }

    SECTION("Polynomial evaluation")
    {
        // Test polynomial: 2x^2 + 3x + 1
        // Coefficients are in order: constant, x, x^2, ...
        constexpr auto x_input = n::input<0>();
        constexpr auto poly    = n::polynomial(x_input, n::constant<1.0>(), n::constant<3.0>(), n::constant<2.0>());
        constexpr auto graph   = make_graph(poly);

        auto process_graph = [&](double x_val)
        {
            auto inputs = std::make_tuple(x_val);
            return visit_flow(make_visitor(inputs, 0, 0), graph);
        };

        // Test multiple values
        REQUIRE_THAT(process_graph(0.0), WithinRel(1.0, 0.001)); // 2*0 + 3*0 + 1 = 1
        REQUIRE_THAT(process_graph(1.0), WithinRel(6.0, 0.001)); // 2*1 + 3*1 + 1 = 6
        REQUIRE_THAT(process_graph(2.0), WithinRel(15.0, 0.001)); // 2*4 + 3*2 + 1 = 15
        REQUIRE_THAT(process_graph(-1.0), WithinRel(0.0, 0.001)); // 2*1 + 3*(-1) + 1 = 0
        REQUIRE_THAT(process_graph(0.5), WithinRel(3.0, 0.001)); // 2*0.25 + 3*0.5 + 1 = 3
    }

    SECTION("Trivial polynomials")
    {
        constexpr auto x_input = n::input<0>();

        // Constant polynomial: f(x) = 5
        constexpr auto constant_poly = n::polynomial(x_input, n::constant<5.0>());
        constexpr auto const_graph   = make_graph(constant_poly);

        // Linear ramp: f(x) = x
        constexpr auto ramp_poly  = n::polynomial(x_input, n::constant<0.0>(), n::constant<1.0>());
        constexpr auto ramp_graph = make_graph(ramp_poly);

        // Offset ramp: f(x) = x + 10
        constexpr auto offset_ramp  = n::polynomial(x_input, n::constant<10.0>(), n::constant<1.0>());
        constexpr auto offset_graph = make_graph(offset_ramp);

        // Scaled ramp: f(x) = 2x
        constexpr auto scaled_ramp  = n::polynomial(x_input, n::constant<0.0>(), n::constant<2.0>());
        constexpr auto scaled_graph = make_graph(scaled_ramp);

        auto test_poly = [&](auto graph, double x_val)
        {
            auto inputs = std::make_tuple(x_val);
            return visit_flow(make_visitor(inputs, 0, 0), graph);
        };

        // Test constant polynomial
        REQUIRE_THAT(test_poly(const_graph, 0.0), WithinRel(5.0, 0.001));
        REQUIRE_THAT(test_poly(const_graph, 1.0), WithinRel(5.0, 0.001));
        REQUIRE_THAT(test_poly(const_graph, -10.0), WithinRel(5.0, 0.001));

        // Test linear ramp
        REQUIRE_THAT(test_poly(ramp_graph, 0.0), WithinRel(0.0, 0.001));
        REQUIRE_THAT(test_poly(ramp_graph, 1.0), WithinRel(1.0, 0.001));
        REQUIRE_THAT(test_poly(ramp_graph, 5.0), WithinRel(5.0, 0.001));
        REQUIRE_THAT(test_poly(ramp_graph, -3.0), WithinRel(-3.0, 0.001));

        // Test offset ramp
        REQUIRE_THAT(test_poly(offset_graph, 0.0), WithinRel(10.0, 0.001));
        REQUIRE_THAT(test_poly(offset_graph, 1.0), WithinRel(11.0, 0.001));
        REQUIRE_THAT(test_poly(offset_graph, -5.0), WithinRel(5.0, 0.001));

        // Test scaled ramp
        REQUIRE_THAT(test_poly(scaled_graph, 1.0), WithinRel(2.0, 0.001));
        REQUIRE_THAT(test_poly(scaled_graph, 3.0), WithinRel(6.0, 0.001));
        REQUIRE_THAT(test_poly(scaled_graph, -2.0), WithinRel(-4.0, 0.001));
    }

    SECTION("Higher order polynomials")
    {
        constexpr auto x_input = n::input<0>();

        // Quadratic: f(x) = x^2
        constexpr auto quad       = n::polynomial(x_input, n::constant<0.0>(), n::constant<0.0>(), n::constant<1.0>());
        constexpr auto quad_graph = make_graph(quad);

        // Cubic: f(x) = x^3 - 2x + 1
        constexpr auto cubic       = n::polynomial(x_input, n::constant<1.0>(), n::constant<-2.0>(), n::constant<0.0>(), n::constant<1.0>());
        constexpr auto cubic_graph = make_graph(cubic);

        auto test_poly = [&](auto graph, double x_val)
        {
            auto inputs = std::make_tuple(x_val);
            return visit_flow(make_visitor(inputs, 0, 0), graph);
        };

        // Test quadratic
        REQUIRE_THAT(test_poly(quad_graph, 0.0), WithinRel(0.0, 0.001));
        REQUIRE_THAT(test_poly(quad_graph, 2.0), WithinRel(4.0, 0.001));
        REQUIRE_THAT(test_poly(quad_graph, -3.0), WithinRel(9.0, 0.001));

        // Test cubic: x^3 - 2x + 1
        REQUIRE_THAT(test_poly(cubic_graph, 0.0), WithinRel(1.0, 0.001)); // 0 - 0 + 1 = 1
        REQUIRE_THAT(test_poly(cubic_graph, 1.0), WithinRel(0.0, 0.001)); // 1 - 2 + 1 = 0
        REQUIRE_THAT(test_poly(cubic_graph, 2.0), WithinRel(5.0, 0.001)); // 8 - 4 + 1 = 5
        REQUIRE_THAT(test_poly(cubic_graph, -1.0), WithinRel(2.0, 0.001)); // -1 + 2 + 1 = 2
    }

    SECTION("Trigonometric functions")
    {
        // Test sin(pi/2) = 1
        constexpr double pi_half = 1.5707963267948966;
        constexpr auto x         = make_node(cv<pi_half>);
        constexpr auto sin_x     = n::sin(x);
        constexpr auto graph     = make_graph(sin_x);

        auto inputs        = std::make_tuple();
        auto process_graph = [&](size_t row, size_t col)
        {
            return visit_flow(make_visitor(inputs, row, col), graph);
        };

        auto result = process_graph(0, 0);
        REQUIRE_THAT(result, WithinRel(1.0, 0.001));
    }

    SECTION("Complex graph: sin(2*pi*row/100)")
    {
        // This tests the workflow: position -> extract row -> divide by 100 -> multiply by 2pi -> sin
        constexpr auto position_input = n::position();
        constexpr auto row            = n::property<props::row_offset>(position_input);
        constexpr auto row_div_100    = row / make_node(cv<100.0>);
        constexpr auto two_pi         = make_node(cv<2.0>) * n::pi();
        constexpr auto angle          = row_div_100 * two_pi;
        constexpr auto result         = n::sin(angle);
        constexpr auto graph          = make_graph(result);

        // Test with row = 25 (should give sin(pi/2) = 1)
        auto inputs        = std::make_tuple();
        auto process_graph = [&](size_t row, size_t col)
        {
            return visit_flow(make_visitor(inputs, row, col), graph);
        };

        auto result_val = process_graph(25, 0);
        REQUIRE_THAT(result_val, WithinRel(1.0, 0.001));
    }

    SECTION("Span-based property access") if (false)
    {
        // Test row_span property access
        auto r_span = row_span::make(cv<4>, cv<10>); // 4 rows starting at row 10

        constexpr auto span_input   = n::input<0>();
        constexpr auto rows_prop    = n::property<props::rows>(span_input);
        constexpr auto offset_prop  = n::property<props::row_offset>(span_input);
        constexpr auto rows_graph   = make_graph(rows_prop);
        constexpr auto offset_graph = make_graph(offset_prop);

        auto inputs        = std::make_tuple(r_span);
        auto process_graph = [&](auto graph)
        {
            return visit_flow(make_visitor(inputs, 0, 0), graph);
        };

        // Test rows property - should return simd_block filled with 4
        auto rows_result = unwrap_value(process_graph(rows_graph));
        REQUIRE(rows_result == 10);

        // Test row_offset property - should return [10, 11, 12, 13]
        auto offset_result = unwrap_value(process_graph(offset_graph));
        CHECK(offset_result == 4);
    }

    SECTION("Span-based trigonometric operations") if (false)
    {
        // Test applying sin to a row span
        auto r_span = row_span::make(cv<0>, cv<4>); // 4 rows starting at row 0

        constexpr auto span_input = n::input<0>();
        // Convert row indices to angles: 0, pi/4, pi/2, 3pi/4
        constexpr auto angles     = (n::pi() / make_node(cv<4.0>)) * n::span_values(span_input);
        constexpr auto sin_result = n::sin(angles);
        constexpr auto graph      = make_graph(sin_result);

        auto inputs = std::make_tuple(r_span);
        auto result = visit_flow(make_visitor(inputs, 0, 0), graph);

        // Check sin values
        REQUIRE_THAT((unwrap_value(result)[0, 0]), WithinRel(0.0, 0.001)); // sin(0) = 0
        REQUIRE_THAT((unwrap_value(result)[0, 1]), WithinRel(0.7071, 0.001)); // sin(pi/4) ≈ 0.7071
        REQUIRE_THAT((unwrap_value(result)[0, 2]), WithinRel(1.0, 0.001)); // sin(pi/2) = 1
        REQUIRE_THAT((unwrap_value(result)[0, 3]), WithinRel(0.7071, 0.001)); // sin(3pi/4) ≈ 0.7071
    }

    SECTION("Span-based polynomial evaluation") if (false)
    {
        // Test polynomial evaluation on column span
        auto c_span = col_span::make(cv<4>, cv<0>); // 4 columns starting at col 0

        constexpr auto span_input  = n::input<0>();
        constexpr auto col_indices = n::property<props::col_offset>(span_input);
        // Evaluate polynomial x^2 - 2x + 1 at col indices [0, 1, 2, 3]
        constexpr auto poly_result = n::polynomial(col_indices, n::constant<1.0>(), n::constant<-2.0>(), n::constant<1.0>());
        constexpr auto graph       = make_graph(poly_result);

        auto inputs = std::make_tuple(c_span);
        auto result = visit_flow(make_visitor(inputs, 0, 0), graph);

        // Check polynomial values: x^2 - 2x + 1
        REQUIRE_THAT((unwrap_value(result)), WithinRel(1.0, 0.001)); // 0^2 - 2*0 + 1 = 1
        REQUIRE_THAT((unwrap_value(result)), WithinRel(0.0, 0.001)); // 1^2 - 2*1 + 1 = 0
        REQUIRE_THAT((unwrap_value(result)), WithinRel(1.0, 0.001)); // 2^2 - 2*2 + 1 = 1
        REQUIRE_THAT((unwrap_value(result)), WithinRel(4.0, 0.001)); // 3^2 - 2*3 + 1 = 4
    }

}
