#include <basic_types.hpp>
#include <compile_time_values.hpp>
#include <graph/digraph.hpp>
#include <graph/graph_processing.hpp>
#include <graph/memory.hpp>
#include <meta_iterator.hpp>
#include <node_syntax.hpp>
#include <overload.hpp>
#include <util/Macros.h>
#include <util/apply.hpp>
#include <util/transformations.hpp>

THIRD_PARTY_INCLUDES_BEGIN
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
THIRD_PARTY_INCLUDES_END

#include <iostream>

using namespace phs;

template <typename T>
concept is_cursor_input_tag = std::is_same_v<std::remove_cvref_t<T>, nodes::cursor_input_tag>;

template <auto options>
struct apply_shape_visitor
{
    template <typename T>
        requires(digraph::is_node_with_options<T>)
    auto operator()(T value, auto... inputs) const
    {
        return value.template make<options>();
    }

    template <typename T>
        requires(!digraph::is_node_with_options<T>)
    auto operator()(T value, auto...) const
    {
        return value;
    }
};

// Visitor struct to replace overload pattern
template <typename InputsTuple, size_t rows, size_t cols>
struct graph_visitor
{
    InputsTuple inputs;
    size_t row_offset;
    size_t col_offset;

    // Position input handling
    template <typename T>
        requires(is_cursor_input_tag<T>)
    auto operator()(T) const
    {
        return cursor::make(cv<rows>, cv<cols>, row_offset, col_offset);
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
        return value;
    }
};

template <auto rows, auto cols>
auto with_shape(auto&& g)
{
    using option_t         = properties<props::rows, props::cols>;
    constexpr auto options = option_t::make(rows, cols);
    return visit_flow_transform(apply_shape_visitor<options>{}, std::forward<decltype(g)>(g));
}

// Factory function for creating visitor
template <typename Inputs>
auto make_visitor(Inputs const& inputs, size_t row, size_t col)
{
    return graph_visitor<Inputs const&, 1, 4>{ inputs, row, col };
}

#include <array>
#include <cmath>
#include <tuple>

using namespace digraph;
using namespace Catch::Matchers;

namespace
{
template <typename T, size_t Rows, size_t Cols, axis Layout>
struct SIMDBlockMatcher : Catch::Matchers::MatcherBase<simd::block<T, Rows, Cols, Layout>>
{
    simd::block<T, Rows, Cols, Layout> expected;
    T tolerance;

    SIMDBlockMatcher(const simd::block<T, Rows, Cols, Layout>& exp, T tol = T(1e-6)) : expected(exp), tolerance(tol)
    {
    }

    bool match(const simd::block<T, Rows, Cols, Layout>& actual) const override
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
auto ApproximatelyEquals(const simd::block<T, Rows, Cols, Layout>& expected, T tolerance = T(1e-6))
{
    return SIMDBlockMatcher<T, Rows, Cols, Layout>(expected, tolerance);
}

} // namespace

namespace Catch
{

template <typename T, size_t Rows, size_t Cols, axis Layout>
struct StringMaker<simd::block<T, Rows, Cols, Layout>>
{
    static std::string convert(const simd::block<T, Rows, Cols, Layout>& block)
    {
        std::ostringstream oss;
        oss << "simd::block<" << typeid(T).name() << ", " << Rows << ", " << Cols << ", " << (Layout == axis::row ? "row" : "col") << "> { ";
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

}

; // namespace Catch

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

// Allocate memory for SIMD inputs
alignas(32) std::array<double, 16> input_data_1 = []()
{
    std::array<double, 16> data{};
    for (size_t i = 0; i < 16; ++i)
    {
        data[i] = static_cast<double>(i + 1); // 1, 2, 3, ..., 16
    }
    return data;
}();

alignas(32) std::array<double, 16> input_data_2 = []()
{
    std::array<double, 16> data{};
    for (size_t i = 0; i < 16; ++i)
    {
        data[i] = static_cast<double>((i + 1) * 0.5f); // 0.5, 1, 1.5, ..., 8
    }
    return data;
}();

constexpr auto simd_rows = 1;
constexpr auto simd_cols = 4;
using block_t            = simd::block<double, simd_rows, simd_cols, axis::col>;

TEST_CASE("Graph with block_memory SIMD inputs", "[graph_processing][simd]")
{
    SECTION("Basic constness checks")
    {
        const auto memory_1   = block_memory<double>::make(input_data_1.data(), cv<0>, cv<4>, cv<4>, cv<4>, cv<1>);
        const auto memory_2   = block_memory<double>::make(input_data_2.data(), cv<0>, cv<4>, cv<4>, cv<4>, cv<1>);
        const auto multiplier = cv<1.0>;

        // Create a diamond pattern graph with two input tokens using new syntax
        namespace n = nodes;

        constexpr auto c          = n::cursor();
        constexpr auto rows       = n::property(c, props::rows);
        constexpr auto rows_added = rows + n::constant<1.0>();
        constexpr auto new_cursor = n::as_properties<cursor>(rows_added, cv<1>, cv<1>, cv<1>);

        constexpr auto graph = make_graph(new_cursor);

        auto inputs = properties<inputs::audio_in_1, inputs::audio_in_2, inputs::multiplier>::make(std::move(memory_1), std::move(memory_2), multiplier);

        auto process_graph_simd = [&](size_t row_offset, size_t col_offset)
        {
            return visit_flow(make_visitor(inputs, row_offset, col_offset), with_shape<simd_rows, simd_cols>(graph));
        };

        SECTION("Row 0, Column 0")
        {
            auto result = process_graph_simd(0, 0);
            static_assert(is_cv_any<decltype(result[props::rows])>);
            CHECK(result[props::rows] == 2.0);
        }
    }

    SECTION("Diamond pattern with SIMD input values")
    {
        const auto memory_1   = block_memory<double>::make(input_data_1.data(), cv<0>, cv<4>, cv<4>, cv<4>, cv<1>);
        const auto memory_2   = block_memory<double>::make(input_data_2.data(), cv<0>, cv<4>, cv<4>, cv<4>, cv<1>);
        const auto multiplier = cv<1.0>;

        // Create a diamond pattern graph with two input tokens using new syntax
        namespace n = nodes;

        constexpr auto load_1       = n::load(n::input(inputs::audio_in_1), n::cursor());
        constexpr auto load_2       = n::load(n::input(inputs::audio_in_2), n::cursor());
        constexpr auto multiply     = load_1 * load_2;
        constexpr auto add          = load_1 + load_2;
        constexpr auto subtract     = multiply - add;
        constexpr auto div          = subtract / multiply;
        constexpr auto final_output = div * n::input(inputs::multiplier);

        constexpr auto graph = make_graph(final_output);

        auto inputs = properties<inputs::audio_in_1, inputs::audio_in_2, inputs::multiplier>::make(std::move(memory_1), std::move(memory_2), multiplier);

        auto process_graph_simd = [&](size_t row_offset, size_t col_offset)
        {
            return visit_flow(make_visitor(inputs, row_offset, col_offset), with_shape<simd_rows, simd_cols>(graph));
        };

        SECTION("Row 0, Column 0")
        {
            auto result   = process_graph_simd(0, 0);
            auto expected = block_t{ { -2.0, -0.5, 0.0, 0.25 } };
            REQUIRE_THAT(unwrap_value(result), ApproximatelyEquals(expected, 1e-15));
        }
    }

    SECTION("Graph with named inputs")
    {
        // TODO: Fix property system to handle block_memory references properly
    }
}

TEST_CASE("Interpolation")
{
    using inputs_t = properties<inputs::audio_in_1, inputs::audio_in_2, inputs::multiplier, inputs::scale>;

    const auto memory_1   = block_memory<double>::make(input_data_1.data(), cv<0>, cv<4>, cv<4>, cv<4>, cv<1>);
    const auto memory_2   = block_memory<double>::make(input_data_2.data(), cv<0>, cv<4>, cv<4>, cv<4>, cv<1>);
    const auto multiplier = 1.0;

    namespace n = nodes;

    // Get integer position and scale it to floating point
    constexpr auto cursor = n::cursor();

    SECTION("linear generic pipeline") // NEW DESIGN WITH SIMD_BLOCK UTILITIES
    {
        // This section demonstrates the proposed generic interpolation pipeline
        // Now uses simd::block utility functions that you can wrap in nodes

        // Get scale input
        constexpr auto scale = n::input(inputs::scale);

        // Create blocks of row and column indices using the utility functions - FIXED: both as row vectors with correct dimensions
        constexpr auto row_indices = n::steps<double, axis::col>(n::property(cursor, props::row_offset) * n::property(scale, props::rows_f), cv<0>, n::property(cursor, props::cols));
        constexpr auto col_indices = n::steps<double, axis::col>(n::property(cursor, props::col_offset) * n::property(scale, props::cols_f), n::property(scale, props::cols_f), n::property(cursor, props::cols));

        // Function 1: Convert floating point positions to integer indices and fractions
        constexpr auto interpolation                                                                                      = n::compute_interpolation_indices(row_indices, col_indices);
        const auto [corrected_row_idx_block, corrected_col_idx_block, corrected_row_frac_block, corrected_col_frac_block] = n::decompose<4>(interpolation);

        // Load all the values we need using the computed indices
        constexpr auto values = n::load_n(n::input(inputs::audio_in_1), corrected_row_idx_block, corrected_col_idx_block);

        // Function 2: Fold the values back using bilinear interpolation
        constexpr auto result = n::bilinear_fold<simd_rows, simd_cols>(values, corrected_row_frac_block, corrected_col_frac_block);

        constexpr auto graph = make_graph(result);

        auto process_graph_simd = [&](auto const& inputs, size_t row_offset, size_t col_offset)
        {
            return visit_flow(make_visitor(inputs, row_offset, col_offset), with_shape<simd_rows, simd_cols>(graph));
        };

        SECTION("test n::steps output")
        {
            const auto test_memory_1 = block_memory<double>::make(input_data_1.data(), cv<0>, cv<4>, cv<4>, cv<4>, cv<1>);
            const auto test_memory_2 = block_memory<double>::make(input_data_2.data(), cv<0>, cv<4>, cv<4>, cv<4>, cv<1>);
            auto inputs              = inputs_t::make(test_memory_1, test_memory_2, multiplier, has_scale::make(cv<1.0>, cv<1.0>));

            // Test 1: n::steps with constants works correctly
            constexpr auto col_indices_node = n::steps<double, axis::col>(cv<0>, cv<1.0>, cv<4>); // Simple: start=0, step=1.0, count=4
            constexpr auto col_graph        = make_graph(col_indices_node);
            auto col_process                = [&](auto const& inputs, size_t row_offset, size_t col_offset)
            {
                return visit_flow(make_visitor(inputs, row_offset, col_offset), with_shape<simd_rows, simd_cols>(col_graph));
            };
            auto col_result   = unwrap_value(col_process(inputs, 0, 0));
            auto col_expected = block_t{ { 0.0, 1.0, 2.0, 3.0 } };
            REQUIRE_THAT(col_result, ApproximatelyEquals(col_expected, 1e-8));

            // Test 2: n::steps with graph expressions (what the real graph uses)
            constexpr auto col_indices_real = n::steps<double, axis::col>(n::property(cursor, props::col_offset) * n::property(scale, props::cols_f), n::property(scale, props::cols_f), n::property(cursor, props::cols));
            constexpr auto real_graph       = make_graph(col_indices_real);
            auto real_process               = [&](auto const& inputs, size_t row_offset, size_t col_offset)
            {
                return visit_flow(make_visitor(inputs, row_offset, col_offset), with_shape<simd_rows, simd_cols>(real_graph));
            };
            auto real_result = unwrap_value(real_process(inputs, 0, 0));
            REQUIRE_THAT(real_result, ApproximatelyEquals(col_expected, 1e-8)); // Should also be [0, 1, 2, 3]

            // Debug: Test the actual col_indices from the main graph
            constexpr auto scale            = n::input(inputs::scale);
            constexpr auto main_col_indices = n::steps<double, axis::col>(n::property(cursor, props::col_offset) * n::property(scale, props::cols_f), n::property(scale, props::cols_f), n::property(cursor, props::cols));
            constexpr auto main_col_graph   = make_graph(main_col_indices);
            auto main_col_process           = [&](auto const& inputs, size_t row_offset, size_t col_offset)
            {
                return visit_flow(make_visitor(inputs, row_offset, col_offset), with_shape<simd_rows, simd_cols>(main_col_graph));
            };
            auto main_col_result = unwrap_value(main_col_process(inputs, 0, 0));
            std::cout << "Main graph col_indices: [" << main_col_result[0, 0] << ", " << main_col_result[0, 1] << ", " << main_col_result[0, 2] << ", " << main_col_result[0, 3] << "]" << std::endl;

            // Debug: Check what the main graph's row_indices look like
            constexpr auto main_row_indices = n::steps<double, axis::row>(n::property(cursor, props::row_offset) * n::property(scale, props::rows_f), n::property(scale, props::rows_f), n::property(cursor, props::rows));
            constexpr auto main_row_graph   = make_graph(main_row_indices);
            auto main_row_process           = [&](auto const& inputs, size_t row_offset, size_t col_offset)
            {
                return visit_flow(make_visitor(inputs, row_offset, col_offset), with_shape<simd_rows, simd_cols>(main_row_graph));
            };
            auto main_row_result = unwrap_value(main_row_process(inputs, 0, 0));
            std::cout << "Main graph row_indices: [" << main_row_result[0, 0] << ", " << main_row_result[1, 0] << ", " << main_row_result[2, 0] << ", " << main_row_result[3, 0] << "]" << std::endl;

            // Debug: Check what the cursor col_offset actually is
            constexpr auto cursor_node      = n::cursor();
            constexpr auto col_offset_node  = n::property(cursor_node, props::col_offset);
            constexpr auto col_offset_graph = make_graph(col_offset_node);
            auto col_offset_process         = [&](auto const& inputs, size_t row_offset, size_t col_offset)
            {
                return visit_flow(make_visitor(inputs, row_offset, col_offset), with_shape<simd_rows, simd_cols>(col_offset_graph));
            };
            auto cursor_col_offset = unwrap_value(col_offset_process(inputs, 0, 0));
            std::cout << "cursor.col_offset when called with (0, 0): " << cursor_col_offset << std::endl;

            // Debug: Check what indices the main graph's compute_interpolation_indices actually produces
            constexpr auto main_interpolation                                                             = n::compute_interpolation_indices(row_indices, col_indices);
            const auto [main_row_idx_block, main_col_idx_block, main_row_frac_block, main_col_frac_block] = n::decompose<4>(main_interpolation);
            constexpr auto main_col_indices_graph                                                         = make_graph(main_col_idx_block);
            auto main_col_indices_process                                                                 = [&](auto const& inputs, size_t row_offset, size_t col_offset)
            {
                return visit_flow(make_visitor(inputs, row_offset, col_offset), with_shape<simd_rows, simd_cols>(main_col_indices_graph));
            };
            auto main_col_indices_result = unwrap_value(main_col_indices_process(inputs, 0, 0));
            std::cout << "Main graph actual col indices passed to load_n:" << std::endl;
            for (size_t col = 0; col < 4; ++col)
            {
                std::cout << "Position " << col << " indices [0-3]: " << main_col_indices_result[0, col] << ", " << main_col_indices_result[1, col] << ", " << main_col_indices_result[2, col] << ", " << main_col_indices_result[3, col] << std::endl;
            }

            // Debug: Check what the ROW indices look like
            constexpr auto main_row_indices_graph = make_graph(main_row_idx_block);
            auto main_row_indices_process         = [&](auto const& inputs, size_t row_offset, size_t col_offset)
            {
                return visit_flow(make_visitor(inputs, row_offset, col_offset), with_shape<simd_rows, simd_cols>(main_row_indices_graph));
            };
            auto main_row_indices_result = unwrap_value(main_row_indices_process(inputs, 0, 0));
            std::cout << "Main graph actual row indices passed to load_n:" << std::endl;
            for (size_t col = 0; col < 4; ++col)
            {
                std::cout << "Position " << col << " indices [0-3]: " << main_row_indices_result[0, col] << ", " << main_row_indices_result[1, col] << ", " << main_row_indices_result[2, col] << ", " << main_row_indices_result[3, col] << std::endl;
            }

            // Debug: Test the load_n step with the CORRECTED indices to see what corner values are being loaded
            constexpr auto debug_corrected_interpolation                                                      = n::compute_interpolation_indices(row_indices, col_indices);
            const auto [debug_row_idx_block, debug_col_idx_block, debug_row_frac_block, debug_col_frac_block] = n::decompose<4>(debug_corrected_interpolation);
            constexpr auto debug_values_node                                                                  = n::load_n(n::input(inputs::audio_in_1), debug_row_idx_block, debug_col_idx_block);
            constexpr auto debug_values_graph                                                                 = make_graph(debug_values_node);
            auto debug_values_process                                                                         = [&](auto const& inputs, size_t row_offset, size_t col_offset)
            {
                return visit_flow(make_visitor(inputs, row_offset, col_offset), with_shape<simd_rows, simd_cols>(debug_values_graph));
            };
            auto debug_corner_values = unwrap_value(debug_values_process(inputs, 0, 0));
            std::cout << "Corner values loaded by load_n:" << std::endl;
            for (size_t col = 0; col < 4; ++col)
            {
                std::cout << "Position " << col << " corners [0-3]: " << debug_corner_values[0, col] << ", " << debug_corner_values[1, col] << ", " << debug_corner_values[2, col] << ", " << debug_corner_values[3, col] << std::endl;
            }

            // Debug: Test the bilinear_fold step to see what it produces
            constexpr auto debug_fold_result = n::bilinear_fold<simd_rows, simd_cols>(debug_values_node, debug_row_frac_block, debug_col_frac_block);
            constexpr auto debug_fold_graph  = make_graph(debug_fold_result);
            auto debug_fold_process          = [&](auto const& inputs, size_t row_offset, size_t col_offset)
            {
                return visit_flow(make_visitor(inputs, row_offset, col_offset), with_shape<simd_rows, simd_cols>(debug_fold_graph));
            };
            auto debug_fold_values = unwrap_value(debug_fold_process(inputs, 0, 0));
            std::cout << "Bilinear fold result: [" << debug_fold_values[0, 0] << ", " << debug_fold_values[0, 1] << ", " << debug_fold_values[0, 2] << ", " << debug_fold_values[0, 3] << "]" << std::endl;
        }

        SECTION("unit test iterated_make indices")
        {
            // Test that iterated_make provides the expected r,c indices to the lambda
            std::cout << "=== Testing iterated_make indices ===" << std::endl;

            using result_t   = simd::block<int, 4, 4, axis::row>;
            auto test_result = iterated_make<result_t, 4, 4>(
                [&]<size_t r, size_t c>()
                {
                    std::cout << "iterated_make called with r=" << r << ", c=" << c << std::endl;
                    return static_cast<int>(r * 10 + c); // Encode r,c as a single number for verification
                });

            std::cout << "Result matrix (r*10+c encoding):" << std::endl;
            for (size_t row = 0; row < 4; ++row)
            {
                std::cout << "Row " << row << ": ";
                for (size_t col = 0; col < 4; ++col)
                {
                    std::cout << test_result[row, col] << " ";
                }
                std::cout << std::endl;
            }
        }

        SECTION("unit test simd::block index access")
        {
            // Test that we can correctly access specific elements of the index simd::blocks
            const auto test_memory_1 = block_memory<double>::make(input_data_1.data(), cv<0>, cv<4>, cv<4>, cv<4>, cv<1>);
            const auto test_memory_2 = block_memory<double>::make(input_data_2.data(), cv<0>, cv<4>, cv<4>, cv<4>, cv<1>);
            auto inputs              = inputs_t::make(test_memory_1, test_memory_2, multiplier, has_scale::make(cv<1.0>, cv<1.0>));

            std::cout << "=== Testing simd::block index access ===" << std::endl;

            // Create test index blocks manually to verify access pattern
            using index_t = simd::block<int64_t, 4, 4, axis::row>;

            // Create known test indices
            index_t test_row_indices{ { { 0, 0, 1, 1 }, { 0, 0, 1, 1 }, { 0, 0, 1, 1 }, { 0, 0, 1, 1 } } };
            index_t test_col_indices{ { { 0, 1, 0, 1 }, { 1, 2, 1, 2 }, { 2, 3, 2, 3 }, { 3, 4, 3, 4 } } };

            std::cout << "Test row indices:" << std::endl;
            for (size_t r = 0; r < 4; ++r)
            {
                std::cout << "r=" << r << ": ";
                for (size_t c = 0; c < 4; ++c)
                {
                    std::cout << "c" << c << "=" << test_row_indices[r, c] << " ";
                }
                std::cout << std::endl;
            }

            std::cout << "Test col indices:" << std::endl;
            for (size_t r = 0; r < 4; ++r)
            {
                std::cout << "r=" << r << ": ";
                for (size_t c = 0; c < 4; ++c)
                {
                    std::cout << "c" << c << "=" << test_col_indices[r, c] << " ";
                }
                std::cout << std::endl;
            }

            // Test what values we get when accessing specific positions
            std::cout << "Position 0 (c=0) corner indices:" << std::endl;
            for (size_t r = 0; r < 4; ++r)
            {
                auto row_idx = test_row_indices[r, 0];
                auto col_idx = test_col_indices[r, 0];
                std::cout << "r=" << r << ", c=0: row_idx=" << row_idx << ", col_idx=" << col_idx << " → should access memory[" << row_idx << "," << col_idx << "]" << std::endl;
            }

            // TODO: Test with actual load_n - need to figure out how to pass simd::block constants to graph
        }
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
        constexpr auto position_input = n::cursor();
        constexpr auto row            = n::property(position_input, props::row_offset);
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
        constexpr auto rows_prop    = n::property(span_input, props::rows);
        constexpr auto offset_prop  = n::property(span_input, props::row_offset);
        constexpr auto rows_graph   = make_graph(rows_prop);
        constexpr auto offset_graph = make_graph(offset_prop);

        auto inputs        = std::make_tuple(r_span);
        auto process_graph = [&](auto graph)
        {
            return visit_flow(make_visitor(inputs, 0, 0), graph);
        };

        // Test rows property - should return simd::block filled with 4
        auto rows_result = unwrap_value(process_graph(rows_graph));
        CHECK(rows_result == 10);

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
        constexpr auto col_indices = n::property(span_input, props::col_offset);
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
