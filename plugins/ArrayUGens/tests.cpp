#include "basic_types.hpp"
#include "graph_processing.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_tostring.hpp>
#include <catch2/matchers/catch_matchers.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <numeric>
#include <sstream>

using Catch::Approx;

namespace Catch
{

template <class V>
constexpr bool is_gnu_vec_like_impl(...)
{
    return false;
}

template <class V>
constexpr bool is_gnu_vec_like_impl(decltype(void(std::declval<V&>()[0]), 0)*)
{
    using Elem = std::remove_cv_t<std::remove_reference_t<decltype(std::declval<V&>()[0])>>;
    // Heuristics to exclude arrays/pointers/classes while matching GCC/Clang vector types
    return !std::is_array_v<V> && !std::is_pointer_v<V> && std::is_trivial_v<V> && std::is_standard_layout_v<V> && std::is_arithmetic_v<Elem> && (sizeof(V) % sizeof(Elem) == 0);
}

template <class V>
inline constexpr bool is_gnu_vec_like_v = is_gnu_vec_like_impl<V>(nullptr);

template <class V>
concept gnu_vec_like = is_gnu_vec_like_v<V>;

template <class V>
    requires gnu_vec_like<V>
struct StringMaker<V>
{
    static std::string convert(V const& v)
    {
        using Elem              = std::remove_cv_t<std::remove_reference_t<decltype(v[0])>>;
        constexpr std::size_t N = sizeof(V) / sizeof(Elem);

        std::ostringstream oss;
        oss << "{";
        for (std::size_t i = 0; i < N; ++i)
        {
            if (i)
                oss << ", ";
            oss << Catch::Detail::stringify(static_cast<Elem>(v[i]));
        }
        oss << "}";
        return oss.str();
    }
};

} // namespace Catch
// ===================================================================
//                                 TESTS
// ===================================================================

constexpr size_t M = 1; // Default voices
constexpr size_t N = 1; // Default samples

TEST_CASE("constant values", "[Hoisting]")
{
    auto [row, col] = hoist_test(4, 5);
    CHECK(row == 4);
    CHECK(col == 5);

    auto [row2, col2] = hoist_test(100, 200);
    CHECK(row2 == 100);
    CHECK(col2 == 200);
}

// TEST_CASE("BlockView broadcasts correctly", "[BlockView]")
// {
//     float data[] = { 1.0f };
//     auto block   = makeBlockView(data, cv<1>, cv<1>);
//     CHECK(block(0, 0) == Approx(1.0f));
// }

// TEST_CASE("ScalarView works like a broadcasted literal", "[ScalarView]")
// {
//     ScalarView<float> scalar(5.0f);
//     CHECK(scalar(0, 0) == Approx(5.0f));
//     CHECK(scalar(999, 999) == Approx(5.0f));
// }

// TEST_CASE("ResampledView interpolates correctly", "[ResampledView]")
// {
//     std::array<float, 4> grid = { 0.0f, 1.0f, 2.0f, 3.0f }; // 2x2 grid
//     auto block                = makeBlockView(grid.data(), cv<2>, cv<2>);

//     constexpr auto input_size   = has_size::make(block.prop(props::rows).untagged(), block.prop(props::cols).untagged());
//     constexpr auto input_offset = has_offset::make(cv<0>, cv<0>);
//     const auto input_rect       = rect_t::make(input_size, input_offset);
//     const auto out_size         = has_size::make(cv<5>, cv<5>);
//     const auto fill_range       = property<props::fill_range>::make(cv<false>);
//     const auto view             = ResampledView{ block, out_size, input_rect, cv<true> };

//     // clang-format off
//     std::array expected = {
//         0.0f, 0.25f, 0.5f, 0.75f, 1.0f,
//         0.5f, 0.75f, 1.0f, 1.25f, 1.5f,
//         1.0f, 1.25f, 1.5f, 1.75f, 2.0f,
//         1.5f, 1.75f, 2.0f, 2.25f, 2.5f,
//         2.0f, 2.25f, 2.5f, 2.75f, 3.0f };
//     // clang-format on

//     size_t idx = 0;
//     for (size_t i = 0; i < view[props::size, props::rows]; ++i)
//     {
//         for (size_t j = 0; j < view[props::size, props::cols]; ++j, ++idx)
//         {
//             INFO("at (" << i << "," << j << ")");
//             CHECK(view(i, j) == Approx(expected[idx]));
//         }
//     }

//     ResampledView view2{ block, has_size::make(cv<4>, cv<4>), input_rect, cv<false> };
//     // clang-format off
//     std::array expected2 = {
//         0.0f, 0.25f, 0.5f, 0.75f,
//         0.5f, 0.75f, 1.0f, 1.25f,
//         1.0f, 1.25f, 1.5f, 1.75f,
//         1.5f, 1.75f, 2.0f, 2.25f };
//     // clang-format on
//     idx = 0;
//     for (size_t i = 0; i < view2[props::size, props::rows]; ++i)
//     {
//         for (size_t j = 0; j < view2[props::size, props::cols]; ++j, ++idx)
//         {
//             INFO("at (" << i << "," << j << ")");
//             CHECK(view2(i, j) == Approx(expected2[idx]));
//         }
//     }
// }

// TEST_CASE("Subview remaps correctly", "[Subview]")
// {
//     std::array<float, 9> grid = { 1, 2, 3, 4, 5, 6, 7, 8, 9 };
//     auto block                = makeBlockView(grid.data(), cv<3>, cv<3>);
//     // For now, let's test subview via direct construction with simple offset
//     auto sub = Subview{ block, has_size::make(cv<2>, cv<2>), has_offset::make(cv<1>, cv<1>) };
//     CHECK(sub(0, 0) == Approx(5));
//     CHECK(sub(1, 1) == Approx(9));
// }

// TEST_CASE("ExprView handles unary and binary ops", "[ExprView]")
// {
//     std::array<float, 4> a = { 1, 2, 3, 4 };
//     std::array<float, 4> b = { 10, 20, 30, 40 };
//     auto A                 = makeBlockView(a.data(), cv<2>, cv<2>);
//     auto B                 = makeBlockView(b.data(), cv<2>, cv<2>);
//     auto expr              = ExprView([](float x, float y) { return x + y; }, A, B);
//     CHECK(expr(0, 0) == Approx(11.0f));
//     CHECK(expr(1, 1) == Approx(44.0f));
// }

// TEST_CASE("Chained expressions evaluate correctly", "[ExprView][Chain]")
// {
//     std::array<float, 4> a = { 1, 2, 3, 4 };
//     std::array<float, 4> b = { 1, 1, 1, 1 };
//     auto A                 = makeBlockView(a.data(), cv<2>, cv<2>);
//     auto B                 = makeBlockView(b.data(), cv<2>, cv<2>);
//     auto add               = ExprView([](float x, float y) { return x + y; }, A, B);
//     auto square            = ExprView([](float x) { return x * x; }, add);
//     CHECK(square(0, 0) == Approx(4.0f));
//     CHECK(square(1, 1) == Approx(25.0f));
// }

// TEST_CASE("All basic kernels evaluate correctly", "[Kernels]")
// {
//     auto add    = 2.0_s + 3.0_s;
//     auto sub    = 5.0_s - 3.0_s;
//     auto mul    = 2.0_s * 3.0_s;
//     auto div    = 6.0_s / 3.0_s;
//     auto my_sin = kernels::sin(ScalarView{ 3.14159 / 2.0 });
//     CHECK(add(0, 0) == Approx(5.0f));
//     CHECK(sub(0, 0) == Approx(2.0f));
//     CHECK(mul(0, 0) == Approx(6.0f));
//     CHECK(div(0, 0) == Approx(2.0f));
//     CHECK(my_sin(0, 0) == Approx(1.0f).margin(0.01f));
// }

// TEST_CASE("Chained kernel expressions with subview evaluation", "[ExprView][Kernels][Subview]")
// {
//     std::array<float, 16> raw = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
//     auto A                    = makeBlockView(raw.data(), cv<4>, cv<4>);
//     auto sqrt_A               = kernels::sqrt(A);
//     auto mul_expr             = kernels::mul(sqrt_A, 2.0_s);
//     auto expr                 = kernels::add(mul_expr, 1.0_s);
//     auto sub                  = expr.subview(2, 2, 1, 1);
//     CHECK(sub(0, 0) == Approx(2.0f * std::sqrt(5.0f) + 1.0f).margin(0.01f));
//     CHECK(sub(1, 1) == Approx(2.0f * std::sqrt(10.0f) + 1.0f).margin(0.01f));
// }

// TEST_CASE("Tagged value assert with compile-time constants", "[Assert][CompileTime]")
// {
//     // These should all be evaluated at compile time using static_assert
//     constexpr auto val_5  = cv<5>;
//     constexpr auto val_10 = cv<10>;
//     constexpr auto val_42 = cv<42>;

//     // Test constant value comparisons - these return constant_value<bool>
//     tagged_value_assert(val_5 != val_10, "Constants should be different");
//     tagged_value_assert(val_5 < val_10, "5 should be less than 10");
//     tagged_value_assert(val_10 > val_5, "10 should be greater than 5");
//     tagged_value_assert(val_5 <= val_10, "5 should be less than or equal to 10");
//     tagged_value_assert(val_10 >= val_5, "10 should be greater than or equal to 5");

//     // Test constant value compared to literals
//     tagged_value_assert(val_42 != 50, "42 should not equal 50");
//     tagged_value_assert(val_42 > 30, "42 should be greater than 30");
//     tagged_value_assert(val_42 < 50, "42 should be less than 50");

//     // All these assertions pass - if they were false, compilation would fail
//     CHECK(true); // Just to make this a valid test case
// }

// TEST_CASE("Tagged value assert with runtime values", "[Assert][Runtime]")
// {
//     // These should be evaluated at runtime using regular assert
//     runtime_value<bool> runtime_true{ true };
//     runtime_value<int> runtime_5{ 5 };
//     runtime_value<int> runtime_10{ 10 };

//     // Test runtime value comparisons - these return runtime_value<bool>
//     tagged_value_assert(runtime_true, "Runtime true should pass");
//     tagged_value_assert(runtime_5 != runtime_10, "Runtime values should be different");
//     tagged_value_assert(runtime_5 < runtime_10, "5 should be less than 10 at runtime");
//     tagged_value_assert(runtime_10 > runtime_5, "10 should be greater than 5 at runtime");
//     tagged_value_assert(runtime_5 <= runtime_10, "5 should be less than or equal to 10 at runtime");
//     tagged_value_assert(runtime_10 >= runtime_5, "10 should be greater than or equal to 5 at runtime");

//     // Test with user input (simulated)
//     int user_input = 42;
//     runtime_value<int> user_val{ user_input };
//     tagged_value_assert(user_val > runtime_value<int>{ 0 }, "User input should be positive");
//     tagged_value_assert(user_val < runtime_value<int>{ 100 }, "User input should be reasonable");

//     // Test with plain bool values (compatibility)
//     bool dynamic_condition = (user_input > 20);
//     tagged_value_assert(dynamic_condition, "Dynamic condition should be true");

//     CHECK(true); // All runtime assertions passed
// }

// TEST_CASE("Tagged value assert mixed compile-time and runtime", "[Assert][Mixed]")
// {
//     // Mix of compile-time and runtime values
//     constexpr auto const_limit = cv<100>;
//     constexpr auto const_50    = cv<50>;
//     runtime_value<int> dynamic_value{ 50 };

//     // When constant is compared to runtime, result is runtime_value<bool>
//     tagged_value_assert(const_limit > dynamic_value, "Compile-time limit should be greater than runtime value");
//     tagged_value_assert(dynamic_value < const_limit, "Runtime value should be less than compile-time limit");
//     tagged_value_assert(dynamic_value != cv<42>, "Runtime value compared to constant (this becomes runtime assert)");

//     // Pure constant comparisons remain compile-time
//     tagged_value_assert(const_limit > const_50, "100 should be greater than 50 (compile-time)");
//     tagged_value_assert(const_50 < const_limit, "50 should be less than 100 (compile-time)");

//     // Test runtime vs runtime
//     runtime_value<int> another_runtime{ 75 };
//     tagged_value_assert(dynamic_value < another_runtime, "50 should be less than 75 (runtime)");
//     tagged_value_assert(another_runtime > dynamic_value, "75 should be greater than 50 (runtime)");

//     CHECK(true);
// }

// TEST_CASE("Unified comparison operators return correct types", "[Assert][Types]")
// {
//     constexpr auto const_5  = cv<5>;
//     constexpr auto const_10 = cv<10>;
//     runtime_value<int> runtime_5{ 5 };
//     runtime_value<int> runtime_10{ 10 };

//     // Constant vs Constant -> constant_value<bool> (compile-time)
//     auto const_vs_const = const_5 < const_10;
//     static_assert(is_constant_value<decltype(const_vs_const)>);
//     static_assert(const_vs_const.const_value == true);
//     tagged_value_assert(const_vs_const, "Constant comparison should work");

//     // Constant vs Runtime -> runtime_value<bool> (runtime)
//     auto const_vs_runtime = const_5 < runtime_10;
//     static_assert(is_runtime_value<decltype(const_vs_runtime)>);
//     tagged_value_assert(const_vs_runtime, "Constant vs runtime comparison should work");

//     // Runtime vs Runtime -> runtime_value<bool> (runtime)
//     auto runtime_vs_runtime = runtime_5 < runtime_10;
//     static_assert(is_runtime_value<decltype(runtime_vs_runtime)>);
//     tagged_value_assert(runtime_vs_runtime, "Runtime vs runtime comparison should work");

//     // Constant vs literal -> runtime_value<bool> (runtime, since literal is function parameter)
//     auto const_vs_literal = const_5 < 10;
//     static_assert(is_runtime_value<decltype(const_vs_literal)>);
//     tagged_value_assert(const_vs_literal, "Constant vs literal comparison should work");

//     CHECK(true);
// }

// TEST_CASE("apply_values with compile-time lambda template", "[ApplyValues][CompileTime]")
// {
//     constexpr auto const_5  = cv<5>;
//     constexpr auto const_10 = cv<10>;
//     constexpr auto const_3  = cv<3>;

//     // Define lambdas as constexpr for template use
//     constexpr auto add_lambda          = [](auto a, auto b) { return a + b; };
//     constexpr auto multiply_add_lambda = [](auto a, auto b, auto c) { return a * b + c; };
//     constexpr auto comparison_lambda   = [](auto a, auto b) { return a < b; };

//     // Test with all constant inputs - should return constant_value<T>!
//     auto add_result = apply_values<add_lambda>(const_5, const_10);
//     static_assert(is_constant_value<decltype(add_result)>);
//     static_assert(add_result.const_value == 15);
//     tagged_value_assert(add_result != cv<0>, "Add result should not be zero");

//     // Test ternary operation
//     auto multiply_add = apply_values<multiply_add_lambda>(const_5, const_10, const_3);
//     static_assert(is_constant_value<decltype(multiply_add)>);
//     static_assert(multiply_add.const_value == 53); // 5 * 10 + 3 = 53
//     tagged_value_assert(multiply_add == cv<53>, "Multiply-add should equal 53");

//     // Test boolean operation
//     auto comparison = apply_values<comparison_lambda>(const_5, const_10);
//     static_assert(is_constant_value<decltype(comparison)>);
//     static_assert(comparison.const_value == true);
//     tagged_value_assert(comparison, "5 should be less than 10");

//     CHECK(true);
// }

// TEST_CASE("apply_values with runtime inputs", "[ApplyValues][Runtime]")
// {
//     constexpr auto const_5 = cv<5>;
//     runtime_value<int> runtime_10{ 10 };
//     runtime_value<int> runtime_3{ 3 };

//     constexpr auto add_lambda          = [](auto a, auto b) { return a + b; };
//     constexpr auto multiply_add_lambda = [](auto a, auto b, auto c) { return a * b + c; };
//     constexpr auto comparison_lambda   = [](auto a, auto b) { return a < b; };

//     // Mixed constant and runtime - should return runtime_value
//     auto mixed_add = apply_values<add_lambda>(const_5, runtime_10);
//     static_assert(is_runtime_value<decltype(mixed_add)>);
//     tagged_value_assert(mixed_add == runtime_value<int>{ 15 }, "Mixed add should equal 15");

//     // All runtime values
//     auto runtime_multiply = apply_values<multiply_add_lambda>(runtime_value<int>{ 5 }, runtime_10, runtime_3);
//     static_assert(is_runtime_value<decltype(runtime_multiply)>);
//     tagged_value_assert(runtime_multiply == runtime_value<int>{ 53 }, "Runtime multiply-add should equal 53");

//     // Boolean operation with mixed types
//     auto runtime_comparison = apply_values<comparison_lambda>(const_5, runtime_10);
//     static_assert(is_runtime_value<decltype(runtime_comparison)>);
//     tagged_value_assert(runtime_comparison, "5 should be less than runtime 10");

//     CHECK(true);
// }

// TEST_CASE("apply_values with plain values", "[ApplyValues][PlainValues]")
// {
//     constexpr auto const_5 = cv<5>;
//     runtime_value<int> runtime_10{ 10 };
//     int plain_value = 7;

//     constexpr auto add3_lambda     = [](auto a, auto b, auto c) { return a + b + c; };
//     constexpr auto multiply_lambda = [](auto a, auto b) { return a * b; };
//     constexpr auto add_lambda      = [](auto a, auto b) { return a + b; };

//     // Mix of constant, runtime, and plain values
//     auto mixed_calc = apply_values<add3_lambda>(const_5, runtime_10, plain_value);
//     static_assert(is_runtime_value<decltype(mixed_calc)>);
//     tagged_value_assert(mixed_calc == runtime_value<int>{ 22 }, "Mixed calculation should equal 22");

//     // All plain values (should return runtime_value)
//     auto plain_calc = apply_values<multiply_lambda>(6, 7);
//     static_assert(is_runtime_value<decltype(plain_calc)>);
//     tagged_value_assert(plain_calc == runtime_value<int>{ 42 }, "Plain calculation should equal 42");

//     // Constants with plain values (should return runtime_value since plain values aren't constant_value)
//     auto const_with_plain = apply_values<add_lambda>(const_5, 15);
//     static_assert(is_runtime_value<decltype(const_with_plain)>);
//     tagged_value_assert(const_with_plain == runtime_value<int>{ 20 }, "Constant with plain should equal 20");

//     CHECK(true);
// }

// TEST_CASE("apply_values with complex operations", "[ApplyValues][Complex]")
// {
//     constexpr auto const_2 = cv<2>;
//     constexpr auto const_3 = cv<3>;
//     constexpr auto const_4 = cv<4>;
//     runtime_value<double> runtime_pi{ 3.14159 };

//     constexpr auto pythagorean_lambda = [](auto a, auto b) { return a * a + b * b; };
//     constexpr auto circle_area_lambda = [](auto pi, auto r) { return pi * r * r; };
//     constexpr auto conditional_lambda = [](auto a, auto b, auto c) { return (a > b) ? a : c; };

//     // Mathematical formulas - all constant (now returns constant_value!)
//     auto pythagorean = apply_values<pythagorean_lambda>(const_3, const_4);
//     static_assert(is_constant_value<decltype(pythagorean)>);
//     static_assert(pythagorean.const_value == 25);
//     tagged_value_assert(pythagorean == cv<25>, "Pythagorean should equal 25");

//     // Area calculation - mixed constant and runtime
//     auto circle_area = apply_values<circle_area_lambda>(runtime_pi, const_2);
//     static_assert(is_runtime_value<decltype(circle_area)>);
//     tagged_value_assert(circle_area > runtime_value<double>{ 12.0 }, "Circle area should be > 12");
//     tagged_value_assert(circle_area < runtime_value<double>{ 13.0 }, "Circle area should be < 13");

//     // Conditional logic - all constants (now returns constant_value!)
//     auto conditional = apply_values<conditional_lambda>(const_4, const_3, const_2);
//     static_assert(is_constant_value<decltype(conditional)>);
//     static_assert(conditional.const_value == 4);
//     tagged_value_assert(conditional == cv<4>, "Conditional should equal 4");

//     CHECK(true);
// }

// ===================================================================
//                         SIMD LOAD TESTS
// ===================================================================

// Custom Catch2 matcher for SIMD vector comparison
template <size_t N>
auto operator<<(std::ostream& str, simd_vector<float, N> const& value) -> std::ostream&
{
    str << value;
    return str;
};

template <typename T, size_t N>
class SimdEqualsMatcher : public Catch::Matchers::MatcherBase<simd_vector<T, N>>
{
public:
    explicit SimdEqualsMatcher(std::array<T, N> expected) : m_expected(expected) {}

    bool match(const simd_vector<T, N>& actual) const override
    {
        for (size_t i = 0; i < N; ++i)
        {
            if (actual[i] != m_expected[i])
            {
                return false;
            }
        }
        return true;
    }

    std::string describe() const override
    {
        std::ostringstream ss;
        ss << "equals SIMD vector [";
        for (size_t i = 0; i < N; ++i)
        {
            if (i > 0)
                ss << ", ";
            ss << m_expected[i];
        }
        ss << "]";
        return ss.str();
    }

private:
    std::array<T, N> m_expected;
};

// Helper function to create the matcher
auto SimdEquals(auto... expecteds) { return SimdEqualsMatcher(std::array{ expecteds... }); }

TEST_CASE("SIMD Load - Contiguous 1D loads", "[simd][load]")
{
    // Test data: aligned array
    alignas(64) std::array<float, 16> test_data = { 0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f };

    // Create block memory: 4x4 matrix, contiguous (stride=1)
    auto block = block_memory<float>::make(test_data.data(), cv<0>, cv<4>, cv<4>, cv<4>, cv<1>);

    SECTION("Load 4-element row vector")
    {
        auto result = block.load_simd<1, 4>(cv<0>, cv<0>);
        CHECK_THAT(result.raw(), SimdEquals(0.0f, 1.0f, 2.0f, 3.0f));
    }

    SECTION("Load 4-element column vector")
    {
        auto result = block.load_simd<4, 1>(cv<0>, cv<0>);
        CHECK_THAT(result.raw(), SimdEquals(std::array{ 0.0f, 4.0f, 8.0f, 12.0f }));
    }

    SECTION("Load with offset")
    {
        auto result = block.load_simd<2, 1>(cv<1>, cv<1>);
        CHECK_THAT(result.raw(), SimdEquals(5.0f, 9.0f));
    }
}

TEST_CASE("SIMD Load - Strided loads", "[simd][load][stride]")
{
    alignas(64) std::array<float, 64> test_data;
    std::iota(test_data.begin(), test_data.end(), 0.0f);

    SECTION("Row-major stride=2")
    {
        // Create memory view with stride=2
        auto block  = block_memory<float>::make(test_data.data(), cv<0>, cv<4>, cv<4>, cv<8>, cv<2>);
        auto result = block.load_simd<1, 4>(cv<0>, cv<0>);
        CHECK_THAT(result.raw(), SimdEquals(0.0f, 2.0f, 4.0f, 6.0f));
    }

    SECTION("Column-major stride=4")
    {
        auto block = block_memory<float>::make(test_data.data(), cv<0>, cv<4>, cv<4>, cv<4>, cv<1>);

        auto result = block.load_simd<4, 1>(cv<0>, cv<0>);
        CHECK_THAT(result.raw(), SimdEquals(0.0f, 4.0f, 8.0f, 12.0f));
    }
}

TEST_CASE("SIMD Load - Broadcast (stride=0)", "[simd][load][broadcast]")
{
    alignas(64) std::array<float, 16> test_data = { 42.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f };

    SECTION("1D broadcast (row stride=0)")
    {
        auto block = block_memory<float>::make(test_data.data(), cv<0>, cv<4>, cv<1>, cv<0>, cv<1>);

        auto result = block.load_simd<4, 1>(cv<0>, cv<0>);
        CHECK_THAT(result.raw(), SimdEquals(42.0f, 42.0f, 42.0f, 42.0f));
    }

    SECTION("1D broadcast (column stride=0)")
    {
        auto block = block_memory<float>::make(test_data.data(), cv<0>, cv<1>, cv<4>, cv<1>, cv<0>);

        auto result = block.load_simd<1, 4>(cv<0>, cv<0>);
        CHECK_THAT(result.raw(), SimdEquals(42.0f, 42.0f, 42.0f, 42.0f));
    }
}

TEST_CASE("SIMD Load - 2D blocks", "[simd][load][2d]")
{
    alignas(64) std::array<float, 16> test_data = { 0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f };

    auto block = block_memory<float>::make(test_data.data(), cv<0>, cv<4>, cv<4>, cv<4>, cv<1>);

    SECTION("2x2 block, row-major")
    {
        auto result = block.load_simd<2, 2>(cv<0>, cv<0>);
        CHECK_THAT(result.raw(), SimdEquals(0.0f, 1.0f, 4.0f, 5.0f)); // [0,0], [0,1], [1,0], [1,1]
    }

    SECTION("2x2 block with offset")
    {
        auto result = block.load_simd<2, 2>(cv<1>, cv<1>);
        CHECK_THAT(result.raw(), SimdEquals(5.0f, 6.0f, 9.0f, 10.0f)); // [1,1], [1,2], [2,1], [2,2]
    }

    // SECTION("3x2 block")
    // {
    //     auto r1 = block.load_simd<1, 3>(cv<0>, cv<0>);
    //     CHECK_THAT(r1, SimdEquals(0.0f, 1.0f, 2.0f)); // 2x3 block row-major

    //     auto r2 = block.load_simd<1, 3>(cv<1>, cv<0>);
    //     CHECK_THAT(r2, SimdEquals(4.0f, 5.0f, 6.0f)); // 2x3 block row-major

    //     auto result = block.load_simd<2, 3>(cv<0>, cv<0>);
    //     static_assert(std::is_same_v<decltype(result), simd_vector<float, 6>>);
    //     CHECK_THAT(result, SimdEquals(0.0f, 1.0f, 2.0f, 4.0f, 5.0f, 6.0f)); // 2x3 block row-major
    // }
}

TEST_CASE("SIMD Load - 2D broadcasting", "[simd][load][2d][broadcast]")
{
    alignas(64) std::array<float, 16> test_data = { 10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f, 70.0f, 80.0f, 90.0f, 100.0f, 110.0f, 120.0f, 130.0f, 140.0f, 150.0f, 160.0f };

    SECTION("Row broadcast (row_stride=0)")
    {
        auto block = block_memory<float>::make(test_data.data(), cv<0>, cv<2>, cv<3>, cv<0>, cv<1>);

        auto result = block.load_simd<2, 2>(cv<0>, cv<0>);

        // First row (10, 20) repeated for all rows
        CHECK_THAT(result.raw(), SimdEquals(10.0f, 20.0f, 10.0f, 20.0f)); // Row broadcast
    }

    SECTION("Column broadcast (col_stride=0)")
    {
        auto block = block_memory<float>::make(test_data.data(), cv<0>, cv<3>, cv<2>, cv<4>, cv<0>);

        auto result = block.load_simd<2, 2>(cv<0>, cv<0>);

        // First column (10, 50) repeated for all columns
        CHECK_THAT(result.raw(), SimdEquals(10.0f, 50.0f, 10.0f, 50.0f)); // Column broadcast
    }

    SECTION("Full broadcast (both strides=0)")
    {
        auto block = block_memory<float>::make(test_data.data(), cv<0>, cv<2>, cv<2>, cv<0>, cv<0>);

        auto result = block.load_simd<2, 2>(cv<0>, cv<0>);

        // Single value (10.0f) broadcast to entire 2x2 block
        CHECK_THAT(result.raw(), SimdEquals(10.0f, 10.0f, 10.0f, 10.0f)); // Full broadcast
    }
}

TEST_CASE("SIMD Load - Direction comparison", "[simd][load][direction]")
{
    alignas(64) std::array<float, 16> test_data = { 0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f };

    auto block = block_memory<float>::make(test_data.data(), cv<0>, cv<4>, cv<4>, cv<4>, cv<1>);

    SECTION("2x2 block")
    {
        auto row_major = block.load_simd<2, 2>(cv<0>, cv<0>);
        CHECK_THAT(row_major.raw(), SimdEquals(0.0f, 1.0f, 4.0f, 5.0f)); // [0,0], [0,1], [1,0], [1,1]
    }
}

// --------- Optional: demo usage entry point (if not used as a library) ---------
#ifdef DSP_FRAMEWORK_MAIN
int main(int argc, char** argv)
{
    // example direct usage or invoke Catch2 main to run above tests:
    return Catch::Session().run(argc, argv);
}
#endif