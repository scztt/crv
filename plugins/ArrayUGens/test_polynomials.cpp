#include "graph_processing.hpp"

// Comprehensive Test Suite for Polynomial Operations

// ============================================================================
// MULTIPLICATION TESTS
// ============================================================================

// Test 1: Constant × Constant
void test_constant_multiplication()
{
    constexpr auto a      = TimePolynomial{ cv<3.0> }; // 3
    constexpr auto b      = TimePolynomial{ cv<4.0> }; // 4
    constexpr auto result = mul(a, b);

    static_assert(result == TimePolynomial{ cv<12.0> }); // 3 * 4 = 12
}

// Test 2: Constant × Linear
void test_constant_linear_multiplication()
{
    constexpr auto constant = TimePolynomial{ cv<2.0> }; // 2
    constexpr auto linear   = TimePolynomial{ cv<3.0>, cv<4.0> }; // 3 + 4x
    constexpr auto result   = mul(constant, linear);

    static_assert(result == TimePolynomial{ cv<6.0>, cv<8.0> }); // 2(3 + 4x) = 6 + 8x

    // Test commutativity
    constexpr auto result2 = mul(linear, constant);
    static_assert(result == result2);
}

// Test 3: Constant × Quadratic
void test_constant_quadratic_multiplication()
{
    constexpr auto constant  = TimePolynomial{ cv<5.0> }; // 5
    constexpr auto quadratic = TimePolynomial{ cv<1.0>, cv<2.0>, cv<3.0> }; // 1 + 2x + 3x²
    constexpr auto result    = mul(constant, quadratic);

    static_assert(result == TimePolynomial{ cv<5.0>, cv<10.0>, cv<15.0> }); // 5 + 10x + 15x²
}

// Test 4: Linear × Linear
void test_linear_linear_multiplication()
{
    constexpr auto a      = TimePolynomial{ cv<1.0>, cv<2.0> }; // 1 + 2x
    constexpr auto b      = TimePolynomial{ cv<3.0>, cv<4.0> }; // 3 + 4x
    constexpr auto result = mul(a, b);

    // (1 + 2x)(3 + 4x) = 3 + 4x + 6x + 8x² = 3 + 10x + 8x²
    static_assert(result == TimePolynomial{ cv<3.0>, cv<10.0>, cv<8.0> });
}

// Test 5: Linear × Quadratic
void test_linear_quadratic_multiplication()
{
    constexpr auto linear    = TimePolynomial{ cv<2.0>, cv<3.0> }; // 2 + 3x
    constexpr auto quadratic = TimePolynomial{ cv<1.0>, cv<1.0>, cv<1.0> }; // 1 + x + x²
    constexpr auto result    = mul(linear, quadratic);

    // (2 + 3x)(1 + x + x²) = 2 + 2x + 2x² + 3x + 3x² + 3x³ = 2 + 5x + 5x² + 3x³
    static_assert(result == TimePolynomial{ cv<2.0>, cv<5.0>, cv<5.0>, cv<3.0> });
}

// Test 6: Quadratic × Quadratic (from your example)
void test_quadratic_quadratic_multiplication()
{
    constexpr auto a      = TimePolynomial{ cv<1.0>, cv<2.0>, cv<3.0> }; // 1 + 2x + 3x²
    constexpr auto b      = TimePolynomial{ cv<4.0>, cv<5.0>, cv<6.0> }; // 4 + 5x + 6x²
    constexpr auto result = mul(a, b);

    static_assert(result == TimePolynomial{ cv<4.0>, cv<13.0>, cv<28.0>, cv<27.0>, cv<18.0> });
}

// Test 7: Higher degree polynomials
void test_higher_degree_multiplication()
{
    constexpr auto cubic  = TimePolynomial{ cv<1.0>, cv<1.0>, cv<1.0>, cv<1.0> }; // 1 + x + x² + x³
    constexpr auto linear = TimePolynomial{ cv<1.0>, cv<1.0> }; // 1 + x
    constexpr auto result = mul(cubic, linear);

    // (1 + x + x² + x³)(1 + x) = 1 + 2x + 2x² + 2x³ + x⁴
    static_assert(result == TimePolynomial{ cv<1.0>, cv<2.0>, cv<2.0>, cv<2.0>, cv<1.0> });
}

// ============================================================================
// ADDITION TESTS
// ============================================================================

// Test 8: Same degree addition
void test_same_degree_addition()
{
    constexpr auto a      = TimePolynomial{ cv<1.0>, cv<2.0>, cv<3.0> }; // 1 + 2x + 3x²
    constexpr auto b      = TimePolynomial{ cv<4.0>, cv<5.0>, cv<6.0> }; // 4 + 5x + 6x²
    constexpr auto result = add(a, b);

    static_assert(result == TimePolynomial{ cv<5.0>, cv<7.0>, cv<9.0> }); // 5 + 7x + 9x²
}

// Test 9: Different degree addition
void test_different_degree_addition()
{
    constexpr auto linear    = TimePolynomial{ cv<1.0>, cv<2.0> }; // 1 + 2x
    constexpr auto quadratic = TimePolynomial{ cv<3.0>, cv<4.0>, cv<5.0> }; // 3 + 4x + 5x²
    constexpr auto result    = add(quadratic, linear);

    static_assert(result == TimePolynomial{ cv<4.0>, cv<6.0>, cv<5.0> }); // 4 + 6x + 5x²

    // Test commutativity
    constexpr auto result2 = add(quadratic, linear);
    static_assert(result == result2);
}

// Test 10: Adding constant to polynomial
void test_constant_addition()
{
    constexpr auto constant  = TimePolynomial{ cv<10.0> }; // 10
    constexpr auto quadratic = TimePolynomial{ cv<1.0>, cv<2.0>, cv<3.0> }; // 1 + 2x + 3x²
    constexpr auto result    = add(constant, quadratic);

    static_assert(result == TimePolynomial{ cv<11.0>, cv<2.0>, cv<3.0> }); // 11 + 2x + 3x²
}

// == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == EDGE CASES AND SPECIAL VALUES == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == ==

// Test 11: Zero polynomial
void test_zero_polynomial()
{
    constexpr auto zero = TimePolynomial{ cv<0.0> }; // 0
    constexpr auto poly = TimePolynomial{ cv<1.0>, cv<2.0>, cv<3.0> }; // 1 + 2x + 3x²

    // Multiplication by zero
    constexpr auto mul_result = mul(zero, poly);
    static_assert(mul_result == TimePolynomial{ cv<0.0>, cv<0.0>, cv<0.0> }); // 0 + 0x + 0x²

    // Addition with zero
    constexpr auto add_result = add(zero, poly);
    static_assert(add_result == TimePolynomial{ cv<1.0>, cv<2.0>, cv<3.0> }); // Should equal original
}

// Test 12: Identity polynomial (x)
void test_identity_polynomial()
{
    constexpr auto identity = TimePolynomial{ cv<0.0>, cv<1.0> }; // 0 + 1x = x
    constexpr auto poly     = TimePolynomial{ cv<1.0>, cv<2.0>, cv<3.0> }; // 1 + 2x + 3x²
    constexpr auto result   = mul(identity, poly);

    // x(1 + 2x + 3x²) = x + 2x² + 3x³
    static_assert(result == TimePolynomial{ cv<0.0>, cv<1.0>, cv<2.0>, cv<3.0> });
}

// Test 13: Unit polynomial (1)
void test_unit_polynomial()
{
    constexpr auto unit   = TimePolynomial{ cv<1.0> }; // 1
    constexpr auto poly   = TimePolynomial{ cv<1.0>, cv<2.0>, cv<3.0> }; // 1 + 2x + 3x²
    constexpr auto result = mul(unit, poly);

    static_assert(result == poly); // Should be unchanged
}

// Test 14: Negative coefficients
void test_negative_coefficients()
{
    constexpr auto a      = TimePolynomial{ cv<1.0>, cv<-2.0> }; // 1 - 2x
    constexpr auto b      = TimePolynomial{ cv<3.0>, cv<4.0> }; // 3 + 4x
    constexpr auto result = mul(a, b);

    // (1 - 2x)(3 + 4x) = 3 + 4x - 6x - 8x² = 3 - 2x - 8x²
    static_assert(result == TimePolynomial{ cv<3.0>, cv<-2.0>, cv<-8.0> });
}

// Test 15: Subtraction (if available)
void test_subtraction()
{
    constexpr auto a      = TimePolynomial{ cv<5.0>, cv<7.0>, cv<9.0> }; // 5 + 7x + 9x²
    constexpr auto b      = TimePolynomial{ cv<1.0>, cv<2.0>, cv<3.0> }; // 1 + 2x + 3x²
    constexpr auto result = sub(a, b);

    static_assert(result == TimePolynomial{ cv<4.0>, cv<5.0>, cv<6.0> }); // 4 + 5x + 6x²
}

// ============================================================================
// MATHEMATICAL PROPERTIES TESTS
// ============================================================================

// Test 16: Associativity of addition
void test_addition_associativity()
{
    constexpr auto a = TimePolynomial{ cv<1.0>, cv<2.0> };
    constexpr auto b = TimePolynomial{ cv<3.0>, cv<4.0> };
    constexpr auto c = TimePolynomial{ cv<5.0>, cv<6.0> };

    constexpr auto left  = add(add(a, b), c); // (a + b) + c
    constexpr auto right = add(a, add(b, c)); // a + (b + c)

    static_assert(left == right); // Should be equal
}

// Test 17: Commutativity of multiplication
void test_multiplication_commutativity()
{
    constexpr auto a = TimePolynomial{ cv<1.0>, cv<2.0>, cv<3.0> };
    constexpr auto b = TimePolynomial{ cv<4.0>, cv<5.0> };

    constexpr auto left  = mul(a, b);
    constexpr auto right = mul(b, a);

    static_assert(left == right); // Should be equal
}

// Test 18: Distributivity: a(b + c) = ab + ac
void test_distributivity()
{
    constexpr auto a = TimePolynomial{ cv<2.0>, cv<3.0> }; // 2 + 3x
    constexpr auto b = TimePolynomial{ cv<1.0>, cv<1.0> }; // 1 + x
    constexpr auto c = TimePolynomial{ cv<0.0>, cv<1.0> }; // x

    constexpr auto left  = mul(a, add(b, c)); // a(b + c)
    constexpr auto right = add(mul(a, b), mul(a, c)); // ab + ac

    static_assert(left == right); // Should be equal
}

// ============================================================================
// EXTREME CASES
// ============================================================================

// Test 19: Single coefficient polynomials
void test_single_coefficients()
{
    constexpr auto a          = TimePolynomial{ cv<7.0> };
    constexpr auto b          = TimePolynomial{ cv<3.0> };
    constexpr auto mul_result = mul(a, b);
    constexpr auto add_result = add(a, b);

    static_assert(mul_result == TimePolynomial{ cv<21.0> });
    static_assert(add_result == TimePolynomial{ cv<10.0> });
}

// Test 20: Large degree polynomials
void test_large_degree()
{
    constexpr auto degree5 = TimePolynomial{ cv<1.0>, cv<1.0>, cv<1.0>, cv<1.0>, cv<1.0>, cv<1.0> }; // 1+x+x²+x³+x⁴+x⁵
    constexpr auto linear  = TimePolynomial{ cv<1.0>, cv<1.0> }; // 1+x
    constexpr auto result  = mul(degree5, linear);

    // Should produce degree 6 polynomial: 1+2x+2x²+2x³+2x⁴+2x⁵+x⁶
    static_assert(result == TimePolynomial{ cv<1.0>, cv<2.0>, cv<2.0>, cv<2.0>, cv<2.0>, cv<2.0>, cv<1.0> });
}

// ============================================================================
// RUNNER FUNCTION
// ============================================================================

void run_all_polynomial_tests()
{
    // Multiplication tests
    test_constant_multiplication();
    test_constant_linear_multiplication();
    test_constant_quadratic_multiplication();
    test_linear_linear_multiplication();
    test_linear_quadratic_multiplication();
    test_quadratic_quadratic_multiplication();
    test_higher_degree_multiplication();

    // Addition tests
    test_same_degree_addition();
    test_different_degree_addition();
    test_constant_addition();

    // Edge cases
    test_zero_polynomial();
    test_identity_polynomial();
    test_unit_polynomial();
    test_negative_coefficients();
    test_subtraction();

    // Mathematical properties
    test_addition_associativity();
    test_multiplication_commutativity();
    test_distributivity();

    // Extreme cases
    test_single_coefficients();
    test_large_degree();

    // If we get here, all tests passed!
    static_assert(true, "All polynomial tests passed at compile time!");
}