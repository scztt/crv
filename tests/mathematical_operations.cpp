#include "basic_types.hpp"
#include <catch2/catch_test_macros.hpp>

// Test polynomials using compile-time assertions only
// This file tests the polynomial algebra system

TEST_CASE("Polynomial Multiplication Comprehensive Tests", "[polynomials][multiplication]")
{
    SECTION("All degree combinations (0 through 3)")
    {
        // Degree 0 x Degree 0
        constexpr auto p0 = polynomial{5};
        constexpr auto q0 = polynomial{3};
        constexpr auto r00 = p0 * q0;
        STATIC_REQUIRE(r00.degree() == 0);
        STATIC_REQUIRE(r00[0] == 15);

        // Degree 0 x Degree 1
        constexpr auto p1 = polynomial{2, 1};
        constexpr auto r01 = p0 * p1;
        STATIC_REQUIRE(r01.degree() == 1);
        STATIC_REQUIRE(r01[0] == 10);
        STATIC_REQUIRE(r01[1] == 5);

        // Degree 1 x Degree 1
        constexpr auto q1 = polynomial{1, 2};
        constexpr auto r11 = p1 * q1;
        STATIC_REQUIRE(r11.degree() == 2);
        STATIC_REQUIRE(r11[0] == 2);  // 2*1
        STATIC_REQUIRE(r11[1] == 5);  // 2*2 + 1*1
        STATIC_REQUIRE(r11[2] == 2);  // 1*2

        // Degree 1 x Degree 2
        constexpr auto p2 = polynomial{1, 1, 1};
        constexpr auto r12 = p1 * p2;
        STATIC_REQUIRE(r12.degree() == 3);
        STATIC_REQUIRE(r12[0] == 2);  // 2*1
        STATIC_REQUIRE(r12[1] == 3);  // 2*1 + 1*1
        STATIC_REQUIRE(r12[2] == 3);  // 2*1 + 1*1
        STATIC_REQUIRE(r12[3] == 1);  // 1*1

        // Degree 2 x Degree 2
        constexpr auto q2 = polynomial{1, 0, 1};
        constexpr auto r22 = p2 * q2;
        STATIC_REQUIRE(r22.degree() == 4);
        STATIC_REQUIRE(r22[0] == 1);  // 1*1
        STATIC_REQUIRE(r22[1] == 1);  // 1*0 + 1*1
        STATIC_REQUIRE(r22[2] == 2);  // 1*1 + 1*0 + 1*1
        STATIC_REQUIRE(r22[3] == 1);  // 1*1 + 1*0
        STATIC_REQUIRE(r22[4] == 1);  // 1*1

        // Degree 2 x Degree 3
        constexpr auto p3 = polynomial{1, 1, 1, 1};
        constexpr auto r23 = p2 * p3;
        STATIC_REQUIRE(r23.degree() == 5);

        // Degree 3 x Degree 3
        constexpr auto q3 = polynomial{1, 0, 0, 1};
        constexpr auto r33 = p3 * q3;
        STATIC_REQUIRE(r33.degree() == 6);
    }
}

TEST_CASE("Polynomial Addition and Subtraction", "[polynomials][addition][subtraction]")
{
    SECTION("Same degree polynomials")
    {
        constexpr auto p = polynomial{1, 2, 3};
        constexpr auto q = polynomial{3, 2, 1};
        
        constexpr auto sum = p + q;
        STATIC_REQUIRE(sum.degree() == 2);
        STATIC_REQUIRE(sum[0] == 4);
        STATIC_REQUIRE(sum[1] == 4);
        STATIC_REQUIRE(sum[2] == 4);
        
        constexpr auto diff = p - q;
        STATIC_REQUIRE(diff.degree() == 2);
        STATIC_REQUIRE(diff[0] == -2);
        STATIC_REQUIRE(diff[1] == 0);
        STATIC_REQUIRE(diff[2] == 2);
    }

    SECTION("Different degree polynomials")
    {
        constexpr auto p = polynomial{1, 2};
        constexpr auto q = polynomial{3, 2, 1};
        
        constexpr auto sum = p + q;
        STATIC_REQUIRE(sum.degree() == 2);
        STATIC_REQUIRE(sum[0] == 4);
        STATIC_REQUIRE(sum[1] == 4);
        STATIC_REQUIRE(sum[2] == 1);
    }
}

TEST_CASE("Mathematical Properties", "[polynomials][properties]")
{
    SECTION("Associativity of multiplication")
    {
        constexpr auto p = polynomial{1, 1};
        constexpr auto q = polynomial{1, 2};
        constexpr auto r = polynomial{1, 1, 1};
        
        constexpr auto left = (p * q) * r;
        constexpr auto right = p * (q * r);
        
        STATIC_REQUIRE(left.degree() == right.degree());
        STATIC_REQUIRE(left[0] == right[0]);
        STATIC_REQUIRE(left[1] == right[1]);
        STATIC_REQUIRE(left[2] == right[2]);
        STATIC_REQUIRE(left[3] == right[3]);
    }

    SECTION("Commutativity of multiplication")
    {
        constexpr auto p = polynomial{2, 3, 1};
        constexpr auto q = polynomial{1, 1, 2};
        
        constexpr auto pq = p * q;
        constexpr auto qp = q * p;
        
        STATIC_REQUIRE(pq.degree() == qp.degree());
        for (size_t i = 0; i <= pq.degree(); ++i) {
            STATIC_REQUIRE(pq[i] == qp[i]);
        }
    }

    SECTION("Distributivity")
    {
        constexpr auto p = polynomial{1, 1};
        constexpr auto q = polynomial{1, 2};
        constexpr auto r = polynomial{2, 1};
        
        constexpr auto left = p * (q + r);
        constexpr auto right = (p * q) + (p * r);
        
        STATIC_REQUIRE(left.degree() == right.degree());
        for (size_t i = 0; i <= left.degree(); ++i) {
            STATIC_REQUIRE(left[i] == right[i]);
        }
    }

    SECTION("Additive identity")
    {
        constexpr auto p = polynomial{1, 2, 3};
        constexpr auto zero = polynomial<int, 3>{};
        
        constexpr auto sum = p + zero;
        STATIC_REQUIRE(sum.degree() == p.degree());
        for (size_t i = 0; i <= p.degree(); ++i) {
            STATIC_REQUIRE(sum[i] == p[i]);
        }
    }

    SECTION("Multiplicative identity")
    {
        constexpr auto p = polynomial{1, 2, 3};
        constexpr auto one = polynomial{1};
        
        constexpr auto product = p * one;
        STATIC_REQUIRE(product.degree() == p.degree());
        for (size_t i = 0; i <= p.degree(); ++i) {
            STATIC_REQUIRE(product[i] == p[i]);
        }
    }
}

TEST_CASE("Edge Cases", "[polynomials][edge_cases]")
{
    SECTION("Zero polynomial")
    {
        constexpr auto zero = polynomial<int, 3>{};
        constexpr auto p = polynomial{1, 2, 3};
        
        constexpr auto product = zero * p;
        STATIC_REQUIRE(product.degree() == 0);
        STATIC_REQUIRE(product[0] == 0);
    }

    SECTION("Unit polynomial")
    {
        constexpr auto unit = polynomial{1};
        constexpr auto p = polynomial{5, 3, 2};
        
        constexpr auto product = unit * p;
        STATIC_REQUIRE(product.degree() == p.degree());
        for (size_t i = 0; i <= p.degree(); ++i) {
            STATIC_REQUIRE(product[i] == p[i]);
        }
    }

    SECTION("Negative coefficients")
    {
        constexpr auto p = polynomial{-1, 2, -3};
        constexpr auto q = polynomial{1, -1};
        
        constexpr auto product = p * q;
        STATIC_REQUIRE(product.degree() == 3);
        STATIC_REQUIRE(product[0] == -1);  // -1*1
        STATIC_REQUIRE(product[1] == 3);   // -1*(-1) + 2*1
        STATIC_REQUIRE(product[2] == -5);  // 2*(-1) + (-3)*1
        STATIC_REQUIRE(product[3] == 3);   // (-3)*(-1)
    }

    SECTION("Large degree polynomials")
    {
        constexpr auto p = polynomial{1, 0, 0, 0, 0, 1};  // x^5 + 1
        constexpr auto q = polynomial{1, 0, 1};            // x^2 + 1
        
        constexpr auto product = p * q;
        STATIC_REQUIRE(product.degree() == 7);
        STATIC_REQUIRE(product[0] == 1);   // 1*1
        STATIC_REQUIRE(product[1] == 0);   // 1*0
        STATIC_REQUIRE(product[2] == 1);   // 1*1
        STATIC_REQUIRE(product[3] == 0);   // 0
        STATIC_REQUIRE(product[4] == 0);   // 0
        STATIC_REQUIRE(product[5] == 1);   // 1*1
        STATIC_REQUIRE(product[6] == 0);   // 1*0
        STATIC_REQUIRE(product[7] == 1);   // 1*1
    }
}

TEST_CASE("Advanced Mathematical Operations", "[polynomials][advanced]")
{
    SECTION("Polynomial evaluation at specific points")
    {
        constexpr auto p = polynomial{1, 2, 3}; // 3x^2 + 2x + 1
        
        // Test would require evaluate() method
        // constexpr auto val_0 = p.evaluate(0);
        // STATIC_REQUIRE(val_0 == 1);
        
        // constexpr auto val_1 = p.evaluate(1);
        // STATIC_REQUIRE(val_1 == 6);  // 3 + 2 + 1
    }

    SECTION("Polynomial composition")
    {
        constexpr auto p = polynomial{1, 1};     // x + 1
        constexpr auto q = polynomial{0, 2};     // 2x
        
        // Test would require compose() method
        // constexpr auto comp = p.compose(q);  // p(q(x)) = 2x + 1
        // STATIC_REQUIRE(comp.degree() == 1);
        // STATIC_REQUIRE(comp[0] == 1);
        // STATIC_REQUIRE(comp[1] == 2);
    }

    SECTION("Polynomial derivative")
    {
        constexpr auto p = polynomial{1, 2, 3, 4}; // 4x^3 + 3x^2 + 2x + 1
        
        // Test would require derivative() method
        // constexpr auto dp = p.derivative();  // 12x^2 + 6x + 2
        // STATIC_REQUIRE(dp.degree() == 2);
        // STATIC_REQUIRE(dp[0] == 2);
        // STATIC_REQUIRE(dp[1] == 6);
        // STATIC_REQUIRE(dp[2] == 12);
    }
}

TEST_CASE("Polynomial String Representation", "[polynomials][display]")
{
    SECTION("Simple polynomial formatting")
    {
        // This would test a to_string() or operator<< method
        // constexpr auto p = polynomial{1, 2, 3};
        // REQUIRE(p.to_string() == "3x^2 + 2x + 1");
    }
}