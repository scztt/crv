#include <basic_types.hpp>
#include <graph_processing.hpp>
#include <util/Macros.h>

THIRD_PARTY_INCLUDES_BEGIN
#include <catch2/catch_test_macros.hpp>
THIRD_PARTY_INCLUDES_END

#include <array>
#include <type_traits>

// Test mathematical operations with simple polynomial implementation
TEST_CASE("Polynomial Addition Tests", "[polynomials][addition]")
{
    SECTION("Same degree polynomials")
    {
        constexpr auto p = polynomial{ cv<axis::row>, 1.0, 2.0, 3.0 };
        constexpr auto q = polynomial{ cv<axis::row>, 3.0, 2.0, 1.0 };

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
}

TEST_CASE("Polynomial Multiplication Tests", "[polynomials][multiplication]")
{
    SECTION("Constant × Constant")
    {
        constexpr auto p      = polynomial{ cv<axis::row>, 5 };
        constexpr auto q      = polynomial{ cv<axis::row>, 3 };
        constexpr auto result = p * q;

        STATIC_REQUIRE(result.degree() == 0);
        STATIC_REQUIRE(result[0] == 15);
    }

    SECTION("Linear × Linear")
    {
        constexpr auto p      = polynomial{ cv<axis::row>, 2, 1 }; // 2 + x
        constexpr auto q      = polynomial{ cv<axis::row>, 1, 2 }; // 1 + 2x
        constexpr auto result = p * q;

        STATIC_REQUIRE(result.degree() == 2);
        STATIC_REQUIRE(result[0] == 2); // 2*1
        STATIC_REQUIRE(result[1] == 5); // 2*2 + 1*1
        STATIC_REQUIRE(result[2] == 2); // 1*2
    }
}

TEST_CASE("Mathematical Properties", "[polynomials][properties]")
{
    SECTION("Commutativity of multiplication")
    {
        constexpr auto p = polynomial{ cv<axis::row>, 2, 3, 1 };
        constexpr auto q = polynomial{ cv<axis::row>, 1, 1, 2 };

        constexpr auto pq = p * q;
        constexpr auto qp = q * p;

        STATIC_REQUIRE(pq.degree() == qp.degree());
        STATIC_REQUIRE(pq == qp);
    }

    SECTION("Additive identity")
    {
        constexpr auto p  = polynomial{ cv<axis::row>, 1, 2, 3 };
        constexpr auto p1 = polynomial{ cv<axis::row>, 4, 5, 6 };

        constexpr auto sum = p + p1;
        STATIC_REQUIRE(sum.degree() == p.degree());
        STATIC_REQUIRE(sum[0] == p[0] + p1[0]);
        STATIC_REQUIRE(sum[1] == p[1] + p1[1]);
        STATIC_REQUIRE(sum[2] == p[2] + p1[2]);
    }

    SECTION("Multiplicative identity")
    {
        constexpr auto p   = polynomial{ cv<axis::row>, 1, 2, 3 };
        constexpr auto one = polynomial{ cv<axis::row>, 2 };

        constexpr auto product = p * one;
        STATIC_REQUIRE(product.degree() == p.degree());
        STATIC_REQUIRE(product[0] == p[0] * 2);
        STATIC_REQUIRE(product[1] == p[1] * 2);
        STATIC_REQUIRE(product[2] == p[2] * 2);
    }

    SECTION("Iteration")
    {
        SECTION("by column")
        {
            constexpr auto pi = polynomial{ cv<axis::col>, 1, 2, 3 };

            STATIC_REQUIRE(pi(0, 0) == 1);
            STATIC_REQUIRE(pi(1, 0) == 1);
            STATIC_REQUIRE(pi(0, 1) == 6);
            STATIC_REQUIRE(pi(0, 10) == 321);

            const auto block = pi.load_simd<4, 1>(0, 0);
            const simd_block<int, 4, 1, axis::col> expected{ 1, 1, 1, 1 };
            INFO("block values: [" << block.at(0, 0) << ", " << block.at(1, 0) << ", " << block.at(2, 0) << ", "
                                   << block.at(3, 0) << ']');
            INFO("expected values: [" << expected.at(0, 0) << ", " << expected.at(1, 0) << ", " << expected.at(2, 0)
                                      << ", " << expected.at(3, 0) << ']');
            REQUIRE(block == expected);

            constexpr auto pd = polynomial{ cv<axis::col>, 1.0, 2.0, 3.0 };

            STATIC_REQUIRE(pd(0.0, 0.0) == 1.0);
            STATIC_REQUIRE(pd(1.0, 0.0) == 1.0);
            STATIC_REQUIRE(pd(0, 0.5) == 2.75);
            STATIC_REQUIRE(pd(0, 3.5) == 44.75);
        }

        SECTION("by row")
        {
            constexpr auto p = polynomial{ cv<axis::row>, 1, 2, 3 };

            STATIC_REQUIRE(p(0, 0) == 1);
            STATIC_REQUIRE(p(0, 1) == 1);
            STATIC_REQUIRE(p(1, 0) == 6);
            STATIC_REQUIRE(p(10, 0) == 321);

            constexpr auto pd = polynomial{ cv<axis::row>, 1.0, 2.0, 3.0 };

            STATIC_REQUIRE(pd(0.0, 0.0) == 1.0);
            STATIC_REQUIRE(pd(0.0, 1.0) == 1.0);
            STATIC_REQUIRE(pd(0.5, 0.0) == 2.75);
            STATIC_REQUIRE(pd(3.5, 0) == 44.75);
        }
    }
}
