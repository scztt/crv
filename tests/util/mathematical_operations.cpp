#include <crv/basic_types.hpp>
#include <crv/graph/graph_processing.hpp>
#include <crv/polynomial.hpp>
#include <crv/simd/all.hpp>
#include <crv/util/Macros.h>
#include <crv/utility.hpp>

THIRD_PARTY_INCLUDES_BEGIN
#include <catch2/catch_test_macros.hpp>
THIRD_PARTY_INCLUDES_END

#include <array>
#include <type_traits>

using namespace crv;

// // Test mathematical operations with simple polynomial implementation
// TEST_CASE("Polynomial Addition Tests", "[polynomials][addition]")
// {
//     SECTION("Same degree polynomials")
//     {
//         constexpr auto p = polynomial{ cv<axis::row>, 1.0, 2.0, 3.0 };
//         constexpr auto q = polynomial{ cv<axis::row>, 3.0, 2.0, 1.0 };

//         constexpr auto sum = p + q;
//         STATIC_CHECK(sum.degree() == 2);
//         STATIC_CHECK(sum[0] == 4);
//         STATIC_CHECK(sum[1] == 4);
//         STATIC_CHECK(sum[2] == 4);

//         constexpr auto diff = p - q;
//         STATIC_CHECK(diff.degree() == 2);
//         STATIC_CHECK(diff[0] == -2);
//         STATIC_CHECK(diff[1] == 0);
//         STATIC_CHECK(diff[2] == 2);
//     }
// }

// TEST_CASE("Polynomial Multiplication Tests", "[polynomials][multiplication]")
// {
//     SECTION("Constant × Constant")
//     {
//         constexpr auto p      = polynomial{ cv<axis::row>, 5 };
//         constexpr auto q      = polynomial{ cv<axis::row>, 3 };
//         constexpr auto result = p * q;

//         STATIC_CHECK(result.degree() == 0);
//         STATIC_CHECK(result[0] == 15);
//     }

//     SECTION("Linear × Linear")
//     {
//         constexpr auto p      = polynomial{ cv<axis::row>, 2, 1 }; // 2 + x
//         constexpr auto q      = polynomial{ cv<axis::row>, 1, 2 }; // 1 + 2x
//         constexpr auto result = p * q;

//         STATIC_CHECK(result.degree() == 2);
//         STATIC_CHECK(result[0] == 2); // 2*1
//         STATIC_CHECK(result[1] == 5); // 2*2 + 1*1
//         STATIC_CHECK(result[2] == 2); // 1*2
//     }
// }

// TEST_CASE("Mathematical Properties", "[polynomials][properties]")
// {
//     SECTION("Commutativity of multiplication")
//     {
//         constexpr auto p = polynomial{ cv<axis::row>, 2, 3, 1 };
//         constexpr auto q = polynomial{ cv<axis::row>, 1, 1, 2 };

//         constexpr auto pq = p * q;
//         constexpr auto qp = q * p;

//         STATIC_CHECK(pq.degree() == qp.degree());
//         STATIC_CHECK(pq == qp);
//     }

//     SECTION("Additive identity")
//     {
//         constexpr auto p  = polynomial{ cv<axis::row>, 1, 2, 3 };
//         constexpr auto p1 = polynomial{ cv<axis::row>, 4, 5, 6 };

//         constexpr auto sum = p + p1;
//         STATIC_CHECK(sum.degree() == p.degree());
//         STATIC_CHECK(sum[0] == p[0] + p1[0]);
//         STATIC_CHECK(sum[1] == p[1] + p1[1]);
//         STATIC_CHECK(sum[2] == p[2] + p1[2]);
//     }

//     SECTION("Multiplicative identity")
//     {
//         constexpr auto p   = polynomial{ cv<axis::row>, 1, 2, 3 };
//         constexpr auto one = polynomial{ cv<axis::row>, 2 };

//         constexpr auto product = p * one;
//         STATIC_CHECK(product.degree() == p.degree());
//         STATIC_CHECK(product[0] == p[0] * 2);
//         STATIC_CHECK(product[1] == p[1] * 2);
//         STATIC_CHECK(product[2] == p[2] * 2);
//     }

//     SECTION("Iteration")
//     {
//         SECTION("by column")
//         {
//             constexpr auto pi = polynomial{ cv<axis::col>, 1, 2, 3 };

//             STATIC_CHECK(pi(0, 0) == 1);
//             STATIC_CHECK(pi(1, 0) == 1);
//             STATIC_CHECK(pi(0, 1) == 6);
//             STATIC_CHECK(pi(0, 10) == 321);

//             const auto block = pi.load_simd<4, 1>(0, 0);
//             const simd::block<int, 4, 1, axis::col> expected{ { 1 }, { 1 }, { 1 }, { 1 } };
//             INFO("block values: [" << block.at(0, 0) << ", " << block.at(1, 0) << ", " << block.at(2, 0) << ", " << block.at(3, 0) <<
//             ']'); INFO("expected values: [" << expected.at(0, 0) << ", " << expected.at(1, 0) << ", " << expected.at(2, 0) << ", " <<
//             expected.at(3, 0) << ']'); CHECK(block == expected);

//             constexpr auto pd = polynomial{ cv<axis::col>, 1.0, 2.0, 3.0 };

//             STATIC_CHECK(pd(0.0, 0.0) == 1.0);
//             STATIC_CHECK(pd(1.0, 0.0) == 1.0);
//             STATIC_CHECK(pd(0, 0.5) == 2.75);
//             STATIC_CHECK(pd(0, 3.5) == 44.75);
//         }

//         SECTION("by row")
//         {
//             constexpr auto p = polynomial{ cv<axis::row>, 1, 2, 3 };

//             STATIC_CHECK(p(0, 0) == 1);
//             STATIC_CHECK(p(0, 1) == 1);
//             STATIC_CHECK(p(1, 0) == 6);
//             STATIC_CHECK(p(10, 0) == 321);

//             constexpr auto pd = polynomial{ cv<axis::row>, 1.0, 2.0, 3.0 };

//             STATIC_CHECK(pd(0.0, 0.0) == 1.0);
//             STATIC_CHECK(pd(0.0, 1.0) == 1.0);
//             STATIC_CHECK(pd(0.5, 0.0) == 2.75);
//             STATIC_CHECK(pd(3.5, 0) == 44.75);
//         }
//     }
// }
