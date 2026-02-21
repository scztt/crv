#include <crv/simd/all.hpp>
#include <crv/util/Macros.h>

THIRD_PARTY_INCLUDES_BEGIN
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
THIRD_PARTY_INCLUDES_END

using namespace Catch::Matchers;
using namespace crv;

namespace
{
// Custom matcher for SIMD blocks
template <typename T, size_t Rows, size_t Cols, axis Layout>
struct SIMDBlockMatcher : Catch::Matchers::MatcherBase<simd::block<T, Rows, Cols, Layout>>
{
    simd::block<T, Rows, Cols, Layout> expected;
    T tolerance;

    SIMDBlockMatcher(const simd::block<T, Rows, Cols, Layout>& exp, T tol = T(1e-6))
        : expected(exp),
          tolerance(tol)
    {
    }

    bool match(const simd::block<T, Rows, Cols, Layout>& actual) const override
    {
        for (size_t r = 0; r < Rows; ++r)
        {
            for (size_t c = 0; c < Cols; ++c)
            {
                auto actual_v   = actual[r, c];
                auto expected_v = expected[r, c];
                auto diff       = std::abs(actual_v - expected_v);
                if (diff > tolerance)
                {
                    return false;
                }
            }
        }
        return true;
    }

    std::string describe() const override
    {
        return "approximately equals the expected SIMD block";
    }
};

template <typename T, size_t Rows, size_t Cols, axis Layout>
auto ApproximatelyEquals(const simd::block<T, Rows, Cols, Layout>& expected, T tolerance = T(1e-6))
{
    return SIMDBlockMatcher<T, Rows, Cols, Layout>(expected, tolerance);
}
} // namespace

///////////////////////////////////////////////////////
// CONCATENATION TESTS
///////////////////////////////////////////////////////

TEST_CASE("SIMD hcat function", "[simd][block_functions][hcat]")
{
    SECTION("hcat with axis::col blocks")
    {
        simd::block<float, 2, 2, axis::col> left{ { 1.0f, 2.0f }, { 3.0f, 4.0f } };
        simd::block<float, 2, 3, axis::col> right = { { 5.0f, 6.0f, 7.0f }, { 8.0f, 9.0f, 10.0f } };

        auto result = simd::hcat(left, right);

        simd::block<float, 2, 5, axis::col> expected = { { 1.0f, 2.0f, 5.0f, 6.0f, 7.0f }, { 3.0f, 4.0f, 8.0f, 9.0f, 10.0f } };

        CHECK_THAT(result, ApproximatelyEquals(expected));
    }

    SECTION("hcat with axis::row blocks")
    {
        // TODO: This test is failing - likely due to incorrect indexing in axis::row hcat implementation
        // The axis::row branch in hcat may have loop variable confusion between rows/cols
        simd::block<double, 2, 2, axis::row> left  = { { 1.0, 2.0 }, { 3.0, 4.0 } };
        simd::block<double, 2, 3, axis::row> right = { { 5.0, 6.0, 7.0 }, { 8.0, 9.0, 10.0 } };

        auto result = simd::hcat(left, right);

        simd::block<double, 2, 5, axis::row> expected = { { 1.0, 2.0, 5.0, 6.0, 7.0 }, { 3.0, 4.0, 8.0, 9.0, 10.0 } };

        CHECK_THAT(result, ApproximatelyEquals(expected));
    }
}

TEST_CASE("SIMD vcat function", "[simd][block_functions][vcat]")
{
    SECTION("vcat with axis::col blocks")
    {
        simd::block<float, 2, 3, axis::col> top    = { { 1.0f, 2.0f, 3.0f }, { 4.0f, 5.0f, 6.0f } };
        simd::block<float, 2, 3, axis::col> bottom = { { 7.0f, 8.0f, 9.0f }, { 10.0f, 11.0f, 12.0f } };

        auto result = simd::vcat(top, bottom);

        simd::block<float, 4, 3, axis::col> expected = {
            { 1.0f, 2.0f, 3.0f }, { 4.0f, 5.0f, 6.0f }, { 7.0f, 8.0f, 9.0f }, { 10.0f, 11.0f, 12.0f }
        };

        CHECK_THAT(result, ApproximatelyEquals(expected));
    }

    SECTION("vcat with axis::row blocks")
    {
        // TODO: This test is failing - there's a bug in vcat axis::row implementation
        // Line 85 in block_functions.hpp uses "rows2 + c" instead of "rows1 + c"
        simd::block<double, 2, 3, axis::row> top    = { { 1.0, 2.0, 3.0 }, { 4.0, 5.0, 6.0 } };
        simd::block<double, 2, 3, axis::row> bottom = { { 7.0, 8.0, 9.0 }, { 10.0, 11.0, 12.0 } };

        auto result = simd::vcat(top, bottom);

        simd::block<double, 4, 3, axis::row> expected = { { 1.0, 2.0, 3.0 }, { 4.0, 5.0, 6.0 }, { 7.0, 8.0, 9.0 }, { 10.0, 11.0, 12.0 } };

        CHECK_THAT(result, ApproximatelyEquals(expected));
    }
}

///////////////////////////////////////////////////////
// SLICING TESTS
///////////////////////////////////////////////////////

TEST_CASE("SIMD slice function", "[simd][block_functions][slice]")
{
    SECTION("slice with axis::col blocks")
    {
        simd::block<float, 4, 4, axis::col> source = {
            { 1.0f, 2.0f, 3.0f, 4.0f }, { 5.0f, 6.0f, 7.0f, 8.0f }, { 9.0f, 10.0f, 11.0f, 12.0f }, { 13.0f, 14.0f, 15.0f, 16.0f }
        };

        auto result = simd::slice<float, 4, 4, 2, 2, axis::col>(source, 1, 1);

        simd::block<float, 2, 2, axis::col> expected = { { 6.0f, 7.0f }, { 10.0f, 11.0f } };

        CHECK_THAT(result, ApproximatelyEquals(expected));
    }

    SECTION("slice with axis::row blocks")
    {
        // TODO: This test is failing - axis::row slice implementation has indexing issues
        // The loop structure in slice function for axis::row may be incorrect
        simd::block<double, 4, 4, axis::row> source = {
            { 1.0, 2.0, 3.0, 4.0 }, { 5.0, 6.0, 7.0, 8.0 }, { 9.0, 10.0, 11.0, 12.0 }, { 13.0, 14.0, 15.0, 16.0 }
        };

        auto result = simd::slice<double, 4, 4, 2, 3, axis::row>(source, 0, 1);

        simd::block<double, 2, 3, axis::row> expected = { { 2.0, 3.0, 4.0 }, { 6.0, 7.0, 8.0 } };

        CHECK_THAT(result, ApproximatelyEquals(expected));
    }
}

///////////////////////////////////////////////////////
// TRANSPOSE TESTS
///////////////////////////////////////////////////////

TEST_CASE("SIMD transpose_block function", "[simd][block_functions][transpose_block]")
{
    SECTION("transpose_block with axis::col to axis::row")
    {
        simd::block<float, 2, 3, axis::col> input = { { 1.0f, 2.0f, 3.0f }, { 4.0f, 5.0f, 6.0f } };

        auto result = simd::transpose_block(input);
        CHECK(result.cols == 2);
        CHECK(result.rows == 3);
        CHECK(decltype(result)::storage_axis == axis::row);

        // Result should be 3x2 with axis::row
        simd::block<float, 3, 2, axis::col> expected = { { 1.0f, 4.0f }, { 2.0f, 5.0f }, { 3.0f, 6.0f } };

        CHECK_THAT(result, ApproximatelyEquals(expected));
    }

    SECTION("transpose_block with axis::row to axis::col")
    {
        simd::block<double, 3, 2, axis::row> input = { { 1.0, 4.0 }, { 2.0, 5.0 }, { 3.0, 6.0 } };

        auto result = simd::transpose_block(input);

        simd::block<double, 2, 3, axis::row> expected = { { 1.0, 2.0, 3.0 }, { 4.0, 5.0, 6.0 } };

        CHECK_THAT(result, ApproximatelyEquals(expected));
    }
}

TEST_CASE("SIMD transpose_block_values function", "[simd][block_functions][transpose_block_values]")
{
    SECTION("transpose_block_values with axis::col")
    {
        simd::block<float, 2, 2, axis::col> input = { { 1.0f, 2.0f }, { 3.0f, 4.0f } };

        auto result = simd::transpose_block_memory(input);

        simd::block<float, 2, 2, axis::row> expected = { { 1.0f, 2.0f }, { 3.0f, 4.0f } };

        CHECK_THAT(result, ApproximatelyEquals(expected));
    }

    SECTION("transpose_block_values with axis::row")
    {
        simd::block<double, 2, 2, axis::row> input = { { 1.0, 2.0 }, { 3.0, 4.0 } };

        auto result = simd::transpose_block_memory(input);

        simd::block<double, 2, 2, axis::col> expected = { { 1.0, 2.0 }, { 3.0, 4.0 } };

        CHECK_THAT(result, ApproximatelyEquals(expected));
    }
}

///////////////////////////////////////////////////////
// FOR_EACH TESTS
///////////////////////////////////////////////////////

TEST_CASE("SIMD for_each function", "[simd][block_functions][for_each]")
{
    SECTION("for_each with single block - axis::col")
    {
        simd::block<float, 2, 2, axis::col> input = { { 1.0f, 2.0f }, { 3.0f, 4.0f } };

        auto result = simd::for_each(
            [](float x)
            {
                return x * 2.0f;
            },
            input);

        simd::block<float, 2, 2, axis::col> expected = { { 2.0f, 4.0f }, { 6.0f, 8.0f } };

        CHECK_THAT(result, ApproximatelyEquals(expected));
    }

    SECTION("for_each with single block - axis::row")
    {
        simd::block<double, 2, 2, axis::row> input = { { 1.0, 2.0 }, { 3.0, 4.0 } };

        auto result = simd::for_each(
            [](double x)
            {
                return x + 10.0;
            },
            input);

        simd::block<double, 2, 2, axis::row> expected = { { 11.0, 12.0 }, { 13.0, 14.0 } };

        CHECK_THAT(result, ApproximatelyEquals(expected));
    }

    SECTION("for_each with two blocks - axis::col")
    {
        simd::block<float, 2, 2, axis::col> a = { { 1.0f, 2.0f }, { 3.0f, 4.0f } };
        simd::block<float, 2, 2, axis::col> b = { { 10.0f, 20.0f }, { 30.0f, 40.0f } };

        auto result = simd::for_each(
            [](float x, float y)
            {
                return x + y;
            },
            a, b);

        simd::block<float, 2, 2, axis::col> expected = { { 11.0f, 22.0f }, { 33.0f, 44.0f } };

        CHECK_THAT(result, ApproximatelyEquals(expected));
    }
}

///////////////////////////////////////////////////////
// BROADCASTING TESTS
///////////////////////////////////////////////////////

TEST_CASE("SIMD broadcast functions", "[simd][block_functions][broadcast]")
{
    SECTION("broadcast_add - axis::col")
    {
        // TODO: This test is failing - broadcast_op produces different dimensions than expected
        // Implementation uses result_t = block<T, row_t::cols, col_t::rows, axis::col>
        // So 1×3 + 2×1 should produce 3×2, but test expects different result structure
        simd::block<float, 1, 3, axis::col> row_vec = { { 1.0f, 2.0f, 3.0f } };
        simd::block<float, 2, 1, axis::col> col_vec = { { 10.0f }, { 20.0f } };

        auto result = simd::broadcast_add(row_vec, col_vec);

        simd::block<float, 2, 3, axis::col> expected{ { 11.0f, 12.0f, 13.0f }, { 21.0f, 22.0f, 23.0f } };

        CHECK_THAT(result, ApproximatelyEquals(expected));
    }

    SECTION("broadcast_mul - axis::row")
    {
        simd::block<double, 1, 2, axis::row> row_vec = { { 2.0, 3.0 } };
        simd::block<double, 2, 1, axis::row> col_vec = { { 10.0 }, { 20.0 } };

        auto result = simd::broadcast_mul(row_vec, col_vec);

        simd::block<double, 2, 2, axis::col> expected = { { 20.0, 30.0 }, { 40.0, 60.0 } };

        CHECK_THAT(result, ApproximatelyEquals(expected));
    }

    SECTION("broadcast_sub - axis::col")
    {
        // TODO: This test is failing - same broadcast dimensional issue as broadcast_add
        // 1×2 + 2×1 should produce 2×2, but the indexing in broadcast_op may be wrong
        simd::block<float, 1, 2, axis::col> row_vec = { { 100.0f, 200.0f } };
        simd::block<float, 2, 1, axis::col> col_vec = { { 10.0f }, { 20.0f } };

        auto result = simd::broadcast_sub(row_vec, col_vec);

        simd::block<float, 2, 2, axis::col> expected = { { 90.0f, 190.0f }, { 80.0f, 180.0f } };

        CHECK_THAT(result, ApproximatelyEquals(expected));
    }

    SECTION("broadcast_div - axis::row")
    {
        simd::block<double, 1, 2, axis::row> row_vec = { { 100.0, 200.0 } };
        simd::block<double, 2, 1, axis::row> col_vec = { { 10.0 }, { 20.0 } };

        auto result = simd::broadcast_div(row_vec, col_vec);

        simd::block<double, 2, 2, axis::col> expected = { { 10.0, 20.0 }, { 5.0, 10.0 } };

        CHECK_THAT(result, ApproximatelyEquals(expected));
    }

    // MxN block multiplied by a 1xN row vector: row vec broadcasts across rows.
    SECTION("broadcast_mul - MxN block * 1xN row vec")
    {
        simd::block<double, 2, 3, axis::col> block_mn = { { 1.0, 2.0, 3.0 }, { 4.0, 5.0, 6.0 } };
        simd::block<double, 1, 3, axis::col> row_vec  = { { 10.0, 100.0, 1000.0 } };

        auto result = simd::broadcast_mul(block_mn, row_vec);

        simd::block<double, 2, 3, axis::col> expected = { { 10.0, 200.0, 3000.0 }, { 40.0, 500.0, 6000.0 } };

        CHECK_THAT(result, ApproximatelyEquals(expected));
    }

    // Same shapes swapped: dispatcher should pick the right argument order.
    SECTION("broadcast_mul - 1xN row vec * MxN block")
    {
        simd::block<double, 1, 3, axis::col> row_vec  = { { 10.0, 100.0, 1000.0 } };
        simd::block<double, 2, 3, axis::col> block_mn = { { 1.0, 2.0, 3.0 }, { 4.0, 5.0, 6.0 } };

        auto result = simd::broadcast_mul(row_vec, block_mn);

        simd::block<double, 2, 3, axis::col> expected = { { 10.0, 200.0, 3000.0 }, { 40.0, 500.0, 6000.0 } };

        CHECK_THAT(result, ApproximatelyEquals(expected));
    }

    // MxN block multiplied by a Mx1 col vector: col vec broadcasts across cols.
    SECTION("broadcast_mul - MxN block * Mx1 col vec")
    {
        simd::block<double, 3, 2, axis::col> block_mn = { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 } };
        simd::block<double, 3, 1, axis::col> col_vec  = { { 10.0 }, { 100.0 }, { 1000.0 } };

        auto result = simd::broadcast_mul(block_mn, col_vec);

        simd::block<double, 3, 2, axis::col> expected = { { 10.0, 20.0 }, { 300.0, 400.0 }, { 5000.0, 6000.0 } };

        CHECK_THAT(result, ApproximatelyEquals(expected));
    }

    // Same shapes swapped.
    SECTION("broadcast_mul - Mx1 col vec * MxN block")
    {
        simd::block<double, 3, 1, axis::col> col_vec  = { { 10.0 }, { 100.0 }, { 1000.0 } };
        simd::block<double, 3, 2, axis::col> block_mn = { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 } };

        auto result = simd::broadcast_mul(col_vec, block_mn);

        simd::block<double, 3, 2, axis::col> expected = { { 10.0, 20.0 }, { 300.0, 400.0 }, { 5000.0, 6000.0 } };

        CHECK_THAT(result, ApproximatelyEquals(expected));
    }
}

///////////////////////////////////////////////////////
// EDGE CASE TESTS
///////////////////////////////////////////////////////

TEST_CASE("SIMD block functions edge cases", "[simd][block_functions][edge_cases]")
{
    SECTION("1x1 blocks")
    {
        simd::block<float, 1, 1, axis::col> single = { { 42.0f } };

        auto doubled = simd::for_each(
            [](float x)
            {
                return x * 2.0f;
            },
            single);
        simd::block<float, 1, 1, axis::col> expected = { { 84.0f } };

        CHECK_THAT(doubled, ApproximatelyEquals(expected));
    }

    SECTION("Large blocks")
    {
        simd::block<double, 8, 8, axis::col> large(5.0);

        auto result = simd::for_each(
            [](double x)
            {
                return x + 1.0;
            },
            large);
        simd::block<double, 8, 8, axis::col> expected(6.0);

        CHECK_THAT(result, ApproximatelyEquals(expected));
    }

    SECTION("Slice at boundaries")
    {
        simd::block<float, 3, 3, axis::col> input = { { 1.0f, 2.0f, 3.0f }, { 4.0f, 5.0f, 6.0f }, { 7.0f, 8.0f, 9.0f } };

        // Slice bottom-right 1x1
        auto result = simd::slice<float, 3, 3, 1, 1, axis::col>(input, 2, 2);

        simd::block<float, 1, 1, axis::col> expected = { { 9.0f } };

        CHECK_THAT(result, ApproximatelyEquals(expected));
    }
}