
#include "graph/memory.hpp"
#include <graph/graph_processing.hpp>
#include <simd/all.hpp>
#include <util/Macros.h>
#include <util/property_definitions.hpp>

THIRD_PARTY_INCLUDES_BEGIN
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
THIRD_PARTY_INCLUDES_END

using namespace Catch::Matchers;
using namespace phs;

namespace
{
// Custom matcher for SIMD vectors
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
        return "approximately equals the expected SIMD block";
    }
};

template <typename T, size_t Rows, size_t Cols, axis Layout>
auto ApproximatelyEquals(const simd::block<T, Rows, Cols, Layout>& expected, T tolerance = T(1e-6))
{
    return SIMDBlockMatcher<T, Rows, Cols, Layout>(expected, tolerance);
}
} // namespace

TEST_CASE("SIMD Block Construction", "[simd][construction]")
{
    SECTION("Fill constructor")
    {
        simd::block<float, 2, 3, axis::row> block(42.0f);
        for (size_t r = 0; r < 2; ++r)
        {
            for (size_t c = 0; c < 3; ++c)
            {
                CHECK(block(r, c) == 42.0f);
            }
        }
    }

    SECTION("Initializer list constructor")
    {
        simd::block<float, 2, 2, axis::col> block{ { 1.0f, 2.0f }, { 3.0f, 4.0f } };
        CHECK(block(0, 0) == 1.0f);
        CHECK(block(0, 1) == 2.0f);
        CHECK(block(1, 0) == 3.0f);
        CHECK(block(1, 1) == 4.0f);
    }
}

TEST_CASE("SIMD Block Element Access", "[simd][access]")
{
    SECTION("2D indexing access")
    {
        simd::block<float, 2, 3, axis::row> block;
        block(1, 2) = 5.5f;
        CHECK(block(1, 2) == 5.5f);
    }

    SECTION("Raw pointer access")
    {
        simd::block<float, 2, 2, axis::row> block{ { 1.0f, 2.0f }, { 3.0f, 4.0f } };
        const auto raw = block.raw();

        // Test layout-dependent access
        if constexpr (block.storage_axis == axis::row)
        {
            // axis::row uses column-major storage: columns are stored contiguously
            // {{ 1, 2 }, { 3, 4 }} → [1, 3, 2, 4] (col 0: [1,3], col 1: [2,4])
            CHECK(raw[0] == 1.0f); // (0,0)
            CHECK(raw[1] == 3.0f); // (1,0)
            CHECK(raw[2] == 2.0f); // (0,1)
            CHECK(raw[3] == 4.0f); // (1,1)
        }
    }

    SECTION("Mutable access")
    {
        simd::block<float, 2, 2, axis::row> block;
        float* mutable_ptr = block.mutable_raw();
        mutable_ptr[0]     = 10.0f;
        CHECK(block(0, 0) == 10.0f);
    }
}

TEST_CASE("SIMD Block Math Operations", "[simd][math]")
{
    simd::block<float, 2, 2, axis::row> a{ { 1.0f, 2.0f }, { 3.0f, 4.0f } };
    simd::block<float, 2, 2, axis::row> b{ { 5.0f, 6.0f }, { 7.0f, 8.0f } };

    SECTION("Addition")
    {
        auto result = a + b;
        simd::block<float, 2, 2, axis::row> expected{ { 6.0f, 8.0f }, { 10.0f, 12.0f } };
        CHECK_THAT(result, ApproximatelyEquals(expected));
    }

    SECTION("Subtraction")
    {
        auto result = b - a;
        simd::block<float, 2, 2, axis::row> expected{ { 4.0f, 4.0f }, { 4.0f, 4.0f } };
        CHECK_THAT(result, ApproximatelyEquals(expected));
    }

    SECTION("Multiplication")
    {
        auto result = a * b;
        simd::block<float, 2, 2, axis::row> expected{ { 5.0f, 12.0f }, { 21.0f, 32.0f } };
        CHECK_THAT(result, ApproximatelyEquals(expected));
    }

    SECTION("Division")
    {
        auto result = b / a;
        simd::block<float, 2, 2, axis::row> expected{ { 5.0f, 3.0f }, { 7.0f / 3.0f, 2.0f } };
        CHECK_THAT(result, ApproximatelyEquals(expected, 1e-5f));
    }
}

TEST_CASE("SIMD Block Memory Operations", "[simd][memory]")
{
    SECTION("Contiguous load - aligned")
    {
        constexpr auto mem_spec = tag_spec{ type_code_v<float*>, options{ tag_v<struct _rows_tag> } };
        using mem_prop          = property<mem_spec>;

        alignas(16) float data[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
        auto block                = block_memory<float>::make(data, cv<0>, cv<4>, cv<4>, cv<4>, cv<1>);
        auto result               = block.load_simd<1, 4>(cv<0>, cv<0>);

        CHECK(result(0, 0) == 1.0f);
        CHECK(result(0, 1) == 2.0f);
        CHECK(result(0, 2) == 3.0f);
        CHECK(result(0, 3) == 4.0f);
    }

    SECTION("Strided load")
    {
        float data[8] = { 1.0f, 0.0f, 2.0f, 0.0f, 3.0f, 0.0f, 4.0f, 0.0f };
        auto block    = block_memory<float>::make(data, cv<0>, cv<4>, cv<4>, cv<4>, cv<2>);
        auto result   = block.load_simd<1, 4>(cv<0>, cv<0>);

        CHECK(result(0, 0) == 1.0f);
        CHECK(result(0, 1) == 2.0f);
        CHECK(result(0, 2) == 3.0f);
        CHECK(result(0, 3) == 4.0f);
    }

    SECTION("Broadcast load - row stride 0")
    {
        float data[1] = { 42.0f };
        auto block    = block_memory<float>::make(data, cv<0>, cv<4>, cv<4>, cv<0>, cv<1>);
        auto result   = block.load_simd<1, 4>(cv<0>, cv<0>);

        for (size_t i = 0; i < 4; ++i)
        {
            CHECK(result.at(0, i) == 42.0f);
        }
    }

    SECTION("Broadcast load - column stride 0")
    {
        float data[1] = { 55.0f };
        auto block    = block_memory<float>::make(data, cv<0>, cv<4>, cv<4>, cv<1>, cv<0>);
        auto result   = block.load_simd<4, 1>(cv<0>, cv<0>);

        for (size_t i = 0; i < 4; ++i)
        {
            CHECK(result.at(i, 0) == 55.0f);
        }
    }

    SECTION("Broadcast load - both strides 0")
    {
        float data[1] = { 99.0f };
        auto block    = block_memory<float>::make(data, cv<0>, cv<4>, cv<4>, cv<0>, cv<0>);
        auto result   = block.load_simd<2, 2>(cv<0>, cv<0>);

        for (size_t r = 0; r < 2; ++r)
        {
            for (size_t c = 0; c < 2; ++c)
            {
                CHECK(result.at(r, c) == 99.0f);
            }
        }
    }

    SECTION("2D broadcast - row broadcast")
    {
        float data[2] = { 10.0f, 20.0f };
        auto block    = block_memory<float>::make(data, cv<0>, cv<4>, cv<4>, cv<0>, cv<1>);
        auto result   = block.load_simd<2, 2>(cv<0>, cv<0>);

        // Debug output
        INFO("Result (0,0): " << result.at(0, 0));
        INFO("Result (0,1): " << result.at(0, 1));
        INFO("Result (1,0): " << result.at(1, 0));
        INFO("Result (1,1): " << result.at(1, 1));

        // All rows should be the same
        CHECK(result.at(0, 0) == 10.0f);
        CHECK(result.at(0, 1) == 10.0f);
        CHECK(result.at(1, 0) == 20.0f);
        CHECK(result.at(1, 1) == 20.0f);
    }

    SECTION("2D broadcast - column broadcast")
    {
        float data[2] = { 30.0f, 40.0f };
        auto block    = block_memory<float>::make(data, cv<0>, cv<4>, cv<4>, cv<1>, cv<0>);
        auto result   = block.load_simd<2, 2>(cv<0>, cv<0>);

        // All columns should be the same
        CHECK(result.at(0, 0) == 30.0f);
        CHECK(result.at(0, 1) == 40.0f);
        CHECK(result.at(1, 0) == 30.0f);
        CHECK(result.at(1, 1) == 40.0f);
    }

    SECTION("Large broadcast - 4x4 scalar")
    {
        float data[1] = { 77.0f };
        auto block    = block_memory<float>::make(data, cv<0>, cv<8>, cv<8>, cv<0>, cv<0>);
        auto result   = block.load_simd<4, 4>(cv<0>, cv<0>);

        for (size_t r = 0; r < 4; ++r)
        {
            for (size_t c = 0; c < 4; ++c)
            {
                CHECK(result.at(r, c) == 77.0f);
            }
        }
    }

    SECTION("Mixed stride patterns")
    {
        float data[16] = { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f };

        // Stride 2 in columns
        auto block  = block_memory<float>::make(data, cv<0>, cv<4>, cv<4>, cv<4>, cv<2>);
        auto result = block.load_simd<2, 2>(cv<0>, cv<0>);

        CHECK(result.at(0, 0) == 1.0f);
        CHECK(result.at(0, 1) == 5.0f);
        CHECK(result.at(1, 0) == 3.0f);
        CHECK(result.at(1, 1) == 7.0f);
    }

    SECTION("Stride 3 loading")
    {
        float data[12] = { 1.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 3.0f, 0.0f, 0.0f, 4.0f, 0.0f, 0.0f };
        auto block     = block_memory<float>::make(data, cv<0>, cv<4>, cv<4>, cv<1>, cv<3>);
        auto result    = block.load_simd<1, 4>(cv<0>, cv<0>);

        CHECK(result.at(0, 0) == 1.0f);
        CHECK(result.at(0, 1) == 2.0f);
        CHECK(result.at(0, 2) == 3.0f);
        CHECK(result.at(0, 3) == 4.0f);
    }

    SECTION("Non-aligned broadcast")
    {
        float data[3] = { 11.0f, 22.0f, 33.0f };
        auto block    = block_memory<float>::make(data + 1, cv<0>, cv<2>, cv<2>, cv<0>, cv<0>);
        auto result   = block.load_simd<2, 2>(cv<0>, cv<0>);

        for (size_t r = 0; r < 2; ++r)
        {
            for (size_t c = 0; c < 2; ++c)
            {
                CHECK(result.at(r, c) == 22.0f);
            }
        }
    }
}

TEST_CASE("SIMD Block Transpose Operations", "[simd][transpose]")
{
    SECTION("2x2 transpose")
    {
        simd::block<float, 2, 2, axis::row> input{ { 1.0f, 2.0f }, { 3.0f, 4.0f } };
        auto result = simd::transpose_block_memory(input);

        simd::block<float, 2, 2, axis::row> expected{ { 1.0f, 2.0f }, { 3.0f, 4.0f } };
        CHECK_THAT(result, ApproximatelyEquals(expected));
    }

    SECTION("4x4 transpose")
    {
        simd::block<float, 4, 4, axis::row> input{ { 1.0f, 2.0f, 3.0f, 4.0f }, { 5.0f, 6.0f, 7.0f, 8.0f }, { 9.0f, 10.0f, 11.0f, 12.0f }, { 13.0f, 14.0f, 15.0f, 16.0f } };
        auto result = simd::transpose_block_memory(input);
        simd::block<float, 4, 4, axis::row> expected{ { 1.0f, 2.0f, 3.0f, 4.0f }, { 5.0f, 6.0f, 7.0f, 8.0f }, { 9.0f, 10.0f, 11.0f, 12.0f }, { 13.0f, 14.0f, 15.0f, 16.0f } };
        CHECK_THAT(result, ApproximatelyEquals(expected));
    }
}

TEST_CASE("SIMD Block Concatenation", "[simd][concatenation]")
{
    SECTION("Horizontal concatenation")
    {
        simd::block<float, 2, 2, axis::col> left{ { 1.0f, 2.0f }, { 3.0f, 4.0f } };
        simd::block<float, 2, 2, axis::col> right{ { 5.0f, 6.0f }, { 7.0f, 8.0f } };

        auto result = simd::hcat(left, right);
        simd::block<float, 2, 4, axis::col> expected{ { 1.0f, 2.0f, 5.0f, 6.0f }, { 3.0f, 4.0f, 7.0f, 8.0f } };
        CHECK_THAT(result, ApproximatelyEquals(expected));
    }

    SECTION("Vertical concatenation")
    {
        simd::block<float, 2, 2, axis::col> top{ { 1.0f, 2.0f }, { 3.0f, 4.0f } };
        simd::block<float, 2, 2, axis::col> bottom{ { 5.0f, 6.0f }, { 7.0f, 8.0f } };

        auto result = simd::vcat(top, bottom);
        simd::block<float, 4, 2, axis::col> expected{ { 1.0f, 2.0f }, { 3.0f, 4.0f }, { 5.0f, 6.0f }, { 7.0f, 8.0f } };
        CHECK_THAT(result, ApproximatelyEquals(expected));
    }
}

TEST_CASE("SIMD Block Slicing", "[simd][slicing]")
{
    simd::block<float, 4, 4, axis::col> input{ { 1.0f, 2.0f, 3.0f, 4.0f }, { 5.0f, 6.0f, 7.0f, 8.0f }, { 9.0f, 10.0f, 11.0f, 12.0f }, { 13.0f, 14.0f, 15.0f, 16.0f } };

    SECTION("2x2 slice from top-left")
    {
        auto result = input.slice<2, 2>(0, 0);
        simd::block<float, 2, 2, axis::col> expected{ { 1.0f, 2.0f }, { 5.0f, 6.0f } };
        CHECK_THAT(result, ApproximatelyEquals(expected));
    }

    SECTION("2x2 slice from center")
    {
        auto result = input.slice<2, 2>(1, 1);
        simd::block<float, 2, 2, axis::col> expected{ { 6.0f, 7.0f }, { 10.0f, 11.0f } };
        CHECK_THAT(result, ApproximatelyEquals(expected));
    }
}

TEST_CASE("Double Precision Support", "[simd][double]")
{
    SECTION("Double precision math operations")
    {
        simd::block<double, 2, 2, axis::col> a{ { 1.0, 2.0 }, { 3.0, 4.0 } };
        simd::block<double, 2, 2, axis::col> b{ { 0.1, 0.2 }, { 0.3, 0.4 } };

        auto result = a + b;
        simd::block<double, 2, 2, axis::col> expected{ { 1.1, 2.2 }, { 3.3, 4.4 } };
        CHECK_THAT(result, ApproximatelyEquals(expected, 1e-15));
    }
}

TEST_CASE("SIMD Alignment and Performance", "[simd][alignment]")
{
    SECTION("Memory alignment verification")
    {
        simd::block<float, 4, 4, axis::row> block;
        auto ptr = reinterpret_cast<uintptr_t>(block.mutable_raw());
        CHECK(ptr % 16 == 0); // Should be 16-byte aligned
    }

    SECTION("Large block operations")
    {
        simd::block<float, 8, 8, axis::row> large_a(1.0f);
        simd::block<float, 8, 8, axis::row> large_b(2.0f);

        auto result = large_a + large_b;

        // Verify all elements are correct
        for (size_t r = 0; r < 8; ++r)
        {
            for (size_t c = 0; c < 8; ++c)
            {
                CHECK(result(r, c) == 3.0f);
            }
        }
    }
}