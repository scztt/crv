#include "graph_processing.hpp"
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

using namespace Catch::Matchers;

namespace 
{
// Custom matcher for SIMD vectors
template<typename T, size_t Rows, size_t Cols, Axis Layout>
struct SIMDBlockMatcher : Catch::Matchers::MatcherBase<simd_block<T, Rows, Cols, Layout>>
{
    simd_block<T, Rows, Cols, Layout> expected;
    T tolerance;

    SIMDBlockMatcher(const simd_block<T, Rows, Cols, Layout>& exp, T tol = T(1e-6))
        : expected(exp), tolerance(tol) {}

    bool match(const simd_block<T, Rows, Cols, Layout>& actual) const override
    {
        for (size_t r = 0; r < Rows; ++r) {
            for (size_t c = 0; c < Cols; ++c) {
                if (std::abs(actual(r, c) - expected(r, c)) > tolerance) {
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

template<typename T, size_t Rows, size_t Cols, Axis Layout>
auto ApproximatelyEquals(const simd_block<T, Rows, Cols, Layout>& expected, T tolerance = T(1e-6))
{
    return SIMDBlockMatcher<T, Rows, Cols, Layout>(expected, tolerance);
}
}

TEST_CASE("SIMD Block Construction", "[simd][construction]")
{
    SECTION("Default constructor creates zero-filled block")
    {
        simd_block<float, 2, 3, Axis::Row> block;
        for (size_t r = 0; r < 2; ++r) {
            for (size_t c = 0; c < 3; ++c) {
                REQUIRE(block(r, c) == 0.0f);
            }
        }
    }

    SECTION("Fill constructor")
    {
        simd_block<float, 2, 3, Axis::Row> block(42.0f);
        for (size_t r = 0; r < 2; ++r) {
            for (size_t c = 0; c < 3; ++c) {
                REQUIRE(block(r, c) == 42.0f);
            }
        }
    }

    SECTION("Initializer list constructor")
    {
        simd_block<float, 2, 2, Axis::Row> block{{1.0f, 2.0f}, {3.0f, 4.0f}};
        REQUIRE(block(0, 0) == 1.0f);
        REQUIRE(block(0, 1) == 2.0f);
        REQUIRE(block(1, 0) == 3.0f);
        REQUIRE(block(1, 1) == 4.0f);
    }
}

TEST_CASE("SIMD Block Element Access", "[simd][access]")
{
    SECTION("2D indexing access")
    {
        simd_block<float, 2, 3, Axis::Row> block;
        block(1, 2) = 5.5f;
        REQUIRE(block(1, 2) == 5.5f);
    }

    SECTION("Raw pointer access")
    {
        simd_block<float, 2, 2, Axis::Row> block{{1.0f, 2.0f}, {3.0f, 4.0f}};
        const float* raw = block.raw();
        
        // Test layout-dependent access
        if constexpr (block.layout == Axis::Row) {
            REQUIRE(raw[0] == 1.0f);
            REQUIRE(raw[1] == 2.0f);
            REQUIRE(raw[2] == 3.0f);
            REQUIRE(raw[3] == 4.0f);
        }
    }

    SECTION("Mutable access")
    {
        simd_block<float, 2, 2, Axis::Row> block;
        float* mutable_ptr = block.mutable_raw();
        mutable_ptr[0] = 10.0f;
        REQUIRE(block(0, 0) == 10.0f);
    }
}

TEST_CASE("SIMD Block Math Operations", "[simd][math]")
{
    simd_block<float, 2, 2, Axis::Row> a{{1.0f, 2.0f}, {3.0f, 4.0f}};
    simd_block<float, 2, 2, Axis::Row> b{{5.0f, 6.0f}, {7.0f, 8.0f}};

    SECTION("Addition")
    {
        auto result = a + b;
        simd_block<float, 2, 2, Axis::Row> expected{{6.0f, 8.0f}, {10.0f, 12.0f}};
        REQUIRE_THAT(result, ApproximatelyEquals(expected));
    }

    SECTION("Subtraction")
    {
        auto result = b - a;
        simd_block<float, 2, 2, Axis::Row> expected{{4.0f, 4.0f}, {4.0f, 4.0f}};
        REQUIRE_THAT(result, ApproximatelyEquals(expected));
    }

    SECTION("Multiplication")
    {
        auto result = a * b;
        simd_block<float, 2, 2, Axis::Row> expected{{5.0f, 12.0f}, {21.0f, 32.0f}};
        REQUIRE_THAT(result, ApproximatelyEquals(expected));
    }

    SECTION("Division")
    {
        auto result = b / a;
        simd_block<float, 2, 2, Axis::Row> expected{{5.0f, 3.0f}, {7.0f/3.0f, 2.0f}};
        REQUIRE_THAT(result, ApproximatelyEquals(expected, 1e-5f));
    }
}

TEST_CASE("SIMD Block Memory Operations", "[simd][memory]")
{
    SECTION("Contiguous load - aligned")
    {
        alignas(16) float data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        auto block = block_memory<float>::make(data, cv<0>, cv<4>, cv<4>, cv<4>, cv<1>);
        auto result = block.load_simd<1, 4>(cv<0>, cv<0>);
        
        REQUIRE(result(0, 0) == 1.0f);
        REQUIRE(result(0, 1) == 2.0f);
        REQUIRE(result(0, 2) == 3.0f);
        REQUIRE(result(0, 3) == 4.0f);
    }

    SECTION("Strided load")
    {
        float data[8] = {1.0f, 0.0f, 2.0f, 0.0f, 3.0f, 0.0f, 4.0f, 0.0f};
        auto block = block_memory<float>::make(data, cv<0>, cv<4>, cv<4>, cv<4>, cv<2>);
        auto result = block.load_simd<1, 4>(cv<0>, cv<0>);
        
        REQUIRE(result(0, 0) == 1.0f);
        REQUIRE(result(0, 1) == 2.0f);
        REQUIRE(result(0, 2) == 3.0f);
        REQUIRE(result(0, 3) == 4.0f);
    }

    SECTION("Broadcast load")
    {
        float data[1] = {42.0f};
        auto block = block_memory<float>::make(data, cv<0>, cv<4>, cv<4>, cv<0>, cv<1>);
        auto result = block.load_simd<1, 4>(cv<0>, cv<0>);
        
        for (size_t i = 0; i < 4; ++i) {
            REQUIRE(result(0, i) == 42.0f);
        }
    }
}

TEST_CASE("SIMD Block Transpose Operations", "[simd][transpose]")
{
    SECTION("2x2 transpose")
    {
        simd_block<float, 2, 2, Axis::Row> input{{1.0f, 2.0f}, {3.0f, 4.0f}};
        auto result = transpose_optimized(input);
        simd_block<float, 2, 2, Axis::Row> expected{{1.0f, 3.0f}, {2.0f, 4.0f}};
        REQUIRE_THAT(result, ApproximatelyEquals(expected));
    }

    SECTION("4x4 transpose")
    {
        simd_block<float, 4, 4, Axis::Row> input{
            {1.0f, 2.0f, 3.0f, 4.0f},
            {5.0f, 6.0f, 7.0f, 8.0f},
            {9.0f, 10.0f, 11.0f, 12.0f},
            {13.0f, 14.0f, 15.0f, 16.0f}
        };
        
        auto result = transpose_optimized(input);
        simd_block<float, 4, 4, Axis::Row> expected{
            {1.0f, 5.0f, 9.0f, 13.0f},
            {2.0f, 6.0f, 10.0f, 14.0f},
            {3.0f, 7.0f, 11.0f, 15.0f},
            {4.0f, 8.0f, 12.0f, 16.0f}
        };
        REQUIRE_THAT(result, ApproximatelyEquals(expected));
    }
}

TEST_CASE("SIMD Block Concatenation", "[simd][concatenation]")
{
    SECTION("Horizontal concatenation")
    {
        simd_block<float, 2, 2, Axis::Row> left{{1.0f, 2.0f}, {3.0f, 4.0f}};
        simd_block<float, 2, 2, Axis::Row> right{{5.0f, 6.0f}, {7.0f, 8.0f}};
        
        auto result = concatenate_horizontal(left, right);
        simd_block<float, 2, 4> expected{{1.0f, 2.0f, 5.0f, 6.0f}, {3.0f, 4.0f, 7.0f, 8.0f}};
        REQUIRE_THAT(result, ApproximatelyEquals(expected));
    }

    SECTION("Vertical concatenation")
    {
        simd_block<float, 2, 2, Axis::Row> top{{1.0f, 2.0f}, {3.0f, 4.0f}};
        simd_block<float, 2, 2, Axis::Row> bottom{{5.0f, 6.0f}, {7.0f, 8.0f}};
        
        auto result = concatenate_vertical(top, bottom);
        simd_block<float, 4, 2> expected{{1.0f, 2.0f}, {3.0f, 4.0f}, {5.0f, 6.0f}, {7.0f, 8.0f}};
        REQUIRE_THAT(result, ApproximatelyEquals(expected));
    }
}

TEST_CASE("SIMD Block Slicing", "[simd][slicing]")
{
    simd_block<float, 4, 4, Axis::Row> input{
        {1.0f, 2.0f, 3.0f, 4.0f},
        {5.0f, 6.0f, 7.0f, 8.0f},
        {9.0f, 10.0f, 11.0f, 12.0f},
        {13.0f, 14.0f, 15.0f, 16.0f}
    };

    SECTION("2x2 slice from top-left")
    {
        auto result = slice<2, 2>(input, 0, 0);
        simd_block<float, 2, 2, Axis::Row> expected{{1.0f, 2.0f}, {5.0f, 6.0f}};
        REQUIRE_THAT(result, ApproximatelyEquals(expected));
    }

    SECTION("2x2 slice from center")
    {
        auto result = slice<2, 2>(input, 1, 1);
        simd_block<float, 2, 2, Axis::Row> expected{{6.0f, 7.0f}, {10.0f, 11.0f}};
        REQUIRE_THAT(result, ApproximatelyEquals(expected));
    }
}

TEST_CASE("Double Precision Support", "[simd][double]")
{
    SECTION("Double precision math operations")
    {
        simd_block<double, 2, 2> a{{1.0, 2.0}, {3.0, 4.0}};
        simd_block<double, 2, 2> b{{0.1, 0.2}, {0.3, 0.4}};
        
        auto result = a + b;
        simd_block<double, 2, 2> expected{{1.1, 2.2}, {3.3, 4.4}};
        REQUIRE_THAT(result, ApproximatelyEquals(expected, 1e-15));
    }
}

TEST_CASE("SIMD Alignment and Performance", "[simd][alignment]")
{
    SECTION("Memory alignment verification")
    {
        simd_block<float, 4, 4, Axis::Row> block;
        auto ptr = reinterpret_cast<uintptr_t>(block.raw());
        REQUIRE(ptr % 16 == 0); // Should be 16-byte aligned
    }

    SECTION("Large block operations")
    {
        simd_block<float, 8, 8> large_a(1.0f);
        simd_block<float, 8, 8> large_b(2.0f);
        
        auto result = large_a + large_b;
        
        // Verify all elements are correct
        for (size_t r = 0; r < 8; ++r) {
            for (size_t c = 0; c < 8; ++c) {
                REQUIRE(result(r, c) == 3.0f);
            }
        }
    }
}