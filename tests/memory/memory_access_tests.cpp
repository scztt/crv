#include <crv/memory_access.hpp>
#include <crv/string_conversions.hpp>

#include <catch2/catch_test_macros.hpp>

#include <iostream>
#include <vector>

using namespace crv;

TEST_CASE("Memory Layout Mixin Basic Construction", "[memory][mixin]")
{
    std::vector<float> memory(80, 0.0f); // 10x8 = 80 elements

    // Initialize with known pattern
    for (size_t i = 0; i < memory.size(); ++i)
    {
        memory[i] = static_cast<float>(i);
    }

    SECTION("Row-major 1x1 blocks")
    {
        auto layout = memory_layout<float>::make(10u, 8u, 8u, 6u, 1u, 1u, 8u, 10u, axis::row);

        // Test basic properties
        CHECK(layout.prop(props::total_rows) == 10);
        CHECK(layout.prop(props::total_cols) == 8);
        CHECK(layout.prop(props::used_rows) == 8);
        CHECK(layout.prop(props::used_cols) == 6);
    }

    SECTION("Column-major 2x4 blocks")
    {
        auto layout = memory_layout<float>::make(16u, 16u, 12u, 12u, 2u, 4u, 4u, 8u, axis::col);

        CHECK(layout.prop(props::block_rows) == 2);
        CHECK(layout.prop(props::block_cols) == 4);
        CHECK(layout.prop(props::major_axis) == axis::col);
    }
}

TEST_CASE("Memory Layout Scalar Access", "[memory][scalar]")
{
    std::vector<float> memory(80, 0.0f); // 10x8 = 80 elements

    // Initialize with known pattern
    for (size_t i = 0; i < memory.size(); ++i)
    {
        memory[i] = static_cast<float>(i);
    }

    SECTION("Row-major 1x1 blocks scalar access")
    {
        auto layout = memory_layout<float>::make(10u, 8u, 8u, 6u, 1u, 1u, 8u, 10u, axis::row);

        // Test corner cases - should be simple linear access for 1x1 blocks
        float* ptr_00 = layout(memory.data(), 0, 0);
        CHECK(*ptr_00 == 0.0f);

        float* ptr_10 = layout(memory.data(), 1, 0); // x=1, y=0
        CHECK(*ptr_10 == 1.0f); // Should be memory[0*8 + 1] = memory[1]

        float* ptr_01 = layout(memory.data(), 0, 1); // x=0, y=1
        CHECK(*ptr_01 == 8.0f); // Should be memory[1*8 + 0] = memory[8]

        float* ptr_23 = layout(memory.data(), 2, 3); // x=2, y=3
        CHECK(*ptr_23 == 26.0f); // Should be memory[3*8 + 2] = memory[26]
    }

    SECTION("Column-major 1x1 blocks scalar access")
    {
        size_t asdf = 10;
        auto layout = memory_layout<float>::make(8u, 10u, 6u, 8u, 1u, 1u, 10u, 8u, axis::col);

        // Test corner cases
        float* ptr_00 = layout(memory.data(), 0, 0);
        CHECK(*ptr_00 == 0.0f);

        float* ptr_10 = layout(memory.data(), 1, 0); // x=1, y=0
        CHECK(*ptr_10 == 8.0f); // Should be memory[1*8 + 0] = memory[8]

        float* ptr_01 = layout(memory.data(), 0, 1); // x=0, y=1
        CHECK(*ptr_01 == 1.0f); // Should be memory[0*8 + 1] = memory[1]
    }
}

TEST_CASE("Memory Layout SIMD Block Access", "[memory][simd]")
{
    std::vector<float> memory(64, 0.0f); // 8x8 = 64 elements

    // Initialize with known pattern
    for (size_t i = 0; i < memory.size(); ++i)
    {
        memory[i] = static_cast<float>(i);
    }

    SECTION("Row-major SIMD access")
    {
        auto layout = memory_layout<float>::make(8, 8, 6, 6, 1, 1, 8, 8, axis::row);

        // Create 2x2 SIMD blocks for coordinates
        simd::block<size_t, 2, 2, axis::row> x_coords;
        simd::block<size_t, 2, 2, axis::row> y_coords;

        x_coords.set(0, 0, 0);
        x_coords.set(0, 1, 1); // First row: x=(0,1)
        x_coords.set(1, 0, 2);
        x_coords.set(1, 1, 3); // Second row: x=(2,3)

        y_coords.set(0, 0, 0);
        y_coords.set(0, 1, 0); // First row: y=(0,0)
        y_coords.set(1, 0, 1);
        y_coords.set(1, 1, 1); // Second row: y=(1,1)

        auto ptr_block = layout(memory.data(), x_coords, y_coords);

        // Verify results
        CHECK(ptr_block[0, 0] == 0.0f); // (0,0) -> memory[0]
        CHECK(ptr_block[0, 1] == 1.0f); // (1,0) -> memory[1]
        CHECK(ptr_block[1, 0] == 10.0f); // (2,1) -> memory[8+2] = memory[10]
        CHECK(ptr_block[1, 1] == 11.0f); // (3,1) -> memory[8+3] = memory[11]
    }
}

TEST_CASE("Memory Layout Span Access", "[memory][span]")
{
    std::vector<float> memory(64, 0.0f); // 8x8 = 64 elements

    // Initialize with known pattern
    for (size_t i = 0; i < memory.size(); ++i)
    {
        memory[i] = static_cast<float>(i);
    }

    SECTION("Row-major span access")
    {
        auto layout = memory_layout<float>::make(8, 8, 6, 6, 1, 1, 8, 8, cv<axis::row>);

        auto result = layout.load_block<2, 3, axis::row>(memory.data(), 2, 1);

        // Should fill a 2x3 block starting from (row=2, col=1)
        CHECK(result[0, 0] == 17.0f); // memory[2*8 + 1] = memory[17]
        CHECK(result[0, 1] == 18.0f); // memory[2*8 + 2] = memory[18]
        CHECK(result[0, 2] == 19.0f); // memory[2*8 + 3] = memory[19]
        CHECK(result[1, 0] == 25.0f); // memory[3*8 + 1] = memory[25]
        CHECK(result[1, 1] == 26.0f); // memory[3*8 + 2] = memory[26]
        CHECK(result[1, 2] == 27.0f); // memory[3*8 + 3] = memory[27]
    }
}

TEST_CASE("Memory Layout Block Structure", "[memory][blocks]")
{
    std::vector<float> memory(64, 0.0f); // 8x8 = 64 elements

    // Initialize with known pattern
    for (size_t i = 0; i < memory.size(); ++i)
    {
        memory[i] = static_cast<float>(i);
    }

    SECTION("2x2 blocks row-major")
    {
        auto layout = memory_layout<float>::make(8, 8, 8, 8, 2, 2, 4, 4, axis::row);

        // Test access within first block (0,0) to (1,1)
        float* ptr_00 = layout(memory.data(), 0, 0); // block(0,0), within(0,0)
        float* ptr_10 = layout(memory.data(), 1, 0); // block(0,0), within(1,0)
        float* ptr_01 = layout(memory.data(), 0, 1); // block(0,0), within(0,1)
        float* ptr_11 = layout(memory.data(), 1, 1); // block(0,0), within(1,1)

        // For 2x2 blocks in row-major: first block occupies positions 0-3
        // Block layout: [block0: (0,0)(1,0)(0,1)(1,1)] [block1: (2,0)(3,0)(2,1)(3,1)] ...
        CHECK(*ptr_00 == 0.0f); // memory[0]
        CHECK(*ptr_10 == 1.0f); // memory[1]
        CHECK(*ptr_01 == 2.0f); // memory[2]
        CHECK(*ptr_11 == 3.0f); // memory[3]
    }
}