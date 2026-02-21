#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <crv/simd/all.hpp>

using namespace crv;

TEST_CASE("SIMD transpose_block_memory function", "[simd][transpose_memory]")
{
    SECTION("2x3 axis::col to axis::row memory rotation")
    {
        // Create a 2x3 axis::col block (row-major storage)
        // Memory layout: [1, 2, 3, 4, 5, 6] represents {{1,2,3}, {4,5,6}}
        simd::block<float, 3, 2, axis::col> original{ { 1.0f, 2.0f }, { 3.0f, 4.0f }, { 5.0f, 6.0f } };
        auto raw_orig = original.raw();
        CHECK(raw_orig[0] == 1.0f); // Col 0, Row 0
        CHECK(raw_orig[1] == 2.0f); // Col 0, Row 1
        CHECK(raw_orig[2] == 3.0f); // Col 1, Row 0
        CHECK(raw_orig[3] == 4.0f); // Col 1, Row 1
        CHECK(raw_orig[4] == 5.0f); // Col 2, Row 0
        CHECK(raw_orig[5] == 6.0f); // Col 2, Row 1

        //     1, 3, 5, 2, 4, 6
        // ->  1, 2, 3, 4, 5, 6
        // Rotate memory to axis::row (column-major storage)
        auto rotated = simd::transpose_block_memory(original);
        static_assert(std::same_as<decltype(rotated), simd::block<float, 3, 2, axis::row>>);

        // The LOGICAL values should remain the same
        CHECK(rotated(0, 0) == 1.0f);
        CHECK(rotated(0, 1) == 2.0f);
        CHECK(rotated(1, 0) == 3.0f);
        CHECK(rotated(1, 1) == 4.0f);
        CHECK(rotated(2, 0) == 5.0f);
        CHECK(rotated(2, 1) == 6.0f);

        // But the RAW MEMORY should be rearranged for column-major
        // axis::row uses column-major: columns stored contiguously
        // Expected memory: [1, 4, 2, 5, 3, 6] (col 0: [1,4], col 1: [2,5], col 2: [3,6])
        auto raw = rotated.raw();
        CHECK(raw[0] == 1.0f); // Col 0, Row 0
        CHECK(raw[1] == 3.0f); // Col 0, Row 1
        CHECK(raw[2] == 5.0f); // Col 1, Row 0
        CHECK(raw[3] == 2.0f); // Col 1, Row 1
        CHECK(raw[4] == 4.0f); // Col 2, Row 0
        CHECK(raw[5] == 6.0f); // Col 2, Row 1
    }

    SECTION("2x3 axis::row to axis::col memory rotation")
    {
        // Create a 2x3 axis::row block (column-major storage)
        simd::block<float, 2, 3, axis::row> original{ { 1.0f, 2.0f, 3.0f }, { 4.0f, 5.0f, 6.0f } };

        // Rotate memory to axis::col (row-major storage)
        auto rotated = simd::transpose_block_memory(original);
        static_assert(std::same_as<decltype(rotated), simd::block<float, 2, 3, axis::col>>);

        // The LOGICAL values should remain the same
        CHECK(rotated(0, 0) == 1.0f); // (0,0) should still be 10
        CHECK(rotated(1, 0) == 4.0f); // (0,1) should still be 2
        CHECK(rotated(0, 1) == 2.0f); // (0,2) should still be 3
        CHECK(rotated(1, 1) == 5.0f); // (1,0) should still be 4
        CHECK(rotated(0, 2) == 3.0f); // (1,1) should still be 5
        CHECK(rotated(1, 2) == 6.0f); // (1,2) should still be 6

        // But the RAW MEMORY should be rearranged for row-major
        // axis::col uses row-major: rows stored contiguously
        // Expected memory: [1, 2, 3, 4, 5, 6] (row 0: [1,2,3], row 1: [4,5,6])
        auto raw = rotated.raw();
        CHECK(raw[0] == 1.0f); // Row 0, Col 0
        CHECK(raw[1] == 2.0f); // Row 0, Col 1
        CHECK(raw[2] == 3.0f); // Row 0, Col 2
        CHECK(raw[3] == 4.0f); // Row 1, Col 0
        CHECK(raw[4] == 5.0f); // Row 1, Col 1
        CHECK(raw[5] == 6.0f); // Row 1, Col 2
    }

    SECTION("Test via opposite-axis constructor")
    {
        // Create axis::col block
        simd::block<float, 2, 3, axis::col> col_block{ { 1.0f, 2.0f, 3.0f }, { 4.0f, 5.0f, 6.0f } };

        // Convert to axis::row via constructor (should use transpose_vector)
        simd::block<float, 2, 3, axis::row> row_block{ col_block };

        // Logical values should be preserved
        CHECK(row_block(0, 0) == 1.0f);
        CHECK(row_block(0, 1) == 2.0f);
        CHECK(row_block(0, 2) == 3.0f);
        CHECK(row_block(1, 0) == 4.0f);
        CHECK(row_block(1, 1) == 5.0f);
        CHECK(row_block(1, 2) == 6.0f);

        // Now test transpose_block_memory should produce same result
        auto memory_rotated = simd::transpose_block_memory(col_block);

        // Should have same logical values as constructor version
        CHECK(memory_rotated(0, 0) == row_block(0, 0));
        CHECK(memory_rotated(0, 1) == row_block(0, 1));
        CHECK(memory_rotated(0, 2) == row_block(0, 2));
        CHECK(memory_rotated(1, 0) == row_block(1, 0));
        CHECK(memory_rotated(1, 1) == row_block(1, 1));
        CHECK(memory_rotated(1, 2) == row_block(1, 2));

        // Should have same raw memory layout
        auto constructor_raw = row_block.raw();
        auto function_raw    = memory_rotated.raw();
        for (size_t i = 0; i < 6; ++i)
        {
            CHECK(constructor_raw[i] == function_raw[i]);
        }
    }
}