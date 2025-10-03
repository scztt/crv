#include "basic_types.hpp"
#include <catch2/catch_test_macros.hpp>

// ==============================================================================
//                            CONSTRUCTOR TESTS
// ==============================================================================

TEST_CASE("simd_block constructors", "[simd_block][constructors]") {
    
    SECTION("Default constructor") {
        simd_block<float, 2, 2, Axis::Row> block;
        REQUIRE(block.num_rows == 2);
        REQUIRE(block.num_cols == 2);
    }
    
    SECTION("Fill constructor") {
        simd_block<float, 2, 2, Axis::Row> block(3.0f);
        simd_vector<float, 4> expected{3.0f, 3.0f, 3.0f, 3.0f};
        REQUIRE(block == expected);
    }
    
    SECTION("Nested initializer list constructor - Row major") {
        simd_block<float, 2, 2, Axis::Row> block{{1.0f, 2.0f}, {3.0f, 4.0f}};
        simd_vector<float, 4> expected{1.0f, 2.0f, 3.0f, 4.0f};
        REQUIRE(block == expected);
    }
    
    SECTION("Nested initializer list constructor - Column major") {
        simd_block<float, 2, 2, Axis::Col> block{{1.0f, 2.0f}, {3.0f, 4.0f}};
        simd_vector<float, 4> expected{1.0f, 3.0f, 2.0f, 4.0f};
        REQUIRE(block == expected);
    }
    
    SECTION("Flat initializer list constructor") {
        simd_block<float, 2, 2, Axis::Row> block{1.0f, 2.0f, 3.0f, 4.0f};
        simd_vector<float, 4> expected{1.0f, 2.0f, 3.0f, 4.0f};
        REQUIRE(block == expected);
    }
    
    SECTION("1x4 block initialization") {
        simd_block<float, 1, 4, Axis::Row> block{1.0f, 2.0f, 3.0f, 4.0f};
        simd_vector<float, 4> expected{1.0f, 2.0f, 3.0f, 4.0f};
        REQUIRE(block == expected);
    }
    
    SECTION("4x1 block initialization") {
        simd_block<float, 4, 1, Axis::Col> block{1.0f, 2.0f, 3.0f, 4.0f};
        simd_vector<float, 4> expected{1.0f, 2.0f, 3.0f, 4.0f};
        REQUIRE(block == expected);
    }
}

// ==============================================================================
//                              ACCESS TESTS
// ==============================================================================

TEST_CASE("simd_block element access", "[simd_block][access]") {
    
    SECTION("Row major 2D access") {
        simd_block<float, 2, 2, Axis::Row> block{{1.0f, 2.0f}, {3.0f, 4.0f}};
        
        REQUIRE(block.at(0, 0) == 1.0f);
        REQUIRE(block.at(0, 1) == 2.0f);
        REQUIRE(block.at(1, 0) == 3.0f);
        REQUIRE(block.at(1, 1) == 4.0f);
    }
    
    SECTION("Column major 2D access") {
        simd_block<float, 2, 2, Axis::Col> block{{1.0f, 2.0f}, {3.0f, 4.0f}};
        
        REQUIRE(block.at(0, 0) == 1.0f);
        REQUIRE(block.at(0, 1) == 2.0f);
        REQUIRE(block.at(1, 0) == 3.0f);
        REQUIRE(block.at(1, 1) == 4.0f);
    }
    
    SECTION("Raw access") {
        simd_block<float, 2, 2, Axis::Row> block{1.0f, 2.0f, 3.0f, 4.0f};
        auto& raw = block.raw();
        
        REQUIRE(static_cast<float>(raw[0]) == 1.0f);
        REQUIRE(static_cast<float>(raw[1]) == 2.0f);
        REQUIRE(static_cast<float>(raw[2]) == 3.0f);
        REQUIRE(static_cast<float>(raw[3]) == 4.0f);
    }
    
    SECTION("Mutable access") {
        simd_block<float, 2, 2, Axis::Row> block{0.0f, 0.0f, 0.0f, 0.0f};
        
        block.at(0, 0) = 1.0f;
        block.at(0, 1) = 2.0f;
        block.at(1, 0) = 3.0f;
        block.at(1, 1) = 4.0f;
        
        simd_vector<float, 4> expected{1.0f, 2.0f, 3.0f, 4.0f};
        REQUIRE(block == expected);
    }
}

// ==============================================================================
//                               MATH TESTS
// ==============================================================================

TEST_CASE("simd_block math operations", "[simd_block][math]") {
    
    SECTION("Addition") {
        simd_block<float, 2, 2, Axis::Row> a{1.0f, 2.0f, 3.0f, 4.0f};
        simd_block<float, 2, 2, Axis::Row> b{5.0f, 6.0f, 7.0f, 8.0f};
        auto result = a + b;
        
        simd_vector<float, 4> expected{6.0f, 8.0f, 10.0f, 12.0f};
        REQUIRE(result == expected);
    }
    
    SECTION("Subtraction") {
        simd_block<float, 2, 2, Axis::Row> a{5.0f, 6.0f, 7.0f, 8.0f};
        simd_block<float, 2, 2, Axis::Row> b{1.0f, 2.0f, 3.0f, 4.0f};
        auto result = a - b;
        
        simd_vector<float, 4> expected{4.0f, 4.0f, 4.0f, 4.0f};
        REQUIRE(result == expected);
    }
    
    SECTION("Multiplication") {
        simd_block<float, 2, 2, Axis::Row> a{2.0f, 3.0f, 4.0f, 5.0f};
        simd_block<float, 2, 2, Axis::Row> b{2.0f, 2.0f, 2.0f, 2.0f};
        auto result = a * b;
        
        simd_vector<float, 4> expected{4.0f, 6.0f, 8.0f, 10.0f};
        REQUIRE(result == expected);
    }
    
    SECTION("Division") {
        simd_block<float, 2, 2, Axis::Row> a{8.0f, 6.0f, 4.0f, 2.0f};
        simd_block<float, 2, 2, Axis::Row> b{2.0f, 2.0f, 2.0f, 2.0f};
        auto result = a / b;
        
        simd_vector<float, 4> expected{4.0f, 3.0f, 2.0f, 1.0f};
        REQUIRE(result == expected);
    }
    
    SECTION("Compound assignment operators") {
        simd_block<float, 2, 2, Axis::Row> a{1.0f, 2.0f, 3.0f, 4.0f};
        simd_block<float, 2, 2, Axis::Row> b{1.0f, 1.0f, 1.0f, 1.0f};
        
        a += b;
        simd_vector<float, 4> expected1{2.0f, 3.0f, 4.0f, 5.0f};
        REQUIRE(a == expected1);
        
        a -= b;
        simd_vector<float, 4> expected2{1.0f, 2.0f, 3.0f, 4.0f};
        REQUIRE(a == expected2);
        
        a *= b;
        simd_vector<float, 4> expected3{1.0f, 2.0f, 3.0f, 4.0f};
        REQUIRE(a == expected3);
    }
}

// ==============================================================================
//                            TRANSPOSE TESTS
// ==============================================================================

TEST_CASE("simd_block transpose operations", "[simd_block][transpose]") {
    
    SECTION("2x2 transpose - optimized vs reference") {
        simd_block<float, 2, 2, Axis::Row> block{{1.0f, 2.0f}, {3.0f, 4.0f}};
        
        auto optimized = simd_transpose_block(block);
        auto reference = simd_transpose_block_reference(block);
        
        REQUIRE(optimized == reference);
        
        simd_vector<float, 4> expected{1.0f, 3.0f, 2.0f, 4.0f};
        REQUIRE(optimized == expected);
    }
    
    SECTION("4x4 transpose - optimized vs reference") {
        simd_block<float, 4, 4, Axis::Row> block{
            1.0f, 2.0f, 3.0f, 4.0f,
            5.0f, 6.0f, 7.0f, 8.0f,
            9.0f, 10.0f, 11.0f, 12.0f,
            13.0f, 14.0f, 15.0f, 16.0f
        };
        
        auto optimized = simd_transpose_block(block);
        auto reference = simd_transpose_block_reference(block);
        
        REQUIRE(optimized == reference);
        
        simd_vector<float, 16> expected{
            1.0f, 5.0f, 9.0f, 13.0f,
            2.0f, 6.0f, 10.0f, 14.0f,
            3.0f, 7.0f, 11.0f, 15.0f,
            4.0f, 8.0f, 12.0f, 16.0f
        };
        REQUIRE(optimized == expected);
    }
    
    SECTION("Flop constructor (transpose during construction)") {
        simd_block<float, 2, 2, Axis::Row> source{{1.0f, 2.0f}, {3.0f, 4.0f}};
        simd_block<float, 2, 2, Axis::Col> flop(source);
        
        simd_vector<float, 4> expected{1.0f, 3.0f, 2.0f, 4.0f};
        REQUIRE(flop == expected);
    }
}

// ==============================================================================
//                          CONCATENATION TESTS
// ==============================================================================

TEST_CASE("simd_block concatenation operations", "[simd_block][concatenation]") {
    
    SECTION("Horizontal concatenation - optimized vs reference") {
        simd_block<float, 2, 2, Axis::Row> left{{1.0f, 2.0f}, {3.0f, 4.0f}};
        simd_block<float, 2, 2, Axis::Row> right{{5.0f, 6.0f}, {7.0f, 8.0f}};
        
        auto optimized = simd_hcat(left, right);
        auto reference = simd_hcat_reference(left, right);
        
        REQUIRE(optimized == reference);
        
        simd_vector<float, 8> expected{1.0f, 2.0f, 5.0f, 6.0f, 3.0f, 4.0f, 7.0f, 8.0f};
        REQUIRE(optimized == expected);
    }
    
    SECTION("Vertical concatenation - optimized vs reference") {
        simd_block<float, 2, 2, Axis::Row> top{{1.0f, 2.0f}, {3.0f, 4.0f}};
        simd_block<float, 2, 2, Axis::Row> bottom{{5.0f, 6.0f}, {7.0f, 8.0f}};
        
        auto optimized = simd_vcat(top, bottom);
        auto reference = simd_vcat_reference(top, bottom);
        
        REQUIRE(optimized == reference);
        
        simd_vector<float, 8> expected{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
        REQUIRE(optimized == expected);
    }
    
    SECTION("1x4 horizontal concatenation") {
        simd_block<float, 1, 2, Axis::Row> left{1.0f, 2.0f};
        simd_block<float, 1, 2, Axis::Row> right{3.0f, 4.0f};
        
        auto result = simd_hcat(left, right);
        simd_vector<float, 4> expected{1.0f, 2.0f, 3.0f, 4.0f};
        REQUIRE(result == expected);
    }
    
    SECTION("4x1 vertical concatenation") {
        simd_block<float, 2, 1, Axis::Col> top{1.0f, 2.0f};
        simd_block<float, 2, 1, Axis::Col> bottom{3.0f, 4.0f};
        
        auto result = simd_vcat(top, bottom);
        simd_vector<float, 4> expected{1.0f, 2.0f, 3.0f, 4.0f};
        REQUIRE(result == expected);
    }
}

// ==============================================================================
//                              SLICE TESTS
// ==============================================================================

TEST_CASE("simd_block slice operations", "[simd_block][slice]") {
    
    SECTION("2x2 slice from 4x4 - optimized vs reference") {
        simd_block<float, 4, 4, Axis::Row> block{
            1.0f, 2.0f, 3.0f, 4.0f,
            5.0f, 6.0f, 7.0f, 8.0f,
            9.0f, 10.0f, 11.0f, 12.0f,
            13.0f, 14.0f, 15.0f, 16.0f
        };
        
        auto optimized = simd_slice<float, 4, 4, 2, 2, Axis::Row>(block, 1, 1);
        auto reference = simd_slice_reference<float, 4, 4, 2, 2, Axis::Row>(block, 1, 1);
        
        REQUIRE(optimized == reference);
        
        simd_vector<float, 4> expected{6.0f, 7.0f, 10.0f, 11.0f};
        REQUIRE(optimized == expected);
    }
    
    SECTION("1x4 slice from 4x4") {
        simd_block<float, 4, 4, Axis::Row> block{
            1.0f, 2.0f, 3.0f, 4.0f,
            5.0f, 6.0f, 7.0f, 8.0f,
            9.0f, 10.0f, 11.0f, 12.0f,
            13.0f, 14.0f, 15.0f, 16.0f
        };
        
        auto slice = simd_slice<float, 4, 4, 1, 4, Axis::Row>(block, 2, 0);
        simd_vector<float, 4> expected{9.0f, 10.0f, 11.0f, 12.0f};
        REQUIRE(slice == expected);
    }
    
    SECTION("4x1 slice from 4x4") {
        simd_block<float, 4, 4, Axis::Row> block{
            1.0f, 2.0f, 3.0f, 4.0f,
            5.0f, 6.0f, 7.0f, 8.0f,
            9.0f, 10.0f, 11.0f, 12.0f,
            13.0f, 14.0f, 15.0f, 16.0f
        };
        
        auto slice = simd_slice<float, 4, 4, 4, 1, Axis::Row>(block, 0, 2);
        simd_vector<float, 4> expected{3.0f, 7.0f, 11.0f, 15.0f};
        REQUIRE(slice == expected);
    }
}

// ==============================================================================
//                         COMPREHENSIVE OPERATION TESTS
// ==============================================================================

TEST_CASE("Combined operations test", "[simd_block][comprehensive]") {
    
    SECTION("Complex transformation pipeline") {
        // Start with a 4x4 block
        simd_block<float, 4, 4, Axis::Row> original{
            1.0f, 2.0f, 3.0f, 4.0f,
            5.0f, 6.0f, 7.0f, 8.0f,
            9.0f, 10.0f, 11.0f, 12.0f,
            13.0f, 14.0f, 15.0f, 16.0f
        };
        
        // Extract top-left 2x2
        auto quad1 = simd_slice<float, 4, 4, 2, 2, Axis::Row>(original, 0, 0);
        
        // Transpose it
        auto transposed = simd_transpose_block(quad1);
        
        // Create expected result
        simd_vector<float, 4> expected{1.0f, 5.0f, 2.0f, 6.0f};
        REQUIRE(transposed == expected);
    }
    
    SECTION("Math operations on slices") {
        simd_block<float, 4, 4, Axis::Row> block{
            1.0f, 2.0f, 3.0f, 4.0f,
            5.0f, 6.0f, 7.0f, 8.0f,
            9.0f, 10.0f, 11.0f, 12.0f,
            13.0f, 14.0f, 15.0f, 16.0f
        };
        
        auto top_row = simd_slice<float, 4, 4, 1, 4, Axis::Row>(block, 0, 0);
        auto bottom_row = simd_slice<float, 4, 4, 1, 4, Axis::Row>(block, 3, 0);
        
        auto sum = top_row + bottom_row;
        simd_vector<float, 4> expected{14.0f, 16.0f, 18.0f, 20.0f};
        REQUIRE(sum == expected);
    }
}

// ==============================================================================
//                           DOUBLE PRECISION TESTS
// ==============================================================================

TEST_CASE("simd_block double constructors", "[simd_block][double][constructors]") {
    
    SECTION("Fill constructor") {
        simd_block<double, 2, 2, Axis::Row> block(3.14);
        simd_vector<double, 4> expected{3.14, 3.14, 3.14, 3.14};
        REQUIRE(block == expected);
    }
    
    SECTION("Nested initializer list constructor - Row major") {
        simd_block<double, 2, 2, Axis::Row> block{{1.5, 2.5}, {3.5, 4.5}};
        simd_vector<double, 4> expected{1.5, 2.5, 3.5, 4.5};
        REQUIRE(block == expected);
    }
    
    SECTION("Nested initializer list constructor - Column major") {
        simd_block<double, 2, 2, Axis::Col> block{{1.5, 2.5}, {3.5, 4.5}};
        simd_vector<double, 4> expected{1.5, 3.5, 2.5, 4.5};
        REQUIRE(block == expected);
    }
}

TEST_CASE("simd_block double element access", "[simd_block][double][access]") {
    
    SECTION("Row major 2D access") {
        simd_block<double, 2, 2, Axis::Row> block{{1.1, 2.2}, {3.3, 4.4}};
        
        REQUIRE(block.at(0, 0) == 1.1);
        REQUIRE(block.at(0, 1) == 2.2);
        REQUIRE(block.at(1, 0) == 3.3);
        REQUIRE(block.at(1, 1) == 4.4);
    }
    
    SECTION("Mutable access") {
        simd_block<double, 2, 2, Axis::Row> block{0.0, 0.0, 0.0, 0.0};
        
        block.at(0, 0) = 1.1;
        block.at(0, 1) = 2.2;
        block.at(1, 0) = 3.3;
        block.at(1, 1) = 4.4;
        
        simd_vector<double, 4> expected{1.1, 2.2, 3.3, 4.4};
        REQUIRE(block == expected);
    }
}

TEST_CASE("simd_block double math operations", "[simd_block][double][math]") {
    
    SECTION("Addition") {
        simd_block<double, 2, 2, Axis::Row> a{1.5, 2.5, 3.5, 4.5};
        simd_block<double, 2, 2, Axis::Row> b{0.5, 0.5, 0.5, 0.5};
        auto result = a + b;
        
        simd_vector<double, 4> expected{2.0, 3.0, 4.0, 5.0};
        REQUIRE(result == expected);
    }
    
    SECTION("Multiplication") {
        simd_block<double, 2, 2, Axis::Row> a{2.0, 3.0, 4.0, 5.0};
        simd_block<double, 2, 2, Axis::Row> b{2.0, 2.0, 2.0, 2.0};
        auto result = a * b;
        
        simd_vector<double, 4> expected{4.0, 6.0, 8.0, 10.0};
        REQUIRE(result == expected);
    }
}

TEST_CASE("simd_block double transpose operations", "[simd_block][double][transpose]") {
    
    SECTION("2x2 transpose - optimized vs reference") {
        simd_block<double, 2, 2, Axis::Row> block{{1.1, 2.2}, {3.3, 4.4}};
        
        auto optimized = simd_transpose_block(block);
        auto reference = simd_transpose_block_reference(block);
        
        REQUIRE(optimized == reference);
        
        simd_vector<double, 4> expected{1.1, 3.3, 2.2, 4.4};
        REQUIRE(optimized == expected);
    }
    
    SECTION("Flop constructor (transpose during construction)") {
        simd_block<double, 2, 2, Axis::Row> source{{1.1, 2.2}, {3.3, 4.4}};
        simd_block<double, 2, 2, Axis::Col> flop(source);
        
        simd_vector<double, 4> expected{1.1, 3.3, 2.2, 4.4};
        REQUIRE(flop == expected);
    }
}

TEST_CASE("simd_block double concatenation operations", "[simd_block][double][concatenation]") {
    
    SECTION("Horizontal concatenation 2x1 + 2x1 -> 2x2") {
        simd_block<double, 2, 1, Axis::Row> left{1.5, 3.5};
        simd_block<double, 2, 1, Axis::Row> right{2.5, 4.5};
        
        auto optimized = simd_hcat(left, right);
        auto reference = simd_hcat_reference(left, right);
        
        REQUIRE(optimized == reference);
        
        simd_vector<double, 4> expected{1.5, 2.5, 3.5, 4.5};
        REQUIRE(optimized == expected);
    }
    
    SECTION("Vertical concatenation 1x2 + 1x2 -> 2x2") {
        simd_block<double, 1, 2, Axis::Col> top{1.5, 2.5};
        simd_block<double, 1, 2, Axis::Col> bottom{3.5, 4.5};
        
        auto optimized = simd_vcat(top, bottom);
        auto reference = simd_vcat_reference(top, bottom);
        
        REQUIRE(optimized == reference);
        
        simd_vector<double, 4> expected{1.5, 3.5, 2.5, 4.5};
        REQUIRE(optimized == expected);
    }
}

TEST_CASE("simd_block double slice operations", "[simd_block][double][slice]") {
    
    SECTION("1x2 slice from 2x2 - optimized vs reference") {
        simd_block<double, 2, 2, Axis::Row> block{
            1.1, 2.2, 3.3, 4.4
        };
        
        auto optimized = simd_slice<double, 2, 2, 1, 2, Axis::Row>(block, 0, 0);
        auto reference = simd_slice_reference<double, 2, 2, 1, 2, Axis::Row>(block, 0, 0);
        
        REQUIRE(optimized == reference);
        
        simd_vector<double, 2> expected{1.1, 2.2};
        REQUIRE(optimized == expected);
    }
    
    SECTION("Second row slice") {
        simd_block<double, 2, 2, Axis::Row> block{
            1.1, 2.2, 3.3, 4.4
        };
        
        auto slice = simd_slice<double, 2, 2, 1, 2, Axis::Row>(block, 1, 0);
        simd_vector<double, 2> expected{3.3, 4.4};
        REQUIRE(slice == expected);
    }
}

TEST_CASE("simd_block double comprehensive test", "[simd_block][double][comprehensive]") {
    
    SECTION("Complex transformation pipeline") {
        // Start with a 2x2 block
        simd_block<double, 2, 2, Axis::Row> original{
            1.0, 2.0, 3.0, 4.0
        };
        
        // Transpose it
        auto transposed = simd_transpose_block(original);
        
        // Extract first row
        auto first_row = simd_slice<double, 2, 2, 1, 2, Axis::Col>(transposed, 0, 0);
        
        // Create expected result: transposed is [1.0, 3.0, 2.0, 4.0] in col-major
        // First row extraction should give [1.0, 2.0] 
        simd_vector<double, 2> expected{1.0, 2.0};
        REQUIRE(first_row == expected);
    }
}

// ==============================================================================
//                    DIRECT FUNCTION COMPARISON TESTS
// ==============================================================================

TEST_CASE("Direct function comparisons - optimized vs reference", "[simd_block][function_comparison]") {
    
    SECTION("simd_transpose_block vs simd_transpose_block_reference - float 2x2") {
        simd_block<float, 2, 2, Axis::Row> block{{1.0f, 2.0f}, {3.0f, 4.0f}};
        
        auto optimized = simd_transpose_block(block);
        auto reference = simd_transpose_block_reference(block);
        
        REQUIRE(optimized == reference);
    }
    
    SECTION("simd_transpose_block vs simd_transpose_block_reference - double 2x2") {
        simd_block<double, 2, 2, Axis::Row> block{{1.1, 2.2}, {3.3, 4.4}};
        
        auto optimized = simd_transpose_block(block);
        auto reference = simd_transpose_block_reference(block);
        
        REQUIRE(optimized == reference);
    }
    
    SECTION("simd_hcat vs simd_hcat_reference - float 2x2") {
        simd_block<float, 2, 2, Axis::Row> left{{1.0f, 2.0f}, {3.0f, 4.0f}};
        simd_block<float, 2, 2, Axis::Row> right{{5.0f, 6.0f}, {7.0f, 8.0f}};
        
        auto optimized = simd_hcat(left, right);
        auto reference = simd_hcat_reference(left, right);
        
        REQUIRE(optimized == reference);
    }
    
    SECTION("simd_hcat vs simd_hcat_reference - double 2x1") {
        simd_block<double, 2, 1, Axis::Row> left{1.5, 3.5};
        simd_block<double, 2, 1, Axis::Row> right{2.5, 4.5};
        
        auto optimized = simd_hcat(left, right);
        auto reference = simd_hcat_reference(left, right);
        
        REQUIRE(optimized == reference);
    }
    
    SECTION("simd_vcat vs simd_vcat_reference - float 2x2") {
        simd_block<float, 2, 2, Axis::Row> top{{1.0f, 2.0f}, {3.0f, 4.0f}};
        simd_block<float, 2, 2, Axis::Row> bottom{{5.0f, 6.0f}, {7.0f, 8.0f}};
        
        auto optimized = simd_vcat(top, bottom);
        auto reference = simd_vcat_reference(top, bottom);
        
        REQUIRE(optimized == reference);
    }
    
    SECTION("simd_vcat vs simd_vcat_reference - double 1x2") {
        simd_block<double, 1, 2, Axis::Col> top{1.5, 2.5};
        simd_block<double, 1, 2, Axis::Col> bottom{3.5, 4.5};
        
        auto optimized = simd_vcat(top, bottom);
        auto reference = simd_vcat_reference(top, bottom);
        
        REQUIRE(optimized == reference);
    }
    
    SECTION("simd_slice vs simd_slice_reference - float 4x4 -> 2x2") {
        simd_block<float, 4, 4, Axis::Row> block{
            1.0f, 2.0f, 3.0f, 4.0f,
            5.0f, 6.0f, 7.0f, 8.0f,
            9.0f, 10.0f, 11.0f, 12.0f,
            13.0f, 14.0f, 15.0f, 16.0f
        };
        
        auto optimized = simd_slice<float, 4, 4, 2, 2, Axis::Row>(block, 1, 1);
        auto reference = simd_slice_reference<float, 4, 4, 2, 2, Axis::Row>(block, 1, 1);
        
        REQUIRE(optimized == reference);
    }
    
    SECTION("simd_slice vs simd_slice_reference - double 2x2 -> 1x2") {
        simd_block<double, 2, 2, Axis::Row> block{1.1, 2.2, 3.3, 4.4};
        
        auto optimized = simd_slice<double, 2, 2, 1, 2, Axis::Row>(block, 0, 0);
        auto reference = simd_slice_reference<double, 2, 2, 1, 2, Axis::Row>(block, 0, 0);
        
        REQUIRE(optimized == reference);
    }
}