#include "simd/block.hpp"
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <util/iterate.hpp>

#include <array>
#include <cmath>

using namespace Catch::Matchers;

TEST_CASE("Iteration Utilities - Basic block Operations")
{
    using namespace simd;

    SECTION("Coordinate Math Fill")
    {
        block<int, 2, 3, axis::row> coord_block;
        iterated_call<2, 3>(
            [&](auto i, auto j)
            {
                coord_block.set(i, j, static_cast<int>(i * 10 + j));
            });

        // Verify the pattern: {{0, 1, 2}, {10, 11, 12}}
        REQUIRE(coord_block.at(0, 0) == 0);
        REQUIRE(coord_block.at(0, 1) == 1);
        REQUIRE(coord_block.at(0, 2) == 2);
        REQUIRE(coord_block.at(1, 0) == 10);
        REQUIRE(coord_block.at(1, 1) == 11);
        REQUIRE(coord_block.at(1, 2) == 12);
    }

    SECTION("Identity Matrix")
    {
        block<int, 2, 2, axis::row> identity_2x2;
        iterated_call<2, 2>(
            [&](auto i, auto j)
            {
                identity_2x2.set(i, j, (i == j) ? 1 : 0);
            });

        // Verify identity pattern: {{1, 0}, {0, 1}}
        REQUIRE(identity_2x2.at(0, 0) == 1);
        REQUIRE(identity_2x2.at(0, 1) == 0);
        REQUIRE(identity_2x2.at(1, 0) == 0);
        REQUIRE(identity_2x2.at(1, 1) == 1);
    }

    SECTION("Powers of 2")
    {
        block<int, 1, 4, axis::col> powers_block;
        iterated_call<1, 4>(
            [&](auto i, auto j)
            {
                powers_block.set(i, j, 1 << (i + j));
            });

        // Verify powers: {1, 2, 4, 8}
        REQUIRE(powers_block.at(0, 0) == 1);
        REQUIRE(powers_block.at(0, 1) == 2);
        REQUIRE(powers_block.at(0, 2) == 4);
        REQUIRE(powers_block.at(0, 3) == 8);
    }

    SECTION("Transpose Pattern")
    {
        block<int, 3, 2, axis::row> transpose_pattern;
        iterated_call<3, 2>(
            [&](auto i, auto j)
            {
                transpose_pattern.set(i, j, static_cast<int>(j * 3 + i));
            });

        // Verify column-major fill: {{0, 3}, {1, 4}, {2, 5}}
        REQUIRE(transpose_pattern.at(0, 0) == 0);
        REQUIRE(transpose_pattern.at(0, 1) == 3);
        REQUIRE(transpose_pattern.at(1, 0) == 1);
        REQUIRE(transpose_pattern.at(1, 1) == 4);
        REQUIRE(transpose_pattern.at(2, 0) == 2);
        REQUIRE(transpose_pattern.at(2, 1) == 5);
    }

    SECTION("Value Duplication")
    {
        block<int, 3, 1, axis::row> duplicated_row;
        iterated_call<3, 1>(
            [&](auto i, auto j)
            {
                duplicated_row.set(i, j, 42);
            });

        // Verify all values are 42: {{42}, {42}, {42}}
        REQUIRE(duplicated_row.at(0, 0) == 42);
        REQUIRE(duplicated_row.at(1, 0) == 42);
        REQUIRE(duplicated_row.at(2, 0) == 42);
    }
}

TEST_CASE("Iteration Utilities - Pattern Generation")
{
    using namespace simd;

    SECTION("Checkerboard Pattern")
    {
        block<int, 4, 4, axis::row> checkerboard;
        iterated_call<4, 4>(
            [&](auto i, auto j)
            {
                checkerboard.set(i, j, ((i + j) % 2 == 0) ? 1 : 0);
            });

        // Verify checkerboard pattern
        REQUIRE(checkerboard.at(0, 0) == 1); // (0+0)%2 == 0
        REQUIRE(checkerboard.at(0, 1) == 0); // (0+1)%2 == 1
        REQUIRE(checkerboard.at(1, 0) == 0); // (1+0)%2 == 1
        REQUIRE(checkerboard.at(1, 1) == 1); // (1+1)%2 == 0
    }

    SECTION("Horizontal Gradient")
    {
        block<double, 2, 4, axis::col> h_gradient;
        iterated_call<2, 4>(
            [&](auto i, auto j)
            {
                h_gradient.set(i, j, static_cast<double>(j) / 3.0);
            });

        // Verify gradient: {{0.0, 0.33, 0.67, 1.0}, {0.0, 0.33, 0.67, 1.0}}
        REQUIRE_THAT(h_gradient.at(0, 0), WithinAbs(0.0, 1e-10));
        REQUIRE_THAT(h_gradient.at(0, 1), WithinAbs(1.0 / 3.0, 1e-10));
        REQUIRE_THAT(h_gradient.at(0, 2), WithinAbs(2.0 / 3.0, 1e-10));
        REQUIRE_THAT(h_gradient.at(0, 3), WithinAbs(1.0, 1e-10));
        REQUIRE_THAT(h_gradient.at(1, 0), WithinAbs(0.0, 1e-10));
        REQUIRE_THAT(h_gradient.at(1, 3), WithinAbs(1.0, 1e-10));
    }

    SECTION("Distance from Center")
    {
        block<double, 3, 3, axis::row> distance_block;
        iterated_call<3, 3>(
            [&](auto i, auto j)
            {
                double di = static_cast<double>(i) - 1.0; // Center at (1,1)
                double dj = static_cast<double>(j) - 1.0;
                distance_block.set(i, j, di * di + dj * dj);
            });

        // Verify distances (squared)
        REQUIRE_THAT(distance_block.at(1, 1), WithinAbs(0.0, 1e-10)); // Center
        REQUIRE_THAT(distance_block.at(0, 1), WithinAbs(1.0, 1e-10)); // Above center
        REQUIRE_THAT(distance_block.at(1, 0), WithinAbs(1.0, 1e-10)); // Left of center
        REQUIRE_THAT(distance_block.at(0, 0), WithinAbs(2.0, 1e-10)); // Diagonal
    }

    SECTION("Binary Pattern")
    {
        block<int, 4, 8, axis::col> binary_pattern;
        iterated_call<4, 8>(
            [&](auto i, auto j)
            {
                binary_pattern.set(i, j, (i & j) ? 1 : 0);
            });

        // Verify some bitwise AND results
        REQUIRE(binary_pattern.at(0, 0) == 0); // 0 & 0 = 0
        REQUIRE(binary_pattern.at(1, 1) == 1); // 1 & 1 = 1
        REQUIRE(binary_pattern.at(2, 1) == 0); // 2 & 1 = 0
        REQUIRE(binary_pattern.at(3, 2) == 1); // 3 & 2 = 2 (non-zero)
    }

    SECTION("Modular Arithmetic Pattern")
    {
        block<int, 6, 6, axis::row> mod_pattern;
        iterated_call<6, 6>(
            [&](auto i, auto j)
            {
                mod_pattern.set(i, j, static_cast<int>((i + 2 * j) % 5));
            });

        // Verify some modular arithmetic results
        REQUIRE(mod_pattern.at(0, 0) == 0); // (0 + 2*0) % 5 = 0
        REQUIRE(mod_pattern.at(1, 1) == 3); // (1 + 2*1) % 5 = 3
        REQUIRE(mod_pattern.at(2, 2) == 1); // (2 + 2*2) % 5 = 1
    }
}

TEST_CASE("Iteration Utilities - Advanced Operations")
{
    using namespace simd;

    SECTION("3D Volume Operations")
    {
        block<int, 8, 1, axis::row> volume_slice;
        iterated_call<2, 2, 2>(
            [&](auto x, auto y, auto z)
            {
                size_t flat_index = x * 4 + y * 2 + z;
                if (flat_index < 8)
                {
                    volume_slice.set(flat_index, 0, static_cast<int>(x * 100 + y * 10 + z));
                }
            });

        // Verify 3D to 1D flattening
        REQUIRE(volume_slice.at(0, 0) == 0); // x=0, y=0, z=0
        REQUIRE(volume_slice.at(1, 0) == 1); // x=0, y=0, z=1
        REQUIRE(volume_slice.at(2, 0) == 10); // x=0, y=1, z=0
        REQUIRE(volume_slice.at(4, 0) == 100); // x=1, y=0, z=0
    }

    SECTION("Matrix Transpose")
    {
        block<int, 3, 3, axis::row> original_matrix;
        block<int, 3, 3, axis::row> transposed_matrix;

        // Fill original matrix
        iterated_call<3, 3>(
            [&](auto i, auto j)
            {
                original_matrix.set(i, j, static_cast<int>(i * 3 + j));
            });

        // Transpose it
        iterated_call<3, 3>(
            [&](auto i, auto j)
            {
                transposed_matrix.set(i, j, original_matrix.at(j, i));
            });

        // Verify transpose
        REQUIRE(original_matrix.at(0, 1) == transposed_matrix.at(1, 0));
        REQUIRE(original_matrix.at(1, 2) == transposed_matrix.at(2, 1));
        REQUIRE(original_matrix.at(2, 0) == transposed_matrix.at(0, 2));
    }

    SECTION("Gaussian Kernel Generation")
    {
        block<double, 3, 3, axis::row> gaussian_kernel;
        iterated_call<3, 3>(
            [&](auto i, auto j)
            {
                double x     = static_cast<double>(i) - 1.0; // Center at (1,1)
                double y     = static_cast<double>(j) - 1.0;
                double sigma = 1.0;
                double value = std::exp(-(x * x + y * y) / (2.0 * sigma * sigma));
                gaussian_kernel.set(i, j, value);
            });

        // Verify center has maximum value
        double center_val = gaussian_kernel.at(1, 1);
        REQUIRE(center_val > gaussian_kernel.at(0, 0)); // Center > corner
        REQUIRE(center_val > gaussian_kernel.at(0, 1)); // Center > edge
        REQUIRE_THAT(center_val, WithinAbs(1.0, 1e-10)); // Center should be ~1.0
    }

    SECTION("Spiral Pattern with Lookup")
    {
        block<int, 4, 4, axis::row> spiral_pattern;
        constexpr std::array<int, 16> spiral_order = { 5, 4, 3, 2, 6, 15, 14, 1, 7, 12, 13, 0, 8, 9, 10, 11 };

        iterated_call<4, 4>(
            [&](auto i, auto j)
            {
                size_t index = i * 4 + j;
                spiral_pattern.set(i, j, spiral_order[index]);
            });

        // Verify some spiral pattern values
        REQUIRE(spiral_pattern.at(0, 0) == 5);
        REQUIRE(spiral_pattern.at(0, 3) == 2);
        REQUIRE(spiral_pattern.at(2, 3) == 0);
        REQUIRE(spiral_pattern.at(3, 2) == 10);
    }
}

TEST_CASE("Iteration Utilities - iterated_nested for block Construction")
{
    using namespace simd;

    SECTION("Simple Value Construction")
    {
        // Use iterated_nested to construct a block with simple values
        auto coord_block = iterated_make<block<int, 2, 3, axis::row>, 2, 3>(
            []<size_t I, size_t J>()
            {
                return static_cast<int>(I * 10 + J);
            });

        // Verify the pattern: {{0, 1, 2}, {10, 11, 12}}
        REQUIRE(coord_block.at(0, 0) == 0);
        REQUIRE(coord_block.at(0, 1) == 1);
        REQUIRE(coord_block.at(0, 2) == 2);
        REQUIRE(coord_block.at(1, 0) == 10);
        REQUIRE(coord_block.at(1, 1) == 11);
        REQUIRE(coord_block.at(1, 2) == 12);
    }

    SECTION("Mathematical Functions")
    {
        // Create a multiplication table using iterated_nested
        auto mult_table = iterated_make<block<int, 4, 4, axis::row>, 4, 4>(
            []<size_t I, size_t J>()
            {
                return static_cast<int>((I + 1) * (J + 1));
            });

        // Verify multiplication table values
        REQUIRE(mult_table.at(0, 0) == 1); // 1 * 1
        REQUIRE(mult_table.at(0, 1) == 2); // 1 * 2
        REQUIRE(mult_table.at(1, 0) == 2); // 2 * 1
        REQUIRE(mult_table.at(2, 2) == 9); // 3 * 3
        REQUIRE(mult_table.at(3, 3) == 16); // 4 * 4
    }

    SECTION("Boolean Logic Construction")
    {
        // Create XOR truth table
        auto xor_table = iterated_make<block<int, 2, 2, axis::row>, 2, 2>(
            []<size_t I, size_t J>()
            {
                return static_cast<int>(I ^ J);
            });

        // Verify XOR truth table: {{0^0, 0^1}, {1^0, 1^1}} = {{0, 1}, {1, 0}}
        REQUIRE(xor_table.at(0, 0) == 0); // 0 ^ 0 = 0
        REQUIRE(xor_table.at(0, 1) == 1); // 0 ^ 1 = 1
        REQUIRE(xor_table.at(1, 0) == 1); // 1 ^ 0 = 1
        REQUIRE(xor_table.at(1, 1) == 0); // 1 ^ 1 = 0
    }

    SECTION("Floating Point Construction")
    {
        // Create normalized coordinate block
        auto normalized_coords = iterated_make<block<double, 3, 2, axis::col>, 3, 2>(
            []<size_t I, size_t J>()
            {
                return static_cast<double>(I) / 2.0 + static_cast<double>(J) / 1.0;
            });

        // Verify normalized values
        REQUIRE_THAT(normalized_coords.at(0, 0), WithinAbs(0.0, 1e-10)); // 0/2 + 0/1
        REQUIRE_THAT(normalized_coords.at(0, 1), WithinAbs(1.0, 1e-10)); // 0/2 + 1/1
        REQUIRE_THAT(normalized_coords.at(1, 0), WithinAbs(0.5, 1e-10)); // 1/2 + 0/1
        REQUIRE_THAT(normalized_coords.at(2, 1), WithinAbs(2.0, 1e-10)); // 2/2 + 1/1
    }

    SECTION("1D Sequence Construction")
    {
        // Create Fibonacci-like sequence using 1D iteration
        auto fibonacci_like = iterated_make<block<int, 1, 6, axis::col>, 1, 6>(
            []<size_t I, size_t J>()
            {
                if (J <= 1)
                    return static_cast<int>(J);
                // Simplified - just use formula instead of true Fibonacci
                return static_cast<int>(J * J - J + 1);
            });

        // Verify sequence values
        REQUIRE(fibonacci_like.at(0, 0) == 0); // J=0
        REQUIRE(fibonacci_like.at(0, 1) == 1); // J=1
        REQUIRE(fibonacci_like.at(0, 2) == 3); // J=2: 4-2+1=3
        REQUIRE(fibonacci_like.at(0, 3) == 7); // J=3: 9-3+1=7
        REQUIRE(fibonacci_like.at(0, 4) == 13); // J=4: 16-4+1=13
    }

    SECTION("Complex Pattern Construction")
    {
        // Create a complex pattern combining multiple mathematical operations
        auto complex_pattern = iterated_make<block<int, 3, 3, axis::row>, 3, 3>(
            []<size_t I, size_t J>()
            {
                return static_cast<int>((I + J) * (I + J) + (I * J) % 3);
            });

        // Verify some pattern values
        REQUIRE(complex_pattern.at(0, 0) == 0); // (0+0)^2 + (0*0)%3 = 0 + 0 = 0
        REQUIRE(complex_pattern.at(1, 1) == 5); // (1+1)^2 + (1*1)%3 = 4 + 1 = 5
        REQUIRE(complex_pattern.at(2, 1) == 11); // (2+1)^2 + (2*1)%3 = 9 + 2 = 11
        REQUIRE(complex_pattern.at(2, 2) == 17); // (2+2)^2 + (2*2)%3 = 16 + 1 = 17
    }
}