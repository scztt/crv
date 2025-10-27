#include <basic_types.hpp>

#include <array>
#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/catch_test_macros.hpp>
#include <random>

// ==============================================================================
//                           BENCHMARK TEST DATA
// ==============================================================================

template <typename T>
class AlignedBenchmarkData
{
public:
    static constexpr size_t DATA_SIZE = 256;
    static constexpr size_t ALIGNMENT = 64; // Cache line alignment

    AlignedBenchmarkData()
    {
        // Allocate aligned memory
        input_data = static_cast<T*>(std::aligned_alloc(ALIGNMENT, DATA_SIZE * sizeof(T)));

        // Fill with random data
        std::random_device rd;
        std::mt19937 gen(rd());

        if constexpr (std::is_floating_point_v<T>)
        {
            std::uniform_real_distribution<T> dis(-10.0, 10.0);
            for (size_t i = 0; i < DATA_SIZE; ++i)
            {
                input_data[i] = dis(gen);
            }
        }
        else
        {
            std::uniform_int_distribution<T> dis(-100, 100);
            for (size_t i = 0; i < DATA_SIZE; ++i)
            {
                input_data[i] = dis(gen);
            }
        }
    }

    ~AlignedBenchmarkData()
    {
        std::free(input_data);
    }

    // Get number of blocks that fit in our data
    template <size_t rows, size_t cols>
    static constexpr size_t num_blocks()
    {
        return DATA_SIZE / (rows * cols);
    }

    // Load block directly from memory
    template <size_t rows, size_t cols>
    simd::block<T, rows, cols, axis::row> load_block(size_t block_index) const
    {
        constexpr size_t block_size = rows * cols;
        size_t offset               = block_index * block_size;

        simd::vector<T, block_size> raw_data;
        for (size_t i = 0; i < block_size; ++i)
        {
            raw_data[i] = input_data[offset + i];
        }

        return simd::block<T, rows, cols, axis::row>(raw_data);
    }

    T* get_data()
    {
        return input_data;
    }

private:
    T* input_data;
};

// ==============================================================================
//                      NOINLINE BENCHMARK FUNCTIONS
// ==============================================================================

// 2x2 transpose functions
__attribute__((noinline)) auto benchmark_2x2_transpose_optimized(const AlignedBenchmarkData<float>& data, std::array<simd::block<float, 2, 2, Axis::Col>, 64>& results)
{
    constexpr size_t num_blocks = 64; // 256/4
    for (size_t i = 0; i < num_blocks; ++i)
    {
        auto block = data.load_block<2, 2>(i);
        results[i] = simd_transpose_block(block);
    }
    return results[num_blocks - 1];
}

__attribute__((noinline)) auto benchmark_2x2_transpose_reference(const AlignedBenchmarkData<float>& data, std::array<simd::block<float, 2, 2, Axis::Col>, 64>& results)
{
    constexpr size_t num_blocks = 64; // 256/4
    for (size_t i = 0; i < num_blocks; ++i)
    {
        auto block = data.load_block<2, 2>(i);
        results[i] = simd_transpose_block_reference(block);
    }
    return results[num_blocks - 1];
}

// 4x4 transpose functions
__attribute__((noinline)) auto benchmark_4x4_transpose_optimized(const AlignedBenchmarkData<float>& data, std::array<simd::block<float, 4, 4, Axis::Col>, 16>& results)
{
    constexpr size_t num_blocks = 16; // 256/16
    for (size_t i = 0; i < num_blocks; ++i)
    {
        auto block = data.load_block<4, 4>(i);
        results[i] = simd_transpose_block(block);
    }
    return results[num_blocks - 1];
}

__attribute__((noinline)) auto benchmark_4x4_transpose_reference(const AlignedBenchmarkData<float>& data, std::array<simd::block<float, 4, 4, Axis::Col>, 16>& results)
{
    constexpr size_t num_blocks = 16; // 256/16
    for (size_t i = 0; i < num_blocks; ++i)
    {
        auto block = data.load_block<4, 4>(i);
        results[i] = simd_transpose_block_reference(block);
    }
    return results[num_blocks - 1];
}

// 1x4 transpose functions
__attribute__((noinline)) auto benchmark_1x4_transpose_optimized(const AlignedBenchmarkData<float>& data, std::array<simd::block<float, 4, 1, Axis::Col>, 64>& results)
{
    constexpr size_t num_blocks = 64; // 256/4
    for (size_t i = 0; i < num_blocks; ++i)
    {
        auto block = data.load_block<1, 4>(i);
        results[i] = simd_transpose_block(block);
    }
    return results[num_blocks - 1];
}

__attribute__((noinline)) auto benchmark_1x4_transpose_reference(const AlignedBenchmarkData<float>& data, std::array<simd::block<float, 4, 1, Axis::Col>, 64>& results)
{
    constexpr size_t num_blocks = 64; // 256/4
    for (size_t i = 0; i < num_blocks; ++i)
    {
        auto block = data.load_block<1, 4>(i);
        results[i] = simd_transpose_block_reference(block);
    }
    return results[num_blocks - 1];
}

// ==============================================================================
//                         TRANSPOSE BENCHMARKS
// ==============================================================================

TEST_CASE("Transpose benchmarks - float", "[benchmark][transpose][float]")
{
    AlignedBenchmarkData<float> data;

    SECTION("2x2 transpose - process all blocks")
    {
        std::array<simd::block<float, 2, 2, Axis::Col>, 64> results;

        BENCHMARK("simd_transpose_block (optimized)")
        {
            return benchmark_2x2_transpose_optimized(data, results);
        };

        BENCHMARK("simd_transpose_block_reference")
        {
            return benchmark_2x2_transpose_reference(data, results);
        };
    }

    SECTION("4x4 transpose - process all blocks")
    {
        std::array<simd::block<float, 4, 4, Axis::Col>, 16> results;

        BENCHMARK("simd_transpose_block (optimized)")
        {
            return benchmark_4x4_transpose_optimized(data, results);
        };

        BENCHMARK("simd_transpose_block_reference")
        {
            return benchmark_4x4_transpose_reference(data, results);
        };
    }

    SECTION("1x4 transpose - process all blocks")
    {
        std::array<simd::block<float, 4, 1, Axis::Col>, 64> results;

        BENCHMARK("simd_transpose_block (optimized)")
        {
            return benchmark_1x4_transpose_optimized(data, results);
        };

        BENCHMARK("simd_transpose_block_reference")
        {
            return benchmark_1x4_transpose_reference(data, results);
        };
    }
}

TEST_CASE("Transpose benchmarks - double", "[benchmark][transpose][double]")
{
    AlignedBenchmarkData<double> data;

    SECTION("2x2 transpose - process all blocks")
    {
        constexpr size_t num_blocks = data.num_blocks<2, 2>();
        std::array<simd::block<double, 2, 2, Axis::Col>, num_blocks> results;

        BENCHMARK("simd_transpose_block (optimized)")
        {
            for (size_t i = 0; i < num_blocks; ++i)
            {
                auto block = data.load_block<2, 2>(i);
                results[i] = simd_transpose_block(block);
            }
            return results[num_blocks - 1];
        };

        BENCHMARK("simd_transpose_block_reference")
        {
            for (size_t i = 0; i < num_blocks; ++i)
            {
                auto block = data.load_block<2, 2>(i);
                results[i] = simd_transpose_block_reference(block);
            }
            return results[num_blocks - 1];
        };
    }

    SECTION("1x2 transpose - process all blocks")
    {
        constexpr size_t num_blocks = data.num_blocks<1, 2>();
        std::array<simd::block<double, 2, 1, Axis::Col>, num_blocks> results;

        BENCHMARK("simd_transpose_block (optimized)")
        {
            for (size_t i = 0; i < num_blocks; ++i)
            {
                auto block = data.load_block<1, 2>(i);
                results[i] = simd_transpose_block(block);
            }
            return results[num_blocks - 1];
        };

        BENCHMARK("simd_transpose_block_reference")
        {
            for (size_t i = 0; i < num_blocks; ++i)
            {
                auto block = data.load_block<1, 2>(i);
                results[i] = simd_transpose_block_reference(block);
            }
            return results[num_blocks - 1];
        };
    }
}

// ==============================================================================
//                      HORIZONTAL CONCATENATION BENCHMARKS
// ==============================================================================

TEST_CASE("Horizontal concatenation benchmarks - float", "[benchmark][hcat][float]")
{
    AlignedBenchmarkData<float> data;

    SECTION("2x1 + 2x1 -> 2x2 - process all block pairs")
    {
        constexpr size_t num_blocks = data.num_blocks<2, 1>() / 2; // Pairs
        std::array<simd::block<float, 2, 2, Axis::Row>, num_blocks> results;

        BENCHMARK("simd::hcat (optimized)")
        {
            for (size_t i = 0; i < num_blocks; ++i)
            {
                auto left  = data.load_block<2, 1>(i * 2);
                auto right = data.load_block<2, 1>(i * 2 + 1);
                results[i] = simd::hcat<float, 2, 1, 1, Axis::Row>(left, right);
            }
            return results[num_blocks - 1];
        };

        BENCHMARK("simd::hcat_reference")
        {
            for (size_t i = 0; i < num_blocks; ++i)
            {
                auto left  = data.load_block<2, 1>(i * 2);
                auto right = data.load_block<2, 1>(i * 2 + 1);
                results[i] = simd::hcat_reference<float, 2, 1, 1, Axis::Row>(left, right);
            }
            return results[num_blocks - 1];
        };
    }

    SECTION("1x2 + 1x2 -> 1x4 - process all block pairs")
    {
        constexpr size_t num_blocks = data.num_blocks<1, 2>() / 2; // Pairs
        std::array<simd::block<float, 1, 4, Axis::Row>, num_blocks> results;

        BENCHMARK("simd::hcat (optimized)")
        {
            for (size_t i = 0; i < num_blocks; ++i)
            {
                auto left  = data.load_block<1, 2>(i * 2);
                auto right = data.load_block<1, 2>(i * 2 + 1);
                results[i] = simd::hcat<float, 1, 2, 2, Axis::Row>(left, right);
            }
            return results[num_blocks - 1];
        };

        BENCHMARK("simd::hcat_reference")
        {
            for (size_t i = 0; i < num_blocks; ++i)
            {
                auto left  = data.load_block<1, 2>(i * 2);
                auto right = data.load_block<1, 2>(i * 2 + 1);
                results[i] = simd::hcat_reference<float, 1, 2, 2, Axis::Row>(left, right);
            }
            return results[num_blocks - 1];
        };
    }
}

TEST_CASE("Horizontal concatenation benchmarks - double", "[benchmark][hcat][double]")
{
    AlignedBenchmarkData<double> data;

    SECTION("2x1 + 2x1 -> 2x2 - process all block pairs")
    {
        constexpr size_t num_blocks = data.num_blocks<2, 1>() / 2; // Pairs
        std::array<simd::block<double, 2, 2, Axis::Row>, num_blocks> results;

        BENCHMARK("simd::hcat (optimized)")
        {
            for (size_t i = 0; i < num_blocks; ++i)
            {
                auto left  = data.load_block<2, 1>(i * 2);
                auto right = data.load_block<2, 1>(i * 2 + 1);
                results[i] = simd::hcat<double, 2, 1, 1, Axis::Row>(left, right);
            }
            return results[num_blocks - 1];
        };

        BENCHMARK("simd::hcat_reference")
        {
            for (size_t i = 0; i < num_blocks; ++i)
            {
                auto left  = data.load_block<2, 1>(i * 2);
                auto right = data.load_block<2, 1>(i * 2 + 1);
                results[i] = simd::hcat_reference<double, 2, 1, 1, Axis::Row>(left, right);
            }
            return results[num_blocks - 1];
        };
    }
}

// ==============================================================================
//                       VERTICAL CONCATENATION BENCHMARKS
// ==============================================================================

TEST_CASE("Vertical concatenation benchmarks - float", "[benchmark][vcat][float]")
{
    AlignedBenchmarkData<float> data;

    SECTION("1x2 + 1x2 -> 2x2 - process all block pairs")
    {
        constexpr size_t num_blocks = data.num_blocks<1, 2>() / 2; // Pairs
        std::array<simd::block<float, 2, 2, Axis::Row>, num_blocks> results;

        BENCHMARK("simd:vhcat (optimized)")
        {
            for (size_t i = 0; i < num_blocks; ++i)
            {
                auto top    = data.load_block<1, 2>(i * 2);
                auto bottom = data.load_block<1, 2>(i * 2 + 1);
                results[i]  = simd : vhcat<float, 1, 1, 2, Axis::Row>(top, bottom);
            }
            return results[num_blocks - 1];
        };

        BENCHMARK("simd:vhcat_reference")
        {
            for (size_t i = 0; i < num_blocks; ++i)
            {
                auto top    = data.load_block<1, 2>(i * 2);
                auto bottom = data.load_block<1, 2>(i * 2 + 1);
                results[i]  = simd : vhcat_reference<float, 1, 1, 2, Axis::Row>(top, bottom);
            }
            return results[num_blocks - 1];
        };
    }

    SECTION("2x1 + 2x1 -> 4x1 - process all block pairs")
    {
        constexpr size_t num_blocks = data.num_blocks<2, 1>() / 2; // Pairs
        std::array<simd::block<float, 4, 1, Axis::Row>, num_blocks> results;

        BENCHMARK("simd:vhcat (optimized)")
        {
            for (size_t i = 0; i < num_blocks; ++i)
            {
                auto top    = data.load_block<2, 1>(i * 2);
                auto bottom = data.load_block<2, 1>(i * 2 + 1);
                results[i]  = simd : vhcat<float, 2, 2, 1, Axis::Row>(top, bottom);
            }
            return results[num_blocks - 1];
        };

        BENCHMARK("simd:vhcat_reference")
        {
            for (size_t i = 0; i < num_blocks; ++i)
            {
                auto top    = data.load_block<2, 1>(i * 2);
                auto bottom = data.load_block<2, 1>(i * 2 + 1);
                results[i]  = simd : vhcat_reference<float, 2, 2, 1, Axis::Row>(top, bottom);
            }
            return results[num_blocks - 1];
        };
    }
}

TEST_CASE("Vertical concatenation benchmarks - double", "[benchmark][vcat][double]")
{
    AlignedBenchmarkData<double> data;

    SECTION("1x2 + 1x2 -> 2x2 - process all block pairs")
    {
        constexpr size_t num_blocks = data.num_blocks<1, 2>() / 2; // Pairs
        std::array<simd::block<double, 2, 2, Axis::Row>, num_blocks> results;

        BENCHMARK("simd:vhcat (optimized)")
        {
            for (size_t i = 0; i < num_blocks; ++i)
            {
                auto top    = data.load_block<1, 2>(i * 2);
                auto bottom = data.load_block<1, 2>(i * 2 + 1);
                results[i]  = simd : vhcat<double, 1, 1, 2, Axis::Row>(top, bottom);
            }
            return results[num_blocks - 1];
        };

        BENCHMARK("simd:vhcat_reference")
        {
            for (size_t i = 0; i < num_blocks; ++i)
            {
                auto top    = data.load_block<1, 2>(i * 2);
                auto bottom = data.load_block<1, 2>(i * 2 + 1);
                results[i]  = simd : vhcat_reference<double, 1, 1, 2, Axis::Row>(top, bottom);
            }
            return results[num_blocks - 1];
        };
    }
}

// ==============================================================================
//                             SLICE BENCHMARKS
// ==============================================================================

TEST_CASE("Slice benchmarks - float", "[benchmark][slice][float]")
{
    AlignedBenchmarkData<float> data;

    SECTION("1x2 from 2x2 - process all blocks")
    {
        constexpr size_t num_blocks = data.num_blocks<2, 2>();
        std::array<simd::block<float, 1, 2, Axis::Row>, num_blocks> results;

        BENCHMARK("simd_slice (optimized)")
        {
            for (size_t i = 0; i < num_blocks; ++i)
            {
                auto block = data.load_block<2, 2>(i);
                results[i] = simd_slice<float, 2, 2, 1, 2, Axis::Row>(block, 0, 0);
            }
            return results[num_blocks - 1];
        };

        BENCHMARK("simd_slice_reference")
        {
            for (size_t i = 0; i < num_blocks; ++i)
            {
                auto block = data.load_block<2, 2>(i);
                results[i] = simd_slice_reference<float, 2, 2, 1, 2, Axis::Row>(block, 0, 0);
            }
            return results[num_blocks - 1];
        };
    }

    SECTION("1x4 from 4x4 - process all blocks")
    {
        constexpr size_t num_blocks = data.num_blocks<4, 4>();
        std::array<simd::block<float, 1, 4, Axis::Row>, num_blocks> results;

        BENCHMARK("simd_slice (optimized)")
        {
            for (size_t i = 0; i < num_blocks; ++i)
            {
                auto block = data.load_block<4, 4>(i);
                results[i] = simd_slice<float, 4, 4, 1, 4, Axis::Row>(block, 1, 0);
            }
            return results[num_blocks - 1];
        };

        BENCHMARK("simd_slice_reference")
        {
            for (size_t i = 0; i < num_blocks; ++i)
            {
                auto block = data.load_block<4, 4>(i);
                results[i] = simd_slice_reference<float, 4, 4, 1, 4, Axis::Row>(block, 1, 0);
            }
            return results[num_blocks - 1];
        };
    }
}

TEST_CASE("Slice benchmarks - double", "[benchmark][slice][double]")
{
    AlignedBenchmarkData<double> data;

    SECTION("1x2 from 2x2 - process all blocks")
    {
        constexpr size_t num_blocks = data.num_blocks<2, 2>();
        std::array<simd::block<double, 1, 2, Axis::Row>, num_blocks> results;

        BENCHMARK("simd_slice (optimized)")
        {
            for (size_t i = 0; i < num_blocks; ++i)
            {
                auto block = data.load_block<2, 2>(i);
                results[i] = simd_slice<double, 2, 2, 1, 2, Axis::Row>(block, 0, 0);
            }
            return results[num_blocks - 1];
        };

        BENCHMARK("simd_slice_reference")
        {
            for (size_t i = 0; i < num_blocks; ++i)
            {
                auto block = data.load_block<2, 2>(i);
                results[i] = simd_slice_reference<double, 2, 2, 1, 2, Axis::Row>(block, 0, 0);
            }
            return results[num_blocks - 1];
        };
    }
}

// ==============================================================================
//                         COMPREHENSIVE PERFORMANCE TESTS
// ==============================================================================

TEST_CASE("Performance scaling benchmarks", "[benchmark][scaling]")
{
    AlignedBenchmarkData<float> data;

    SECTION("Transpose scaling comparison")
    {
        BENCHMARK("1x1 transpose optimized")
        {
            constexpr size_t num_blocks = data.num_blocks<1, 1>();
            std::array<simd::block<float, 1, 1, Axis::Col>, num_blocks> results;
            for (size_t i = 0; i < num_blocks; ++i)
            {
                auto block = data.load_block<1, 1>(i);
                results[i] = simd_transpose_block(block);
            }
            return results[num_blocks - 1];
        };

        BENCHMARK("2x2 transpose optimized")
        {
            constexpr size_t num_blocks = data.num_blocks<2, 2>();
            std::array<simd::block<float, 2, 2, Axis::Col>, num_blocks> results;
            for (size_t i = 0; i < num_blocks; ++i)
            {
                auto block = data.load_block<2, 2>(i);
                results[i] = simd_transpose_block(block);
            }
            return results[num_blocks - 1];
        };

        BENCHMARK("4x4 transpose optimized")
        {
            constexpr size_t num_blocks = data.num_blocks<4, 4>();
            std::array<simd::block<float, 4, 4, Axis::Col>, num_blocks> results;
            for (size_t i = 0; i < num_blocks; ++i)
            {
                auto block = data.load_block<4, 4>(i);
                results[i] = simd_transpose_block(block);
            }
            return results[num_blocks - 1];
        };
    }

    SECTION("Memory throughput test - 1x1 operations")
    {
        constexpr size_t num_blocks = data.num_blocks<1, 1>();
        std::array<simd::block<float, 1, 1, Axis::Col>, num_blocks> results;

        BENCHMARK("1x1 load + transpose throughput")
        {
            for (size_t i = 0; i < num_blocks; ++i)
            {
                auto block = data.load_block<1, 1>(i);
                results[i] = simd_transpose_block(block);
            }
            return results[num_blocks - 1];
        };
    }
}