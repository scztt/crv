#include "iterator_transformations.hpp"
#include "meta_iterator.hpp"

#include <array>
#include <cstdlib>

// Define this to enable benchmarks - should be set by CMake for benchmark target
#define CATCH_CONFIG_MAIN

// Include Catch2 when building benchmarks
#ifdef CATCH_CONFIG_MAIN
#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/catch_test_macros.hpp>
#endif

using namespace meta_iter;

#define ASM_MARKER(label) __asm__("# --- MARKER: " label " ---")

// ==============================================================================
//                         GLOBAL RANDOM STARTING VALUES
// ==============================================================================

// These prevent constant folding while keeping assembly analysis clean
extern "C" volatile int g_random_start  = rand() % 1000;
extern "C" volatile int g_random_start2 = rand() % 1000;
extern "C" volatile int g_random_start3 = rand() % 1000;
extern "C" volatile int g_random_start4 = rand() % 1000;
extern "C" volatile int g_loop_mul      = rand() % 4;

// ==============================================================================
//                         SIMPLE VALUE ITERATORS
// ==============================================================================

template <size_t RowStep, size_t ColStep>
struct value_iterator
{
    static constexpr size_t row_step = RowStep;
    static constexpr size_t col_step = ColStep;

    int value;

    static const auto foo = meta_iter::direction::row;

    // Initialize with global random value to prevent constant folding
    value_iterator() : value(g_random_start) {}

    // Constructor that takes a specific starting value
    explicit value_iterator(int start_value) : value(start_value) {}

    void increment() { value = (value + value) % 123145; }

    // Required by Iterator concept - returns a simple stub
    simd_vector<int, RowStep * ColStep> get() const { return simd_vector<int, RowStep * ColStep>(value); }
};

// ==============================================================================
//                         EFFICIENT PATTERNS
// ==============================================================================

// All 1x1 - should be super efficient (uniform step)
extern "C" __attribute__((noinline)) int test_all_1x1(int row_count, int col_count, int a, int b, int c, int d)
{
    ASM_MARKER("test_all_1x1");

    auto iter1 = value_iterator<1, 1>(a);
    auto iter2 = value_iterator<1, 1>(b);
    auto iter3 = value_iterator<1, 1>(c);
    auto iter4 = value_iterator<1, 1>(d);

    static_assert(sizeof(iter1) == 4, "Iterator should be just an int");

    auto meta = make_uniform_meta_iterator<1, 1>(std::move(iter1), std::move(iter2), std::move(iter3), std::move(iter4));

    static_assert(sizeof(meta) == 16, "Meta-iterator should be just 4 ints");

    // Process 4x4 grid
    for (size_t row = 0; row < row_count; row += 1)
    {
        for (size_t col = 0; col < col_count; col += 1)
        {
            meta.step(row, col);
        }
    }

    return meta.template get<0>().value + meta.template get<1>().value + meta.template get<2>().value + meta.template get<3>().value;
}

// All 2x2 - should be efficient (uniform step)
extern "C" __attribute__((noinline)) int test_all_2x2(int row_count, int col_count, int a, int b, int c, int d)
{
    ASM_MARKER("test_all_2x2");

    auto iter1 = value_iterator<2, 2>(a);
    auto iter2 = value_iterator<2, 2>(b);
    auto iter3 = value_iterator<2, 2>(c);
    auto iter4 = value_iterator<2, 2>(d);

    auto meta = make_uniform_meta_iterator<2, 2>(std::move(iter1), std::move(iter2), std::move(iter3), std::move(iter4));

    static_assert(sizeof(iter1) == 4, "Iterator should be just an int");
    static_assert(sizeof(meta) == 16, "Meta-iterator should be just 4 ints");

    // Process 8x8 grid
    constexpr auto row_step    = decltype(meta)::row_step;
    constexpr auto col_step    = decltype(meta)::col_step;
    const auto iteration_count = row_count / row_step * col_count / col_step;

    for (size_t row_col = 0; row_col < iteration_count; ++row_col)
    {
        size_t row = (row_col / (col_count / col_step)) * row_step;
        size_t col = (row_col % (col_count / col_step)) * col_step;

        meta.step(row, col);
    }

    return meta.template get<0>().value + meta.template get<1>().value + meta.template get<2>().value + meta.template get<3>().value;
}

// Powers of 2 - should be reasonably efficient
extern "C" __attribute__((noinline)) int test_powers_of_2(int row_count, int col_count, int a, int b, int c, int d)
{
    ASM_MARKER("test_powers_of_2");

    auto iter1 = value_iterator<1, 1>(a); // Will increment 64 times per meta-step
    auto iter2 = value_iterator<2, 2>(b); // Will increment 16 times per meta-step
    auto iter3 = value_iterator<4, 4>(c); // Will increment 4 times per meta-step
    auto iter4 = value_iterator<8, 8>(d); // Will increment 1 time per meta-step

    // Use 8x8 as meta-step (largest iterator step size)
    alignas(64) auto meta = make_meta_iterator<8, 8>(std::move(iter1), std::move(iter2), std::move(iter3), std::move(iter4));

    // Process grid in 8x8 meta-steps
    constexpr auto row_step = decltype(meta)::row_step;
    constexpr auto col_step = decltype(meta)::col_step;

    for (size_t row = 0; row < row_count; row += row_step)
    {
        for (size_t col = 0; col < col_count; col += col_step)
        {
            meta.step(row, col); // Each call increments iterators by their appropriate amounts
        }
    }

    return meta.template get<0>().value + meta.template get<1>().value + meta.template get<2>().value + meta.template get<3>().value;
}

// ==============================================================================
//                         MODERATELY COMPLEX PATTERNS
// ==============================================================================

// Mixed small steps - some optimization possible
extern "C" __attribute__((noinline)) int test_mixed_small(int row_count, int col_count, int a, int b, int c, int d)
{
    ASM_MARKER("test_mixed_small");

    auto iter1 = value_iterator<1, 2>(a); // Will increment 6 times per meta-step (3*2)
    auto iter2 = value_iterator<2, 1>(b); // Will increment 9 times per meta-step (3*3)
    auto iter3 = value_iterator<2, 3>(c); // Will increment 3 times per meta-step (3*1)
    auto iter4 = value_iterator<3, 2>(d); // Will increment 3 times per meta-step (1*3)

    // Use 3x3 as meta-step (largest step size: max(1,2,2,3) x max(2,1,3,2) = 3x3)
    alignas(64) auto meta = make_meta_iterator<3, 3>(std::move(iter1), std::move(iter2), std::move(iter3), std::move(iter4));

    // Process grid in 3x3 meta-steps
    constexpr auto row_step = decltype(meta)::row_step;
    constexpr auto col_step = decltype(meta)::col_step;

    for (size_t row = 0; row < row_count; row += row_step)
    {
        for (size_t col = 0; col < col_count; col += col_step)
        {
            meta.step(row, col);
        }
    }

    return meta.template get<0>().value + meta.template get<1>().value + meta.template get<2>().value + meta.template get<3>().value;
}

// Audio-typical patterns
extern "C" __attribute__((noinline)) int test_audio_patterns(int row_count, int col_count, int a, int b, int c, int d)
{
    ASM_MARKER("test_audio_patterns");

    auto iter1 = value_iterator<1, 1>{ a }; // Will increment 128 times per meta-step (32*4)
    auto iter2 = value_iterator<1, 4>{ b }; // Will increment 32 times per meta-step (32*1)
    auto iter3 = value_iterator<32, 1>{ c }; // Will increment 4 times per meta-step (1*4)
    auto iter4 = value_iterator<32, 4>{ d }; // Will increment 1 time per meta-step (1*1)

    // Use 32x4 as meta-step (largest step size: max(1,1,32,32) x max(1,4,1,4) = 32x4)
    alignas(64) auto meta = make_meta_iterator<32, 4>(std::move(iter1), std::move(iter2), std::move(iter3), std::move(iter4));

    // Process grid in 32x4 meta-steps
    constexpr auto row_step = decltype(meta)::row_step;
    constexpr auto col_step = decltype(meta)::col_step;

    for (size_t row = 0; row < row_count; row += row_step)
    {
        for (size_t col = 0; col < col_count; col += col_step)
        {
            meta.step(row, col);
        }
    }

    return meta.template get<0>().value + meta.template get<1>().value + meta.template get<2>().value + meta.template get<3>().value;
}

// ==============================================================================
//                         COMPLEX/DISPARATE PATTERNS
// ==============================================================================

// Prime numbers - should be hard to optimize
extern "C" __attribute__((noinline)) int test_prime_steps(int row_count, int col_count, int a, int b, int c, int d)
{
    ASM_MARKER("test_prime_steps");

    auto iter1 = value_iterator<3, 5>{ a }; // Will increment many times per meta-step
    auto iter2 = value_iterator<5, 7>{ b }; // Will increment fewer times per meta-step
    auto iter3 = value_iterator<7, 11>{ c }; // Will increment even fewer times per meta-step
    auto iter4 = value_iterator<11, 13>{ d }; // Will increment 1 time per meta-step

    // Use 11x13 as meta-step (largest step size: max(3,5,7,11) x max(5,7,11,13) = 11x13)
    alignas(64) auto meta = make_meta_iterator<11, 13>(std::move(iter1), std::move(iter2), std::move(iter3), std::move(iter4));

    // Process grid in 11x13 meta-steps
    constexpr auto row_step = decltype(meta)::row_step;
    constexpr auto col_step = decltype(meta)::col_step;

    for (size_t row = 0; row < row_count; row += row_step)
    {
        for (size_t col = 0; col < col_count; col += col_step)
        {
            meta.step(row, col);
        }
    }

    return meta.template get<0>().value + meta.template get<1>().value + meta.template get<2>().value + meta.template get<3>().value;
}

// Very disparate sizes - worst case
extern "C" __attribute__((noinline)) int test_disparate_sizes(int row_count, int col_count, int a, int b, int c, int d)
{
    ASM_MARKER("test_disparate_sizes");

    auto iter1 = value_iterator<1, 1>{ a }; // Every position
    auto iter2 = value_iterator<1, 17>{}; // Every 17th column
    auto iter3 = value_iterator<23, 1>{ c }; // Every 23rd row
    auto iter4 = value_iterator<31, 37>{ d }; // Very sparse

    auto meta = make_meta_iterator<1, 1>(std::move(iter1), std::move(iter2), std::move(iter3), std::move(iter4));

    // Large grid to capture sparse patterns
    for (size_t row = 0; row < row_count * 46; row += 1)
    {
        for (size_t col = 0; col < col_count; col += 1)
        {
            meta.step(row, col);
        }
    }

    return meta.template get<0>().value + meta.template get<1>().value + meta.template get<2>().value + meta.template get<3>().value;
}

// ==============================================================================
//                         EDGE CASES
// ==============================================================================

// Single iterator - should be maximally optimized
extern "C" __attribute__((noinline)) int test_single_1x1(int row_count, int col_count, int a, int b, int c, int d)
{
    ASM_MARKER("test_single_1x1");

    auto iter1 = value_iterator<1, 1>(a);
    auto meta  = make_meta_iterator<1, 1>(std::move(iter1));

    for (size_t row = 0; row < row_count; row += 1)
    {
        for (size_t col = 0; col < col_count; col += 1)
        {
            meta.step(row, col);
        }
    }

    return meta.template get<0>().value;
}

// Single sparse iterator
extern "C" __attribute__((noinline)) int test_single_sparse(int row_count, int col_count, int a, int b, int c, int d)
{
    ASM_MARKER("test_single_sparse");

    auto iter1 = value_iterator<7, 11>{ a };
    auto meta  = make_meta_iterator<1, 1>(std::move(iter1));

    for (size_t row = 0; row < row_count; row += 1)
    {
        for (size_t col = 0; col < col_count; col += 1)
        {
            meta.step(row, col);
        }
    }

    return meta.template get<0>().value;
}

// Large uniform meta-step - different optimization strategy
extern "C" __attribute__((noinline)) int test_large_meta_step(int row_count, int col_count, int a, int b, int c, int d)
{
    ASM_MARKER("test_large_meta_step");

    auto iter1 = value_iterator<2, 2>{ a };
    auto iter2 = value_iterator<4, 4>{ b };
    auto iter3 = value_iterator<6, 6>{ c };
    auto iter4 = value_iterator<8, 8>{ d };

    // Use larger meta-step - should skip many positions
    auto meta = make_meta_iterator<2, 2>(std::move(iter1), std::move(iter2), std::move(iter3), std::move(iter4));

    for (size_t row = 0; row < row_count; row += 2)
    { // Meta-step of 2x2
        for (size_t col = 0; col < col_count; col += 2)
        {
            meta.step(row, col);
        }
    }

    return meta.template get<0>().value + meta.template get<1>().value + meta.template get<2>().value + meta.template get<3>().value;
}

// ==============================================================================
//                         REAL-WORLD SIMULATION
// ==============================================================================

// Simulate 2D convolution with different kernel sizes
extern "C" __attribute__((noinline)) int test_convolution_sim(int row_count, int col_count, int a, int b, int c, int d)
{
    ASM_MARKER("test_convolution_sim");

    auto iter_3x3 = value_iterator<3, 3>{}; // 3x3 kernel centers
    auto iter_5x5 = value_iterator<5, 5>{}; // 5x5 kernel centers
    auto iter_7x7 = value_iterator<7, 7>{}; // 7x7 kernel centers
    auto iter_px  = value_iterator<1, 1>{}; // Every pixel (for normalization)

    auto meta = make_meta_iterator<1, 1>(std::move(iter_3x3), std::move(iter_5x5), std::move(iter_7x7), std::move(iter_px));

    // Process image-like 32x32 grid
    for (size_t row = 0; row < row_count; row += 1)
    {
        for (size_t col = 0; col < col_count; col += 1)
        {
            meta.step(row, col);
        }
    }

    return meta.template get<0>().value + meta.template get<1>().value + meta.template get<2>().value + meta.template get<3>().value;
}

// Simulate multi-rate audio processing
extern "C" __attribute__((noinline)) int test_multirate_audio(int row_count, int col_count, int a, int b, int c, int d)
{
    ASM_MARKER("test_multirate_audio");

    auto full_rate    = value_iterator<1, 1>{}; // Every sample
    auto half_rate    = value_iterator<1, 2>{}; // Every other sample
    auto quarter_rate = value_iterator<1, 4>{}; // Every 4th sample
    auto eighth_rate  = value_iterator<1, 8>{}; // Every 8th sample

    auto meta = make_meta_iterator<1, 1>(std::move(full_rate), std::move(half_rate), std::move(quarter_rate), std::move(eighth_rate));

    // Process 64 samples across 16 channels
    for (size_t row = 0; row < row_count; row += 1)
    {
        for (size_t col = 0; col < col_count; col += 1)
        {
            meta.step(row, col);
        }
    }

    return meta.template get<0>().value + meta.template get<1>().value + meta.template get<2>().value + meta.template get<3>().value;
}

// ==============================================================================
//                              MAIN FUNCTION
// ==============================================================================

#ifndef CATCH_CONFIG_MAIN
int main()
{
    // Call all functions to ensure they're compiled and available for analysis
    // Use small return values to avoid overflow
    int result    = 0;
    int a         = rand() % 1000;
    int b         = rand() % 1000;
    int c         = rand() % 1000;
    int d         = rand() % 1000;
    int row_count = rand() % 64; // Adjust as needed for testing
    int col_count = rand() % 64; // Adjust as needed for testing

    result += (test_all_1x1(row_count, col_count, a, b, c, d) % 1000);
    result += (test_all_2x2(row_count, col_count, a, b, c, d) % 1000);
    result += (test_powers_of_2(row_count, col_count, a, b, c, d) % 1000);
    result += (test_mixed_small(row_count, col_count, a, b, c, d) % 1000);
    result += (test_audio_patterns(row_count, col_count, a, b, c, d) % 1000);
    result += (test_prime_steps(row_count, col_count, a, b, c, d) % 1000);
    result += (test_disparate_sizes(row_count, col_count, a, b, c, d) % 1000);
    result += (test_single_1x1(row_count, col_count, a, b, c, d) % 1000);
    result += (test_single_sparse(row_count, col_count, a, b, c, d) % 1000);
    result += (test_large_meta_step(row_count, col_count, a, b, c, d) % 1000);
    result += (test_convolution_sim(row_count, col_count, a, b, c, d) % 1000);
    result += (test_multirate_audio(row_count, col_count, a, b, c, d) % 1000);

    return result % 256; // Keep in valid exit code range
}
#endif

// ==============================================================================
//                         BENCHMARK TESTS
// ==============================================================================

#ifdef CATCH_CONFIG_MAIN
// Only compile benchmark tests when building with Catch2

// Benchmark configuration
constexpr int BENCHMARK_ROWS = 256;
constexpr int BENCHMARK_COLS = 256;

// Volatile variables to prevent compiler optimization of benchmarks
volatile int g_bench_a          = 42;
volatile int g_bench_b          = 17;
volatile int g_bench_c          = 93;
volatile int g_bench_d          = 56;
volatile int g_benchmark_result = 0;

TEST_CASE("Meta-Iterator Performance Benchmarks", "[benchmark][meta_iterator]")
{

    SECTION("Uniform 1x1 Pattern Benchmark")
    {
        BENCHMARK("test_all_1x1")
        {
            g_benchmark_result = test_all_1x1(BENCHMARK_ROWS, BENCHMARK_COLS, g_bench_a, g_bench_b, g_bench_c, g_bench_d);
            return g_benchmark_result;
        };
    }

    SECTION("Uniform 2x2 Pattern Benchmark")
    {
        BENCHMARK("test_all_2x2")
        {
            g_benchmark_result = test_all_2x2(BENCHMARK_ROWS, BENCHMARK_COLS, g_bench_a, g_bench_b, g_bench_c, g_bench_d);
            return g_benchmark_result;
        };
    }

    SECTION("Powers of 2 Pattern Benchmark")
    {
        BENCHMARK("test_powers_of_2")
        {
            g_benchmark_result = test_powers_of_2(BENCHMARK_ROWS, BENCHMARK_COLS, g_bench_a, g_bench_b, g_bench_c, g_bench_d);
            return g_benchmark_result;
        };
    }

    SECTION("Mixed Small Pattern Benchmark")
    {
        BENCHMARK("test_mixed_small")
        {
            g_benchmark_result = test_mixed_small(BENCHMARK_ROWS, BENCHMARK_COLS, g_bench_a, g_bench_b, g_bench_c, g_bench_d);
            return g_benchmark_result;
        };
    }

    SECTION("Audio Pattern Benchmark")
    {
        BENCHMARK("test_audio_patterns")
        {
            g_benchmark_result = test_audio_patterns(BENCHMARK_ROWS, BENCHMARK_COLS, g_bench_a, g_bench_b, g_bench_c, g_bench_d);
            return g_benchmark_result;
        };
    }

    SECTION("Prime Steps Pattern Benchmark")
    {
        BENCHMARK("test_prime_steps")
        {
            g_benchmark_result = test_prime_steps(BENCHMARK_ROWS, BENCHMARK_COLS, g_bench_a, g_bench_b, g_bench_c, g_bench_d);
            return g_benchmark_result;
        };
    }
}

TEST_CASE("Meta-Iterator Comparative Performance", "[benchmark][comparison]")
{

    SECTION("Uniform vs Mixed Patterns")
    {
        BENCHMARK("Uniform 2x2")
        {
            g_benchmark_result = test_all_2x2(BENCHMARK_ROWS, BENCHMARK_COLS, g_bench_a, g_bench_b, g_bench_c, g_bench_d);
            return g_benchmark_result;
        };

        BENCHMARK("Mixed Small")
        {
            g_benchmark_result = test_mixed_small(BENCHMARK_ROWS, BENCHMARK_COLS, g_bench_a, g_bench_b, g_bench_c, g_bench_d);
            return g_benchmark_result;
        };
    }

    SECTION("Simple vs Complex Patterns")
    {
        BENCHMARK("Powers of 2")
        {
            g_benchmark_result = test_powers_of_2(BENCHMARK_ROWS, BENCHMARK_COLS, g_bench_a, g_bench_b, g_bench_c, g_bench_d);
            return g_benchmark_result;
        };

        BENCHMARK("Prime Steps")
        {
            g_benchmark_result = test_prime_steps(BENCHMARK_ROWS, BENCHMARK_COLS, g_bench_a, g_bench_b, g_bench_c, g_bench_d);
            return g_benchmark_result;
        };
    }
}

TEST_CASE("Meta-Iterator Scaling Performance", "[benchmark][scaling]")
{

    SECTION("Small Grid Performance")
    {
        constexpr int SMALL_SIZE = 64;

        BENCHMARK("Small Grid - Uniform 2x2")
        {
            g_benchmark_result = test_all_2x2(SMALL_SIZE, SMALL_SIZE, g_bench_a, g_bench_b, g_bench_c, g_bench_d);
            return g_benchmark_result;
        };

        BENCHMARK("Small Grid - Powers of 2")
        {
            g_benchmark_result = test_powers_of_2(SMALL_SIZE, SMALL_SIZE, g_bench_a, g_bench_b, g_bench_c, g_bench_d);
            return g_benchmark_result;
        };
    }

    SECTION("Large Grid Performance")
    {
        constexpr int LARGE_SIZE = 512;

        BENCHMARK("Large Grid - Uniform 2x2")
        {
            g_benchmark_result = test_all_2x2(LARGE_SIZE, LARGE_SIZE, g_bench_a, g_bench_b, g_bench_c, g_bench_d);
            return g_benchmark_result;
        };

        BENCHMARK("Large Grid - Powers of 2")
        {
            g_benchmark_result = test_powers_of_2(LARGE_SIZE, LARGE_SIZE, g_bench_a, g_bench_b, g_bench_c, g_bench_d);
            return g_benchmark_result;
        };
    }
}

#endif // CATCH_CONFIG_MAIN