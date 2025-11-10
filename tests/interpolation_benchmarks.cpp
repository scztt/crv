#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/catch_test_macros.hpp>

#include "interpolation_benchmarks.hpp"

using namespace phs;

TEST_CASE("Interpolation Throughput Benchmarks", "[benchmark][interpolation][throughput]")
{
    auto audio_data     = create_test_audio_data();
    auto audio_out_data = std::make_unique<float[]>(AUDIO_HEIGHT * AUDIO_WIDTH);

    constexpr size_t TEST_SAMPLES = 4096; // Smaller test to reduce noise
    constexpr float INTERP_FACTOR = 1.122f; // Change this to see if memory pattern affects results

    SECTION("Scalar vs SIMD Comparison")
    {
        BENCHMARK("Naive Scalar Interpolation")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            naive_interpolation_throughput(input_span, output_span, TEST_SAMPLES, INTERP_FACTOR);
        };

        BENCHMARK("SIMD 1×1 Interpolation")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            benchmark_simd_throughput(input_span, output_span, TEST_SAMPLES, INTERP_FACTOR, cv<1u>);
        };

        BENCHMARK("SIMD 1×2 Interpolation")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            benchmark_simd_throughput(input_span, output_span, TEST_SAMPLES, INTERP_FACTOR, cv<2u>);
        };

        BENCHMARK("SIMD 1×4 Interpolation")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            benchmark_simd_throughput(input_span, output_span, TEST_SAMPLES, INTERP_FACTOR, cv<4u>);
        };

        BENCHMARK("SIMD 1×8 Interpolation")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            benchmark_simd_throughput(input_span, output_span, TEST_SAMPLES, INTERP_FACTOR, cv<8u>);
        };

        BENCHMARK("SIMD 1×16 Interpolation")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            benchmark_simd_throughput(input_span, output_span, TEST_SAMPLES, INTERP_FACTOR, cv<16u>);
        };

        BENCHMARK("SIMD 1×32 Interpolation")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            benchmark_simd_throughput(input_span, output_span, TEST_SAMPLES, INTERP_FACTOR, cv<32u>);
        };

        BENCHMARK("SIMD 64 Interpolation")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            benchmark_simd_throughput(input_span, output_span, TEST_SAMPLES, INTERP_FACTOR, cv<64u>);
        };

        BENCHMARK("SIMD 4 Interpolation scale=1")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            benchmark_simd_throughput(input_span, output_span, TEST_SAMPLES, cv<1>, cv<16u>);
        };
    }

    SECTION("Different Interpolation Factors")
    {
        BENCHMARK("0.5x Downsampling - Naive")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            naive_interpolation_throughput(input_span, output_span, TEST_SAMPLES, 0.5);
        };

        BENCHMARK("0.5x Downsampling - SIMD 1×1")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            benchmark_simd_throughput(input_span, output_span, TEST_SAMPLES, 1.122f, cv<1u>);
        };

        BENCHMARK("0.5x Downsampling - SIMD 1×4")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            benchmark_simd_throughput(input_span, output_span, TEST_SAMPLES, 0.5, cv<4u>);
        };

        BENCHMARK("0.5x Downsampling - SIMD 1×16")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            benchmark_simd_throughput(input_span, output_span, TEST_SAMPLES, 0.5, cv<16u>);
        };

        BENCHMARK("0.5x Downsampling - SIMD 1x32")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            benchmark_simd_throughput(input_span, output_span, TEST_SAMPLES, 0.5, cv<32u>);
        };

        BENCHMARK("2.0x Upsampling - Naive")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            naive_interpolation_throughput(input_span, output_span, TEST_SAMPLES, 2.0);
        };

        BENCHMARK("2.0x Upsampling - SIMD 1×1")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            benchmark_simd_throughput(input_span, output_span, TEST_SAMPLES, 2.0, cv<1u>);
        };

        BENCHMARK("2.0x Upsampling - SIMD 1×4")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            benchmark_simd_throughput(input_span, output_span, TEST_SAMPLES, 2.0, cv<4u>);
        };

        BENCHMARK("2.0x Upsampling - SIMD 1×16")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            benchmark_simd_throughput(input_span, output_span, TEST_SAMPLES, 2.0, cv<16u>);
        };

        BENCHMARK("2.0x Upsampling - SIMD 1x32")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            benchmark_simd_throughput(input_span, output_span, TEST_SAMPLES, 2.0, cv<32u>);
        };
    }
}

TEST_CASE("Interpolation Correctness", "[test][interpolation]")
{
    constexpr size_t TEST_SIZE = 64;
    auto test_data             = std::make_unique<float[]>(TEST_SIZE);
    auto test_data_out_naive   = std::make_unique<float[]>(TEST_SIZE);
    auto test_data_out_simd_1  = std::make_unique<float[]>(TEST_SIZE);
    auto test_data_out_simd_2  = std::make_unique<float[]>(TEST_SIZE);
    auto test_data_out_simd_4  = std::make_unique<float[]>(TEST_SIZE);
    auto test_data_out_simd_16 = std::make_unique<float[]>(TEST_SIZE);

    for (size_t i = 0; i < TEST_SIZE; ++i)
    {
        test_data[i] = static_cast<float>(i) * 0.1f;
    }

    constexpr size_t SAMPLE_COUNT = 64;
    constexpr float FACTOR        = 1.0;

    std::span<const float> input_span{ test_data.get(), TEST_SIZE };
    std::span<float> output_naive{ test_data_out_naive.get(), TEST_SIZE };
    std::span<float> output_simd_1{ test_data_out_simd_1.get(), TEST_SIZE };
    std::span<float> output_simd_2{ test_data_out_simd_2.get(), TEST_SIZE };
    std::span<float> output_simd_4{ test_data_out_simd_4.get(), TEST_SIZE };
    std::span<float> output_simd_16{ test_data_out_simd_16.get(), TEST_SIZE };

    naive_interpolation_throughput(input_span, output_naive, SAMPLE_COUNT, FACTOR);
    benchmark_simd_throughput(input_span, output_simd_1, SAMPLE_COUNT, FACTOR, cv<1u>);
    benchmark_simd_throughput(input_span, output_simd_2, SAMPLE_COUNT, FACTOR, cv<2u>);
    benchmark_simd_throughput(input_span, output_simd_4, SAMPLE_COUNT, FACTOR, cv<4u>);
    benchmark_simd_throughput(input_span, output_simd_16, SAMPLE_COUNT, FACTOR, cv<16u>);

    // Results should be very close (within floating point precision)
    constexpr auto compare = [](auto a, auto b)
    {
        float difference = 0.0;
        for (size_t i = 0; i < SAMPLE_COUNT; ++i)
        {
            difference += std::abs(a[i] - b[i]);
        }
        return difference;
    };
    CHECK(compare(test_data_out_naive.get(), test_data_out_simd_1.get()) < 1e-5);
    CHECK(compare(test_data_out_naive.get(), test_data_out_simd_2.get()) < 1e-5);
    CHECK(compare(test_data_out_naive.get(), test_data_out_simd_4.get()) < 1e-5);
    CHECK(compare(test_data_out_naive.get(), test_data_out_simd_16.get()) < 1e-5);
}
