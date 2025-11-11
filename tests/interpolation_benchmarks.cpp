#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/catch_test_macros.hpp>

#include <interpolation_benchmarks.hpp>

using namespace phs;

TEST_CASE("Linear Interpolation Throughput Benchmarks", "[benchmark][interpolation][throughput][linear]")
{
    auto audio_data     = create_test_audio_data();
    auto audio_out_data = std::make_unique<float[]>(AUDIO_HEIGHT * AUDIO_WIDTH);

    constexpr size_t TEST_SAMPLES = 4096;
    constexpr float INTERP_FACTOR = 1.122f;

    // Create graphs outside the timed path
    auto graph_1  = create_linear_interpolation_graph<float, 1>();
    auto graph_2  = create_linear_interpolation_graph<float, 2>();
    auto graph_4  = create_linear_interpolation_graph<float, 4>();
    auto graph_8  = create_linear_interpolation_graph<float, 8>();
    auto graph_16 = create_linear_interpolation_graph<float, 16>();
    auto graph_32 = create_linear_interpolation_graph<float, 32>();
    auto graph_64 = create_linear_interpolation_graph<float, 64>();

    SECTION("Scalar vs SIMD Comparison")
    {
        BENCHMARK("Naive Scalar Interpolation")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            naive_interpolation_throughput(input_span, output_span, TEST_SAMPLES, INTERP_FACTOR);
        };

        BENCHMARK("SIMD 1x1 Linear")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            simd_interpolation_throughput_impl(input_span, output_span, TEST_SAMPLES, INTERP_FACTOR, cv<1u>, cv<1u>, graph_1);
        };

        BENCHMARK("SIMD 1x2 Linear")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            simd_interpolation_throughput_impl(input_span, output_span, TEST_SAMPLES, INTERP_FACTOR, cv<1u>, cv<2u>, graph_2);
        };

        BENCHMARK("SIMD 1x4 Linear")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            simd_interpolation_throughput_impl(input_span, output_span, TEST_SAMPLES, INTERP_FACTOR, cv<1u>, cv<4u>, graph_4);
        };

        BENCHMARK("SIMD 1x8 Linear")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            simd_interpolation_throughput_impl(input_span, output_span, TEST_SAMPLES, INTERP_FACTOR, cv<1u>, cv<8u>, graph_8);
        };

        BENCHMARK("SIMD 1x16 Linear")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            simd_interpolation_throughput_impl(input_span, output_span, TEST_SAMPLES, INTERP_FACTOR, cv<1u>, cv<16u>, graph_16);
        };

        BENCHMARK("SIMD 1x32 Linear")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            simd_interpolation_throughput_impl(input_span, output_span, TEST_SAMPLES, INTERP_FACTOR, cv<1u>, cv<32u>, graph_32);
        };

        BENCHMARK("SIMD 1x64 Linear")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            simd_interpolation_throughput_impl(input_span, output_span, TEST_SAMPLES, INTERP_FACTOR, cv<1u>, cv<64u>, graph_64);
        };

        BENCHMARK("SIMD 1x16 Linear scale=1")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            simd_interpolation_throughput_impl(input_span, output_span, TEST_SAMPLES, cv<1>, cv<1u>, cv<16u>, graph_16);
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

        BENCHMARK("0.5x Downsampling - SIMD 1x4 Linear")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            simd_interpolation_throughput_impl(input_span, output_span, TEST_SAMPLES, 0.5, cv<1u>, cv<4u>, graph_4);
        };

        BENCHMARK("0.5x Downsampling - SIMD 1x16 Linear")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            simd_interpolation_throughput_impl(input_span, output_span, TEST_SAMPLES, 0.5, cv<1u>, cv<16u>, graph_16);
        };

        BENCHMARK("2.0x Upsampling - Naive")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            naive_interpolation_throughput(input_span, output_span, TEST_SAMPLES, 2.0);
        };

        BENCHMARK("2.0x Upsampling - SIMD 1x4 Linear")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            simd_interpolation_throughput_impl(input_span, output_span, TEST_SAMPLES, 2.0, cv<1u>, cv<4u>, graph_4);
        };

        BENCHMARK("2.0x Upsampling - SIMD 1x16 Linear")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            simd_interpolation_throughput_impl(input_span, output_span, TEST_SAMPLES, 2.0, cv<1u>, cv<16u>, graph_16);
        };
    }
}

TEST_CASE("Cubic Interpolation Throughput Benchmarks", "[benchmark][interpolation][throughput][cubic]")
{
    auto audio_data     = create_test_audio_data();
    auto audio_out_data = std::make_unique<float[]>(AUDIO_HEIGHT * AUDIO_WIDTH);

    constexpr size_t TEST_SAMPLES = 4096;
    constexpr float INTERP_FACTOR = 1.122f;

    // Create graphs outside the timed path
    auto graph_1  = create_cubic_interpolation_graph<float, 1>();
    auto graph_2  = create_cubic_interpolation_graph<float, 2>();
    auto graph_4  = create_cubic_interpolation_graph<float, 4>();
    auto graph_8  = create_cubic_interpolation_graph<float, 8>();
    auto graph_16 = create_cubic_interpolation_graph<float, 16>();
    auto graph_32 = create_cubic_interpolation_graph<float, 32>();
    auto graph_64 = create_cubic_interpolation_graph<float, 64>();

    SECTION("Scalar vs SIMD Comparison")
    {
        BENCHMARK("SIMD 1x1 Cubic")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            simd_interpolation_throughput_impl(input_span, output_span, TEST_SAMPLES, INTERP_FACTOR, cv<1u>, cv<1u>, graph_1);
        };

        BENCHMARK("SIMD 1x2 Cubic")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            simd_interpolation_throughput_impl(input_span, output_span, TEST_SAMPLES, INTERP_FACTOR, cv<1u>, cv<2u>, graph_2);
        };

        BENCHMARK("SIMD 1x4 Cubic")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            simd_interpolation_throughput_impl(input_span, output_span, TEST_SAMPLES, INTERP_FACTOR, cv<1u>, cv<4u>, graph_4);
        };

        BENCHMARK("SIMD 1x8 Cubic")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            simd_interpolation_throughput_impl(input_span, output_span, TEST_SAMPLES, INTERP_FACTOR, cv<1u>, cv<8u>, graph_8);
        };

        BENCHMARK("SIMD 1x16 Cubic")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            simd_interpolation_throughput_impl(input_span, output_span, TEST_SAMPLES, INTERP_FACTOR, cv<1u>, cv<16u>, graph_16);
        };

        BENCHMARK("SIMD 1x32 Cubic")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            simd_interpolation_throughput_impl(input_span, output_span, TEST_SAMPLES, INTERP_FACTOR, cv<1u>, cv<32u>, graph_32);
        };

        BENCHMARK("SIMD 1x64 Cubic")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            simd_interpolation_throughput_impl(input_span, output_span, TEST_SAMPLES, INTERP_FACTOR, cv<1u>, cv<64u>, graph_64);
        };
    }

    SECTION("Different Interpolation Factors")
    {
        BENCHMARK("0.5x Downsampling - SIMD 1x4 Cubic")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            simd_interpolation_throughput_impl(input_span, output_span, TEST_SAMPLES, 0.5, cv<1u>, cv<4u>, graph_4);
        };

        BENCHMARK("0.5x Downsampling - SIMD 1x16 Cubic")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            simd_interpolation_throughput_impl(input_span, output_span, TEST_SAMPLES, 0.5, cv<1u>, cv<16u>, graph_16);
        };

        BENCHMARK("2.0x Upsampling - SIMD 1x4 Cubic")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            simd_interpolation_throughput_impl(input_span, output_span, TEST_SAMPLES, 2.0, cv<1u>, cv<4u>, graph_4);
        };

        BENCHMARK("2.0x Upsampling - SIMD 1x16 Cubic")
        {
            std::span<const float> input_span{ audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            std::span<float> output_span{ audio_out_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
            simd_interpolation_throughput_impl(input_span, output_span, TEST_SAMPLES, 2.0, cv<1u>, cv<16u>, graph_16);
        };
    }
}
