#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/catch_test_macros.hpp>

#include <interpolation_benchmarks.hpp>

using namespace crv;
using interpolation::interp_mode;

// Total samples processed per benchmark — same count regardless of block size
constexpr size_t BENCH_SAMPLES = 65536;
constexpr float INTERP_FACTOR  = 1.122f;

namespace
{

auto make_buffers()
{
    struct buffers
    {
        std::unique_ptr<float[]> in;
        std::unique_ptr<float[]> out;
        std::span<const float> in_span;
        std::span<float> out_span;
    };

    auto in  = create_test_audio_data();
    auto out = std::make_unique<float[]>(AUDIO_HEIGHT * AUDIO_WIDTH);

    std::span<const float> in_span{ in.get(), AUDIO_HEIGHT * AUDIO_WIDTH };
    std::span<float> out_span{ out.get(), AUDIO_HEIGHT * AUDIO_WIDTH };

    return buffers{ std::move(in), std::move(out), in_span, out_span };
}

} // namespace

// ═══════════════════════════════════════════════════════════════════════════════
// 1D Cubic (cubic x none)
// ═══════════════════════════════════════════════════════════════════════════════

TEST_CASE("1D cubic", "[benchmark][interpolation][throughput]")
{
    auto [in, out, in_span, out_span] = make_buffers();

    auto gen_1 = create_interp_cubic_1d<float, 1>();
    auto gen_2 = create_interp_cubic_1d<float, 2>();
    auto gen_4 = create_interp_cubic_1d<float, 4>();
    auto gen_8 = create_interp_cubic_1d<float, 8>();

    SECTION("gen")
    {
        BENCHMARK("1D cubic gen      1x1")
        {
            simd_interpolation_throughput_impl(in_span, out_span, BENCH_SAMPLES, INTERP_FACTOR, cv<1u>, cv<1u>, gen_1);
        };
        BENCHMARK("1D cubic gen      1x2")
        {
            simd_interpolation_throughput_impl(in_span, out_span, BENCH_SAMPLES, INTERP_FACTOR, cv<1u>, cv<2u>, gen_2);
        };
        BENCHMARK("1D cubic gen      1x4")
        {
            simd_interpolation_throughput_impl(in_span, out_span, BENCH_SAMPLES, INTERP_FACTOR, cv<1u>, cv<4u>, gen_4);
        };
        BENCHMARK("1D cubic gen      1x8")
        {
            simd_interpolation_throughput_impl(in_span, out_span, BENCH_SAMPLES, INTERP_FACTOR, cv<1u>, cv<8u>, gen_8);
        };
    }

    SECTION("scalar")
    {
        BENCHMARK("1D cubic naive scalar")
        {
            naive_cubic_1d_interpolation_throughput(in_span, out_span, BENCH_SAMPLES, INTERP_FACTOR);
        };
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// (linear x linear) — bilinear 2D
// ═══════════════════════════════════════════════════════════════════════════════

TEST_CASE("(linear x linear)", "[benchmark][interpolation][throughput]")
{
    auto [in, out, in_span, out_span] = make_buffers();

    auto gen_1 = create_interp_bilinear<float, 1>();
    auto gen_2 = create_interp_bilinear<float, 2>();
    auto gen_4 = create_interp_bilinear<float, 4>();
    auto gen_8 = create_interp_bilinear<float, 8>();

    SECTION("gen")
    {
        BENCHMARK("(linear x linear) gen  1x1")
        {
            simd_interpolation_throughput_impl(in_span, out_span, BENCH_SAMPLES, INTERP_FACTOR, cv<1u>, cv<1u>, gen_1);
        };
        BENCHMARK("(linear x linear) gen  1x2")
        {
            simd_interpolation_throughput_impl(in_span, out_span, BENCH_SAMPLES, INTERP_FACTOR, cv<1u>, cv<2u>, gen_2);
        };
        BENCHMARK("(linear x linear) gen  1x4")
        {
            simd_interpolation_throughput_impl(in_span, out_span, BENCH_SAMPLES, INTERP_FACTOR, cv<1u>, cv<4u>, gen_4);
        };
        BENCHMARK("(linear x linear) gen  1x8")
        {
            simd_interpolation_throughput_impl(in_span, out_span, BENCH_SAMPLES, INTERP_FACTOR, cv<1u>, cv<8u>, gen_8);
        };
    }

    SECTION("scalar")
    {
        BENCHMARK("(linear x linear) naive scalar")
        {
            naive_interpolation_throughput(in_span, out_span, BENCH_SAMPLES, INTERP_FACTOR);
        };
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// (cubic x linear) — cubic cols, linear rows
// ═══════════════════════════════════════════════════════════════════════════════

TEST_CASE("(cubic x linear)", "[benchmark][interpolation][throughput]")
{
    auto [in, out, in_span, out_span] = make_buffers();

    auto gen_1 = create_interp_cubic_linear<float, 1>();
    auto gen_2 = create_interp_cubic_linear<float, 2>();
    auto gen_4 = create_interp_cubic_linear<float, 4>();
    auto gen_8 = create_interp_cubic_linear<float, 8>();

    SECTION("gen")
    {
        BENCHMARK("(cubic x linear)  gen  1x1")
        {
            simd_interpolation_throughput_impl(in_span, out_span, BENCH_SAMPLES, INTERP_FACTOR, cv<1u>, cv<1u>, gen_1);
        };
        BENCHMARK("(cubic x linear)  gen  1x2")
        {
            simd_interpolation_throughput_impl(in_span, out_span, BENCH_SAMPLES, INTERP_FACTOR, cv<1u>, cv<2u>, gen_2);
        };
        BENCHMARK("(cubic x linear)  gen  1x4")
        {
            simd_interpolation_throughput_impl(in_span, out_span, BENCH_SAMPLES, INTERP_FACTOR, cv<1u>, cv<4u>, gen_4);
        };
        BENCHMARK("(cubic x linear)  gen  1x8")
        {
            simd_interpolation_throughput_impl(in_span, out_span, BENCH_SAMPLES, INTERP_FACTOR, cv<1u>, cv<8u>, gen_8);
        };
    }

    SECTION("scalar")
    {
        BENCHMARK("(cubic x linear)  naive scalar")
        {
            naive_cubic_linear_interpolation_throughput(in_span, out_span, BENCH_SAMPLES, INTERP_FACTOR);
        };
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// (cubic x cubic) — bicubic 2D
// ═══════════════════════════════════════════════════════════════════════════════

TEST_CASE("(cubic x cubic)", "[benchmark][interpolation][throughput]")
{
    auto [in, out, in_span, out_span] = make_buffers();

    auto gen_1 = create_interp_bicubic<float, 1>();
    auto gen_2 = create_interp_bicubic<float, 2>();
    auto gen_4 = create_interp_bicubic<float, 4>();
    auto gen_8 = create_interp_bicubic<float, 8>();

    SECTION("gen")
    {
        BENCHMARK("(cubic x cubic)   gen  1x1")
        {
            simd_interpolation_throughput_impl(in_span, out_span, BENCH_SAMPLES, INTERP_FACTOR, cv<1u>, cv<1u>, gen_1);
        };
        BENCHMARK("(cubic x cubic)   gen  1x2")
        {
            simd_interpolation_throughput_impl(in_span, out_span, BENCH_SAMPLES, INTERP_FACTOR, cv<1u>, cv<2u>, gen_2);
        };
        BENCHMARK("(cubic x cubic)   gen  1x4")
        {
            simd_interpolation_throughput_impl(in_span, out_span, BENCH_SAMPLES, INTERP_FACTOR, cv<1u>, cv<4u>, gen_4);
        };
        BENCHMARK("(cubic x cubic)   gen  1x8")
        {
            simd_interpolation_throughput_impl(in_span, out_span, BENCH_SAMPLES, INTERP_FACTOR, cv<1u>, cv<8u>, gen_8);
        };
    }

    SECTION("scalar")
    {
        BENCHMARK("(cubic x cubic)   naive scalar")
        {
            naive_bicubic_interpolation_throughput(in_span, out_span, BENCH_SAMPLES, INTERP_FACTOR);
        };
    }
}
