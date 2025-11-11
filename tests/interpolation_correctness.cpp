#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <interpolation_benchmarks.hpp>

#include <array>
#include <cmath>

using namespace phs;
using Catch::Approx;

// ============================================================================
//  Test data: sine wave buffer (deterministic, smooth, exercises interpolation)
// ============================================================================

template <size_t N>
auto make_sine_buffer()
{
    std::array<float, N> buf{};
    for (size_t i = 0; i < N; ++i)
        buf[i] = static_cast<float>(std::sin(2.0 * M_PI * static_cast<double>(i) / static_cast<double>(N)));
    return buf;
}

constexpr size_t SINE_BUF_SIZE = 256;
static const auto sine_buf     = make_sine_buffer<SINE_BUF_SIZE>();

// ============================================================================
//  1D naive references: scalar linear and cubic interpolation resamplers
// ============================================================================

__attribute__((noinline)) void resample_naive_linear(const float* buf, size_t buf_len, float start, float rate, float* out, size_t out_len)
{
    for (size_t i = 0; i < out_len; ++i)
    {
        float pos  = start + static_cast<float>(i) * rate;
        int idx    = static_cast<int>(std::floor(pos));
        float frac = pos - static_cast<float>(idx);

        if (idx < 0)
        {
            idx  = 0;
            frac = 0.0f;
        }
        if (idx >= static_cast<int>(buf_len) - 1)
        {
            idx  = static_cast<int>(buf_len) - 2;
            frac = 1.0f;
        }

        out[i] = buf[idx] * (1.0f - frac) + buf[idx + 1] * frac;
    }
}

__attribute__((noinline)) void resample_naive_cubic(const float* buf, size_t buf_len, float start, float rate, float* out, size_t out_len)
{
    for (size_t i = 0; i < out_len; ++i)
    {
        float pos  = start + static_cast<float>(i) * rate;
        i64 idx    = static_cast<i64>(std::floor(pos));
        float frac = pos - static_cast<float>(idx);

        // Clamp so all 4 taps (idx-1 .. idx+2) are valid
        if (idx < 1)
        {
            idx  = 1;
            frac = 0.0f;
        }
        if (idx >= static_cast<int>(buf_len) - 2)
        {
            idx  = static_cast<int>(buf_len) - 3;
            frac = 1.0f;
        }

        float a = buf[idx - 1];
        float b = buf[idx];
        float c = buf[idx + 1];
        float d = buf[idx + 2];

        // Catmull-Rom: P(t) = 0.5 * (2b + (-a+c)*t + (2a-5b+4c-d)*t² + (-a+3b-3c+d)*t³)
        float t2 = frac * frac;
        float t3 = t2 * frac;
        out[i]   = 0.5f * (2.0f * b + (-a + c) * frac + (2.0f * a - 5.0f * b + 4.0f * c - d) * t2 + (-a + 3.0f * b - 3.0f * c + d) * t3);
    }
}

// ============================================================================
//  Graph-based 1D resamplers (linear and cubic)
//
//  Buffer laid out as block_memory with row_stride=0 (1D mode).
//  col_offset = output sample index, cols_f = rate.
//  Output sample j reads from source position j * rate.
// ============================================================================

template <size_t simd_cols>
void resample_graph_linear(const float* buf, size_t buf_len, float rate, float* out, size_t out_len)
{
    const auto memory = block_memory<float>::make(buf, cv<0>, cv<2u>, static_cast<unsigned>(buf_len), cv<0u>, cv<1u>);

    auto graph = create_linear_interpolation_graph<float, simd_cols>();

    size_t processed = 0;
    while (processed < out_len)
    {
        using inputs_t = properties<inputs::cursor, inputs::audio_in_1, inputs::scale>;
        auto graph_inputs =
            inputs_t::make(cursor::make(cv<1u>, cv<simd_cols>, 0.0f, static_cast<float>(processed)), memory, has_scale::make(0.0f, rate));

        auto block_result = run_graph(graph_inputs, graph, cv<1u>, cv<simd_cols>);

        size_t count = std::min(simd_cols, out_len - processed);
        for (size_t i = 0; i < count; ++i)
            out[processed + i] = block_result[0, i];

        processed += simd_cols;
    }
}

template <size_t simd_cols>
void resample_graph_cubic(const float* buf, size_t buf_len, float rate, float* out, size_t out_len)
{
    const auto memory = block_memory<float>::make(buf, cv<0>, cv<2u>, static_cast<unsigned>(buf_len), cv<0u>, cv<1u>);

    auto graph = create_cubic_interpolation_graph<float, simd_cols>();

    size_t processed = 0;
    while (processed < out_len)
    {
        using inputs_t = properties<inputs::cursor, inputs::audio_in_1, inputs::scale>;
        auto graph_inputs =
            inputs_t::make(cursor::make(cv<1u>, cv<simd_cols>, 0.0f, static_cast<float>(processed)), memory, has_scale::make(0.0f, rate));

        auto block_result = run_graph(graph_inputs, graph, cv<1u>, cv<simd_cols>);

        size_t count = std::min(simd_cols, out_len - processed);
        for (size_t i = 0; i < count; ++i)
            out[processed + i] = block_result[0, i];

        processed += simd_cols;
    }
}

// ============================================================================
//  Moved from interpolation_benchmarks.cpp: 2D bilinear correctness
// ============================================================================

TEST_CASE("Interpolation correctness: SIMD matches naive (2D bilinear)", "[interpolation][correctness]")
{
    constexpr size_t TEST_SIZE = 64;
    auto test_data             = std::make_unique<float[]>(TEST_SIZE);
    auto test_data_out_naive   = std::make_unique<float[]>(TEST_SIZE);
    auto test_data_out_simd_1  = std::make_unique<float[]>(TEST_SIZE);
    auto test_data_out_simd_2  = std::make_unique<float[]>(TEST_SIZE);
    auto test_data_out_simd_4  = std::make_unique<float[]>(TEST_SIZE);
    auto test_data_out_simd_16 = std::make_unique<float[]>(TEST_SIZE);

    for (size_t i = 0; i < TEST_SIZE; ++i)
        test_data[i] = static_cast<float>(i) * 0.1f;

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

    constexpr auto compare = [](auto a, auto b)
    {
        float difference = 0.0;
        for (size_t i = 0; i < SAMPLE_COUNT; ++i)
            difference += std::abs(a[i] - b[i]);
        return difference;
    };
    CHECK(compare(test_data_out_naive.get(), test_data_out_simd_1.get()) < 1e-5);
    CHECK(compare(test_data_out_naive.get(), test_data_out_simd_2.get()) < 1e-5);
    CHECK(compare(test_data_out_naive.get(), test_data_out_simd_4.get()) < 1e-5);
    CHECK(compare(test_data_out_naive.get(), test_data_out_simd_16.get()) < 1e-5);
}

// ============================================================================
//  Linear 1D resampling correctness tests
// ============================================================================

TEST_CASE("Linear resample - rate 1.0 reproduces input exactly", "[interpolation][resample][linear]")
{
    constexpr size_t N = 64;
    alignas(64) float out[N];

    resample_graph_linear<16>(sine_buf.data(), SINE_BUF_SIZE, 1.0f, out, N);

    for (size_t i = 0; i < N; ++i)
    {
        CAPTURE(i);
        CHECK(out[i] == Approx(sine_buf[i]).margin(1e-6f));
    }
}

TEST_CASE("Linear resample - rate 1.0 graph matches naive", "[interpolation][resample][linear]")
{
    constexpr size_t N = 128;
    alignas(64) float out_graph[N];
    alignas(64) float out_naive[N];

    resample_graph_linear<16>(sine_buf.data(), SINE_BUF_SIZE, 1.0f, out_graph, N);
    resample_naive_linear(sine_buf.data(), SINE_BUF_SIZE, 0.0f, 1.0f, out_naive, N);

    for (size_t i = 0; i < N; ++i)
    {
        CAPTURE(i);
        CHECK(out_graph[i] == Approx(out_naive[i]).margin(1e-6f));
    }
}

TEST_CASE("Linear resample - rate 0.5 (upsample 2x)", "[interpolation][resample][linear]")
{
    constexpr size_t N = 64;
    alignas(64) float out_graph[N];
    alignas(64) float out_naive[N];

    resample_graph_linear<16>(sine_buf.data(), SINE_BUF_SIZE, 0.5f, out_graph, N);
    resample_naive_linear(sine_buf.data(), SINE_BUF_SIZE, 0.0f, 0.5f, out_naive, N);

    SECTION("matches naive reference")
    {
        for (size_t i = 0; i < N; ++i)
        {
            CAPTURE(i);
            CHECK(out_graph[i] == Approx(out_naive[i]).margin(1e-5f));
        }
    }

    SECTION("every other sample matches input exactly (sample-accurate)")
    {
        for (size_t i = 0; i < N; i += 2)
        {
            size_t src_idx = i / 2;
            CAPTURE(i, src_idx);
            CHECK(out_graph[i] == Approx(sine_buf[src_idx]).margin(1e-6f));
        }
    }
}

TEST_CASE("Linear resample - rate 2.0 (downsample 2x)", "[interpolation][resample][linear]")
{
    constexpr size_t N = 64;
    alignas(64) float out_graph[N];
    alignas(64) float out_naive[N];

    resample_graph_linear<16>(sine_buf.data(), SINE_BUF_SIZE, 2.0f, out_graph, N);
    resample_naive_linear(sine_buf.data(), SINE_BUF_SIZE, 0.0f, 2.0f, out_naive, N);

    SECTION("matches naive reference")
    {
        for (size_t i = 0; i < N; ++i)
        {
            CAPTURE(i);
            CHECK(out_graph[i] == Approx(out_naive[i]).margin(1e-5f));
        }
    }

    SECTION("samples correspond to every-other input sample (sample-accurate)")
    {
        for (size_t i = 0; i < N; ++i)
        {
            size_t src_idx = i * 2;
            if (src_idx < SINE_BUF_SIZE - 1)
            {
                CAPTURE(i, src_idx);
                CHECK(out_graph[i] == Approx(sine_buf[src_idx]).margin(1e-6f));
            }
        }
    }
}

TEST_CASE("Linear resample - concatenation across chunk sizes", "[interpolation][resample][linear]")
{
    constexpr size_t N   = 64;
    constexpr float rate = 0.7f;

    alignas(64) float out_16[N];
    alignas(64) float out_4[N];

    resample_graph_linear<16>(sine_buf.data(), SINE_BUF_SIZE, rate, out_16, N);
    resample_graph_linear<4>(sine_buf.data(), SINE_BUF_SIZE, rate, out_4, N);

    for (size_t i = 0; i < N; ++i)
    {
        CAPTURE(i);
        CHECK(out_16[i] == Approx(out_4[i]).margin(1e-6f));
    }
}

TEST_CASE("Linear resample - various rates match naive", "[interpolation][resample][linear]")
{
    constexpr size_t N = 48;
    float rates[]      = { 0.25f, 0.333f, 0.5f, 0.75f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f };

    for (float rate : rates)
    {
        alignas(64) float out_graph[N];
        alignas(64) float out_naive[N];

        resample_graph_linear<16>(sine_buf.data(), SINE_BUF_SIZE, rate, out_graph, N);
        resample_naive_linear(sine_buf.data(), SINE_BUF_SIZE, 0.0f, rate, out_naive, N);

        for (size_t i = 0; i < N; ++i)
        {
            float pos = static_cast<float>(i) * rate;
            if (pos >= static_cast<float>(SINE_BUF_SIZE - 1))
                break;
            CAPTURE(rate, i, pos);
            CHECK(out_graph[i] == Approx(out_naive[i]).margin(1e-5f));
        }
    }
}

TEST_CASE("Linear resample - SIMD width independence", "[interpolation][resample][linear]")
{
    constexpr size_t N   = 64;
    constexpr float rate = 1.122f;

    alignas(64) float out_1[N];
    alignas(64) float out_4[N];
    alignas(64) float out_16[N];

    resample_graph_linear<1>(sine_buf.data(), SINE_BUF_SIZE, rate, out_1, N);
    resample_graph_linear<4>(sine_buf.data(), SINE_BUF_SIZE, rate, out_4, N);
    resample_graph_linear<16>(sine_buf.data(), SINE_BUF_SIZE, rate, out_16, N);

    for (size_t i = 0; i < N; ++i)
    {
        CAPTURE(i);
        CHECK(out_1[i] == Approx(out_4[i]).margin(1e-6f));
        CHECK(out_1[i] == Approx(out_16[i]).margin(1e-6f));
    }
}

// ============================================================================
//  Cubic 1D resampling correctness tests
// ============================================================================

TEST_CASE("Cubic resample - rate 1.0 reproduces input at integer positions", "[interpolation][resample][cubic]")
{
    constexpr size_t N = 60;
    alignas(64) float out[N];

    // Start at 1 to avoid boundary (tap p-1 at index 0 would be -1)
    // The graph uses block_memory clamping, but naive clamps at idx=1
    resample_graph_cubic<16>(sine_buf.data(), SINE_BUF_SIZE, 1.0f, out, N);

    // Catmull-Rom passes through control points at integer positions
    // Skip first sample (boundary effects from p-1 tap) and check from index 1 onwards
    for (size_t i = 1; i < N; ++i)
    {
        CAPTURE(i);
        CHECK(out[i] == Approx(sine_buf[i]).margin(1e-5f));
    }
}

TEST_CASE("Cubic resample - rate 1.0 graph matches naive", "[interpolation][resample][cubic]")
{
    constexpr size_t N = 64;
    alignas(64) float out_graph[N];
    alignas(64) float out_naive[N];

    resample_graph_cubic<16>(sine_buf.data(), SINE_BUF_SIZE, 1.0f, out_graph, N);
    resample_naive_cubic(sine_buf.data(), SINE_BUF_SIZE, 0.0f, 1.0f, out_naive, N);

    // Skip boundaries where clamping behavior may differ
    for (size_t i = 2; i < N - 2; ++i)
    {
        CAPTURE(i);
        CHECK(out_graph[i] == Approx(out_naive[i]).margin(1e-5f));
    }
}

TEST_CASE("Cubic resample - rate 0.5 (upsample 2x)", "[interpolation][resample][cubic]")
{
    constexpr size_t N = 60;
    alignas(64) float out_graph[N];
    alignas(64) float out_naive[N];

    resample_graph_cubic<16>(sine_buf.data(), SINE_BUF_SIZE, 0.5f, out_graph, N);
    resample_naive_cubic(sine_buf.data(), SINE_BUF_SIZE, 0.0f, 0.5f, out_naive, N);

    SECTION("matches naive reference (interior)")
    {
        // Skip first few and last few due to boundary clamping
        for (size_t i = 4; i < N - 4; ++i)
        {
            CAPTURE(i);
            CHECK(out_graph[i] == Approx(out_naive[i]).margin(1e-4f));
        }
    }

    SECTION("every other sample matches input at integer positions (Catmull-Rom passthrough)")
    {
        for (size_t i = 4; i < N - 4; i += 2)
        {
            size_t src_idx = i / 2;
            CAPTURE(i, src_idx);
            CHECK(out_graph[i] == Approx(sine_buf[src_idx]).margin(1e-5f));
        }
    }
}

TEST_CASE("Cubic resample - rate 2.0 (downsample 2x)", "[interpolation][resample][cubic]")
{
    constexpr size_t N = 60;
    alignas(64) float out_graph[N];
    alignas(64) float out_naive[N];

    resample_graph_cubic<16>(sine_buf.data(), SINE_BUF_SIZE, 2.0f, out_graph, N);
    resample_naive_cubic(sine_buf.data(), SINE_BUF_SIZE, 0.0f, 2.0f, out_naive, N);

    SECTION("matches naive reference (interior)")
    {
        for (size_t i = 2; i < N - 2; ++i)
        {
            CAPTURE(i);
            CHECK(out_graph[i] == Approx(out_naive[i]).margin(1e-4f));
        }
    }

    SECTION("samples at integer source positions match input (Catmull-Rom passthrough)")
    {
        for (size_t i = 1; i < N - 1; ++i)
        {
            size_t src_idx = i * 2;
            if (src_idx >= 2 && src_idx < SINE_BUF_SIZE - 2)
            {
                CAPTURE(i, src_idx);
                CHECK(out_graph[i] == Approx(sine_buf[src_idx]).margin(1e-5f));
            }
        }
    }
}

TEST_CASE("Cubic resample - concatenation across chunk sizes", "[interpolation][resample][cubic]")
{
    constexpr size_t N   = 64;
    constexpr float rate = 0.7f;

    alignas(64) float out_16[N];
    alignas(64) float out_4[N];

    resample_graph_cubic<16>(sine_buf.data(), SINE_BUF_SIZE, rate, out_16, N);
    resample_graph_cubic<4>(sine_buf.data(), SINE_BUF_SIZE, rate, out_4, N);

    for (size_t i = 0; i < N; ++i)
    {
        CAPTURE(i);
        CHECK(out_16[i] == Approx(out_4[i]).margin(1e-6f));
    }
}

TEST_CASE("Cubic resample - various rates match naive", "[interpolation][resample][cubic]")
{
    constexpr size_t N = 40;
    float rates[]      = { 0.25f, 0.333f, 0.5f, 0.75f, 1.0f, 1.5f, 2.0f, 3.0f };

    for (float rate : rates)
    {
        alignas(64) float out_graph[N];
        alignas(64) float out_naive[N];

        resample_graph_cubic<16>(sine_buf.data(), SINE_BUF_SIZE, rate, out_graph, N);
        resample_naive_cubic(sine_buf.data(), SINE_BUF_SIZE, 0.0f, rate, out_naive, N);

        // Check interior samples (skip boundaries where clamping differs)
        for (size_t i = 0; i < N; ++i)
        {
            float pos = static_cast<float>(i) * rate;
            if (pos < 1.0f || pos >= static_cast<float>(SINE_BUF_SIZE - 3))
                continue;
            CAPTURE(rate, i, pos);
            CHECK(out_graph[i] == Approx(out_naive[i]).margin(1e-4f));
        }
    }
}

TEST_CASE("Cubic resample - non-uniform rates match naive", "[interpolation][resample][cubic]")
{
    constexpr size_t N = 40;
    float rates[]      = { 1.37f, 0.618f, 0.7854f, 2.718f, 0.4321f };

    for (float rate : rates)
    {
        alignas(64) float out_graph[N];
        alignas(64) float out_naive[N];

        resample_graph_cubic<16>(sine_buf.data(), SINE_BUF_SIZE, rate, out_graph, N);
        resample_naive_cubic(sine_buf.data(), SINE_BUF_SIZE, 0.0f, rate, out_naive, N);

        for (size_t i = 0; i < N; ++i)
        {
            float pos = static_cast<float>(i) * rate;
            if (pos < 1.0f || pos >= static_cast<float>(SINE_BUF_SIZE - 3))
                continue;
            CAPTURE(rate, i, pos);
            CHECK(out_graph[i] == Approx(out_naive[i]).margin(1e-4f));
        }
    }
}

TEST_CASE("Cubic resample - SIMD width independence", "[interpolation][resample][cubic]")
{
    constexpr size_t N   = 64;
    constexpr float rate = 1.122f;

    alignas(64) float out_1[N];
    alignas(64) float out_4[N];
    alignas(64) float out_16[N];

    resample_graph_cubic<1>(sine_buf.data(), SINE_BUF_SIZE, rate, out_1, N);
    resample_graph_cubic<4>(sine_buf.data(), SINE_BUF_SIZE, rate, out_4, N);
    resample_graph_cubic<16>(sine_buf.data(), SINE_BUF_SIZE, rate, out_16, N);

    for (size_t i = 0; i < N; ++i)
    {
        CAPTURE(i);
        CHECK(out_1[i] == Approx(out_4[i]).margin(1e-6f));
        CHECK(out_1[i] == Approx(out_16[i]).margin(1e-6f));
    }
}

TEST_CASE("Cubic vs linear: cubic is more accurate for smooth signals", "[interpolation][resample][cubic]")
{
    // For a sine wave, cubic interpolation should be closer to the true sin() value
    // than linear interpolation at fractional positions
    constexpr size_t N   = 40;
    constexpr float rate = 0.7f; // Non-integer rate forces interpolation at fractional positions

    alignas(64) float out_linear[N];
    alignas(64) float out_cubic[N];

    resample_graph_linear<16>(sine_buf.data(), SINE_BUF_SIZE, rate, out_linear, N);
    resample_graph_cubic<16>(sine_buf.data(), SINE_BUF_SIZE, rate, out_cubic, N);

    // Compute ground truth: sin at exact fractional positions
    float linear_error = 0.0f;
    float cubic_error  = 0.0f;
    size_t count       = 0;

    for (size_t i = 0; i < N; ++i)
    {
        float pos = static_cast<float>(i) * rate;
        if (pos < 1.0f || pos >= static_cast<float>(SINE_BUF_SIZE - 3))
            continue;

        // True value at this position
        float true_val = static_cast<float>(std::sin(2.0 * M_PI * static_cast<double>(pos) / static_cast<double>(SINE_BUF_SIZE)));

        linear_error += std::abs(out_linear[i] - true_val);
        cubic_error += std::abs(out_cubic[i] - true_val);
        ++count;
    }

    CAPTURE(linear_error, cubic_error, count);
    CHECK(cubic_error < linear_error);
}

// ============================================================================
//  Benchmarks (behind flag)
// ============================================================================

#ifdef ENABLE_BENCHMARKS

#include <catch2/benchmark/catch_benchmark.hpp>

TEST_CASE("Resample benchmarks: linear naive vs graph", "[interpolation][resample][linear][benchmark]")
{
    constexpr size_t N   = 1024;
    constexpr float rate = 1.122f;
    alignas(64) float out[N];

    BENCHMARK("Naive scalar linear 1D")
    {
        resample_naive_linear(sine_buf.data(), SINE_BUF_SIZE, 0.0f, rate, out, N);
        return out[N / 2];
    };

    BENCHMARK("Graph linear 1D (chunk=4)")
    {
        resample_graph_linear<4>(sine_buf.data(), SINE_BUF_SIZE, rate, out, N);
        return out[N / 2];
    };

    BENCHMARK("Graph linear 1D (chunk=16)")
    {
        resample_graph_linear<16>(sine_buf.data(), SINE_BUF_SIZE, rate, out, N);
        return out[N / 2];
    };
}

TEST_CASE("Resample benchmarks: cubic naive vs graph", "[interpolation][resample][cubic][benchmark]")
{
    constexpr size_t N   = 1024;
    constexpr float rate = 1.122f;
    alignas(64) float out[N];

    BENCHMARK("Naive scalar cubic 1D")
    {
        resample_naive_cubic(sine_buf.data(), SINE_BUF_SIZE, 0.0f, rate, out, N);
        return out[N / 2];
    };

    BENCHMARK("Graph cubic 1D (chunk=4)")
    {
        resample_graph_cubic<4>(sine_buf.data(), SINE_BUF_SIZE, rate, out, N);
        return out[N / 2];
    };

    BENCHMARK("Graph cubic 1D (chunk=16)")
    {
        resample_graph_cubic<16>(sine_buf.data(), SINE_BUF_SIZE, rate, out, N);
        return out[N / 2];
    };
}

#endif // ENABLE_BENCHMARKS
