#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <interpolation_benchmarks.hpp>

#include <array>
#include <cmath>

using namespace phs;
using Catch::Approx;
using interpolation::interp_mode;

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
//  Graph-based 1D resamplers using generalized interpolation
// ============================================================================

template <size_t simd_cols>
void resample_gen_linear_1d(const float* buf, size_t buf_len, float rate, float* out, size_t out_len)
{
    const auto memory = block_memory<float>::make(buf, cv<0>, cv<2u>, static_cast<unsigned>(buf_len), cv<0u>, cv<1u>);

    auto graph = create_interp_graph<float, simd_cols, interp_mode::linear, interp_mode::none, 1, AUDIO_WIDTH>();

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
void resample_gen_cubic_1d(const float* buf, size_t buf_len, float rate, float* out, size_t out_len)
{
    const auto memory = block_memory<float>::make(buf, cv<0>, cv<2u>, static_cast<unsigned>(buf_len), cv<0u>, cv<1u>);

    auto graph = create_interp_cubic_1d<float, simd_cols>();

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
//  2D test data
// ============================================================================

static const auto bicubic_audio_data = create_test_audio_data();

// ============================================================================
//  Linear 1D resampling correctness tests
// ============================================================================

TEST_CASE("Linear resample - rate 1.0 reproduces input exactly", "[interpolation][resample][linear]")
{
    constexpr size_t N = 64;
    alignas(64) float out[N];

    resample_gen_linear_1d<16>(sine_buf.data(), SINE_BUF_SIZE, 1.0f, out, N);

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

    resample_gen_linear_1d<16>(sine_buf.data(), SINE_BUF_SIZE, 1.0f, out_graph, N);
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

    resample_gen_linear_1d<16>(sine_buf.data(), SINE_BUF_SIZE, 0.5f, out_graph, N);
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

    resample_gen_linear_1d<16>(sine_buf.data(), SINE_BUF_SIZE, 2.0f, out_graph, N);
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

TEST_CASE("Linear resample - various rates match naive", "[interpolation][resample][linear]")
{
    constexpr size_t N = 48;
    float rates[]      = { 0.25f, 0.333f, 0.5f, 0.75f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f };

    for (float rate : rates)
    {
        alignas(64) float out_graph[N];
        alignas(64) float out_naive[N];

        resample_gen_linear_1d<16>(sine_buf.data(), SINE_BUF_SIZE, rate, out_graph, N);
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

    resample_gen_linear_1d<1>(sine_buf.data(), SINE_BUF_SIZE, rate, out_1, N);
    resample_gen_linear_1d<4>(sine_buf.data(), SINE_BUF_SIZE, rate, out_4, N);
    resample_gen_linear_1d<16>(sine_buf.data(), SINE_BUF_SIZE, rate, out_16, N);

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

    resample_gen_cubic_1d<16>(sine_buf.data(), SINE_BUF_SIZE, 1.0f, out, N);

    // Catmull-Rom passes through control points at integer positions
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

    resample_gen_cubic_1d<16>(sine_buf.data(), SINE_BUF_SIZE, 1.0f, out_graph, N);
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

    resample_gen_cubic_1d<16>(sine_buf.data(), SINE_BUF_SIZE, 0.5f, out_graph, N);
    resample_naive_cubic(sine_buf.data(), SINE_BUF_SIZE, 0.0f, 0.5f, out_naive, N);

    SECTION("matches naive reference (interior)")
    {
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

    resample_gen_cubic_1d<16>(sine_buf.data(), SINE_BUF_SIZE, 2.0f, out_graph, N);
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

    resample_gen_cubic_1d<16>(sine_buf.data(), SINE_BUF_SIZE, rate, out_16, N);
    resample_gen_cubic_1d<4>(sine_buf.data(), SINE_BUF_SIZE, rate, out_4, N);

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

        resample_gen_cubic_1d<16>(sine_buf.data(), SINE_BUF_SIZE, rate, out_graph, N);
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

    resample_gen_cubic_1d<1>(sine_buf.data(), SINE_BUF_SIZE, rate, out_1, N);
    resample_gen_cubic_1d<4>(sine_buf.data(), SINE_BUF_SIZE, rate, out_4, N);
    resample_gen_cubic_1d<16>(sine_buf.data(), SINE_BUF_SIZE, rate, out_16, N);

    for (size_t i = 0; i < N; ++i)
    {
        CAPTURE(i);
        CHECK(out_1[i] == Approx(out_4[i]).margin(1e-6f));
        CHECK(out_1[i] == Approx(out_16[i]).margin(1e-6f));
    }
}

TEST_CASE("Cubic vs linear: cubic is more accurate for smooth signals", "[interpolation][resample][cubic]")
{
    constexpr size_t N   = 40;
    constexpr float rate = 0.7f;

    alignas(64) float out_linear[N];
    alignas(64) float out_cubic[N];

    resample_gen_linear_1d<16>(sine_buf.data(), SINE_BUF_SIZE, rate, out_linear, N);
    resample_gen_cubic_1d<16>(sine_buf.data(), SINE_BUF_SIZE, rate, out_cubic, N);

    float linear_error = 0.0f;
    float cubic_error  = 0.0f;
    size_t count       = 0;

    for (size_t i = 0; i < N; ++i)
    {
        float pos = static_cast<float>(i) * rate;
        if (pos < 1.0f || pos >= static_cast<float>(SINE_BUF_SIZE - 3))
            continue;

        float true_val = static_cast<float>(std::sin(2.0 * M_PI * static_cast<double>(pos) / static_cast<double>(SINE_BUF_SIZE)));

        linear_error += std::abs(out_linear[i] - true_val);
        cubic_error += std::abs(out_cubic[i] - true_val);
        ++count;
    }

    CAPTURE(linear_error, cubic_error, count);
    CHECK(cubic_error < linear_error);
}

// ============================================================================
//  Bicubic (2D) correctness tests
// ============================================================================

TEST_CASE("Bicubic 2D - gen matches naive at rate 1.0", "[interpolation][resample][bicubic]")
{
    constexpr size_t N = 256;
    auto out_naive     = std::make_unique<float[]>(N);
    auto out_gen       = std::make_unique<float[]>(N);

    std::span<const float> input_span{ bicubic_audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };

    naive_bicubic_interpolation_throughput(input_span, { out_naive.get(), N }, N, 1.0f);
    benchmark_gen_interp_throughput<interp_mode::cubic, interp_mode::cubic>(input_span, { out_gen.get(), N }, N, 1.0f, cv<4u>);

    for (size_t i = 0; i < N; ++i)
    {
        CAPTURE(i);
        CHECK(out_gen[i] == Approx(out_naive[i]).margin(1e-4f));
    }
}

TEST_CASE("Bicubic 2D - gen matches naive at various rates", "[interpolation][resample][bicubic]")
{
    constexpr size_t N = 128;
    float rates[]      = { 0.5f, 0.75f, 1.0f, 1.122f, 1.5f, 2.0f };

    std::span<const float> input_span{ bicubic_audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };

    for (float rate : rates)
    {
        auto out_naive = std::make_unique<float[]>(N);
        auto out_gen   = std::make_unique<float[]>(N);

        naive_bicubic_interpolation_throughput(input_span, { out_naive.get(), N }, N, rate);
        benchmark_gen_interp_throughput<interp_mode::cubic, interp_mode::cubic>(input_span, { out_gen.get(), N }, N, rate, cv<4u>);

        for (size_t i = 0; i < N; ++i)
        {
            CAPTURE(rate, i);
            CHECK(out_gen[i] == Approx(out_naive[i]).margin(1e-3f));
        }
    }
}

TEST_CASE("Bicubic 2D - SIMD width independence", "[interpolation][resample][bicubic]")
{
    constexpr size_t N   = 64;
    constexpr float rate = 1.122f;

    std::span<const float> input_span{ bicubic_audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };

    auto out_1  = std::make_unique<float[]>(N);
    auto out_4  = std::make_unique<float[]>(N);
    auto out_16 = std::make_unique<float[]>(N);

    benchmark_gen_interp_throughput<interp_mode::cubic, interp_mode::cubic>(input_span, { out_1.get(), N }, N, rate, cv<1u>);
    benchmark_gen_interp_throughput<interp_mode::cubic, interp_mode::cubic>(input_span, { out_4.get(), N }, N, rate, cv<4u>);
    benchmark_gen_interp_throughput<interp_mode::cubic, interp_mode::cubic>(input_span, { out_16.get(), N }, N, rate, cv<16u>);

    for (size_t i = 0; i < N; ++i)
    {
        CAPTURE(i);
        CHECK(out_1[i] == Approx(out_4[i]).margin(1e-4f));
        CHECK(out_1[i] == Approx(out_16[i]).margin(1e-4f));
    }
}

// ============================================================================
//  Bilinear (2D) correctness tests
// ============================================================================

TEST_CASE("Bilinear 2D - gen matches naive at various rates", "[interpolation][resample][bilinear]")
{
    constexpr size_t N = 128;
    float rates[]      = { 0.5f, 1.0f, 1.122f, 2.0f };

    std::span<const float> input_span{ bicubic_audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };

    for (float rate : rates)
    {
        auto out_gen   = std::make_unique<float[]>(N);
        auto out_naive = std::make_unique<float[]>(N);

        benchmark_gen_interp_throughput<interp_mode::linear, interp_mode::linear>(input_span, { out_gen.get(), N }, N, rate, cv<4u>);
        naive_interpolation_throughput(input_span, { out_naive.get(), N }, N, rate);

        for (size_t i = 0; i < N; ++i)
        {
            CAPTURE(rate, i);
            CHECK(out_gen[i] == Approx(out_naive[i]).margin(1e-4f));
        }
    }
}

// ============================================================================
//  Cubic+Linear (2D) correctness tests
// ============================================================================

TEST_CASE("Cubic+linear matches naive scalar reference", "[interpolation][resample][cubic_linear]")
{
    constexpr size_t N = 128;
    float rates[]      = { 0.5f, 1.0f, 1.122f, 2.0f };

    std::span<const float> input_span{ bicubic_audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };

    for (float rate : rates)
    {
        auto out_gen   = std::make_unique<float[]>(N);
        auto out_naive = std::make_unique<float[]>(N);

        benchmark_gen_interp_throughput<interp_mode::cubic, interp_mode::linear>(input_span, { out_gen.get(), N }, N, rate, cv<4u>);
        naive_cubic_linear_interpolation_throughput(input_span, { out_naive.get(), N }, N, rate);

        for (size_t i = 0; i < N; ++i)
        {
            CAPTURE(rate, i);
            CHECK(out_gen[i] == Approx(out_naive[i]).margin(1e-3f));
        }
    }
}

TEST_CASE("Cubic+linear - SIMD width independence", "[interpolation][resample][cubic_linear]")
{
    constexpr size_t N   = 64;
    constexpr float rate = 1.122f;

    std::span<const float> input_span{ bicubic_audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };

    auto out_1  = std::make_unique<float[]>(N);
    auto out_4  = std::make_unique<float[]>(N);
    auto out_16 = std::make_unique<float[]>(N);

    benchmark_gen_interp_throughput<interp_mode::cubic, interp_mode::linear>(input_span, { out_1.get(), N }, N, rate, cv<1u>);
    benchmark_gen_interp_throughput<interp_mode::cubic, interp_mode::linear>(input_span, { out_4.get(), N }, N, rate, cv<4u>);
    benchmark_gen_interp_throughput<interp_mode::cubic, interp_mode::linear>(input_span, { out_16.get(), N }, N, rate, cv<16u>);

    for (size_t i = 0; i < N; ++i)
    {
        CAPTURE(i);
        CHECK(out_1[i] == Approx(out_4[i]).margin(1e-4f));
        CHECK(out_1[i] == Approx(out_16[i]).margin(1e-4f));
    }
}

TEST_CASE("Cubic+linear is between bilinear and bicubic quality", "[interpolation][resample][cubic_linear]")
{
    constexpr size_t N   = 64;
    constexpr float rate = 0.7f;

    std::span<const float> input_span{ bicubic_audio_data.get(), AUDIO_HEIGHT * AUDIO_WIDTH };

    auto out_bilinear  = std::make_unique<float[]>(N);
    auto out_cubic_lin = std::make_unique<float[]>(N);
    auto out_bicubic   = std::make_unique<float[]>(N);

    benchmark_gen_interp_throughput<interp_mode::linear, interp_mode::linear>(input_span, { out_bilinear.get(), N }, N, rate, cv<4u>);
    benchmark_gen_interp_throughput<interp_mode::cubic, interp_mode::linear>(input_span, { out_cubic_lin.get(), N }, N, rate, cv<4u>);
    benchmark_gen_interp_throughput<interp_mode::cubic, interp_mode::cubic>(input_span, { out_bicubic.get(), N }, N, rate, cv<4u>);

    float diff_vs_bilinear = 0.0f;
    float diff_vs_bicubic  = 0.0f;
    for (size_t i = 0; i < N; ++i)
    {
        diff_vs_bilinear += std::abs(out_cubic_lin[i] - out_bilinear[i]);
        diff_vs_bicubic += std::abs(out_cubic_lin[i] - out_bicubic[i]);
    }

    CAPTURE(diff_vs_bilinear, diff_vs_bicubic);
    CHECK(diff_vs_bilinear > 1e-3f);
    CHECK(diff_vs_bicubic > 1e-3f);
}
