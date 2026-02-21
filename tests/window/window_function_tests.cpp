#include <crv/basic_types.hpp>
#include <crv/compile_time_values.hpp>
#include <crv/graph/digraph.hpp>
#include <crv/node_syntax.hpp>
#include <crv/util/Macros.h>
#include <graph_helpers.hpp>

THIRD_PARTY_INCLUDES_BEGIN
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
THIRD_PARTY_INCLUDES_END

#include <array>
#include <cmath>

using namespace crv;
using namespace digraph;
using Catch::Approx;

///////////////////////////////////////////////////////
// Helpers
///////////////////////////////////////////////////////

// Evaluate a graph at given dimensions, returning the unwrapped result block.
// The graph must be a pure function of cursor (no external inputs).
template <size_t rows, size_t cols, typename graph_t>
auto eval_graph(const graph_t& graph, size_t row_offset = 0, size_t col_offset = 0)
{
    auto empty_inputs = std::tuple{};
    auto visitor      = graph_visitor<rows, cols, decltype(empty_inputs)>{ empty_inputs, row_offset, col_offset };
    return unwrap_value(visit_fold(visitor, with_options<rows, cols>(graph)));
}

// Reference Hann window: w(n) = 0.5 - 0.5 * cos(2π * phase)
inline float ref_hann(float phase)
{
    return 0.5f - 0.5f * std::cos(2.0f * static_cast<float>(M_PI) * phase);
}

// Reference Hamming window: w(n) = 0.54 - 0.46 * cos(2π * phase)
inline float ref_hamming(float phase)
{
    return 0.54f - 0.46f * std::cos(2.0f * static_cast<float>(M_PI) * phase);
}

// Reference Blackman window: w(n) = 0.42 - 0.5 * cos(2π * phase) + 0.08 * cos(4π * phase)
inline float ref_blackman(float phase)
{
    constexpr float pi2 = 2.0f * static_cast<float>(M_PI);
    return 0.42f - 0.5f * std::cos(pi2 * phase) + 0.08f * std::cos(2.0f * pi2 * phase);
}

///////////////////////////////////////////////////////
// Window function graphs
///////////////////////////////////////////////////////
//
// All window functions take a phase node (0..1) and return the window value.
// These are pure graph computations using existing n:: math ops.
//

namespace n = nodes;

// Hann: 0.5 - 0.5 * cos(2π * phase)
consteval auto hann_window(auto phase)
{
    return n::constant<0.5f>() - n::constant<0.5f>() * n::cos(n::constant<2.0f>() * n::pi<float>() * phase);
}

// Hamming: 0.54 - 0.46 * cos(2π * phase)
consteval auto hamming_window(auto phase)
{
    return n::constant<0.54f>() - n::constant<0.46f>() * n::cos(n::constant<2.0f>() * n::pi<float>() * phase);
}

// Blackman: 0.42 - 0.5 * cos(2π * phase) + 0.08 * cos(4π * phase)
consteval auto blackman_window(auto phase)
{
    auto two_pi_phase = n::constant<2.0f>() * n::pi<float>() * phase;
    return n::constant<0.42f>() - n::constant<0.5f>() * n::cos(two_pi_phase)
           + n::constant<0.08f>() * n::cos(n::constant<2.0f>() * two_pi_phase);
}

// abs op for use in triangular window (no n::abs in node_syntax yet)
constexpr auto abs_op = [](auto val)
{
    if constexpr (simd::is_block<decltype(unwrap_value(val))>)
    {
        constexpr auto f = [](auto v)
        {
            return simd::for_each(
                [](auto x)
                {
                    return std::fabs(x);
                },
                v);
        };
        return apply_values<f>(val);
    }
    else
    {
        return std::fabs(val);
    }
};

constexpr auto n_abs(auto x)
{
    return make_node(abs_op, make_node(x));
}

// Triangular: 1 - |2*phase - 1|
constexpr auto triangular_window(auto phase)
{
    return n::constant<1.0f>() - n_abs(n::constant<2.0f>() * phase - n::constant<1.0f>());
}

///////////////////////////////////////////////////////
// Phase ramp helper — builds the common pattern for all window tests
///////////////////////////////////////////////////////
//
// Builds: phase_i = (col_offset + i) * scale
// where i = 0..cols-1 within each evaluation chunk.
// The scale factor is 1/(N-1) so phase goes from 0 to 1 across N samples.

template <size_t N>
constexpr auto make_phase_ramp()
{
    auto cursor = n::cursor();
    auto index  = n::cast<float>(n::property(cursor, props::col_offset)) + n::steps<float>(cv<0>, cv<1>, n::property(cursor, props::cols));
    return index * n::constant<1.0f / (N - 1)>();
}

///////////////////////////////////////////////////////
// Tests
///////////////////////////////////////////////////////

TEST_CASE("Hann window - small block", "[window][hann]")
{
    constexpr size_t N = 8;

    constexpr auto graph = make_graph(
        []()
        {
            auto phase = make_phase_ramp<N>();
            return hann_window(phase);
        });

    auto result = eval_graph<1, N>(graph);

    SECTION("boundary values")
    {
        CHECK(result.at(0, 0) == Approx(0.0f).margin(1e-6f));
        CHECK(result.at(0, N - 1) == Approx(0.0f).margin(1e-6f));
    }

    SECTION("center value")
    {
        float mid_low  = ref_hann(3.0f / 7.0f);
        float mid_high = ref_hann(4.0f / 7.0f);
        CHECK(result.at(0, 3) == Approx(mid_low).margin(1e-5f));
        CHECK(result.at(0, 4) == Approx(mid_high).margin(1e-5f));
    }

    SECTION("all values match reference")
    {
        for (size_t i = 0; i < N; ++i)
        {
            float p        = static_cast<float>(i) / (N - 1);
            float expected = ref_hann(p);
            CAPTURE(i, p, expected);
            CHECK(result.at(0, i) == Approx(expected).margin(1e-5f));
        }
    }
}

TEST_CASE("Hann window - medium block (100 samples)", "[window][hann]")
{
    constexpr size_t N     = 100;
    constexpr size_t chunk = 4;

    constexpr auto graph = make_graph(
        []() consteval
        {
            auto phase = make_phase_ramp<N>();
            return hann_window(phase);
        });

    SECTION("spot checks")
    {
        auto first_chunk = eval_graph<1, chunk>(graph, 0, 0);
        CHECK(first_chunk.at(0, 0) == Approx(0.0f).margin(1e-6f));

        auto last_chunk = eval_graph<1, chunk>(graph, 0, N - chunk);
        CHECK(last_chunk.at(0, chunk - 1) == Approx(0.0f).margin(1e-6f));

        auto mid_chunk = eval_graph<1, chunk>(graph, 0, 48);
        for (size_t i = 0; i < chunk; ++i)
        {
            float p        = static_cast<float>(48 + i) / (N - 1);
            float expected = ref_hann(p);
            CHECK(mid_chunk.at(0, i) == Approx(expected).margin(1e-5f));
        }
    }

    SECTION("full sweep matches reference")
    {
        for (size_t offset = 0; offset < N; offset += chunk)
        {
            size_t this_chunk = std::min(chunk, N - offset);
            auto result       = eval_graph<1, chunk>(graph, 0, offset);
            for (size_t i = 0; i < this_chunk; ++i)
            {
                float p        = static_cast<float>(offset + i) / (N - 1);
                float expected = ref_hann(p);
                CAPTURE(offset, i, p, expected);
                CHECK(result.at(0, i) == Approx(expected).margin(1e-5f));
            }
        }
    }
}

TEST_CASE("Hann window - large block (1000 samples)", "[window][hann]")
{
    constexpr size_t N     = 1000;
    constexpr size_t chunk = 4;

    constexpr auto graph = make_graph(
        []() consteval
        {
            auto phase = make_phase_ramp<N>();
            return hann_window(phase);
        });

    SECTION("boundaries")
    {
        auto first = eval_graph<1, chunk>(graph, 0, 0);
        auto last  = eval_graph<1, chunk>(graph, 0, N - chunk);
        CHECK(first.at(0, 0) == Approx(0.0f).margin(1e-6f));
        CHECK(last.at(0, chunk - 1) == Approx(0.0f).margin(1e-6f));
    }

    SECTION("symmetry")
    {
        for (size_t offset = 0; offset < N / 2; offset += chunk)
        {
            auto front = eval_graph<1, chunk>(graph, 0, offset);
            auto back  = eval_graph<1, chunk>(graph, 0, N - chunk - offset);
            for (size_t i = 0; i < chunk; ++i)
            {
                size_t mirror = chunk - 1 - i;
                CAPTURE(offset, i);
                CHECK(front.at(0, i) == Approx(back.at(0, mirror)).margin(1e-5f));
            }
        }
    }

    SECTION("monotonicity in first half")
    {
        float prev = 0.0f;
        for (size_t offset = 0; offset <= N / 2; offset += chunk)
        {
            auto result = eval_graph<1, chunk>(graph, 0, offset);
            for (size_t i = 0; i < chunk && (offset + i) <= N / 2; ++i)
            {
                float val = result.at(0, i);
                CHECK(val >= prev - 1e-6f);
                prev = val;
            }
        }
    }

    SECTION("sampled values")
    {
        for (size_t i = 0; i < N; i += 100)
        {
            size_t aligned_offset = (i / chunk) * chunk;
            size_t within         = i - aligned_offset;
            auto result           = eval_graph<1, chunk>(graph, 0, aligned_offset);
            float p               = static_cast<float>(i) / (N - 1);
            float expected        = ref_hann(p);
            CAPTURE(i, p, expected);
            CHECK(result.at(0, within) == Approx(expected).margin(1e-5f));
        }
    }
}

TEST_CASE("Hamming window", "[window][hamming]")
{
    constexpr size_t N = 8;

    constexpr auto graph = make_graph(
        []() consteval
        {
            auto phase = make_phase_ramp<N>();
            return hamming_window(phase);
        });

    auto result = eval_graph<1, N>(graph);

    SECTION("boundaries - Hamming doesn't reach zero")
    {
        CHECK(result.at(0, 0) == Approx(0.08f).margin(1e-5f));
        CHECK(result.at(0, N - 1) == Approx(0.08f).margin(1e-5f));
    }

    SECTION("all values match reference")
    {
        for (size_t i = 0; i < N; ++i)
        {
            float p        = static_cast<float>(i) / (N - 1);
            float expected = ref_hamming(p);
            CAPTURE(i, p, expected);
            CHECK(result.at(0, i) == Approx(expected).margin(1e-5f));
        }
    }
}

TEST_CASE("Blackman window", "[window][blackman]")
{
    constexpr size_t N = 8;

    constexpr auto graph = make_graph(
        []() consteval
        {
            auto phase = make_phase_ramp<N>();
            return blackman_window(phase);
        });

    auto result = eval_graph<1, N>(graph);

    SECTION("boundaries - Blackman reaches zero")
    {
        CHECK(result.at(0, 0) == Approx(0.0f).margin(1e-5f));
        CHECK(result.at(0, N - 1) == Approx(0.0f).margin(1e-5f));
    }

    SECTION("all values match reference")
    {
        for (size_t i = 0; i < N; ++i)
        {
            float p        = static_cast<float>(i) / (N - 1);
            float expected = ref_blackman(p);
            CAPTURE(i, p, expected);
            CHECK(result.at(0, i) == Approx(expected).margin(1e-5f));
        }
    }
}

TEST_CASE("Window functions - resampled to various sizes", "[window][resample]")
{
    SECTION("Hann at 16 samples")
    {
        constexpr size_t N   = 16;
        constexpr auto graph = make_graph(
            []() consteval
            {
                auto phase = make_phase_ramp<N>();
                return hann_window(phase);
            });

        auto result = eval_graph<1, N>(graph);
        for (size_t i = 0; i < N; ++i)
        {
            float p = static_cast<float>(i) / (N - 1);
            CHECK(result.at(0, i) == Approx(ref_hann(p)).margin(1e-5f));
        }
    }

    SECTION("Hann at 32 samples")
    {
        constexpr size_t N     = 32;
        constexpr size_t chunk = 8;
        constexpr auto graph   = make_graph(
            []() consteval
            {
                auto phase = make_phase_ramp<N>();
                return hann_window(phase);
            });

        for (size_t offset = 0; offset < N; offset += chunk)
        {
            auto result = eval_graph<1, chunk>(graph, 0, offset);
            for (size_t i = 0; i < chunk; ++i)
            {
                float p = static_cast<float>(offset + i) / (N - 1);
                CHECK(result.at(0, i) == Approx(ref_hann(p)).margin(1e-5f));
            }
        }
    }

    SECTION("Blackman at 32 samples")
    {
        constexpr size_t N     = 32;
        constexpr size_t chunk = 8;
        constexpr auto graph   = make_graph(
            []() consteval
            {
                auto phase = make_phase_ramp<N>();
                return blackman_window(phase);
            });

        for (size_t offset = 0; offset < N; offset += chunk)
        {
            auto result = eval_graph<1, chunk>(graph, 0, offset);
            for (size_t i = 0; i < chunk; ++i)
            {
                float p = static_cast<float>(offset + i) / (N - 1);
                CHECK(result.at(0, i) == Approx(ref_blackman(p)).margin(1e-5f));
            }
        }
    }
}

// Hann with configurable cos function
constexpr auto hann_window_algo(auto cos_fn, auto phase)
{
    return n::constant<0.5f>() - n::constant<0.5f>() * cos_fn(n::constant<2.0f>() * n::pi<float>() * phase);
}

TEST_CASE("Hann window properties", "[window][hann][properties]")
{
    constexpr size_t N     = 64;
    constexpr size_t chunk = 8;

    constexpr auto graph = make_graph(
        []() consteval
        {
            auto phase = make_phase_ramp<N>();
            return hann_window(phase);
        });

    SECTION("all values in [0, 1]")
    {
        for (size_t offset = 0; offset < N; offset += chunk)
        {
            auto result = eval_graph<1, chunk>(graph, 0, offset);
            for (size_t i = 0; i < chunk && (offset + i) < N; ++i)
            {
                float val = result.at(0, i);
                CHECK(val >= -1e-6f);
                CHECK(val <= 1.0f + 1e-6f);
            }
        }
    }

    SECTION("peak value is 1.0")
    {
        float max_val = 0.0f;
        for (size_t offset = 0; offset < N; offset += chunk)
        {
            auto result = eval_graph<1, chunk>(graph, 0, offset);
            for (size_t i = 0; i < chunk && (offset + i) < N; ++i)
            {
                max_val = std::max(max_val, static_cast<float>(result.at(0, i)));
            }
        }
        CHECK(max_val == Approx(1.0f).margin(0.02f));
    }
}

///////////////////////////////////////////////////////
// Benchmarks
///////////////////////////////////////////////////////

#ifdef ENABLE_BENCHMARKS

#include <catch2/benchmark/catch_benchmark.hpp>

// Scalar reference Hann
__attribute__((noinline)) void hann_reference_scalar(float* out, size_t N)
{
    for (size_t i = 0; i < N; ++i)
    {
        float phase = static_cast<float>(i) / static_cast<float>(N - 1);
        out[i]      = 0.5f - 0.5f * std::cosf(2.0f * static_cast<float>(M_PI) * phase);
    }
}

// Scalar reference triangular
__attribute__((noinline)) void triangular_reference_scalar(float* out, size_t N)
{
    for (size_t i = 0; i < N; ++i)
    {
        float phase = static_cast<float>(i) / static_cast<float>(N - 1);
        out[i]      = 1.0f - std::fabsf(2.0f * phase - 1.0f);
    }
}

// Graph-based window evaluation helper: sweeps chunks across N samples
template <size_t chunk, typename graph_t>
__attribute__((noinline)) void eval_window_graph(const graph_t& graph, float* out, size_t N)
{
    for (size_t offset = 0; offset < N; offset += chunk)
    {
        auto result = eval_graph<1, chunk>(graph, 0, offset);
        for (size_t i = 0; i < chunk && (offset + i) < N; ++i)
        {
            out[offset + i] = result.at(0, i);
        }
    }
}

TEST_CASE("Window function benchmarks", "[window][benchmark]")
{
    constexpr size_t N     = 1024;
    constexpr size_t chunk = 16;

    alignas(64) float out[N];

    // Build graphs for each algo variant
    constexpr auto hann_pure_graph = make_graph(
        []() consteval
        {
            return hann_window_algo(n::cos, make_phase_ramp<N>());
        });
    constexpr auto hann_poly_graph = make_graph(
        []() consteval
        {
            return hann_window_algo(n::cos, make_phase_ramp<N>());
        });
    constexpr auto hann_fast_graph = make_graph(
        []() consteval
        {
            return hann_window_algo(n::cos_fast, make_phase_ramp<N>());
        });
    constexpr auto tri_graph = make_graph(
        []() consteval
        {
            return triangular_window(make_phase_ramp<N>());
        });

    BENCHMARK("Hann reference (scalar std::cos)")
    {
        hann_reference_scalar(out, N);
        return out[N / 2];
    };

    BENCHMARK("Hann graph (pure = std::cos)")
    {
        eval_window_graph<chunk>(hann_pure_graph, out, N);
        return out[N / 2];
    };

    BENCHMARK("Hann graph (poly = Taylor)")
    {
        eval_window_graph<chunk>(hann_poly_graph, out, N);
        return out[N / 2];
    };

    BENCHMARK("Hann graph (fast = parabola SIMD)")
    {
        eval_window_graph<chunk>(hann_fast_graph, out, N);
        return out[N / 2];
    };

    BENCHMARK("Triangular reference (scalar)")
    {
        triangular_reference_scalar(out, N);
        return out[N / 2];
    };

    BENCHMARK("Triangular graph (SIMD)")
    {
        eval_window_graph<chunk>(tri_graph, out, N);
        return out[N / 2];
    };
}

#endif // ENABLE_BENCHMARKS
