// Window function assembly analysis
//
// Each function computes a 16-sample window where the runtime argument `scale`
// controls the phase range. scale=1.0 gives the full window (phase 0..1),
// scale=0.1 gives the first 10% (phase 0..0.1).
//
// The key insight: the phase ramp depends on the runtime argument, so the
// compiler CANNOT precompute the window into rodata. It must generate actual
// SIMD arithmetic at runtime.
//
// Build Release, then dump:
//   llvm-objdump -d --disassemble-symbols=_hann_reference,...  cmake-build-Release/tests

#include <basic_types.hpp>
#include <compile_time_values.hpp>
#include <graph/digraph.hpp>
#include <graph_helpers.hpp>
#include <node_syntax.hpp>
#include <simd/block.hpp>
#include <simd/vector.hpp>
#include <simd/vector_functions.hpp>

#include <array>
#include <cmath>

using namespace phs;
using namespace digraph;

// ============================================================================
//  REFERENCE (naive, scalar) implementations
// ============================================================================

// Hann: out[i] = 0.5 - 0.5 * cos(2π * scale * i / (N-1))
extern "C" __attribute__((noinline))
void hann_reference(float scale, float* __restrict__ out)
{
    constexpr int N = 16;
    for (int i = 0; i < N; ++i)
    {
        float phase = scale * static_cast<float>(i) / (N - 1);
        out[i] = 0.5f - 0.5f * std::cosf(2.0f * static_cast<float>(M_PI) * phase);
    }
}

// Triangular: out[i] = 1 - |2 * scale * i/(N-1) - 1|
extern "C" __attribute__((noinline))
void triangular_reference(float scale, float* __restrict__ out)
{
    constexpr int N = 16;
    for (int i = 0; i < N; ++i)
    {
        float phase = scale * static_cast<float>(i) / (N - 1);
        out[i] = 1.0f - std::fabsf(2.0f * phase - 1.0f);
    }
}

// ============================================================================
//  GRAPH-BASED implementations
// ============================================================================

namespace n = nodes;

// Phase ramp: input<0>() * i / (N-1) for i = 0..N-1
// input<0>() is the runtime scale factor.
template <size_t N>
constexpr auto make_scaled_phase()
{
    constexpr auto cursor = n::cursor();
    constexpr auto index  = n::cast<float>(n::property(cursor, props::col_offset))
                          + n::steps<float>(cv<0>, cv<1>, n::property(cursor, props::cols));
    return n::input<0>() * index * n::constant<1.0f / (N - 1)>();
}

// Hann: 0.5 - 0.5 * cos(2π * phase)
constexpr auto make_hann_graph()
{
    constexpr auto phase = make_scaled_phase<16>();
    constexpr auto hann  = n::constant<0.5f>()
                         - n::constant<0.5f>() * n::cos(n::constant<2.0f>() * n::pi<float>() * phase);
    return make_graph(hann);
}

// abs op for use in triangular window
constexpr auto abs_op = [](auto val)
{
    if constexpr (simd::is_block<decltype(unwrap_value(val))>)
    {
        constexpr auto f = [](auto v)
        {
            return simd::for_each(
                [](auto x) { return std::fabs(x); }, v);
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
constexpr auto make_triangular_graph()
{
    constexpr auto phase = make_scaled_phase<16>();
    constexpr auto tri   = n::constant<1.0f>()
                         - n_abs(n::constant<2.0f>() * phase - n::constant<1.0f>());
    return make_graph(tri);
}

// ============================================================================
//  MANUAL SIMD implementations (direct vector ops, no graph)
// ============================================================================

extern "C" __attribute__((noinline))
simd::block<float, 1, 16, axis::col> hann_manual_simd(float scale)
{
    using block_t = simd::block<float, 1, 16, axis::col>;

    // Build phase ramp: scale * i / 15
    simd::vector<float, 16> phase{};
    for (int i = 0; i < 16; ++i)
        phase[i] = scale * static_cast<float>(i) / 15.0f;

    // cos(2π * phase) element-wise
    simd::vector<float, 16> cos_result{};
    for (int i = 0; i < 16; ++i)
        cos_result[i] = std::cosf(2.0f * static_cast<float>(M_PI) * phase[i]);

    // 0.5 - 0.5 * cos_result
    auto half     = simd::vector_filled<16>(0.5f);
    auto hann_vec = half - half * cos_result;

    return block_t(hann_vec);
}

extern "C" __attribute__((noinline))
simd::block<float, 1, 16, axis::col> triangular_manual_simd(float scale)
{
    using block_t = simd::block<float, 1, 16, axis::col>;

    // Build phase ramp: scale * i / 15
    simd::vector<float, 16> phase{};
    for (int i = 0; i < 16; ++i)
        phase[i] = scale * static_cast<float>(i) / 15.0f;

    // 1 - |2*phase - 1|
    auto two   = simd::vector_filled<16>(2.0f);
    auto one   = simd::vector_filled<16>(1.0f);
    auto inner = two * phase - one;

    simd::vector<float, 16> abs_inner{};
    for (int i = 0; i < 16; ++i)
        abs_inner[i] = std::fabsf(inner[i]);

    auto tri_vec = one - abs_inner;
    return block_t(tri_vec);
}

// ============================================================================
//  GRAPH-BASED extern C wrappers
// ============================================================================

// Hann with fast cos approximation (pure arithmetic, no library calls)
constexpr auto make_hann_graph_fast()
{
    constexpr auto phase = make_scaled_phase<16>();
    constexpr auto hann  = n::constant<0.5f>()
                         - n::constant<0.5f>() * n::cos<math::sin_algo::fast>(
                             n::constant<2.0f>() * n::pi<float>() * phase);
    return make_graph(hann);
}

static constexpr auto hann_graph       = make_hann_graph();
static constexpr auto hann_graph_fast  = make_hann_graph_fast();
static constexpr auto triangular_graph = make_triangular_graph();

extern "C" __attribute__((noinline))
simd::block<float, 1, 16, axis::col> hann_graph_simd(float scale)
{
    auto inputs  = std::make_tuple(scale);
    auto visitor = graph_visitor<1, 16, decltype(inputs)>{ inputs, 0, 0 };
    return unwrap_value(visit_fold(visitor, with_options<1, 16>(hann_graph)));
}

extern "C" __attribute__((noinline))
simd::block<float, 1, 16, axis::col> triangular_graph_simd(float scale)
{
    auto inputs  = std::make_tuple(scale);
    auto visitor = graph_visitor<1, 16, decltype(inputs)>{ inputs, 0, 0 };
    return unwrap_value(visit_fold(visitor, with_options<1, 16>(triangular_graph)));
}

extern "C" __attribute__((noinline))
simd::block<float, 1, 16, axis::col> hann_graph_fast_simd(float scale)
{
    auto inputs  = std::make_tuple(scale);
    auto visitor = graph_visitor<1, 16, decltype(inputs)>{ inputs, 0, 0 };
    return unwrap_value(visit_fold(visitor, with_options<1, 16>(hann_graph_fast)));
}

// ============================================================================
//  Verification tests
// ============================================================================

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

using Catch::Approx;

TEST_CASE("Window assembly functions produce correct output", "[window][assembly]")
{
    SECTION("Hann implementations agree")
    {
        for (float scale : { 0.1f, 0.5f, 1.0f, 2.0f })
        {
            CAPTURE(scale);
            float ref[16];
            hann_reference(scale, ref);
            auto manual = hann_manual_simd(scale);
            auto graph  = hann_graph_simd(scale);

            for (int i = 0; i < 16; ++i)
            {
                CAPTURE(i);
                CHECK(manual.at(0, i) == Approx(ref[i]).margin(1e-5f));
                CHECK(static_cast<float>(graph.at(0, i)) == Approx(ref[i]).margin(1e-5f));
            }
        }
    }

    SECTION("Hann fast approximation agrees within tolerance")
    {
        for (float scale : { 0.1f, 0.5f, 1.0f, 2.0f })
        {
            CAPTURE(scale);
            float ref[16];
            hann_reference(scale, ref);
            auto graph_fast = hann_graph_fast_simd(scale);

            for (int i = 0; i < 16; ++i)
            {
                CAPTURE(i);
                CHECK(static_cast<float>(graph_fast.at(0, i)) == Approx(ref[i]).margin(1e-2f));
            }
        }
    }

    SECTION("Triangular implementations agree")
    {
        for (float scale : { 0.1f, 0.5f, 1.0f, 2.0f })
        {
            CAPTURE(scale);
            float ref[16];
            triangular_reference(scale, ref);
            auto manual = triangular_manual_simd(scale);
            auto graph  = triangular_graph_simd(scale);

            for (int i = 0; i < 16; ++i)
            {
                CAPTURE(i);
                CHECK(manual.at(0, i) == Approx(ref[i]).margin(1e-5f));
                CHECK(static_cast<float>(graph.at(0, i)) == Approx(ref[i]).margin(1e-5f));
            }
        }
    }
}
