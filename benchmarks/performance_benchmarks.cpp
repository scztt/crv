#include <crv/graph/graph_processing.hpp>
#include <crv/graph/memory.hpp>
#include <crv/meta_iterator.hpp>
#include <crv/node_syntax.hpp>
#include <crv/simd/all.hpp>
#include <crv/simd/block_functions.hpp>
#include <crv/util/Macros.h>
#include <graph_helpers.hpp>

THIRD_PARTY_INCLUDES_BEGIN
#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/catch_test_macros.hpp>
THIRD_PARTY_INCLUDES_END

#include <array>
#include <cstdint>
#include <numeric>

using namespace crv;

// Assembly marker for code generation analysis
#define ASM_MARKER(name) asm volatile("# " name " start" ::: "memory")

template <auto rows, auto cols, typename inputs_t>
auto make_visitor(inputs_t const& inputs, size_t row_offset, size_t col_offset)
{
    return graph_visitor<rows, cols, inputs_t const&>{ inputs, row_offset, col_offset };
}

// Simple value iterator for benchmarks
template <size_t RowStep, size_t ColStep>
struct value_iterator
{
    static constexpr size_t row_step = RowStep;
    static constexpr size_t col_step = ColStep;

    int value;

    // Initialize with a starting value
    value_iterator(int start_value = 0)
        : value(start_value)
    {
    }

    void prepare_next()
    {
        value = (value + 1) % 1000000;
    }

    int get() const
    {
        return value;
    }
};

///////////////////////////////////////////////////////
// ALIGNMENT THEORY DEMONSTRATION
///////////////////////////////////////////////////////

// CASE 1: Perfect alignment - should generate single ldr q0, [x0]
extern "C" __attribute__((noinline, used)) simd::block<float, 1, 4, axis::col> test_perfect_aligned(const float* ptr)
{
    ASM_MARKER("test_perfect_aligned");
    auto block = block_memory<float>::make(ptr, cv<0>, cv<4>, cv<4>, cv<4>, cv<1>);
    return block.load_simd<1, 4>(cv<0u>, cv<0u>);
}

// CASE 2: Known unaligned by 4 bytes - should generate efficient unaligned load
extern "C" __attribute__((noinline, used)) simd::block<float, 1, 4, axis::col> test_unaligned_by_4(const float* ptr)
{
    ASM_MARKER("test_unaligned_by_4");
    auto block = block_memory<float>::make(ptr, cv<4>, cv<4>, cv<4>, cv<4>, cv<1>);
    return block.load_simd<1, 4>(cv<0u>, cv<0u>);
}

// CASE 3: Known unaligned by 8 bytes - still compile-time known
extern "C" __attribute__((noinline, used)) simd::block<float, 1, 4, axis::col> test_unaligned_by_8(const float* ptr)
{
    ASM_MARKER("test_unaligned_by_8");
    auto block = block_memory<float>::make(ptr, cv<8>, cv<4>, cv<4>, cv<4>, cv<1>);
    return block.load_simd<1, 4>(cv<0u>, cv<0u>);
}

// CASE 4: Strided load with perfect alignment
extern "C" __attribute__((noinline, used)) simd::block<float, 1, 4, axis::col> test_strided_aligned(const float* ptr)
{
    ASM_MARKER("test_strided_aligned");
    auto block = block_memory<float>::make(ptr, cv<0>, cv<4>, cv<4>, cv<4>, cv<2>);
    return block.load_simd<1, 4>(cv<0u>, cv<0u>);
}

// CASE 5: Row broadcast (stride=0) - should generate dup v0.4s, w8
extern "C" __attribute__((noinline, used)) simd::block<float, 4, 1, axis::col> test_row_broadcast(const float* ptr)
{
    ASM_MARKER("test_row_broadcast");
    auto block = block_memory<float>::make(ptr, cv<0>, cv<4>, cv<4>, cv<0>, cv<1>);
    return block.load_simd<4, 1>(cv<0u>, cv<0u>);
}

// CASE 6: Column broadcast (stride=0) - broadcast down a column
extern "C" __attribute__((noinline, used)) simd::block<float, 1, 4, axis::col> test_col_broadcast(const float* ptr)
{
    ASM_MARKER("test_col_broadcast");
    auto block = block_memory<float>::make(ptr, cv<0>, cv<4>, cv<4>, cv<4>, cv<0>);
    return block.load_simd<1, 4>(cv<0u>, cv<0u>);
}

// CASE 7: 2x2 block operations
extern "C" __attribute__((noinline, used)) simd::block<float, 2, 2, axis::col> test_2x2_broadcast(const float* ptr)
{
    ASM_MARKER("test_2x2_broadcast");
    auto block = block_memory<float>::make(ptr, cv<0>, cv<4>, cv<4>, cv<0>, cv<0>);
    return block.load_simd<2, 2>(cv<0u>, cv<0u>);
}

// CASE 8: Runtime alignment - forces runtime checks
extern "C" __attribute__((noinline, used)) simd::block<float, 1, 4, axis::col> test_runtime_alignment(const float* ptr, size_t alignment)
{
    ASM_MARKER("test_runtime_alignment");
    auto block = block_memory<float>::make(ptr, alignment, cv<4>, cv<4>, cv<4>, cv<1>);
    return block.load_simd<1, 4>(cv<0u>, cv<0u>);
}

// CASE 9: Larger vectors
extern "C" __attribute__((noinline, used)) simd::block<float, 1, 8, axis::col> test_8_element_aligned(const float* ptr)
{
    ASM_MARKER("test_8_element_aligned");
    auto block = block_memory<float>::make(ptr, cv<0>, cv<4>, cv<8>, cv<8>, cv<1>);
    return block.load_simd<1, 8>(cv<0u>, cv<0u>);
}

TEST_CASE("Code Generation Analysis", "[performance][codegen]")
{
    SECTION("Memory alignment effects")
    {
        alignas(16) std::array<float, 64> test_data;
        std::iota(test_data.begin(), test_data.end(), 1.0f);

        // Test perfect alignment
        auto result1 = test_perfect_aligned(test_data.data());
        CHECK(result1(0, 0) == 1.0f);

        // Test unaligned access
        auto result2 = test_unaligned_by_4(test_data.data());
        CHECK(result2(0, 0) != 0.0f);

        // Test broadcast patterns
        auto result3 = test_2x2_broadcast(test_data.data());
        CHECK(result3(0, 0) == result3(1, 1));
    }
}

#ifdef ENABLE_BENCHMARKS

TEST_CASE("SIMD Performance Benchmarks", "[performance][simd]")
{
    alignas(32) std::array<float, 1024> test_data;
    std::iota(test_data.begin(), test_data.end(), 1.0f);

    BENCHMARK("Aligned SIMD load (4 elements)")
    {
        return test_perfect_aligned(test_data.data());
    };

    BENCHMARK("Unaligned SIMD load (4 elements)")
    {
        return test_unaligned_by_4(test_data.data());
    };

    BENCHMARK("Strided SIMD load")
    {
        return test_strided_aligned(test_data.data());
    };

    BENCHMARK("Broadcast load")
    {
        return test_col_broadcast(test_data.data());
    };

    BENCHMARK("Large vector load (8 elements)")
    {
        return test_8_element_aligned(test_data.data());
    };

    BENCHMARK("Runtime alignment check")
    {
        return test_runtime_alignment(test_data.data(), 0);
    };
}

TEST_CASE("Meta-Iterator Performance", "[performance][meta_iterator]")
{
    constexpr size_t BUFFER_SIZE = 1024u;
    alignas(32) std::array<float, BUFFER_SIZE> input_buffer;
    alignas(32) std::array<float, BUFFER_SIZE> output_buffer;

    std::iota(input_buffer.begin(), input_buffer.end(), 1.0f);

    SECTION("Uniform pattern optimization")
    {
        BENCHMARK("Uniform 1x1 pattern")
        {
            // Simulate uniform 1x1 access pattern
            auto iter = value_iterator<1, 1>(0);
            auto meta = meta_iter::make_meta_iterator<1, 1>(std::move(iter));

            float sum = 0.0f;
            for (size_t row = 0; row < 32; ++row)
            {
                for (size_t col = 0; col < 32; ++col)
                {
                    meta.step(row, col);
                    sum += input_buffer[meta.template get<0>().get() % BUFFER_SIZE];
                }
            }
            return sum;
        };

        BENCHMARK("Uniform 1x4 pattern")
        {
            // Simulate uniform 1x4 access pattern
            auto iter = value_iterator<1, 4>(0);
            auto meta = meta_iter::make_meta_iterator<1, 4>(std::move(iter));

            float sum = 0.0f;
            for (size_t row = 0; row < 32; row += 1)
            {
                for (size_t col = 0; col < 32; col += 4)
                {
                    meta.step(row, col);
                    int idx = meta.template get<0>().get() % (BUFFER_SIZE - 3);
                    sum += input_buffer[idx] + input_buffer[idx + 1] + input_buffer[idx + 2] + input_buffer[idx + 3];
                }
            }
            return sum;
        };

        BENCHMARK("Uniform 4x4 pattern")
        {
            // Simulate uniform 4x4 access pattern
            auto iter = value_iterator<4, 4>(0);
            auto meta = meta_iter::make_meta_iterator<4, 4>(std::move(iter));

            float sum = 0.0f;
            for (size_t row = 0; row < 32; row += 4)
            {
                for (size_t col = 0; col < 32; col += 4)
                {
                    meta.step(row, col);
                    int base_idx = meta.template get<0>().get() % (BUFFER_SIZE - 15);
                    // Simulate 4x4 block access
                    for (size_t r = 0; r < 4; ++r)
                    {
                        for (size_t c = 0; c < 4; ++c)
                        {
                            sum += input_buffer[base_idx + r * 4 + c];
                        }
                    }
                }
            }
            return sum;
        };
    }

    SECTION("Mixed pattern performance")
    {
        BENCHMARK("Mixed pattern (alternating 1x1, 1x4)")
        {
            float sum = 0.0f;
            for (size_t i = 0; i < BUFFER_SIZE; i += 5)
            {
                // 1x1 access
                sum += input_buffer[i];

                // 1x4 access (if space available)
                if (i + 4 < BUFFER_SIZE)
                {
                    auto block = block_memory<float>::make(input_buffer.data() + i + 1, cv<0>, cv<4>, cv<4>, cv<4>, cv<1>)
                                     .load_simd<1, 4>(cv<0>, cv<0>);

                    sum += block(0, 0) + block(0, 1) + block(0, 2) + block(0, 3);
                }
            }
            return sum;
        };

        BENCHMARK("Power-of-2 stride pattern")
        {
            float sum = 0.0f;
            for (size_t stride = 1; stride <= 8; stride *= 2)
            {
                for (size_t i = 0; i < BUFFER_SIZE; i += stride * 4)
                {
                    if (i + stride * 3 < BUFFER_SIZE)
                    {
                        sum += input_buffer[i] + input_buffer[i + stride] + input_buffer[i + stride * 2] + input_buffer[i + stride * 3];
                    }
                }
            }
            return sum;
        };

        BENCHMARK("Prime number stride pattern")
        {
            constexpr std::array<size_t, 4> primes = { 3, 5, 7, 11 };
            float sum                              = 0.0f;

            for (auto stride : primes)
            {
                for (size_t i = 0; i < BUFFER_SIZE; i += stride)
                {
                    sum += input_buffer[i];
                }
            }
            return sum;
        };
    }
}

TEST_CASE("Real-world Simulation Benchmarks", "[performance][simulation]")
{
    constexpr size_t AUDIO_BUFFER_SIZE = 512;
    constexpr size_t KERNEL_SIZE       = 32;

    alignas(32) std::array<float, AUDIO_BUFFER_SIZE> audio_input;
    alignas(32) std::array<float, AUDIO_BUFFER_SIZE> audio_output;
    alignas(32) std::array<float, KERNEL_SIZE> convolution_kernel;

    std::iota(audio_input.begin(), audio_input.end(), 1.0f);
    std::fill(convolution_kernel.begin(), convolution_kernel.end(), 0.1f);

    BENCHMARK("Convolution with uniform SIMD")
    {
        std::fill(audio_output.begin(), audio_output.end(), 0.0f);

        for (size_t i = 0; i < AUDIO_BUFFER_SIZE - KERNEL_SIZE; i += 4)
        {
            auto input_block =
                block_memory<float>::make(audio_input.data() + i, cv<0>, cv<4>, cv<4>, cv<4>, cv<1>).load_simd<1, 4>(cv<0>, cv<0>);

            auto kernel_block =
                block_memory<float>::make(convolution_kernel.data(), cv<0>, cv<4>, cv<4>, cv<4>, cv<1>).load_simd<1, 4>(cv<0>, cv<0>);

            auto result = input_block * kernel_block;

            audio_output[i]     = result(0, 0);
            audio_output[i + 1] = result(0, 1);
            audio_output[i + 2] = result(0, 2);
            audio_output[i + 3] = result(0, 3);
        }
        return audio_output[0];
    };

    BENCHMARK("Multi-rate audio processing")
    {
        std::fill(audio_output.begin(), audio_output.end(), 0.0f);

        // Simulate 2x upsampling with interpolation
        for (size_t i = 0; i < AUDIO_BUFFER_SIZE / 2; ++i)
        {
            float current = audio_input[i];
            float next    = (i + 1 < AUDIO_BUFFER_SIZE) ? audio_input[i + 1] : 0.0f;

            audio_output[i * 2]     = current;
            audio_output[i * 2 + 1] = (current + next) * 0.5f;
        }
        return audio_output[0];
    };
}

TEST_CASE("Scaling Performance Tests", "[performance][scaling]")
{
    SECTION("Vector size scaling")
    {
        constexpr std::array<size_t, 5> sizes = { 64, 128, 256, 512, 1024 };

        for (auto size : sizes)
        {
            std::vector<float> data(size);
            std::iota(data.begin(), data.end(), 1.0f);

            auto benchmark_name = "Vector operation size " + std::to_string(size);

            BENCHMARK(benchmark_name.c_str())
            {
                float sum = 0.0f;
                for (size_t i = 0; i < size; i += 4)
                {
                    if (i + 3 < size)
                    {
                        sum += data[i] + data[i + 1] + data[i + 2] + data[i + 3];
                    }
                }
                return sum;
            };
        }
    }

    SECTION("Graph complexity scaling")
    {
        // Test performance as graph complexity increases
        BENCHMARK("Simple linear graph (4 nodes)")
        {
            // Would need actual graph processing code
            return 0.0f;
        };

        BENCHMARK("Diamond graph (4 nodes)")
        {
            // Would need actual graph processing code
            return 0.0f;
        };

        BENCHMARK("Complex branching graph (16 nodes)")
        {
            // Would need actual graph processing code
            return 0.0f;
        };
    }
}

#endif // ENABLE_BENCHMARKS

TEST_CASE("Performance Verification Tests", "[performance][verification]")
{
    SECTION("Alignment verification")
    {
        alignas(16) std::array<float, 64> test_data;
        auto ptr = reinterpret_cast<uintptr_t>(test_data.data());
        CHECK(ptr % 16 == 0);
    }

    SECTION("Code generation smoke tests")
    {
        alignas(16) std::array<float, 64> test_data;
        std::iota(test_data.begin(), test_data.end(), 1.0f);

        // Verify all code generation functions work
        auto result1 = test_perfect_aligned(test_data.data());
        auto result2 = test_unaligned_by_4(test_data.data());
        auto result3 = test_strided_aligned(test_data.data());
        auto result4 = test_col_broadcast(test_data.data());
        auto result5 = test_8_element_aligned(test_data.data());

        // Basic sanity checks
        CHECK(result1(0, 0) > 0.0f);
        CHECK(result2(0, 0) > 0.0f);
        CHECK(result3(0, 0) > 0.0f);
        CHECK(result4(0, 0) > 0.0f);
        CHECK(result5(0, 0) > 0.0f);
    }
}

// Naive + graph + tables + naive_additive_synth all live in this shared header
// so the asm-dump probes (further below, behind CRV_ASM_PROBE_BUILD) can also use them.
#include "additive_synth_common.hpp"

TEST_CASE("Subgraph performance")
{
    namespace n = nodes;
    using additive_synth::inputs_t;

    SECTION("2x2 processing")
    {
        auto inputs = inputs_t::make(
            cv<128>, // count
            cv<90.0>, // fundamental
            cv<560.0>, // formant_freq
            cv<150.0>, // formant_width
            cv<1.0>, // formant_amp
            cv<5.0> // formant_detune
        );

        auto run_test = [&](auto rows, auto cols, auto sub_rows, auto sub_cols)
        {
            constexpr auto count = n::input(props::count);
            constexpr auto sum   = n::subgraph_sum<sub_rows, sub_cols, double>(count, n::cursor(), additive_synth::make_partial_graph<cv<true>>())(
                n::input(props::fundamental), n::input(props::formant_freq), n::input(props::formant_width), n::input(props::formant_amp),
                n::input(props::formant_detune));

            constexpr auto graph = digraph::make_graph(sum);

            constexpr auto samples = 1024;
            std::array<double, samples> result_buffer{};
            for (auto i = 0; i < samples; i += cols)
            {
                auto result    = visit_fold(make_visitor<rows, cols>(inputs, 0, i), graph);
                auto res_block = unwrap_value(result);
                for (size_t j = 0; j < cols; ++j)
                {
                    result_buffer[i + j] = res_block(0, j);
                }
            }
            return result_buffer;
        };

        BENCHMARK("1x1 graph, 1x1 subgraph")
        {
            return run_test(cv<1>, cv<1>, cv<1>, cv<1>);
        };

        BENCHMARK("1x4 graph, 1x4 subgraph")
        {
            return run_test(cv<1>, cv<4>, cv<1>, cv<4>);
        };

        BENCHMARK("4x4 graph, 16x4 subgraph")
        {
            return run_test(cv<4>, cv<4>, cv<16>, cv<4>);
        };

        BENCHMARK("1x4 graph, 4x1 subgraph")
        {
            return run_test(cv<1>, cv<4>, cv<4>, cv<1>);
        };

        BENCHMARK("1x4 graph, 8x1 subgraph")
        {
            return run_test(cv<1>, cv<4>, cv<8>, cv<1>);
        };

        BENCHMARK("1x4 graph, 16x1 subgraph")
        {
            return run_test(cv<1>, cv<4>, cv<16>, cv<1>);
        };

        BENCHMARK("1x4 graph, 32x1 subgraph")
        {
            return run_test(cv<1>, cv<4>, cv<32>, cv<1>);
        };

        BENCHMARK("1x2 graph, 2x2 subgraph")
        {
            return run_test(cv<1>, cv<2>, cv<2>, cv<2>);
        };

        BENCHMARK("1x2 graph, 8x2 subgraph")
        {
            return run_test(cv<1>, cv<2>, cv<8>, cv<2>);
        };

        BENCHMARK("1x2 graph, 16x2 subgraph")
        {
            return run_test(cv<1>, cv<2>, cv<16>, cv<2>);
        };

        BENCHMARK("1x2 graph, 32x2 subgraph")
        {
            return run_test(cv<1>, cv<2>, cv<32>, cv<2>);
        };

        BENCHMARK("1x4 graph, 1x1 subgraph")
        {
            return run_test(cv<1>, cv<4>, cv<1>, cv<1>);
        };

        BENCHMARK("1x8 graph, 1x16 subgraph")
        {
            return run_test(cv<1>, cv<8>, cv<1>, cv<16>);
        };

        BENCHMARK("1x16 graph, 1x16 subgraph")
        {
            return run_test(cv<1>, cv<16>, cv<1>, cv<16>);
        };
    }

    SECTION("Compare to naive implementation")
    {
        // Same parameters as the graph test
        const int count            = 128;
        const float fundamental    = 90.0f;
        const float formant_freq   = 560.0f;
        const float formant_width  = 150.0f;
        const float formant_amp    = 1.0f;
        const float formant_detune = 5.0f;

        auto naive_result = additive_synth::naive_additive_synth(count, fundamental, formant_freq, formant_width, formant_amp, formant_detune);

        // Benchmark the naive version
        BENCHMARK("Naive additive synth")
        {
            return additive_synth::naive_additive_synth(count, fundamental, formant_freq, formant_width, formant_amp, formant_detune);
        };

        // Basic sanity check
        bool has_non_zero = false;
        for (auto sample : naive_result)
        {
            if (std::abs(sample) > 1e-6f)
            {
                has_non_zero = true;
                break;
            }
        }
        CHECK(has_non_zero);
    }
}

// ============================================================================
// Assembly-dump probe functions
// ============================================================================
//
// Two side-by-side implementations of the same additive synth, exposed as
// extern "C" noinline functions so the `asm` cmake target produces clean,
// comparable disassembly in cmake-build-*/asm/performance_benchmarks.s.
//
// Both write to a caller-provided output buffer so the compiler can't elide
// the work as dead. The output is read by the caller (verified equivalent).
//
// Usage:
//   cmake --build cmake-build-RelWithDebInfo --target asm
//   less cmake-build-RelWithDebInfo/asm/performance_benchmarks.s
//
// Compare the symbols `crv_probe_naive` and `crv_probe_graph_1x4_16x1` to
// see codegen differences between the naive scalar loop and the "best"
// graph config (1x4 outer block, 16x1 voice-parallel subgraph).

namespace crv_probe
{

// The naive scalar implementation, written through the noinline boundary.
extern "C" __attribute__((noinline, used))
void crv_probe_naive(double* out)
{
    using namespace additive_synth;
    auto result = naive_additive_synth(
        test_count, test_fundamental, test_formant_freq,
        test_formant_width, test_formant_amp, test_formant_detune);
    for (std::size_t i = 0; i < output_samples; ++i)
    {
        out[i] = result[i];
    }
}

// The graph implementation at the best-config block shape:
//   outer block:    1x4 (one voice, 4 samples per visit_fold call)
//   subgraph block: 16x1 (16 voices summed per inner step, 1 sample at a time)
//
// Two probes here:
//   _cascade — historical hoist (max=16, min=1): pre-instantiates 5 visitor
//              specializations (16, 8, 4, 2, 1), but only the 16-row one runs
//              since count=128 divides evenly. 16 × 256 = 4096 trampoline calls.
//   _single  — collapsed hoist (max=16, min=16): one specialization only,
//              asserts count is a multiple of 16. 1 × 256 = 256 trampoline calls.
extern "C" __attribute__((noinline, used))
void crv_probe_graph_1x4_16x1_cascade(double* out)
{
    using namespace crv;
    using namespace additive_synth;
    namespace n = crv::nodes;

    auto inputs = inputs_t::make(
        cv<test_count>,
        cv<test_fundamental>,
        cv<test_formant_freq>,
        cv<test_formant_width>,
        cv<test_formant_amp>,
        cv<test_formant_detune>);

    constexpr auto count = n::input(props::count);
    constexpr auto sum   = n::subgraph_sum<16, 1, double, 1, 1>(
        count, n::cursor(), make_partial_graph<cv<true>>())(
            n::input(props::fundamental), n::input(props::formant_freq),
            n::input(props::formant_width), n::input(props::formant_amp),
            n::input(props::formant_detune));

    constexpr auto graph = digraph::make_graph(sum);

    constexpr std::size_t cols = 4;
    for (std::size_t i = 0; i < output_samples; i += cols)
    {
        auto result    = visit_fold(make_visitor<1, cols>(inputs, 0, i), graph);
        auto res_block = unwrap_value(result);
        for (std::size_t j = 0; j < cols; ++j)
        {
            out[i + j] = res_block(0, j);
        }
    }
}

extern "C" __attribute__((noinline, used))
void crv_probe_graph_1x4_16x1_single(double* out)
{
    using namespace crv;
    using namespace additive_synth;
    namespace n = crv::nodes;

    auto inputs = inputs_t::make(
        cv<test_count>,
        cv<test_fundamental>,
        cv<test_formant_freq>,
        cv<test_formant_width>,
        cv<test_formant_amp>,
        cv<test_formant_detune>);

    constexpr auto count = n::input(props::count);
    // max_rows = min_rows = 16: one specialization, asserts 128 % 16 == 0.
    constexpr auto sum   = n::subgraph_sum<16, 1, double, 16, 1>(
        count, n::cursor(), make_partial_graph<cv<true>>())(
            n::input(props::fundamental), n::input(props::formant_freq),
            n::input(props::formant_width), n::input(props::formant_amp),
            n::input(props::formant_detune));

    constexpr auto graph = digraph::make_graph(sum);

    constexpr std::size_t cols = 4;
    for (std::size_t i = 0; i < output_samples; i += cols)
    {
        auto result    = visit_fold(make_visitor<1, cols>(inputs, 0, i), graph);
        auto res_block = unwrap_value(result);
        for (std::size_t j = 0; j < cols; ++j)
        {
            out[i + j] = res_block(0, j);
        }
    }
}

} // namespace crv_probe
