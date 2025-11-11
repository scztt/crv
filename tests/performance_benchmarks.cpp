#include "simd/block_functions.hpp"
#include <graph/graph_processing.hpp>
#include <graph/memory.hpp>
#include <graph_helpers.hpp>
#include <meta_iterator.hpp>
#include <node_syntax.hpp>
#include <simd/all.hpp>
#include <util/Macros.h>

THIRD_PARTY_INCLUDES_BEGIN
#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/catch_test_macros.hpp>
THIRD_PARTY_INCLUDES_END

#include <array>
#include <cstdint>
#include <numeric>

using namespace phs;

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

// ==============================================================================
//               ALIGNMENT THEORY DEMONSTRATION
// ==============================================================================

// CASE 1: Perfect alignment - should generate single ldr q0, [x0]
extern "C" __attribute__((noinline)) simd::block<float, 1, 4, axis::col> test_perfect_aligned(const float* ptr)
{
    ASM_MARKER("test_perfect_aligned");
    auto block = block_memory<float>::make(ptr, cv<0>, cv<4>, cv<4>, cv<4>, cv<1>);
    return block.load_simd<1, 4>(cv<0u>, cv<0u>);
}

// CASE 2: Known unaligned by 4 bytes - should generate efficient unaligned load
extern "C" __attribute__((noinline)) simd::block<float, 1, 4, axis::col> test_unaligned_by_4(const float* ptr)
{
    ASM_MARKER("test_unaligned_by_4");
    auto block = block_memory<float>::make(ptr, cv<4>, cv<4>, cv<4>, cv<4>, cv<1>);
    return block.load_simd<1, 4>(cv<0u>, cv<0u>);
}

// CASE 3: Known unaligned by 8 bytes - still compile-time known
extern "C" __attribute__((noinline)) simd::block<float, 1, 4, axis::col> test_unaligned_by_8(const float* ptr)
{
    ASM_MARKER("test_unaligned_by_8");
    auto block = block_memory<float>::make(ptr, cv<8>, cv<4>, cv<4>, cv<4>, cv<1>);
    return block.load_simd<1, 4>(cv<0u>, cv<0u>);
}

// CASE 4: Strided load with perfect alignment
extern "C" __attribute__((noinline)) simd::block<float, 1, 4, axis::col> test_strided_aligned(const float* ptr)
{
    ASM_MARKER("test_strided_aligned");
    auto block = block_memory<float>::make(ptr, cv<0>, cv<4>, cv<4>, cv<4>, cv<2>);
    return block.load_simd<1, 4>(cv<0u>, cv<0u>);
}

// CASE 5: Row broadcast (stride=0) - should generate dup v0.4s, w8
extern "C" __attribute__((noinline)) simd::block<float, 4, 1, axis::col> test_row_broadcast(const float* ptr)
{
    ASM_MARKER("test_row_broadcast");
    auto block = block_memory<float>::make(ptr, cv<0>, cv<4>, cv<4>, cv<0>, cv<1>);
    return block.load_simd<4, 1>(cv<0u>, cv<0u>);
}

// CASE 6: Column broadcast (stride=0) - broadcast down a column
extern "C" __attribute__((noinline)) simd::block<float, 1, 4, axis::col> test_col_broadcast(const float* ptr)
{
    ASM_MARKER("test_col_broadcast");
    auto block = block_memory<float>::make(ptr, cv<0>, cv<4>, cv<4>, cv<4>, cv<0>);
    return block.load_simd<1, 4>(cv<0u>, cv<0u>);
}

// CASE 7: 2x2 block operations
extern "C" __attribute__((noinline)) simd::block<float, 2, 2, axis::col> test_2x2_broadcast(const float* ptr)
{
    ASM_MARKER("test_2x2_broadcast");
    auto block = block_memory<float>::make(ptr, cv<0>, cv<4>, cv<4>, cv<0>, cv<0>);
    return block.load_simd<2, 2>(cv<0u>, cv<0u>);
}

// CASE 8: Runtime alignment - forces runtime checks
extern "C" __attribute__((noinline)) simd::block<float, 1, 4, axis::col> test_runtime_alignment(const float* ptr, size_t alignment)
{
    ASM_MARKER("test_runtime_alignment");
    auto block = block_memory<float>::make(ptr, alignment, cv<4>, cv<4>, cv<4>, cv<1>);
    return block.load_simd<1, 4>(cv<0u>, cv<0u>);
}

// CASE 9: Larger vectors
extern "C" __attribute__((noinline)) simd::block<float, 1, 8, axis::col> test_8_element_aligned(const float* ptr)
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

// Naive implementation for comparison
std::array<double, 512> naive_additive_synth(
    int count, double fundamental, double formant_freq, double formant_width, double formant_amp, double formant_detune)
{
    std::array<double, 512> result{};

    const double formant_freq_min = formant_freq - (formant_width / 2.0f);
    const double formant_freq_max = formant_freq + (formant_width / 2.0f);
    const double width            = formant_freq_max - formant_freq_min;
    const double width_sq         = width * width;

    // Polynomial coefficients for formant curve: -4/(w²) * freqs² + 4(a+b)/(w²) * freqs + (-4ab)/(w²)
    const double coeff_quad   = -4.0f / width_sq;
    const double coeff_linear = 4.0f * (formant_freq_min + formant_freq_max) / width_sq;
    const double coeff_const  = -4.0f * formant_freq_min * formant_freq_max / width_sq;

    for (int sample_idx = 0; sample_idx < 512; ++sample_idx)
    {
        double sample_sum = 0.0f;
        const double time = sample_idx / 44100.0f;

        for (int voice = 0; voice < count; ++voice)
        {
            // Generate frequency: fundamental * (1 + voice_index)
            const double freq = fundamental * (1.0f + voice);

            // Calculate formant curve: polynomial evaluation
            const double formant_curve = coeff_quad * freq * freq + coeff_linear * freq + coeff_const;

            // Apply formant modulation
            const double amp           = formant_amp * formant_curve;
            const double detune_amount = formant_detune * formant_curve;
            const double detuned_freq  = freq + detune_amount;

            // Generate sine wave
            const double phase      = detuned_freq * time;
            const double sine_value = math::sin<math::sin_algo::fast>(phase);

            // Add to sum
            sample_sum += amp * sine_value;
        }

        result[sample_idx] = sample_sum;
    }

    return result;
}

namespace phs::props
{
constexpr auto count          = tag_spec{ type_code_v<int>, options{ tag_v<struct count_tag> } };
constexpr auto fundamental    = tag_spec{ type_code_v<float>, options{ tag_v<struct fundamental_tag> } };
constexpr auto formant_freq   = tag_spec{ type_code_v<float>, options{ tag_v<struct formant_freq_tag> } };
constexpr auto formant_width  = tag_spec{ type_code_v<float>, options{ tag_v<struct formant_width_tag> } };
constexpr auto formant_amp    = tag_spec{ type_code_v<float>, options{ tag_v<struct formant_amp_tag> } };
constexpr auto formant_detune = tag_spec{ type_code_v<float>, options{ tag_v<struct formant_detune_tag> } };
}; // namespace phs::props

struct tables
{
    static const std::array<double, 512> sine_table;
    static const std::array<double, 44100 * 2> big_table;
};

const std::array<double, 512> tables::sine_table = []()
{
    std::array<double, 512> result{};
    for (size_t i = 0; i < result.size(); ++i)
    {
        result[i] = math::sin<math::sin_algo::poly>((static_cast<double>(i) / 1024.0) * 2.0 * math::pi);
    }
    return result;
}();

const std::array<double, 44100 * 2> tables::big_table = []()
{
    std::array<double, 44100 * 2> result{};
    for (size_t i = 0; i < result.size(); ++i)
    {
        result[i] = math::sin<math::sin_algo::poly>((static_cast<double>(i) / 1024.0) * 2.0 * math::pi);
    }
    return result;
}();

TEST_CASE("Subgraph performance")
{
    namespace n = nodes;

    using inputs_t =
        properties<props::count, props::fundamental, props::formant_freq, props::formant_width, props::formant_amp, props::formant_detune>;

    constexpr auto partial_graph = [](auto use_sine_approx = cv<false>)
    {
        constexpr auto fundamental    = n::input<0>();
        constexpr auto formant_freq   = n::input<1>();
        constexpr auto formant_width  = n::input<2>();
        constexpr auto formant_amp    = n::input<3>();
        constexpr auto formant_detune = n::input<4>();

        auto cursor = n::cursor();

        constexpr auto rows       = n::property(cursor, props::rows);
        constexpr auto cols       = n::property(cursor, props::cols);
        constexpr auto row_offset = n::property(cursor, props::row_offset);
        constexpr auto col_offset = n::property(cursor, props::col_offset);
        constexpr auto row_steps  = n::steps<double, axis::row>(row_offset, n::constant<1>(), rows);
        constexpr auto col_steps  = n::steps<double, axis::col>(col_offset, n::constant<1>(), cols);

        constexpr auto freqs = fundamental * (n::constant<1>() + row_steps);

        constexpr auto formant_freq_min = formant_freq - (formant_width / n::constant<2.0>());
        constexpr auto formant_freq_max = formant_freq + (formant_width / n::constant<2.0>());

        // constexpr auto in_range      = n::in_range(freqs, formant_freq_min, formant_freq_max);
        constexpr auto width         = formant_freq_max - formant_freq_min;
        constexpr auto formant_curve = n::polynomial(
            freqs, n::n(cv<-4>) / (width * width), n::n(cv<4>) * (formant_freq_min + formant_freq_max) / (width * width),
            (n::n(cv<-4>) * formant_freq_min) * formant_freq_max / (width * width));
        constexpr auto amps          = formant_amp * formant_curve;
        constexpr auto detune        = formant_detune * formant_curve;
        constexpr auto detuned_freqs = freqs + detune;

        if constexpr (use_sine_approx)
        {
            constexpr auto phase = n::broadcast_mul(detuned_freqs, col_steps) / n::n(cv<44100.0>);
            constexpr auto sig   = n::sin<math::sin_algo::fast>(n::pi() * phase);
            return sig;
        }
        else
        {
            constexpr auto phase     = n::broadcast_mul(detuned_freqs, col_steps + n::n(cv<10000.0>)) / n::n(cv<44100.0>);
            constexpr auto int_phase = n::cast<size_t>(phase);

            constexpr auto sig = make_node(
                [](auto phase_val)
                {
                    return simd::for_each(
                        [&](auto index)
                        {
                            return tables::big_table[index % tables::big_table.size()];
                        },
                        unwrap_value(phase_val));
                },
                int_phase);
            return sig;
        }
    };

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
            constexpr auto sum   = n::subgraph_sum<sub_rows, sub_cols, double>(count, n::cursor(), partial_graph(cv<false>))(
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

        BENCHMARK("1x2 graph, 1x2 subgraph")
        {
            return run_test(cv<1>, cv<4>, cv<1>, cv<4>);
        };

        BENCHMARK("1x4 graph, 1x4 subgraph")
        {
            return run_test(cv<1>, cv<4>, cv<1>, cv<4>);
        };

        BENCHMARK("1x4 graph, 4x4 subgraph")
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

        BENCHMARK("1x8 graph, 1x8 subgraph")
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

        auto naive_result = naive_additive_synth(count, fundamental, formant_freq, formant_width, formant_amp, formant_detune);

        // Benchmark the naive version
        BENCHMARK("Naive additive synth")
        {
            return naive_additive_synth(count, fundamental, formant_freq, formant_width, formant_amp, formant_detune);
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
