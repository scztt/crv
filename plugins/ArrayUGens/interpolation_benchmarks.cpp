#include <basic_types.hpp>
#include <compile_time_values.hpp>
#include <digraph.hpp>
#include <graph_processing.hpp>
#include <interpolation.hpp>
#include <meta_iterator.hpp>
#include <node_syntax.hpp>
#include <overload.hpp>
#include <util/Macros.h>
#include <util/transformations.hpp>

THIRD_PARTY_INCLUDES_BEGIN
#include <algorithm>
#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <kfr/kfr.h>
#include <memory>
THIRD_PARTY_INCLUDES_END

// ==============================================================================
//                     INTERPOLATION BENCHMARK DATA & GRAPH SETUP
// ==============================================================================

namespace n = nodes;

// Reuse the visitor and graph infrastructure from the working tests
template <auto options>
struct apply_shape_visitor
{
    template <typename T>
        requires(digraph::is_node_with_options<T>)
    auto operator()(T value, auto... inputs) const
    {
        return value.template make<options>();
    }

    template <typename T>
        requires(!digraph::is_node_with_options<T>)
    auto operator()(T value, auto...) const
    {
        return value;
    }
};

// Visitor struct for graph processing
template <typename InputsTuple, size_t rows, size_t cols>
struct benchmark_graph_visitor
{
    InputsTuple inputs;
    size_t row_offset;
    size_t col_offset;

    // Position input handling
    template <typename T>
        requires(std::is_same_v<std::remove_cvref_t<T>, nodes::cursor_input_tag>)
    auto operator()(T) const
    {
        return cursor::make(cv<rows>, cv<cols>, row_offset, col_offset);
    }

    // Input node with index
    template <typename V>
        requires(is_input_token<V>)
    auto operator()(V) const -> decltype(auto)
    {
        constexpr size_t index = V::index;
        return std::get<index>(inputs);
    }

    // Named input node with tag_spec
    template <typename T>
        requires(is_tag_spec<T>)
    auto operator()(T spec) const -> decltype(auto)
    {
        return inputs[spec];
    }

    // Operation node - handle custom ops that have operator()
    template <typename F, typename... Is>
        requires(std::is_invocable_v<std::remove_cvref_t<F>, Is...>)
    __attribute__((always_inline)) auto operator()(F value, Is... input_values) const
    {
        return value(input_values...);
    }

    // Everything else - constants and values
    template <typename V, typename... Is>
        requires(!std::is_invocable_v<std::remove_cvref_t<V>, Is...>)
    auto operator()(V value, Is... input_values) const
    {
        static_assert(sizeof...(input_values) == 0, "Unhandled node type in graph processing");
        return value;
    }
};

template <auto rows, auto cols>
auto with_shape(auto&& g)
{
    using option_t         = properties<props::rows, props::cols>;
    constexpr auto options = option_t::make(rows, cols);
    return visit_flow_transform(apply_shape_visitor<options>{}, std::forward<decltype(g)>(g));
}

template <size_t rows, size_t cols>
auto make_visitor(auto const& inputs, size_t row_offset, size_t col_offset)
{
    return benchmark_graph_visitor<std::remove_cvref_t<decltype(inputs)>, rows, cols>{ inputs, row_offset, col_offset };
}

// ==============================================================================
//                      NOINLINE BENCHMARK FUNCTIONS USING REAL GRAPH PIPELINE
// ==============================================================================

// Define input structure like in working tests
namespace inputs
{
constexpr auto audio_in_1 = tag_spec{ type_code_v<block_memory<float>>, options{ tag_v<struct audio_in_1_tag> } };
constexpr auto audio_in_2 = tag_spec{ type_code_v<block_memory<float>>, options{ tag_v<struct audio_in_2_tag> } };
constexpr auto multiplier = tag_spec{ type_code_v<float>, options{ tag_v<struct multiplier_tag> } };
constexpr auto scale      = tag_spec{ type_code_v<has_scale>, options{ tag_v<struct scale_tag> } };
}; // namespace inputs

// Actual interpolation graph - replicating the working version
template <typename T = float, size_t simd_cols>
__attribute__((noinline)) auto create_interpolation_graph()
{
    using namespace nodes;

    // Same working graph structure
    constexpr auto cursor = n::cursor();
    constexpr auto scale  = n::input(inputs::scale);

    // Create blocks of row and column indices using the utility functions
    constexpr auto row_indices = n::steps<T, axis::col>(n::property(cursor, props::row_offset) * n::property(scale, props::rows_f), cv<0>, n::property(cursor, props::cols));
    constexpr auto col_indices = n::steps<T, axis::col>(n::property(cursor, props::col_offset) * n::property(scale, props::cols_f), n::property(scale, props::cols_f), n::property(cursor, props::cols));

    // Function 1: Convert floating point positions to integer indices and fractions
    constexpr auto interpolation                                                                                      = n::compute_interpolation_indices(row_indices, col_indices);
    const auto [corrected_row_idx_block, corrected_col_idx_block, corrected_row_frac_block, corrected_col_frac_block] = n::decompose<4>(interpolation);

    // Load all the values we need using the computed indices
    constexpr auto values = n::load_n(n::input(inputs::audio_in_1), corrected_row_idx_block, corrected_col_idx_block);

    // Function 2: Fold the values back using bilinear interpolation
    constexpr auto result = n::bilinear_fold<1, simd_cols>(values, corrected_row_frac_block, corrected_col_frac_block);

    return make_graph(result);
}

// ==============================================================================
//                      ITERATED_CALL EFFICIENCY TESTS
// ==============================================================================

// Test 1: Simple manual construction (baseline)
// __attribute__((noinline)) auto test_manual_simd_construction(float start, float step)
// {
//     simd_block<float, 4, 4, axis::col> result{};

//     // Manual unroll - what the compiler should ideally generate
//     result.set(cv<0>, cv<0>, start + 0.0 * step);
//     result.set(cv<1>, cv<0>, start + 1.0 * step);
//     result.set(cv<2>, cv<0>, start + 2.0 * step);
//     result.set(cv<3>, cv<0>, start + 3.0 * step);

//     result.set(cv<0>, cv<1>, start + 4.0 * step);
//     result.set(cv<1>, cv<1>, start + 5.0 * step);
//     result.set(cv<2>, cv<1>, start + 6.0 * step);
//     result.set(cv<3>, cv<1>, start + 7.0 * step);

//     result.set(cv<0>, cv<2>, start + 8.0 * step);
//     result.set(cv<1>, cv<2>, start + 9.0 * step);
//     result.set(cv<2>, cv<2>, start + 10.0 * step);
//     result.set(cv<3>, cv<2>, start + 11.0 * step);

//     result.set(cv<0>, cv<3>, start + 12.0 * step);
//     result.set(cv<1>, cv<3>, start + 13.0 * step);
//     result.set(cv<2>, cv<3>, start + 14.0 * step);
//     result.set(cv<3>, cv<3>, start + 15.0 * step);

//     return result;
// }

// // Test 2: Using iterated_make with our new 4x4 unroll path
// __attribute__((noinline)) auto test_iterated_make_4x4_unroll(float start, float step)
// {
//     return iterated_make<simd_block<float, 4, 4, axis::col>, 4, 4>(
//         [=]<size_t r, size_t c>()
//         {
//             return start + static_cast<float>(r * 4 + c) * step;
//         });
// }

// __attribute__((noinline)) auto test_iterated_make_4x4_unroll_step_func(float start, float step)
// {
//     return interpolation::steps_row<float, 4, 4>(start, step);
// }

// // Test 3: Using iterated_make but force it to use the old iterated_call path
// __attribute__((noinline)) auto test_iterated_make_with_iterated_call(float start, float step)
// {
//     simd_block<float, 4, 4, axis::col> result{};

//     // Force use of iterated_call by calling it directly
//     iterated_call<4, 4>(
//         [&, start, step](auto i, auto j)
//         {
//             result.set(i, j, start + static_cast<float>(unwrap_value(i) * 4 + unwrap_value(j)) * step);
//         });

//     return result;
// }

// // Test 4: Different size to test the fallback path (3x3 should use iterated_call)
// __attribute__((noinline)) auto test_iterated_make_3x3_fallback(float start, float step)
// {
//     return iterated_make<simd_block<float, 3, 3, axis::col>, 3, 3>(
//         [=]<size_t r, size_t c>()
//         {
//             return start + static_cast<float>(r * 3 + c) * step;
//         });
// }

// // Test 5: Using KFR's native operations - direct comparison
// __attribute__((noinline)) auto test_kfr_native_construction(float start, float step)
// {
//     simd_block<float, 4, 4, axis::col> result{};

//     // Use KFR's native vector operations to fill the block
//     constexpr size_t N = 16;

//     // Generate sequential indices [0, 1, 2, ..., 15] using KFR
//     kfr::univector<float, N> indices(N);
//     for (size_t i = 0; i < N; ++i)
//     {
//         indices[i] = static_cast<float>(i);
//     }

//     // Compute values: start + indices * step using KFR operations
//     kfr::univector<float, N> values = start + indices * step;

//     // Copy directly to simd_block's raw storage
//     std::memcpy(result.mutable_raw(), values.data(), N * sizeof(float));

//     return result;
// }

// // Test 6: Pure KFR vector operations (no simd_block wrapper)
// __attribute__((noinline)) auto test_kfr_pure_vector(float start, float step)
// {
//     constexpr size_t N = 16;

//     // Generate sequential indices using KFR
//     kfr::univector<float, N> indices(N);
//     for (size_t i = 0; i < N; ++i)
//     {
//         indices[i] = static_cast<float>(i);
//     }

//     // Direct KFR vector arithmetic
//     return start + indices * step;
// }

// // Test 8: Atomic simd_block operations (most fundamental)
// __attribute__((noinline)) auto test_simd_block_atomic(float start, float step)
// {
//     simd_block<float, 1, 4, axis::col> row_steps{ { 0.0, 1.0, 2.0, 3.0 } };
//     simd_block<float, 4, 1, axis::row> col_steps{ { 0.0, 4.0, 8.0, 12.0 } };
//     auto indices = broadcast_add(row_steps, col_steps); // Now we have this!
//     auto result  = indices * step + start;
//     return result;
// }

// // Test 9: Most primitive operations (what we'd need to implement)
// __attribute__((noinline)) auto test_simd_block_primitive(float start, float step)
// {
//     // What we really need at the simd_block level:

//     // 1. Create identity operations
//     auto zeros = simd_block<float, 4, 4, axis::col>{ 0.0 }; // Fill with constant

//     // 2. Row-wise sequential: [0,1,2,3] broadcast to all rows
//     // auto row_seq = simd_block_row_sequence<float, 4, 4>();

//     // 3. Column-wise offsets: [0,4,8,12] broadcast to all columns
//     // auto col_offsets = simd_block_col_sequence<float, 4, 4>() * 4.0;

//     // 4. Combine and compute
//     // auto indices = row_seq + col_offsets;
//     // auto result = indices * step + start;

//     // For now, fall back to manual construction to show the pattern
//     simd_block<float, 4, 4, axis::col> result{ { start + 0 * step, start + 1 * step, start + 2 * step, start + 3 * step },
//                                                { start + 4 * step, start + 5 * step, start + 6 * step, start + 7 * step },
//                                                { start + 8 * step, start + 9 * step, start + 10 * step, start + 11 * step },
//                                                { start + 12 * step, start + 13 * step, start + 14 * step, start + 15 * step } };

//     return result;
// }

// // Test 9: Using the existing steps functions + broadcasting (cleanest)
// __attribute__((noinline)) auto test_simd_block_steps_broadcast(float start, float step)
// {
//     // Use the existing interpolation utility functions - both with axis::col
//     auto row_steps = interpolation::steps_col<float, 1, 4>(0.0, 1.0); // [0,1,2,3] as 1×4, axis::col
//     auto col_steps = interpolation::steps_col<float, 4, 1>(0.0, 4.0); // [0,4,8,12] as 4×1, axis::col

//     // Broadcasting add to get indices
//     auto indices = broadcast_add(row_steps, col_steps);

//     // Apply polynomial
//     auto result = indices * step + start;

//     return result;
// }

constexpr size_t memory_size = 64; // Larger memory for more positions

// ==============================================================================
//                           THROUGHPUT TESTS
// ==============================================================================

// Generate 10 seconds of noise at 44.1kHz
constexpr size_t SAMPLE_RATE            = 44100;
constexpr size_t AUDIO_DURATION_SECONDS = 10;
constexpr size_t TOTAL_SAMPLES          = SAMPLE_RATE * AUDIO_DURATION_SECONDS; // 441,000 samples
constexpr size_t AUDIO_WIDTH            = 512; // Make it 2D: 512x862 ≈ 441,344 samples
constexpr size_t AUDIO_HEIGHT           = (TOTAL_SAMPLES + AUDIO_WIDTH - 1) / AUDIO_WIDTH;

// Naive scalar reference implementation
__attribute__((noinline)) float naive_bilinear_interpolation(const float* audio_data, size_t width, size_t height, float row_pos, float col_pos)
{
    // Clamp positions to valid range
    row_pos = std::max(0.0f, std::min(row_pos, static_cast<float>(height - 2)));
    col_pos = std::max(0.0f, std::min(col_pos, static_cast<float>(width - 2)));

    // Get integer and fractional parts
    int row_int    = static_cast<int>(std::floor(row_pos));
    int col_int    = static_cast<int>(std::floor(col_pos));
    float row_frac = row_pos - row_int;
    float col_frac = col_pos - col_int;

    // Get the 4 corner values
    float v00 = audio_data[row_int * width + col_int];
    float v01 = audio_data[row_int * width + col_int + 1];
    float v10 = audio_data[(row_int + 1) * width + col_int];
    float v11 = audio_data[(row_int + 1) * width + col_int + 1];

    // Bilinear interpolation
    float val_0  = v00 * (1.0f - col_frac) + v01 * col_frac;
    float val_1  = v10 * (1.0f - col_frac) + v11 * col_frac;
    float result = val_0 * (1.0f - row_frac) + val_1 * row_frac;

    return result;
}

// Naive throughput test - processes N samples with scalar interpolation
__attribute__((noinline)) auto naive_interpolation_throughput(const float* audio_data, float* audio_data_out, size_t sample_count, float interpolation_factor)
{
    float sum = 0.0;

    for (size_t i = 0; i < sample_count; ++i)
    {
        // Convert linear sample index to 2D position with interpolation factor
        float linear_pos = i * interpolation_factor;
        float row_pos    = std::floor(linear_pos / AUDIO_WIDTH);
        float col_pos    = std::fmod(linear_pos, AUDIO_WIDTH);

        float sample      = naive_bilinear_interpolation(audio_data, AUDIO_WIDTH, AUDIO_HEIGHT, row_pos, col_pos);
        audio_data_out[i] = sample; // Store output to prevent optimization
    }

    return sum;
}

// SIMD throughput test - uses fixed 4-column SIMD blocks like the working tests
template <size_t simd_cols>
__attribute__((noinline)) auto simd_interpolation_throughput(const float* audio_data, float* audio_data_out, size_t sample_count, float interpolation_factor)
{
    // Convert audio data to float for compatibility
    // Create block memory wrapper
    const auto memory = block_memory<float>::make(audio_data, cv<0>, cv<AUDIO_HEIGHT>, cv<AUDIO_WIDTH>, cv<AUDIO_WIDTH>, cv<1>);

    auto graph = create_interpolation_graph<float, simd_cols>();

    // Process samples using graph pipeline
    size_t processed = 0;
    while (processed < sample_count)
    {
        // Convert to 2D positions
        float row_offset = cv<0>;
        float col_offset = processed;

        using inputs_t    = properties<inputs::audio_in_1, inputs::scale>;
        auto graph_inputs = inputs_t::make(memory, has_scale::make(interpolation_factor, interpolation_factor));

        auto visitor      = make_visitor<1, simd_cols>(graph_inputs, static_cast<size_t>(row_offset), static_cast<size_t>(col_offset));
        auto block_result = visit_flow(visitor, with_shape<1, simd_cols>(graph));

        for (size_t i = 0; i < simd_cols; ++i)
        {
            audio_data_out[processed + i] += block_result[0, i];
        }

        processed += simd_cols;
    }
}

// Benchmark wrapper functions - all use 4-column SIMD blocks for now
template <size_t simd_cols>
__attribute__((noinline)) auto benchmark_simd_throughput(const float* audio_data, float* audio_out_data, size_t sample_count, float factor)
{
    return simd_interpolation_throughput<simd_cols>(audio_data, audio_out_data, sample_count, factor);
}

// ==============================================================================
//                           CATCH2 BENCHMARK SUITE
// ==============================================================================

TEST_CASE("Interpolation Throughput Benchmarks", "[benchmark][interpolation][throughput]")
{
    // Allocate test audio data once
    auto audio_data     = std::make_unique<float[]>(AUDIO_HEIGHT * AUDIO_WIDTH);
    auto audio_out_data = std::make_unique<float[]>(AUDIO_HEIGHT * AUDIO_WIDTH);

    // Fill with reproducible noise
    uint32_t seed = 42;
    for (size_t i = 0; i < AUDIO_HEIGHT * AUDIO_WIDTH; ++i)
    {
        seed          = seed * 1103515245 + 12345;
        audio_data[i] = static_cast<float>(seed) / static_cast<float>(UINT32_MAX) * 2.0f - 1.0f;
    }

    constexpr size_t TEST_SAMPLES = 4096; // Smaller test to reduce noise
    constexpr float INTERP_FACTOR = 1.122f; // Change this to see if memory pattern affects results

    SECTION("Scalar vs SIMD Comparison")
    {
        BENCHMARK("Naive Scalar Interpolation")
        {
            return naive_interpolation_throughput(audio_data.get(), audio_out_data.get(), TEST_SAMPLES, INTERP_FACTOR);
        };

        BENCHMARK("SIMD 1×1 Interpolation")
        {
            return benchmark_simd_throughput<1>(audio_data.get(), audio_out_data.get(), TEST_SAMPLES, INTERP_FACTOR);
        };

        BENCHMARK("SIMD 1×2 Interpolation")
        {
            return benchmark_simd_throughput<2>(audio_data.get(), audio_out_data.get(), TEST_SAMPLES, INTERP_FACTOR);
        };

        BENCHMARK("SIMD 1×4 Interpolation")
        {
            return benchmark_simd_throughput<4>(audio_data.get(), audio_out_data.get(), TEST_SAMPLES, INTERP_FACTOR);
        };

        BENCHMARK("SIMD 1×8 Interpolation")
        {
            return benchmark_simd_throughput<8>(audio_data.get(), audio_out_data.get(), TEST_SAMPLES, INTERP_FACTOR);
        };

        BENCHMARK("SIMD 1×16 Interpolation")
        {
            return benchmark_simd_throughput<16>(audio_data.get(), audio_out_data.get(), TEST_SAMPLES, INTERP_FACTOR);
        };

        BENCHMARK("SIMD 1×32 Interpolation")
        {
            return benchmark_simd_throughput<32>(audio_data.get(), audio_out_data.get(), TEST_SAMPLES, INTERP_FACTOR);
        };
    }

    SECTION("Different Interpolation Factors")
    {
        BENCHMARK("0.5x Downsampling - Naive")
        {
            return naive_interpolation_throughput(audio_data.get(), audio_out_data.get(), TEST_SAMPLES, 0.5);
        };

        BENCHMARK("0.5x Downsampling - SIMD 1×1")
        {
            return benchmark_simd_throughput<1>(audio_data.get(), audio_out_data.get(), TEST_SAMPLES, 0.5);
        };

        BENCHMARK("0.5x Downsampling - SIMD 1×4")
        {
            return benchmark_simd_throughput<4>(audio_data.get(), audio_out_data.get(), TEST_SAMPLES, 0.5);
        };

        BENCHMARK("0.5x Downsampling - SIMD 1×16")
        {
            return benchmark_simd_throughput<16>(audio_data.get(), audio_out_data.get(), TEST_SAMPLES, 0.5);
        };

        BENCHMARK("0.5x Downsampling - SIMD 32")
        {
            return benchmark_simd_throughput<32>(audio_data.get(), audio_out_data.get(), TEST_SAMPLES, 0.5);
        };

        BENCHMARK("2.0x Upsampling - Naive")
        {
            return naive_interpolation_throughput(audio_data.get(), audio_out_data.get(), TEST_SAMPLES, 2.0);
        };

        BENCHMARK("2.0x Upsampling - SIMD 1×1")
        {
            return benchmark_simd_throughput<1>(audio_data.get(), audio_out_data.get(), TEST_SAMPLES, 2.0);
        };

        BENCHMARK("2.0x Upsampling - SIMD 1×4")
        {
            return benchmark_simd_throughput<4>(audio_data.get(), audio_out_data.get(), TEST_SAMPLES, 2.0);
        };

        BENCHMARK("2.0x Upsampling - SIMD 1×16")
        {
            return benchmark_simd_throughput<16>(audio_data.get(), audio_out_data.get(), TEST_SAMPLES, 2.0);
        };

        BENCHMARK("2.0x Upsampling - SIMD 32")
        {
            return benchmark_simd_throughput<32>(audio_data.get(), audio_out_data.get(), TEST_SAMPLES, 2.0);
        };
    }
}

TEST_CASE("Interpolation Correctness", "[test][interpolation]")
{
    // Simple test to verify SIMD and scalar produce similar results
    constexpr size_t TEST_SIZE = 64;
    auto test_data             = std::make_unique<float[]>(TEST_SIZE);
    auto test_data_out_naive   = std::make_unique<float[]>(TEST_SIZE);
    auto test_data_out_simd_1  = std::make_unique<float[]>(TEST_SIZE);
    auto test_data_out_simd_2  = std::make_unique<float[]>(TEST_SIZE);
    auto test_data_out_simd_4  = std::make_unique<float[]>(TEST_SIZE);
    auto test_data_out_simd_16 = std::make_unique<float[]>(TEST_SIZE);

    // Simple test pattern
    for (size_t i = 0; i < TEST_SIZE; ++i)
    {
        test_data[i] = static_cast<float>(i) * 0.1f;
    }

    constexpr size_t SAMPLE_COUNT = 64;
    constexpr float FACTOR        = 1.0;

    naive_interpolation_throughput(test_data.get(), test_data_out_naive.get(), SAMPLE_COUNT, FACTOR);
    benchmark_simd_throughput<1>(test_data.get(), test_data_out_simd_1.get(), SAMPLE_COUNT, FACTOR);
    benchmark_simd_throughput<2>(test_data.get(), test_data_out_simd_2.get(), SAMPLE_COUNT, FACTOR);
    benchmark_simd_throughput<4>(test_data.get(), test_data_out_simd_4.get(), SAMPLE_COUNT, FACTOR);
    benchmark_simd_throughput<16>(test_data.get(), test_data_out_simd_16.get(), SAMPLE_COUNT, FACTOR);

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

// // Benchmark just the component functions for assembly analysis
// __attribute__((noinline)) auto benchmark_steps_generation()
// {
//     using namespace nodes;

//     constexpr auto col_steps = n::steps<float, axis::col>(cv<0>, cv<1.0>, cv<4>);
//     constexpr auto graph     = make_graph(col_steps);

//     // Minimal inputs for steps generation
//     using dummy_inputs_t = std::tuple<>;
//     auto inputs          = std::make_tuple();

//     return visit_flow(make_visitor<1, 4>(inputs, 0, 0), with_shape<1, 4>(graph));
// }

// __attribute__((noinline)) auto benchmark_indices_computation()
// {
//     using namespace nodes;

//     constexpr auto row_positions = n::steps<float, axis::col>(cv<0>, cv<0>, cv<4>);
//     constexpr auto col_positions = n::steps<float, axis::col>(cv<0>, cv<1.0>, cv<4>);
//     constexpr auto indices       = n::compute_interpolation_indices(row_positions, col_positions);
//     constexpr auto graph         = make_graph(indices);

//     using dummy_inputs_t = std::tuple<>;
//     auto inputs          = std::make_tuple();

//     return visit_flow(make_visitor<1, 4>(inputs, 0, 0), with_shape<1, 4>(graph));
// }

// // ==============================================================================
// //                    REAL INTERPOLATION GRAPH BENCHMARKS
// // ==============================================================================

// TEST_CASE("Real interpolation graph benchmarks - Full pipeline", "[benchmark][interpolation][graph]")
// {
//     SECTION("Complete interpolation pipeline")
//     {
//         BENCHMARK("Full interpolation - scale=1.0")
//         {
//             return benchmark_full_interpolation_scale_1_0();
//         };

//         BENCHMARK("Full interpolation - scale=0.5 (fractional)")
//         {
//             return benchmark_full_interpolation_scale_0_5();
//         };

//         BENCHMARK("Multiple positions throughput")
//         {
//             return benchmark_multiple_positions_throughput();
//         };
//     }

//     SECTION("Component benchmarks for assembly analysis")
//     {
//         BENCHMARK("Steps generation")
//         {
//             return benchmark_steps_generation();
//         };

//         BENCHMARK("Indices computation")
//         {
//             return benchmark_indices_computation();
//         };
//     }
// }

// TEST_CASE("Interpolation scaling benchmarks", "[benchmark][interpolation][scaling]")
// {
//     SECTION("Different scale values")
//     {
//         BENCHMARK("Scale 1.0 (integer positions)")
//         {
//             return benchmark_full_interpolation_scale_1_0();
//         };

//         BENCHMARK("Scale 0.5 (fractional positions)")
//         {
//             return benchmark_full_interpolation_scale_0_5();
//         };

//         BENCHMARK("Scale 2.0 (wide spacing)")
//         {
//             constexpr size_t memory_size = 64;
//             std::array<float, memory_size> input_data;
//             for (size_t i = 0; i < memory_size; ++i)
//             {
//                 input_data[i] = static_cast<float>(i + 1);
//             }

//             const auto memory_1     = block_memory<float>::make(input_data.data(), cv<0>, cv<8>, cv<8>, cv<8>, cv<1>);
//             const auto memory_2     = block_memory<float>::make(input_data.data(), cv<0>, cv<8>, cv<8>, cv<8>, cv<1>);
//             const float multiplier = 1.0;

//             using inputs_t = properties<inputs::audio_in_1, inputs::audio_in_2, inputs::multiplier, inputs::scale>;
//             auto inputs    = inputs_t::make(memory_1, memory_2, multiplier, has_scale::make(cv<2.0>, cv<2.0>));

//             const auto graph = create_interpolation_graph();

//             return visit_flow(make_visitor<1, 4>(inputs, 0, 0), with_shape<1, 4>(graph));
//         };
//     }
// }

// // ==============================================================================
// //                      INTERPOLATION VS NON-INTERPOLATION COMPARISON
// // ==============================================================================

// TEST_CASE("Performance comparison benchmarks", "[benchmark][interpolation][comparison]")
// {
//     SECTION("Interpolation vs direct access")
//     {
//         BENCHMARK("Direct memory access (no interpolation)")
//         {
//             constexpr size_t memory_size = 16;
//             std::array<float, memory_size> input_data;
//             for (size_t i = 0; i < memory_size; ++i)
//             {
//                 input_data[i] = static_cast<float>(i + 1);
//             }

//             const auto memory = block_memory<float>::make(input_data.data(), cv<0>, cv<4>, cv<4>, cv<4>, cv<1>);

//             // Direct load without interpolation
//             return memory.template load_simd<1, 4>(0, 0);
//         };

//         BENCHMARK("Bilinear interpolation (full pipeline)")
//         {
//             return benchmark_full_interpolation_scale_0_5(); // Uses interpolation
//         };
//     }
// }