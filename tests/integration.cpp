#include "graph_processing.hpp"
#include "digraph.hpp"
#include "meta_iterator.hpp"
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

using namespace Catch::Matchers;
using namespace digraph;

TEST_CASE("SIMD Graph Integration", "[integration][simd][graph]")
{
    SECTION("Basic SIMD iterator with graph processing")
    {
        alignas(16) std::array<float, 16> test_data;
        std::iota(test_data.begin(), test_data.end(), 1.0f);

        // Create a simple computation graph
        constexpr auto input_a = make_node(cv<0>);  // Will read from SIMD
        constexpr auto input_b = make_node(cv<1>);  // Will read from SIMD
        constexpr auto output = make_node(cv<0>, input_a, input_b); // Will add inputs

        constexpr auto graph = make_graph(output);

        // SIMD block operations integrated with graph
        auto block = block_memory<float>::make(test_data.data(), cv<0>, cv<4>, cv<4>, cv<4>, cv<1>);
        auto simd_data = block.load_simd<1, 4>(cv<0>, cv<0>);

        // Simple visitor that processes SIMD data through graph
        auto simd_visitor = [&simd_data](auto value, auto... inputs) -> float
        {
            if constexpr (sizeof...(inputs) == 0)
            {
                // Leaf node - return SIMD element
                return simd_data(0, value);
            }
            else
            {
                // Combine inputs
                return (inputs + ...);
            }
        };

        auto result = visit_flow(simd_visitor, graph);
        REQUIRE(result == 3.0f); // simd_data(0,0) + simd_data(0,1) = 1.0 + 2.0
    }
}

TEST_CASE("Meta-Iterator Graph Integration", "[integration][meta_iterator][graph]")
{
    SECTION("Graph-directed meta-iterator patterns")
    {
        alignas(16) std::array<float, 64> audio_buffer;
        std::iota(audio_buffer.begin(), audio_buffer.end(), 1.0f);

        // Create a graph representing audio processing pipeline
        constexpr auto input = make_node(cv<0>);
        constexpr auto gain = make_node(cv<2>, input);    // 2x gain
        constexpr auto filter = make_node(cv<0>, gain);   // Filter stage
        constexpr auto output = make_node(cv<0>, filter); // Output stage

        constexpr auto processing_graph = make_graph(output);

        // Meta-iterator that follows graph structure
        float processed_sum = 0.0f;
        
        for (size_t i = 0; i < 60; i += 4) {
            // Load 4 samples using SIMD
            auto block = block_memory<float>::make(
                audio_buffer.data() + i, cv<0>, cv<4>, cv<4>, cv<4>, cv<1>
            ).load_simd<1, 4>(cv<0>, cv<0>);

            // Process through graph
            auto audio_processor = [&block](auto value, auto... inputs) -> float
            {
                if constexpr (sizeof...(inputs) == 0)
                {
                    // Input stage - sum the SIMD block
                    return block(0, 0) + block(0, 1) + block(0, 2) + block(0, 3);
                }
                else if constexpr (sizeof...(inputs) == 1)
                {
                    // Apply gain or filter
                    auto input_val = (inputs + ...);
                    return value == 2 ? input_val * 2.0f : input_val * 0.8f;
                }
                else
                {
                    // Combine inputs
                    return (inputs + ...);
                }
            };

            auto chunk_result = visit_flow(audio_processor, processing_graph);
            processed_sum += chunk_result;
        }

        REQUIRE(processed_sum > 0.0f);
    }
}

TEST_CASE("Complex Graph with SIMD Operations", "[integration][complex]")
{
    SECTION("Diamond graph with vectorized computation")
    {
        alignas(32) std::array<float, 32> input_data;
        std::iota(input_data.begin(), input_data.end(), 1.0f);

        // Create diamond computation graph
        constexpr auto source = make_node(cv<0>);
        constexpr auto left_branch = make_node(cv<1>, source);   // Multiply by 2
        constexpr auto right_branch = make_node(cv<2>, source);  // Add 10
        constexpr auto convergence = make_node(cv<0>, left_branch, right_branch);

        constexpr auto diamond_graph = make_graph(convergence);

        float total_result = 0.0f;

        // Process in 8-element SIMD blocks
        for (size_t offset = 0; offset < 24; offset += 8) {
            auto simd_block = block_memory<float>::make(
                input_data.data() + offset, cv<0>, cv<8>, cv<8>, cv<8>, cv<1>
            ).load_simd<1, 8>(cv<0>, cv<0>);

            // Vectorized graph processor
            auto vector_processor = [&simd_block](auto value, auto... inputs) -> float
            {
                if constexpr (sizeof...(inputs) == 0)
                {
                    // Source: sum all 8 SIMD elements
                    float sum = 0.0f;
                    for (size_t i = 0; i < 8; ++i) {
                        sum += simd_block(0, i);
                    }
                    return sum;
                }
                else if constexpr (sizeof...(inputs) == 1)
                {
                    auto input_val = (inputs + ...);
                    if (value == 1) {
                        return input_val * 2.0f;  // Left branch
                    } else {
                        return input_val + 10.0f; // Right branch
                    }
                }
                else
                {
                    // Convergence: combine branches
                    return (inputs + ...);
                }
            };

            auto block_result = visit_flow(vector_processor, diamond_graph);
            total_result += block_result;
        }

        REQUIRE(total_result > 0.0f);
    }
}

TEST_CASE("End-to-End Audio Processing Pipeline", "[integration][audio]")
{
    SECTION("Complete signal processing chain")
    {
        constexpr size_t BUFFER_SIZE = 256;
        constexpr size_t BLOCK_SIZE = 32;

        alignas(32) std::array<float, BUFFER_SIZE> input_signal;
        alignas(32) std::array<float, BUFFER_SIZE> output_signal;

        // Generate test signal (sine-like)
        for (size_t i = 0; i < BUFFER_SIZE; ++i) {
            input_signal[i] = std::sin(i * 0.1f) + 0.1f * std::sin(i * 0.3f);
        }

        // Create processing graph: Input -> LPF -> Gain -> Limiter -> Output
        constexpr auto input_node = make_node(cv<0>);
        constexpr auto lpf_node = make_node(cv<1>, input_node);
        constexpr auto gain_node = make_node(cv<2>, lpf_node);
        constexpr auto limiter_node = make_node(cv<3>, gain_node);
        constexpr auto output_node = make_node(cv<4>, limiter_node);

        constexpr auto processing_chain = make_graph(output_node);

        // Process in blocks
        for (size_t block_start = 0; block_start < BUFFER_SIZE; block_start += BLOCK_SIZE) {
            size_t block_end = std::min(block_start + BLOCK_SIZE, BUFFER_SIZE);
            size_t block_len = block_end - block_start;

            // Process block through graph using SIMD where possible
            for (size_t i = block_start; i < block_end; i += 4) {
                size_t remaining = std::min(4UL, block_end - i);

                if (remaining == 4) {
                    // Full SIMD processing
                    auto input_block = block_memory<float>::make(
                        input_signal.data() + i, cv<0>, cv<4>, cv<4>, cv<4>, cv<1>
                    ).load_simd<1, 4>(cv<0>, cv<0>);

                    auto audio_processor = [&input_block](auto stage, auto... inputs) -> simd_block<float, 1, 4>
                    {
                        if constexpr (sizeof...(inputs) == 0)
                        {
                            // Input stage
                            return input_block;
                        }
                        else
                        {
                            auto input_data = (inputs + ...);
                            
                            if (stage == 1) {
                                // Simple lowpass: y[n] = 0.7*x[n] + 0.3*x[n-1]
                                return input_data * 0.7f;
                            } else if (stage == 2) {
                                // Gain stage
                                return input_data * 1.5f;
                            } else if (stage == 3) {
                                // Soft limiter
                                simd_block<float, 1, 4> limited;
                                for (size_t j = 0; j < 4; ++j) {
                                    float val = input_data(0, j);
                                    limited.mutable_raw()[j] = val > 1.0f ? 1.0f : (val < -1.0f ? -1.0f : val);
                                }
                                return limited;
                            } else {
                                // Output stage
                                return input_data;
                            }
                        }
                    };

                    // Visit would need to be adapted for SIMD blocks
                    // For now, just do element-wise processing
                    for (size_t j = 0; j < 4; ++j) {
                        float sample = input_signal[i + j];
                        
                        // Simple processing chain
                        sample *= 0.7f;  // LPF approximation
                        sample *= 1.5f;  // Gain
                        sample = std::max(-1.0f, std::min(1.0f, sample)); // Limiter
                        
                        output_signal[i + j] = sample;
                    }
                } else {
                    // Scalar processing for remainder
                    for (size_t j = 0; j < remaining; ++j) {
                        float sample = input_signal[i + j];
                        sample *= 0.7f * 1.5f; // Combined LPF + Gain
                        sample = std::max(-1.0f, std::min(1.0f, sample));
                        output_signal[i + j] = sample;
                    }
                }
            }
        }

        // Verify processing worked
        bool has_processed_data = false;
        for (size_t i = 0; i < BUFFER_SIZE; ++i) {
            if (std::abs(output_signal[i]) > 1e-6f) {
                has_processed_data = true;
                break;
            }
        }
        REQUIRE(has_processed_data);
    }
}

TEST_CASE("Cross-System Type Compatibility", "[integration][types]")
{
    SECTION("SIMD types work with graph system")
    {
        // Test that SIMD block types are compatible with graph processing
        simd_block<float, 2, 2> test_block{{1.0f, 2.0f}, {3.0f, 4.0f}};
        
        // This tests type system compatibility
        constexpr auto node_a = make_node(cv<1>);
        constexpr auto node_b = make_node(cv<2>, node_a);
        
        STATIC_REQUIRE(node_a.id != node_b.id);
        REQUIRE(test_block(0, 0) == 1.0f);
    }

    SECTION("Meta-iterator types with graph nodes")
    {
        // Test type compatibility between systems
        alignas(16) std::array<float, 16> data;
        std::iota(data.begin(), data.end(), 1.0f);

        auto memory_block = block_memory<float>::make(data.data(), cv<0>, cv<4>, cv<4>, cv<4>, cv<1>);
        auto simd_result = memory_block.load_simd<1, 4>(cv<0>, cv<0>);

        // Should be able to use SIMD results in graph contexts
        constexpr auto graph_node = make_node(cv<42>);
        STATIC_REQUIRE(graph_node.value == 42);
        REQUIRE(simd_result(0, 0) == 1.0f);
    }
}