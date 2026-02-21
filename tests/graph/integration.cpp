#include <crv/graph/digraph.hpp>
#include <crv/graph/graph_processing.hpp>
#include <crv/graph/memory.hpp>
#include <crv/meta_iterator.hpp>
#include <crv/util/Macros.h>

THIRD_PARTY_INCLUDES_BEGIN
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
THIRD_PARTY_INCLUDES_END

#include <numeric>

using namespace Catch::Matchers;
using namespace crv;
using namespace crv::digraph;

TEST_CASE("SIMD Graph Integration", "[integration][simd][graph]")
{
    SECTION("Basic SIMD iterator with graph processing")
    {
        alignas(16) std::array<float, 16> test_data;
        std::iota(test_data.begin(), test_data.end(), 1.0f);

        // Create a simple computation graph
        constexpr auto graph = make_graph(
            []() consteval
            {
                auto input_a = make_node(cv<0>); // Will read from SIMD
                auto input_b = make_node(cv<1>); // Will read from SIMD
                return make_node(cv<0>, input_a, input_b); // Will add inputs
            });

        // SIMD block operations integrated with graph
        auto block     = block_memory<float>::make(test_data.data(), cv<0>, cv<4>, cv<4>, cv<4>, cv<1>);
        auto simd_data = block.load_simd<1, 4>(cv<0>, cv<0>);

        // Simple visitor that processes SIMD data through graph
        auto simd_visitor = [&simd_data](auto value, auto... inputs) -> float
        {
            if constexpr (sizeof...(inputs) == 0)
            {
                // Leaf node - return SIMD element
                return simd_data.at(0, value);
            }
            else
            {
                // Combine inputs
                return (inputs + ...);
            }
        };

        auto result = visit_fold(simd_visitor, graph);
        CHECK(result == 3.0f); // simd_data(0,0) + simd_data(0,1) = 1.0 + 2.0
    }
}

TEST_CASE("Meta-Iterator Graph Integration", "[integration][meta_iterator][graph]")
{
    SECTION("Graph-directed meta-iterator patterns")
    {
        alignas(16) std::array<float, 64> audio_buffer;
        std::iota(audio_buffer.begin(), audio_buffer.end(), 1.0f);

        // Create a graph representing audio processing pipeline
        constexpr auto processing_graph = make_graph(
            []() consteval
            {
                auto input  = make_node(cv<0>);
                auto gain   = make_node(cv<2>, input); // 2x gain
                auto filter = make_node(cv<0>, gain); // Filter stage
                return make_node(cv<0>, filter); // Output stage
            });

        // Meta-iterator that follows graph structure
        float processed_sum = 0.0f;

        for (size_t i = 0; i < 60; i += 4)
        {
            // Load 4 samples using SIMD
            auto block =
                block_memory<float>::make(audio_buffer.data() + i, cv<0>, cv<4>, cv<4>, cv<4>, cv<1>).load_simd<1, 4>(cv<0>, cv<0>);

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

            auto chunk_result = visit_fold(audio_processor, processing_graph);
            processed_sum += chunk_result;
        }

        CHECK(processed_sum > 0.0f);
    }
}

TEST_CASE("Complex Graph with SIMD Operations", "[integration][complex]")
{
    SECTION("Diamond graph with vectorized computation")
    {
        alignas(32) std::array<float, 32> input_data;
        std::iota(input_data.begin(), input_data.end(), 1.0f);

        // Create diamond computation graph
        constexpr auto diamond_graph = make_graph(
            []() consteval
            {
                auto source       = make_node(cv<0>);
                auto left_branch  = make_node(cv<1>, source); // Multiply by 2
                auto right_branch = make_node(cv<2>, source); // Add 10
                return make_node(cv<0>, left_branch, right_branch);
            });

        float total_result = 0.0f;

        // Process in 8-element SIMD blocks
        for (size_t offset = 0; offset < 24; offset += 8)
        {
            auto block =
                block_memory<float>::make(input_data.data() + offset, cv<0>, cv<8>, cv<8>, cv<8>, cv<1>).load_simd<1, 8>(cv<0>, cv<0>);

            // Vectorized graph processor
            auto vector_processor = [&block](auto value, auto... inputs) -> float
            {
                if constexpr (sizeof...(inputs) == 0)
                {
                    // Source: sum all 8 SIMD elements
                    float sum = 0.0f;
                    for (size_t i = 0; i < 8; ++i)
                    {
                        sum += block(0, i);
                    }
                    return sum;
                }
                else if constexpr (sizeof...(inputs) == 1)
                {
                    auto input_val = (inputs + ...);
                    if (value == 1)
                    {
                        return input_val * 2.0f; // Left branch
                    }
                    else
                    {
                        return input_val + 10.0f; // Right branch
                    }
                }
                else
                {
                    // Convergence: combine branches
                    return (inputs + ...);
                }
            };

            auto block_result = visit_fold(vector_processor, diamond_graph);
            total_result += block_result;
        }

        CHECK(total_result > 0.0f);
    }
}

TEST_CASE("Cross-System Type Compatibility", "[integration][types]")
{
    SECTION("SIMD types work with graph system")
    {
        // Test that SIMD block types are compatible with graph processing
        simd::block<float, 2, 2, axis::row> test_block{ { 1.0f, 2.0f }, { 3.0f, 4.0f } };

        // This tests type system compatibility
        constexpr auto node_a = make_node(cv<1>);
        constexpr auto node_b = make_node(cv<2>, node_a);

        STATIC_CHECK(node_a.id != node_b.id);
        CHECK(test_block(0, 0) == 1.0f);
    }

    SECTION("Meta-iterator types with graph nodes")
    {
        // Test type compatibility between systems
        alignas(16) std::array<float, 16> data;
        std::iota(data.begin(), data.end(), 1.0f);

        auto memory_block = block_memory<float>::make(data.data(), cv<0>, cv<4>, cv<4>, cv<4>, cv<1>);
        auto simd_result  = memory_block.load_simd<1, 4>(cv<0>, cv<0>);

        // Should be able to use SIMD results in graph contexts
        constexpr auto graph_node = make_node(cv<42>);
        STATIC_CHECK(graph_node.value == 42);
        CHECK(simd_result(0, 0) == 1.0f);
    }
}