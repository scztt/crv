#include "basic_types.hpp"
#include "digraph.hpp"
#include "graph_processing.hpp"
#include "meta_iterator.hpp"
#include "type_lookup.hpp"

#include <array>
#include <catch2/catch_test_macros.hpp>
#include <iostream>
#include <numeric>
#include <type_traits>

using namespace digraph;
using namespace meta_iter;

// ==============================================================================
//                        LAMBDA OPERATIONS FOR GRAPH NODES
// ==============================================================================

// Basic math operations as lambdas for simd_blocks
auto add_op = [](auto a, auto b)
{
    return a + b; // simd_block supports operator+
};

auto mul_op = [](auto a, auto b)
{
    return a * b; // simd_block supports operator*
};

auto neg_op = [](auto a)
{
    return -a; // simd_block supports unary operator-
};

// Constant generator (takes no inputs)
auto const_op = []()
{
    return simd_block<float, 1, 4, Axis::Col>(2.0f); // Fill with constant 2.0
};

// ==============================================================================
//                        GRAPH TO ITERATOR TRANSFORMATION
// ==============================================================================

// Transform node values into iterators using visit_node
template <size_t Rows, size_t Cols>
struct node_to_iterator_visitor
{
    // Memory reference (placeholder for actual memory) -> read iterator
    template <typename T>
    auto operator()(T value) const
    {
        if constexpr (std::is_same_v<T, int>)
        {
            // Placeholder value - we'll inject memory in the test
            return nullptr; // Will be replaced with actual memory iterator
        }
        else
        {
            // Lambda operation -> operation iterator
            return make_operation_iterator<Rows, Cols>(value);
        }
    }
};

// ==============================================================================
//                        GRAPH VISITORS FOR ITERATOR OPERATIONS
// ==============================================================================

// Visitor that calls increment() on iterators
struct increment_visitor
{
    template <typename Iterator>
    void operator()(Iterator& iter) const
    {
        iter.increment();
    }
};

// Visitor that calls get() on iterators, handling different arities
struct flow_visitor
{
    // For read iterators (no inputs)
    template <typename Iterator>
    auto operator()(Iterator& iter) const -> decltype(iter.get())
    {
        return iter.get();
    }

    // For operation iterators (with inputs)
    template <typename Iterator, typename... Args>
    auto operator()(Iterator& iter, Args&&... args) const -> decltype(iter.get(std::forward<Args>(args)...))
    {
        return iter.get(std::forward<Args>(args)...);
    }
};

template <typename T, typename tag_t>
struct tagged_input
{
    using tag = tag_t;
};

template <typename T>
concept is_tagged_input = requires { typename T::tag; };

TEST_CASE("SIMD Graph Processing - Basic Pipeline", "[simd][graph][pipeline]")
{

    // SECTION("Create diamond graph with basic math operations")
    // {
    //     // Create test data: 2x4 matrix = 8 floats
    //     alignas(64) std::array<float, 8> test_data = {
    //         1.0f, 2.0f, 3.0f, 4.0f, // row 0
    //         5.0f, 6.0f, 7.0f, 8.0f // row 1
    //     };

    //     auto memory_block = block_memory<float>::make(
    //         test_data.data(),
    //         cv<0>, // ptr, alignment
    //         cv<2>,
    //         cv<4>, // rows, cols
    //         cv<4>,
    //         cv<1> // row_stride, col_stride
    //     );

    //     // Step 1: Create computation graph using digraph nodes
    //     struct _memory_in;

    //     constexpr auto input_node  = Node<tagged_input<decltype(memory_block) const&, _memory_in>{}>{};
    //     constexpr auto const_node  = Node<const_op>{}; // Constant generator
    //     constexpr auto add_node    = Node<add_op, input_node.id, const_node.id>{}; // input + constant
    //     constexpr auto mul_node    = Node<mul_op, input_node.id, const_node.id>{}; // input * constant
    //     constexpr auto output_node = Node<add_op, add_node.id, mul_node.id>{}; // (input + const) + (input * const)

    //     REQUIRE(input_node.input_count == 0u);
    //     REQUIRE(const_node.input_count == 0u);
    //     REQUIRE(add_node.input_count == 2u);
    //     REQUIRE(mul_node.input_count == 2u);
    //     REQUIRE(output_node.input_count == 2u);

    //     // Step 2: Transform graph into iterator graph (manual for now, will refactor)
    //     auto read_iter   = make_read_iterator<1, 4>(memory_block);
    //     auto const_iter  = make_operation_iterator<1, 4>(const_op);
    //     auto add_iter    = make_operation_iterator<1, 4>(add_op);
    //     auto mul_iter    = make_operation_iterator<1, 4>(mul_op);
    //     auto output_iter = make_operation_iterator<1, 4>(add_op);

    //     auto iterator_factory = visit_node<[](auto value)
    //                                        {
    //                                            using value_t = std::remove_cvref_t<decltype(value)>;
    //                                            if constexpr (is_tagged_input<value_t>)
    //                                            {
    //                                                if constexpr (std::is_same_v<typename value_t::tag, _memory_in>)
    //                                                {
    //                                                    return [](auto v)
    //                                                    {
    //                                                        return make_read_iterator<1, 4>(v);
    //                                                    };
    //                                                }
    //                                                else
    //                                                {
    //                                                    static_assert(false, "Unknown tagged input type");
    //                                                }
    //                                            }
    //                                            else
    //                                            {
    //                                                using op = std::remove_cvref_t<decltype(value)>;
    //                                                return [](auto)
    //                                                {
    //                                                    return type_code<decltype(make_operation_iterator<1, 4>(op{}))>{};
    //                                                };
    //                                            }
    //                                        }>(output_node);

    //     // Step 3: Allocate output buffer for 1x4 results
    //     alignas(64) std::array<float, 4> output_buffer;

    //     // Step 4: Process 2 iterations (2 rows, 1x4 each)
    //     for (int iteration = 0; iteration < 2; ++iteration)
    //     {
    //         std::cout << "\n=== Iteration " << iteration << " ===\n";
    //         std::cout << "Read position: [" << read_iter.row() << ", " << read_iter.col() << "]\n";

    //         // Step 4a: Flow values through the graph (get operation)
    //         auto input_block  = read_iter.get();
    //         auto const_block  = const_iter.get();
    //         auto add_result   = add_iter.get(input_block, const_block);
    //         auto mul_result   = mul_iter.get(input_block, const_block);
    //         auto final_result = output_iter.get(add_result, mul_result);

    //         // auto output = visit_flow(
    //         //     [](auto& iter, auto&&... inputs)
    //         //     {
    //         //         using iterator_t             = std::remove_cvref_t<decltype(iter)>::type;
    //         //         constexpr auto make_iterator = [](auto... args)
    //         //         {
    //         //             return iterator_t{ args... };
    //         //         };
    //         //         return std::tuple_cat(std::make_tuple(make_iterator), inputs...);
    //         //     },
    //         //     iterators);

    //         // const auto iterators = std::apply(
    //         //     [](auto... funcs)
    //         //     {
    //         //         return std::tuple()
    //         //     },
    //         //     output);

    //         // Step 4b: Write result to output buffer
    //         for (size_t i = 0; i < 4; ++i)
    //         {
    //             output_buffer[i] = final_result(0, i);
    //         }

    //         // Print results for verification
    //         std::cout << "Input:  [" << input_block(0, 0) << ", " << input_block(0, 1) << ", " << input_block(0, 2) << ", " << input_block(0, 3) << "]\n";
    //         std::cout << "Output: [" << output_buffer[0] << ", " << output_buffer[1] << ", " << output_buffer[2] << ", " << output_buffer[3] << "]\n";

    //         // Step 4c: Increment iterators (simplified for now)
    //         read_iter.increment();
    //         // const_iter.increment();  // No-op
    //         // Other iterators don't need increment as they're operation iterators

    //         // Verify expected results: (input + 2) + (input * 2) = 3*input + 2
    //         float expected[4];
    //         for (size_t i = 0; i < 4; ++i)
    //         {
    //             expected[i] = 3.0f * test_data[iteration * 4 + i] + 2.0f;
    //         }

    //         CHECK(output_buffer[0] == expected[0]);
    //         CHECK(output_buffer[1] == expected[1]);
    //         CHECK(output_buffer[2] == expected[2]);
    //         CHECK(output_buffer[3] == expected[3]);
    //     }
    // }
}

TEST_CASE("SIMD Iterator Basics", "[simd][iterator]")
{

    SECTION("Read iterator advances correctly")
    {
        alignas(64) std::array<float, 8> test_data;
        std::iota(test_data.begin(), test_data.end(), 1.0f); // 1,2,3,4,5,6,7,8

        auto memory_block = block_memory<float>::make(test_data.data(), cv<0>, cv<2>, cv<4>, cv<4>, cv<1>);

        auto read_iter = make_read_iterator<1, 4>(memory_block);

        // First read should get [1,2,3,4]
        auto result1 = read_iter.get();
        float val1_0 = result1(0, 0);
        float val1_1 = result1(0, 1);
        float val1_2 = result1(0, 2);
        float val1_3 = result1(0, 3);
        CHECK(val1_0 == 1.0f);
        CHECK(val1_1 == 2.0f);
        CHECK(val1_2 == 3.0f);
        CHECK(val1_3 == 4.0f);

        read_iter.increment();

        // Second read should get [5,6,7,8] (next row)
        auto result2 = read_iter.get();
        float val2_0 = result2(0, 0);
        float val2_1 = result2(0, 1);
        float val2_2 = result2(0, 2);
        float val2_3 = result2(0, 3);
        CHECK(val2_0 == 5.0f);
        CHECK(val2_1 == 6.0f);
        CHECK(val2_2 == 7.0f);
        CHECK(val2_3 == 8.0f);
    }

    SECTION("Operation iterator applies lambda correctly")
    {
        auto double_op = [](auto block)
        {
            return block * 2.0f;
        };

        auto op_iter = make_operation_iterator<1, 4>(double_op);

        auto input  = simd_block<float, 1, 4, Axis::Col>{ 1.0f, 2.0f, 3.0f, 4.0f };
        auto result = op_iter.get(input);

        float val_0 = result(0, 0);
        float val_1 = result(0, 1);
        float val_2 = result(0, 2);
        float val_3 = result(0, 3);
        CHECK(val_0 == 2.0f);
        CHECK(val_1 == 4.0f);
        CHECK(val_2 == 6.0f);
        CHECK(val_3 == 8.0f);
    }

    SECTION("Simplified graph processing with visitor pattern concepts")
    {
        // Demonstrate the visitor pattern concepts with a simpler approach
        alignas(64) std::array<float, 8> test_data = {
            1.0f, 2.0f, 3.0f, 4.0f, // row 0
            5.0f, 6.0f, 7.0f, 8.0f // row 1
        };

        auto memory_block = block_memory<float>::make(test_data.data(), cv<0>, cv<2>, cv<4>, cv<4>, cv<1>);

        // Create individual iterators directly (simpler approach)
        auto read_iter   = make_read_iterator<1, 4>(memory_block);
        auto const_iter  = make_operation_iterator<1, 4>(const_op);
        auto add_iter    = make_operation_iterator<1, 4>(add_op);
        auto mul_iter    = make_operation_iterator<1, 4>(mul_op);
        auto output_iter = make_operation_iterator<1, 4>(add_op);

        // Define increment visitor as lambda
        auto increment_visitor = [&read_iter]()
        {
            read_iter.increment();
            // Other iterators are stateless
        };

        // Define flow computation as lambda
        auto compute_flow = [&]()
        {
            auto input_block = read_iter.get();
            auto const_block = const_iter.get();
            auto add_result  = add_iter.get(input_block, const_block);
            auto mul_result  = mul_iter.get(input_block, const_block);
            return output_iter.get(add_result, mul_result);
        };

        // Process 2 iterations to verify the pattern
        for (int iteration = 0; iteration < 2; ++iteration)
        {
            auto result = compute_flow();

            // Verify expected results: (input + 2) + (input * 2) = 3*input + 2
            float expected[4];
            for (size_t i = 0; i < 4; ++i)
            {
                expected[i] = 3.0f * test_data[iteration * 4 + i] + 2.0f;
            }

            float val_0 = result(0, 0);
            float val_1 = result(0, 1);
            float val_2 = result(0, 2);
            float val_3 = result(0, 3);
            CHECK(val_0 == expected[0]);
            CHECK(val_1 == expected[1]);
            CHECK(val_2 == expected[2]);
            CHECK(val_3 == expected[3]);

            increment_visitor();
        }
    }
}