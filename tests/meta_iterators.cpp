#include <digraph.hpp>
#include <iterator_transformations.hpp>
#include <meta_iterator.hpp>
#include <util/Macros.h>

THIRD_PARTY_INCLUDES_BEGIN
#include <catch2/catch_test_macros.hpp>
THIRD_PARTY_INCLUDES_END

#include <iostream>
#include <sstream>
#include <type_traits>
#include <vector>

using namespace digraph;
using namespace meta_iter;

// ==============================================================================
//                        LAMBDA NODE DEFINITIONS
// ==============================================================================
// Lambda that prints its position when called
auto print_lambda_1x1 = [](int x, int y)
{
    std::cout << "1x1[" << x << "," << y << "] ";
    return x + y;
};

auto print_lambda_1x4 = [](int x, int y)
{
    std::cout << "1x4[" << x << "," << y << "] ";
    return x * 4 + y;
};

auto print_lambda_4x4 = [](int x, int y)
{
    std::cout << "4x4[" << x << "," << y << "] ";
    return x * y;
};

auto print_lambda_2x2 = [](int x, int y)
{
    std::cout << "2x2[" << x << "," << y << "] ";
    return x * 2 + y;
};

auto print_lambda_2x3 = [](int x, int y)
{
    std::cout << "2x3[" << x << "," << y << "] ";
    return x * 3 + y;
};

auto print_lambda_3x2 = [](int x, int y)
{
    std::cout << "3x2[" << x << "," << y << "] ";
    return x * 2 + y * 3;
};

// ==============================================================================
//                         ITERATOR WRAPPER
// ==============================================================================

template <size_t RowStep, size_t ColStep, typename Lambda>
struct iterator_node
{
    static constexpr size_t row_step = RowStep;
    static constexpr size_t col_step = ColStep;

    Lambda lambda;
    size_t logical_row     = 0; // Logical position in our step pattern
    size_t logical_col     = 0;
    size_t call_count      = 0;
    size_t increment_count = 0; // Track actual increments

    explicit iterator_node(auto, auto, Lambda l) : lambda(std::move(l))
    {
    }

    void prepare_next()
    {
        increment_count++;
        // Move to next position in our logical space
        logical_col++;
        if (logical_col >= (16 / col_step))
        { // Wrap based on our step size
            logical_col = 0;
            logical_row++;
            if (logical_row >= (16 / row_step))
            { // Wrap based on our step size
                logical_row = 0;
            }
        }
    }

    void print()
    {
        call_count++;
        // Convert logical position to actual position using step pattern
        auto actual_row = logical_row * row_step;
        auto actual_col = logical_col * col_step;
        lambda(static_cast<int>(actual_row), static_cast<int>(actual_col));
    }

    // Required by Iterator concept - returns a simple stub
    simd::vector<int, row_step * col_step> get() const
    {
        return simd::vector<int, row_step * col_step>(static_cast<int>(logical_row * row_step + logical_col * col_step));
    }

    size_t get_call_count() const
    {
        return call_count;
    }
    size_t get_increment_count() const
    {
        return increment_count;
    }
    std::pair<size_t, size_t> get_position() const
    {
        return { logical_row * row_step, logical_col * col_step };
    }
};

template <is_constant_value Rows, is_constant_value Cols, typename Lambda>
iterator_node(Rows, Cols, Lambda) -> iterator_node<Rows::const_value, Cols::const_value, Lambda>;

// ==============================================================================
//                           GRAPH DEFINITIONS
// ==============================================================================

// Create a simple computation graph with different step patterns
TEST_CASE("Meta-iterator with digraph visualization", "[meta_iterator][digraph]")
{

    SECTION("Basic 1x1 step pattern")
    {
        std::cout << "\n=== 1x1 Step Pattern Test ===\n";

        auto iter_1x1 = iterator_node{ cv<1>, cv<1>, print_lambda_1x1 };
        auto meta     = make_meta_iterator<1, 1>(std::move(iter_1x1));

        std::cout << "Every position should increment:\n";
        for (size_t row = 0; row < 4; row += 1)
        {
            for (size_t col = 0; col < 4; col += 1)
            {
                std::cout << "(" << row << "," << col << "): ";
                meta.step(row, col);
                meta.template get<0>().print();
                std::cout << "\n";
            }
        }

        REQUIRE(meta.template get<0>().get_call_count() == 16); // Should print every position
        REQUIRE(meta.template get<0>().get_increment_count() == 16); // Should increment every time
    }

    SECTION("1x4 step pattern")
    {
        std::cout << "\n=== 1x4 Step Pattern Test ===\n";

        auto iter_1x4 = iterator_node{ cv<1>, cv<4>, print_lambda_1x4 };
        auto meta     = make_meta_iterator<1, 1>(std::move(iter_1x4));

        std::cout << "Should increment only at columns 0, 4, 8, 12...:\n";
        size_t prev_inc = 0;
        for (size_t row = 0; row < 2; row += 1)
        {
            for (size_t col = 0; col < 8; col += 1)
            {
                std::cout << "(" << row << "," << col << "): ";
                meta.step(row, col);
                meta.template get<0>().print();
                auto curr_inc = meta.template get<0>().get_increment_count();
                if (curr_inc > prev_inc)
                {
                    std::cout << " [INCREMENTED!]";
                    prev_inc = curr_inc;
                }
                std::cout << " [total_inc:" << curr_inc << "]\n";
            }
        }

        // Should only increment at positions where col % 4 == 0
        REQUIRE(meta.template get<0>().get_increment_count() == 4); // cols 0,4 for 2 rows
    }

    SECTION("4x4 step pattern")
    {
        std::cout << "\n=== 4x4 Step Pattern Test ===\n";

        auto iter_4x4 = iterator_node{ cv<4>, cv<4>, print_lambda_4x4 };
        auto meta     = make_meta_iterator<1, 1>(std::move(iter_4x4));

        std::cout << "Should increment only at positions (0,0), (0,4), (0,8), (4,0), (4,4)...:\n";
        size_t prev_inc = 0;
        for (size_t row = 0; row < 8; row += 1)
        {
            for (size_t col = 0; col < 8; col += 1)
            {
                meta.step(row, col);
                auto curr_inc = meta.template get<0>().get_increment_count();
                if (curr_inc > prev_inc)
                {
                    std::cout << "(" << row << "," << col << "): ";
                    meta.template get<0>().print();
                    std::cout << " [INCREMENTED! total=" << curr_inc << "]\n";
                    prev_inc = curr_inc;
                }
            }
        }

        // Should only increment at positions where both row % 4 == 0 AND col % 4 == 0
        REQUIRE(meta.template get<0>().get_increment_count() == 4); // (0,0), (0,4), (4,0), (4,4)
    }

    SECTION("Mixed step patterns")
    {
        std::cout << "\n=== Mixed Step Patterns Test ===\n";

        auto iter_1x1 = iterator_node{ cv<1>, cv<1>, print_lambda_1x1 };
        auto iter_2x2 = iterator_node{ cv<2>, cv<2>, print_lambda_2x2 };
        auto iter_2x3 = iterator_node{ cv<2>, cv<3>, print_lambda_2x3 };
        auto iter_3x2 = iterator_node{ cv<3>, cv<2>, print_lambda_3x2 };

        auto meta = make_meta_iterator<1, 1>(std::move(iter_1x1), std::move(iter_2x2), std::move(iter_2x3), std::move(iter_3x2));

        std::cout << "Testing different patterns across 8x8 grid:\n";
        for (size_t row = 0; row < 8; row += 1)
        {
            for (size_t col = 0; col < 8; col += 1)
            {
                meta.step(row, col);

                // Track increments
                static size_t prev_inc[4] = { 0, 0, 0, 0 };
                size_t curr_inc[4]        = { meta.template get<0>().get_increment_count(), meta.template get<1>().get_increment_count(), meta.template get<2>().get_increment_count(), meta.template get<3>().get_increment_count() };

                bool any_increment = false;
                for (int i = 0; i < 4; i++)
                {
                    if (curr_inc[i] > prev_inc[i])
                    {
                        any_increment = true;
                        break;
                    }
                }

                if (any_increment)
                {
                    std::cout << "Step at (" << row << "," << col << "): ";
                    for (int i = 0; i < 4; i++)
                    {
                        if (curr_inc[i] > prev_inc[i])
                        {
                            switch (i)
                            {
                            case 0:
                                meta.template get<0>().print();
                                break;
                            case 1:
                                meta.template get<1>().print();
                                break;
                            case 2:
                                meta.template get<2>().print();
                                break;
                            case 3:
                                meta.template get<3>().print();
                                break;
                            default:
                                // Should not reach here with current test setup
                                break;
                            }
                            prev_inc[i] = curr_inc[i];
                        }
                    }
                    std::cout << "\n";
                }
            }
        }

        std::cout << "\nFinal increment counts:\n";
        std::cout << "1x1: " << meta.template get<0>().get_increment_count() << " increments\n";
        std::cout << "2x2: " << meta.template get<1>().get_increment_count() << " increments\n";
        std::cout << "2x3: " << meta.template get<2>().get_increment_count() << " increments\n";
        std::cout << "3x2: " << meta.template get<3>().get_increment_count() << " increments\n";

        // Verify expected increment counts for 8x8 grid
        REQUIRE(meta.template get<0>().get_increment_count() == 64); // Every position
        REQUIRE(meta.template get<1>().get_increment_count() == 16); // Every 2x2: 4x4 positions
        REQUIRE(meta.template get<2>().get_increment_count() == 12); // Every 2x3: rows 0,2,4,6 × cols 0,3,6 = 4×3 = 12
        REQUIRE(meta.template get<3>().get_increment_count() == 12); // Every 3x2: rows 0,3,6 × cols 0,2,4,6 = 3×4 = 12
    }

    SECTION("Uniform step pattern optimization")
    {
        std::cout << "\n=== Uniform Step Pattern Test ===\n";

        // Create multiple iterators with same step pattern
        auto iter1 = iterator_node{ cv<2>, cv<2>, print_lambda_2x2 };
        auto iter2 = iterator_node{ cv<2>, cv<2>, print_lambda_1x1 };
        auto iter3 = iterator_node{ cv<2>, cv<2>, print_lambda_4x4 };

        // Use uniform meta-iterator (should be super efficient)
        auto uniform_meta = make_uniform_meta_iterator<2, 2>(std::move(iter1), std::move(iter2), std::move(iter3));

        std::cout << "Testing uniform 2x2 step pattern (should be highly optimized):\n";

        size_t steps = 0;
        for (size_t row = 0; row < 8; row += 2)
        {
            for (size_t col = 0; col < 8; col += 2)
            {
                std::cout << "Step " << steps << ": ";

                // All iterators increment together
                uniform_meta.step(row, col);

                // Print all states
                uniform_meta.template get<0>().print();
                uniform_meta.template get<1>().print();
                uniform_meta.template get<2>().print();

                std::cout << "\n";
                steps++;
            }
        }

        // All should have same call count since they have same step pattern
        auto count1 = uniform_meta.template get<0>().get_call_count();
        auto count2 = uniform_meta.template get<1>().get_call_count();
        auto count3 = uniform_meta.template get<2>().get_call_count();

        std::cout << "Uniform call counts: " << count1 << ", " << count2 << ", " << count3 << "\n";

        REQUIRE(count1 == count2);
        REQUIRE(count2 == count3);
        REQUIRE(count1 == 16); // 8x8 space with 2x2 steps = 16 steps
    }
}

// ==============================================================================
//                    DIGRAPH INTEGRATION TEST
// ==============================================================================

TEST_CASE("Digraph node transformation", "[meta_iterator ][digraph][transform]")
{
    SECTION("Node id operations")
    {
        constexpr auto node_A = Node<42>{}; // Simple value
        constexpr auto node_B = Node<100, node_A.id>{}; // Depends on A

        // Test dependency collection (unused)
        (void)collect_dependent_nodes(node_B);

        constexpr auto id = make_instance_id(cv<10>);
        static_assert(is_empty_v<decltype(cv<10>)>);
        static_assert(is_constant_value<decltype(id)>);

        constexpr auto cv_node_A = make_node(cv<42>); // Simple value
        constexpr auto cv_node_B = make_node(cv<100>, cv_node_A); // Depends on A

        // constexpr auto cv_ids = make_id_tuple<2>(cv_node_A, cv_node_B);
        // STATIC_REQUIRE(cv_ids.size() == 2);
        // STATIC_REQUIRE(cv_ids[0] == cv_node_A.get().id);
        // STATIC_REQUIRE(cv_ids[1] == cv_node_B.get().id);
        // STATIC_REQUIRE(std::remove_cvref_t<decltype(cv_node_A.get())>::type_id == cv_node_A.get().id);
        // STATIC_REQUIRE(std::remove_cvref_t<decltype(cv_node_B.get())>::type_id == cv_node_B.get().id);

        // Test dependency collection (unused)
        (void)collect_dependent_nodes(cv_node_B);
    }
    SECTION("Node value extraction and transformation")
    {
        // Create digraph nodes with lambda values
        constexpr auto node_A = make_node(cv<42>); // Simple value
        constexpr auto node_B = make_node(cv<100>, node_A); // Depends on A

        // Verify basic graph structure
        STATIC_REQUIRE(node_A.value == 42);
        STATIC_REQUIRE(node_B.value == 100);
        STATIC_REQUIRE(node_B.input_count == 1);

        // Test dependency collection
        constexpr auto g = make_graph(node_B);

        STATIC_REQUIRE(g.size() == 2); // Should include both A and B

        std::cout << "\nDigraph structure verified:\n";
        std::cout << "Node A value: " << node_A.value << "\n";
        std::cout << "Node B value: " << node_B.value << " (depends on A)\n";
        std::cout << "Total dependencies: " << g.size() << "\n";
    }
}

// ==============================================================================
//                         FUTURE INTEGRATION
// ==============================================================================

TEST_CASE("Future: Full digraph to meta-iterator pipeline", "[meta_iterator][future]")
{
    // This test outlines the future integration where:
    // 1. Create digraph with lambda nodes + step properties
    // 2. Transform graph using visitor to create iterator graph
    // 3. Extract DFS tuple and feed to meta-iterator
    // 4. Traverse computation space efficiently

    std::cout << "\n=== Future Integration Outline ===\n";
    std::cout << "1. Digraph with lambda nodes + step properties\n";
    std::cout << "2. Node transform visitor: lambda -> iterator\n";
    std::cout << "3. DFS tuple extraction\n";
    std::cout << "4. Meta-iterator traversal\n";
    std::cout << "5. Efficient multi-step computation\n";

    // Placeholder for future implementation
    REQUIRE(true); // Always passes for now
}
