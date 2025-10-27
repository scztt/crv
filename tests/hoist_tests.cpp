#include <compile_time_values.hpp>
#include <hoist.hpp>
#include <string_conversions.hpp>

#include <catch2/catch_test_macros.hpp>
#include <iostream>

// Use the same props as in graph_processing.hpp to avoid conflicts
// namespace props
// {
// constexpr auto rows       = tag_spec{ type_code_v<int>, options{ tag_v<struct rows_tag> } };
// constexpr auto cols       = tag_spec{ type_code_v<int>, options{ tag_v<struct cols_tag> } };
// constexpr auto row_offset = tag_spec{ type_code_v<int>, options{ tag_v<struct row_offset_tag> } };
// constexpr auto col_offset = tag_spec{ type_code_v<int>, options{ tag_v<struct col_offset_tag> } };
// } // namespace props

TEST_CASE("Hoist Test from graph_processing.hpp", "[hoist][integration]")
{
    // Move the original hoist_test here and convert to proper test
    const auto test_hoist = [](const int r, const int c)
    {
        const auto v             = properties<props::rows, props::cols>::make(r, c);
        constexpr auto row_hoist = hoist::values<props::rows, 1, 2, 3, 4, 5, 6, 7, 8>{};
        constexpr auto col_hoist = hoist::values<props::cols, 1, 2, 3, 4, 5, 6, 7, 8>{};

        size_t call_count = 0;

        const auto hoist_fn = hoist::hoisted(
            [&](auto props)
            {
                call_count++;

                // Values should be hoisted to compile-time if they're in the hoist list
                bool row_hoisted = is_constant_value<decltype(props[props::rows])> || !row_hoist.includes(props[props::rows].get());
                bool col_hoisted = is_constant_value<decltype(props[props::cols])> || !col_hoist.includes(props[props::cols].get());

                REQUIRE(row_hoisted);
                REQUIRE(col_hoisted);

                return std::make_pair(props[props::rows].get(), props[props::cols].get());
            },
            row_hoist,
            col_hoist);

        auto [result_row, result_col] = hoist_fn(v);

        // Examples of different ways to print debug info in Catch2:
        INFO("Hoist function called " << call_count << " times");  // Only shown on failure
        WARN("Processing values: r=" << r << ", c=" << c);          // Always shown
        std::cout << "Result tuple: " << std::make_tuple(result_row, result_col) << std::endl;  // Captured, shown on failure or with -s

        REQUIRE(call_count == 1);
        return std::make_pair(result_row, result_col);
    };

    SECTION("Values in hoist list")
    {
        auto [r, c] = test_hoist(3, 5);
        REQUIRE(r == 3);
        REQUIRE(c == 5);
    }

    SECTION("Values outside hoist list")
    {
        auto [r, c] = test_hoist(10, 12);
        REQUIRE(r == 10);
        REQUIRE(c == 12);
    }
}

TEST_CASE("Hoist Range - Basic Functionality", "[hoist][range]")
{
    SECTION("Range construction")
    {
        // Test basic range construction without complex operations
        const auto range = hoist::range{ props::row_offset, props::rows };

        // Check range properties
        REQUIRE(range.start_spec == props::row_offset);
        REQUIRE(range.size_spec == props::rows);
    }

    SECTION("Power of 2 partitioning logic")
    {
        const auto range = hoist::range{ props::row_offset, props::rows };

        auto partitions_8 = range.partitions_needed(8);
        REQUIRE(std::tuple_size_v<decltype(partitions_8)> >= 1);

        auto partitions_6 = range.partitions_needed(6);
        REQUIRE(std::tuple_size_v<decltype(partitions_6)> >= 1);
    }
}

TEST_CASE("Hoist Range - Multiple Ranges", "[hoist][range][multiple]")
{
    SECTION("Two ranges - MxN calls")
    {
        using props_t        = properties<props::rows, props::cols, props::row_offset, props::col_offset>;
        const auto p         = props_t::make(7, 11, 0, 0);
        const auto row_range = hoist::range{ props::row_offset, props::rows };
        const auto col_range = hoist::range{ props::col_offset, props::cols };

        size_t call_count = 0;
        std::vector<std::tuple<int, int, int, int>> calls; // (row_offset, row_size, col_offset, col_size)

        hoist::hoisted_range(
            [&](auto props)
            {
                call_count++;

                // Both row and col sizes should be compile-time constants
                REQUIRE(is_constant_value<decltype(props[props::rows])>);
                REQUIRE(is_constant_value<decltype(props[props::cols])>);

                calls.emplace_back(props[props::row_offset].get(), props[props::rows].get(), props[props::col_offset].get(), props[props::cols].get());
            },
            row_range,
            col_range)(p);

        REQUIRE(call_count == 9);
        REQUIRE(!calls.empty());

        // Verify all sizes are powers of 2
        for (const auto& [row_off, row_size, col_off, col_size] : calls)
        {
            REQUIRE((row_size & (row_size - 1)) == 0);
            REQUIRE((col_size & (col_size - 1)) == 0);
        }
    }
}

TEST_CASE("Range Partitioning Logic", "[hoist][range][partitioning]")
{
    SECTION("Power of 2 partitioning")
    {
        const auto range = hoist::range{ props::row_offset, props::rows };

        SECTION("Size 8 partitioning")
        {
            auto partitions = range.partitions_needed(8);

            // Should have at least one partition
            REQUIRE(std::tuple_size_v<decltype(partitions)> >= 1);

            // Check first partition
            auto [size, count] = std::get<0>(partitions);
            REQUIRE(is_constant_value<decltype(size)>);
            REQUIRE(size.get() == 8);
            REQUIRE(count == 1);
        }

        SECTION("Size 6 partitioning")
        {
            auto partitions = range.partitions_needed(6);

            // Should break down 6 into smaller power-of-2 chunks
            // e.g., 6 = 4 + 2, so we should get partitions for 4 and 2
            REQUIRE(std::tuple_size_v<decltype(partitions)> >= 2);
        }
    }
}
