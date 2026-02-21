#pragma once

#include <crv/basic_types.hpp>
#include <crv/simd/block.hpp>

#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

namespace string_conversions
{

using namespace crv;

template <typename... types_t>
auto operator<<(std::ostream& os, const std::tuple<types_t...>& tuple) -> std::ostream&;

// Forward declarations for different simd::block specializations
template <typename T, size_t rows, size_t cols, crv::axis axis_v>
auto to_string(const crv::simd::block<T, rows, cols, axis_v>& block) -> std::string;

// Helper function to format individual values
template <typename T>
auto format_value(const T& value) -> std::string
{
    std::ostringstream oss;
    if constexpr (std::is_floating_point_v<T>)
    {
        oss << std::fixed << std::setprecision(6) << value;
    }
    else
    {
        oss << value;
    }
    return oss.str();
}

// Main implementation for simd::block to_string
template <typename T, size_t rows, size_t cols, crv::axis axis_v>
auto to_string(const crv::simd::block<T, rows, cols, axis_v>& block) -> std::string
{
    std::ostringstream oss;

    // Add type information
    oss << "simd::block<" << typeid(T).name() << ", " << rows << ", " << cols;
    if constexpr (axis_v == crv::axis::row)
    {
        oss << ", axis::row";
    }
    else
    {
        oss << ", axis::col";
    }
    oss << ">";

    // Handle different cases based on dimensions
    if constexpr (rows == 1 && cols == 1)
    {
        // Single value
        oss << "(" << format_value(block.at(0, 0)) << ")";
    }
    else if constexpr (rows == 1)
    {
        // Single row (vector)
        oss << "[";
        for (size_t col = 0; col < cols; ++col)
        {
            if (col > 0)
                oss << ", ";
            oss << format_value(block.at(0, col));
        }
        oss << "]";
    }
    else if constexpr (cols == 1)
    {
        // Single column (vector)
        oss << "[";
        for (size_t row = 0; row < rows; ++row)
        {
            if (row > 0)
                oss << ", ";
            oss << format_value(block.at(row, 0));
        }
        oss << "]";
    }
    else
    {
        // Full matrix
        oss << "[\n";
        for (size_t row = 0; row < rows; ++row)
        {
            oss << "  [";
            for (size_t col = 0; col < cols; ++col)
            {
                if (col > 0)
                    oss << ", ";
                oss << format_value(block.at(row, col));
            }
            oss << "]";
            if (row < rows - 1)
                oss << ",";
            oss << "\n";
        }
        oss << "]";
    }

    return oss.str();
}

// Compact version without type information for cleaner output
template <typename T, size_t rows, size_t cols, axis axis_v>
auto to_string_compact(const crv::simd::block<T, rows, cols, axis_v>& block) -> std::string
{
    std::ostringstream oss;

    // Handle different cases based on dimensions
    if constexpr (rows == 1 && cols == 1)
    {
        // Single value
        oss << format_value(block.at(0, 0));
    }
    else if constexpr (rows == 1)
    {
        // Single row (vector)
        oss << "[";
        for (size_t col = 0; col < cols; ++col)
        {
            if (col > 0)
                oss << ", ";
            oss << format_value(block.at(0, col));
        }
        oss << "]";
    }
    else if constexpr (cols == 1)
    {
        // Single column (vector)
        oss << "[";
        for (size_t row = 0; row < rows; ++row)
        {
            if (row > 0)
                oss << ", ";
            oss << format_value(block.at(row, 0));
        }
        oss << "]";
    }
    else
    {
        // Full matrix
        oss << "[";
        for (size_t row = 0; row < rows; ++row)
        {
            if (row > 0)
                oss << ", ";
            oss << "[";
            for (size_t col = 0; col < cols; ++col)
            {
                if (col > 0)
                    oss << ", ";
                oss << format_value(block.at(row, col));
            }
            oss << "]";
        }
        oss << "]";
    }

    return oss.str();
}

// Generic tuple string conversion
template <typename... types_t>
auto to_string(const std::tuple<types_t...>& tuple) -> std::string
{
    std::ostringstream oss;
    oss << "(";

    std::apply(
        [&oss](const auto&... elements)
        {
            size_t index = 0;
            ((oss << (index++ > 0 ? ", " : "") << elements), ...);
        },
        tuple);

    oss << ")";
    return oss.str();
}

// Compact tuple version
template <typename... types_t>
auto to_string_compact(const std::tuple<types_t...>& tuple) -> std::string
{
    return to_string(tuple); // Same as verbose for tuples
}

} // namespace string_conversions

// Stream operators for convenient std::cout usage
// template <typename T, size_t rows, size_t cols, axis axis_v>
// std::ostream& operator<<(std::ostream& os, const simd::block<T, rows, cols, axis_v>& block)
// {
//     return os << string_conversions::to_string_compact(block);
// }

// Stream operator for tuples
template <typename... types_t>
auto operator<<(std::ostream& os, const std::tuple<types_t...>& tuple) -> std::ostream&
{
    return os << string_conversions::to_string(tuple);
}

// Alternative verbose stream operator (can be enabled by defining VERBOSE_SIMD_OUTPUT)
#ifdef VERBOSE_SIMD_OUTPUT
template <typename T, size_t rows, size_t cols, axis axis_v>
std::ostream& operator<<(std::ostream& os, const simd::block<T, rows, cols, axis_v>& block)
{
    return os << string_conversions::to_string(block);
}
#endif
