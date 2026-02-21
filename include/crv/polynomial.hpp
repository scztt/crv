#pragma once

#include <crv/basic_types.hpp>
#include <crv/numerics.hpp>
#include <crv/simd/block.hpp>
#include <crv/simd/vector.hpp>
#include <crv/simd/vector_functions.hpp>
#include <crv/util/property_definitions.hpp>
#include <crv/utility.hpp>

#include <tuple>
#include <type_traits>

namespace crv
{

namespace props
{

template <typename polynomial_t>
constexpr auto polynomial = tag_spec{ type_code_v<polynomial_t>, options{ tag_v<struct polynomial_tag> } };

};

template <axis axis_v, typename... coefficients_t>
struct polynomial
{
    using value_t              = std::common_type_t<decltype(unwrap_value(std::declval<coefficients_t>()))...>;
    static constexpr auto axis = axis_v;

    std::tuple<coefficients_t...> coefficients;
    static constexpr u64 degree_val = sizeof...(coefficients_t) - 1;

    [[nodiscard]] constexpr auto degree() const
    {
        return degree_val;
    }

    template <typename... args_t>
    constexpr polynomial(auto, args_t&&... args)
        : coefficients{ std::forward<args_t>(args)... }
    {
    }

    template <typename... tuple_args_t>
    constexpr polynomial(auto, const std::tuple<tuple_args_t...>& tuple_args)
        : polynomial(
              std::apply(
                  [](auto&&... args)
                  {
                      return std::make_index_sequence<sizeof...(args)>{};
                  },
                  tuple_args),
              tuple_args)
    {
    }

    // Evaluate polynomial at given index
    template <typename col_cursor_t, typename row_cursor_t>
    constexpr auto operator()(col_cursor_t col_t, row_cursor_t row_t) const -> value_t
    {
        if constexpr (axis_v == axis::col)
        {
            return evaluate_impl(col_t, std::index_sequence_for<coefficients_t...>{});
        }
        else
        {
            return evaluate_impl(row_t, std::index_sequence_for<coefficients_t...>{});
        }
    }
    template <typename index_t, size_t... Is>
    constexpr auto evaluate_impl(index_t index, std::index_sequence<Is...>) const -> value_t
    {
        auto evaluate_term = [&]<u64 I>()
        {
            value_t index_power = value_t{ 1 };
            for (auto i = 0; i < I; ++i)
            {
                index_power *= static_cast<value_t>(index);
            }
            return unwrap_value(std::get<I>(coefficients)) * index_power;
        };

        return (evaluate_term.template operator()<Is>() + ...);
    }

    template <u64 count, typename index_t, size_t... Is>
    constexpr auto evaluate_impl_simd(index_t start_index, std::index_sequence<Is...>) const -> simd::vector<value_t, count>
    {
        // Create a vector of indices: [start_index, start_index+1, ..., start_index+Count-1]
        const auto indices = static_cast<value_t>(start_index) + simd::steps_v<value_t, count>;

        // Initialize result to zero
        simd::vector<value_t, count> result = simd::vector_filled<count>(value_t{ 0 });

        // Evaluate each term of the polynomial using SIMD
        auto evaluate_term_simd = [&]<size_t I>() -> simd::vector<value_t, count>
        {
            if constexpr (I == 0)
            {
                // x^0 = 1, just broadcast the coefficient
                return simd::vector_filled<count>(unwrap_value(std::get<I>(coefficients)));
            }
            else
            {
                // Compute x^I using repeated multiplication
                simd::vector<value_t, count> index_power = indices;
                for (size_t i = 1; i < I; ++i)
                {
                    index_power = index_power * indices;
                }
                // Multiply by coefficient
                return index_power * simd::vector_filled<count>(unwrap_value(std::get<I>(coefficients)));
            }
        };

        // Sum all terms using fold expression
        ((result = result + evaluate_term_simd.template operator()<Is>()), ...);

        return result;
    }

    template <typename... other_coefficients_t>
    friend constexpr auto operator==(const polynomial& self, const polynomial<axis_v, other_coefficients_t...>& other) -> bool
    {
        if constexpr (sizeof...(coefficients_t) != std::tuple_size_v<decltype(other.coefficients)>)
        {
            return false;
        }

        return std::apply(
            [](auto... args)
            {
                return (args && ...);
            },
            apply_elementwise(
                [](auto a, auto b)
                {
                    return a == b;
                },
                self.coefficients, other.coefficients));
    }

    // Coefficient access
    template <size_t index>
    constexpr auto operator[](size_t) const -> value_t
    {
        return std::get<index>(coefficients);
    }

    constexpr auto operator[](size_t i) const -> value_t
    {
        return get_coefficient_at(i, std::make_index_sequence<sizeof...(coefficients_t)>{});
    }

    // Polynomial arithmetic operations
    template <typename... other_coefficients_t>
    constexpr auto operator+(const polynomial<axis_v, other_coefficients_t...>& other) const
    {
        return add(*this, other);
    }

    template <typename... other_coefficients_t>
    constexpr auto operator-(const polynomial<axis_v, other_coefficients_t...>& other) const
    {
        return sub(*this, other);
    }

    template <typename... other_coefficients_t>
    constexpr auto operator*(const polynomial<axis_v, other_coefficients_t...>& other) const
    {
        return mul(*this, other);
    }

    template <size_t Rows, size_t Cols>
    constexpr auto load_simd(auto row_offset, auto col_offset) const -> simd::block<value_t, Rows, Cols, axis::col>
    {
        if constexpr (axis_v == axis::row)
        {
            // Polynomial varies along rows: evaluate using SIMD and then arrange appropriately
            // Compute polynomial values for all rows at once
            auto row_values = evaluate_impl_simd<Rows>(row_offset, std::index_sequence_for<coefficients_t...>{});

            // Create a simd::block where each row has the same value across all columns
            // We need to create a pattern where row_values[i] is repeated for all columns in row i
            simd::vector<value_t, Rows * Cols> result;

            // Fill in column-major order (since output is axis::col)
            for (size_t col = 0; col < Cols; ++col)
            {
                for (size_t row = 0; row < Rows; ++row)
                {
                    result[col * Rows + row] = row_values[row];
                }
            }

            return simd::block<value_t, Rows, Cols, axis::col>(result);
        }
        else
        {
            // Polynomial varies along columns (native case for axis::col output)
            // This is the most efficient path: values vary by column, broadcast along rows

            // Use SIMD evaluation to compute all column values at once
            auto col_values = evaluate_impl_simd<Cols>(col_offset, std::index_sequence_for<coefficients_t...>{});

            // Use simd::vector_filled to broadcast the column values across all rows
            // This creates a pattern where each column value is repeated Rows times
            auto broadcast_vec = simd::vector_filled<Rows * Cols, Cols, value_t>(col_values);

            return simd::block<value_t, Rows, Cols, axis::col>(broadcast_vec);
        }
    }

private:
    template <size_t... Is>
    constexpr auto get_coefficient_at(size_t i, std::index_sequence<Is...>) const -> value_t
    {
        value_t result = value_t{};
        ((Is == i ? result = std::get<Is>(coefficients) : value_t{}), ...);
        return result;
    }
};

// Deduction guides for polynomial
template <typename axis_t, typename... args_t>
polynomial(axis_t, args_t...) -> polynomial<axis_t::static_value, args_t...>;

template <typename axis_t, typename... args_t>
polynomial(axis_t, std::tuple<args_t...>) -> polynomial<axis_t::static_value, args_t...>;

template <typename T>
concept is_tuple = requires(T t) {
    { std::tuple_size_v<T> } -> std::convertible_to<std::size_t>;
};

template <typename T>
concept not_tuple = !is_tuple<T>;

template <typename T>
using polynomial_block = properties<props::polynomial<T>, props::alignment, props::rows, props::cols>;

template <typename poly_a_t, typename poly_b_t>
constexpr auto add(poly_a_t a, poly_b_t b)
{
    static_assert(poly_a_t::axis == poly_b_t::axis, "Polynomials must have the same axis type");

    if constexpr (poly_a_t::axis == axis::row)
    {
        return polynomial{ cv<axis::row>, add_tuples(a.coefficients, b.coefficients) };
    }
    else if constexpr (poly_a_t::axis == axis::col)
    {
        return polynomial{ cv<axis::row>, add_tuples(a.coefficients, b.coefficients) };
    }
}

template <typename poly_a_t, typename poly_b_t>
constexpr auto sub(poly_a_t a, poly_b_t b)
{
    static_assert(poly_a_t::axis == poly_b_t::axis, "Polynomials must have the same axis type");

    if constexpr (poly_a_t::axis == axis::row)
    {
        return polynomial{ cv<axis::row>, sub_tuples(a.coefficients, b.coefficients) };
    }

    if constexpr (poly_a_t::axis == axis::col)
    {
        return polynomial{ cv<axis::col>, sub_tuples(a.coefficients, b.coefficients) };
    }
}

template <typename poly_a_t, typename poly_b_t>
constexpr auto mul(poly_a_t a, poly_b_t b)
{
    static_assert(poly_a_t::axis == poly_b_t::axis, "Polynomials must have the same axis type");

    if constexpr (poly_a_t::axis == axis::row)
    {
        return polynomial{ cv<axis::row>, mul_tuples(a.coefficients, b.coefficients) };
    }

    if constexpr (poly_a_t::axis == axis::col)
    {
        return polynomial{ cv<axis::col>, mul_tuples(a.coefficients, b.coefficients) };
    }
}

} // namespace crv