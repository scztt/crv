#pragma once

#include <algorithm>
#include <array>
#include <cstddef>

namespace phs
{

enum class fd_step
{
    constant,
    linear,
    polynomial,
    composite
};

template <typename value_t, fd_step StepType>
struct finite_difference_step
{
    using value_type                = value_t;
    static constexpr auto step_type = StepType;
};

// Represents constant sequence: [c, c, c, ...]
template <typename value_t>
struct constant_step : finite_difference_step<value_t, fd_step::constant>
{
    value_t value; // The constant value
};

// Represents linear sequence: [start, start+step, start+2*step, ...]
template <typename value_t>
struct linear_step : finite_difference_step<value_t, fd_step::linear>
{
    value_t start; // Starting value
    value_t step; // Common difference
};

// Represents degree N polynomial sequence
// For degree N polynomial: a_N * n^N + a_(N-1) * n^(N-1) + ... + a_1 * n + a_0
template <typename value_t, size_t degree_v>
struct polynomial_step : finite_difference_step<value_t, fd_step::polynomial>
{
    static constexpr size_t degree = degree_v;
    std::array<value_t, degree_v + 1> coeffs; // coeffs[i] = coefficient of n^i

    // Constructor for easy initialization
    template <typename... args_t>
    constexpr polynomial_step(args_t&&... args)
        : coeffs{ std::forward<args_t>(args)... }
    {
    }
};

template <typename value_t, size_t lhs_degree, size_t rhs_degree>
constexpr auto add_polynomials(const polynomial_step<value_t, lhs_degree>& lhs, const polynomial_step<value_t, rhs_degree>& rhs)
{
    constexpr size_t result_degree = std::max(lhs_degree, rhs_degree);
    polynomial_step<value_t, result_degree> result{};

    // Add corresponding coefficients
    for (size_t i = 0; i <= std::min(lhs_degree, rhs_degree); ++i)
    {
        result.coeffs[i] = lhs.coeffs[i] + rhs.coeffs[i];
    }

    // Copy remaining coefficients from the higher degree polynomial
    if constexpr (lhs_degree > rhs_degree)
    {
        for (size_t i = rhs_degree + 1; i <= lhs_degree; ++i)
        {
            result.coeffs[i] = lhs.coeffs[i];
        }
    }
    else if constexpr (rhs_degree > lhs_degree)
    {
        for (size_t i = lhs_degree + 1; i <= rhs_degree; ++i)
        {
            result.coeffs[i] = rhs.coeffs[i];
        }
    }

    return result;
}

template <typename value_t, size_t lhs_degree, size_t rhs_degree>
constexpr auto multiply_polynomials(const polynomial_step<value_t, lhs_degree>& lhs, const polynomial_step<value_t, rhs_degree>& rhs)
{
    constexpr size_t result_degree = lhs_degree + rhs_degree;
    polynomial_step<value_t, result_degree> result{};

    // Multiply polynomials: (Σa_i*x^i) * (Σb_j*x^j) = Σ(Σa_i*b_j)*x^(i+j)
    for (size_t i = 0; i <= lhs_degree; ++i)
    {
        for (size_t j = 0; j <= rhs_degree; ++j)
        {
            result.coeffs[i + j] += lhs.coeffs[i] * rhs.coeffs[j];
        }
    }
    return result;
}

// Multiply_Fold_Rules implementation
template <typename lhs_t, typename rhs_t>
constexpr auto multiply_fold(lhs_t lhs, rhs_t rhs)
{
    static_assert(std::is_same_v<typename lhs_t::value_type, typename rhs_t::value_type>, "Steps must have the same value_type");
    static_assert(lhs_t::step_type <= rhs_t::step_type, "Steps should be sorted by priority before merging");

    using value_type = typename lhs_t::value_type;

    if constexpr (lhs_t::step_type == fd_step::constant)
    {
        if constexpr (rhs_t::step_type == fd_step::constant)
        {
            // Constant × Constant → Constant(a × b)
            return constant_step<value_type>{ lhs.value * rhs.value };
        }

        if constexpr (rhs_t::step_type == fd_step::linear)
        {
            // Constant × Linear → Linear(constant × start, constant × step)
            return linear_step<value_type>{
                lhs.value * rhs.start, // new start
                lhs.value * rhs.step // scaled step
            };
        }

        if constexpr (rhs_t::step_type == fd_step::polynomial)
        {
            // Constant × Polynomial<N> → Polynomial<N>(scaled coefficients)
            auto result = rhs; // Copy the polynomial
            for (auto& coeff : result.coeffs)
            {
                coeff *= lhs.value;
            }
            return result;
        }
    }

    if constexpr (lhs_t::step_type == fd_step::linear)
    {
        if constexpr (rhs_t::step_type == fd_step::linear)
        {
            // Linear × Linear → Polynomial<2> (degree 1 + 1 = 2)
            // (a₁n + b₁) × (a₂n + b₂) = a₁a₂n² + (a₁b₂ + a₂b₁)n + b₁b₂
            return polynomial_step<value_type, 2>{
                lhs.start * rhs.start, // constant term (b₁ × b₂)
                lhs.start * rhs.step + lhs.step * rhs.start, // linear term
                lhs.step * rhs.step // quadratic term (a₁ × a₂)
            };
        }

        if constexpr (rhs_t::step_type == fd_step::polynomial)
        {
            // Linear × Polynomial<N> → Polynomial<N+1>
            // Convert linear to polynomial first, then multiply
            polynomial_step<value_type, 1> a_poly{ lhs.start, lhs.step };
            return multiply_polynomials(a_poly, rhs);
        }
    }

    if constexpr (lhs_t::step_type == fd_step::polynomial)
    {
        if constexpr (rhs_t::step_type == fd_step::polynomial)
        {
            // Polynomial<M> × Polynomial<N> → Polynomial<M+N>
            return multiply_polynomials(lhs, rhs);
        }
    }
}

template <typename lhs_r, typename rhs_t>
constexpr auto add_fold(lhs_r lhs, rhs_t rhs)
{
    static_assert(std::is_same_v<typename lhs_r::value_type, typename rhs_t::value_type>, "Steps must have the same value_type");
    static_assert(lhs_r::step_type <= rhs_t::step_type, "Steps should be sorted by priority before merging");

    using value_t = typename lhs_r::value_type;

    if constexpr (lhs_r::step_type == fd_step::constant)
    {
        if constexpr (rhs_t::step_type == fd_step::constant)
        {
            // Constant + Constant → Constant(a + b)
            return constant_step<value_t>{ lhs.value + rhs.value };
        }

        if constexpr (rhs_t::step_type == fd_step::linear)
        {
            // Constant + Linear → Linear(constant + start, step)
            return linear_step<value_t>{
                lhs.value + rhs.start, // add constant to start
                rhs.step // step unchanged
            };
        }

        if constexpr (rhs_t::step_type == fd_step::polynomial)
        {
            // Constant + Polynomial<N> → Polynomial<N>(add to constant term)
            auto result = rhs; // Copy the polynomial
            result.coeffs[0] += lhs.value; // Add constant to constant term
            return result;
        }
    }

    if constexpr (lhs_r::step_type == fd_step::linear)
    {
        if constexpr (rhs_t::step_type == fd_step::linear)
        {
            // Linear + Linear → Linear(start₁ + start₂, step₁ + step₂)
            return linear_step<value_t>{
                lhs.start + rhs.start, // add starting values
                lhs.step + rhs.step // add steps
            };
        }

        if constexpr (rhs_t::step_type == fd_step::polynomial)
        {
            // Linear + Polynomial<N> → Polynomial<max(1,N)>
            // Convert linear to polynomial first, then add
            if constexpr (rhs_t::degree == 0)
            {
                // This shouldn't happen due to sorting, but handle it
                polynomial_step<value_t, 1> result{ lhs.start, lhs.step };
                result.coeffs[0] += rhs.coeffs[0];
                return result;
            }
            else
            {
                polynomial_step<value_t, 1> a_poly{ lhs.start, lhs.step };
                return add_polynomials(a_poly, rhs);
            }
        }
    }

    if constexpr (lhs_r::step_type == fd_step::polynomial)
    {
        if constexpr (rhs_t::step_type == fd_step::polynomial)
        {
            // Polynomial<M> + Polynomial<N> → Polynomial<max(M,N)>
            return add_polynomials(lhs, rhs);
        }
    }
}

} // namespace phs