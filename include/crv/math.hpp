#pragma once

#include <crv/compile_time_values.hpp>
#include <crv/numerics.hpp>
#include <crv/simd/block.hpp>
#include <crv/simd/vector.hpp>

#include <algorithm>
#include <cmath>

namespace crv::math
{

constexpr auto pi = cv<M_PI>;

namespace detail
{

constexpr auto min = [](auto a, auto b)
{
    return std::min(a, b);
};

constexpr auto max = [](auto a, auto b)
{
    return std::max(a, b);
};

constexpr auto floor_scalar = [](auto v)
{
    return std::floor(v);
};

constexpr auto floor_vector = [](auto v)
{
    using result_t = decltype(std::floor(v[0]));
    using vector_t = std::remove_cvref_t<decltype(v)>;

    return [&]<size_t... Is>(std::index_sequence<Is...>)
    {
        return vector_t{ static_cast<result_t>(std::floor(v[Is]))... };
    }(std::make_index_sequence<simd::vector_size_v<decltype(v)>>{});
};

constexpr auto round = [](auto v)
{
    return static_cast<i64>(std::round(v));
};

constexpr auto clamp = [](auto value, auto min_val, auto max_val)
{
    // Helper to broadcast scalar to vector if needed
    auto make_compatible = []<typename T, typename U>(U&& input)
    {
        using base_t  = std::remove_cvref_t<T>;
        using input_t = std::remove_cvref_t<U>;

        if constexpr (simd::is_block<base_t> && !simd::is_block<input_t>)
        {
            // Broadcast scalar to vector
            return base_t(input);
        }
        else
        {
            // Use as-is (vector-to-vector or scalar-to-scalar)
            return std::forward<U>(input);
        }
    };

    using value_t = std::remove_cvref_t<decltype(value)>;

    if constexpr (simd::is_block<value_t>)
    {
        // Vector clamp using SIMD min/max
        auto min_vec = make_compatible.template operator()<value_t>(min_val);
        auto max_vec = make_compatible.template operator()<value_t>(max_val);

        return value_t{ __builtin_elementwise_max(min_vec.raw(), __builtin_elementwise_min(value.raw(), max_vec.raw())) };
    }
    else
    {
        // Scalar clamp
        return std::clamp(value, min_val, max_val);
    }
};

constexpr auto fmodf = [](auto x, auto y)
{
    if constexpr (simd::is_block<decltype(x)>)
    {
        return simd::for_each(
            x,
            [y](auto elem)
            {
                if constexpr (std::is_same_v<decltype(elem), float>)
                    return std::fmodf(elem, y);
                else
                    return std::fmod(elem, y);
            });
    }
    else
    {
        if constexpr (std::is_same_v<decltype(x), float>)
            return std::fmodf(x, y);
        else
            return std::fmod(x, y);
    }
};

constexpr auto abs = [](auto x)
{
    if constexpr (simd::is_block<decltype(x)>)
    {
        return simd::for_each(
            x,
            [](auto elem)
            {
                return std::abs(elem);
            });
    }
    else
    {
        return std::abs(x);
    }
};
constexpr auto sin_pure = [](auto x)
{
    return std::sin(x);
};

constexpr auto sin_poly(auto x)
{
    auto x2 = x * x;
    return x * (1.0 - x2 * (1.0 / 6.0 - x2 * (1.0 / 120.0 - x2 * (1.0 / 5040.0))));
};

// Block-aware fast sin approximation. Uses block-native arithmetic
// (block +, *, abs, floor via __builtin) so range reduction stays in
// SIMD registers -- no fmod PLT call, no register clobber, no spills.
//
// Mirrors cos_fast's structure; the only difference is no +π/2 shift.
constexpr auto sin_fast(auto x)
{
    constexpr auto pi_f    = static_cast<float>(pi);
    constexpr auto two_pi  = 2.0f * pi_f;
    constexpr auto inv_2pi = 1.0f / two_pi;

    // Range reduction to [-π, π] via floor (no fmod library call)
    using x_t = std::remove_cvref_t<decltype(x)>;
    if constexpr (simd::is_block<x_t>)
    {
        auto raw = ((x + pi_f) * inv_2pi).raw();
        auto n   = x_t{ __builtin_elementwise_floor(raw) };
        x        = x - n * two_pi;
    }
    else
    {
        auto n = std::floor((x + pi_f) * inv_2pi);
        x      = x - n * two_pi;
    }

    // Parabola approximation of sin(x) on [-π, π]
    constexpr auto B = 4.0 / pi;
    constexpr auto C = -4.0 / (pi * pi);
    constexpr auto P = 0.225;

    if constexpr (simd::is_block<x_t>)
    {
        auto abs_x = x_t{ __builtin_elementwise_abs(x.raw()) };
        auto y     = B * x + C * x * abs_x;
        auto abs_y = x_t{ __builtin_elementwise_abs(y.raw()) };
        return P * (y * abs_y - y) + y;
    }
    else
    {
        auto y = B * x + C * x * std::fabs(x);
        return P * (y * std::fabs(y) - y) + y;
    }
}

constexpr auto cos_pure = [](auto x)
{
    return std::cos(x);
};

constexpr auto cos_poly(auto x)
{
    auto x2 = x * x;
    return 1.0 - x2 * (0.5 - x2 * (1.0 / 24.0 - x2 * (1.0 / 720.0)));
};

// Block-aware fast cos approximation. Uses block-native arithmetic
// (block +, *, abs, floor via __builtin) so it can be called directly
// on a simd::block without per-element dispatch.
constexpr auto cos_fast(auto x)
{
    constexpr auto pi_f    = static_cast<float>(pi);
    constexpr auto two_pi  = 2.0f * pi_f;
    constexpr auto inv_2pi = 1.0f / two_pi;

    // cos(x) = sin(x + π/2)
    auto xp = x + pi_f * 0.5f;

    // Range reduction to [-π, π] via floor (no fmod library call)
    using x_t = std::remove_cvref_t<decltype(x)>;
    if constexpr (simd::is_block<x_t>)
    {
        auto raw = ((xp + pi_f) * inv_2pi).raw();
        auto n   = x_t{ __builtin_elementwise_floor(raw) };
        xp       = xp - n * two_pi;
    }
    else
    {
        auto n = std::floor((xp + pi_f) * inv_2pi);
        xp     = xp - n * two_pi;
    }

    // Parabola approximation of sin(xp) on [-π, π]
    constexpr auto B = 4.0f / pi_f;
    constexpr auto C = -4.0f / (pi_f * pi_f);
    constexpr auto P = 0.225f;

    if constexpr (simd::is_block<x_t>)
    {
        auto abs_xp = x_t{ __builtin_elementwise_abs(xp.raw()) };
        auto y      = B * xp + C * xp * abs_xp;
        auto abs_y  = x_t{ __builtin_elementwise_abs(y.raw()) };
        return P * (y * abs_y - y) + y;
    }
    else
    {
        auto y = B * xp + C * xp * std::fabs(xp);
        return P * (y * std::fabs(y) - y) + y;
    }
}

} // namespace detail

constexpr auto min   = apply_values<detail::min>;
constexpr auto max   = apply_values<detail::max>;
constexpr auto round = apply_values<detail::round>;
constexpr auto clamp = apply_values<detail::clamp>;
constexpr auto fmodf = apply_values<detail::fmodf>;
constexpr auto abs   = apply_values<detail::abs>;

constexpr auto floor(auto v)
    requires(!is_vector_v<decltype(unwrap_value(v))>)
{
    return apply_values<detail::floor_scalar>(v);
};

constexpr auto floor(is_vector_v auto v)
{
    return apply_values<detail::floor_vector>(v);
};

constexpr auto linlin(auto in, auto in_min, auto in_max, auto out_min, auto out_max)
{
    return out_min + ((in - in_min) * (out_max - out_min)) / (in_max - in_min);
};

enum sin_algo
{
    pure,
    poly,
    fast
};

template <sin_algo algo = pure>
constexpr auto sin(auto x)
{
    if constexpr (algo == pure)
    {
        return apply_values<detail::sin_pure>(x);
    }
    else if constexpr (algo == poly)
    {
        return detail::sin_poly(x);
    }
    else if constexpr (algo == fast)
    {
        return detail::sin_fast(x);
    }
    else
    {
        return apply_values<detail::sin_pure>(x);
    }
}

template <sin_algo algo = pure>
constexpr auto cos(auto x)
{
    if constexpr (algo == pure)
    {
        return apply_values<detail::cos_pure>(x);
    }
    else if constexpr (algo == poly)
    {
        return detail::cos_poly(x);
    }
    else if constexpr (algo == fast)
    {
        return detail::cos_fast(x);
    }
    else
    {
        return apply_values<detail::cos_pure>(x);
    }
}

} // namespace crv::math
