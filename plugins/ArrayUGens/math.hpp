#pragma once

#include <compile_time_values.hpp>
#include <numerics.hpp>
#include <simd/block.hpp>
#include <simd/vector.hpp>

#include <algorithm>
#include <cmath>

namespace phs::math
{

namespace detail
{

constexpr auto min = [](auto a, auto b)
{
    return std::min(a, b);
};

} // namespace detail

constexpr auto min = apply_values<detail::min>;

auto max(auto a, auto b)
{
    using result_t = decltype(unwrap_value(a));
    return apply_values<[](auto a, auto b)
                        {
                            return std::max(static_cast<result_t>(a), static_cast<result_t>(b));
                        }>(a, b);
};

auto floor(auto v)
    requires(!is_vector_v<decltype(unwrap_value(v))>)
{
    return apply_values<[](auto v)
                        {
                            return std::floor(v);
                        }>(v);
};

auto floor(auto v)
    requires(is_vector_v<decltype(unwrap_value(v))>)
{
    return apply_values<[](auto v)
                        {
                            using result_t = decltype(std::floor(v[0]));
                            using vector_t = std::remove_cvref_t<decltype(v)>;

                            return [&]<size_t... Is>(std::index_sequence<Is...>)
                            {
                                return vector_t{ static_cast<result_t>(std::floor(v[Is]))... };
                            }(std::make_index_sequence<simd::vector_size_v<decltype(v)>>{});
                        }>(v);
};

auto round(auto v)
{
    return apply_values<[](auto v)
                        {
                            return static_cast<i64>(std::round(v));
                        }>(v);
};

template <typename Value, typename Min, typename Max>
constexpr auto clamp_impl(Value&& value, Min&& min_val, Max&& max_val)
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

    using value_t = std::remove_cvref_t<Value>;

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
}

auto clamp(auto value, auto min_value, auto max_value)
{
    return apply_values<[](auto value, auto min_value, auto max_value)
                        {
                            return clamp_impl(value, min_value, max_value);
                        }>(value, min_value, max_value);
};

auto linlin(auto in, auto in_min, auto in_max, auto out_min, auto out_max)
{
    return apply_values<[](auto in, auto in_min, auto in_max, auto out_min, auto out_max)
                        {
                            return out_min + ((in - in_min) * (out_max - out_min)) / (in_max - in_min);
                        }>(in, in_min, in_max, out_min, out_max);
};

} // namespace phs::math
