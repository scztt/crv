#pragma once

#include <simd/vector.hpp>

#include <cassert>
#include <initializer_list>
#include <type_traits>
#include <utility>

// Platform-specific SIMD intrinsics
#ifdef __ARM_NEON
#include <arm_neon.h>
#elif defined(__x86_64__)
#include <immintrin.h>
#endif

namespace simd
{

namespace detail
{

// ==============================================================================
//                           BASIC VECTOR OPERATIONS
// ==============================================================================

template <typename T, size_t size>
auto make_vector(std::initializer_list<T> values)
{
    assert(size == values.size() && "Initializer list size must match vector size");
    return [&]<size_t... Is>(std::index_sequence<Is...>)
    {
        return vector<T, size>{ (*(values.begin() + Is))... };
    }(std::make_index_sequence<size>{});
};

template <typename T, size_t size>
constexpr auto steps_v = []<auto... Is>(std::integer_sequence<size_t, Is...>)
{
    return vector<T, size>{ (static_cast<T>(Is))... };
}(std::make_integer_sequence<size_t, size>{});

// ==============================================================================
//                           BROADCAST OPERATIONS
// ==============================================================================

// Optimized broadcast functions
template <size_t size, typename T>
    requires(std::is_arithmetic_v<std::remove_cvref_t<T>>)
constexpr inline auto vector_filled(T value) -> vector<T, size>
{
    using DecayedT = std::remove_cvref_t<T>;
#ifdef __ARM_NEON
    if constexpr (std::is_same_v<DecayedT, float>)
    {
        if constexpr (size == 4)
        {
            return vdupq_n_f32(value);
        }
        else if constexpr (size == 8)
        {
            auto low  = vdupq_n_f32(value);
            auto high = vdupq_n_f32(value);
            vector<float, 8> result;
            for (int i = 0; i < 4; ++i)
            {
                result[i]     = low[i];
                result[i + 4] = high[i];
            }
            return result;
        }
    }
#elif defined(__x86_64__)
    if constexpr (std::is_same_v<DecayedT, float>)
    {
        if constexpr (size == 4)
        {
            return _mm_set1_ps(value);
        }
        else if constexpr (size == 8)
        {
            return _mm256_set1_ps(value);
        }
    }
#endif
    // Fallback for other types/sizes
    using result_t = vector<DecayedT, size>;
    return [&]<std::size_t... I>(auto value, std::index_sequence<I...>)
    {
        return result_t{ ((void)I, value)... };
    }(value, std::make_index_sequence<size>{});
}

// Simple concatenation - let the compiler optimize this
template <size_t size, size_t smaller_size, typename T>
inline auto vector_filled(vector<T, smaller_size> value) -> vector<T, size>
{
    static_assert(size >= smaller_size, "Target size must be >= source size");

    if constexpr (size == smaller_size)
    {
        return value;
    }
    else if constexpr (size == smaller_size * 2)
    {
        vector<T, size> result;
        for (size_t i = 0; i < smaller_size; ++i)
        {
            result[i] = value[i];
        }
        for (size_t i = 0; i < smaller_size; ++i)
        {
            result[i + smaller_size] = value[i];
        }
        return result;
    }
    else
    {
        vector<T, size> result;
        for (size_t i = 0; i < size; ++i)
        {
            result[i] = value[i % smaller_size];
        }
        return result;
    }
};

// ==============================================================================
//                           TRANSPOSE OPERATIONS
// ==============================================================================

template <typename T, size_t rows, size_t cols>
inline vector<T, rows * cols> transpose(const vector<T, rows * cols>& input)
{
    vector<T, rows * cols> result;

    // Row-major to column-major - optimized pattern for compiler auto-vectorization
    if constexpr (rows == 4 && cols == 4 && std::is_same_v<T, float>)
    {
        const float* __restrict__ src = reinterpret_cast<const float*>(&input);
        float* __restrict__ dst       = reinterpret_cast<float*>(&result);

#pragma unroll
        for (size_t r = 0; r < 4; ++r)
        {
#pragma unroll
            for (size_t c = 0; c < 4; ++c)
            {
                dst[c * 4 + r] = src[r * 4 + c];
            }
        }
    }
    else
    {
        for (size_t r = 0; r < rows; ++r)
        {
            for (size_t c = 0; c < cols; ++c)
            {
                result[c * rows + r] = input[r * cols + c];
            }
        }
    }

    return result;
}

// ==============================================================================
//                           GATHER LOAD OPERATIONS
// ==============================================================================

template <size_t size, typename T, typename OffsetT>
auto gather_load(const T* base_ptr, const vector<OffsetT, size>& offsets)
{
    vector<T, size> result;

    __builtin_prefetch(base_ptr);

    const T* __restrict__ ptr      = base_ptr;
    const size_t* __restrict__ idx = reinterpret_cast<const size_t*>(&offsets);

    for (size_t i = 0; i < size; ++i)
    {
        result[i] = ptr[idx[i]];
    }

    return result;
}

// ==============================================================================
//                           FOR_EACH OPERATIONS
// ==============================================================================

template <size_t size, typename T, typename Func>
auto for_each(const vector<T, size>& input, Func function)
{
    return [&]<size_t... Is>(std::index_sequence<Is...>)
    {
        return vector<T, size>{ function(input[Is])... };
    }(std::make_index_sequence<size>());
}

// ==============================================================================
//                           UTILITY FUNCTIONS
// ==============================================================================

template <typename new_value_t, size_t size, typename T>
constexpr auto cast(const vector<T, size>& vec) -> vector<new_value_t, size>
{
    if constexpr (std::is_same_v<new_value_t, T>)
    {
        return vec;
    }
    else
    {
        return __builtin_convertvector(vec, vector<new_value_t, size>);
    }
}

template <typename T, size_t size>
auto maybe_broadcast(auto value)
{
    if constexpr (requires { value[0]; })
    {
        using vector_value_t = std::remove_cvref_t<decltype(value[0])>;
        if constexpr (std::is_same_v<vector_value_t, T>)
        {
            return value;
        }
        else
        {
            vector<T, size> result;
            for (size_t i = 0; i < size; ++i)
            {
                result[i] = static_cast<T>(value[i]);
            }
            return result;
        }
    }
    else
    {
        return vector_filled<size>(static_cast<T>(value));
    }
}

} // namespace detail

// ==============================================================================
//                           PUBLIC API
// ==============================================================================

template <typename T, size_t size>
constexpr auto steps_v = detail::steps_v<T, size>;

using detail::make_vector;

using detail::cast;
using detail::for_each;
using detail::gather_load;
using detail::maybe_broadcast;
using detail::transpose;
using detail::vector_filled;

} // namespace simd