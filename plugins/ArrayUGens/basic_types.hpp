#pragma once

#include <cstddef>
#include <cstdint>

#include <utility>

// ==============================================================================
//                           BASIC SIMD TYPES
// ==============================================================================

using f32 = float;
using f64 = double;
using i16 = int16_t;

using i8  = int8_t;
using i16 = int16_t;
using i32 = int32_t;
using i64 = int64_t;

using u8  = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;

// GCC vector extension for SIMD operations
template <typename T, size_t size>
using simd_vector = T __attribute__((__vector_size__(sizeof(T) * size)));

// Platform-specific SIMD intrinsics for broadcasts
#ifdef __ARM_NEON
#include <arm_neon.h>
#elif defined(__x86_64__)
#include <immintrin.h>
#endif

// Optimized broadcast functions
template <size_t size, typename T>
    requires(std::is_arithmetic_v<T>)
inline auto simd_vector_filled(T value) -> simd_vector<T, size>
{
#ifdef __ARM_NEON
    if constexpr (std::is_same_v<T, float>)
    {
        if constexpr (size == 4)
        {
            return vdupq_n_f32(value);
        }
        else if constexpr (size == 8)
        {
            auto low  = vdupq_n_f32(value);
            auto high = vdupq_n_f32(value);
            simd_vector<float, 8> result;
            for (int i = 0; i < 4; ++i)
            {
                result[i]     = low[i];
                result[i + 4] = high[i];
            }
            return result;
        }
    }
#elif defined(__x86_64__)
    if constexpr (std::is_same_v<T, float>)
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
    using result_t = simd_vector<T, size>;
    return [&]<std::size_t... I>(auto value, std::index_sequence<I...>) { return result_t{ ((void)I, value)... }; }(value, std::make_index_sequence<size>{});
}

// Simple concatenation - let the compiler optimize this
template <size_t size, size_t smaller_size, typename T>
inline auto simd_vector_filled(simd_vector<T, smaller_size> value) -> simd_vector<T, size>
{
    static_assert(size >= smaller_size, "Target size must be >= source size");

    if constexpr (size == smaller_size)
    {
        // Same size, just return the input
        return value;
    }
    else if constexpr (size == smaller_size * 2)
    {
        // Common case: double the size by concatenating with itself
        simd_vector<T, size> result;
        // First half
        for (size_t i = 0; i < smaller_size; ++i)
        {
            result[i] = value[i];
        }
        // Second half (repeat pattern)
        for (size_t i = 0; i < smaller_size; ++i)
        {
            result[i + smaller_size] = value[i];
        }
        return result;
    }
    else
    {
        // General case: repeat the pattern as many times as needed
        simd_vector<T, size> result;
        for (size_t i = 0; i < size; ++i)
        {
            result[i] = value[i % smaller_size];
        }
        return result;
    }
};

// Test functions for compilation (removed constexpr due to intrinsics)
// These will be optimized at runtime instead of compile-time