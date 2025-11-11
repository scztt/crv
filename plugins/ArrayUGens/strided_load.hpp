#pragma once

#include <basic_types.hpp>
#include <simd/vector.hpp>

// Platform-specific SIMD intrinsics
#ifdef __ARM_NEON
#include <arm_neon.h>
#elif defined(__x86_64__)
#include <immintrin.h>
#endif

// ==============================================================================
//               OPTIMIZED STRIDED LOAD FUNCTIONS
// ==============================================================================
// Cross-platform strided load implementations using platform-specific intrinsics
// - ARM NEON: Uses vld2q_f32, vld3q_f32, vld4q_f32 for interleaved loads
// - Intel AVX2+: Uses gather instructions for optimal performance
// - Fallback: Manual element loads for older hardware
// ==============================================================================

namespace phs
{

template <std::size_t Count>
simd::vector<float, Count> strided_load_2(const float* ptr)
{
#ifdef __ARM_NEON
    if constexpr (Count == 4)
    {
        float32x4x2_t interleaved = vld2q_f32(ptr);
        return *reinterpret_cast<const simd::vector<float, 4>*>(&interleaved.val[0]); // Return every 2nd element
    }
    else if constexpr (Count == 8)
    {
        float32x4x2_t low  = vld2q_f32(ptr);
        float32x4x2_t high = vld2q_f32(ptr + 8);
        simd::vector<float, 8> result;
        // Combine the stride=2 elements
        for (int i = 0; i < 4; ++i)
        {
            result[i]     = low.val[0][i];
            result[i + 4] = high.val[0][i];
        }
        return result;
    }
#elif defined(__x86_64__)
    if constexpr (Count == 4)
    {
// Intel: Use gather (AVX2+) or manual load
#ifdef __AVX2__
        __m128i indices = _mm_set_epi32(6 * 4, 4 * 4, 2 * 4, 0 * 4);
        return _mm_i32gather_ps(ptr, indices, 1);
#else
        return simd::vector<float, 4>{ ptr[0], ptr[2], ptr[4], ptr[6] };
#endif
    }
    else if constexpr (Count == 8)
    {
#ifdef __AVX2__
        __m256i indices = _mm256_set_epi32(14 * 4, 12 * 4, 10 * 4, 8 * 4, 6 * 4, 4 * 4, 2 * 4, 0 * 4);
        return _mm256_i32gather_ps(ptr, indices, 1);
#else
        return simd::vector<float, 8>{ ptr[0], ptr[2], ptr[4], ptr[6], ptr[8], ptr[10], ptr[12], ptr[14] };
#endif
    }
#endif
    // Fallback for other platforms/sizes
    simd::vector<float, Count> result;
    for (size_t i = 0; i < Count; ++i)
    {
        result[i] = ptr[i * 2];
    }
    return result;
}

template <size_t Count>
simd::vector<float, Count> strided_load_3(const float* ptr)
{
#ifdef __ARM_NEON
    if constexpr (Count == 4)
    {
        float32x4x3_t interleaved = vld3q_f32(ptr);
        return *reinterpret_cast<const simd::vector<float, 4>*>(&interleaved.val[0]); // Return every 3rd element
    }
#elif defined(__x86_64__)
    if constexpr (Count == 4)
    {
#ifdef __AVX2__
        __m128i indices = _mm_set_epi32(9 * 4, 6 * 4, 3 * 4, 0 * 4);
        return _mm_i32gather_ps(ptr, indices, 1);
#else
        return simd::vector<float, 4>{ ptr[0], ptr[3], ptr[6], ptr[9] };
#endif
    }
#endif
    // Fallback
    simd::vector<float, Count> result;
    for (size_t i = 0; i < Count; ++i)
    {
        result[i] = ptr[i * 3];
    }
    return result;
}

template <size_t Count>
simd::vector<float, Count> strided_load_4(const float* ptr)
{
#ifdef __ARM_NEON
    if constexpr (Count == 4)
    {
        float32x4x4_t interleaved = vld4q_f32(ptr);
        return *reinterpret_cast<const simd::vector<float, 4>*>(&interleaved.val[0]); // Return every 4th element
    }
#elif defined(__x86_64__)
    if constexpr (Count == 4)
    {
#ifdef __AVX2__
        __m128i indices = _mm_set_epi32(12 * 4, 8 * 4, 4 * 4, 0 * 4);
        return _mm_i32gather_ps(ptr, indices, 1);
#else
        return simd::vector<float, 4>{ ptr[0], ptr[4], ptr[8], ptr[12] };
#endif
    }
#endif
    // Fallback
    simd::vector<float, Count> result;
    for (size_t i = 0; i < Count; ++i)
    {
        result[i] = ptr[i * 4];
    }
    return result;
}

} // namespace phs