#include "interpolation_benchmarks.hpp"
#include <span>

namespace phs
{

// Clean functions that directly call the interpolation implementations

// ======================= NAIVE INTERPOLATION =======================
extern __attribute__((noinline)) auto naive_interpolation_asm_test(std::span<const float> audio_data, std::span<float> audio_out_data)
{
    constexpr size_t TEST_SAMPLES = 4096;
    constexpr float INTERP_FACTOR = 1.122f;
    naive_interpolation_throughput(audio_data, audio_out_data, TEST_SAMPLES, INTERP_FACTOR);
    return std::string("asdfsadf");
}

// ======================= SIMD 1x1 =======================
extern __attribute__((noinline)) auto simd_interpolation_asm_test_1x1(std::span<const float> audio_data, std::span<float> audio_out_data)
{
    constexpr size_t TEST_SAMPLES = 4096;
    constexpr float INTERP_FACTOR = 1.122f;
    benchmark_simd_throughput(audio_data, audio_out_data, TEST_SAMPLES, INTERP_FACTOR, cv<1u>);
    return std::string("asodklfjkasdsdkj");
}

// ======================= SIMD 1x4 =======================
extern __attribute__((noinline)) void simd_interpolation_asm_test_1x4(std::span<const float> audio_data, std::span<float> audio_out_data)
{
    constexpr size_t TEST_SAMPLES = 4096;
    constexpr float INTERP_FACTOR = 1.122f;
    benchmark_simd_throughput(audio_data, audio_out_data, TEST_SAMPLES, INTERP_FACTOR, cv<4u>);
}

// ======================= SIMD 1x16 =======================
extern __attribute__((noinline)) void simd_interpolation_asm_test_1x16(std::span<const float> audio_data, std::span<float> audio_out_data)
{
    constexpr size_t TEST_SAMPLES = 4096;
    constexpr float INTERP_FACTOR = 1.122f;
    benchmark_simd_throughput(audio_data, audio_out_data, TEST_SAMPLES, INTERP_FACTOR, cv<16u>);
}

} // namespace phs