#include <interpolation_benchmarks.hpp>
#include <span>

namespace phs
{

// Clean functions that directly call the interpolation implementations
// Graph creation is done OUTSIDE the throughput loop so it doesn't appear in asm

// ======================= NAIVE INTERPOLATION =======================
extern __attribute__((noinline)) auto naive_interpolation_asm_test(std::span<const float> audio_data, std::span<float> audio_out_data)
{
    constexpr size_t TEST_SAMPLES = 4096;
    constexpr float INTERP_FACTOR = 1.122f;
    naive_interpolation_throughput(audio_data, audio_out_data, TEST_SAMPLES, INTERP_FACTOR);
    return std::string("asdfsadf");
}

// ======================= LINEAR SIMD 1x1 =======================
extern __attribute__((noinline)) auto simd_interpolation_asm_test_1x1(std::span<const float> audio_data, std::span<float> audio_out_data)
{
    constexpr size_t TEST_SAMPLES = 4096;
    constexpr float INTERP_FACTOR = 1.122f;
    auto graph = create_linear_interpolation_graph<float, 1>();
    simd_interpolation_throughput_impl(audio_data, audio_out_data, TEST_SAMPLES, INTERP_FACTOR, cv<1u>, cv<1u>, graph);
    return std::string("asodklfjkasdsdkj");
}

// ======================= LINEAR SIMD 1x4 =======================
extern __attribute__((noinline)) void simd_interpolation_asm_test_1x4(std::span<const float> audio_data, std::span<float> audio_out_data)
{
    constexpr size_t TEST_SAMPLES = 4096;
    constexpr float INTERP_FACTOR = 1.122f;
    auto graph = create_linear_interpolation_graph<float, 4>();
    simd_interpolation_throughput_impl(audio_data, audio_out_data, TEST_SAMPLES, INTERP_FACTOR, cv<1u>, cv<4u>, graph);
}

// ======================= LINEAR SIMD 1x16 =======================
extern __attribute__((noinline)) void simd_interpolation_asm_test_1x16(std::span<const float> audio_data, std::span<float> audio_out_data)
{
    constexpr size_t TEST_SAMPLES = 4096;
    constexpr float INTERP_FACTOR = 1.122f;
    auto graph = create_linear_interpolation_graph<float, 16>();
    simd_interpolation_throughput_impl(audio_data, audio_out_data, TEST_SAMPLES, INTERP_FACTOR, cv<1u>, cv<16u>, graph);
}

// ======================= CUBIC SIMD 1x4 =======================
extern __attribute__((noinline)) void simd_cubic_interpolation_asm_test_1x4(std::span<const float> audio_data, std::span<float> audio_out_data)
{
    constexpr size_t TEST_SAMPLES = 4096;
    constexpr float INTERP_FACTOR = 1.122f;
    auto graph = create_cubic_interpolation_graph<float, 4>();
    simd_interpolation_throughput_impl(audio_data, audio_out_data, TEST_SAMPLES, INTERP_FACTOR, cv<1u>, cv<4u>, graph);
}

// ======================= CUBIC SIMD 1x16 =======================
extern __attribute__((noinline)) void simd_cubic_interpolation_asm_test_1x16(std::span<const float> audio_data, std::span<float> audio_out_data)
{
    constexpr size_t TEST_SAMPLES = 4096;
    constexpr float INTERP_FACTOR = 1.122f;
    auto graph = create_cubic_interpolation_graph<float, 16>();
    simd_interpolation_throughput_impl(audio_data, audio_out_data, TEST_SAMPLES, INTERP_FACTOR, cv<1u>, cv<16u>, graph);
}

} // namespace phs
