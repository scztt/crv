#include <interpolation_benchmarks.hpp>

#include <span>

namespace crv
{

using interpolation::interp_mode;

// ═══════════════════════════════════════════════════════════════════════════════
// Generalized interpolation asm tests
// ═══════════════════════════════════════════════════════════════════════════════

// ======================= GEN CUBIC 1D 1x1 =======================
extern __attribute__((noinline)) void gen_cubic_1d_asm_test_1x1(std::span<const float> audio_data, std::span<float> audio_out_data)
{
    constexpr size_t TEST_SAMPLES = 4096;
    constexpr float INTERP_FACTOR = 1.122f;
    auto graph                    = create_interp_cubic_1d<float, 1>();
    simd_interpolation_throughput_impl(audio_data, audio_out_data, TEST_SAMPLES, INTERP_FACTOR, cv<1u>, cv<1u>, graph);
}

// ======================= GEN CUBIC 1D 1x2 =======================
extern __attribute__((noinline)) void gen_cubic_1d_asm_test_1x2(std::span<const float> audio_data, std::span<float> audio_out_data)
{
    constexpr size_t TEST_SAMPLES = 4096;
    constexpr float INTERP_FACTOR = 1.122f;
    auto graph                    = create_interp_cubic_1d<float, 2>();
    simd_interpolation_throughput_impl(audio_data, audio_out_data, TEST_SAMPLES, INTERP_FACTOR, cv<1u>, cv<2u>, graph);
}

// ======================= GEN CUBIC 1D 1x4 =======================
extern __attribute__((noinline)) void gen_cubic_1d_asm_test_1x4(std::span<const float> audio_data, std::span<float> audio_out_data)
{
    constexpr size_t TEST_SAMPLES = 4096;
    constexpr float INTERP_FACTOR = 1.122f;
    auto graph                    = create_interp_cubic_1d<float, 4>();
    simd_interpolation_throughput_impl(audio_data, audio_out_data, TEST_SAMPLES, INTERP_FACTOR, cv<1u>, cv<4u>, graph);
}

// ======================= GEN BICUBIC 1x4 =======================
extern __attribute__((noinline)) void gen_bicubic_asm_test_1x4(std::span<const float> audio_data, std::span<float> audio_out_data)
{
    constexpr size_t TEST_SAMPLES = 4096;
    constexpr float INTERP_FACTOR = 1.122f;
    auto graph                    = create_interp_bicubic<float, 4>();
    simd_interpolation_throughput_impl(audio_data, audio_out_data, TEST_SAMPLES, INTERP_FACTOR, cv<1u>, cv<4u>, graph);
}

// ======================= GEN CUBIC+LINEAR 1x4 =======================
extern __attribute__((noinline)) void gen_cubic_linear_asm_test_1x4(std::span<const float> audio_data, std::span<float> audio_out_data)
{
    constexpr size_t TEST_SAMPLES = 4096;
    constexpr float INTERP_FACTOR = 1.122f;
    auto graph                    = create_interp_cubic_linear<float, 4>();
    simd_interpolation_throughput_impl(audio_data, audio_out_data, TEST_SAMPLES, INTERP_FACTOR, cv<1u>, cv<4u>, graph);
}

// ======================= GEN BILINEAR 1x4 =======================
extern __attribute__((noinline)) void gen_bilinear_asm_test_1x4(std::span<const float> audio_data, std::span<float> audio_out_data)
{
    constexpr size_t TEST_SAMPLES = 4096;
    constexpr float INTERP_FACTOR = 1.122f;
    auto graph                    = create_interp_bilinear<float, 4>();
    simd_interpolation_throughput_impl(audio_data, audio_out_data, TEST_SAMPLES, INTERP_FACTOR, cv<1u>, cv<4u>, graph);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Naive scalar asm tests (for reference)
// ═══════════════════════════════════════════════════════════════════════════════

extern __attribute__((noinline)) auto naive_interpolation_asm_test(std::span<const float> audio_data, std::span<float> audio_out_data)
{
    constexpr size_t TEST_SAMPLES = 4096;
    constexpr float INTERP_FACTOR = 1.122f;
    naive_interpolation_throughput(audio_data, audio_out_data, TEST_SAMPLES, INTERP_FACTOR);
    return std::string("asdfsadf");
}

extern __attribute__((noinline)) void naive_cubic_1d_asm_test(std::span<const float> audio_data, std::span<float> audio_out_data)
{
    constexpr size_t TEST_SAMPLES = 4096;
    constexpr float INTERP_FACTOR = 1.122f;
    naive_cubic_1d_interpolation_throughput(audio_data, audio_out_data, TEST_SAMPLES, INTERP_FACTOR);
}

extern __attribute__((noinline)) void naive_bicubic_asm_test(std::span<const float> audio_data, std::span<float> audio_out_data)
{
    constexpr size_t TEST_SAMPLES = 4096;
    constexpr float INTERP_FACTOR = 1.122f;
    naive_bicubic_interpolation_throughput(audio_data, audio_out_data, TEST_SAMPLES, INTERP_FACTOR);
}

extern __attribute__((noinline)) void naive_cubic_linear_asm_test(std::span<const float> audio_data, std::span<float> audio_out_data)
{
    constexpr size_t TEST_SAMPLES = 4096;
    constexpr float INTERP_FACTOR = 1.122f;
    naive_cubic_linear_interpolation_throughput(audio_data, audio_out_data, TEST_SAMPLES, INTERP_FACTOR);
}

} // namespace crv
