#include "graph_processing.hpp"
#include <array>
#include <cstdint>
#include <numeric>

// ==============================================================================
//               ALIGNMENT THEORY DEMONSTRATION
// ==============================================================================
// Theory: Best codegen when alignment is compile-time constant
// - cv<0> = 16-byte aligned pointer (optimal SIMD loads)
// - cv<4> = 4-byte aligned (1 float offset from 16-byte boundary)
// - cv<8> = 8-byte aligned (2 float offset from 16-byte boundary)
// - cv<12> = 12-byte aligned (3 float offset from 16-byte boundary)
// ==============================================================================

// CASE 1: Perfect alignment - should generate single ldr q0, [x0]
extern "C" __attribute__((noinline)) simd_block<float, 1, 4, Axis::Col> test_perfect_aligned(const float* ptr)
{
    ASM_MARKER("test_perfect_aligned");
    auto block = block_memory<float>::make(ptr, cv<0>, cv<4>, cv<4>, cv<4>, cv<1>);
    return block.load_simd<1, 4>(cv<0>, cv<0>);
}

// CASE 2: Known unaligned by 4 bytes - should generate efficient unaligned load
extern "C" __attribute__((noinline)) simd_block<float, 1, 4, Axis::Col> test_unaligned_by_4(const float* ptr)
{
    ASM_MARKER("test_unaligned_by_4");
    auto block = block_memory<float>::make(ptr, cv<4>, cv<4>, cv<4>, cv<4>, cv<1>);
    return block.load_simd<1, 4>(cv<0>, cv<0>);
}

// CASE 3: Known unaligned by 8 bytes - still compile-time known
extern "C" __attribute__((noinline)) simd_block<float, 1, 4, Axis::Col> test_unaligned_by_8(const float* ptr)
{
    ASM_MARKER("test_unaligned_by_8");
    auto block = block_memory<float>::make(ptr, cv<8>, cv<4>, cv<4>, cv<4>, cv<1>);
    return block.load_simd<1, 4>(cv<0>, cv<0>);
}

// CASE 4: Aligned pointer + compile-time offset that breaks alignment
extern "C" __attribute__((noinline)) simd_block<float, 1, 4, Axis::Col> test_aligned_ptr_ct_offset(const float* ptr)
{
    ASM_MARKER("test_aligned_ptr_ct_offset");
    auto block = block_memory<float>::make(ptr, cv<0>, cv<4>, cv<4>, cv<4>, cv<1>);
    return block.load_simd<1, 4>(cv<0>, cv<1>); // CT offset breaks alignment
}

// CASE 5: Strided load with perfect alignment
extern "C" __attribute__((noinline)) simd_block<float, 1, 4, Axis::Col> test_strided_aligned(const float* ptr)
{
    ASM_MARKER("test_strided_aligned");
    auto block = block_memory<float>::make(ptr, cv<0>, cv<4>, cv<4>, cv<4>, cv<2>);
    return block.load_simd<1, 4>(cv<0>, cv<0>);
}

// CASE 6: Row broadcast (stride=0) - should generate dup v0.4s, w8
extern "C" __attribute__((noinline)) simd_block<float, 4, 1, Axis::Col> test_row_broadcast_4x1(const float* ptr)
{
    ASM_MARKER("test_row_broadcast");
    auto block = block_memory<float>::make(ptr, cv<0>, cv<4>, cv<4>, cv<0>, cv<1>);
    return block.load_simd<4, 1>(cv<0>, cv<0>);
}

// CASE 7: Column broadcast (stride=0) - broadcast down a column
extern "C" __attribute__((noinline)) simd_block<float, 1, 4, Axis::Col> test_col_broadcast_1X4(const float* ptr)
{
    ASM_MARKER("test_col_broadcast");
    auto block = block_memory<float>::make(ptr, cv<0>, cv<4>, cv<4>, cv<4>, cv<0>);
    return block.load_simd<1, 4>(cv<0>, cv<0>);
}

// CASE 7: Column broadcast (stride=0) - broadcast down a column
extern "C" __attribute__((noinline)) simd_block<float, 2, 2, Axis::Col> test_row_broadcast_2X2(const float* ptr)
{
    ASM_MARKER("test_col_broadcast");
    auto block = block_memory<float>::make(ptr, cv<0>, cv<4>, cv<4>, cv<0>, cv<1>);
    return block.load_simd<2, 2>(cv<0>, cv<0>);
}

extern "C" __attribute__((noinline)) simd_block<float, 2, 2, Axis::Col> test_col_broadcast_2X2(const float* ptr)
{
    ASM_MARKER("test_col_broadcast");
    auto block = block_memory<float>::make(ptr, cv<0>, cv<4>, cv<4>, cv<4>, cv<0>);
    return block.load_simd<2, 2>(cv<0>, cv<0>);
}

// CASE 8: Full column load (large stride) - should use individual loads or gather
extern "C" __attribute__((noinline)) simd_block<float, 4, 1, Axis::Col> test_column_load(const float* ptr)
{
    ASM_MARKER("test_column_load");
    auto block = block_memory<float>::make(ptr, cv<0>, cv<4>, cv<4>, cv<4>, cv<1>);
    return block.load_simd<4, 1>(cv<0>, cv<0>);
}

// CASE 9: 2x2 block broadcast - broadcast single element to 2x2 block
extern "C" __attribute__((noinline)) simd_block<float, 2, 2, Axis::Col> test_2x2_broadcast(const float* ptr)
{
    ASM_MARKER("test_2x2_broadcast");
    auto block = block_memory<float>::make(ptr, cv<0>, cv<4>, cv<4>, cv<0>, cv<0>);
    return block.load_simd<2, 2>(cv<0>, cv<0>);
}

// ==============================================================================
//               COMPARISON: RUNTIME ALIGNMENT CHECKS
// ==============================================================================
// These should generate worse code with runtime alignment checks

// CASE 7: Runtime alignment - forces runtime checks
extern "C" __attribute__((noinline)) simd_block<float, 1, 4, Axis::Col> test_runtime_alignment(const float* ptr, size_t alignment)
{
    ASM_MARKER("test_runtime_alignment");
    auto block = block_memory<float>::make(ptr, alignment, cv<4>, cv<4>, cv<4>, cv<1>);
    return block.load_simd<1, 4>(cv<0>, cv<0>);
}

// CASE 8: Runtime offset - forces runtime address calculation
extern "C" __attribute__((noinline)) simd_block<float, 1, 4, Axis::Col> test_runtime_offset(const float* ptr, size_t offset)
{
    ASM_MARKER("test_runtime_offset");
    auto block = block_memory<float>::make(ptr, cv<0>, cv<4>, cv<4>, cv<4>, cv<1>);
    return block.load_simd<1, 4>(cv<0>, offset);
}

// ==============================================================================
//               LARGER VECTORS - TEST SCALING
// ==============================================================================

// 8-element aligned load
extern "C" __attribute__((noinline)) simd_block<float, 1, 8, Axis::Col> test_8_element_aligned(const float* ptr)
{
    ASM_MARKER("test_8_element_aligned");
    auto block = block_memory<float>::make(ptr, cv<0>, cv<4>, cv<8>, cv<8>, cv<1>);
    return block.load_simd<1, 8>(cv<0>, cv<0>);
}

// 8-element unaligned by 4 bytes
extern "C" __attribute__((noinline)) simd_block<float, 1, 8, Axis::Col> test_8_element_unaligned(const float* ptr)
{
    ASM_MARKER("test_8_element_unaligned");
    auto block = block_memory<float>::make(ptr, cv<4>, cv<4>, cv<8>, cv<8>, cv<1>);
    return block.load_simd<1, 8>(cv<0>, cv<0>);
}

// ==============================================================================
//               TEST HARNESS
// ==============================================================================

int main(int argc, char**)
{
    alignas(16) std::array<float, 64> test_data;
    std::iota(test_data.begin(), test_data.end(), (float)argc);

    auto result = test_2x2_broadcast(test_data.data());
    return static_cast<int>(result(0, 0) + result(0, 1) + result(1, 0) + result(1, 1));
}