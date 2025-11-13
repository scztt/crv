// ============================================================================
// Example 5: SIMD vectorization
// ============================================================================
//
// The library expresses vectorized operations on `simd::block<T, R, C, axis>`:
// an R-by-C matrix backed by a GCC/clang vector type. Most arithmetic ops are
// defined directly on `block`, so the same code that adds two scalars adds two
// blocks element-wise.
//
// The axis describes the storage orientation:
//   - axis::col -- columns are contiguous (time-vectorized: a block holds
//                   1 voice across many samples, or multiple voices each
//                   spread across samples)
//   - axis::row -- rows are contiguous (voice-vectorized: a block holds many
//                   voices at one sample point)
//
// Switching the same DSP graph between "time-vectorized" and "voice-vectorized"
// is largely a matter of picking the block dimensions and axis.
//
// `block_memory<T>` is a `properties<>` bundle that describes an external
// buffer: pointer, alignment, rows, cols, row_stride, col_stride. All those
// fields can be either cv or rv, which means a fully-cv block_memory has
// **zero runtime storage** for its metadata. Critically, alignment as a cv
// gives you compile-time-checkable alignment correctness through the type.
// ============================================================================

#include <basic_types.hpp>
#include <compile_time_values.hpp>
#include <graph/memory.hpp>
#include <simd/all.hpp>

#include <cstdio>

using namespace phs;

namespace example_05
{

// Helpers for printf-ing blocks
template <typename T, size_t R, size_t C, axis A>
static void print_block(const char* label, const simd::block<T, R, C, A>& b)
{
    std::printf("  %s (%zux%zu, axis::%s):\n", label, R, C, A == axis::col ? "col" : "row");
    for (size_t r = 0; r < R; ++r)
    {
        std::printf("    [");
        for (size_t c = 0; c < C; ++c)
        {
            std::printf("%6.2f%s", (double) b(r, c), c + 1 == C ? "" : ", ");
        }
        std::printf("]\n");
    }
}

void run()
{
    std::printf("=== Example 5: SIMD vectorization ===\n\n");

    // ------------------------------------------------------------------------
    // 1.  Construct a block. Arithmetic ops are defined element-wise.
    // ------------------------------------------------------------------------
    simd::block<float, 2, 4, axis::col> a{
        { 1.0f, 2.0f, 3.0f, 4.0f },
        { 5.0f, 6.0f, 7.0f, 8.0f },
    };
    simd::block<float, 2, 4, axis::col> b{
        { 10.0f, 20.0f, 30.0f, 40.0f },
        { 50.0f, 60.0f, 70.0f, 80.0f },
    };

    auto sum  = a + b;
    auto prod = a * b;

    print_block("a", a);
    print_block("b", b);
    print_block("a + b", sum);
    print_block("a * b", prod);

    // ------------------------------------------------------------------------
    // 2.  Fill constructor: every element gets the same value.
    // ------------------------------------------------------------------------
    simd::block<float, 1, 8, axis::col> ones(1.0f);  // explicit fill ctor
    print_block("\nfilled block (one value)", ones);

    // ------------------------------------------------------------------------
    // 3.  Slicing: extract a smaller block at a (row, col) offset.
    // ------------------------------------------------------------------------
    auto inner = a.template slice<2, 2>(0, 1);
    print_block("\nslice<2,2>(0, 1) from a", inner);

    // ------------------------------------------------------------------------
    // 4.  block_memory describes a backing buffer.
    //
    //     block_memory<T>::make(ptr, alignment, rows, cols, row_stride, col_stride)
    //
    //     Any of those can be cv. When alignment is cv, slice() can produce
    //     a new view whose alignment is *also* cv -- so you get compile-time
    //     alignment correctness without runtime checks.
    // ------------------------------------------------------------------------
    alignas(16) static const float buffer[4] = { 1.0f, 2.0f, 3.0f, 4.0f };

    constexpr auto mem = block_memory<float>::make(
        cv<&buffer[0]>,         // data_ptr   (cv)
        cv<0>,                  // alignment  (cv -- aligned at offset 0)
        cv<4>,                  // rows       (cv)
        cv<4>,                  // cols       (cv)
        cv<4>,                  // row_stride (cv)
        cv<1>);                 // col_stride (cv)

    static_assert(is_cv_any<decltype(mem.prop(props::alignment))>);
    static_assert(mem.prop(props::alignment) == 0);

    // Since EVERY metadata field is cv, the entire description costs 0 bytes
    // beyond the empty-class overhead.
    std::printf("\nblock_memory (all-cv metadata): sizeof = %zu\n", sizeof(mem));

    // ------------------------------------------------------------------------
    // 5.  load_simd: pull a SIMD block out of the buffer.
    //
    //     load_simd<R, C>(row_offset, col_offset) returns simd::block<T, R, C>.
    //     When the offsets and the buffer's alignment are all cv, the new
    //     alignment is computed at compile time -- no runtime alignment math.
    // ------------------------------------------------------------------------
    auto loaded = mem.load_simd<1, 4>(cv<0>, cv<0>);
    print_block("\nload_simd<1,4>(0, 0)", loaded);

    // ------------------------------------------------------------------------
    // 6.  Axis matters for layout. axis::col stores columns contiguously,
    //     axis::row stores rows contiguously. Same data, different vector
    //     packing -- which affects which axis can be efficiently parallelized.
    // ------------------------------------------------------------------------
    simd::block<float, 4, 4, axis::col> m_col{
        { 1, 2, 3, 4 },
        { 5, 6, 7, 8 },
        { 9, 10, 11, 12 },
        { 13, 14, 15, 16 },
    };
    simd::block<float, 4, 4, axis::row> m_row{
        { 1, 2, 3, 4 },
        { 5, 6, 7, 8 },
        { 9, 10, 11, 12 },
        { 13, 14, 15, 16 },
    };

    print_block("\nsame 4x4 data, axis::col storage", m_col);
    print_block("same 4x4 data, axis::row storage", m_row);

    // ------------------------------------------------------------------------
    // 7.  Different block shapes for the same op.
    //
    //     Imagine processing 8 samples for 4 voices:
    //       - 1x8 blocks vectorize across TIME (one voice at a time)
    //       - 4x1 blocks vectorize across VOICES (one sample at a time)
    //       - 4x8 blocks do both
    //
    //     The slides' point: which is faster depends on the operation (e.g.
    //     IIR filters can't vectorize across time but can across voices),
    //     and you'd test different layouts empirically with benchmarks.
    // ------------------------------------------------------------------------
    std::printf("\nDifferent block shapes (same logical 4 voices x 8 samples):\n");

    simd::block<float, 1, 8, axis::col> time_block{
        { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f },
    };
    simd::block<float, 4, 1, axis::row> voice_block{
        { 1.0f },
        { 2.0f },
        { 3.0f },
        { 4.0f },
    };

    print_block("1x8 time-vectorized", time_block);
    print_block("4x1 voice-vectorized", voice_block);

    std::printf("\n");
}

} // namespace example_05
