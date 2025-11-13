// ============================================================================
// Example 3: Hoisting
// ============================================================================
//
// Hoisting moves a branch decision from the inner loop OUT to the start of a
// process call, at the cost of compiling multiple specialized versions.
//
//   hoist::values<spec, V1, V2, ...> -- if the runtime value matches one of
//        V1..VN, dispatch to a specialized version where that field is now cv.
//        Otherwise call the generic version.
//
//   hoist::range{start_spec, size_spec} -- given a runtime size N and start S,
//        split into power-of-two sub-partitions, each with the size as cv.
//        Critical for SIMD: vectorized loops want a cv chunk count, not rv.
//
// You wrap a function with hoist::hoisted(fn, hoist_1, hoist_2, ...) and the
// system handles dispatch + property substitution. Each call inside is a
// distinct compile-time-specialized instance.
// ============================================================================

#include <compile_time_values.hpp>
#include <hoist.hpp>
#include <util/property_definitions.hpp>

#include <cstdio>

using namespace phs;

namespace example_03
{

void run()
{
    std::printf("=== Example 3: hoisting ===\n\n");

    // ------------------------------------------------------------------------
    // 1.  Value hoist: pick from a list of constants.
    //
    //     We hoist `props::rows` on the values {1, 2, 4, 8}. If the runtime
    //     `rows` is one of those, the body sees rows as cv<...> and can
    //     unroll / vectorize. Otherwise rows remains rv.
    // ------------------------------------------------------------------------
    using rc_props = properties<props::rows, props::cols>;

    constexpr auto rows_hoist = hoist::values<props::rows, 1, 2, 4, 8>{};

    auto report = [](auto props)
    {
        constexpr bool rows_is_cv = is_cv_any<decltype(props[props::rows])>;
        std::printf("  body called with rows=%u (%s), cols=%u\n",
                    (unsigned) props[props::rows].get(),
                    rows_is_cv ? "cv -- HOISTED" : "rv -- not hoisted",
                    (unsigned) props[props::cols].get());
    };

    auto hoisted_fn = hoist::hoisted(report, rows_hoist);

    std::printf("Value hoist on rows={1, 2, 4, 8}:\n");
    hoisted_fn(rc_props::make(4u, 100u));   // 4 is in the list -> cv
    hoisted_fn(rc_props::make(8u, 100u));   // 8 is in the list -> cv
    hoisted_fn(rc_props::make(7u, 100u));   // 7 is NOT in the list -> stays rv

    // ------------------------------------------------------------------------
    // 2.  Multiple hoists: cartesian product of specializations.
    //
    //     With both rows and cols hoisted on {1, 2, 4, 8}, there are 4*4 = 16
    //     specialized inner bodies the compiler can pick from.
    // ------------------------------------------------------------------------
    constexpr auto cols_hoist = hoist::values<props::cols, 1, 2, 4, 8>{};
    auto two_hoists           = hoist::hoisted(report, rows_hoist, cols_hoist);

    std::printf("\nDouble-hoisted (rows AND cols):\n");
    two_hoists(rc_props::make(4u, 8u));     // both hit -> both cv
    two_hoists(rc_props::make(7u, 8u));     // rows miss, cols hit
    two_hoists(rc_props::make(3u, 5u));     // both miss

    // ------------------------------------------------------------------------
    // 3.  Range hoist: split a runtime range into power-of-two cv chunks.
    //
    //     Given rows=11 (runtime), the range hoist will partition it into
    //     power-of-two chunks (each cv) and call the body once per chunk:
    //
    //         (row_offset=0,  rows=cv<8>)
    //         (row_offset=8,  rows=cv<2>)
    //         (row_offset=10, rows=cv<1>)
    //
    //     Each call gets the offset + size as cv, so inner code can unroll
    //     for that exact chunk size. This is the SIMD-tail trick generalized.
    // ------------------------------------------------------------------------
    using row_span_t = properties<props::row_offset, props::rows>;
    auto row_rng     = hoist::range{ props::row_offset, props::rows };

    auto chunk_report = [](auto props)
    {
        constexpr bool size_is_cv = is_cv_any<decltype(props[props::rows])>;
        std::printf("  chunk: offset=%u, size=%u (%s)\n",
                    (unsigned) props[props::row_offset].get(),
                    (unsigned) props[props::rows].get(),
                    size_is_cv ? "cv" : "rv");
    };

    std::printf("\nRange hoist (rows = 11 runtime, max chunk size = 8):\n");
    hoist::hoisted_range(chunk_report, row_rng)(row_span_t::make(0u, 11u));

    std::printf("\nRange hoist (rows = 8 runtime, no remainder):\n");
    hoist::hoisted_range(chunk_report, row_rng)(row_span_t::make(0u, 8u));

    std::printf("\nRange hoist (rows = 13 runtime, 8+4+1):\n");
    hoist::hoisted_range(chunk_report, row_rng)(row_span_t::make(0u, 13u));

    // ------------------------------------------------------------------------
    // 4.  Putting it together: a hoisted SIMD-style inner loop.
    //
    //     We split a runtime number of samples into cv-sized blocks, and in
    //     each block we know the size at compile time -- so the compiler can
    //     unroll / vectorize for that exact size.
    // ------------------------------------------------------------------------
    std::printf("\nSimulated SIMD inner loop on N=23 samples:\n");

    auto inner = [](auto props)
    {
        std::printf("  process_block<%u>(offset=%u)\n",
                    (unsigned) props[props::rows].get(),
                    (unsigned) props[props::row_offset].get());
    };

    hoist::hoisted_range(inner, row_rng)(row_span_t::make(0u, 23u));

    std::printf("\n");
}

} // namespace example_03
