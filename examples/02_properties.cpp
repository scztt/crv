///////////////////////////////////////////////////////
// Example 2: Properties (typed key-value bundles)
///////////////////////////////////////////////////////
//
// A `properties<spec1, spec2, ...>` is a compile-time-described bundle of
// named values. Each spec carries a unique type tag, a storage type, and
// optional mixin behavior. You access values via prop[spec] -- the lookup is
// resolved at compile time (it's a static_cast under the hood).
//
// Three things make this more interesting than a struct:
//
//   1. cv<>-valued fields take zero storage. A `properties<rows, cols>` whose
//      values are both cv<...> has size 1 byte (just the empty-class tax).
//      Mix in a runtime value and only THAT field has storage.
//
//   2. The same spec list can be "transformed" into a new spec list -- for
//      instance, swap each field's storage from `T` to `std::array<T, 16>`.
//      Lets one description drive multiple layouts (e.g. per-voice vs.
//      array-of-voices).
//
//   3. Mixins layer interface on top of `properties`. e.g. `has_size` knows
//      how to answer .rows() / .cols() instead of just prop[rows].
///////////////////////////////////////////////////////

#include <crv/compile_time_values.hpp>
#include <crv/util/property_definitions.hpp>

#include <array>
#include <cstdio>

using namespace crv;

namespace example_02
{

void run()
{
    std::printf("=== Example 2: properties ===\n\n");

    //////////////////////////////////////////////////////////////////////////////-
    // 1.  Construct a properties instance.
    //
    //     `has_size` is a pre-defined `properties<props::rows, props::cols>`
    //     declared in util/property_definitions.hpp.
    //////////////////////////////////////////////////////////////////////////////-
    constexpr auto sz_const = has_size::make(cv<4u>, cv<8u>);
    auto sz_runtime         = has_size::make(4u, 8u);
    auto sz_mixed           = has_size::make(cv<4u>, 8u);

    // Field access is by spec.
    static_assert(sz_const[props::rows] == 4u);
    static_assert(sz_const[props::cols] == 8u);

    std::printf(
        "has_size::make(cv<4>, cv<8>): rows=%u cols=%u\n", (unsigned)sz_const[props::rows].get(), (unsigned)sz_const[props::cols].get());
    std::printf(
        "has_size::make(4, 8):         rows=%u cols=%u\n", (unsigned)sz_runtime[props::rows].get(),
        (unsigned)sz_runtime[props::cols].get());

    //////////////////////////////////////////////////////////////////////////////-
    // 2.  cv-valued fields evaporate. The all-cv instance is 1 byte; mixed is
    //     just the rv field's size; all-rv is two u32s.
    //////////////////////////////////////////////////////////////////////////////-
    std::printf("\nStorage sizes:\n");
    std::printf("  all cv : sizeof(has_size::make(cv<4>, cv<8>)) = %zu\n", sizeof(sz_const));
    std::printf("  mixed  : sizeof(has_size::make(cv<4>, 8))     = %zu\n", sizeof(sz_mixed));
    std::printf("  all rv : sizeof(has_size::make(4, 8))         = %zu\n", sizeof(sz_runtime));

    //////////////////////////////////////////////////////////////////////////////-
    // 3.  Mixins: has_size has .rows() / .cols() accessors layered on.
    //     (`row_getter` / `col_getter` mixins are wired via the spec options.)
    //////////////////////////////////////////////////////////////////////////////-
    std::printf("\nMixin accessors (sz_const.rows() etc):\n");
    std::printf("  sz_const.rows() = %u\n", (unsigned)sz_const.rows());
    std::printf("  sz_const.cols() = %u\n", (unsigned)sz_const.cols());

    //////////////////////////////////////////////////////////////////////////////-
    // 4.  cv-ness is per-field. After construction you can ask: was this
    //     field a cv at compile time, or is it carrying a runtime value?
    //////////////////////////////////////////////////////////////////////////////-
    static_assert(is_cv_any<decltype(sz_const[props::rows])>);
    static_assert(is_cv_any<decltype(sz_mixed[props::rows])>); // rows is still cv
    static_assert(is_rv_any<decltype(sz_mixed[props::cols])>); // cols became rv
    std::printf("\nPer-field cv-ness on sz_mixed (cv<4>, rv{8}):\n");
    std::printf("  is_cv_any<rows> = true (compile-time)\n");
    std::printf("  is_cv_any<cols> = false (runtime)\n");

    //////////////////////////////////////////////////////////////////////////////-
    // 5.  Nested properties: `rect_t` = (size, offset), each itself a 2-field
    //     properties bundle. Access nests: rect[props::size, props::rows].
    //////////////////////////////////////////////////////////////////////////////-
    using rect_t        = properties<props::size, props::offset>;
    constexpr auto off  = has_offset::make(cv<2u>, cv<3u>);
    constexpr auto rect = rect_t::make(sz_const, off);

    static_assert(rect[props::size, props::rows] == 4u);
    static_assert(rect[props::size, props::cols] == 8u);
    static_assert(rect[props::offset, props::row_offset] == 2u);
    static_assert(rect[props::offset, props::col_offset] == 3u);

    std::printf("\nNested rect (size + offset):\n");
    std::printf("  rect[size,   rows]       = %u\n", (unsigned)rect[props::size, props::rows].get());
    std::printf("  rect[size,   cols]       = %u\n", (unsigned)rect[props::size, props::cols].get());
    std::printf("  rect[offset, row_offset] = %u\n", (unsigned)rect[props::offset, props::row_offset].get());
    std::printf("  rect[offset, col_offset] = %u\n", (unsigned)rect[props::offset, props::col_offset].get());

    //////////////////////////////////////////////////////////////////////////////-
    // 6.  Property transforms.
    //
    //     Goal: take has_size (rows, cols) and produce a NEW properties type
    //     where each field stores `std::array<u32, 4>` instead of `u32`.
    //     This is the "array of properties vs properties of arrays" inversion.
    //
    //     transform_specs takes a constexpr lambda that maps each spec to a
    //     new spec (here: same tag, new storage type).
    //////////////////////////////////////////////////////////////////////////////-
    using array_size_t = has_size::transform_specs_t<[](auto spec)
                                                     {
                                                         using storage = decltype(spec)::storage;
                                                         return spec.with_storage(type_code<std::array<storage, 4>>{});
                                                     }>;

    auto array_size = array_size_t::make(std::array<u32, 4>{ 1, 2, 3, 4 }, std::array<u32, 4>{ 5, 6, 7, 8 });

    std::printf("\nTransformed `has_size` -> array<u32,4> per field:\n");
    std::printf("  sizeof(array_size) = %zu (two 4-element u32 arrays)\n", sizeof(array_size));
    std::printf("  (the spec list is unchanged; only the per-field storage type was rewritten)\n");

    //////////////////////////////////////////////////////////////////////////////-
    // 7.  Value transforms operate on the values of an existing instance to
    //     produce a new instance (with optionally-different specs).
    //
    //     Here: identity on specs, x2 on each value. Notice the result is
    //     STILL all-cv -- cv * cv stays cv.
    //////////////////////////////////////////////////////////////////////////////-
    constexpr auto doubled = rect.transform(
        [](auto spec) constexpr
        {
            return spec;
        },
        [](const auto& v, auto) constexpr
        {
            return v * cv<2u>;
        });

    static_assert(doubled[props::size, props::rows] == 8u);
    static_assert(doubled[props::offset, props::col_offset] == 6u);

    std::printf("\nValue transform (rect * 2, all stays cv):\n");
    std::printf("  doubled[size, rows]       = %u\n", (unsigned)doubled[props::size, props::rows].get());
    std::printf("  doubled[offset, col_off]  = %u\n", (unsigned)doubled[props::offset, props::col_offset].get());

    std::printf("\n");
}

} // namespace example_02
