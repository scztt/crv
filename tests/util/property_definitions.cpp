// #include "compile_time_values_impl.hpp"
// #include <util/property_definitions.hpp>

// using namespace phs;

// constexpr auto row = has_rows::make(cv<10u>);
// static_assert(row.get() == 10u);
// static_assert(row.rows() == 10u);

// // static_assert(is_aggregate_value<has_size>);

// constexpr auto size  = has_size::make(cv<0u>, cv<1u>);
// constexpr auto size2 = has_size::make(cv<0u>, cv<1u>);
// constexpr auto off   = has_offset::make(cv<2u>, cv<3u>);

// static_assert(size[props::rows] == 0u);
// static_assert(size[props::cols] == 1u);
// static_assert(off[props::row_offset] == 2u);
// static_assert(off[props::col_offset] == 3u);

// using rect_t       = properties<props::size, props::offset>;
// using array_rect_t = rect_t::transform_specs_t<[](auto spec)
//                                                {
//                                                    using storage = decltype(spec)::storage;
//                                                    return spec.with_storage(type_code<std::array<storage, 2>>{});
//                                                }>;

// constexpr auto rect = rect_t::make(size, off);
// auto some_size      = has_size::make(size);

// constexpr auto tags      = join_tags(tag<struct A, struct B>{}, tag<struct C, struct D>{});
// constexpr auto options_2 = options{ tags }.retagged(tag<struct Z>{});

// using p_test = properties<props::size>;

// auto some_sub_size = subproperty_cast(some_size, props::rows);

// using ty = decltype(has_size::make(size));

// // static_assert(std::is_same_v<ty, int>);
// // static_assert(std::is_same_v<std::tuple_element_t<0, decltype(rect)::subtypes>, int>);

// auto same_1 = has_rows::make(0);
// auto same_2 = has_rows::make(same_1);

// constexpr int asdf = rect.prop(props::size);
// static_assert(is_aggregate_value<decltype(rect)>);

// static_assert(is_property<decltype(same_1)>);
// static_assert(std::is_same_v<decltype(same_2), decltype(same_1)>);

// static_assert(rect[props::size, props::rows] == 0u);
// static_assert(rect[props::size, props::cols] == 1u);
// static_assert(rect[props::offset, props::row_offset] == 2u);
// static_assert(rect[props::offset, props::col_offset] == 3u);

// using array_size_t = has_size::transform_specs_t<[](auto spec)
//                                                  {
//                                                      using storage = decltype(spec)::storage;
//                                                      return spec.with_storage(type_code<std::array<storage, 2>>{});
//                                                  }>;

// const auto array_size = array_size_t::make(std::array{ 1u, 2u }, std::array{ 3u, 4u });

// // Define simple identity transforms that should work with the template system
// // The spec transform needs to be compatible with transform_spec template alias
// constexpr auto identity_spec_transform = [](auto spec) constexpr
// {
//     return spec;
// };
// constexpr auto identity_value_transform = [](const auto& value) constexpr
// {
//     return value;
// };

// static_assert(size[props::rows].is_constant);
// constexpr auto new_size_basic = has_size::make(size[props::rows].get(), size[props::cols].get());
// using transformed_size_props  = decltype(has_size::transform_specs(
//     [](auto spec)
//     {
//         return spec.with_storage(type_code<float>{});
//     }));

// constexpr auto new_size = size.transform(
//     [](auto spec) constexpr
//     {
//         return spec;
//     },
//     [](const auto& value, auto) constexpr
//     {
//         return value;
//     });

// static_assert(new_size.prop(props::rows).is_constant);
// constexpr auto mul_result = cv<10> * cv<2>;
// static_assert(mul_result.is_constant);
// static_assert(mul_result.get() == 20);

// using transformed_rect_props = decltype(rect_t::transform_specs(identity_spec_transform));
// constexpr auto new_rect      = rect.transform(
//     identity_spec_transform,
//     [](const auto& value, auto) constexpr
//     {
//         return value * cv<2u>;
//     });

// // Static assert to check that the transform worked correctly
// static_assert(new_rect[props::size, props::rows] == 0u);
// static_assert(new_rect[props::size, props::cols] == 2u);
// static_assert(new_rect[props::offset, props::row_offset] == 4u);
// static_assert(new_rect[props::offset, props::col_offset] == 6u);

// static_assert(has_size::make(cv<10>, cv<11>)[props::rows] == 10u);
// static_assert(sizeof(decltype(has_size::make(cv<10>, cv<10>))) == 1u);
// static_assert(sizeof(has_size::make(cv<10>, cv<10>)) == 1u);
// static_assert(sizeof(has_size::make(cv<10>, 10)) == sizeof(u32));
// static_assert(sizeof(has_size::make(10, 10)) == sizeof(u32) * 2);
// constexpr auto sz = has_size::make(10, 10);
// static_assert(decltype(has_rows::make(10))::is_constant != true);
// static_assert(decltype(has_rows::make(10))::replace_with_const<props::rows, 10>::is_constant == true);
// static_assert(has_size::make(10, 10).prop(props::rows).is_constant != true);

// constexpr auto sz2 = sz.as_const(props::rows, cv<123u>);

// constexpr std::array<float, 5> foo{ 1.0, 2.0, 3.0, 4.0 };
// constexpr auto foo_cv  = property<props::data_ptr<float>>::make(cv<&foo[0]>);
// const auto foo_cv_plus = foo_cv + 4;
// static_assert(is_cv_any<decltype(foo_cv)>);

// template <typename T>
// using bounded_memory = properties<memory_mixin<T>::bounded_option, props::data_ptr<T>, props::alignment, props::length>;

// using util = memory_util<float>;

// // TESTING
// constexpr std::array<float, 8> arr{ 0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f };
// constexpr auto mem = memory<float>::make(cv<&arr[0]>, cv<0>);
// static_assert(mem.template is_aligned<4>(cv<0>) == true);
// static_assert(util::new_alignment(mem, cv<1>) == 4);
// static_assert(util::is_aligned<4>(mem, cv<0>) == true);
// static_assert(util::is_aligned<4>(mem, cv<4>) == true);
// static_assert(util::is_aligned<4>(mem, cv<1>) == false);
// static_assert(is_cv_any<decltype(util::is_aligned<4>(mem, cv<0>))>);
// constexpr auto mem_incremented = mem.increment(cv<1>);
// static_assert(mem_incremented.prop(props::data_ptr<float>) == cv<&arr[1]>);
// static_assert(mem_incremented.prop(props::alignment) == 4);

// using memory_prop                         = property<props::memory_base<float>>;
// constexpr auto memory_prop_construct_test = memory_prop::make(mem);

// constexpr auto arr_mem = bounded_memory<float>::make(cv<&arr[0]>, cv<0>, cv<8>);
// static_assert(arr_mem.slice(cv<4>, cv<2>).prop(props::alignment) == 0);
// static_assert(arr_mem.slice(cv<5>, cv<2>).prop(props::alignment) == 4);
// static_assert(is_cv_any<decltype(arr_mem.slice(cv<5>, cv<2>).prop(props::alignment))>);
// static_assert(arr_mem.slice(cv<5>, cv<2>).prop(props::alignment) == 4);
// static_assert(arr_mem.slice(cv<1>, cv<4>).slice(cv<3>, cv<1>).prop(props::alignment) == 16);
// static_assert(arr_mem[cv<2>, cv<4>].prop(props::length) == 2u);

// constexpr auto arr_mem_2 = arr_mem.slice(cv<3>, cv<4>);
// static_assert(arr_mem_2.prop(props::data_ptr<float>) == cv<&arr[3]>);
// static_assert(arr_mem_2.prop(props::length) == 4u);
// static_assert(arr_mem_2.prop(props::alignment) == 3u * 4u);

// constexpr auto block_test = block_memory<float>::make(cv<&arr[0]>, cv<0>, cv<4>, cv<2>, cv<4>, cv<1>);
// static_assert(block_test.prop(props::data_ptr<float>) == cv<&arr[0]>);
// static_assert(block_test.prop(props::alignment) == 0);
// static_assert(block_test.prop(props::rows) == 4u);
// static_assert(block_test.prop(props::cols) == 2u);
// static_assert(block_test.prop(props::row_stride) == 4u);
// static_assert(block_test.prop(props::col_stride) == 1u);
// static_assert(block_test.block_size() == 8u);
