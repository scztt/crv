#pragma once

#include <basic_types.hpp>
#include <compile_time_values.hpp>
#include <hoist.hpp>
#include <simd/all.hpp>
#include <strided_load.hpp>
#include <type_tools.hpp>
#include <util/Macros.h>
#include <utility.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <concepts>
#include <tuple>
#include <type_traits>
#include <utility>

#define ASM_MARKER(label) __asm__("# --- MARKER: " label " ---")

template <class T, std::size_t N, class F, std::size_t... I>
constexpr std::array<T, N> generate_impl(F f, std::index_sequence<I...>)
{
    return { static_cast<T>(f(I))... };
}

template <class T, std::size_t N, class F>
constexpr std::array<T, N> generate(F f)
{
    return generate_impl<T, N>(f, std::make_index_sequence<N>{});
}

// Generate MxN grid of offsets using constexpr one-liner
template <typename T, size_t M, size_t N>
constexpr auto generate_block_offsets(T const* ptr, size_t start, size_t col_stride, size_t row_stride)
{
    return [=]<size_t... Is>(std::index_sequence<Is...>, size_t start, size_t col_stride, size_t row_stride)
    {
        return std::array<float, M * N>{ { *(ptr + (start + (Is / N) * row_stride + (Is % N) * col_stride))... } };
    }(std::make_index_sequence<M * N>{}, start, col_stride, row_stride);
}

// --- Literal for ScalarView ---

constexpr auto operator""_u(unsigned long long x)
{
    return static_cast<size_t>(x);
}

// --- Range: runtime and compile-time support ---

template <typename Base>
struct row_getter : Base
{
    constexpr decltype(auto) rows() const
    {
        return this->get();
    }
};

template <typename Base>
struct col_getter : Base
{
    constexpr decltype(auto) cols() const
    {
        return this->get();
    }
};

template <typename Base>
struct row_offset_getter : Base
{
    constexpr decltype(auto) row_offset() const
    {
        return this->get();
    }
};

template <typename Base>
struct col_offset_getter : Base
{
    constexpr decltype(auto) col_offset() const
    {
        return this->get();
    }
};

// // clang-format off
namespace props
{

constexpr auto rows   = tag_spec{ type_code_v<u32>, options{ tag_v<struct row_tag>, mixin_option<row_getter>{} } };
constexpr auto cols   = tag_spec{ type_code_v<u32>, options{ tag_v<struct col_tag>, mixin_option<col_getter>{} } };
constexpr auto rows_f = tag_spec{ type_code_v<float>, options{ tag_v<struct row_f_tag>, mixin_option<row_getter>{} } };
constexpr auto cols_f = tag_spec{ type_code_v<float>, options{ tag_v<struct col_f_tag>, mixin_option<col_getter>{} } };

constexpr auto row_offset   = tag_spec{ type_code_v<u32>, options{ tag_v<struct row_offset_tag> } };
constexpr auto col_offset   = tag_spec{ type_code_v<u32>, options{ tag_v<struct col_offset_tag> } };
constexpr auto row_offset_f = tag_spec{ type_code_v<float>, options{ tag_v<struct row_offset_f_tag> } };
constexpr auto col_offset_f = tag_spec{ type_code_v<float>, options{ tag_v<struct col_offset_f_tag> } };

constexpr auto fill_range = tag_spec{ type_code_v<bool>, options{ tag_v<struct fill_range_tag> } };

}; // namespace props
// // clang-format on

using has_rows     = property<props::rows>;
using has_size     = properties<props::rows, props::cols>;
using has_offset   = properties<props::row_offset, props::col_offset>;
using has_offset_f = properties<props::row_offset_f, props::col_offset_f>;
using has_scale    = properties<props::rows_f, props::cols_f>;
using row_span     = properties<props::row_offset, props::rows>;
using col_span     = properties<props::col_offset, props::cols>;

template <typename T>
concept is_size = std::is_same_v<typename std::remove_cvref_t<T>::properties_base_t, has_size>;

using cursor = properties<props::rows, props::cols, props::row_offset, props::col_offset>;
using area_f = properties<props::rows_f, props::cols_f, props::row_offset_f, props::col_offset_f>;

namespace props
{
constexpr auto size   = tag_spec{ type_code_v<has_size>, options{ tag_v<struct size_tag> } };
constexpr auto offset = tag_spec{ type_code_v<has_offset>, options{ tag_v<struct offset_tag> } };

} // namespace props

template <typename T>
concept is_row_span = std::is_same_v<typename std::remove_cvref_t<T>::properties_base_t, row_span>;

template <typename T>
concept is_col_span = std::is_same_v<typename std::remove_cvref_t<T>::properties_base_t, col_span>;

namespace _testing
{

constexpr auto row = has_rows::make(cv<10u>);
static_assert(row.get() == 10u);
static_assert(row.rows() == 10u);

// static_assert(is_aggregate_value<has_size>);

constexpr auto size = has_size::make(cv<0u>, cv<1u>);
constexpr auto off  = has_offset::make(cv<2u>, cv<3u>);

static_assert(size[props::rows] == 0u);
static_assert(size[props::cols] == 1u);
static_assert(off[props::row_offset] == 2u);
static_assert(off[props::col_offset] == 3u);

using rect_t       = properties<props::size, props::offset>;
using array_rect_t = rect_t::transform_specs_t<[](auto spec)
                                               {
                                                   using storage = decltype(spec)::storage;
                                                   return spec.with_storage(type_code<std::array<storage, 2>>{});
                                               }>;

constexpr auto rect = rect_t::make(size, off);

constexpr auto tags      = join_tags(tag<struct A, struct B>{}, tag<struct C, struct D>{});
constexpr auto options_2 = options{ tags }.retagged(tag<struct Z>{});

static_assert(rect.prop(props::size) == has_size::make(cv<0u>, cv<1u>));
static_assert(rect[props::size, props::rows] == 0u);
static_assert(rect[props::size, props::cols] == 1u);
static_assert(rect[props::offset, props::row_offset] == 2u);
static_assert(rect[props::offset, props::col_offset] == 3u);

using array_size_t = has_size::transform_specs_t<[](auto spec)
                                                 {
                                                     using storage = decltype(spec)::storage;
                                                     return spec.with_storage(type_code<std::array<storage, 2>>{});
                                                 }>;

const auto array_size = array_size_t::make(std::array{ 1u, 2u }, std::array{ 3u, 4u });

// Define simple identity transforms that should work with the template system
// The spec transform needs to be compatible with transform_spec template alias
constexpr auto identity_spec_transform = [](auto spec) constexpr
{
    return spec;
};
constexpr auto identity_value_transform = [](const auto& value) constexpr
{
    return value;
};

static_assert(size[props::rows].is_constant);
constexpr auto new_size_basic = has_size::make(size[props::rows].get(), size[props::cols].get());
using transformed_size_props  = decltype(has_size::transform_specs(
    [](auto spec)
    {
        return spec.with_storage(type_code<float>{});
    }));

constexpr auto new_size = size.transform(
    [](auto spec) constexpr
    {
        return spec;
    },
    [](const auto& value, auto) constexpr
    {
        return value;
    });
static_assert(new_size.prop(props::rows).is_constant);
constexpr auto mul_result = cv<10> * cv<2>;
static_assert(mul_result.is_constant);
static_assert(mul_result.get() == 20);

using transformed_rect_props = decltype(rect_t::transform_specs(identity_spec_transform));
constexpr auto new_rect      = rect.transform(
    identity_spec_transform,
    [](const auto& value, auto) constexpr
    {
        return value * cv<2u>;
    });

// Static assert to check that the transform worked correctly
static_assert(new_rect[props::size, props::rows] == 0u);
static_assert(new_rect[props::size, props::cols] == 2u);
static_assert(new_rect[props::offset, props::row_offset] == 4u);
static_assert(new_rect[props::offset, props::col_offset] == 6u);

static_assert(has_size::make(cv<10>, cv<11>)[props::rows] == 10u);
static_assert(sizeof(decltype(has_size::make(cv<10>, cv<10>))) == 1u);
static_assert(sizeof(has_size::make(cv<10>, cv<10>)) == 1u);
static_assert(sizeof(has_size::make(cv<10>, 10)) == sizeof(u32));
static_assert(sizeof(has_size::make(10, 10)) == sizeof(u32) * 2);
constexpr auto sz = has_size::make(10, 10);
static_assert(decltype(has_rows::make(10))::is_constant != true);
static_assert(decltype(has_rows::make(10))::replace_with_const<props::rows, 10>::is_constant == true);
static_assert(has_size::make(10, 10).prop(props::rows).is_constant != true);

constexpr auto sz2 = sz.as_const(props::rows, cv<123u>);

// MOVED TO tests/hoist_tests.cpp
// constexpr auto hoist_test(const int r, const int c)
// {
//     const auto v             = properties<props::rows, props::cols>::make(r, c);
//     constexpr auto row_hoist = hoist::values<props::rows, 1, 2, 3, 4, 5, 6, 7, 8>{};
//     constexpr auto col_hoist = hoist::values<props::cols, 1, 2, 3, 4, 5, 6, 7, 8>{};

//     size_t call_count = 0;

//     const auto hoist = hoist::hoisted(
//         [&](auto props)
//         {
//             call_count++;

//             assert(is_constant_value<decltype(props[props::rows])> || !row_hoist.includes(props[props::rows]));
//             assert(is_constant_value<decltype(props[props::cols])> || !col_hoist.includes(props[props::cols]));

//             return std::make_pair(props[props::rows].get(), props[props::cols].get());
//         },
//         row_hoist,
//         col_hoist);

//     auto [result_row, result_col] = hoist(v);

//     assert(call_count == 1);
//     return std::make_pair(result_row, result_col);
// }
} // namespace _testing

// template <typename Size>
//     requires(Size::properties_base.is_a(has_size{}))
// constexpr auto make_md_span(Size size, auto* ptr)
// {
//     using value_t = std::remove_pointer_t<decltype(ptr)>;

//     // For now, use a simple dynamic mdspan - can be optimized later with compile-time extents
//     return std::mdspan<value_t, std::extents<size_t, std::dynamic_extent, std::dynamic_extent>, std::layout_right>(ptr, size.rows(), size.cols());
// }

// // // --- Utility: Compute maximal static/dynamic extents ---

// template <typename... Sizes>
// struct max_value
// {
//     static constexpr bool all_constant = ((Sizes::is_constant) && ...);
//     static constexpr size_t value()
//     {
//         if constexpr (all_constant)
//         {
//             size_t arr[] = { Sizes::const_value... };
//             size_t m     = 0;
//             for (auto x : arr)
//                 m = std::max(m, x);
//             return m;
//         }
//         else
//         {
//             return std::dynamic_extent;
//         }
//     }
// };

// // // --- Size/Offset Factory ---

// template <typename... Sizes>
// constexpr auto makeMaxSize(const Sizes&... sizes)
// {
//     constexpr size_t R = max_value<typename decltype(Sizes::prop_t(props::cols))::type...>::value();
//     constexpr size_t C = max_value<typename decltype(Sizes::prop_t(props::rows))::type...>::value();

//     const size_t rows = std::max({ sizes.rows()... });
//     const size_t cols = std::max({ sizes.cols()... });

//     if constexpr (R != std::dynamic_extent && C != std::dynamic_extent)
//         return has_size::make(cv<C>, cv<R>);
//     else if constexpr (R != std::dynamic_extent)
//         return has_size::make(cv<C>, cols);
//     else if constexpr (C != std::dynamic_extent)
//         return has_size::make(rows, cv<R>);
//     else
//         return has_size::make(rows, cols);
// }

// template <typename... Inputs>
// constexpr auto maxSizeFromInputs(const Inputs&... inputs)
// {
//     return makeMaxSize(inputs.extents()...);
// }

// constexpr auto sa = has_size::make(cv<10>, cv<20>);
// constexpr auto sb = has_size::make(cv<30>, cv<10>);
// constexpr auto sc = has_size::make(10, cv<20>);
// static_assert(makeMaxSize(sa, sb).rows() == 30);
// static_assert(makeMaxSize(sa, sb).cols() == 20);

// // --- View Concepts and Traits ---

// template <typename V>
// concept MxNView = requires(std::remove_cvref_t<V> v, size_t i, size_t j) {
//     typename std::remove_cvref_t<V>::value_type;
//     { v(i, j) } -> std::convertible_to<typename std::remove_cvref_t<V>::value_type>;
//     { v.rows() } -> std::convertible_to<size_t>;
//     { v.cols() } -> std::convertible_to<size_t>;
// };

// // --- Kernel utilities for standard math/logic ops ---

// template <template <typename> typename _>
// struct KernelsDesc
// {
//     static constexpr auto neg = _(
//         [](auto x)
//         {
//             return -x;
//         });
//     static constexpr auto abs = _(
//         [](auto x)
//         {
//             return kfr::abs(x);
//         });
//     static constexpr auto sqrt = _(
//         [](auto x)
//         {
//             return kfr::sqrt(x);
//         });
//     static constexpr auto log = _(
//         [](auto x)
//         {
//             return kfr::log(x);
//         });
//     static constexpr auto exp = _(
//         [](auto x)
//         {
//             return kfr::exp(x);
//         });
//     static constexpr auto sin = _(
//         [](auto x)
//         {
//             return kfr::sin(x);
//         });
//     static constexpr auto cos = _(
//         [](auto x)
//         {
//             return kfr::cos(x);
//         });
//     static constexpr auto tanh = _(
//         [](auto x)
//         {
//             return kfr::tanh(x);
//         });
//     static constexpr auto floor = _(
//         [](auto x)
//         {
//             return kfr::floor(x);
//         });
//     static constexpr auto ceil = _(
//         [](auto x)
//         {
//             return kfr::ceil(x);
//         });

//     static constexpr auto linlin = _(
//         [](auto in, auto in_min, auto in_max, auto out_min, auto out_max)
//         {
//             return (in - in_min) / (in_max - in_min) * (out_max - out_min) + out_min;
//         });
//     static constexpr auto linexp = _(
//         [](auto in, auto in_min, auto in_max, auto out_min, auto out_max)
//         {
//             return std::pow((in - in_min) / (in_max - in_min), std::log(out_max / out_min)) * (out_max - out_min) + out_min;
//         });
//     static constexpr auto explin = _(
//         [](auto in, auto in_min, auto in_max, auto out_min, auto out_max)
//         {
//             return std::exp((in - in_min) / (in_max - in_min) * std::log(out_max / out_min)) * (out_max - out_min) + out_min;
//         });

//     static constexpr auto add = _(
//         [](auto a, auto b)
//         {
//             return a + b;
//         });
//     static constexpr auto sub = _(
//         [](auto a, auto b)
//         {
//             return a - b;
//         });
//     static constexpr auto mul = _(
//         [](auto a, auto b)
//         {
//             return a * b;
//         });
//     static constexpr auto div = _(
//         [](auto a, auto b)
//         {
//             return a / b;
//         });
//     static constexpr auto min = _(
//         [](auto a, auto b)
//         {
//             return kfr::min(a, b);
//         });
//     static constexpr auto max = _(
//         [](auto a, auto b)
//         {
//             return kfr::max(a, b);
//         });
//     static constexpr auto pow = _(
//         [](auto a, auto b)
//         {
//             return kfr::pow(a, b);
//         });
//     static constexpr auto clamp = _(
//         [](auto x, auto min_v, auto max_v)
//         {
//             return std::min(std::max(x, min_v), max_v);
//         });
//     static constexpr auto lerp = _(
//         [](auto a, auto b, auto t)
//         {
//             return a + (b - a) * t;
//         });

//     static constexpr auto eq = _(
//         [](auto a, auto b)
//         {
//             return a == b ? 1.0f : 0.0f;
//         });
//     static constexpr auto neq = _(
//         [](auto a, auto b)
//         {
//             return a != b ? 1.0f : 0.0f;
//         });
//     static constexpr auto gt = _(
//         [](auto a, auto b)
//         {
//             return a > b ? 1.0f : 0.0f;
//         });
//     static constexpr auto lt = _(
//         [](auto a, auto b)
//         {
//             return a < b ? 1.0f : 0.0f;
//         });
//     static constexpr auto ge = _(
//         [](auto a, auto b)
//         {
//             return a >= b ? 1.0f : 0.0f;
//         });
//     static constexpr auto le = _(
//         [](auto a, auto b)
//         {
//             return a <= b ? 1.0f : 0.0f;
//         });
// };

// // Kernel wrappers for direct block-wise and expression use
// template <typename FUNC>
// struct Applier
// {
//     const FUNC func;
//     constexpr Applier(FUNC x) : func(x)
//     {
//     }
//     template <MxNView... Args>
//     constexpr void operator()(Args&&... args) const
//     {
//         applyBlock(func, args...);
//     }
// };

// template <typename FUNC>
// struct ExprApplier
// {
//     const FUNC func;
//     constexpr ExprApplier(FUNC x) : func(x)
//     {
//     }

//     template <MxNView... Args>
//     constexpr auto operator()(Args&&... args) const;
// };

// template <typename FUNC>
// struct KFRApplier
// {
//     const FUNC func;
//     constexpr KFRApplier(FUNC x) : func(x)
//     {
//     }

//     template <typename... Args>
//     constexpr auto operator()(Args&&... args) const
//     {
//         return func(args...);
//     }
// };

// template <typename First, typename... Rest>
// struct FirstItem
// {
//     using type = First;
// };

// template <typename FUNC>
// struct ArrayApplier
// {
//     const FUNC func;
//     constexpr ArrayApplier(FUNC x) : func(x)
//     {
//     }

//     template <typename... Args>
//     constexpr auto operator()(Args&&... args) const
//     {
//         using ResultT = std::remove_cvref_t<typename FirstItem<Args...>::type>;
//         ResultT result;
//         for (int i = 0; i < result.size(); ++i)
//         {
//             result[i] = func(args[i]...);
//         }
//         return result;
//     }
// };

// using kernels       = KernelsDesc<ExprApplier>;
// using kfr_kernels   = KernelsDesc<KFRApplier>;
// using array_kernels = KernelsDesc<ArrayApplier>;

// template <typename T, size_t N>
// inline std::array<T, N> operator-(const std::array<T, N>& a, const std::array<T, N>& b)
// {
//     return array_kernels::sub(a, b);
// }

// template <typename T, size_t N>
// inline std::array<T, N> operator*(const std::array<T, N>& a, const std::array<T, N>& b)
// {
//     return array_kernels::mul(a, b);
// }

// template <typename T, size_t N>
// inline std::array<T, N> operator/(const std::array<T, N>& a, const std::array<T, N>& b)
// {
//     return array_kernels::div(a, b);
// }

// template <typename T, size_t N>
// inline std::array<T, N> operator-(const std::array<T, N>& a)
// {
//     return array_kernels::neg(a);
// }

// template <typename Derived>
// struct OperatorMixin
// {
//     constexpr const Derived& self() const
//     {
//         return static_cast<const Derived&>(*this);
//     }

//     // Unary
//     constexpr auto operator-() const
//     {
//         return kernels::neg(self());
//     }
//     constexpr auto operator+() const
//     {
//         return kernels::add(self(), ScalarView<typename Derived::value_type>(0));
//     }

//     // Binary math (member + friend for symmetry)
//     constexpr auto operator+(const auto& rhs) const
//     {
//         return kernels::add(self(), rhs);
//     }
//     friend constexpr auto operator+(const auto& lhs, const Derived& rhs)
//     {
//         return kernels::add(lhs, rhs);
//     }

//     constexpr auto operator-(const auto& rhs) const
//     {
//         return kernels::sub(self(), rhs);
//     }
//     friend constexpr auto operator-(const auto& lhs, const Derived& rhs)
//     {
//         return kernels::sub(lhs, rhs);
//     }

//     constexpr auto operator*(const auto& rhs) const
//     {
//         return kernels::mul(self(), rhs);
//     }
//     friend constexpr auto operator*(const auto& lhs, const Derived& rhs)
//     {
//         return kernels::mul(lhs, rhs);
//     }

//     constexpr auto operator/(const auto& rhs) const
//     {
//         return kernels::div(self(), rhs);
//     }
//     friend constexpr auto operator/(const auto& lhs, const Derived& rhs)
//     {
//         return kernels::div(lhs, rhs);
//     }

//     // Comparisons (all friend for symmetric type coercion)
//     constexpr auto operator==(const auto& rhs) const
//     {
//         return kernels::eq(self(), rhs);
//     }
//     friend constexpr auto operator==(const auto& lhs, const Derived& rhs)
//     {
//         return kernels::eq(lhs, rhs);
//     }

//     constexpr auto operator!=(const auto& rhs) const
//     {
//         return kernels::neq(self(), rhs);
//     }
//     friend constexpr auto operator!=(const auto& lhs, const Derived& rhs)
//     {
//         return kernels::neq(lhs, rhs);
//     }

//     constexpr auto operator<(const auto& rhs) const
//     {
//         return kernels::lt(self(), rhs);
//     }
//     friend constexpr auto operator<(const auto& lhs, const Derived& rhs)
//     {
//         return kernels::lt(lhs, rhs);
//     }

//     constexpr auto operator>(const auto& rhs) const
//     {
//         return kernels::gt(self(), rhs);
//     }
//     friend constexpr auto operator>(const auto& lhs, const Derived& rhs)
//     {
//         return kernels::gt(lhs, rhs);
//     }

//     constexpr auto operator<=(const auto& rhs) const
//     {
//         return kernels::le(self(), rhs);
//     }
//     friend constexpr auto operator<=(const auto& lhs, const Derived& rhs)
//     {
//         return kernels::le(lhs, rhs);
//     }

//     constexpr auto operator>=(const auto& rhs) const
//     {
//         return kernels::ge(self(), rhs);
//     }
//     friend constexpr auto operator>=(const auto& lhs, const Derived& rhs)
//     {
//         return kernels::ge(lhs, rhs);
//     }
// };

// // // --- Subview ---

// template <typename InputView, typename SizeType, typename OffsetType>
// struct Subview
// {
//     using value_type = typename InputView::value_type;
//     InputView input;
//     SizeType size_info;
//     OffsetType offset_info;

//     constexpr Subview(InputView in, SizeType ex, OffsetType off = has_offset::make(cv<0>, cv<0>)) : input(std::move(in)), size_info(std::move(ex)), offset_info(std::move(off))
//     {
//     }

//     template <typename I, typename J>
//     constexpr value_type operator()(I i, J j) const
//     {
//         return input(offset_info.rows() + i, offset_info.cols() + j);
//     }

//     constexpr auto rows() const
//     {
//         return size_info.rows();
//     }
//     constexpr auto cols() const
//     {
//         return size_info.cols();
//     }
//     constexpr auto row_offset() const
//     {
//         return offset_info.row_offset();
//     }
//     constexpr auto col_offset() const
//     {
//         return offset_info.col_offset();
//     }

//     constexpr auto const& extents() const
//     {
//         return size_info;
//     }
// };

// // Deduction guide for Subview
// template <typename InputView, typename SizeType, typename OffsetType>
// Subview(InputView, SizeType, OffsetType) -> Subview<InputView, SizeType, OffsetType>;

// // --- BlockView: dense data block view ---

// template <typename T, size_t Width>
// constexpr auto ramp = [](auto start)
// {
//     simd<T, Width> ramp;
//     for (size_t k = 0; k < Width; ++k)
//         ramp[k] = static_cast<T>(k);

//     if constexpr (is_constant_value<decltype(start)>)
//     {
//         auto rampInstance = start.get() + ramp;
//         return rampInstance;
//     }
//     else
//     {
//         return start + ramp;
//     }
// };

namespace props
{

constexpr auto row_stride = tag_spec{ type_code_v<u32>, options{ tag_v<struct row_stride_tag> } };
constexpr auto col_stride = tag_spec{ type_code_v<u32>, options{ tag_v<struct col_stride_tag> } };

template <typename DataT>
constexpr auto data_ptr = tag_spec{ type_code_v<DataT const*>, options{ tag_v<struct data_ptr_tag> } };

template <typename DataT>
constexpr auto end_ptr = tag_spec{ type_code_v<DataT const*>, options{ tag_v<struct end_ptr_tag> } };

constexpr auto alignment = tag_spec{ type_code_v<unsigned char>, options{ tag_v<struct alignment_tag> } };
constexpr auto length    = tag_spec{ type_code_v<u32>, options{ tag_v<struct length_tag> } };

}; // namespace props

constexpr std::array<float, 5> foo{ 1.0, 2.0, 3.0, 4.0 };
constexpr auto foo_cv  = property<props::data_ptr<float>>::make(cv<&foo[0]>);
const auto foo_cv_plus = foo_cv + 4;
static_assert(is_constant_value<decltype(foo_cv)>);

template <typename T>
struct memory_util
{
    static constexpr auto size_of       = cv<sizeof(T)>;
    static constexpr auto alignment_max = cv<alignof(simd::vector<T, 16>)>;

    template <typename PropT>
    using base_t = std::remove_cvref_t<PropT>::properties_base_t;

    template <size_t N>
    static constexpr auto is_aligned(const auto& p)
    {
        return is_aligned<N>(p, cv<0>);
    };

    template <size_t N>
    static constexpr auto is_aligned(const auto& p, auto offset)
    {
        return apply_values<[=](auto alignment)
                            {
                                return alignment % cv<alignof(simd::vector<T, N>)> == 0;
                            }>(new_alignment(p, offset));
    };

    static constexpr auto new_alignment(const auto& p, auto offset)
    {
        return p.prop(props::alignment) + (offset * size_of) % alignment_max;
    }

    static constexpr auto increment(const auto& p, auto offset)
    {
        const auto new_ptr = p.prop(props::data_ptr<T>) + offset;

        return base_t<decltype(p)>::make(new_ptr, new_alignment(p, offset));
    }

    static constexpr auto next(const auto& p, auto steps)
    {
        return increment(p, steps);
    }

    template <size_t N>
    static simd::vector<T, N> load_simd(const auto& p, auto index)
    {
        const auto ptr     = p.prop(props::data_ptr<T>) + index;
        const auto aligned = is_aligned<N>(index);

        if constexpr (is_constant_value<decltype(aligned)> && aligned.get())
        {
            return *reinterpret_cast<const simd::vector<T, N>*>(ptr.get());
        }
        else
        {
            simd::vector<T, N> vec;
            std::memcpy(&vec, ptr, sizeof(vec));
            return vec;
        }
    }

    static constexpr T load_scalar(const auto& p, auto indices)
    {
        return *(p.prop(props::data_ptr<T>) + indices);
    }
};

template <typename T>
struct memory_mixin;

template <typename T>
using memory = properties<memory_mixin<T>::option, props::data_ptr<T>, props::alignment>;

namespace props
{
template <typename T>
constexpr auto memory_base = tag_spec{ type_code_v<memory<T>>, options{ tag_v<struct memory_tag> } };
};

template <typename T>
struct memory_mixin
{
    using value_type = T;
    using util       = memory_util<value_type>;

    enum class Direction
    {
        RowMajor,
        ColMajor
    };

    static constexpr auto size_of       = cv<sizeof(T)>;
    static constexpr auto alignment_max = cv<alignof(simd::vector<T, 16>)>;

    template <typename... Bases>
    struct mixin : Bases...[0]
    {
        using base = Bases...[0];

        using base::base;

        template <size_t N>
        constexpr auto is_aligned() const
        {
            return util::is_aligned<N>(*this);
        }

        template <size_t N>
        constexpr auto is_aligned(auto offset) const
        {
            return util::template is_aligned<N>(*this, offset);
        }

        constexpr auto new_alignment(auto offset) const
        {
            return util::new_alignment(*this, offset);
        }

        constexpr auto increment(auto offset) const
        {
            return util::increment(*this, offset);
        }

        constexpr auto next(auto steps) const
        {
            return util::next(*this, steps);
        }

        template <size_t N>
        simd::vector<value_type, N> load_simd(auto index) const
        {
            return util::template load_simd<N>(*this, index);
        }

        value_type load_scalar(auto index) const
        {
            return util::load_scalar(*this, index);
        }
    };

    template <typename... Bases>
    struct bounded_mixin : mixin<Bases...>
    {
        using mixin<Bases...>::mixin;

        constexpr auto slice(auto offset, auto length) const
        {
            tagged_value_assert(offset + length <= this->prop(props::length), "Slice out of bounds in memory view");

            const auto new_ptr       = this->prop(props::data_ptr<T>) + offset;
            const auto new_alignment = this->prop(props::alignment) + (offset * size_of) % alignment_max;

            return Bases...[0] ::properties_base_t::make(new_ptr, new_alignment, length);
        }

        constexpr auto operator[](auto begin, auto end) const
        {
            return slice(begin, end - begin);
        }
    };

    template <typename... Bases>
    struct block_memory : mixin<Bases...>
    {
        using mixin<Bases...>::mixin;

        constexpr auto block_size() const
        {
            return this->prop(props::rows) * this->prop(props::cols);
        }

        constexpr auto pointer_offset(auto row_offset, auto col_offset) const
        {
            // @TODO re-enable bounds checks
            // tagged_value_assert(row_offset < this->prop(props::rows), "Row offset out of bounds in block memory view");
            // tagged_value_assert(col_offset < this->prop(props::cols), "Column offset out of bounds in block memory view");

            return row_offset * this->prop(props::row_stride) + col_offset * this->prop(props::col_stride);
        }

        constexpr auto slice(auto row_offset, auto col_offset, auto rows, auto cols) const
        {
            tagged_value_assert(row_offset + rows <= this->prop(props::rows), "Row slice out of bounds in block memory view");
            tagged_value_assert(col_offset + cols <= this->prop(props::cols), "Column slice out of bounds in block memory view");

            const auto memory_increment = this->pointer_offset(row_offset, col_offset);
            const auto new_ptr          = this->prop(props::data_ptr<T>) + memory_increment;
            const auto new_alignment    = this->prop(props::alignment) + (memory_increment * size_of) % alignment_max;

            return Bases...[0] ::properties_base_t::make(new_ptr, new_alignment, this->prop(props::alignment), rows, cols, this->prop(props::row_stride), this->prop(props::col_stride));
        }

        constexpr auto operator[](auto row, auto col) const
        {
            if constexpr (is_row_span<decltype(row)> || is_col_span<decltype(col)>)
            {
                return slice(row[props::row_offset], col[props::col_offset], row[props::rows], col[props::cols]);
            }
            else if constexpr (simd::is_block<decltype(unwrap_value(row))> || simd::is_block<decltype(unwrap_value(col))>)
            {
                // @TODO dont unwrap?
                const auto offset = unwrap_value(this->pointer_offset(row, col));
                auto values       = simd::gather_load<offset.size()>((T const*)this->prop(props::data_ptr<T>), offset.raw());

                using result_t = simd::block<value_type, offset.rows, offset.cols, offset.storage_axis>;
                return result_t{ values };
            }
            else
            {
                auto new_ptr = this->prop(props::data_ptr<T>) + this->pointer_offset(row, col);
                return *new_ptr;
            }
        }

        constexpr auto load_scalar(auto row_offset, auto col_offset) const
        {
            return this->operator[](row_offset, col_offset);
        }

        // Utility function to handle SIMD loading with different strides
        template <typename ResultType, size_t TotalValues>
        static auto load_simd_with_stride(auto ptr, auto is_aligned, auto stride) -> ResultType
        {
            if (stride == 0)
            {
                return simd::vector_filled<TotalValues>(*ptr);
            }

            if (stride == 1)
            {
                if (is_aligned)
                {
                    // Perfect alignment - hint to compiler for movaps on Intel
                    auto aligned_ptr = __builtin_assume_aligned(ptr.get(), alignof(ResultType));
                    return *reinterpret_cast<const ResultType*>(aligned_ptr);
                }
                else
                {
                    return *reinterpret_cast<const ResultType*>(ptr.get());
                }
            }

            // Optimized strided loads using platform intrinsics
            static_assert(is_constant_value<decltype(stride)>);
            if constexpr (is_constant_value<decltype(stride)>)
            {
                constexpr auto stride_val = stride.get();
                if constexpr (stride_val == 2 && std::is_same_v<ResultType, simd::vector<float, TotalValues>>)
                {
                    return strided_load_2<TotalValues>(ptr.get());
                }
                else if constexpr (stride_val == 3 && std::is_same_v<ResultType, simd::vector<float, TotalValues>>)
                {
                    return strided_load_3<TotalValues>(ptr.get());
                }
                else if constexpr (stride_val == 4 && std::is_same_v<ResultType, simd::vector<float, TotalValues>>)
                {
                    return strided_load_4<TotalValues>(ptr.get());
                }
                else
                {
                    // Generic fallback for other strides
                    ResultType result;
                    for (size_t i = 0; i < TotalValues; ++i)
                    {
                        result[i] = ptr.get()[i * stride_val];
                    }
                    return result;
                }
            }
            else
            {
                // Runtime stride fallback
                ResultType result;
                for (size_t i = 0; i < TotalValues; ++i)
                {
                    result[i] = ptr.get()[i * stride.get()];
                }
                return result;
            }
        }

        template <size_t Rows, size_t Cols>
        constexpr auto load_simd(auto row_offset, auto col_offset) const -> simd::block<value_type, Rows, Cols, axis::col>
        {
            using result_t              = simd::block<value_type, Rows, Cols, axis::col>;
            constexpr auto total_values = Rows * Cols;

            constexpr auto row_is_power_of_2 = (Rows & (Rows - 1)) == 0;
            constexpr auto col_is_power_of_2 = (Cols & (Cols - 1)) == 0;
            static_assert(row_is_power_of_2 && col_is_power_of_2, "Rows and Cols must be powers of two for SIMD loading");
            tagged_value_assert(row_offset + Rows <= this->prop(props::rows), "Row slice out of bounds in block memory view");
            tagged_value_assert(col_offset + Cols <= this->prop(props::cols), "Column slice out of bounds in block memory view");

            const auto row_stride = this->prop(props::row_stride);
            const auto col_stride = this->prop(props::col_stride);

            // Check for broadcast cases
            const bool row_broadcast = row_stride == 0;
            const bool col_broadcast = col_stride == 0;

            if (row_broadcast && col_broadcast)
            {
                // Both axes broadcast: fill entire block with single scalar
                const auto memory_increment = this->pointer_offset(row_offset, col_offset);
                const auto new_ptr          = this->prop(props::data_ptr<T>) + memory_increment;
                const auto scalar_value     = *new_ptr.get();

                return result_t(simd::vector_filled<total_values>(scalar_value));
            }
            else if (row_broadcast && Rows > 1)
            {
                // Row broadcast: same row repeated for all rows
                // Load the single row directly (can't use recursive load_simd with row_stride=0)
                simd::vector<T, total_values> broadcasted;
                for (size_t c = 0; c < Cols; ++c)
                {
                    const auto col_offset_val   = col_offset + c;
                    const auto memory_increment = this->pointer_offset(row_offset, col_offset_val);
                    const auto ptr              = this->prop(props::data_ptr<T>) + memory_increment;
                    const T value               = *ptr;

                    // Replicate this value for all rows in this column
                    for (size_t r = 0; r < Rows; ++r)
                    {
                        broadcasted[c * Rows + r] = value;
                    }
                }
                return result_t(broadcasted);
            }
            else if (col_broadcast && Cols > 1)
            {
                // Column broadcast: same column repeated for all columns
                // Load the single column directly
                simd::vector<T, total_values> broadcasted;
                for (size_t c = 0; c < Cols; ++c)
                {
                    for (size_t r = 0; r < Rows; ++r)
                    {
                        const auto row_offset_val   = row_offset + r;
                        const auto memory_increment = this->pointer_offset(row_offset_val, col_offset);
                        const auto ptr              = this->prop(props::data_ptr<T>) + memory_increment;
                        broadcasted[c * Rows + r]   = *ptr;
                    }
                }
                return result_t(broadcasted);
            }
            else if ((row_broadcast && Rows == 1) || (col_broadcast && Cols == 1))
            {
                // Single dimension broadcast: repeat single element across all positions
                const auto memory_increment = this->pointer_offset(row_offset, col_offset);
                const auto new_ptr          = this->prop(props::data_ptr<T>) + memory_increment;
                const auto scalar_value     = *new_ptr.get();
                return result_t(simd::vector_filled<total_values>(scalar_value));
            }

            // Handle 1D cases (row or column vectors) with strided loading
            if constexpr (Rows == 1 || Cols == 1)
            {
                const auto memory_increment = this->pointer_offset(row_offset, col_offset);
                const auto new_ptr          = this->prop(props::data_ptr<T>) + memory_increment;

                const auto new_alignment         = this->prop(props::alignment) + (memory_increment * size_of);
                const auto new_alignment_wrapped = new_alignment % cv<alignof(result_t)>;
                const auto is_aligned            = new_alignment_wrapped == cv<0>;

                // Choose stride based on layout direction
                if constexpr (Cols > 1)
                {
                    return result_t(load_simd_with_stride<simd::vector<value_type, total_values>, total_values>(new_ptr, is_aligned, this->prop(props::col_stride)));
                }
                else
                {
                    return result_t(load_simd_with_stride<simd::vector<value_type, total_values>, total_values>(new_ptr, is_aligned, this->prop(props::row_stride)));
                }
            }
            else
            {
                // Handle 2D blocks - Normal 2D case: no broadcasting
                // Need to transpose for column-major storage
                simd::vector<value_type, total_values> result_vec;

                // Load data in column-major order
                for (size_t c = 0; c < Cols; ++c)
                {
                    for (size_t r = 0; r < Rows; ++r)
                    {
                        const auto memory_increment = this->pointer_offset(row_offset + r, col_offset + c);
                        const auto ptr              = this->prop(props::data_ptr<T>) + memory_increment;
                        result_vec[c * Rows + r]    = *ptr;
                    }
                }

                return result_t(result_vec);
            }
        }
    };

    template <typename... Bases>
    struct properties_block_memory : mixin<Bases...>
    {
        using properties_spec = value_type::properties_base;

        // static constexpr auto property_row_counts =

        constexpr auto pointer_offset(auto row_offset, auto col_offset, auto prop) const
        {
            tagged_value_assert(row_offset < this->prop(props::rows), "Row offset out of bounds in block memory view");
            tagged_value_assert(col_offset < this->prop(props::cols), "Column offset out of bounds in block memory view");

            return row_offset * this->prop(props::row_stride) + col_offset * this->prop(props::col_stride);
        }
    };

    static constexpr auto option         = mixin_option_v<mixin>;
    static constexpr auto bounded_option = mixin_option_v<bounded_mixin>;
    static constexpr auto block_option   = mixin_option_v<block_memory>;
};

template <typename T>
using bounded_memory = properties<memory_mixin<T>::bounded_option, props::data_ptr<T>, props::alignment, props::length>;

using util = memory_util<float>;

// TESTING
constexpr std::array<float, 8> arr{ 0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f };
constexpr auto mem = memory<float>::make(cv<&arr[0]>, cv<0>);
static_assert(mem.template is_aligned<4>(cv<0>) == true);
static_assert(util::new_alignment(mem, cv<1>) == 4);
static_assert(util::is_aligned<4>(mem, cv<0>) == true);
static_assert(util::is_aligned<4>(mem, cv<4>) == true);
static_assert(util::is_aligned<4>(mem, cv<1>) == false);
static_assert(is_constant_value<decltype(util::is_aligned<4>(mem, cv<0>))>);
constexpr auto mem_incremented = mem.increment(cv<1>);
static_assert(mem_incremented.prop(props::data_ptr<float>) == cv<&arr[1]>);
static_assert(mem_incremented.prop(props::alignment) == 4);

using memory_prop                         = property<props::memory_base<float>>;
constexpr auto memory_prop_construct_test = memory_prop::make(mem);

constexpr auto arr_mem = bounded_memory<float>::make(cv<&arr[0]>, cv<0>, cv<8>);
static_assert(arr_mem.slice(cv<4>, cv<2>).prop(props::alignment) == 0);
static_assert(arr_mem.slice(cv<5>, cv<2>).prop(props::alignment) == 4);
static_assert(is_constant_value<decltype(arr_mem.slice(cv<5>, cv<2>).prop(props::alignment))>);
static_assert(arr_mem.slice(cv<5>, cv<2>).prop(props::alignment) == 4);
static_assert(arr_mem.slice(cv<1>, cv<4>).slice(cv<3>, cv<1>).prop(props::alignment) == 16);
static_assert(arr_mem[cv<2>, cv<4>].prop(props::length) == 2u);

constexpr auto arr_mem_2 = arr_mem.slice(cv<3>, cv<4>);
static_assert(arr_mem_2.prop(props::data_ptr<float>) == cv<&arr[3]>);
static_assert(arr_mem_2.prop(props::length) == 4u);
static_assert(arr_mem_2.prop(props::alignment) == 3u * 4u);

template <typename T>
using block_memory = properties<memory_mixin<T>::block_option, props::data_ptr<T>, props::alignment, props::rows, props::cols, props::row_stride, props::col_stride>;

constexpr auto block_test = block_memory<float>::make(cv<&arr[0]>, cv<0>, cv<4>, cv<2>, cv<4>, cv<1>);
static_assert(block_test.prop(props::data_ptr<float>) == cv<&arr[0]>);
static_assert(block_test.prop(props::alignment) == 0);
static_assert(block_test.prop(props::rows) == 4u);
static_assert(block_test.prop(props::cols) == 2u);
static_assert(block_test.prop(props::row_stride) == 4u);
static_assert(block_test.prop(props::col_stride) == 1u);
static_assert(block_test.block_size() == 8u);

template <typename T, auto Getter>
struct math_ops_base
{
    // using value_t = decltype(Getter(std::declval<const T*>()));

    // Binary arithmetic operators
    constexpr decltype(auto) operator+(const T& other) const
    {
        return T{ (*this) + Getter(&other) };
    }
    constexpr decltype(auto) operator+(const auto& other) const
    {
        return T{ Getter(static_cast<const T*>(this)) + other };
    }

    constexpr decltype(auto) operator-(const T& other) const
    {
        return T{ (*this) - Getter(&other) };
    }
    constexpr decltype(auto) operator-(const auto& other) const
    {
        return T{ Getter(static_cast<const T*>(this)) - other };
    }

    constexpr decltype(auto) operator*(const T& other) const
    {
        return T{ (*this) * Getter(&other) };
    }
    constexpr decltype(auto) operator*(const auto& other) const
    {
        return T{ Getter(static_cast<const T*>(this)) * other };
    }

    constexpr decltype(auto) operator/(const T& other) const
    {
        return T{ (*this) / Getter(&other) };
    }
    constexpr decltype(auto) operator/(const auto& other) const
    {
        return T{ Getter(static_cast<const T*>(this)) / other };
    }

    constexpr decltype(auto) operator%(const T& other) const
    {
        return T{ (*this) % Getter(&other) };
    }
    constexpr decltype(auto) operator%(const auto& other) const
    {
        return T{ Getter(static_cast<const T*>(this)) % other };
    }

    // Unary operators
    constexpr decltype(auto) operator-() const
    {
        return T{ -Getter(static_cast<const T*>(this)) };
    }
    constexpr decltype(auto) operator+() const
    {
        return T{ +Getter(static_cast<const T*>(this)) };
    }

    constexpr decltype(auto) operator+=(const T& value) const
    {
        return (*this) += Getter(value);
    }
    constexpr decltype(auto) operator+=(const auto& value) const
    {
        const auto ptr = static_cast<const T&>(this);
        Getter()       = Getter() + value;
        return *ptr;
    };

    constexpr decltype(auto) operator-=(const T& value) const
    {
        return (*this) -= Getter(value);
    }
    constexpr decltype(auto) operator-=(const auto& value) const
    {
        const auto ptr = static_cast<const T&>(this);
        Getter()       = Getter() - value;
        return *ptr;
    };

    constexpr decltype(auto) operator*=(const T& value) const
    {
        return (*this) *= Getter(value);
    }
    constexpr decltype(auto) operator*=(const auto& value) const
    {
        const auto ptr = static_cast<const T&>(this);
        Getter()       = Getter() * value;
        return *ptr;
    };

    constexpr decltype(auto) operator/=(const T& value) const
    {
        return (*this) /= Getter(value);
    }
    constexpr decltype(auto) operator/=(const auto& value) const
    {
        const auto ptr = static_cast<const T*>(this);
        Getter()       = Getter() / value;
        return *ptr;
    };
};

template <typename T, size_t Rows, size_t Cols>
struct block_value : math_ops_base<
                         block_value<T, Rows, Cols>,
                         [](const auto* ptr)
                         {
                             return ptr->value;
                         }>
{
    static constexpr size_t vector_size = Rows * Cols;
    using storage_t                     = simd::vector<T, vector_size>;

    static constexpr size_t rows = Rows;
    static constexpr size_t cols = Cols;

    alignas(alignof(storage_t)) storage_t value;

    // Constructors, operators, etc.
    block_value() = delete;

    constexpr block_value(storage_t value) : value{ value }
    {
    }

    template <typename... Args>
        requires(sizeof...(Args) == vector_size && (std::same_as<T, Args> && ...))
    constexpr block_value(Args... rest) : value{ rest... }
    {
    }

    template <typename... RowBlocks>
        requires(sizeof...(RowBlocks) == Rows) && (std::same_as<block_value<T, 1, Cols>, RowBlocks> && ...)
    constexpr block_value(RowBlocks... rs) : value{ rs.value... }
    {
    }
};

namespace _testing
{
using block_value_2x2 = block_value<double, 2, 2>;
constexpr block_value_2x2 a{ 4.0, 1.0, 2.0, 3.0 };
constexpr block_value_2x2 b{ 4.0, 1.0, 2.0, 3.0 };
constexpr auto addb = a + b;
constexpr auto subb = a - b;
constexpr auto mulb = a * b;
constexpr auto divi = a / b;
} // namespace _testing

template <typename T>
using aligned_ptr = T*;

template <typename T, typename P, auto... ConstValue>
concept is_kind_of = std::is_same_v<T, typename P::template base_impl<ConstValue...>>;

using float_block_props = properties<props::data_ptr<float>, props::size, props::row_stride, props::col_stride>;

// block<32, 32> b;
// auto iter = b.iterator<4, 1>();

// template <is_kind_of<float_block_props> PropertyImpl, size_t BlockRows = 1, size_t BlockCols = 1>

namespace props
{
// @TODO: can we do smaller than size_t?
constexpr auto step_size = tag_spec{ type_code_v<u32>, options{ tag_v<struct step_size_tag> } };
}; // namespace props

template <typename T>
struct memory_iterator : properties<props::data_ptr<T>, props::step_size, props::alignment>
{
    using base_t = memory<T>;

    template <typename... ConstValues>
    struct impl : base_t::template base_impl<ConstValues...>
    {
        using b = base_t::template base_impl<ConstValues...>;
        using b::b;

        constexpr auto next() const
        {
            const auto ptr        = this->prop(props::data_ptr<T>);
            const auto step_bytes = this->prop(props::length) * base_t::size_of;
            const auto alignment  = (this->prop(props::alignment) + step_bytes) % base_t::alignment_of;

            return memory_iterator::make(ptr + step_bytes, this->prop(props::step_size), alignment);
        }

        template <size_t N>
        constexpr bool get() const
        {
            return load_simd<N>(cv<0>);
        }

        constexpr bool operator==(const auto& other) const
        {
            return this->prop(props::data_ptr<T>) == other.prop(props::data_ptr<T>);
        }
    };

    template <typename... Values>
    static constexpr auto make(Values&&... values)
    {
        return base_t::template make_derived<impl>(std::forward<Values>(values)...);
    }
};

// Convenience factory
// template <typename T, typename R, typename C>
// auto makeBlockView(T* data, R rows, C cols)
// {
//     const auto ext = has_size::make(rows, cols);
//     return BlockView<T, decltype(ext)>(data, ext);
// }

// // --- ScalarView (broadcast constant) ---

// template <typename T>
// struct ScalarView
// {
//     using value_type = T;
//     T value;

//     constexpr ScalarView(T v) : value(v) {}

//     constexpr auto extents() const { return has_size::make(cv<1>, cv<1>); }
//     constexpr T operator()(size_t, size_t) const { return value; }
//     constexpr size_t rows() const { return 1; }
//     constexpr size_t cols() const { return 1; }
//     constexpr const T* data() const { return &value; }
//     constexpr ScalarView subview(size_t = 0, size_t = 0, size_t = 0, size_t = 0) const { return *this; }

//     constexpr ScalarView operator-() const { return ScalarView(-value); }
//     constexpr ScalarView operator+() const { return *this; }

//     // Binary operators using kernels
//     constexpr auto operator+(const ScalarView& other) const { return kernels::add(*this, other); }
//     constexpr auto operator-(const ScalarView& other) const { return kernels::sub(*this, other); }
//     constexpr auto operator*(const ScalarView& other) const { return kernels::mul(*this, other); }
//     constexpr auto operator/(const ScalarView& other) const { return kernels::div(*this, other); }

//     template <typename CastT>
//     constexpr auto as() const
//     {
//         return ScalarView<CastT>(static_cast<CastT>(value));
//     }

//     // SIMD row access: returns kfr::simd<T, Width> filled with value
//     template <typename I, size_t Width>
//     simd<T, Width> operator()(I, auto) const
//     {
//         return simd<T, Width>(value);
//     }
// };

// constexpr auto operator"" _s(long double x) { return ScalarView<long double>(static_cast<long double>(x)); }

// --- Expression View (lazy evaluation) ---

// Step: 0, 1, 2..N
// Mul:

template <typename T>
constexpr auto counted(T const& tuple, auto... values)
{
    return std::make_tuple(values...)
           | std::transform(
               [&](const auto& value)
               {
                   return std::ranges::count(tuple, value);
               });
}

enum class FDStepType : size_t
{
    Constant,
    Linear,
    Polynomial,
    Composite
};

template <typename ValueT, FDStepType StepType>
struct FiniteDifferenceStep
{
    using value_type                = ValueT;
    static constexpr auto step_type = StepType;
};

// Represents constant sequence: [c, c, c, ...]
template <typename ValueT>
struct ConstantStep : FiniteDifferenceStep<ValueT, FDStepType::Constant>
{
    ValueT value; // The constant value
};

// Represents linear sequence: [start, start+step, start+2*step, ...]
template <typename ValueT>
struct LinearStep : FiniteDifferenceStep<ValueT, FDStepType::Linear>
{
    ValueT start; // Starting value
    ValueT step; // Common difference
};

// Represents degree N polynomial sequence
// For degree N polynomial: a_N * n^N + a_(N-1) * n^(N-1) + ... + a_1 * n + a_0
template <typename ValueT, size_t N>
struct PolynomialStep : FiniteDifferenceStep<ValueT, FDStepType::Polynomial>
{
    static constexpr size_t degree = N;
    std::array<ValueT, N + 1> coeffs; // coeffs[i] = coefficient of n^i

    // Constructor for easy initialization
    template <typename... Args>
    constexpr PolynomialStep(Args&&... args) : coeffs{ std::forward<Args>(args)... }
    {
    }
};

template <typename ValueT, size_t M, size_t N>
constexpr auto add_polynomials(const PolynomialStep<ValueT, M>& a, const PolynomialStep<ValueT, N>& b)
{
    constexpr size_t result_degree = std::max(M, N);
    PolynomialStep<ValueT, result_degree> result{};

    // Add corresponding coefficients
    for (size_t i = 0; i <= std::min(M, N); ++i)
    {
        result.coeffs[i] = a.coeffs[i] + b.coeffs[i];
    }

    // Copy remaining coefficients from the higher degree polynomial
    if constexpr (M > N)
    {
        for (size_t i = N + 1; i <= M; ++i)
        {
            result.coeffs[i] = a.coeffs[i];
        }
    }
    else if constexpr (N > M)
    {
        for (size_t i = M + 1; i <= N; ++i)
        {
            result.coeffs[i] = b.coeffs[i];
        }
    }

    return result;
}

template <typename ValueT, size_t M, size_t N>
constexpr auto multiply_polynomials(const PolynomialStep<ValueT, M>& a, const PolynomialStep<ValueT, N>& b)
{
    constexpr size_t result_degree = M + N;
    PolynomialStep<ValueT, result_degree> result{};

    // Multiply polynomials: (Σa_i*x^i) * (Σb_j*x^j) = Σ(Σa_i*b_j)*x^(i+j)
    for (size_t i = 0; i <= M; ++i)
    {
        for (size_t j = 0; j <= N; ++j)
        {
            result.coeffs[i + j] += a.coeffs[i] * b.coeffs[j];
        }
    }
    return result;
}

// Multiply_Fold_Rules implementation
template <typename A, typename B>
constexpr auto multiply_fold(A a, B b)
{
    static_assert(std::is_same_v<typename A::value_type, typename B::value_type>, "Steps must have the same value_type");
    static_assert(A::step_type <= B::step_type, "Steps should be sorted by priority before merging");

    using ValueType = typename A::value_type;

    if constexpr (A::step_type == FDStepType::Constant)
    {
        if constexpr (B::step_type == FDStepType::Constant)
        {
            // Constant × Constant → Constant(a × b)
            return ConstantStep<ValueType>{ a.value * b.value };
        }

        if constexpr (B::step_type == FDStepType::Linear)
        {
            // Constant × Linear → Linear(constant × start, constant × step)
            return LinearStep<ValueType>{
                a.value * b.start, // new start
                a.value * b.step // scaled step
            };
        }

        if constexpr (B::step_type == FDStepType::Polynomial)
        {
            // Constant × Polynomial<N> → Polynomial<N>(scaled coefficients)
            auto result = b; // Copy the polynomial
            for (auto& coeff : result.coeffs)
            {
                coeff *= a.value;
            }
            return result;
        }
    }

    if constexpr (A::step_type == FDStepType::Linear)
    {
        if constexpr (B::step_type == FDStepType::Linear)
        {
            // Linear × Linear → Polynomial<2> (degree 1 + 1 = 2)
            // (a₁n + b₁) × (a₂n + b₂) = a₁a₂n² + (a₁b₂ + a₂b₁)n + b₁b₂
            return PolynomialStep<ValueType, 2>{
                a.start * b.start, // constant term (b₁ × b₂)
                a.start * b.step + a.step * b.start, // linear term
                a.step * b.step // quadratic term (a₁ × a₂)
            };
        }

        if constexpr (B::step_type == FDStepType::Polynomial)
        {
            // Linear × Polynomial<N> → Polynomial<N+1>
            // Convert linear to polynomial first, then multiply
            PolynomialStep<ValueType, 1> a_poly{ a.start, a.step };
            return multiply_polynomials(a_poly, b);
        }
    }

    if constexpr (A::step_type == FDStepType::Polynomial)
    {
        if constexpr (B::step_type == FDStepType::Polynomial)
        {
            // Polynomial<M> × Polynomial<N> → Polynomial<M+N>
            return multiply_polynomials(a, b);
        }
    }
}

template <typename A, typename B>
constexpr auto add_fold(A a, B b)
{
    static_assert(std::is_same_v<typename A::value_type, typename B::value_type>, "Steps must have the same value_type");
    static_assert(A::step_type <= B::step_type, "Steps should be sorted by priority before merging");

    using ValueType = typename A::value_type;

    if constexpr (A::step_type == FDStepType::Constant)
    {
        if constexpr (B::step_type == FDStepType::Constant)
        {
            // Constant + Constant → Constant(a + b)
            return ConstantStep<ValueType>{ a.value + b.value };
        }

        if constexpr (B::step_type == FDStepType::Linear)
        {
            // Constant + Linear → Linear(constant + start, step)
            return LinearStep<ValueType>{
                a.value + b.start, // add constant to start
                b.step // step unchanged
            };
        }

        if constexpr (B::step_type == FDStepType::Polynomial)
        {
            // Constant + Polynomial<N> → Polynomial<N>(add to constant term)
            auto result = b; // Copy the polynomial
            result.coeffs[0] += a.value; // Add constant to constant term
            return result;
        }
    }

    if constexpr (A::step_type == FDStepType::Linear)
    {
        if constexpr (B::step_type == FDStepType::Linear)
        {
            // Linear + Linear → Linear(start₁ + start₂, step₁ + step₂)
            return LinearStep<ValueType>{
                a.start + b.start, // add starting values
                a.step + b.step // add steps
            };
        }

        if constexpr (B::step_type == FDStepType::Polynomial)
        {
            // Linear + Polynomial<N> → Polynomial<max(1,N)>
            // Convert linear to polynomial first, then add
            if constexpr (B::degree == 0)
            {
                // This shouldn't happen due to sorting, but handle it
                PolynomialStep<ValueType, 1> result{ a.start, a.step };
                result.coeffs[0] += b.coeffs[0];
                return result;
            }
            else
            {
                PolynomialStep<ValueType, 1> a_poly{ a.start, a.step };
                return add_polynomials(a_poly, b);
            }
        }
    }

    if constexpr (A::step_type == FDStepType::Polynomial)
    {
        if constexpr (B::step_type == FDStepType::Polynomial)
        {
            // Polynomial<M> + Polynomial<N> → Polynomial<max(M,N)>
            return add_polynomials(a, b);
        }
    }
}

template <axis axis_v, typename... Coefficients>
struct polynomial
{
    using ValueT               = std::common_type_t<decltype(unwrap_value(std::declval<Coefficients>()))...>;
    static constexpr auto axis = axis_v;

    std::tuple<Coefficients...> coefficients;
    static constexpr size_t degree_val = sizeof...(Coefficients) - 1;
    constexpr size_t degree() const
    {
        return degree_val;
    }

    // Constructor
    template <typename... Args>
    constexpr polynomial(auto, Args&&... args) : coefficients{ std::forward<Args>(args)... }
    {
    }

    template <typename... TupleArgs>
    constexpr polynomial(auto, const std::tuple<TupleArgs...>& tuple_args)
        : polynomial(
              std::apply(
                  [](auto&&... args)
                  {
                      return std::make_index_sequence<sizeof...(args)>{};
                  },
                  tuple_args),
              tuple_args)
    {
    }

    // Evaluate polynomial at given index
    template <typename TimeCursor, typename VoiceCursor>
    constexpr ValueT operator()(TimeCursor time_i, VoiceCursor voice_i) const
    {
        if constexpr (axis_v == axis::row)
        {
            return evaluate_impl(time_i, std::index_sequence_for<Coefficients...>{});
        }
        else
        {
            return evaluate_impl(voice_i, std::index_sequence_for<Coefficients...>{});
        }
    }

    // template <typename... TupleArgs, size_t... Is>
    // constexpr polynomial(std::index_sequence<Is...>, const std::tuple<TupleArgs...>& tuple_args) : coefficients{ std::get<Is>(tuple_args)... }
    // {
    // }

    // template <typename Rows, typename Cols>
    // constexpr auto offset(Rows rows, Cols cols)
    // {

    // }

    template <typename Index, size_t... Is>
    constexpr ValueT evaluate_impl(Index index, std::index_sequence<Is...>) const
    {
        auto evaluate_term = [&]<size_t I>()
        {
            ValueT index_power = ValueT{ 1 };
            for (size_t i = 0; i < I; ++i)
            {
                index_power *= static_cast<ValueT>(index);
            }
            return unwrap_value(std::get<I>(coefficients)) * index_power;
        };

        return (evaluate_term.template operator()<Is>() + ...);
    }

    template <size_t Count, typename Index, size_t... Is>
    constexpr auto evaluate_impl_simd(Index start_index, std::index_sequence<Is...>) const -> simd::vector<ValueT, Count>
    {
        // Create a vector of indices: [start_index, start_index+1, ..., start_index+Count-1]
        const auto indices = static_cast<ValueT>(start_index) + simd::steps_v<ValueT, Count>;

        // Initialize result to zero
        simd::vector<ValueT, Count> result = simd::vector_filled<Count>(ValueT{ 0 });

        // Evaluate each term of the polynomial using SIMD
        auto evaluate_term_simd = [&]<size_t I>() -> simd::vector<ValueT, Count>
        {
            if constexpr (I == 0)
            {
                // x^0 = 1, just broadcast the coefficient
                return simd::vector_filled<Count>(unwrap_value(std::get<I>(coefficients)));
            }
            else
            {
                // Compute x^I using repeated multiplication
                simd::vector<ValueT, Count> index_power = indices;
                for (size_t i = 1; i < I; ++i)
                {
                    index_power = index_power * indices;
                }
                // Multiply by coefficient
                return index_power * simd::vector_filled<Count>(unwrap_value(std::get<I>(coefficients)));
            }
        };

        // Sum all terms using fold expression
        ((result = result + evaluate_term_simd.template operator()<Is>()), ...);

        return result;
    }

    template <typename... OtherCoefficients>
    friend constexpr bool operator==(const polynomial& self, const polynomial<axis_v, OtherCoefficients...>& other)
    {
        if constexpr (sizeof...(Coefficients) != std::tuple_size_v<decltype(other.coefficients)>)
        {
            return false;
        }

        return std::apply(
            [](auto... args)
            {
                return (args && ...);
            },
            apply_elementwise(
                [](auto a, auto b)
                {
                    return a == b;
                },
                self.coefficients,
                other.coefficients));
    }

    // Coefficient access
    template <size_t I>
    constexpr ValueT operator[](size_t) const
    {
        return std::get<I>(coefficients);
    }

    constexpr ValueT operator[](size_t i) const
    {
        return get_coefficient_at(i, std::make_index_sequence<sizeof...(Coefficients)>{});
    }

    // Polynomial arithmetic operations
    template <typename... OtherCoefficients>
    constexpr auto operator+(const polynomial<axis_v, OtherCoefficients...>& other) const
    {
        return add(*this, other);
    }

    template <typename... OtherCoefficients>
    constexpr auto operator-(const polynomial<axis_v, OtherCoefficients...>& other) const
    {
        return sub(*this, other);
    }

    template <typename... OtherCoefficients>
    constexpr auto operator*(const polynomial<axis_v, OtherCoefficients...>& other) const
    {
        return mul(*this, other);
    }

    template <size_t Rows, size_t Cols>
    constexpr auto load_simd(auto row_offset, auto col_offset) const -> simd::block<ValueT, Rows, Cols, axis::col>
    {
        if constexpr (axis_v == axis::row)
        {
            // Polynomial varies along rows: evaluate using SIMD and then arrange appropriately
            // Compute polynomial values for all rows at once
            auto row_values = evaluate_impl_simd<Rows>(row_offset, std::index_sequence_for<Coefficients...>{});

            // Create a simd::block where each row has the same value across all columns
            // We need to create a pattern where row_values[i] is repeated for all columns in row i
            simd::vector<ValueT, Rows * Cols> result;

            // Fill in column-major order (since output is axis::col)
            for (size_t col = 0; col < Cols; ++col)
            {
                for (size_t row = 0; row < Rows; ++row)
                {
                    result[col * Rows + row] = row_values[row];
                }
            }

            return simd::block<ValueT, Rows, Cols, axis::col>(result);
        }
        else
        {
            // Polynomial varies along columns (native case for axis::col output)
            // This is the most efficient path: values vary by column, broadcast along rows

            // Use SIMD evaluation to compute all column values at once
            auto col_values = evaluate_impl_simd<Cols>(col_offset, std::index_sequence_for<Coefficients...>{});

            // Use simd::vector_filled to broadcast the column values across all rows
            // This creates a pattern where each column value is repeated Rows times
            auto broadcast_vec = simd::vector_filled<Rows * Cols, Cols, ValueT>(col_values);

            return simd::block<ValueT, Rows, Cols, axis::col>(broadcast_vec);
        }
    }

private:
    template <size_t... Is>
    constexpr ValueT get_coefficient_at(size_t i, std::index_sequence<Is...>) const
    {
        ValueT result = ValueT{};
        ((Is == i ? result = std::get<Is>(coefficients) : ValueT{}), ...);
        return result;
    }
};

// Deduction guides for polynomial
template <typename Axis, typename... Args>
polynomial(Axis, Args...) -> polynomial<Axis::const_value, Args...>;

template <typename Axis, typename... Args>
polynomial(Axis, std::tuple<Args...>) -> polynomial<Axis::const_value, Args...>;

template <typename T>
concept is_tuple = requires(T t) {
    { std::tuple_size<T>::value } -> std::convertible_to<std::size_t>;
};

template <typename T>
concept not_tuple = !is_tuple<T>;

namespace props
{
template <typename Polynomial>
constexpr auto polynomial = tag_spec{ type_code_v<Polynomial>, options{ tag_v<struct polynomial_tag> } };
};

template <typename T>
using polynomial_block = properties<props::polynomial<T>, props::alignment, props::rows, props::cols>;

// // template <typename... Coefficients>
// // struct TimePolynomial : polynomial<axis::row, Coefficients...>
// // {
// //     using base = polynomial<axis::row, Coefficients...>;

// //     using base::base;
// // };

// // template <not_tuple... Args>
// // TimePolynomial(Args...) -> TimePolynomial<Args...>;

// // template <typename... Args>
// // TimePolynomial(std::tuple<Args...>) -> TimePolynomial<Args...>;

// // template <typename... Coefficients>
// // struct VoicePolynomial : polynomial<axis::col, Coefficients...>
// // {
// //     using base = polynomial<axis::col, Coefficients...>;
// //     using base::base;
// // };

// // template <not_tuple... Args>
// // VoicePolynomial(Args...) -> VoicePolynomial<Args...>;

// // template <typename... Args>
// // VoicePolynomial(std::tuple<Args...>) -> VoicePolynomial<Args...>;

// // template <typename ValueT>
// // constexpr auto TimeIndex = TimePolynomial{ cv<ValueT{ 0 }>, cv<ValueT{ 1 }> };

// // template <typename ValueT>
// // constexpr auto VoiceIndex = TimePolynomial{ cv<ValueT{ 0 }>, cv<ValueT{ 1 }> };

// // Simple test for load_simd
// // static_assert(
// //     []()
// //     {
// //         constexpr auto poly  = TimePolynomial{ cv<1.0f>, cv<2.0f> }; // 1 + 2*x
// //         constexpr auto block = poly.load_simd<2, 3>(0, 0); // 2x3 block starting at (0,0)

// //         // For a TimePolynomial (axis::row), values vary by row and are broadcast across columns
// //         // Row 0: x=0, so 1 + 2*0 = 1
// //         // Row 1: x=1, so 1 + 2*1 = 3
// //         return block.at(0, 0) == 1.0f && block.at(0, 1) == 1.0f && block.at(0, 2) == 1.0f && block.at(1, 0) == 3.0f && block.at(1, 1) == 3.0f && block.at(1, 2) == 3.0f;
// //     }(),
// //     "load_simd should correctly evaluate polynomial and broadcast");

template <typename PolyA, typename PolyB>
constexpr auto add(PolyA a, PolyB b)
{
    static_assert(PolyA::axis == PolyB::axis, "Polynomials must have the same axis type");

    if constexpr (PolyA::axis == axis::row)
    {
        return polynomial{ cv<axis::row>, add_tuples(a.coefficients, b.coefficients) };
    }
    else if constexpr (PolyA::axis == axis::col)
    {
        return polynomial{ cv<axis::row>, add_tuples(a.coefficients, b.coefficients) };
    }
}

template <typename PolyA, typename PolyB>
constexpr auto sub(PolyA a, PolyB b)
{
    static_assert(PolyA::axis == PolyB::axis, "Polynomials must have the same axis type");

    if constexpr (PolyA::axis == axis::row)
    {
        return polynomial{ cv<axis::row>, sub_tuples(a.coefficients, b.coefficients) };
    }

    if constexpr (PolyA::axis == axis::col)
    {
        return polynomial{ cv<axis::col>, sub_tuples(a.coefficients, b.coefficients) };
    }
}

template <typename PolyA, typename PolyB>
constexpr auto mul(PolyA a, PolyB b)
{
    static_assert(PolyA::axis == PolyB::axis, "Polynomials must have the same axis type");

    if constexpr (PolyA::axis == axis::row)
    {
        return polynomial{ cv<axis::row>, mul_tuples(a.coefficients, b.coefficients) };
    }

    if constexpr (PolyA::axis == axis::col)
    {
        return polynomial{ cv<axis::col>, mul_tuples(a.coefficients, b.coefficients) };
    }
}

// // inline void static_test_3()
// // {
// //     constexpr auto a = TimePolynomial{ cv<1.0f>, cv<2.0f>, cv<3.0f> }; // 1 + 2*x + 3*x^2
// //     constexpr auto b = TimePolynomial{ cv<4.0f>, cv<5.0f>, cv<6.0f> }; // 4 + 5*x + 6*x^2
// //     constexpr auto c = mul(a, b);
// //     (void)c;

// //     // TODO: Fix polynomial multiplication and evaluation - currently broken
// //     // static_assert(c == TimePolynomial{ cv<4.0f>, cv<13.0f>, cv<28.0f>, cv<27.0f>, cv<18.0f> }); // 4 + 13*x + 28*x^2 + 27*x^3 + 18*x^4

// //     // static_assert(c(0, 0) == 4.0); // c(0, 0) = 4
// //     // static_assert(c(1, 0) == 4 + 13 + 28 + 27 + 18); // c(1, 0) = 13
// //     // static_assert(c(2, 0) == 4 + 13 * 2 + 28 * 4 + 27 * 8 + 18 * 16); // c(2, 0) = 28

// //     constexpr auto a1 = TimePolynomial{ cv<1.0f>, cv<2.0f>, cv<3.0f> }; // 1 + 2*x + 3*x^2
// //     constexpr auto b1 = TimePolynomial{ cv<4.0f>, cv<5.0f>, cv<6.0f> }; // 4 + 5*x + 6*x^2
// //     constexpr auto c1 = add(a1, b1);

// //     static_assert(c1 == TimePolynomial{ cv<5.0f>, cv<7.0f>, cv<9.0f> }); // 4 + 13*x + 28*x^2 + 27*x^3 + 18*x^4
// // };

// template <typename Func, typename... Inputs>
// struct ExprView : decltype(maxSizeFromInputs(std::declval<Inputs>()...))
// {
//     using value_type = decltype(std::declval<Func>()(std::declval<typename std::remove_cvref_t<Inputs>::value_type>()...));
//     using SizeT      = decltype(maxSizeFromInputs(std::declval<Inputs>()...));

//     Func func;
//     std::tuple<Inputs...> inputs;

//     constexpr ExprView(Func f, Inputs... ins) : func(std::move(f)), inputs(std::move(ins)...), SizeT{ maxSizeFromInputs(ins...) }
//     {
//     }

//     constexpr auto extents() const
//     {
//         return static_cast<const SizeT&>(*this);
//     }

//     template <typename I, typename J>
//     constexpr value_type operator()(I i, J j) const
//     {
//         return std::apply(
//             [&](const auto&... args)
//             {
//                 return func(args(i, j)...);
//             },
//             inputs);
//     }

//     template <typename I, size_t Width>
//     auto operator()(I row, auto col_start) const
//     {
//         return std::apply(
//             [&](const auto&... args)
//             {
//                 return func(args.template operator()<I, Width>(row, col_start)...);
//             },
//             inputs);
//     }

//     constexpr auto subview(auto rowCount, auto colCount, size_t rowOffset = 0, size_t colOffset = 0) const
//     {
//         auto ext = has_size::make(rowCount, colCount);
//         auto off = has_offset::make(rowOffset, colOffset);
//         return Subview{ *this, ext, off };
//     }
// };

// template <typename FUNC>
// template <MxNView... Args>
// constexpr auto ExprApplier<FUNC>::operator()(Args&&... args) const
// {
//     return ExprView<FUNC, std::remove_cvref_t<Args>...>{ func, std::forward<Args>(args)... };
// }

// // --- Missing concepts and utilities for ResampledView ---

// template <typename T>
// concept IsIntegerLike = std::integral<T> || std::convertible_to<T, size_t>;

// template <size_t Width>
// struct Range
// {
//     static constexpr size_t width = Width;
//     size_t start;
//     constexpr Range(size_t s) : start(s)
//     {
//     }
// };

// template <typename R>
// concept IsRange = requires { R::width; };

// template <typename T>
// constexpr auto valueOf(T x)
// {
//     if constexpr (is_constant_value<T>)
//         return T::const_value;
//     else
//         return x;
// }

// // Add height/width aliases to views - we'll add these as free functions
// template <typename V>
// constexpr auto height(const V& v)
// {
//     return v.rows();
// }

// template <typename V>
// constexpr auto width(const V& v)
// {
//     return v.cols();
// }

// // Factory functions
// template <typename R, typename C>
// constexpr auto extent(R r, C c)
// {
//     return has_size{ r, c };
// }

// template <typename R, typename C>
// constexpr auto offset(R r, C c)
// {
//     return has_offset{ r, c };
// }

// // Compatibility aliases removed to avoid conflicts - use cv<V> directly

// namespace props
// {
// constexpr auto input_rect = tag_spec{ type_code_v<properties<props::size, props::offset>>, options{ tag_v<struct input_rect_tag> } };
// } // namespace props

// // --- ResampledView: Bi-linear interpolation for resampling 2D data ---

// template <MxNView InputView, auto... Cvs>
// struct ResampledView : properties<props::size, props::input_rect, props::fill_range>::base<Cvs...>
// {
//     using value_type = typename InputView::value_type;
//     using base       = properties<props::size, props::input_rect, props::fill_range>::base<Cvs...>;

//     InputView input;

//     constexpr ResampledView(auto view, auto output_size, auto input_rect, auto fill_range) : input{ view }, base{ output_size, input_rect, fill_range }
//     {
//     }

//     template <IsIntegerLike I, IsIntegerLike J>
//     constexpr value_type operator()(I inI, J inJ) const
//     {
//         const auto i         = valueOf(inI);
//         const auto j         = valueOf(inJ);
//         const auto inRowSpan = (*this)[props::input_rect, props::size, props::rows] - 1;
//         const auto inColSpan = (*this)[props::input_rect, props::size, props::cols] - 1;
//         const auto inset     = (*this)[props::fill_range] ? 1 : 0;
//         const float u        = ((*this)[props::size, props::rows] <= 1) ? 0.f : static_cast<float>(i) / ((*this)[props::size, props::rows] - inset);
//         const float v        = ((*this)[props::size, props::cols] <= 1) ? 0.f : static_cast<float>(j) / ((*this)[props::size, props::cols] - inset);
//         const float fi       = u * inRowSpan;
//         const float fj       = v * inColSpan;
//         auto ii              = std::min(static_cast<size_t>(fi), inRowSpan.get());
//         auto jj              = std::min(static_cast<size_t>(fj), inColSpan.get());
//         auto ii1             = std::min(ii + 1, inRowSpan.get());
//         auto jj1             = std::min(jj + 1, inColSpan.get());
//         float ti             = fi - static_cast<float>(ii);
//         float tj             = fj - static_cast<float>(jj);
//         value_type v00       = input(ii + (*this)[props::input_rect, props::offset, props::rows], jj + (*this)[props::input_rect, props::offset, props::cols]);
//         value_type v01       = input(ii + (*this)[props::input_rect, props::offset, props::rows], jj1 + (*this)[props::input_rect, props::offset, props::cols]);
//         value_type v10       = input(ii1 + (*this)[props::input_rect, props::offset, props::rows], jj + (*this)[props::input_rect, props::offset, props::cols]);
//         value_type v11       = input(ii1 + (*this)[props::input_rect, props::offset, props::rows], jj1 + (*this)[props::input_rect, props::offset, props::cols]);
//         value_type vi0       = (1 - tj) * v00 + tj * v01;
//         value_type vi1       = (1 - tj) * v10 + tj * v11;

//         return (1 - ti) * vi0 + ti * vi1;
//     }

//     template <IsIntegerLike I, IsRange R>
//     auto operator()(I, R col) const
//     {
//         using simd_t    = simd<value_type, R::width>;
//         const simd_t is = ramp<value_type, R::width>(col.start);

//         const auto inRowSpan = static_cast<value_type>(this->input_rows() - 1);
//         const auto inColSpan = static_cast<value_type>(this->input_cols() - 1);
//         const auto inset     = this->fill_range() ? 1 : 0;
//         const auto denom     = (this->rows() <= 1) ? 1 : static_cast<value_type>(this->rows() - inset);
//         const auto us        = (this->rows() <= 1) ? 0 : is / denom;
//         const auto fis       = us * inRowSpan;
//         const auto base      = kfr::floor(fis);
//         const auto ti        = fis - base;

//         // Clamp base to valid range
//         simd_t ii, ii1;
//         for (size_t k = 0; k < R::width; ++k)
//         {
//             auto b = static_cast<size_t>(base[k]);
//             ii[k]  = std::min(b, static_cast<size_t>(inRowSpan));
//             ii1[k] = std::min(b + 1, static_cast<size_t>(inRowSpan));
//         }

//         // Scalar y-axis computation
//         const auto v   = (this->cols() <= 1) ? 0.f : static_cast<float>(col.start) / static_cast<float>(this->cols() - inset);
//         const auto fj  = v * inColSpan;
//         const auto jj  = static_cast<size_t>(fj);
//         const auto jj1 = std::min(jj + 1, static_cast<size_t>(inColSpan));
//         const float tj = fj - static_cast<float>(jj);

//         // Vectorized access
//         simd_t v00, v10, v01, v11;
//         for (size_t k = 0; k < R::width; ++k)
//         {
//             v00[k] = input(static_cast<size_t>(ii[k]) + this->input_row_offset(), jj + this->input_col_offset());
//             v10[k] = input(static_cast<size_t>(ii1[k]) + this->input_row_offset(), jj + this->input_col_offset());
//             v01[k] = input(static_cast<size_t>(ii[k]) + this->input_row_offset(), jj1 + this->input_col_offset());
//             v11[k] = input(static_cast<size_t>(ii1[k]) + this->input_row_offset(), jj1 + this->input_col_offset());
//         }
//         simd_t vi0 = (1 - tj) * v00 + tj * v01;
//         simd_t vi1 = (1 - tj) * v10 + tj * v11;
//         return (1 - ti) * vi0 + ti * vi1;
//     }

//     template <typename R, typename C>
//     constexpr auto subview(R rowCount, C colCount, size_t rowOffset = 0, size_t colOffset = 0) const
//     {
//         auto ext = has_size::make(rowCount, colCount);
//         auto off = has_offset::make(rowOffset, colOffset);
//         return Subview{ *this, ext, off };
//     }
// };

// // Deduction guide for ResampledView - use runtime for now to get it working

// template <typename InputBlock, typename... Inputs>
// ResampledView(InputBlock, Inputs...) -> ResampledView<typename std::remove_cvref<InputBlock>::type, unwrap_const_value<Inputs>()...>;

// // --- Block Apply: Write results of a lambda into output view ---

// template <typename F, MxNView Out, MxNView... Inputs>
// void applyBlock(F func, Out& out, const Inputs&... inputs)
// {
//     for (size_t i = 0; i < out.rows(); ++i)
//         for (size_t j = 0; j < out.cols(); ++j)
//             out(i, j) = func(inputs(i, j)...);
// }
