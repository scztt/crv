#pragma once

#include <array>
#include <cmath>
#include <concepts>
#include <mdspan>
#include <tuple>
#include <type_traits>
#include <utility>

#include "compile_time_values.hpp"
#include "type_tools.hpp"
#include "utility.hpp"
#include <cassert>
#include <kfr/all.hpp>
#include <string_view>

#define ASM_MARKER(label) __asm__("# --- MARKER: " label " ---")

template <typename T, size_t Width>
using simd = kfr::vec<T, Width>;

// --- Literal for ScalarView ---

constexpr auto operator"" _u(unsigned long long x) { return static_cast<size_t>(x); }

// --- Range: runtime and compile-time support ---

template <typename Base>
struct row_getter : Base
{
    constexpr auto const rows() const { return this->get(); }
};

template <typename Base>
struct col_getter : Base
{
    constexpr auto const cols() const { return this->get(); }
};

template <typename Base>
struct row_offset_getter : Base
{
    constexpr auto const row_offset() const { return this->get(); }
};

template <typename Base>
struct col_offset_getter : Base
{
    constexpr auto const col_offset() const { return this->get(); }
};

// // clang-format off
namespace props
{

constexpr auto rows       = tag_spec{ type_code_v<size_t>, options{ tag_v<struct row_tag>, mixin_option<row_getter>{} } };
constexpr auto cols       = tag_spec{ type_code_v<size_t>, options{ tag_v<struct col_tag>, mixin_option<col_getter>{} } };
constexpr auto fill_range = tag_spec{ type_code_v<bool>, options{ tag_v<struct fill_range_tag> } };

}; // namespace props
// // clang-format on

using has_rows   = property<props::rows>;
using has_size   = properties<property<props::rows>, property<props::cols>>;
using has_offset = properties<property<props::rows>, property<props::cols>>;

constexpr auto row = has_rows::make(cv<10>);
static_assert(row.get() == 10);
static_assert(row.rows() == 10);

static_assert(is_aggregate_value<has_size>);

constexpr auto size = has_size::make(cv<0>, cv<1>);
constexpr auto off  = has_offset::make(cv<2>, cv<3>);

static_assert(size[props::rows] == 0);
static_assert(size[props::cols] == 1);
static_assert(off[props::rows] == 2);
static_assert(off[props::cols] == 3);

namespace props
{
constexpr auto size   = tag_spec{ type_code_v<has_size>, options{ tag_v<struct size_tag> } };
constexpr auto offset = tag_spec{ type_code_v<has_offset>, options{ tag_v<struct offset_tag> } };
} // namespace props

using rect_t        = properties<property<props::size>, property<props::offset>>;
constexpr auto rect = rect_t::make(size, off);

constexpr auto tags      = join_tags(tag<struct A, struct B>{}, tag<struct C, struct D>{});
constexpr auto options_2 = options{ tags }.retagged(tag<struct Z>{});

static_assert(rect[props::size, props::rows] == 0);
static_assert(rect[props::size, props::cols] == 1);
static_assert(rect[props::offset, props::rows] == 2);
static_assert(rect[props::offset, props::cols] == 3);

static_assert(has_size::make(cv<10>, cv<11>)[props::rows] == 10);
static_assert(sizeof(decltype(has_size::make(cv<10>, cv<10>))) == 1);
static_assert(sizeof(has_size::make(cv<10>, cv<10>)) == 1);
static_assert(sizeof(has_size::make(cv<10>, 10)) == sizeof(size_t));
static_assert(sizeof(has_size::make(10, 10)) == sizeof(size_t) * 2);
constexpr auto sz = has_size::make(10, 10);
static_assert(decltype(has_rows::make(10))::is_constant != true);
static_assert(decltype(has_rows::make(10))::replace_with_const<props::rows, 10>::is_constant == true);
static_assert(has_size::make(10, 10).prop(props::rows).is_constant != true);

constexpr auto sz2 = sz.as_const(props::rows, cv<(size_t)123>);

constexpr auto test(int r, int c)
{
    constexpr auto v         = properties<property<props::rows>, property<props::cols>>::make(4, 6);
    constexpr auto row_hoist = hoist::const_vals<props::rows, 1, 2, 3, 4, 5, 6, 7, 8>{};
    constexpr auto col_hoist = hoist::const_vals<props::cols, 1, 2, 3, 4, 5, 6, 7, 8>{};
    size_t row_val;
    size_t col_val;
    hoist::hoist(
        [&](auto props)
        {
            row_val = props[props::rows];
            col_val = props[props::cols];
        },
        v, row_hoist, r, col_hoist, c);
    return std::make_pair(row_val, col_val);
}
static_assert(test(3, 4).first == 3);
static_assert(test(3, 4).second == 4);

template <typename Size>
    requires(Size::properties_base.is_a(has_size{}))
constexpr auto make_md_span(Size size, auto* ptr)
{
    using value_t = std::remove_pointer_t<decltype(ptr)>;

    // For now, use a simple dynamic mdspan - can be optimized later with compile-time extents
    return std::mdspan<value_t, std::extents<size_t, std::dynamic_extent, std::dynamic_extent>, std::layout_right>(ptr, size.rows(), size.cols());
}

// // --- Utility: Compute maximal static/dynamic extents ---

template <typename... Sizes>
struct max_value
{
    static constexpr bool all_constant = ((Sizes::is_constant) && ...);
    static constexpr size_t value()
    {
        if constexpr (all_constant)
        {
            size_t arr[] = { Sizes::const_value... };
            size_t m     = 0;
            for (auto x : arr)
                m = std::max(m, x);
            return m;
        }
        else
        {
            return std::dynamic_extent;
        }
    }
};

// // --- Size/Offset Factory ---

template <typename... Sizes>
constexpr auto makeMaxSize(const Sizes&... sizes)
{
    constexpr size_t R = max_value<typename decltype(Sizes::prop_t(props::cols))::type...>::value();
    constexpr size_t C = max_value<typename decltype(Sizes::prop_t(props::rows))::type...>::value();

    const size_t rows = std::max({ sizes.rows()... });
    const size_t cols = std::max({ sizes.cols()... });

    if constexpr (R != std::dynamic_extent && C != std::dynamic_extent)
        return has_size::make(cv<C>, cv<R>);
    else if constexpr (R != std::dynamic_extent)
        return has_size::make(cv<C>, cols);
    else if constexpr (C != std::dynamic_extent)
        return has_size::make(rows, cv<R>);
    else
        return has_size::make(rows, cols);
}

template <typename... Inputs>
constexpr auto maxSizeFromInputs(const Inputs&... inputs)
{
    return makeMaxSize(inputs.extents()...);
}

constexpr auto sa = has_size::make(cv<10>, cv<20>);
constexpr auto sb = has_size::make(cv<30>, cv<10>);
constexpr auto sc = has_size::make(10, cv<20>);
static_assert(makeMaxSize(sa, sb).rows() == 30);
static_assert(makeMaxSize(sa, sb).cols() == 20);

// --- View Concepts and Traits ---

template <typename V>
concept MxNView = requires(std::remove_cvref_t<V> v, size_t i, size_t j) {
    typename std::remove_cvref_t<V>::value_type;
    { v(i, j) } -> std::convertible_to<typename std::remove_cvref_t<V>::value_type>;
    { v.rows() } -> std::convertible_to<size_t>;
    { v.cols() } -> std::convertible_to<size_t>;
};

// --- Kernel utilities for standard math/logic ops ---

template <template <typename> typename _>
struct KernelsDesc
{
    static constexpr auto neg   = _([](auto x) { return -x; });
    static constexpr auto abs   = _([](auto x) { return kfr::abs(x); });
    static constexpr auto sqrt  = _([](auto x) { return kfr::sqrt(x); });
    static constexpr auto log   = _([](auto x) { return kfr::log(x); });
    static constexpr auto exp   = _([](auto x) { return kfr::exp(x); });
    static constexpr auto sin   = _([](auto x) { return kfr::sin(x); });
    static constexpr auto cos   = _([](auto x) { return kfr::cos(x); });
    static constexpr auto tanh  = _([](auto x) { return kfr::tanh(x); });
    static constexpr auto floor = _([](auto x) { return kfr::floor(x); });
    static constexpr auto ceil  = _([](auto x) { return kfr::ceil(x); });

    static constexpr auto linlin = _([](auto in, auto in_min, auto in_max, auto out_min, auto out_max) { return (in - in_min) / (in_max - in_min) * (out_max - out_min) + out_min; });
    static constexpr auto linexp = _([](auto in, auto in_min, auto in_max, auto out_min, auto out_max) { return std::pow((in - in_min) / (in_max - in_min), std::log(out_max / out_min)) * (out_max - out_min) + out_min; });
    static constexpr auto explin = _([](auto in, auto in_min, auto in_max, auto out_min, auto out_max) { return std::exp((in - in_min) / (in_max - in_min) * std::log(out_max / out_min)) * (out_max - out_min) + out_min; });

    static constexpr auto add   = _([](auto a, auto b) { return a + b; });
    static constexpr auto sub   = _([](auto a, auto b) { return a - b; });
    static constexpr auto mul   = _([](auto a, auto b) { return a * b; });
    static constexpr auto div   = _([](auto a, auto b) { return a / b; });
    static constexpr auto min   = _([](auto a, auto b) { return kfr::min(a, b); });
    static constexpr auto max   = _([](auto a, auto b) { return kfr::max(a, b); });
    static constexpr auto pow   = _([](auto a, auto b) { return kfr::pow(a, b); });
    static constexpr auto clamp = _([](auto x, auto min_v, auto max_v) { return std::min(std::max(x, min_v), max_v); });
    static constexpr auto lerp  = _([](auto a, auto b, auto t) { return a + (b - a) * t; });

    static constexpr auto eq  = _([](auto a, auto b) { return a == b ? 1.0f : 0.0f; });
    static constexpr auto neq = _([](auto a, auto b) { return a != b ? 1.0f : 0.0f; });
    static constexpr auto gt  = _([](auto a, auto b) { return a > b ? 1.0f : 0.0f; });
    static constexpr auto lt  = _([](auto a, auto b) { return a < b ? 1.0f : 0.0f; });
    static constexpr auto ge  = _([](auto a, auto b) { return a >= b ? 1.0f : 0.0f; });
    static constexpr auto le  = _([](auto a, auto b) { return a <= b ? 1.0f : 0.0f; });
};

// Kernel wrappers for direct block-wise and expression use
template <typename FUNC>
struct Applier
{
    const FUNC func;
    constexpr Applier(FUNC x) : func(x) {}
    template <MxNView... Args>
    constexpr void operator()(Args&&... args) const
    {
        applyBlock(func, args...);
    }
};

template <typename FUNC>
struct ExprApplier
{
    const FUNC func;
    constexpr ExprApplier(FUNC x) : func(x) {}

    template <MxNView... Args>
    constexpr auto operator()(Args&&... args) const;
};

template <typename FUNC>
struct KFRApplier
{
    const FUNC func;
    constexpr KFRApplier(FUNC x) : func(x) {}

    template <typename... Args>
    constexpr auto operator()(Args&&... args) const
    {
        return func(args...);
    }
};

template <typename First, typename... Rest>
struct FirstItem
{
    using type = First;
};

template <typename FUNC>
struct ArrayApplier
{
    const FUNC func;
    constexpr ArrayApplier(FUNC x) : func(x) {}

    template <typename... Args>
    constexpr auto operator()(Args&&... args) const
    {
        using ResultT = std::remove_cvref_t<typename FirstItem<Args...>::type>;
        ResultT result;
        for (int i = 0; i < result.size(); ++i)
        {
            result[i] = func(args[i]...);
        }
        return result;
    }
};

using kernels       = KernelsDesc<ExprApplier>;
using kfr_kernels   = KernelsDesc<KFRApplier>;
using array_kernels = KernelsDesc<ArrayApplier>;

template <typename T, size_t N>
inline std::array<T, N> operator-(const std::array<T, N>& a, const std::array<T, N>& b)
{
    return array_kernels::sub(a, b);
}

template <typename T, size_t N>
inline std::array<T, N> operator*(const std::array<T, N>& a, const std::array<T, N>& b)
{
    return array_kernels::mul(a, b);
}

template <typename T, size_t N>
inline std::array<T, N> operator/(const std::array<T, N>& a, const std::array<T, N>& b)
{
    return array_kernels::div(a, b);
}

template <typename T, size_t N>
inline std::array<T, N> operator-(const std::array<T, N>& a)
{
    return array_kernels::neg(a);
}

template <typename Derived>
struct OperatorMixin
{
    constexpr const Derived& self() const { return static_cast<const Derived&>(*this); }

    // Unary
    constexpr auto operator-() const { return kernels::neg(self()); }
    constexpr auto operator+() const { return kernels::add(self(), ScalarView<typename Derived::value_type>(0)); }

    // Binary math (member + friend for symmetry)
    constexpr auto operator+(const auto& rhs) const { return kernels::add(self(), rhs); }
    friend constexpr auto operator+(const auto& lhs, const Derived& rhs) { return kernels::add(lhs, rhs); }

    constexpr auto operator-(const auto& rhs) const { return kernels::sub(self(), rhs); }
    friend constexpr auto operator-(const auto& lhs, const Derived& rhs) { return kernels::sub(lhs, rhs); }

    constexpr auto operator*(const auto& rhs) const { return kernels::mul(self(), rhs); }
    friend constexpr auto operator*(const auto& lhs, const Derived& rhs) { return kernels::mul(lhs, rhs); }

    constexpr auto operator/(const auto& rhs) const { return kernels::div(self(), rhs); }
    friend constexpr auto operator/(const auto& lhs, const Derived& rhs) { return kernels::div(lhs, rhs); }

    // Comparisons (all friend for symmetric type coercion)
    constexpr auto operator==(const auto& rhs) const { return kernels::eq(self(), rhs); }
    friend constexpr auto operator==(const auto& lhs, const Derived& rhs) { return kernels::eq(lhs, rhs); }

    constexpr auto operator!=(const auto& rhs) const { return kernels::neq(self(), rhs); }
    friend constexpr auto operator!=(const auto& lhs, const Derived& rhs) { return kernels::neq(lhs, rhs); }

    constexpr auto operator<(const auto& rhs) const { return kernels::lt(self(), rhs); }
    friend constexpr auto operator<(const auto& lhs, const Derived& rhs) { return kernels::lt(lhs, rhs); }

    constexpr auto operator>(const auto& rhs) const { return kernels::gt(self(), rhs); }
    friend constexpr auto operator>(const auto& lhs, const Derived& rhs) { return kernels::gt(lhs, rhs); }

    constexpr auto operator<=(const auto& rhs) const { return kernels::le(self(), rhs); }
    friend constexpr auto operator<=(const auto& lhs, const Derived& rhs) { return kernels::le(lhs, rhs); }

    constexpr auto operator>=(const auto& rhs) const { return kernels::ge(self(), rhs); }
    friend constexpr auto operator>=(const auto& lhs, const Derived& rhs) { return kernels::ge(lhs, rhs); }
};

// // --- Subview ---

template <typename InputView, typename SizeType, typename OffsetType>
struct Subview
{
    using value_type = typename InputView::value_type;
    InputView input;
    SizeType size_info;
    OffsetType offset_info;

    constexpr Subview(InputView in, SizeType ex, OffsetType off = has_offset::make(cv<0>, cv<0>)) : input(std::move(in)), size_info(std::move(ex)), offset_info(std::move(off)) {}

    template <typename I, typename J>
    constexpr value_type operator()(I i, J j) const
    {
        return input(offset_info.rows() + i, offset_info.cols() + j);
    }

    constexpr auto rows() const { return size_info.rows(); }
    constexpr auto cols() const { return size_info.cols(); }
    constexpr auto row_offset() const { return offset_info.row_offset(); }
    constexpr auto col_offset() const { return offset_info.col_offset(); }

    constexpr auto const& extents() const { return size_info; }
};

// Deduction guide for Subview
template <typename InputView, typename SizeType, typename OffsetType>
Subview(InputView, SizeType, OffsetType) -> Subview<InputView, SizeType, OffsetType>;

// --- BlockView: dense data block view ---

template <typename T, size_t Width>
constexpr auto ramp = [](auto start)
{
    simd<T, Width> ramp;
    for (size_t k = 0; k < Width; ++k)
        ramp[k] = static_cast<T>(k);

    if constexpr (is_constant_value<decltype(start)>)
    {
        auto rampInstance = start.get() + ramp;
        return rampInstance;
    }
    else
    {
        return start + ramp;
    }
};

template <typename T, typename SizeT, typename Layout = std::layout_right>
struct BlockView : SizeT
{
    using value_type = T;
    using size_type  = SizeT;
    using View       = decltype(make_md_span(std::declval<SizeT>(), std::declval<T*>()));
    View view;

    constexpr BlockView(T* data, SizeT size) : view{ make_md_span(size, data) }, SizeT{ std::move(size) } {}

    template <typename I, typename J>
    T& operator()(I i, J j)
    {
        return view[(this->rows() == 1 ? 0 : i), (this->cols() == 1 ? 0 : j)];
    }

    template <typename I, typename J>
    const T& operator()(I i, J j) const
    {
        return view[(view.extent(0) == 1 ? 0 : i), (view.extent(1) == 1 ? 0 : j)];
    }

    // SIMD row access: returns kfr::simd<T, Width>
    template <typename I, size_t Width>
    auto operator()(I row, auto col_start) const
    {
        return kfr::read<Width>(&view[row, col_start]);
    }

    T* data() { return view.data_handle(); }
    const T* data() const { return view.data_handle(); }
    const View& mdspan() const { return view; }

    constexpr auto extents() const { return static_cast<const SizeT&>(*this); }

    constexpr auto subview(auto ext, auto off = has_offset::make(cv<0>, cv<0>)) const { return Subview{ *this, ext, off }; }
};

// Convenience factory
template <typename T, typename R, typename C>
auto makeBlockView(T* data, R rows, C cols)
{
    const auto ext = has_size::make(rows, cols);
    return BlockView<T, decltype(ext)>(data, ext);
}

// --- ScalarView (broadcast constant) ---

template <typename T>
struct ScalarView
{
    using value_type = T;
    T value;

    constexpr ScalarView(T v) : value(v) {}

    constexpr auto extents() const { return has_size::make(cv<1>, cv<1>); }
    constexpr T operator()(size_t, size_t) const { return value; }
    constexpr size_t rows() const { return 1; }
    constexpr size_t cols() const { return 1; }
    constexpr const T* data() const { return &value; }
    constexpr ScalarView subview(size_t = 0, size_t = 0, size_t = 0, size_t = 0) const { return *this; }

    constexpr ScalarView operator-() const { return ScalarView(-value); }
    constexpr ScalarView operator+() const { return *this; }

    // Binary operators using kernels
    constexpr auto operator+(const ScalarView& other) const { return kernels::add(*this, other); }
    constexpr auto operator-(const ScalarView& other) const { return kernels::sub(*this, other); }
    constexpr auto operator*(const ScalarView& other) const { return kernels::mul(*this, other); }
    constexpr auto operator/(const ScalarView& other) const { return kernels::div(*this, other); }

    template <typename CastT>
    constexpr auto as() const
    {
        return ScalarView<CastT>(static_cast<CastT>(value));
    }

    // SIMD row access: returns kfr::simd<T, Width> filled with value
    template <typename I, size_t Width>
    simd<T, Width> operator()(I, auto) const
    {
        return simd<T, Width>(value);
    }
};

constexpr auto operator"" _s(long double x) { return ScalarView<long double>(static_cast<long double>(x)); }

// --- Expression View (lazy evaluation) ---

// Step: 0, 1, 2..N
// Mul:

template <typename T>
constexpr auto counted(T const& tuple, auto... values)
{
    return std::make_tuple(values...) | std::transform([&](const auto& value) { return std::ranges::count(tuple, value); });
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

enum class AxisType
{
    Time,
    Voices
};

template <AxisType Axis, typename... Coefficients>
struct Polynomial
{
    using ValueT               = typename std::common_type<typename Coefficients::value_t...>::type;
    static constexpr auto axis = Axis;

    std::tuple<Coefficients...> coefficients;
    static constexpr auto degree = sizeof...(Coefficients) - 1;

    // Constructor
    template <typename... Args>
    constexpr Polynomial(Args&&... args) : coefficients{ std::forward<Args>(args)... }
    {
    }

    template <typename... TupleArgs>
    constexpr Polynomial(const std::tuple<TupleArgs...>& tuple_args) : Polynomial(std::apply([](auto&&... args) { return std::make_index_sequence<sizeof...(args)>{}; }, tuple_args), tuple_args)
    {
    }

    // Evaluate polynomial at given index
    template <typename TimeCursor, typename VoiceCursor>
    constexpr ValueT operator()(TimeCursor time_i, VoiceCursor voice_i) const
    {
        if constexpr (Axis == AxisType::Time)
        {
            return evaluate_impl(time_i, std::index_sequence_for<Coefficients...>{});
        }
        else
        {
            return evaluate_impl(voice_i, std::index_sequence_for<Coefficients...>{});
        }
    }

    template <typename... TupleArgs, size_t... Is>
    constexpr Polynomial(std::index_sequence<Is...>, const std::tuple<TupleArgs...>& tuple_args) : coefficients{ std::get<Is>(tuple_args)... }
    {
    }

    template <typename Index, size_t... Is>
    constexpr ValueT evaluate_impl(Index index, std::index_sequence<Is...>) const
    {
        ValueT result      = ValueT{};
        ValueT index_power = ValueT{ 1 };

        ((result += std::get<Is>(coefficients) * index_power, index_power *= static_cast<ValueT>(index)), ...);

        return result;
    }

    template <typename... OtherCoefficients>
    friend constexpr bool operator==(const Polynomial& self, const Polynomial<Axis, OtherCoefficients...>& other)
    {
        if constexpr (sizeof...(Coefficients) != std::tuple_size_v<decltype(other.coefficients)>)
        {
            return false;
        }

        return std::apply([](auto... args) { return (args && ...); }, apply_elementwise([](auto a, auto b) { return a == b; }, self.coefficients, other.coefficients));
    }
};

template <typename T>
concept is_tuple = requires(T t) {
    { std::tuple_size<T>::value } -> std::convertible_to<std::size_t>;
};

template <typename T>
concept not_tuple = !is_tuple<T>;

template <typename... Coefficients>
struct TimePolynomial : Polynomial<AxisType::Time, Coefficients...>
{
    using base = Polynomial<AxisType::Time, Coefficients...>;
    using base::base;
};

template <not_tuple... Args>
TimePolynomial(Args...) -> TimePolynomial<Args...>;

template <typename... Args>
TimePolynomial(std::tuple<Args...>) -> TimePolynomial<Args...>;

template <typename... Coefficients>
struct VoicePolynomial : Polynomial<AxisType::Voices, Coefficients...>
{
    using base = Polynomial<AxisType::Voices, Coefficients...>;
    using base::base;
};

template <not_tuple... Args>
VoicePolynomial(Args...) -> VoicePolynomial<Args...>;

template <typename... Args>
VoicePolynomial(std::tuple<Args...>) -> VoicePolynomial<Args...>;

template <typename ValueT>
constexpr auto TimeIndex = TimePolynomial{ cv<ValueT{ 0 }>, cv<ValueT{ 1 }> };

template <typename ValueT>
constexpr auto VoiceIndex = TimePolynomial{ cv<ValueT{ 0 }>, cv<ValueT{ 1 }> };

template <typename PolyA, typename PolyB>
constexpr auto add(PolyA a, PolyB b)
{
    static_assert(PolyA::axis == PolyB::axis, "Polynomials must have the same axis type");

    if constexpr (PolyA::axis == AxisType::Time)
    {
        return TimePolynomial{ add_tuples(a.coefficients, b.coefficients) };
    }
    else if constexpr (PolyA::axis == AxisType::Voices)
    {
        return VoicePolynomial{ add_tuples(a.coefficients, b.coefficients) };
    }
}

template <typename PolyA, typename PolyB>
constexpr auto sub(PolyA a, PolyB b)
{
    static_assert(PolyA::axis == PolyB::axis, "Polynomials must have the same axis type");

    if constexpr (PolyA::axis == AxisType::Time)
    {
        return TimePolynomial{ sub_tuples(a.coefficients, b.coefficients) };
    }

    if constexpr (PolyA::axis == AxisType::Voices)
    {
        return VoicePolynomial{ sub_tuples(a.coefficients, b.coefficients) };
    }
}

template <typename PolyA, typename PolyB>
constexpr auto mul(PolyA a, PolyB b)
{
    static_assert(PolyA::axis == PolyB::axis, "Polynomials must have the same axis type");

    if constexpr (PolyA::axis == AxisType::Time)
    {
        return TimePolynomial{ mul_tuples(a.coefficients, b.coefficients) };
    }

    if constexpr (PolyA::axis == AxisType::Voices)
    {
        return VoicePolynomial{ mul_tuples(a.coefficients, b.coefficients) };
    }
}

inline void static_test_3()
{
    constexpr auto a = TimePolynomial{ cv<1.0>, cv<2.0>, cv<3.0> }; // 1 + 2*x + 3*x^2
    constexpr auto b = TimePolynomial{ cv<4.0>, cv<5.0>, cv<6.0> }; // 4 + 5*x + 6*x^2
    constexpr auto c = mul(a, b);

    static_assert(c == TimePolynomial{ cv<4.0>, cv<13.0>, cv<28.0>, cv<27.0>, cv<18.0> }); // 4 + 13*x + 28*x^2 + 27*x^3 + 18*x^4

    static_assert(c(0, 0) == 4.0); // c(0, 0) = 4
    static_assert(c(1, 0) == 4 + 13 + 28 + 27 + 18); // c(1, 0) = 13
    static_assert(c(2, 0) == 4 + 13 * 2 + 28 * 4 + 27 * 8 + 18 * 16); // c(2, 0) = 28

    constexpr auto a1 = TimePolynomial{ cv<1.0>, cv<2.0>, cv<3.0> }; // 1 + 2*x + 3*x^2
    constexpr auto b1 = TimePolynomial{ cv<4.0>, cv<5.0>, cv<6.0> }; // 4 + 5*x + 6*x^2
    constexpr auto c1 = add(a1, b1);

    static_assert(c1 == TimePolynomial{ cv<5.0>, cv<7.0>, cv<9.0> }); // 4 + 13*x + 28*x^2 + 27*x^3 + 18*x^4
}

template <typename Func, typename... Inputs>
struct ExprView : decltype(maxSizeFromInputs(std::declval<Inputs>()...))
{
    using value_type = decltype(std::declval<Func>()(std::declval<typename std::remove_cvref_t<Inputs>::value_type>()...));
    using SizeT      = decltype(maxSizeFromInputs(std::declval<Inputs>()...));

    Func func;
    std::tuple<Inputs...> inputs;

    constexpr ExprView(Func f, Inputs... ins) : func(std::move(f)), inputs(std::move(ins)...), SizeT{ maxSizeFromInputs(ins...) } {}

    constexpr auto extents() const { return static_cast<const SizeT&>(*this); }

    template <typename I, typename J>
    constexpr value_type operator()(I i, J j) const
    {
        return std::apply([&](const auto&... args) { return func(args(i, j)...); }, inputs);
    }

    template <typename I, size_t Width>
    auto operator()(I row, auto col_start) const
    {
        return std::apply([&](const auto&... args) { return func(args.template operator()<I, Width>(row, col_start)...); }, inputs);
    }

    constexpr auto subview(auto rowCount, auto colCount, size_t rowOffset = 0, size_t colOffset = 0) const
    {
        auto ext = has_size::make(rowCount, colCount);
        auto off = has_offset::make(rowOffset, colOffset);
        return Subview{ *this, ext, off };
    }
};

template <typename FUNC>
template <MxNView... Args>
constexpr auto ExprApplier<FUNC>::operator()(Args&&... args) const
{
    return ExprView<FUNC, std::remove_cvref_t<Args>...>{ func, std::forward<Args>(args)... };
}

// --- Missing concepts and utilities for ResampledView ---

template <typename T>
concept IsIntegerLike = std::integral<T> || std::convertible_to<T, size_t>;

template <size_t Width>
struct Range
{
    static constexpr size_t width = Width;
    size_t start;
    constexpr Range(size_t s) : start(s) {}
};

template <typename R>
concept IsRange = requires { R::width; };

template <typename T>
constexpr auto valueOf(T x)
{
    if constexpr (is_constant_value<T>)
        return T::const_value;
    else
        return x;
}

// Add height/width aliases to views - we'll add these as free functions
template <typename V>
constexpr auto height(const V& v)
{
    return v.rows();
}

template <typename V>
constexpr auto width(const V& v)
{
    return v.cols();
}

// Factory functions
template <typename R, typename C>
constexpr auto extent(R r, C c)
{
    return has_size{ r, c };
}

template <typename R, typename C>
constexpr auto offset(R r, C c)
{
    return has_offset{ r, c };
}

// Compatibility aliases removed to avoid conflicts - use cv<V> directly

namespace props
{
constexpr auto input_rect = tag_spec{ type_code_v<properties<property<props::size>, property<props::offset>>>, options{ tag_v<struct input_rect_tag> } };
} // namespace props

// --- ResampledView: Bi-linear interpolation for resampling 2D data ---

template <MxNView InputView, auto... Cvs>
struct ResampledView : properties<property<props::size>, property<props::input_rect>, property<props::fill_range>>::base<Cvs...>
{
    using value_type = typename InputView::value_type;
    using base       = properties<property<props::size>, property<props::input_rect>, property<props::fill_range>>::base<Cvs...>;

    InputView input;

    constexpr ResampledView(auto view, auto output_size, auto input_rect, auto fill_range) : input{ view }, base{ output_size, input_rect, fill_range } {}

    template <IsIntegerLike I, IsIntegerLike J>
    constexpr value_type operator()(I inI, J inJ) const
    {
        const auto i         = valueOf(inI);
        const auto j         = valueOf(inJ);
        const auto inRowSpan = (*this)[props::input_rect, props::size, props::rows] - 1;
        const auto inColSpan = (*this)[props::input_rect, props::size, props::cols] - 1;
        const auto inset     = (*this)[props::fill_range] ? 1 : 0;
        const float u        = ((*this)[props::size, props::rows] <= 1) ? 0.f : static_cast<float>(i) / ((*this)[props::size, props::rows] - inset);
        const float v        = ((*this)[props::size, props::cols] <= 1) ? 0.f : static_cast<float>(j) / ((*this)[props::size, props::cols] - inset);
        const float fi       = u * inRowSpan;
        const float fj       = v * inColSpan;
        auto ii              = std::min(static_cast<size_t>(fi), inRowSpan);
        auto jj              = std::min(static_cast<size_t>(fj), inColSpan);
        auto ii1             = std::min(ii + 1, inRowSpan);
        auto jj1             = std::min(jj + 1, inColSpan);
        float ti             = fi - static_cast<float>(ii);
        float tj             = fj - static_cast<float>(jj);
        value_type v00       = input(ii + (*this)[props::input_rect, props::offset, props::rows], jj + (*this)[props::input_rect, props::offset, props::cols]);
        value_type v01       = input(ii + (*this)[props::input_rect, props::offset, props::rows], jj1 + (*this)[props::input_rect, props::offset, props::cols]);
        value_type v10       = input(ii1 + (*this)[props::input_rect, props::offset, props::rows], jj + (*this)[props::input_rect, props::offset, props::cols]);
        value_type v11       = input(ii1 + (*this)[props::input_rect, props::offset, props::rows], jj1 + (*this)[props::input_rect, props::offset, props::cols]);
        value_type vi0       = (1 - tj) * v00 + tj * v01;
        value_type vi1       = (1 - tj) * v10 + tj * v11;

        return (1 - ti) * vi0 + ti * vi1;
    }

    template <IsIntegerLike I, IsRange R>
    auto operator()(I row, R col) const
    {
        using simd_t    = simd<value_type, R::width>;
        const simd_t is = ramp<value_type, R::width>(col.start);

        const auto inRowSpan = static_cast<value_type>(this->input_rows() - 1);
        const auto inColSpan = static_cast<value_type>(this->input_cols() - 1);
        const auto inset     = this->fill_range() ? 1 : 0;
        const auto denom     = (this->rows() <= 1) ? 1 : static_cast<value_type>(this->rows() - inset);
        const auto us        = (this->rows() <= 1) ? 0 : is / denom;
        const auto fis       = us * inRowSpan;
        const auto base      = kfr::floor(fis);
        const auto ti        = fis - base;

        // Clamp base to valid range
        simd_t ii, ii1;
        for (size_t k = 0; k < R::width; ++k)
        {
            auto b = static_cast<size_t>(base[k]);
            ii[k]  = std::min(b, static_cast<size_t>(inRowSpan));
            ii1[k] = std::min(b + 1, static_cast<size_t>(inRowSpan));
        }

        // Scalar y-axis computation
        const auto v   = (this->cols() <= 1) ? 0.f : static_cast<float>(col.start) / static_cast<float>(this->cols() - inset);
        const auto fj  = v * inColSpan;
        const auto jj  = static_cast<size_t>(fj);
        const auto jj1 = std::min(jj + 1, static_cast<size_t>(inColSpan));
        const float tj = fj - static_cast<float>(jj);

        // Vectorized access
        simd_t v00, v10, v01, v11;
        for (size_t k = 0; k < R::width; ++k)
        {
            v00[k] = input(static_cast<size_t>(ii[k]) + this->input_row_offset(), jj + this->input_col_offset());
            v10[k] = input(static_cast<size_t>(ii1[k]) + this->input_row_offset(), jj + this->input_col_offset());
            v01[k] = input(static_cast<size_t>(ii[k]) + this->input_row_offset(), jj1 + this->input_col_offset());
            v11[k] = input(static_cast<size_t>(ii1[k]) + this->input_row_offset(), jj1 + this->input_col_offset());
        }
        simd_t vi0 = (1 - tj) * v00 + tj * v01;
        simd_t vi1 = (1 - tj) * v10 + tj * v11;
        return (1 - ti) * vi0 + ti * vi1;
    }

    template <typename R, typename C>
    constexpr auto subview(R rowCount, C colCount, size_t rowOffset = 0, size_t colOffset = 0) const
    {
        auto ext = has_size::make(rowCount, colCount);
        auto off = has_offset::make(rowOffset, colOffset);
        return Subview{ *this, ext, off };
    }
};

// Deduction guide for ResampledView - use runtime for now to get it working

template <typename InputBlock, typename... Inputs>
ResampledView(InputBlock, Inputs...) -> ResampledView<typename std::remove_cvref<InputBlock>::type, unwrap_const_value<Inputs>()...>;

// --- Block Apply: Write results of a lambda into output view ---

template <typename F, MxNView Out, MxNView... Inputs>
void applyBlock(F func, Out& out, const Inputs&... inputs)
{
    for (size_t i = 0; i < out.rows(); ++i)
        for (size_t j = 0; j < out.cols(); ++j)
            out(i, j) = func(inputs(i, j)...);
}