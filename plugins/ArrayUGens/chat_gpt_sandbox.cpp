// ================================================================
// DSP Matrix Expression Framework (C++23 Cleaned, Modernized)
// Author: Your Name
// Version: 1.0
// ================================================================
#include <array>
#include <cmath>
#include <iostream>
#include <mdspan>
#include <tuple>
#include <type_traits>
#include <vector>

#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <kfr/all.hpp>

#define ASM_MARKER(label) asm volatile("# --- MARKER: " label " ---")

using Catch::Approx;

template <typename T, size_t Width>
using simd = kfr::vec<T, Width>;

// --- Compile-Time Constant Helpers ---

constexpr size_t dynamicExtent = std::dynamic_extent;

template <auto V>
constexpr auto ct = std::integral_constant<decltype(V), V>{};

template <typename T>
struct IsIntegralConstant : std::false_type
{
};
template <typename T, T V>
struct IsIntegralConstant<std::integral_constant<T, V>> : std::true_type
{
};

template <typename V>
concept HasCTValue = requires(V value) { V::value; };

template <typename T>
constexpr auto Value(T v)
{
    if constexpr (IsIntegralConstant<T>::value)
    {
        return T::Value;
    }
    else
    {
        return v;
    }
}
// --- Range: runtime and compile-time support ---

template <size_t Width>
struct DynRange;

template <size_t Width, size_t Start>
struct ConstRange;

template <size_t Width, size_t Start>
struct ConstRange
{
    static constexpr bool isConst = true;
    static constexpr auto start   = Start;
    static constexpr auto width   = Width;

    template <typename Offset>
    constexpr auto operator+(const Offset v) const;
};

template <size_t Width>
struct DynRange
{
    static constexpr bool isConst = false;
    const size_t start;
    static constexpr auto width = Width;
    constexpr auto operator+(const size_t v) const { return DynRange<Width>{ start + v }; }
    constexpr auto operator-(const size_t v) const { return DynRange<Width>{ start - v }; }
};

template <size_t Width, size_t Start>
template <typename Offset>
constexpr auto ConstRange<Width, Start>::operator+(const Offset v) const
{
    if constexpr (HasCTValue<Offset>)
    {
        return ConstRange<Width, Start + Offset::value>{};
    }
    else if (v == 0)
    {
        return ConstRange<Width, 0>{};
    }
    else
    {
        return DynRange<Width>{ start + v };
    }
}

template <size_t Width = 0, typename Start = size_t>
constexpr auto Range(Start start)
{
    if constexpr (IsIntegralConstant<std::remove_cvref_t<Start>>::value)
    {
        return ConstRange<Width, Start::value>{};
    }
    else
    {
        return DynRange<Width>{ start };
    }
}

template <typename R>
concept IsRange = requires(R r) {
    std::remove_cvref_t<decltype(r)>::start;
    decltype(r)::width;
};

template <typename V>
concept IsIntegerLike = std::is_integral_v<std::remove_cvref_t<V>> || std::is_integral_v<decltype(std::remove_cvref_t<V>::value)>;

static_assert(IsIntegerLike<decltype(10)>);
static_assert(IsIntegerLike<std::integral_constant<size_t, 10>>);
static_assert(!IsIntegerLike<decltype(10.1)>);
static_assert(!IsIntegerLike<ConstRange<4, 4>>);

// Usage:
//   Range<4> r1{10}; // r1.value == 10 (runtime)
//   Range<4> r2{std::integral_constant<size_t, 10>{}}; // r2.value == 10 (compile-time)
//   Range<4>::static_value<10> == 10; // static constexpr

// --- Axis Tags ---

struct RowTag
{
};
struct ColTag
{
};
struct ITag
{
};
struct JTag
{
};

// --- Axis Descriptors (Const, Dyn) ---

template <size_t V, typename Tag>
struct ConstAxis
{
    static constexpr bool isConst = true;
    using tag                     = Tag;
    static constexpr size_t value = V;
    constexpr size_t get() const { return value; }
};

template <typename Tag>
struct DynAxis
{
    static constexpr bool isConst = false;
    static constexpr size_t value = dynamicExtent;
    using tag                     = Tag;
    size_t dynValue;
    constexpr explicit DynAxis(size_t v) : dynValue(v) {}
    constexpr size_t get() const { return dynValue; }
};

// --- Size and Offset Types ---

template <typename RowAxis, typename ColAxis>
struct Size : RowAxis, ColAxis
{
    using row_axis = RowAxis;
    using col_axis = ColAxis;
    constexpr Size(RowAxis r = {}, ColAxis c = {}) : RowAxis(r), ColAxis(c) {}
    constexpr size_t rows() const { return static_cast<const RowAxis&>(*this).get(); }
    constexpr size_t cols() const { return static_cast<const ColAxis&>(*this).get(); }
    constexpr auto& size() const { return *this; }
    template <typename T, typename Layout = std::layout_right>
    constexpr auto makeMdspan(T* ptr) const
    {
        using namespace std;
        if constexpr (RowAxis::isConst && ColAxis::isConst)
        {
            return mdspan<T, extents<size_t, RowAxis::value, ColAxis::value>, Layout>(ptr);
        }
        else if constexpr (RowAxis::isConst && !ColAxis::isConst)
        {
            return mdspan<T, extents<size_t, RowAxis::value, dynamicExtent>, Layout>(ptr, cols());
        }
        else if constexpr (!RowAxis::isConst && ColAxis::isConst)
        {
            return mdspan<T, extents<size_t, dynamicExtent, ColAxis::value>, Layout>(ptr, rows());
        }
        else
        {
            return mdspan<T, extents<size_t, dynamicExtent, dynamicExtent>, Layout>(ptr, rows(), cols());
        }
    }
};

template <typename OffsetRow, typename OffsetCol>
struct Offset
{
    using i_type = OffsetRow;
    using j_type = OffsetCol;
    OffsetRow i_;
    OffsetCol j_;
    constexpr Offset() = default;
    constexpr Offset(OffsetRow i, OffsetCol j) : i_(i), j_(j) {}
    constexpr size_t i() const { return i_.get(); }
    constexpr size_t j() const { return j_.get(); }
};

using OffsetZero = Offset<ConstAxis<0, RowTag>, ConstAxis<0, ColTag>>;
constexpr OffsetZero offsetZero{};

// --- Utility: Compute maximal static/dynamic extents ---

template <size_t... Sizes>
struct MaxExtent
{
    static constexpr bool allStatic = ((Sizes != dynamicExtent) && ...);
    static constexpr size_t value()
    {
        if constexpr (allStatic)
        {
            size_t arr[] = { Sizes... };
            size_t m     = 0;
            for (auto x : arr)
                m = std::max(m, x);
            return m;
        }
        else
        {
            return dynamicExtent;
        }
    }
};

// --- Size/Offset Factory ---

template <typename... Sizes>
constexpr auto makeMaxSize(const Sizes&... sizes)
{
    constexpr size_t R = MaxExtent<Sizes::row_axis::value...>::value();
    constexpr size_t C = MaxExtent<Sizes::col_axis::value...>::value();
    size_t rows        = std::max({ sizes.rows()... });
    size_t cols        = std::max({ sizes.cols()... });
    if constexpr (R != dynamicExtent && C != dynamicExtent)
        return Size{ ConstAxis<R, RowTag>{}, ConstAxis<C, ColTag>{} };
    else if constexpr (R != dynamicExtent)
        return Size(ConstAxis<R, RowTag>{}, DynAxis<ColTag>{ static_cast<size_t>(cols) });
    else if constexpr (C != dynamicExtent)
        return Size(DynAxis<RowTag>{ static_cast<size_t>(rows) }, ConstAxis<C, ColTag>{});
    else
        return Size(DynAxis<RowTag>{ rows }, DynAxis<ColTag>{ cols });
}

template <typename... Inputs>
constexpr auto maxSizeFromInputs(const Inputs&... inputs)
{
    return makeMaxSize(inputs.extents()...);
}

template <template <typename...> typename T, typename A, typename B>
constexpr auto makeExtent(A r, B c)
{
    if constexpr (IsIntegralConstant<A>::value && IsIntegralConstant<B>::value)
        return T<ConstAxis<A::value, RowTag>, ConstAxis<B::value, ColTag>>({}, {});
    else if constexpr (IsIntegralConstant<A>::value)
        return T(ConstAxis<A::value, RowTag>{}, DynAxis<ColTag>{ static_cast<size_t>(c) });
    else if constexpr (IsIntegralConstant<B>::value)
        return T(DynAxis<RowTag>{ r }, ConstAxis<B::value, ColTag>{});
    else
        return T(DynAxis<RowTag>{ static_cast<size_t>(r) }, DynAxis<ColTag>{ static_cast<size_t>(c) });
}

template <typename Rows, typename Cols>
constexpr auto extent(Rows r, Cols c)
{
    return makeExtent<Size>(r, c);
}
template <typename I, typename J>
constexpr auto offset(I i, J j)
{
    return makeExtent<Offset>(i, j);
}

// --- View Concepts and Traits ---

template <typename V>
concept MxNView = requires(std::remove_cvref_t<V> v, size_t i, size_t j) {
    typename std::remove_cvref_t<V>::value_type;
    { v(i, j) } -> std::convertible_to<typename std::remove_cvref_t<V>::value_type>;
    { v.rows() } -> std::same_as<size_t>;
    { v.cols() } -> std::same_as<size_t>;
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

using kernels     = KernelsDesc<ExprApplier>;
using kfr_kernels = KernelsDesc<KFRApplier>;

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

// --- Subview ---

template <MxNView InputView, typename ExtentT, typename OffsetT = OffsetZero>
struct Subview : ExtentT, OffsetT, OperatorMixin<Subview<InputView, ExtentT, OffsetT>>
{
    using value_type = typename InputView::value_type;
    InputView input;
    constexpr Subview(InputView in, ExtentT ex, OffsetT off = OffsetT{}) : input(std::move(in)), ExtentT{ std::move(ex) }, OffsetT{ std::move(off) } {}

    template <IsIntegerLike I, IsIntegerLike J>
    constexpr value_type operator()(I i, J j) const
    {
        return input(this->i() + i, this->j() + j);
    }

    constexpr auto extents() const { return extent; }

    // SIMD row access
    template <typename Value, IsRange R>
    auto operator()(Value row, R col) const
    {
        return input(row + this->i(), this->j() + col);
    }
};

// --- BlockView: dense data block view ---

template <typename T, size_t Width>
constexpr auto ramp = [](auto start)
{
    static constexpr simd<T, Width> ramp;
    for (size_t k = 0; k < Width; ++k)
        ramp[k] = static_cast<T>(k);

    if constexpr (IsIntegralConstant<decltype(start)>::value)
    {
        static constexpr auto rampInstance = decltype(start)::value + ramp;
        return rampInstance;
    }
    else
    {
        return start + ramp;
    }
}();

template <typename T, typename ExtentT, typename Layout = std::layout_right>
struct BlockView : ExtentT, OperatorMixin<BlockView<T, ExtentT, Layout>>
{
    using value_type = T;
    using View       = decltype(std::declval<ExtentT>().makeMdspan(std::declval<T*>()));
    View view;
    constexpr BlockView(T* data, ExtentT size) : view{ size.makeMdspan(data) }, ExtentT{ std::move(size) } {}

    template <IsIntegerLike I, IsIntegerLike J>
    T& operator()(I i, J j)
    {
        return view[(this->rows() == 1 ? 0 : i), (this->cols() == 1 ? 0 : j)];
    }

    template <IsIntegerLike I, IsIntegerLike J>
    const T& operator()(I i, J j) const
    {
        return view[(view.extent(0) == 1 ? 0 : i), (view.extent(1) == 1 ? 0 : j)];
    }

    // SIMD row access: returns kfr::simd<T, Width>
    template <IsIntegerLike I, IsRange R>
    auto operator()(I row, R col) const
    {
        using simd_t = kfr::simd<T, R::width>;

        assert(i.value + Width <= this->rows());

        return kfr::read<R::width>(&view[row, col.start]);
    }

    T* data() { return view.data_handle(); }
    const T* data() const { return view.data; }
    const View& mdspan() const { return view; }

    constexpr auto extents() const { return static_cast<const ExtentT&>(*this); }

    template <typename SubExtentT, typename OffsetT = OffsetZero>
    constexpr auto subview(SubExtentT ext, OffsetT off = offsetZero) const
    {
        return Subview<BlockView, SubExtentT, OffsetT>{ *this, ext, off };
    }
};

// Convenience factory
template <typename T, typename R, typename C>
auto makeBlockView(T* data, R rows, C cols)
{
    const auto ext = extent(rows, cols);
    return BlockView<T, decltype(ext)>(data, ext);
}

// --- ScalarView (broadcast constant) ---

template <typename T>
struct ScalarView : OperatorMixin<ScalarView<T>>
{
    using value_type = T;
    T value;

    constexpr ScalarView(T v) : value(v) {}

    constexpr auto extents() const { return extent(ct<1>, ct<1>); }
    constexpr T operator()(size_t, size_t) const { return value; }
    constexpr size_t rows() const { return 1; }
    constexpr size_t cols() const { return 1; }
    constexpr const T* data() const { return &value; }
    constexpr ScalarView subview(size_t = 0, size_t = 0, size_t = 0, size_t = 0) const { return *this; }

    constexpr ScalarView operator-() const { return ScalarView(-value); }
    constexpr ScalarView operator+() const { return *this; }

    template <typename CastT>
    constexpr auto as() const
    {
        return ScalarView<CastT>(static_cast<CastT>(value));
    }

    // SIMD row access: returns kfr::simd<T, Width> filled with value
    template <IsIntegerLike I, IsRange R>
    simd<T, R::Width> operator()(I, R) const
    {
        return kfr::simd<T, R::width>(value);
    }
};

// --- Compile-time Utilities ---

template <typename T>
constexpr size_t extractValueOrDynamic(T x)
{
    if constexpr (IsIntegralConstant<std::remove_cvref_t<T>>::value)
        return std::remove_cvref_t<T>::value;
    else
        return dynamicExtent;
}

// --- Compile-time Utilities ---

template <typename T>
constexpr auto valueOf(T x)
{
    if constexpr (IsIntegralConstant<std::remove_cvref_t<T>>::value)
        return std::remove_cvref_t<T>::value;
    else
        return x;
}

// --- Expression View (lazy evaluation) ---

template <typename Func, typename... Inputs>
struct ExprView : decltype(maxSizeFromInputs(std::declval<Inputs>()...)), OperatorMixin<ExprView<Func, Inputs...>>
{
    using value_type = decltype(std::declval<Func>()(std::declval<typename std::remove_cvref_t<Inputs>::value_type>()...));
    using SizeT      = decltype(maxSizeFromInputs(std::declval<Inputs>()...));

    Func func;
    std::tuple<Inputs...> inputs;

    constexpr ExprView(Func f, Inputs... ins) : func(std::move(f)), inputs(std::move(ins)...), SizeT{ maxSizeFromInputs(ins...) } {}

    constexpr auto extents() const { return this->size(); }

    template <IsIntegerLike I, IsIntegerLike J>
    constexpr value_type operator()(I i, J j) const
    {
        return std::apply([&](const auto&... args) { return func(args(i, j)...); }, inputs);
    }

    template <IsIntegerLike I, IsRange R>
    simd<value_type, R::width> operator()(I row, R col) const
    {
        return std::apply([&](const auto&... args) { return func(args(row, col)...); }, inputs);
    }

    template <typename R, typename C>
    constexpr auto subview(R rowCount, C colCount, size_t rowOffset = 0, size_t colOffset = 0) const
    {
        return Subview<ExprView, decltype(extent(rowCount, colCount)), decltype(offset(rowOffset, colOffset))>{ *this, extent(rowCount, colCount), offset(rowOffset, colOffset) };
    }
};

template <typename FUNC>
template <MxNView... Args>
constexpr auto ExprApplier<FUNC>::operator()(Args&&... args) const
{
    return ExprView<FUNC, std::remove_cvref_t<Args>...>{ func, std::forward<Args>(args)... };
}

// --- Literal for ScalarView ---

constexpr auto operator"" _s(long double x) { return ScalarView<long double>(static_cast<long double>(x)); }

// --- ResampledView: Bi-linear interpolation for resampling 2D data ---

template <MxNView InputView, typename ExtentT, bool FillRange = true>
struct ResampledView : ExtentT, OperatorMixin<ResampledView<InputView, ExtentT>>
{
    using value_type = typename InputView::value_type;
    InputView input;

    constexpr ResampledView(InputView in, ExtentT size) : input(std::move(in)), ExtentT{ std::move(size) } {}

    template <IsIntegerLike I, IsIntegerLike J>
    constexpr value_type operator()(I inI, J inJ) const
    {
        const auto i         = valueOf(inI);
        const auto j         = valueOf(inJ);
        const auto inRowSpan = input.rows() - 1;
        const auto inColSpan = input.cols() - 1;
        const auto inset     = FillRange ? 1 : 0;
        const float u        = (this->rows() <= 1) ? 0.f : static_cast<float>(i) / (this->rows() - inset);
        const float v        = (this->cols() <= 1) ? 0.f : static_cast<float>(j) / (this->cols() - inset);
        const float fi       = u * inRowSpan;
        const float fj       = v * inColSpan;
        auto ii              = std::min(static_cast<size_t>(fi), inRowSpan);
        auto jj              = std::min(static_cast<size_t>(fj), inColSpan);
        auto ii1             = std::min(ii + 1, inRowSpan);
        auto jj1             = std::min(jj + 1, inColSpan);
        float ti             = fi - static_cast<float>(ii);
        float tj             = fj - static_cast<float>(jj);
        value_type v00       = input(ii, jj);
        value_type v01       = input(ii, jj1);
        value_type v10       = input(ii1, jj);
        value_type v11       = input(ii1, jj1);
        value_type vi0       = (1 - tj) * v00 + tj * v01;
        value_type vi1       = (1 - tj) * v10 + tj * v11;

        return (1 - ti) * vi0 + ti * vi1;
    }

    // SIMD row access (vectorized i, scalar j)
    template <IsIntegerLike I, IsRange R>
    auto operator()(I row, R col) const
    {
        using simd_t    = simd<value_type, R::width>;
        const simd_t is = ramp<value_type, R::width>(col.start);

        const auto inRowSpan = static_cast<value_type>(input.rows() - 1);
        const auto inColSpan = static_cast<value_type>(input.cols() - 1);
        const auto inset     = FillRange ? 1 : 0;
        const auto denom     = (this->rows() <= 1) ? 1 : static_cast<value_type>(this->rows() - inset);
        const auto us        = (this->rows() <= 1) ? 0 : is / denom;
        const auto fis       = us * inRowSpan;
        const auto base      = floor(fis);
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
            v00[k] = input(static_cast<size_t>(ii[k]), jj);
            v10[k] = input(static_cast<size_t>(ii1[k]), jj);
            v01[k] = input(static_cast<size_t>(ii[k]), jj1);
            v11[k] = input(static_cast<size_t>(ii1[k]), jj1);
        }
        simd_t vi0 = (1 - tj) * v00 + tj * v01;
        simd_t vi1 = (1 - tj) * v10 + tj * v11;
        return (1 - ti) * vi0 + ti * vi1;
    }

    template <typename R, typename C>
    constexpr auto subview(R rowCount, C colCount, size_t rowOffset = 0, size_t colOffset = 0) const
    {
        return Subview<ResampledView, decltype(extent(rowCount, colCount)), decltype(offset(rowOffset, colOffset))>{ *this, extent(rowCount, colCount), offset(rowOffset, colOffset) };
    }
};

// --- Block Apply: Write results of a lambda into output view ---

template <typename F, MxNView Out, MxNView... Inputs>
void applyBlock(F func, Out& out, const Inputs&... inputs)
{
    for (size_t i = 0; i < out.rows(); ++i)
        for (size_t j = 0; j < out.cols(); ++j)
            out(i, j) = func(inputs(i, j)...);
}

// --- ASCII Plotters for Debugging ---

template <MxNView V>
void plotAscii(const V& v, int height = 20, typename V::value_type min = 0.0, typename V::value_type max = 1.0)
{
    static_assert(std::is_arithmetic_v<typename V::value_type>);
    std::vector<typename V::value_type> values;
    if (v.rows() == 1)
    {
        values.resize(v.cols());
        for (size_t j = 0; j < v.cols(); ++j)
            values[j] = v(0, j);
    }
    else if (v.cols() == 1)
    {
        values.resize(v.rows());
        for (size_t i = 0; i < v.rows(); ++i)
            values[i] = v(i, 0);
    }
    else
        throw std::runtime_error("plotAscii: requires Mx1 or 1xN view");
    for (int h = height - 1; h >= 0; --h)
    {
        auto threshold = min + (max - min) * (static_cast<double>(h) / (height - 1));
        for (auto val : values)
            std::cout << (val >= threshold ? "█" : " ");
        std::cout << '\n';
    }
    std::cout << std::string(values.size(), '-') << '\n';
}
template <typename V>
void plotBlock(const V& block, int height = 20, auto min = 0.0, auto max = 1.0)
{
    for (size_t i = 0; i < block.rows(); ++i)
    {
        std::cout << "Voice " << i << ":\n";
        plotAscii(block.subview(ct<1>, block.cols(), i, 0), height, min, max);
        std::cout << '\n';
    }
}

// ===================================================================
//                                 TESTS
// ===================================================================

constexpr size_t M = 1; // Default voices
constexpr size_t N = 1; // Default samples

TEST_CASE("BlockView broadcasts correctly", "[BlockView]")
{
    float data[] = { 1.0f };
    auto block   = makeBlockView(&data[0], ct<1>, ct<1>);
    CHECK(block(0, 0) == Approx(1.0f));
}

TEST_CASE("ResampledView interpolates correctly", "[ResampledView]")
{
    std::array<float, 4> grid = { 0.0f, 1.0f, 2.0f, 3.0f }; // 2x2 grid
    auto block                = makeBlockView(grid.data(), ct<2>, ct<2>);

    ResampledView view(block, extent(5, 5));

    // clang-format off
    std::array expected = { 
        0.0f, 0.25f, 0.5f, 0.75f, 1.0f, 
        0.5f, 0.75f, 1.0f, 1.25f, 1.5f, 
        1.0f, 1.25f, 1.5f, 1.75f, 2.0f, 
        1.5f, 1.75f, 2.0f, 2.25f, 2.5f, 
        2.0f, 2.25f, 2.5f, 2.75f, 3.0f };
    // clang-format on

    size_t idx = 0;
    for (size_t i = 0; i < view.rows(); ++i)
    {
        for (size_t j = 0; j < view.cols(); ++j, ++idx)
        {
            INFO("at (" << i << "," << j << ")");
            CHECK(view(i, j) == Approx(expected[idx]));
        }
    }

    ResampledView<decltype(block), decltype(extent(ct<4>, ct<4>)), false> view2(block, extent(ct<4>, ct<4>));
    // clang-format off
    std::array expected2 = { 
        0.0f, 0.25f, 0.5f, 0.75f, 
        0.5f, 0.75f, 1.0f, 1.25f,
        1.0f, 1.25f, 1.5f, 1.75f, 
        1.5f, 1.75f, 2.0f, 2.25f };
    // clang-format on
    idx = 0;
    for (size_t i = 0; i < view2.rows(); ++i)
    {
        for (size_t j = 0; j < view2.cols(); ++j, ++idx)
        {
            INFO("at (" << i << "," << j << ")");
            CHECK(view2(i, j) == Approx(expected2[idx]));
        }
    }
}

TEST_CASE("Subview remaps correctly", "[Subview]")
{
    std::array<float, 9> grid = { 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    auto block                = makeBlockView(grid.data(), ct<3>, ct<3>);
    auto sub                  = block.subview(extent(2, 2), offset(1, 1));
    CHECK(sub(0, 0) == Approx(5));
    CHECK(sub(1, 1) == Approx(9));
}

TEST_CASE("ExprView handles unary and binary ops", "[ExprView]")
{
    std::array<float, 4> a = { 1, 2, 3, 4 };
    std::array<float, 4> b = { 10, 20, 30, 40 };
    auto A                 = makeBlockView(a.data(), ct<2>, ct<2>);
    auto B                 = makeBlockView(b.data(), ct<2>, ct<2>);
    auto expr              = ExprView([](float x, float y) { return x + y; }, A, B);
    CHECK(expr(0, 0) == Approx(11.0f));
    CHECK(expr(1, 1) == Approx(44.0f));
}

TEST_CASE("Chained expressions evaluate correctly", "[ExprView][Chain]")
{
    std::array<float, 4> a = { 1, 2, 3, 4 };
    std::array<float, 4> b = { 1, 1, 1, 1 };
    auto A                 = makeBlockView(a.data(), ct<2>, ct<2>);
    auto B                 = makeBlockView(b.data(), ct<2>, 2);
    auto add               = ExprView([](float x, float y) { return x + y; }, A, B);
    auto square            = ExprView([](float x) { return x * x; }, add);
    CHECK(square(0, 0) == Approx(4.0f));
    CHECK(square(1, 1) == Approx(25.0f));
}

TEST_CASE("ScalarView works like a broadcasted literal", "[ScalarView]")
{
    ScalarView<float> scalar(5.0f);
    CHECK(scalar(0, 0) == Approx(5.0f));
    CHECK(scalar(999, 999) == Approx(5.0f));
}

TEST_CASE("All basic kernels evaluate correctly", "[Kernels]")
{
    auto add    = 2.0_s + 3.0_s;
    auto sub    = 5.0_s - 3.0_s;
    auto mul    = 2.0_s * 3.0_s;
    auto div    = 6.0_s / 3.0_s;
    auto my_sin = kernels::sin(ScalarView{ 3.14159 / 2.0 });
    CHECK(add(0, 0) == Approx(5.0f));
    CHECK(sub(0, 0) == Approx(2.0f));
    CHECK(mul(0, 0) == Approx(6.0f));
    CHECK(div(0, 0) == Approx(2.0f));
    CHECK(my_sin(0, 0) == Approx(1.0f).margin(0.01f));
}

TEST_CASE("Chained kernel expressions with subview evaluation", "[ExprView][Kernels][Subview]")
{
    std::array<float, 16> raw = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
    auto A                    = makeBlockView(raw.data(), ct<4>, ct<4>);
    auto expr                 = (kernels::sqrt(A) * 2.0_s) + 1.0_s;
    auto sub                  = expr.subview(2, 2, 1, 1);
    CHECK(sub(0, 0) == Approx(2.0f * std::sqrt(5.0f) + 1.0f).margin(0.01f));
    CHECK(sub(1, 1) == Approx(2.0f * std::sqrt(10.0f) + 1.0f).margin(0.01f));
}

template <typename T>
T make_random_array()
{
    T arr;

    // Seed from high-resolution clock to avoid compile-time determinism
    std::mt19937 rng(static_cast<unsigned>(std::chrono::high_resolution_clock::now().time_since_epoch().count()));
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    for (int i = 0; i < 16; ++i)
        arr[i] = dist(rng);

    return arr;
}

template <typename k>
auto op(auto x, auto y)
{
    return k::sqrt(x) + k::log(y) + x * y - y / (x + y);
}

auto test_simd(auto B)
{
    constexpr auto Width = 4;
    auto expr2           = op<kernels>(B, B);
    return std::make_tuple(expr2(0, Range<Width>(ct<0>)), expr2(1, Range<Width>(ct<0>)), expr2(2, Range<Width>(ct<0>)), expr2(3, Range<Width>(ct<0>)));
}

auto test_kfr(std::array<float, 16> in)
{
    auto a = kfr::read<4>(&in[0]);
    auto b = kfr::read<4>(&in[4]);
    auto c = kfr::read<4>(&in[8]);
    auto d = kfr::read<4>(&in[12]);
    return std::make_tuple(op<kfr_kernels>(a, a), op<kfr_kernels>(b, b), op<kfr_kernels>(c, c), op<kfr_kernels>(d, d));
}

auto test_raw(std::array<float, 16> in)
{
    std::array<float, 16> result;
    for (int i = 0; i < 16; ++i)
    {
        in[i] = op<kfr_kernels>(in[i], in[i]);
    }
    return result;
}

TEST_CASE("simd calculations work")
{
    std::array<float, 16> raw = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
    auto A                    = makeBlockView(raw.data(), ct<4>, ct<4>);
    auto expr                 = A * A;

    constexpr auto Width = 4;
    using simd_t         = simd<float, Width>;

    for (int i = 0; i < 4; ++i)
    {
        simd<float, Width> result = expr(i, Range<4>(ct<0>));
        for (int j = 0; j < Width; ++j)
        {
            auto expected = raw[i * 4 + j];
            CHECK((expected * expected) == Approx(result[j]).margin(0.01f));
        }
    }

    auto bench1 = make_random_array<std::array<float, 16>>();
    auto B      = makeBlockView(bench1.data(), ct<4>, ct<4>);
    BENCHMARK("simd calculations") { return test_simd(B); };
    BENCHMARK("kfr simd calculations") { return test_kfr(bench1); };
    BENCHMARK("raw simd calculations") { return test_raw(bench1); };
}

// --------- Optional: demo usage entry point (if not used as a library) ---------
#ifdef DSP_FRAMEWORK_MAIN
int main(int argc, char** argv)
{
    // example direct usage or invoke Catch2 main to run above tests:
    return Catch::Session().run(argc, argv);
}
#endif
// ---------------------------------------------------
// End of file
// ---------------------------------------------------