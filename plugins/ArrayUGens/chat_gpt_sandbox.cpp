#include <array>
#include <cmath>
#include <concepts>
#include <iostream>
#include <mdspan>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <kfr/all.hpp>

#define ASM_MARKER(label) __asm__("# --- MARKER: " label " ---")

template <typename T>
struct type_code
{
    using type = T;
};

template <typename... Ts>
[[deprecated("[type]")]]
constexpr void print_type()
{
}

template <auto... Ts>
[[deprecated("[type]")]]
constexpr void print_vals()
{
}

#include <string_view>

template <typename T>
consteval std::string_view get_real_type_name()
{
#ifdef __GNUC__
    std::string_view name = __PRETTY_FUNCTION__;
    // Extract from "consteval std::string_view get_real_type_name() [with T = actual_type]"
    size_t start = name.find("T = ") + 4;
    size_t end   = name.find_last_of(']');
    return name.substr(start, end - start);
#elif defined(_MSC_VER)
    std::string_view name = __FUNCSIG__;
    // Extract from MSVC signature format
    size_t start = name.find('<') + 1;
    size_t end   = name.find_last_of('>');
    return name.substr(start, end - start);
#else
    return typeid(T).name(); // Fallback, may be mangled
#endif
}

using Catch::Approx;

template <typename T, size_t Width>
using simd = kfr::vec<T, Width>;

// --- Literal for ScalarView ---

constexpr auto operator"" _u(unsigned long long x) { return static_cast<size_t>(x); }

// --- Range: runtime and compile-time support ---

struct runtime_marker
{
    template <typename T>
    constexpr operator T() const
    {
        return T{};
    }
};

struct NoTag
{
};

template <typename T>
concept maybe_constant_value = requires {
    { T::is_constant } -> std::convertible_to<bool>;
};

template <typename T>
concept is_constant_value = maybe_constant_value<T> && (bool(T::is_constant) == true);

template <typename T>
concept is_runtime_value = maybe_constant_value<T> && (bool(T::is_constant) == false);

template <typename T>
concept has_tag = requires { typename T::tag; };

template <typename TagA, typename TagB>
constexpr bool tag_mismatch_impl()
{
    if constexpr (std::is_same_v<TagA, NoTag> || std::is_same_v<TagB, NoTag>)
    {
        return false;
    }

    constexpr auto match = std::is_same_v<TagA, TagB>;
    return !match;
}

template <typename A, typename B>
constexpr bool tag_mismatch()
{
    if constexpr (has_tag<A> && has_tag<B>)
    {
        using TagA = typename A::tag;
        using TagB = typename B::tag;
        return tag_mismatch_impl<TagA, TagB>();
    }
    else
    {
        return false;
    }
}

template <typename Storage, typename Tag = NoTag>
struct runtime_value
{
    using value_t = Storage;
    using tag     = Tag;

    template <typename Input>
    constexpr runtime_value(Input const& v) : value{ static_cast<Storage>(v) }
    {
        static_assert((!tag_mismatch<runtime_value, Input>()), "Tag mismatch");
    }

    template <is_runtime_value Input>
    constexpr runtime_value(Input const& v) : value{ static_cast<Storage>(v.get()) }
    {
        static_assert((!tag_mismatch<runtime_value, Input>()), "Tag mismatch");
    }

    static constexpr bool is_constant = false;
    static constexpr auto const_value = runtime_marker{};

    value_t value;

    constexpr auto& get() const { return value; }
    constexpr auto strip() const { return runtime_value<Storage>{ value }; }
    constexpr operator value_t() const { return get(); }
    constexpr bool operator==(auto other) const { return static_cast<decltype(other)>(value) == other; }
};

template <typename Input>
runtime_value(Input) -> runtime_value<typename std::remove_cvref_t<Input>>;

struct const_init
{
};

template <typename Storage, Storage Value, typename Tag = NoTag>
struct constant_value
{
    using value_t = Storage;
    using tag     = Tag;

    template <typename Input>
    constexpr constant_value(Input v)
    {
        static_assert(Input::is_constant, "Value must be constant");
        constexpr auto val = v.get();
        static_assert(v == Value, "Value mismatch");
    }

    constexpr constant_value(const_init) {};
    constexpr constant_value() = default;

    static constexpr bool is_constant = true;
    static constexpr auto const_value = Value;

    constexpr auto& get() const { return const_value; }
    constexpr auto strip() const { return constant_value<Storage, Value>{}; }
    constexpr operator value_t() const { return get(); }
    constexpr bool operator==(auto other) const { return get() == other; }
};

template <auto V>
concept is_runtime_marker_value = std::same_as<std::remove_cvref_t<decltype(V)>, runtime_marker>;

template <typename Storage, auto Value, typename Tag = NoTag>
struct c_value : std::conditional_t<is_runtime_marker_value<Value>, runtime_value<Storage>, constant_value<Storage, static_cast<Storage>(Value), Tag>>
{
};

template <is_constant_value Input>
c_value(Input) -> c_value<typename Input::value_t, Input::const_value>;

template <is_runtime_value Input>
c_value(Input) -> c_value<typename Input::value_t, runtime_marker{}>;

template <typename Input>
c_value(Input) -> c_value<Input, runtime_marker{}>;

template <typename T>
constexpr auto unwrap_const_value();

template <auto... Consts>
struct const_pack
{
    template <template <auto...> typename BaseT>
    using apply = BaseT<Consts...>;

    static constexpr auto append(auto newConst) { return const_pack<Consts..., newConst>{}; }

    static constexpr auto size   = sizeof...(Consts);
    static constexpr auto values = std::make_tuple(Consts...);

    template <size_t Index, auto Value, size_t I, typename Pack>
    static constexpr auto replace_impl()
    {
        if constexpr (Index == I)
        {
            using Next = decltype(Pack::append(Value));
            return replace_impl<Index, Value, I + 1, Next>();
        }
        else if constexpr (Index == size)
        {
            return Pack{};
        }
        else
        {
            using Next = decltype(Pack::append(std::get<I>(values)));
            return replace_impl<Index, Value, I + 1, Next>();
        }
    }

    template <size_t Index, auto Value>
    static constexpr auto replace()
    {
        return replace_impl<Index, Value, 0, const_pack<>>();
    }
};

template <auto V>
concept is_const_pack = requires { V.values; };

template <typename T>
concept has_const_values = requires(T t) { typename T::const_values_t; };

template <typename Expected, typename V>
constexpr auto unwrap_const_value_for()
{
    constexpr auto constructed = Expected{ std::declval<V>() };
    return constructed.const_values;
}

template <typename... T>
constexpr auto unwrap_const_values()
{
    return const_pack<unwrap_const_value<T>()...>{};
}

template <auto... Values>
using Unwrapper = const_pack<unwrap_const_value<std::remove_cvref_t<decltype(Values)>()>...>;

template <typename T>
constexpr auto unwrap_const_value()
{
    using Base = std::remove_cvref_t<T>;

    if constexpr (has_const_values<Base>)
    {
        // return decltype(Base::const_values)::unwrapped_values;
        using U = Base::const_values_t::template apply<Unwrapper>;
        return Base::const_values;
    }
    else if constexpr (is_constant_value<Base>)
    {
        return Base::const_value;
    }
    else
    {
        return runtime_marker{};
    }
}

template <auto V>
constexpr auto unwrap_const_value_v()
{
    return unwrap_const_value<decltype(V)>();
}

template <auto V, typename T = std::remove_cvref_t<decltype(V)>>
constexpr auto cv{ c_value<T, V>{} };

constexpr auto r = runtime_value{ 10 };
static_assert(r.is_constant == false);
constexpr auto a = c_value{ 10 };
static_assert(a.is_constant == false);
constexpr auto b = c_value{ r };
static_assert(b.is_constant == false);
static_assert(std::is_same_v<decltype(a), decltype(b)>);

constexpr auto c = cv<10>;
static_assert(c.is_constant == true);
constexpr auto d = c_value{ c };
static_assert(std::is_same_v<decltype(c), decltype(d)>);

template <typename Storage, typename Tag = NoTag>
struct tag_spec
{
    using storage = Storage;
    using tag     = Tag;
};

template <typename T>
concept is_tag_spec = requires(T t) {
    typename T::storage;
    typename T::tag;
};

template <is_tag_spec Spec, auto ConstValue>
struct tagged_value : c_value<typename Spec::storage, ConstValue, typename Spec::tag>
{
    using base = c_value<typename Spec::storage, ConstValue, typename Spec::tag>;

    using spec    = Spec;
    using tag     = Spec::tag;
    using value_t = Spec::storage;

    static constexpr auto as_const(auto NewConstValue) { return tagged_value<Spec, NewConstValue>{ NewConstValue }; };

    template <typename NewSpec>
    constexpr auto as()
    {
        return tagged_value<NewSpec, ConstValue>{ this->get() };
    }

    template <typename InSpec, auto NewConstValue>
    using replace_with_const = std::conditional_t<std::is_same_v<InSpec, Spec>, tagged_value<InSpec, NewConstValue>, tagged_value<InSpec, ConstValue>>;

    template <typename Input>
    constexpr tagged_value(Spec, Input v) : base{ v }
    {
        static_assert((!tag_mismatch<tagged_value, Input>()), "Tag mismatch");
    }

    template <typename Input>
    constexpr tagged_value(Input v) : base{ v }
    {
        static_assert((!tag_mismatch<tagged_value, Input>()), "Tag mismatch");
    }
};

template <is_tag_spec Spec, typename Input>
tagged_value(Spec, Input) -> tagged_value<Spec, unwrap_const_value<Input>()>;

// // clang-format off
namespace props
{

using rows       = tag_spec<size_t, struct row_tag>;
using cols       = tag_spec<size_t, struct col_tag>;
using row_offset = tag_spec<size_t, struct row_offset_tag>;
using col_offset = tag_spec<size_t, struct col_offset_tag>;
using fill_range = tag_spec<bool, struct fill_range_tag>;

constexpr auto rows_v       = rows{};
constexpr auto cols_v       = cols{};
constexpr auto row_offset_v = row_offset{};
constexpr auto col_offset_v = col_offset{};
constexpr auto fill_range_v = fill_range{};

}; // namespace props
// // clang-format on

template <auto Cv>
struct has_rows : tagged_value<props::rows, Cv>
{
    using base = tagged_value<props::rows, Cv>;
    using base::base;

    constexpr auto const rows() const { return base::get(); }
};

template <typename Input>
has_rows(Input) -> has_rows<unwrap_const_value<Input>()>;

template <auto Cv>
struct has_cols : tagged_value<props::cols, Cv>
{
    using base = tagged_value<props::cols, Cv>;
    using base::base;

    constexpr auto const cols() const { return base::get(); }
};

template <typename Input>
has_cols(Input) -> has_cols<unwrap_const_value<Input>()>;

template <auto Cv>
struct has_fill_range : tagged_value<props::fill_range, Cv>
{
    using base = tagged_value<props::fill_range, Cv>;
    using base::base;

    constexpr auto const fill_range() const { return base::get(); }
};

template <typename Input>
has_fill_range(Input) -> has_fill_range<unwrap_const_value<Input>()>;

template <auto Cv>
struct has_row_offset : tagged_value<props::row_offset, Cv>
{
    using base = tagged_value<props::row_offset, Cv>;
    using base::base;

    constexpr auto const row_offset() const { return base::get(); }
};

template <typename Input>
has_row_offset(Input) -> has_row_offset<unwrap_const_value<Input>()>;

template <auto Cv>
struct has_col_offset : tagged_value<props::col_offset, Cv>
{
    using base = tagged_value<props::col_offset, Cv>;
    using base::base;

    constexpr auto const col_offset() const { return base::get(); }
};

template <typename Input>
has_col_offset(Input) -> has_col_offset<unwrap_const_value<Input>()>;

template <typename Tag, typename T>
constexpr bool matches_tag = std::is_same_v<T, Tag>;

template <typename T>
concept has_subtypes = requires(T t) { typename T::subtypes; };

template <typename Tag, typename Tuple, std::size_t I = 0>
consteval auto matching_type_impl()
{
    if constexpr (I >= std::tuple_size_v<Tuple>)
    {
        return type_code<void>{};
    }
    else
    {
        using T = std::tuple_element_t<I, Tuple>;

        if constexpr (has_subtypes<T>)
        {
            constexpr auto code = matching_type_impl<Tag, typename T::subtypes>();
            if constexpr (!std::is_same_v<typename decltype(code)::type, void>)
            {
                return code;
            }
            else
            {
                return matching_type_impl<Tag, Tuple, I + 1>();
            }
        }
        else
        {
            if constexpr (matches_tag<Tag, typename T::tag>)
            {
                return type_code<std::tuple_element_t<I, Tuple>>{};
            }
            else
            {
                return matching_type_impl<Tag, Tuple, I + 1>();
            }
        }
    }
}

template <typename Tag, typename Tuple, std::size_t I = 0>
consteval auto matching_type_index_impl()
{
    if constexpr (I >= std::tuple_size_v<Tuple>)
    {
        return -1;
    };

    using T = std::tuple_element_t<I, Tuple>;

    if constexpr (has_tag<T>)
    {
        if constexpr (matches_tag<Tag, typename T::tag>)
        {
            return I;
        }
        else
        {
            return matching_type_index_impl<Tag, Tuple, I + 1>();
        }
    }
    else
    {
        return -1;
    }
}

template <typename Tag, typename Tuple>
using matching_type = decltype(matching_type_impl<Tag, Tuple>())::type;

template <typename Tag, typename Tuple>
constexpr auto matching_type_index = matching_type_index<Tag, Tuple>();

template <template <auto...> typename T, auto Value>
struct infer_base
{
    using base = T<Value>;
};

template <template <auto...> typename T, auto... Args, const_pack<Args...> Value>
struct infer_base<T, Value>
{
    using base = T<Args...>;
};

template <auto... Args>
constexpr auto first()
{
    return Args...[0];
}

template <template <auto...> typename... BaseT>
struct properties
{
    template <auto... Consts>
    struct base_impl : infer_base<BaseT, Consts>::base...
    {
        static_assert(sizeof...(BaseT) == sizeof...(Consts), "Must provide a constant value for each property.");

        using const_values_t               = const_pack<Consts...>;
        static constexpr auto const_values = const_pack<Consts...>{};
        using subtypes                     = std::tuple<BaseT<Consts>...>;
        static constexpr auto subtypes_v   = std::tuple<type_code<BaseT<Consts>>...>{};
        static constexpr auto is_constant  = (BaseT<Consts>::is_constant && ...);

        template <typename Spec, auto NewConstValue>
        using replace_with_const = base_impl<BaseT<Consts>::template replace_with_const<Spec, NewConstValue>::const_value...>;

        constexpr base_impl(base_impl&)       = default;
        constexpr base_impl(const base_impl&) = default;

        template <typename... U>
            requires(sizeof...(U) == sizeof...(Consts))
        constexpr base_impl(U&&... inputs) : infer_base<BaseT, Consts>::base(std::forward<U>(inputs))...
        {
        }

        template <is_tag_spec Spec>
        static constexpr auto prop_t(Spec = {})
        {
            using Type = matching_type<typename Spec::tag, subtypes>;
            return type_code<Type>{};
        }

        template <is_tag_spec Spec>
        constexpr auto prop(Spec = {}) const
        {
            return prop<typename Spec::tag>();
        }

        template <typename Tag>
        constexpr auto prop() const
        {
            using DetectedBase = matching_type<Tag, std::tuple<BaseT<Consts>...>>;
            return static_cast<DetectedBase const&>(*this);
        }

        template <is_tag_spec Spec>
        constexpr auto operator[](Spec spec = {}) const
        {
            return prop(spec).get();
        }

        template <size_t Index>
        constexpr auto prop_at() const
        {
            using Base = std::tuple_element_t<Index, std::tuple<BaseT<Consts>...>>;
            return static_cast<Base const&>(*this);
        }

        template <is_tag_spec Spec>
        constexpr auto value_at(Spec = {}) const
        {
            using DetectedBase   = matching_type<typename Spec::tag, std::tuple<BaseT<Consts>...>>;
            constexpr auto value = DetectedBase::get();
            return DetectedBase::get();
        }

        template <size_t Index>
        constexpr auto value_at() const
        {
            using Base = std::tuple_element_t<Index, std::tuple<BaseT<Consts>...>>;
            return Base::get();
        }

        template <typename NewType, size_t I = 0, typename... Args>
        static constexpr auto as_const_impl(const auto& source, Args... args)
        {
            if constexpr (I == std::tuple_size_v<subtypes>)
            {
                return NewType{ args... };
            }
            else
            {
                using NewSubType = std::remove_cvref_t<std::tuple_element_t<I, typename NewType::subtypes>>;
                if constexpr (NewSubType::is_constant)
                {
                    return as_const_impl<NewType, I + 1>(source, args..., const_init{});
                }
                else
                {
                    return as_const_impl<NewType, I + 1>(source, args..., source->template prop_at<I>());
                }
            }
        }

        template <typename Spec>
        constexpr auto as_const(Spec, auto newConstValue) const
        {
            using NewType = replace_with_const<Spec, newConstValue>;
            return as_const_impl<NewType>(this);
        }
    };

    template <auto CT, typename Seq>
    struct base_unwrapped;

    template <auto CT, std::size_t... Is>
    struct base_unwrapped<CT, std::index_sequence<Is...>> : BaseT<std::get<Is>(decltype(CT)::values)>...
    {
        static_assert(sizeof...(BaseT) == sizeof...(Is), "Must provide a constant value for each property.");
        using type = base_impl<std::get<Is>(decltype(CT)::values)...>;
    };

    template <auto... ConstValues>
    static constexpr auto make_base()
    {
        if constexpr (sizeof...(ConstValues) == 1 && is_const_pack<ConstValues...[0]>)
        {
            constexpr auto ConstPack = ConstValues...[0];
            using BaseType           = typename base_unwrapped<ConstPack, std::make_index_sequence<ConstPack.size>>::type;
            return type_code<BaseType>{};
        }
        else
        {
            using BaseType = base_impl<ConstValues...>;
            return type_code<BaseType>{};
        }
    }

    template <auto... ConstValues>
    using base = decltype(make_base<ConstValues...>())::type;
};

template <auto... Consts>
struct has_size : properties<has_rows, has_cols>::base<Consts...>
{
    using base = properties<has_rows, has_cols>::base<Consts...>;
    using base::base;
};

template <typename... Inputs>
has_size(Inputs...) -> has_size<unwrap_const_value<Inputs>()...>;

template <typename T>
concept is_size = requires(T t) {
    { t.rows() } -> std::convertible_to<size_t>;
    { t.cols() } -> std::convertible_to<size_t>;
};

template <auto... Cvs>
struct has_offset : properties<has_row_offset, has_col_offset>::base<Cvs...>
{
    using base = properties<has_row_offset, has_col_offset>::base<Cvs...>;
    using base::base;
};

template <typename... Inputs>
has_offset(Inputs...) -> has_offset<unwrap_const_value<Inputs>()...>;

template <auto... Cvs>
struct rect : properties<has_size, has_offset>::base<Cvs...>
{
    using base = properties<has_size, has_offset>::base<Cvs...>;
    using base::base;
};

template <typename... Inputs>
rect(Inputs...) -> rect<unwrap_const_value<Inputs>()...>;

// static_assert(std::is_same_v<decltype(c_value{ 10 }), c_value<int, runtime_marker{}>>);
// static_assert(std::is_same_v<decltype(c_value{ cv<10> }), c_value<int, 10>>);
// static_assert(!c_value{ 10 }.is_constant);
// static_assert(c_value{ cv<10> }.is_constant);
// static_assert(c_value{ cv<10> }.get() == 10);
// static_assert(c_value{ 10 }.get() == 10);
// static_assert(sizeof(c_value{ 10 }) == sizeof(int));
// static_assert(sizeof(c_value{ cv<10> }) == 1);

// static_assert(sizeof(has_size{ cv<10>, cv<10> }) == 1);
const auto size = has_size{ cv<0>, cv<0> };
const auto off  = has_offset{ cv<0>, cv<0> };

static_assert(std::is_base_of<properties<has_rows, has_cols>::base_impl<0, 0>, decltype(size)>::value);
static_assert(std::is_base_of<properties<has_rows, has_cols>::base<unwrap_const_value_v<cv<0>>(), unwrap_const_value_v<cv<0>>()>, decltype(size)>::value);
static_assert(std::is_base_of<properties<has_row_offset, has_col_offset>::base_impl<0, 0>, decltype(off)>::value);

using rect_t = rect<unwrap_const_value<decltype(size)>(), unwrap_const_value<decltype(off)>()>;
using subs   = rect_t::subtypes;
static_assert(std::is_same<decltype(unwrap_const_value<decltype(size)>()), const_pack<0, 0>>::value);
static_assert(std::is_base_of<properties<has_size, has_offset>::base<const_pack<0, 0>{}, const_pack<0, 0>{}>, rect_t>::value);
constexpr auto bar = rect_t{ size, off };

static_assert(sizeof(rect{ has_size{ cv<0>, cv<0> }, has_offset{ cv<0>, cv<0> } }) == 1);
static_assert(sizeof(rect{ has_size{ cv<0>, cv<0> }, has_offset{ cv<0>, cv<0> } }) == 1);

constexpr auto consts = const_pack<unwrap_const_value<decltype(cv<10>)>(), unwrap_const_value<decltype(cv<10>)>()>{};
static_assert(has_size<consts>{ cv<10>, cv<10> }.cols() == 10);

static_assert(has_rows{ cv<10> }.rows() == 10);
static_assert(has_rows{ cv<10> }.is_constant);

static_assert(sizeof(has_rows{ cv<10_u> }) == 1);

static_assert(sizeof(size_t) == 8);
static_assert(has_size{ cv<10>, cv<10> }.rows() == 10);
static_assert(!tag_mismatch<decltype(has_rows{ cv<10> }), decltype(has_rows{ cv<10> })>());
static_assert(tag_mismatch<decltype(has_rows{ cv<10> }), decltype(has_cols{ cv<10> })>());

static_assert(has_size{ has_rows{ cv<10> }, cv<11> }.rows() == 10);
static_assert(has_size{ has_rows{ cv<10> }, cv<11> }[props::rows_v] == 10);
static_assert(sizeof(decltype(has_size{ cv<10>, cv<10> })) == 1);
static_assert(sizeof(has_size{ cv<10>, cv<10> }) == 1);
static_assert(sizeof(has_size{ cv<10>, 10 }) == sizeof(size_t));
static_assert(sizeof(has_size{ 10, 10 }) == sizeof(size_t) * 2);
constexpr auto sz = has_size{ 10, 10 };
static_assert(decltype(has_rows{ 10 })::is_constant != true);
static_assert(decltype(has_rows{ 10 })::replace_with_const<props::rows, 10>::is_constant == true);
static_assert(has_size{ 10, 10 }.prop(props::rows_v).is_constant != true);
// static_assert(decltype(has_size{ 10, 10 })::replace_with_const<props::rows, 10>::prop_t<props::rows>::is_constant == true);
// const auto sz1 = sz.as_const<props::rows, cv<10>>();
constexpr auto sz2 = sz.as_const(props::rows_v, cv<123>);
// static_assert(decltype(sz2)::template prop_t<props::rows>::is_constant == true);

template <auto... Cvs>
struct has_range : properties<has_rows, has_row_offset>::base<Cvs...>
{
    using base = properties<has_rows, has_row_offset>::base<Cvs...>;
    using base::base;
};

template <typename... Inputs>
has_range(Inputs...) -> has_range<unwrap_const_value<Inputs>()...>;

template <is_size Size>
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
    constexpr size_t R = max_value<typename decltype(Sizes::prop_t(props::cols_v))::type...>::value();
    constexpr size_t C = max_value<typename decltype(Sizes::prop_t(props::rows_v))::type...>::value();
    const size_t rows  = std::max({ sizes.rows()... });
    const size_t cols  = std::max({ sizes.cols()... });

    if constexpr (R != std::dynamic_extent && C != std::dynamic_extent)
        return has_size{ cv<C>, cv<R> };
    else if constexpr (R != std::dynamic_extent)
        return has_size{ cv<C>, cols };
    else if constexpr (C != std::dynamic_extent)
        return has_size(rows, cv<R>);
    else
        return has_size(rows, cols);
}

template <typename... Inputs>
constexpr auto maxSizeFromInputs(const Inputs&... inputs)
{
    return makeMaxSize(inputs.extents()...);
}

constexpr auto sa = has_size{ cv<10>, cv<20> };
constexpr auto sb = has_size{ cv<30>, cv<10> };
constexpr auto sc = has_size{ 10, cv<20> };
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

// indexA = [ 0, 1, 2, 3, 4, 5, 6 ];
// indexb = [ 0, 1, 2, 3, 4, 5, 6 ];

// value = array[index];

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

// namespace array_ops
// {
// template <typename T, size_t N>
// inline std::array<T, N> operator+(const std::array<T, N>& a, const std::array<T, N>& b)
// {
//     return array_kernels::add(a, b);
// }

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

    constexpr Subview(InputView in, SizeType ex, OffsetType off = has_offset{ cv<0>, cv<0> }) : input(std::move(in)), size_info(std::move(ex)), offset_info(std::move(off)) {}

    template <typename I, typename J>
    constexpr value_type operator()(I i, J j) const
    {
        return input(offset_info.row_offset() + i, offset_info.col_offset() + j);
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

    constexpr auto subview(auto ext, auto off = has_offset{ cv<0>, cv<0> }) const { return Subview{ *this, ext, off }; }
};

// Convenience factory
template <typename T, typename R, typename C>
auto makeBlockView(T* data, R rows, C cols)
{
    const auto ext = has_size{ rows, cols };
    return BlockView<T, decltype(ext)>(data, ext);
}

// --- ScalarView (broadcast constant) ---

template <typename T>
struct ScalarView
{
    using value_type = T;
    T value;

    constexpr ScalarView(T v) : value(v) {}

    constexpr auto extents() const { return has_size{ cv<1>, cv<1> }; }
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

// // --- Compile-time Utilities ---

// template <typename T>
// constexpr size_t extractValueOrDynamic(T x)
// {
//     if constexpr (IsIntegralConstant<std::remove_cvref_t<T>>::value)
//         return std::remove_cvref_t<T>::value;
//     else
//         return std::dynamic_extent;
// }

// // --- Compile-time Utilities ---

// template <typename T>
// constexpr auto valueOf(T x)
// {
//     if constexpr (IsIntegralConstant<std::remove_cvref_t<T>>::value)
//         return std::remove_cvref_t<T>::value;
//     else
//         return x;
// }

// --- Expression View (lazy evaluation) ---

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
        auto ext = has_size{ rowCount, colCount };
        auto off = has_offset{ rowOffset, colOffset };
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

// New properties for input rectangle information
namespace props
{
using input_rows       = tag_spec<size_t, struct input_row_tag>;
using input_cols       = tag_spec<size_t, struct input_col_tag>;
using input_row_offset = tag_spec<size_t, struct input_row_offset_tag>;
using input_col_offset = tag_spec<size_t, struct input_col_offset_tag>;

constexpr auto input_rows_v       = input_rows{};
constexpr auto input_cols_v       = input_cols{};
constexpr auto input_row_offset_v = input_row_offset{};
constexpr auto input_col_offset_v = input_col_offset{};
} // namespace props

template <auto Cv>
struct has_input_rows : tagged_value<props::input_rows, Cv>
{
    using base = tagged_value<props::input_rows, Cv>;
    using base::base;
    constexpr auto const input_rows() const { return base::get(); }
};

template <typename Input>
has_input_rows(Input) -> has_input_rows<unwrap_const_value<Input>()>;

template <auto Cv>
struct has_input_cols : tagged_value<props::input_cols, Cv>
{
    using base = tagged_value<props::input_cols, Cv>;
    using base::base;
    constexpr auto const input_cols() const { return base::get(); }
};

template <typename Input>
has_input_cols(Input) -> has_input_cols<unwrap_const_value<Input>()>;

template <auto Cv>
struct has_input_row_offset : tagged_value<props::input_row_offset, Cv>
{
    using base = tagged_value<props::input_row_offset, Cv>;
    using base::base;
    constexpr auto const input_row_offset() const { return base::get(); }
};

template <typename Input>
has_input_row_offset(Input) -> has_input_row_offset<unwrap_const_value<Input>()>;

template <auto Cv>
struct has_input_col_offset : tagged_value<props::input_col_offset, Cv>
{
    using base = tagged_value<props::input_col_offset, Cv>;
    using base::base;
    constexpr auto const input_col_offset() const { return base::get(); }
};

template <typename Input>
has_input_col_offset(Input) -> has_input_col_offset<unwrap_const_value<Input>()>;

template <auto... Cvs>
struct has_input_size : properties<has_input_rows, has_input_cols>::base<Cvs...>
{
    using base = properties<has_input_rows, has_input_cols>::base<Cvs...>;
    using base::base;
};

template <typename... Inputs>
has_input_size(Inputs...) -> has_input_size<unwrap_const_value<Inputs>()...>;

template <auto... Ns>
has_input_size(const has_input_size<Ns...>&) -> has_input_size<Ns...>;

template <auto... Ns>
has_input_size(has_input_size<Ns...>&&) -> has_input_size<Ns...>;

template <auto... Cvs>
struct has_input_offset : properties<has_input_row_offset, has_input_col_offset>::base<Cvs...>
{
    using base = properties<has_input_row_offset, has_input_col_offset>::base<Cvs...>;
    using base::base;
};

template <auto... Ns>
has_input_offset(const has_input_offset<Ns...>&) -> has_input_offset<Ns...>;

template <auto... Ns>
has_input_offset(has_input_offset<Ns...>&&) -> has_input_offset<Ns...>;

template <typename... Inputs>
has_input_offset(Inputs...) -> has_input_offset<unwrap_const_value<Inputs>()...>;

template <auto... Cvs>
struct has_input_rect : properties<has_input_size, has_input_offset>::base<Cvs...>
{
    using base = properties<has_input_size, has_input_offset>::base<Cvs...>;
    using base::base;
};

template <typename... Inputs>
has_input_rect(Inputs...) -> has_input_rect<unwrap_const_value<Inputs>()...>;

// --- ResampledView: Bi-linear interpolation for resampling 2D data ---

template <MxNView InputView, auto... Cvs>
struct ResampledView : properties<has_size, has_input_rect, has_fill_range>::base<Cvs...>
{
    using value_type = typename InputView::value_type;
    using base       = properties<has_size, has_input_rect, has_fill_range>::base<Cvs...>;

    InputView input;

    constexpr ResampledView(auto view, auto output_size, auto input_rect, auto fill_range) : input{ view }, base{ output_size, input_rect, fill_range } {}

    template <IsIntegerLike I, IsIntegerLike J>
    constexpr value_type operator()(I inI, J inJ) const
    {
        const auto i         = valueOf(inI);
        const auto j         = valueOf(inJ);
        const auto inRowSpan = this->input_rows() - 1;
        const auto inColSpan = this->input_cols() - 1;
        const auto inset     = this->fill_range() ? 1 : 0;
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
        value_type v00       = input(ii + this->input_row_offset(), jj + this->input_col_offset());
        value_type v01       = input(ii + this->input_row_offset(), jj1 + this->input_col_offset());
        value_type v10       = input(ii1 + this->input_row_offset(), jj + this->input_col_offset());
        value_type v11       = input(ii1 + this->input_row_offset(), jj1 + this->input_col_offset());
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
        auto ext = has_size{ rowCount, colCount };
        auto off = has_offset{ rowOffset, colOffset };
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

// // --- ASCII Plotters for Debugging ---

// template <MxNView V>
// void plotAscii(const V& v, int height = 20, typename V::value_type min = 0.0, typename V::value_type max = 1.0)
// {
//     static_assert(std::is_arithmetic_v<typename V::value_type>);
//     std::vector<typename V::value_type> values;
//     if (v.rows() == 1)
//     {
//         values.resize(v.cols());
//         for (size_t j = 0; j < v.cols(); ++j)
//             values[j] = v(0, j);
//     }
//     else if (v.cols() == 1)
//     {
//         values.resize(v.rows());
//         for (size_t i = 0; i < v.rows(); ++i)
//             values[i] = v(i, 0);
//     }
//     else
//         throw std::runtime_error("plotAscii: requires Mx1 or 1xN view");
//     for (int h = height - 1; h >= 0; --h)
//     {
//         auto threshold = min + (max - min) * (static_cast<double>(h) / (height - 1));
//         for (auto val : values)
//             std::cout << (val >= threshold ? "█" : " ");
//         std::cout << '\n';
//     }
//     std::cout << std::string(values.size(), '-') << '\n';
// }
// template <typename V>
// void plotBlock(const V& block, int height = 20, auto min = 0.0, auto max = 1.0)
// {
//     for (size_t i = 0; i < block.rows(); ++i)
//     {
//         std::cout << "Voice " << i << ":\n";
//         plotAscii(block.subview(cv<1>, block.cols(), i, 0), height, min, max);
//         std::cout << '\n';
//     }
// }

// // ===================================================================
// //                                 TESTS
// // ===================================================================

constexpr size_t M = 1; // Default voices
constexpr size_t N = 1; // Default samples

TEST_CASE("BlockView broadcasts correctly", "[BlockView]")
{
    float data[] = { 1.0f };
    auto block   = makeBlockView(data, cv<1>, cv<1>);
    CHECK(block(0, 0) == Approx(1.0f));
}

TEST_CASE("ScalarView works like a broadcasted literal", "[ScalarView]")
{
    ScalarView<float> scalar(5.0f);
    CHECK(scalar(0, 0) == Approx(5.0f));
    CHECK(scalar(999, 999) == Approx(5.0f));
}

TEST_CASE("ResampledView interpolates correctly", "[ResampledView]")
{
    std::array<float, 4> grid = { 0.0f, 1.0f, 2.0f, 3.0f }; // 2x2 grid
    auto block                = makeBlockView(grid.data(), cv<2>, cv<2>);

    constexpr auto input_size   = has_input_size{ block.prop(props::rows_v).strip(), block.prop(props::cols_v).strip() };
    constexpr auto input_offset = has_input_offset{ cv<0>, cv<0> };
    const auto input_rect       = has_input_rect{ input_size, input_offset };
    const auto out_size         = has_size{ cv<5>, cv<5> };
    const auto fill_range       = has_fill_range{ cv<false> };
    const auto view             = ResampledView{ block, out_size, input_rect, cv<true> };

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

    ResampledView view2{ block, has_size{ cv<4>, cv<4> }, input_rect, cv<false> };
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
    auto block                = makeBlockView(grid.data(), cv<3>, cv<3>);
    // For now, let's test subview via direct construction with simple offset
    auto sub = Subview{ block, has_size{ cv<2>, cv<2> }, has_offset{ cv<1>, cv<1> } };
    CHECK(sub(0, 0) == Approx(5));
    CHECK(sub(1, 1) == Approx(9));
}

TEST_CASE("ExprView handles unary and binary ops", "[ExprView]")
{
    std::array<float, 4> a = { 1, 2, 3, 4 };
    std::array<float, 4> b = { 10, 20, 30, 40 };
    auto A                 = makeBlockView(a.data(), cv<2>, cv<2>);
    auto B                 = makeBlockView(b.data(), cv<2>, cv<2>);
    auto expr              = ExprView([](float x, float y) { return x + y; }, A, B);
    CHECK(expr(0, 0) == Approx(11.0f));
    CHECK(expr(1, 1) == Approx(44.0f));
}

TEST_CASE("Chained expressions evaluate correctly", "[ExprView][Chain]")
{
    std::array<float, 4> a = { 1, 2, 3, 4 };
    std::array<float, 4> b = { 1, 1, 1, 1 };
    auto A                 = makeBlockView(a.data(), cv<2>, cv<2>);
    auto B                 = makeBlockView(b.data(), cv<2>, cv<2>);
    auto add               = ExprView([](float x, float y) { return x + y; }, A, B);
    auto square            = ExprView([](float x) { return x * x; }, add);
    CHECK(square(0, 0) == Approx(4.0f));
    CHECK(square(1, 1) == Approx(25.0f));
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
    auto A                    = makeBlockView(raw.data(), cv<4>, cv<4>);
    auto sqrt_A               = kernels::sqrt(A);
    auto mul_expr             = kernels::mul(sqrt_A, 2.0_s);
    auto expr                 = kernels::add(mul_expr, 1.0_s);
    auto sub                  = expr.subview(2, 2, 1, 1);
    CHECK(sub(0, 0) == Approx(2.0f * std::sqrt(5.0f) + 1.0f).margin(0.01f));
    CHECK(sub(1, 1) == Approx(2.0f * std::sqrt(10.0f) + 1.0f).margin(0.01f));
}

// template <typename T>
// auto make_random_arrays()
// {
//     constexpr auto size = std::tuple_size<T>::value;
//     std::array<T, 4> arr;

//     // Seed from high-resolution clock to avoid compile-time determinism
//     std::mt19937 rng(static_cast<unsigned>(std::chrono::high_resolution_clock::now().time_since_epoch().count()));
//     std::uniform_real_distribution<float> dist(0.0f, 1.0f);

//     for (int j = 0; j < 4; ++j)
//         for (int i = 0; i < size; ++i)
//             arr[j][i] = dist(rng);

//     return arr;
// }

// template <typename k>
// auto op(auto x, auto y)
// {
//     using namespace array_ops;
//     // return x * y - y / (x + y);
//     return k::sqrt(x) + k::log(y) + x * y - y / (x + y);
//     // return x * y;
// }

// auto test_simd(auto B)
// {
//     constexpr auto Width = 4;
//     auto expr2           = op<kernels>(B, B);
//     return std::make_tuple(expr2(cv<0>, Range<Width>(cv<0>)), expr2(cv<1>, Range<Width>(cv<0>)), expr2(cv<2>, Range<Width>(cv<0>)), expr2(cv<3>, Range<Width>(cv<0>)));
// }

// auto test_simd_2(auto B)
// {
//     constexpr auto Width = 2;
//     auto expr2           = op<kernels>(B, B);
//     return std::make_tuple(expr2(cv<0>, Range<Width>(cv<0>)), expr2(cv<1>, Range<Width>(cv<0>)), expr2(cv<2>, Range<Width>(cv<0>)), expr2(cv<3>, Range<Width>(cv<0>)), expr2(cv<4>, Range<Width>(cv<0>)), expr2(cv<5>, Range<Width>(cv<0>)), expr2(cv<6>, Range<Width>(cv<0>)),
//                            expr2(cv<7>, Range<Width>(cv<0>)));
// }

// auto test_simd_16(auto B)
// {
//     constexpr auto Width = 16;
//     auto expr2           = op<kernels>(B, B);
//     return std::make_tuple(expr2(cv<0>, Range<Width>(cv<0>)));
// }

// auto test_simd_8(auto B)
// {
//     constexpr auto Width = 8;
//     auto expr2           = op<kernels>(B, B);
//     return std::make_tuple(expr2(cv<0>, Range<Width>(cv<0>)), expr2(cv<1>, Range<Width>(cv<0>)));
// }

// auto test_kfr(auto a, auto b, auto c, auto d)
// {
//     // auto a = kfr::read<4>(&in[0]);
//     // auto b = kfr::read<4>(&in[4]);
//     // auto c = kfr::read<4>(&in[8]);
//     // auto d = kfr::read<4>(&in[12]);
//     // return std::make_tuple(op<kfr_kernels>(a, a), op<kfr_kernels>(b, b), op<kfr_kernels>(c, c), op<kfr_kernels>(d, d));
// }

// auto test_raw(std::array<float, 16> in)
// {
//     std::array<float, 16> result;
//     for (int i = 0; i < 16; ++i)
//     {
//         result[i] = op<kfr_kernels>(in[i], in[i]);
//     }
//     return result;
// }

// auto test_raw_inplace(std::array<float, 16> in)
// {
//     for (int i = 0; i < 16; ++i)
//     {
//         in[i] = op<kfr_kernels>(in[i], in[i]);
//     }
//     return in;
// }

// auto test_raw_16(std::array<float, 16> in) { return op<array_kernels>(in, in), op<array_kernels>(in, in); }

// auto test_raw_8(std::array<float, 8> in) { return std::make_tuple(op<array_kernels>(in, in), op<array_kernels>(in, in)); }

// auto test_raw_4(std::array<float, 4> in) { return std::make_tuple(op<array_kernels>(in, in), op<array_kernels>(in, in), op<array_kernels>(in, in), op<array_kernels>(in, in)); }

// auto test_raw_unit(auto in) { return op<kfr_kernels>(in, in); }

// TEST_CASE("simd calculations work", "[SIMD]")
// {
//     std::array<float, 16> raw = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
//     auto A                    = makeBlockView(raw.data(), cv<4>, cv<4>);
//     auto expr                 = kernels::mul(A, A);

//     // Test basic element access
//     for (int i = 0; i < 4; ++i)
//     {
//         for (int j = 0; j < 4; ++j)
//         {
//             auto expected = raw[i * 4 + j];
//             CHECK((expected * expected) == Approx(expr(i, j)).margin(0.01f));
//         }
//     }
//
// auto arraysToBlocks = [](auto& arr, auto x, auto y)
// {
//     std::array<decltype(makeBlockView(arr[0].data(), x, y)), 4> blocks;
//     for (int i = 0; i < 4; ++i)
//         blocks[i] = makeBlockView(arr[i].data(), x, y);
//     return blocks;
// };

// auto bench16 = make_random_arrays<std::array<float, 16>>();
// auto bench8  = make_random_arrays<std::array<float, 8>>();
// auto bench4  = make_random_arrays<std::array<float, 4>>();

// auto block16 = arraysToBlocks(bench16, cv<16>, cv<1>);
// auto block8  = arraysToBlocks(bench16, cv<8>, cv<1>);
// auto block4  = arraysToBlocks(bench16, cv<4>, cv<4>);
// auto block2  = arraysToBlocks(bench16, cv<2>, cv<8>);

// BENCHMARK("kfr simd calculations") { return test_kfr(bench16[0], bench16[1], bench16[2], bench16[3]); };
// // BENCHMARK("raw C++ calculations") { return test_raw(bench16[0], bench16[1], bench16[2], bench16[3]); };
// // BENCHMARK("raw C++ inplace calculations") { return test_raw_inplace(bench16[0][0]); };
// BENCHMARK("raw 4x4 C++ calculations") { return test_raw_4(bench4); };
// BENCHMARK("raw 8x2 C++ calculations") { return test_raw_8(bench8); };
// BENCHMARK("raw 16x1 C++ calculations") { return test_raw_16(bench16); };
// BENCHMARK("raw unit C++ calculations") { return test_raw_unit(bench16[0]); };

// BENCHMARK("array_ugens 2x8 calculations") { return test_simd_2(block8); };
// BENCHMARK("array_ugens 4x4 calculations") { return test_simd(block4); };
// BENCHMARK("array_ugens 8x2 calculations") { return test_simd_8(block8); };
// BENCHMARK("array_ugens 16x1 calculations") { return test_simd_16(block16); };
// }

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