#pragma once

#include "type_tools.hpp"

#include <cassert>
#include <tuple>
#include <type_traits>
#include <utility>

template <typename... T>
using tuple = std::tuple<T...>;

template <typename T>
constexpr auto unwrap_const_value();

template <class... _Tp>
auto make_tuple(_Tp&&... __t)
{
    return std::make_tuple(std::forward<_Tp>(__t)...);
}

template <auto... Values>
struct value_tuple
{
    static constexpr auto operator[](size_t index)
    {
        static_assert(index < sizeof...(Values), "Index out of bounds");
        return std::get<index>(std::make_tuple(Values...));
    }
};

template <typename... Tags>
struct tag;

template <typename T>
struct is_tag_specialization : std::false_type
{
};

template <typename... Tags>
struct is_tag_specialization<tag<Tags...>> : std::true_type
{
};

template <typename T>
concept is_tag = is_tag_specialization<std::remove_cvref_t<T>>::value;

template <typename... Tags>
struct tag
{
    template <typename RHS>
    constexpr auto operator==(RHS const&) const
    {
        if constexpr (std::is_same_v<tag, RHS>)
        {
            return true;
        }
        else
        {
            return false;
        }
        // @TODO why doesn't this work?
        // return true;
    }

    template <typename RHS>
    constexpr auto can_assign_from(RHS const&) const
    {
        return std::is_same_v<tag, RHS> || std::is_same_v<tag<>, RHS>;
        ;
    }

    struct mixin : private Tags...
    {
    };
};

template <is_tag LHS, is_tag RHS>
struct join_tags_impl;

template <typename... LHS, typename... RHS>
struct join_tags_impl<tag<LHS...>, tag<RHS...>>
{
    using type = tag<LHS..., RHS...>;
};

template <is_tag LHS, is_tag RHS>
using join_tags_t = typename join_tags_impl<LHS, RHS>::type;

constexpr auto join_tags(auto lhs, auto rhs) { return join_tags_t<std::remove_cvref_t<decltype(lhs)>, std::remove_cvref_t<decltype(rhs)>>{}; }

template <typename... Tags>
tag(Tags...) -> tag<Tags...>;

template <typename... Tags>
tag(type_code<Tags>...) -> tag<Tags...>;

template <typename... Tags>
constexpr auto tag_v = tag<Tags...>{};

using no_tag            = tag<>;
constexpr auto no_tag_v = no_tag{};

template <template <typename> typename Mixin>
struct mixin_option
{
    static constexpr auto is_mixin_option = true;

    template <typename Base>
    using mixin = Mixin<Base>;

    template <typename Other>
    constexpr bool operator==(Other const&) const
    {
        return std::is_same_v<mixin_option, std::remove_cvref_t<Other>>;
    }
};

template <typename T>
struct chain_mixins_impl;

template <typename First, typename Last>
struct chain_mixins_impl<std::tuple<First, Last>>
{
    using type = First::template mixin<Last>;
};

template <typename Only>
struct chain_mixins_impl<std::tuple<Only>>
{
    using type = Only;
};

template <typename First, typename... Remaining>
struct chain_mixins_impl<std::tuple<First, Remaining...>>
{
    using type = typename First::template mixin<typename chain_mixins_impl<std::tuple<Remaining...>>::type>;
};

// clang-format off
// MA : MB : MC : Base

// MA<MB<MC<Base>>>

// MA, (MB, MC, Base)
// MA, MB, (MC, Base)
// clang-format on

template <typename Tuple>
using chain_mixins = chain_mixins_impl<Tuple>::type;

// @TODO: Ensure we dont have multiple tags in our options
template <auto Tag, auto... Options>
    requires(is_tag<decltype(Tag)> && (std::is_empty_v<decltype(Options)> && ...))
struct options : value_tuple<Options...>
{
    using base = value_tuple<Options...>;

    constexpr options(auto...) {};

    static constexpr bool has_option(auto detect) { return ((detect == Options) || ...); }

    template <typename Option>
    using has_option_t = std::bool_constant<has_option(Tag)>;

    static constexpr auto tag = Tag;
    using tag_t               = decltype(Tag);

    using untagged_t = options<no_tag{}, Options...>;

    template <typename NewTag>
    static constexpr auto retagged(NewTag)
    {
        return options<NewTag{}, Options...>{};
    };

    static constexpr auto untagged() { return options<no_tag{}, Options...>{}; }

    constexpr auto mixins() const
    {
        return filter_items([](auto item) { return requires { decltype(item)::is_mixin_option; } && item.is_mixin_option; }, Options...);
    }
};

template <is_tag Tag, typename... Options>
    requires(!(std::is_empty_v<Tag> && (std::is_empty_v<Options> && ...)))
options(const Tag tag, const Options... opts) -> options<Tag{}, opts...>;

template <is_tag Tag, typename... Options>
    requires(std::is_empty_v<Tag> && (std::is_empty_v<Options> && ...))
options(Tag, Options...) -> options<Tag{}, Options{}...>;

constexpr auto default_options = options<no_tag{}>{};

template <typename T>
struct is_options_impl : std::false_type
{
};

template <auto Tag, auto... Options>
struct is_options_impl<options<Tag, Options...>> : std::true_type
{
};

template <typename T>
concept is_options = is_options_impl<std::remove_cvref_t<T>>::value;

struct runtime_marker
{
    template <typename T>
    constexpr operator T() const
    {
        return T{};
    }
};

template <typename T>
concept maybe_constant_value = requires {
    { std::remove_cvref_t<T>::is_constant } -> std::convertible_to<bool>;
};

template <typename T>
concept is_constant_value = maybe_constant_value<T> && (bool(std::remove_cvref_t<T>::is_constant) == true);

template <typename T>
concept is_runtime_value = maybe_constant_value<T> && (bool(std::remove_cvref_t<T>::is_constant) == false);

template <typename T>
concept is_aggregate_value = requires { T::is_properties; };

template <typename T>
concept is_property = requires { T::is_property; };

template <typename T, typename Tag>
constexpr decltype(auto) subproperty_cast(T&& value, Tag)
{
    using DecayedT = std::remove_cvref_t<T>;

    if constexpr (is_property<DecayedT>)
    {
        using NewType = typename DecayedT::template as_subproperty_of<Tag{}>;
        return static_cast<NewType>(std::forward<T>(value));
    }
    else if constexpr (is_aggregate_value<DecayedT>)
    {
        using NewType = DecayedT::template as_subproperties_of<Tag{}>;
        return static_cast<NewType>(std::forward<T>(value));
    }
    else
    {
        return std::forward<T>(value);
    }
}

template <typename T, auto Tag>
using subproperty_cast_t = std::remove_cvref_t<decltype(subproperty_cast(std::declval<T>(), Tag))>;

// Helper function to unwrap values - returns the underlying value regardless of type
template <typename T>
constexpr auto unwrap_value(T const& value)
{
    if constexpr (is_constant_value<T>)
    {
        return value.get();
    }
    else if constexpr (is_runtime_value<T>)
    {
        return value.get();
    }
    else
    {
        return value;
    }
}

enum class mixin_options
{
    none,
    equals,
    equality,
    math_ops,
    callable,
};

template <typename Storage, auto Options = default_options>
    requires(is_options<decltype(Options)>)
struct runtime_value;

template <typename Storage, Storage Value, auto Options = default_options>
    requires(is_options<decltype(Options)>)
struct constant_value;

// Helper to check if all types are constant values
template <typename... Args>
constexpr bool all_constant_values = (is_constant_value<Args> && ...);

// Apply wrapper - takes function as template parameter for true compile-time evaluation
template <auto Func>
struct apply_wrapper
{
    static constexpr auto func = Func;

    template <typename... Args>
    constexpr auto operator()(Args const&... args) const;

    template <typename Rhs>
    constexpr auto operator|(Rhs const& rhs) const
    {
        return apply_wrapper<[](auto const&... args) { return Rhs::func(func(args...)); }>{};
    }
};

// Convenience function for creating apply_wrapper instances
template <auto Func>
constexpr auto apply_values = apply_wrapper<Func>{};

template <typename T>
struct equals_mixin
{
    constexpr auto operator==(auto const& other) const
    {
        return apply_values<[](auto a, auto b) { return a == b; }>(this->get_class(), other);
    }

    constexpr auto operator!=(auto const& other) const
    {
        return apply_values<[](auto a, auto b) { return a != b; }>(this->get_class(), other);
    }

private:
    auto get_class() const -> T const& { return static_cast<T const&>(*this); }
};

template <typename T>
struct equality_mixin
{
    constexpr auto operator<=(auto const& other) const
    {
        return apply_values<[](auto a, auto b) { return a <= b; }>(this->get_class(), other);
    }

    constexpr auto operator<(auto const& other) const
    {
        return apply_values<[](auto a, auto b) { return a < b; }>(this->get_class(), other);
    }

    constexpr auto operator>=(auto const& other) const
    {
        return apply_values<[](auto a, auto b) { return a >= b; }>(this->get_class(), other);
    }

    constexpr auto operator>(auto const& other) const
    {
        return apply_values<[](auto a, auto b) { return a > b; }>(this->get_class(), other);
    }

private:
    auto get_class() const -> T const& { return static_cast<T const&>(*this); }
};

template <typename T>
struct math_ops_mixin
{
    constexpr auto operator+(auto const& other) const
    {
        return apply_values<[](const auto a, const auto b) { return a + b; }>(this->get_class(), other);
    }

    constexpr auto operator-(auto const& other) const
    {
        return apply_values<[](auto a, auto b) { return a - b; }>(this->get_class(), other);
    }

    constexpr auto operator*(auto const& other) const
    {
        return apply_values<[](auto a, auto b) { return a * b; }>(this->get_class(), other);
    }

    constexpr auto operator/(auto const& other) const
    {
        return apply_values<[](auto a, auto b) { return a / b; }>(this->get_class(), other);
    }

private:
    constexpr auto get_class() const -> T const& { return static_cast<T const&>(*this); }
};

template <typename T>
struct callable_mixin
{
    static constexpr auto is_callable_mixin = true;

    template <typename... Args>
    constexpr auto operator()(Args const&... args) const
    {
        constexpr auto func = T::const_value;
        return apply_values<func>(args...);
    }
};

template <typename T>
concept supports_equals = requires(T t) {
    { t == t } -> std::convertible_to<bool>;
    { t != t } -> std::convertible_to<bool>;
};

template <typename T>
concept supports_equality = requires(T t) {
    { t < t } -> std::convertible_to<bool>;
    { t <= t } -> std::convertible_to<bool>;
    { t > t } -> std::convertible_to<bool>;
    { t >= t } -> std::convertible_to<bool>;
};

template <typename T>
concept supports_call_operator = requires { &T::operator(); };

template <typename T>
concept supports_math_ops = requires(T t) {
    { t + t } -> std::convertible_to<T>;
    { t - t } -> std::convertible_to<T>;
    { t* t } -> std::convertible_to<T>;
    { t / t } -> std::convertible_to<T>;
};

static_assert(supports_math_ops<double>);

template <typename T>
struct EmptyBase
{
};

template <bool Condition, typename Mixin>
using conditional_mixin = std::conditional_t<Condition, Mixin, EmptyBase<Mixin>>;

template <typename ValueT, typename T, auto Options = default_options>
    requires(is_options<decltype(Options)>)
struct mixins : conditional_mixin<supports_equals<ValueT>, equals_mixin<T>>,
                conditional_mixin<supports_equality<ValueT>, equality_mixin<T>>,
                conditional_mixin<supports_math_ops<ValueT>, math_ops_mixin<T>>,
                conditional_mixin<supports_call_operator<ValueT> || Options.has_option(mixin_options::callable), callable_mixin<T>>
{
    using mixins_list = std::tuple<conditional_mixin<supports_equals<ValueT>, equals_mixin<T>>, conditional_mixin<supports_equality<ValueT>, equality_mixin<T>>, conditional_mixin<supports_math_ops<ValueT>, math_ops_mixin<T>>,
                                   conditional_mixin<supports_call_operator<ValueT> || Options.has_option(mixin_options::callable), callable_mixin<T>>>;
};

template <typename Storage, auto Options>
    requires(is_options<decltype(Options)>)
struct runtime_value : mixins<Storage, runtime_value<Storage, Options>, Options>
{
    using value_t             = Storage;
    static constexpr auto tag = Options.tag;

    static constexpr auto options = Options;

    template <typename Input>
    constexpr runtime_value(Input const& v) : value{ static_cast<Storage>(v) }
    {
        if constexpr (requires { Input::options; })
        {
            static_assert(Options.tag == Input::options.tag, "Tag mismatch");
        }
    }

    template <is_runtime_value Input>
    constexpr runtime_value(Input const& v) : value{ static_cast<Storage>(v.get()) }
    {
        static_assert(Options.tag == Input::options.tag, "Tag mismatch");
    }

    static constexpr bool is_constant = false;
    static constexpr auto const_value = runtime_marker{};

    value_t value;

    constexpr auto& get() const { return value; }
    constexpr auto untagged() const { return runtime_value<Storage, Options.untagged()>{ value }; }
    constexpr operator value_t() const { return get(); }
};

template <typename Input>
runtime_value(Input) -> runtime_value<typename std::remove_cvref_t<Input>>;

struct const_init
{
};

template <typename Storage, Storage Value, auto Options>
    requires(is_options<decltype(Options)>)
struct constant_value : mixins<Storage, constant_value<Storage, Value, Options>, Options>
{
    using value_t                 = Storage;
    static constexpr auto options = Options;
    static constexpr auto tag     = Options.tag;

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
    constexpr auto untagged() const { return constant_value<Storage, Value, Options.untagged()>{}; }
    constexpr operator value_t() const { return get(); }

    // Equality operator - be more specific to avoid ambiguity with !=
    template <typename OtherType>
    constexpr bool operator==(OtherType const& other) const
    {
        return get() == other;
    }
};

template <auto Func>
template <typename... Args>
constexpr auto apply_wrapper<Func>::operator()(Args const&... args) const
{
    using result_type = std::remove_cvref_t<decltype(Func(unwrap_value(args)...))>;

    if constexpr (all_constant_values<Args...>)
    {
        // All arguments are constant - evaluate at compile time
        constexpr auto result = Func(Args::const_value...);
        return constant_value<result_type, result>{};
    }
    else
    {
        // At least one argument is runtime - evaluate at runtime
        const auto result = runtime_value<result_type>{ Func(unwrap_value(args)...) };
        return result;
    }
}

template <auto V>
concept is_runtime_marker_value = std::same_as<std::remove_cvref_t<decltype(V)>, runtime_marker>;

template <typename T>
struct make_runtime_value_impl;

template <typename Storage, auto Options>
    requires(is_options<decltype(Options)>)
struct make_runtime_value_impl<runtime_value<Storage, Options>>
{
    using type = runtime_value<Storage, Options>;
};

template <typename Storage, auto Options = default_options>
    requires(is_options<decltype(Options)>)
using make_runtime_value = typename make_runtime_value_impl<runtime_value<Storage, Options>>::type;

template <typename Storage>
struct make_constant_value_impl
{
    using type = constant_value<Storage, Storage{}, default_options>;
};

template <typename Storage, Storage Value, auto Options>
    requires(is_constant_value<Storage> && is_options<decltype(Options)>)
struct make_constant_value_impl<constant_value<Storage, Value, Options>>
{
    using type = constant_value<Storage, Value, Options>;
};

template <typename Storage, Storage Value, auto Options = default_options>
    requires(is_options<decltype(Options)>)
using make_constant_value = typename make_constant_value_impl<constant_value<Storage, Value, Options>>::type;

template <typename Storage, auto Value, auto Options = default_options>
    requires(is_options<decltype(Options)>)
constexpr auto make_c_value_type_impl()
{
    // Don't make recursive values - unwrap if we detect storage is already a c_value
    if constexpr (is_constant_value<Storage>)
    {
        static_assert(Storage::options.tag == Options.tag, "Storage tag must match Options tag");
        static_assert(Value == Storage::const_value, "Value must match Storage's const_value");
        return type_code<Storage>{};
    }
    else if constexpr (is_runtime_value<Storage>)
    {
        return type_code<Storage>{};
    }
    else if constexpr (requires { Storage::is_properties; })
    {
        using Subproperties = subproperty_cast_t<Storage, Options.tag>;
        using T             = Subproperties::template from_pack<Value>;
        return type_code<T>{};
    }
    else if constexpr (is_runtime_marker_value<Value>)
    {
        return type_code<runtime_value<Storage, Options>>{};
    }
    else
    {
        return type_code<constant_value<Storage, static_cast<Storage>(Value), Options>>{};
    }
}

template <typename Storage, auto Value, auto Options = default_options>
    requires(is_options<decltype(Options)>)
using make_c_value_type = decltype(make_c_value_type_impl<Storage, Value, Options>())::type;

template <typename Storage, auto Value, auto Options = default_options>
    requires(is_options<decltype(Options)>)
struct c_value : make_c_value_type<Storage, Value, Options>
{
};

template <is_constant_value Input>
c_value(Input) -> c_value<typename Input::value_t, Input::const_value, Input::options>;

template <is_runtime_value Input>
c_value(Input) -> c_value<typename Input::value_t, runtime_marker{}, Input::options>;

template <typename Input>
c_value(Input) -> c_value<Input, runtime_marker{}, default_options>;

// Tagged value assert - uses static_assert for constant_value<bool>, runtime assert for runtime_value<bool>
template <bool Value, auto Options>
    requires(is_options<decltype(Options)>)
constexpr void tagged_value_assert(constant_value<bool, Value, Options> const&, const char* message = "Static assertion failed")
{
    static_assert(Value, "Static assertion failed");
}

template <auto Options>
    requires(is_options<decltype(Options)>)
constexpr void tagged_value_assert(runtime_value<bool, Options> const& condition, const char* message = "Runtime assertion failed")
{
    assert(condition.get() && message);
}

// For compatibility with existing code, also accept plain bool (treated as runtime)
constexpr void tagged_value_assert(bool condition, const char* message = "Runtime assertion failed") { assert(condition && message); }

template <auto V, auto Options = default_options>
    requires(is_options<decltype(Options)>)
constexpr auto cv{ c_value<std::remove_cvref_t<decltype(V)>, V, Options>{} };

template <typename Storage, auto Options = default_options>
    requires(is_options<decltype(Options)>)
struct tag_spec
{
    using storage                 = Storage;
    static constexpr auto options = Options;
    static constexpr auto tag     = Options.tag;

    constexpr tag_spec(auto...) {}

    template <typename Other>
    constexpr bool operator==(Other const& other) const
    {
        return std::is_same_v<tag_spec, Other>;
    }
};

template <typename Storage, typename OptionsT>
tag_spec(type_code<Storage>, OptionsT) -> tag_spec<Storage, OptionsT{}>;

template <typename T>
struct is_tag_spec_impl : std::false_type
{
};

template <typename Storage, auto Options>
    requires(is_options<decltype(Options)>)
struct is_tag_spec_impl<tag_spec<Storage, Options>> : std::true_type
{
};

template <typename T>
concept is_tag_spec = is_tag_spec_impl<std::remove_cvref_t<T>>::value;

template <typename LHS, typename RHS>
using tuple_cat_t = decltype(std::tuple_cat(std::declval<LHS>(), std::declval<RHS>()));

template <auto Spec>
    requires(is_tag_spec<decltype(Spec)>)
struct property
{
    template <auto parent_tag>
    using as_subproperty_of = property<tag_spec{ type_code_v<typename decltype(Spec)::storage>, Spec.options.retagged(join_tags(parent_tag, Spec.tag)) }>;

    static constexpr auto spec = Spec;
    static constexpr auto tag  = Spec.tag;
    using storage_t            = decltype(Spec)::storage;
    using mixins_t             = decltype(Spec.options.mixins());

    template <auto ConstValue>
    struct base_impl : chain_mixins<tuple_cat_t<mixins_t, std::tuple<c_value<storage_t, ConstValue, Spec.options>>>>
    {
        static constexpr auto is_property = true;

        using base       = c_value<typename decltype(Spec)::storage, ConstValue, Spec.options>;
        using mixin_base = chain_mixins<tuple_cat_t<mixins_t, std::tuple<base>>>;

        static constexpr auto spec = Spec;
        static constexpr auto tag  = Spec.tag;
        using storage              = decltype(Spec)::storage;

        template <auto parent_tag>
        using as_subproperty_of = property<tag_spec{ type_code_v<storage>, join_tags(parent_tag, tag) }>::template base_impl<ConstValue>;

        template <auto NewSpec>
            requires(is_tag_spec<decltype(Spec)>)
        constexpr auto as()
        {
            using T = property<NewSpec>::template base_impl<ConstValue>;
            return T{ this->get() };
        }

        static constexpr const base_impl& get_cast(auto const& value) { return static_cast<base_impl>(value).get(); }

        template <auto SearchSpec, auto NewConstValue>
            requires(is_tag_spec<decltype(SearchSpec)>)
        using replace_with_const = std::conditional_t<SearchSpec == Spec, typename property<SearchSpec>::template base_impl<NewConstValue>, typename property<SearchSpec>::template base_impl<ConstValue>>;

        template <typename Input>
        constexpr base_impl(Input v) : mixin_base{ v }
        {
            if constexpr (requires { v.options.tag; })
            {
                static_assert(tag.can_assign_from(v.options.tag));
            }
        }
    };

    template <typename V>
    base_impl(V) -> base_impl<unwrap_const_value<V>()>;

    static constexpr auto make(auto const& value) { return base_impl{ value }; }
};

template <typename T>
struct is_callable : std::false_type
{
};

template <typename T>
struct is_callable<callable_mixin<T>> : std::true_type
{
};

inline void static_test_1()
{
    constexpr auto callable_opts = options{ no_tag{}, cv<mixin_options::callable> };
    constexpr auto func          = cv<[](auto a, auto b) { return a * b; }, callable_opts>;

    static_assert(callable_opts.has_option(mixin_options::callable), "Callable option should be set");

    constexpr auto func_result_const    = func(cv<3>, cv<4>); // Should be c_value<int, 12>
    constexpr auto func_result_nonconst = func(3, cv<4>); // Should be c_value<int, 12>

    static_assert(is_constant_value<decltype(func_result_const)>);
    static_assert(is_runtime_value<decltype(func_result_nonconst)>);
}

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

template <typename T>
concept has_subtypes = requires(T t) { typename T::subtypes; };

template <auto Spec, typename Tuple, std::size_t I = 0>
consteval auto matching_type_impl()
{
    if constexpr (I >= std::tuple_size_v<Tuple>)
    {
        return type_code<void>{};
    }
    else
    {
        using T = std::tuple_element_t<I, Tuple>;

        if constexpr (Spec == T::spec)
        {
            return type_code<std::tuple_element_t<I, Tuple>>{};
        }
        else
        {
            return matching_type_impl<Spec, Tuple, I + 1>();
        }
    }
}

template <auto Spec, typename Tuple, std::size_t I = 0>
consteval auto matching_type_index_impl()
{
    if constexpr (I >= std::tuple_size_v<Tuple>)
    {
        static_assert(false, "No matching type found in tuple.");
        return -1;
    };

    using T = std::tuple_element_t<I, Tuple>;

    if constexpr (requires { T::spec; })
    {
        if constexpr (T::spec == Spec)
        {
            return I;
        }
        else
        {
            return matching_type_index_impl<Spec, Tuple, I + 1>();
        }
    }
    else
    {
        return -1;
    }
}

template <auto Spec, typename Tuple>
using matching_type = decltype(matching_type_impl<Spec, Tuple>())::type;

template <auto Spec, typename Tuple>
constexpr auto matching_type_index = matching_type_index_impl<Spec, Tuple>();

template <typename Spec, auto ConstValue>
using infer_base = Spec::template base_impl<ConstValue>;

template <typename... PropertySpecs>
struct properties
{
    static constexpr auto is_properties = true;

    template <auto parent_tag>
    using as_subproperties_of = properties<subproperty_cast_t<PropertySpecs, parent_tag>...>;

    template <auto... ConstValue>
    struct base_impl : infer_base<PropertySpecs, ConstValue>...
    {
        static_assert(sizeof...(PropertySpecs) == sizeof...(ConstValue), "Must provide a constant value for each property.");

        static constexpr auto is_properties = true;

        static constexpr auto properties_base = type_code<properties>{};

        template <auto parent_tag>
        using as_subproperties_of = properties<subproperty_cast_t<PropertySpecs, parent_tag>...>::template base_impl<ConstValue...>;

        using const_values_t               = const_pack<ConstValue...>;
        using subtypes                     = std::tuple<infer_base<PropertySpecs, ConstValue>...>;
        static constexpr auto const_values = const_pack<ConstValue...>{};
        static constexpr auto is_constant  = (infer_base<PropertySpecs, ConstValue>::is_constant && ...);

        template <auto Spec, auto NewConstValue>
        using replace_with_const = base_impl<infer_base<PropertySpecs, ConstValue>::template replace_with_const<Spec, NewConstValue>::const_value...>;

        constexpr base_impl(base_impl&)       = default;
        constexpr base_impl(const base_impl&) = default;

        template <typename... U>
            requires(sizeof...(U) == sizeof...(ConstValue))
        constexpr base_impl(U&&... inputs) : infer_base<PropertySpecs, ConstValue>(std::forward<U>(inputs))...
        {
        }

        template <typename SpecT>
        static constexpr auto prop_t(SpecT spec)
        {
            using Type = matching_type<spec, subtypes>;
            return type_code<Type>{};
        }

        template <typename SpecT>
        constexpr auto prop(SpecT spec) const
        {
            using DetectedBase = matching_type<spec, subtypes>;

            static_assert(static_assert_extra_info<!std::is_void_v<DetectedBase>, SpecT>, "Property not found in subtypes.");
            static_assert(static_assert_extra_info<!std::is_void_v<DetectedBase>, decltype(PropertySpecs::spec)...>, "Valid tags are...");

            return static_cast<DetectedBase const&>(*this);
        }

        template <typename FirstSpec, typename... Specs>
        constexpr auto operator[](FirstSpec spec, Specs... specs) const
        {
            const auto& p = this->prop(spec);
            if constexpr (is_aggregate_value<std::remove_cvref_t<decltype(p)>>)
            {
                if constexpr (sizeof...(Specs) > 0)
                {
                    return p[specs...];
                }
                else
                {
                    return p;
                }
            }
            else
            {
                static_assert(sizeof...(Specs) == 0, "Cannot index into a non-aggregate value.");
                return p.get();
            }
        }

        template <size_t Index>
        constexpr auto prop_at() const
        {
            using Base = std::tuple_element_t<Index, subtypes>;
            return static_cast<Base const&>(*this);
        }

        template <typename SpecT>
        constexpr auto value_at(SpecT = {}) const
        {
            using DetectedBase   = matching_type<SpecT{}.tag, subtypes>;
            constexpr auto value = DetectedBase::get();
            return DetectedBase::get();
        }

        template <size_t Index>
        constexpr auto value_at() const
        {
            using Base = std::tuple_element_t<Index, subtypes>;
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

        template <typename SpecT>
        constexpr auto as_const(SpecT, auto newConstValue) const
        {
            using NewType = replace_with_const<SpecT{}, newConstValue>;
            return as_const_impl<NewType>(this);
        }
    };

    template <typename T>
    struct from_pack_impl;

    template <auto... Values>
    struct from_pack_impl<const_pack<Values...>>
    {
        using type = base_impl<Values...>;
    };

    template <auto Pack>
    using from_pack = typename from_pack_impl<decltype(Pack)>::type;

    template <auto... Consts>
    using base = base_impl<Consts...>;

    template <typename Other>
        requires(sizeof...(PropertySpecs) > 1)
    static constexpr auto make(Other value)
    {
        return value;
    }

    template <typename T, size_t Index>
    static constexpr decltype(auto) property_forward(T&& value)
    {
        using TargetSpec = PropertySpecs...[Index];

        return subproperty_cast<T>(std::forward<T>(value), TargetSpec::spec.tag);
    }

    template <typename... Values, auto... Is>
    static constexpr auto make_impl(std::index_sequence<Is...>, Values... values)
    {
        static_assert(sizeof...(Values) == sizeof...(PropertySpecs), "Must provide a value for each property.");
        return base_impl<unwrap_const_value<std::remove_cvref_t<Values>>()...>{ PropertySpecs::make(property_forward<Values, Is>(std::forward<Values>(values)))... };
    }

    template <typename... Values>
    static constexpr auto make(Values&&... values)
    {
        return make_impl(std::make_index_sequence<sizeof...(PropertySpecs)>{}, std::forward<Values>(values)...);
    }
};

namespace hoist
{

template <auto Spec, decltype(Spec)::storage _V0, decltype(Spec)::storage _V1, decltype(Spec)::storage _V2, decltype(Spec)::storage _V3, decltype(Spec)::storage _V4, decltype(Spec)::storage _V5, decltype(Spec)::storage _V6, decltype(Spec)::storage _V7>
struct const_vals
{
    static constexpr auto spec = Spec;
    static constexpr auto V0   = _V0;
    static constexpr auto V1   = _V1;
    static constexpr auto V2   = _V2;
    static constexpr auto V3   = _V3;
    static constexpr auto V4   = _V4;
    static constexpr auto V5   = _V5;
    static constexpr auto V6   = _V6;
    static constexpr auto V7   = _V7;
};

namespace detail
{


constexpr auto hoist_one_impl(auto function, auto properties, auto replacement, auto value)
{
    using ConstVals = decltype(replacement);

    switch (value)
    {
    case ConstVals::V0:
        return function(properties.as_const(replacement.spec, cv<ConstVals::V0>));
    case ConstVals::V1:
        return function(properties.as_const(replacement.spec, cv<ConstVals::V2>));
    case ConstVals::V2:
        return function(properties.as_const(replacement.spec, cv<ConstVals::V2>));
    case ConstVals::V3:
        return function(properties.as_const(replacement.spec, cv<ConstVals::V3>));
    case ConstVals::V4:
        return function(properties.as_const(replacement.spec, cv<ConstVals::V4>));
    case ConstVals::V5:
        return function(properties.as_const(replacement.spec, cv<ConstVals::V5>));
    case ConstVals::V6:
        return function(properties.as_const(replacement.spec, cv<ConstVals::V6>));
    case ConstVals::V7:
        return function(properties.as_const(replacement.spec, cv<ConstVals::V7>));
    default:
        return;
    }
};

} // namespace detail
constexpr auto hoist(auto function, auto properties, auto replacement, auto value, auto... rest)
{

    if constexpr (sizeof...(rest) == 0)
    {
        detail::hoist_one_impl(function, properties, replacement, value);
    }
    else
    {
        detail::hoist_one_impl([&](auto props) { hoist(function, props, rest...); }, properties, replacement, value);
    }
}

} // namespace hoist