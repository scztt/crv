#pragma once

#include <basic_types.hpp>
#include <simd/all.hpp>
#include <type_tools.hpp>
#include <util/apply_values.hpp>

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

constexpr auto join_tags(auto lhs, auto rhs)
{
    return join_tags_t<std::remove_cvref_t<decltype(lhs)>, std::remove_cvref_t<decltype(rhs)>>{};
}

template <typename... Tags>
tag(Tags...) -> tag<Tags...>;

template <typename... Tags>
tag(type_code<Tags>...) -> tag<Tags...>;

template <typename... Tags>
constexpr auto tag_v = tag<Tags...>{};

using no_tag            = tag<>;
constexpr auto no_tag_v = no_tag{};

template <template <typename...> typename Mixin>
struct mixin_option
{
    static constexpr auto is_mixin_option = true;

    template <typename... Bases>
    using mixin = Mixin<Bases...>;

    template <typename Other>
    constexpr bool operator==(Other const&) const
    {
        return std::is_same_v<mixin_option, std::remove_cvref_t<Other>>;
    }
};

template <template <typename...> typename Mixin>
constexpr auto mixin_option_v = mixin_option<Mixin>{};

template <typename... Bases>
struct no_mixin_class : Bases...
{
    using Bases::Bases...;
};
constexpr auto no_mixin = mixin_option_v<no_mixin_class>;

template <typename T>
struct is_mixin_option_impl : std::false_type
{
};

template <template <typename...> typename Mixin>
struct is_mixin_option_impl<mixin_option<Mixin>> : std::true_type
{
};

// template <>
// struct is_mixin_option_impl<no_mixin_t> : std::true_type
// {
// };

template <typename T>
concept is_mixin_option = is_mixin_option_impl<std::remove_cvref_t<T>>::value;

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

    static constexpr bool has_option(auto detect)
    {
        return ((detect == Options) || ...);
    }

    template <template <typename> typename selector_t, size_t I = 0>
    static constexpr auto get_option_impl()
    {
        if constexpr (selector_t<std::remove_cvref_t<decltype(Options...[I])>>::value)
        {
            return Options...[I];
        }
        else
        {
            if constexpr (I + 1 < sizeof...(Options))
            {
                return get_option<selector_t, I + 1>();
            }
            else
            {
                static_assert(false);
                return no_mixin;
            }
        }
    }

    template <template <typename> typename selector_t>
    static constexpr auto get_option()
    {
        return get_option_impl<selector_t>();
    }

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

    static constexpr auto untagged()
    {
        return options<no_tag{}, Options...>{};
    }

    constexpr auto mixins() const
    {
        return filter_items(
            [](auto item)
            {
                return requires { decltype(item)::is_mixin_option; } && item.is_mixin_option;
            },
            Options...);
    }

    template <auto... new_options>
    static constexpr auto add_options()
    {
        return options<Tag, Options..., new_options...>{};
    }
};

template <auto v>
struct upper_bound_option
{
    static constexpr auto value = v;
};

template <auto v>
struct lower_bound_option
{
    static constexpr auto value = v;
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

template <typename T, typename Value>
concept maybe_constant_value_of = requires {
    { std::remove_cvref_t<T>::is_constant } -> std::convertible_to<bool>;
    std::is_same_v<typename T::value_t, Value>;
};

template <typename T>
concept is_constant_value = maybe_constant_value<T> && (bool(std::remove_cvref_t<T>::is_constant) == true);

template <typename T, typename Value>
concept is_constant_value_of = maybe_constant_value<T> && (bool(std::remove_cvref_t<T>::is_constant) == true) && std::is_same_v<typename T::value_t, Value>;

template <typename T>
concept is_runtime_value = maybe_constant_value<T> && (bool(std::remove_cvref_t<T>::is_constant) == false);

template <typename T, typename Value>
concept is_runtime_value_of = maybe_constant_value<T> && (bool(std::remove_cvref_t<T>::is_constant) == false) && std::is_same_v<typename T::value_t, Value>;

template <typename T>
concept is_aggregate_value = requires { T::is_properties; };

template <typename T>
concept is_property = requires { T::is_property; };

template <is_constant_value T>
constexpr auto unwrap_value_v = std::remove_cvref_t<T>::const_value;

template <typename T, typename Tag>
constexpr decltype(auto) subproperty_cast(T&& value, Tag)
{
    using DecayedT = std::remove_cvref_t<T>;

    if constexpr (is_property<DecayedT>)
    {
        using NewType = DecayedT::template as_subproperty_of<Tag{}>;
        return static_cast<NewType>(std::forward<T>(value.untagged()));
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

auto extract_type(auto value)
{
    using T = std::remove_cvref_t<decltype(value)>;
    if constexpr (is_aggregate_value<T>)
    {
        return type_code<decltype(value)>{};
    }
    else if constexpr (is_property<T>)
    {
        return type_code<typename decltype(extract_type(std::declval<typename T::storage>()))::type>{};
    }
    else if constexpr (maybe_constant_value<T>)
    {
        return type_code<typename decltype(extract_type(std::declval<typename T::value_t>()))::type>{};
    }
    else
    {
        return type_code<decltype(value)>{};
    }
}

template <typename T>
using unwrapped_type = decltype(extract_type(std::declval<T>()))::type;

template <typename T, auto Tag>
using subproperty_cast_t = std::remove_cvref_t<decltype(subproperty_cast(std::declval<T>(), Tag))>;

template <typename T>
constexpr auto unwrap_value(T const& value) -> unwrapped_type<T> const&
{
    using DecayedT = std::remove_cvref_t<T>;

    if constexpr (is_aggregate_value<DecayedT>)
    {
        return value;
    }
    else if constexpr (is_property<DecayedT>)
    {
        return unwrap_value(value.get());
    }
    else if constexpr (is_constant_value<DecayedT>)
    {
        return unwrap_value(value.get());
    }
    else if constexpr (is_runtime_value<DecayedT>)
    {
        return unwrap_value(value.get());
    }
    else
    {
        return value;
    }
}

template <typename T>
struct vector_size_impl
{
    using real_t                 = std::remove_cvref_t<decltype(unwrap_value(std::declval<std::remove_cvref_t<T>>()))>;
    using value_t                = std::remove_cvref_t<decltype(std::remove_cvref_t<real_t>()[0])>;
    static constexpr size_t size = sizeof(real_t) / sizeof(std::remove_cvref_t<decltype(unwrap_value(std::declval<std::remove_cvref_t<T>>())[0])>);
};

template <typename T>
constexpr auto vector_size_v = vector_size_impl<T>::size;

template <typename T>
auto vector_cast(auto vec)
{
    using target_t = simd::vector<T, vector_size_v<decltype(vec)>>;
    return [&]<size_t... Is>(std::index_sequence<Is...>)
    {
        return target_t{ static_cast<T>(vec[Is])... };
    }(std::make_index_sequence<vector_size_v<decltype(vec)>>{});
}

enum class mixin_options
{
    none,
    equals,
    equality,
    pointer,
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

template <typename T>
struct equals_mixin
{
    constexpr auto operator==(auto const& other) const
    {
        return apply_values<[](auto a, auto b)
                            {
                                return a == b;
                            }>(this->get_class(), other);
    }

    constexpr auto operator!=(auto const& other) const
    {
        return apply_values<[](auto a, auto b)
                            {
                                return a != b;
                            }>(this->get_class(), other);
    }

private:
    constexpr auto get_class() const -> T const&
    {
        return static_cast<T const&>(*this);
    }
};

template <typename T>
struct equality_mixin
{
    constexpr auto operator<=(auto const& other) const
    {
        return apply_values<[](auto a, auto b)
                            {
                                return a <= b;
                            }>(this->get_class(), other);
    }

    constexpr auto operator<(auto const& other) const
    {
        return apply_values<[](auto a, auto b)
                            {
                                return a < b;
                            }>(this->get_class(), other);
    }

    constexpr auto operator>=(auto const& other) const
    {
        return apply_values<[](auto a, auto b)
                            {
                                return a >= b;
                            }>(this->get_class(), other);
    }

    constexpr auto operator>(auto const& other) const
    {
        return apply_values<[](auto a, auto b)
                            {
                                return a > b;
                            }>(this->get_class(), other);
    }

private:
    constexpr auto get_class() const -> T const&
    {
        return static_cast<T const&>(*this);
    }
};

template <typename T>
struct boolean_mixin
{
    constexpr auto operator&&(auto const& other) const
    {
        return apply_values<[](auto a, auto b)
                            {
                                return a && b;
                            }>(this->get_class(), other);
    }

    constexpr auto operator||(auto const& other) const
    {
        return apply_values<[](auto a, auto b)
                            {
                                return a || b;
                            }>(this->get_class(), other);
    }

    constexpr auto operator!() const
    {
        return apply_values<[](auto a)
                            {
                                return !a;
                            }>(this->get_class());
    }

private:
    constexpr auto get_class() const -> T const&
    {
        return static_cast<T const&>(*this);
    }
};

template <size_t Alignment, typename T>
constexpr bool is_aligned(const T* ptr)
{
    return (reinterpret_cast<uintptr_t>(ptr) % Alignment) == 0;
}

template <typename T>
struct pointer_mixin
{
    constexpr auto operator+(auto other) const
    {
        return apply_values<[](auto a, auto b)
                            {
                                return a + b;
                            }>(this->get_class(), other);
    }

private:
    constexpr auto get_class() const -> T const&
    {
        return static_cast<T const&>(*this);
    }
};

template <typename T>
struct math_ops_mixin
{
    constexpr auto operator+(auto const& other) const
    {
        return apply_values<[](const auto a, const auto b)
                            {
                                return a + b;
                            }>(this->get_class(), other);
    }

    constexpr auto operator-(auto const& other) const
    {
        return apply_values<[](auto a, auto b)
                            {
                                return a - b;
                            }>(this->get_class(), other);
    }

    constexpr auto operator*(auto const& other) const
    {
        return apply_values<
            [](auto a, auto b) -> decltype(a * b)
            {
                return a * b;
            }>(this->get_class(), other);
    }

    constexpr auto operator/(auto const& other) const
    {
        return apply_values<
            [](auto a, auto b) -> decltype(a * b)
            {
                return a / b;
            }>(this->get_class(), other);
    }

private:
    constexpr auto get_class() const -> T const&
    {
        return static_cast<T const&>(*this);
    }
};

template <typename T>
struct integral_math_ops_mixin
{
    constexpr auto operator%(auto const& other) const
    {
        return apply_values<[](const auto a, const auto b)
                            {
                                return a % b;
                            }>(this->get_class(), other);
    }

private:
    constexpr auto get_class() const -> T const&
    {
        return static_cast<T const&>(*this);
    }
};

template <typename T>
struct callable_mixin
{
    static constexpr auto is_callable_mixin = true;

    template <typename... Args>
    constexpr auto operator()(Args&&... args) const
    {
        constexpr auto func = T::const_value;
        return apply_values<func>(std::forward<Args>(args)...);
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
    { t * t } -> std::convertible_to<T>;
    { t / t } -> std::convertible_to<T>;
};
static_assert(supports_math_ops<int>);
static_assert(supports_math_ops<double>);
struct test_not_a_number
{
};
static_assert(!supports_math_ops<test_not_a_number>);

template <typename T>
concept supports_boolean_ops = requires(T t) {
    { t && t } -> std::convertible_to<T>;
    { t || t } -> std::convertible_to<T>;
    { !t } -> std::convertible_to<T>;
};
static_assert(supports_boolean_ops<bool>);
static_assert(!supports_boolean_ops<struct _not_boolean>);

template <typename T>
concept supports_integral_math_ops = requires(T t) {
    { t % t } -> std::convertible_to<T>;
};
static_assert(supports_integral_math_ops<int>);
static_assert(!supports_integral_math_ops<double>);

template <typename T>
concept supports_pointer = std::is_pointer_v<std::remove_cv_t<T>>;

static_assert(!supports_pointer<int>);
static_assert(supports_pointer<int*>);
static_assert(supports_pointer<int const*>);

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
                conditional_mixin<supports_pointer<ValueT>, pointer_mixin<T>>,
                conditional_mixin<supports_math_ops<ValueT>, math_ops_mixin<T>>,
                conditional_mixin<supports_boolean_ops<ValueT>, boolean_mixin<T>>,
                conditional_mixin<supports_integral_math_ops<ValueT>, integral_math_ops_mixin<T>>,
                conditional_mixin<supports_call_operator<ValueT> || Options.has_option(mixin_options::callable), callable_mixin<T>>
{
    using mixins_list = std::tuple<
        conditional_mixin<supports_equals<ValueT>, equals_mixin<T>>,
        conditional_mixin<supports_equality<ValueT>, equality_mixin<T>>,
        conditional_mixin<supports_pointer<ValueT>, pointer_mixin<T>>,
        conditional_mixin<supports_math_ops<ValueT>, math_ops_mixin<T>>,
        conditional_mixin<supports_boolean_ops<ValueT>, boolean_mixin<T>>,
        conditional_mixin<supports_integral_math_ops<ValueT>, integral_math_ops_mixin<T>>,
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
        static_assert(Options.tag.can_assign_from(Input::options.tag));
    }

    static constexpr bool is_constant = false;
    static constexpr auto const_value = runtime_marker{};

    value_t value;

    constexpr auto& get() const
    {
        return value;
    }
    constexpr auto untagged() const
    {
        return runtime_value<Storage, Options.untagged()>{ value };
    }

    constexpr operator value_t() const
    {
        return get();
    }

    template <typename other_t>
    constexpr auto cast_to()
    {
        constexpr auto other = static_cast<other_t>(get());
        return runtime_value<other_t, Options>{ other };
    }

    template <typename... options>
    constexpr auto with_options()
    {
        using new_t = runtime_value<Storage, Options.template add_options<options...>()>;
        return new_t{ value };
    }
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
        static_assert(static_cast<value_t>(v) == Value, "Value mismatch");
    }

    constexpr constant_value(const_init) {};
    constexpr constant_value() = default;

    static constexpr bool is_constant = true;
    static constexpr auto const_value = Value;

    constexpr auto& get() const
    {
        return const_value;
    }

    static constexpr auto get_instance()
    {
        return constant_value<Storage, Value, Options>{};
    }

    constexpr auto untagged() const
    {
        return constant_value<Storage, Value, Options.untagged()>{};
    }

    constexpr operator value_t() const
    {
        return get();
    }

    template <typename other_t>
    constexpr auto cast_to()
    {
        constexpr auto other = static_cast<other_t::value_t>(Value);
        return constant_value<other_t, other, Options>{};
    }

    template <typename... options>
    constexpr auto with_options()
    {
        using new_t = constant_value<Storage, Value, Options.template add_options<options...>()>;
        return new_t{};
    }

    // Equality operator - be more specific to avoid ambiguity with !=
    template <typename OtherType>
    constexpr bool operator==(OtherType const& other) const
    {
        return other == get();
    }
};

template <auto V>
struct __nttp_probe
{
};

// Strong version: call must be a core constant expression AND its result NTTP-usable.
#define CAN_MATERIALIZE_CALL(F_EXPR, /* args... */...) (requires { typename __nttp_probe<std::invoke((F_EXPR), __VA_ARGS__)>; })

// Lighter version: just “constexpr-invocable” (result type can be non-NTTP).
// We force CE via a dummy NTTP of *int* that discards the call’s value.
#define IS_CONSTEXPR_INVOKABLE(F_EXPR, /* args... */...)                                                                                                                                                                                                                                                   \
    (requires {                                                                                                                                                                                                                                                                                            \
        []<int = ((void)std::invoke((F_EXPR), __VA_ARGS__), 0)>()                                                                                                                                                                                                                                          \
        {                                                                                                                                                                                                                                                                                                  \
        };                                                                                                                                                                                                                                                                                                 \
    })

#define VALID_AS_TEMPLATE_ARGUMENT(var)                                                                                                                                                                                                                                                                    \
    (requires {                                                                                                                                                                                                                                                                                            \
        []<auto V = (var)>()                                                                                                                                                                                                                                                                               \
        {                                                                                                                                                                                                                                                                                                  \
        };                                                                                                                                                                                                                                                                                                 \
    })

template <typename... ConcreteTypes>
struct typed_invoke
{
    template <typename F>
    static constexpr auto call(F&& f, ConcreteTypes... args)
    {
        return f(args...);
    }

    template <typename F>
    static constexpr auto call(F const& f, ConcreteTypes... args)
    {
        return f(args...);
    }
};

template <typename Storage, auto Value, auto Options>
    requires(is_options<decltype(Options)>)
struct c_value;

template <auto Func>
template <typename... Args>
constexpr auto apply_wrapper<Func>::operator()(Args const&... args) const
{
    using result_type = std::remove_cvref_t<decltype(typed_invoke<unwrapped_type<Args>...>::call(func, unwrap_value(args)...))>;

    // @TODO lets make some rigorous tests for this, beacuse the behavior is subtle....
    if constexpr (CAN_MATERIALIZE_CALL(Func, unwrap_value(args)...))
    {
        // All arguments are constant - evaluate at compile time
        constexpr auto result = typed_invoke<unwrapped_type<Args>...>::call(func, unwrap_value(args)...);
        if constexpr (is_constant_value<decltype(result)>)
        {
            return result;
        }
        else
        {
            return constant_value<result_type, unwrap_value(result)>{};
        }
    }
    else if constexpr ((maybe_constant_value<Args> || ...))
    {
        // At least one argument is a c_value, so we want to return a c_value
        const auto result = typed_invoke<unwrapped_type<Args>...>::call(func, unwrap_value(args)...);
        if constexpr (maybe_constant_value<decltype(result)>)
        {
            return result;
        }
        else
        {
            return c_value{ unwrap_value(result) };
        }
    }
    else
    {
        // NO values are c_values, so we just keep the "raw" value.
        return Func(std::forward<decltype(args)>(args)...);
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
    if constexpr (requires { Storage::is_properties; })
    {
        using Subproperties = subproperty_cast_t<Storage, Options.tag>;
        using T             = Subproperties::template from_pack<Value>;
        return type_code<T>{};
    }
    else if constexpr (is_constant_value<Storage>)
    {
        static_assert(Storage::options.tag == Options.tag, "Storage tag must match Options tag");
        static_assert(Value == Storage::const_value, "Value must match Storage's const_value");
        return type_code<Storage>{};
    }
    else if constexpr (is_runtime_value<Storage>)
    {
        return type_code<Storage>{};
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
    using type = make_c_value_type<Storage, Value, Options>;
};

template <is_constant_value Input, auto options = Input::options>
c_value(Input) -> c_value<typename Input::value_t, Input::const_value, options>;

template <is_runtime_value Input, auto options = Input::options>
c_value(Input) -> c_value<typename Input::value_t, runtime_marker{}, options>;

template <typename Input, auto options = default_options>
c_value(Input) -> c_value<Input, runtime_marker{}, options>;

template <typename T>
struct is_c_value_exact : std::false_type
{
};

template <typename Storage, auto Value, auto Options>
struct is_c_value_exact<c_value<Storage, Value, Options>> : std::true_type
{
};

template <typename T>
concept is_c_value = is_c_value_exact<std::remove_cv_t<T>>::value;

// Tagged value assert - uses static_assert for constant_value<bool>, runtime assert for runtime_value<bool>
template <bool Value, auto Options>
    requires(is_options<decltype(Options)>)
constexpr void tagged_value_assert_impl(constant_value<bool, Value, Options> const&, const char*, size_t, const char* = "Static assertion failed")
{
    // "Static assertion failed: " + std::string(message) + " at " + std::string(filename) + ":" + std::to_string(line);
    static_assert(Value);
}

template <auto Options>
    requires(is_options<decltype(Options)>)
constexpr void tagged_value_assert_impl(runtime_value<bool, Options> const& condition, const char*, size_t, const char* = "Runtime assertion failed")
{
    // std::cout << "Runtime assertion at " << filename << ":" << line << " - " << message << std::endl;
    assert(condition.get());
}

constexpr void tagged_value_assert_impl(bool condition, const char*, size_t, const char* = "Runtime assertion failed")
{
    // std::cout << "Runtime assertion at " << filename << ":" << line << " - " << message << std::endl;
    assert(condition);
}

#define tagged_value_assert(condition, msg) tagged_value_assert_impl(condition, __FILE__, __LINE__, msg)

template <auto V, auto Options = default_options>
    requires(is_options<decltype(Options)>)
constexpr auto cv{ c_value<std::remove_cvref_t<decltype(V)>, V, Options>{} };

// @TODO dont do this
template <auto V, auto Options = default_options>
    requires(is_options<decltype(Options)>)
constexpr auto _cv{ c_value<std::remove_cvref_t<decltype(V)>, V, Options>{} };

template <typename T>
constexpr auto cv_cast(auto value)
{
    return apply_values<[](auto v)
                        {
                            return static_cast<T>(v);
                        }>(value);
}

constexpr auto callable_opts = options{ no_tag{}, cv<mixin_options::callable> };

template <auto V, auto Options = default_options>
    requires(is_options<decltype(Options)>)
constexpr auto cv_func{ c_value<std::remove_cvref_t<decltype(V)>, V, options{ no_tag{}, cv<mixin_options::callable> }>{} };

template <typename Storage, auto Options = default_options>
    requires(is_options<decltype(Options)>)
struct tag_spec
{
    using storage                 = Storage;
    static constexpr auto options = Options;
    static constexpr auto tag     = Options.tag;

    constexpr tag_spec()                           = default;
    constexpr tag_spec(const tag_spec&)            = default;
    constexpr tag_spec(tag_spec&&)                 = default;
    constexpr tag_spec& operator=(const tag_spec&) = default;
    constexpr tag_spec& operator=(tag_spec&&)      = default;
    constexpr tag_spec(auto...)
    {
    }

    // @TODO not ideal because these get duplicated, right?
    template <typename Tag>
    static constexpr auto with_storage(Tag)
    {
        return tag_spec<typename Tag::type, Options>{};
    }

    template <typename Other>
    constexpr bool operator==(Other const&) const
    {
        return std::is_same_v<tag_spec, Other>;
    }
};

template <typename Storage, typename OptionsT>
    requires(is_options<OptionsT>)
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

// template <auto ConstValue, typename Spec>
// constexpr auto make_storage(Spec spec)
// {
//     using storage = Spec::storage;
//     if constexpr (is_aggregate_value<storage>)
//     {
//         // static_assert(is_const_pack<ConstValue>);
//         using ActualStorage = is_const_pack
//     }
// }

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

    static constexpr auto transform_spec(auto transform_func)
    {
        using new_spec = decltype(transform_func(Spec));
        return property<new_spec{}>{};
    }

    template <auto transform_func>
    using transform_spec_t = decltype(transform_spec(transform_func));

    template <auto ConstValue>
    struct base_impl : chain_mixins<tuple_cat_t<mixins_t, std::tuple<c_value<storage_t, ConstValue, Spec.options>>>>
    {
        static constexpr auto is_property = true;

        using description_t = property;
        using base          = c_value<storage_t, ConstValue, Spec.options>;
        using mixin_base    = chain_mixins<tuple_cat_t<mixins_t, std::tuple<base>>>;

        static constexpr auto spec = Spec;
        static constexpr auto tag  = Spec.tag;
        using storage              = decltype(Spec)::storage;

        template <auto parent_tag>
        using as_subproperty_of = property<tag_spec{ type_code_v<storage>, spec.options.retagged(join_tags(parent_tag, tag)) }>::template base_impl<ConstValue>;

        template <auto NewSpec>
            requires(is_tag_spec<decltype(Spec)>)
        constexpr auto as()
        {
            using T = property<NewSpec>::template base_impl<ConstValue>;
            return T{ this->get() };
        }

    public:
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

    static constexpr auto make(auto const& value)
    {
        return base_impl{ value };
    }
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
    constexpr auto test_callable_opts = options{ no_tag{}, cv<mixin_options::callable> };
    constexpr auto func =
        cv<[](auto a, auto b)
           {
               return a * b;
           },
           test_callable_opts>;

    static_assert(test_callable_opts.has_option(mixin_options::callable), "Callable option should be set");

    constexpr auto func_result_const    = func(cv<3>, cv<4>); // Should be c_value<int, 12>
    constexpr auto func_result_nonconst = func(3, cv<4>); // Should be c_value<int, 12>

    static_assert(CAN_MATERIALIZE_CALL(func.const_value, cv<3>, cv<4>));
    constexpr auto func_actual = func.const_value;
    static_assert(CAN_MATERIALIZE_CALL(func_actual, cv<3>, cv<4>));
    constexpr auto func_actual_result = apply_values<func_actual>(cv<3>, cv<4>);
    static_assert(is_constant_value<decltype(func_actual_result)>);

    static_assert(is_constant_value<decltype(func_result_const)>);
    static_assert(is_runtime_value<decltype(func_result_nonconst)>);
}

template <auto... Consts>
struct const_pack
{
    template <template <auto...> typename BaseT>
    using apply = BaseT<Consts...>;

    static constexpr auto append(auto newConst)
    {
        return const_pack<Consts..., newConst>{};
    }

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
consteval auto matching_type_index_impl()
{
    if constexpr (I >= std::tuple_size_v<Tuple>)
    {
        static_assert(std::is_same_v<decltype(Spec), void>, "Spec is:");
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
constexpr auto matching_type_index = matching_type_index_impl<Spec, Tuple>();

template <typename Spec, auto ConstValue>
using infer_base = Spec::template base_impl<ConstValue>;

template <is_mixin_option auto Mixin, typename... PropertySpecs>
struct properties_impl
{
    static constexpr auto is_properties = true;

    static constexpr auto specs = std::tuple<PropertySpecs...>{};

    template <auto parent_tag>
    using as_subproperties_of = properties_impl<Mixin, subproperty_cast_t<PropertySpecs, parent_tag>...>;

    static constexpr auto transform_specs(auto transform_func)
    {
        return properties_impl<Mixin, decltype(PropertySpecs::transform_spec(transform_func))...>{};
    }

    template <auto transform_func>
    using transform_specs_t = decltype(transform_specs(transform_func));

    template <auto... ConstValue>
    struct base_impl;

    template <auto... ConstValue>
    using instance_t = std::conditional_t<Mixin == no_mixin, base_impl<ConstValue...>, typename decltype(Mixin)::template mixin<base_impl<ConstValue...>>>;

    template <auto... ConstValue>
    struct base_impl : infer_base<PropertySpecs, ConstValue>...
    {
        static_assert(sizeof...(PropertySpecs) == sizeof...(ConstValue), "Must provide a constant value for each property.");

        static constexpr auto is_properties = true;

        using properties_base_t               = properties_impl;
        static constexpr auto properties_base = type_code<properties_impl>{};

        // using infer_base<PropertySpecs, ConstValue>::get_property...;

        template <auto parent_tag>
        using as_subproperties_of = properties_impl<Mixin, subproperty_cast_t<PropertySpecs, parent_tag>...>::template instance_t<ConstValue...>;

        using const_values_t               = const_pack<ConstValue...>;
        using subtypes                     = std::tuple<infer_base<PropertySpecs, ConstValue>...>;
        static constexpr auto const_values = const_pack<ConstValue...>{};
        static constexpr auto is_constant  = (infer_base<PropertySpecs, ConstValue>::is_constant && ...);

        template <auto Spec, auto NewConstValue>
        using replace_with_const = instance_t<infer_base<PropertySpecs, ConstValue>::template replace_with_const<Spec, NewConstValue>::const_value...>;

        decltype(auto) get() const
        {
            return *this;
        }

        template <typename Other>
            requires(std::is_same_v<properties_base_t, typename Other::properties_base_t>)
        constexpr bool operator==(const Other& other) const
        {
            return ((prop(PropertySpecs::spec) == other.prop(PropertySpecs::spec)) && ...);
        }

        template <typename Other>
            requires(std::is_same_v<properties_base_t, typename Other::properties_base_t>)
        constexpr bool operator!=(const Other& other) const
        {
            return !(*this == other);
        }

        // @TODO should be const...
        constexpr auto transform(auto spec_transform, auto value_transform) const
        {
            using new_properties = decltype(transform_specs(spec_transform));

            auto leaf_value_transform = [&](auto value, auto tag)
            {
                using ValueType = std::remove_cvref_t<decltype(value)>;
                if constexpr (is_aggregate_value<ValueType>)
                {
                    return value.transform(spec_transform, value_transform);
                }
                else
                {
                    return value_transform(value.untagged(), tag);
                }
            };

            return new_properties::make(leaf_value_transform((*this)[PropertySpecs::spec], PropertySpecs::spec.tag)...);
            // return new_properties::make(this->template operator[](PropertySpecs::spec)...);
        }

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
            constexpr auto index = matching_type_index<spec, subtypes>;
            using Detected       = std::tuple_element_t<index, subtypes>;
            return type_code<Detected>{};
        }

        template <typename SpecT>
        constexpr decltype(auto) prop(SpecT spec) const
        {
            constexpr auto index = matching_type_index<spec, subtypes>;
            using Detected       = std::tuple_element_t<index, subtypes>;

            static_assert(static_assert_extra_info<!std::is_void_v<Detected>, SpecT>, "Property not found in subtypes.");
            static_assert(static_assert_extra_info<!std::is_void_v<Detected>, decltype(PropertySpecs::spec)...>, "Valid tags are...");

            return static_cast<Detected const&>(*this);
        }

        template <typename FirstSpec, typename... Specs>
        constexpr decltype(auto) operator[](FirstSpec spec, Specs... specs) const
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
                return p;
            }
        }

        template <size_t Index>
        constexpr auto prop_at() const
        {
            using Base = std::tuple_element_t<Index, subtypes>;
            return static_cast<Base const&>(*this);
        }

        template <typename SpecT>
        constexpr auto value_at(SpecT spec = {}) const
        {
            constexpr auto index = matching_type_index<spec, subtypes>;
            using Detected       = std::tuple_element_t<index, subtypes>;
            return Detected::get();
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

        template <typename SpecT>
        constexpr auto set(SpecT spec, auto new_value) const
        {
            return transform(
                [](auto s)
                {
                    return s;
                },
                [&](auto value, auto tag)
                {
                    if constexpr (spec == tag)
                    {
                        return new_value;
                    }
                    else
                    {
                        return value;
                    }
                });
        }
    };

    template <typename T>
    struct from_pack_impl;

    template <auto... Values>
    struct from_pack_impl<const_pack<Values...>>
    {
        using type = instance_t<Values...>;
    };

    template <auto Pack>
    using from_pack = typename from_pack_impl<decltype(Pack)>::type;

    template <auto... Consts>
    using base = instance_t<Consts...>;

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
        return instance_t<unwrap_const_value<std::remove_cvref_t<Values>>()...>{ PropertySpecs::make(property_forward<Values, Is>(std::forward<Values>(values)))... };
    }

    template <typename... Values>
    static constexpr auto make(Values&&... values)
    {
        return make_impl(std::make_index_sequence<sizeof...(PropertySpecs)>{}, std::forward<Values>(values)...);
    }
};

// namespace props
// {
// constexpr auto rows  = tag_spec{ type_code_v<size_t>, options{ tag_v<struct _rows_tag> } };
// constexpr auto cols  = tag_spec{ type_code_v<size_t>, options{ tag_v<struct _cols_tag> } };
// constexpr auto count = tag_spec{ type_code_v<size_t>, options{ tag_v<struct _count_tag> } };
// } // namespace props

// using p1 = properties_impl<no_mixin, decltype(props::rows), decltype(props::cols)>;
// using p2 = properties_impl<no_mixin, p1, decltype(props::count)>;

// template <auto spec_v, typename... properties>
// struct property_2 : protected properties...
// {
//     static constexpr auto spec = spec_v;
//     using spec_t               = decltype(spec_v);

//     using subtypes = std::tuple<properties...>;

//     template <typename SpecT>
//     constexpr decltype(auto) prop(SpecT spec) const
//     {
//         constexpr auto index = matching_type_index<spec, subtypes>;
//         using detected_t     = std::tuple_element_t<index, subtypes>;

//         static_assert(static_assert_extra_info<!std::is_void_v<detected_t>, SpecT>, "Property not found in subtypes.");
//         static_assert(static_assert_extra_info<!std::is_void_v<detected_t>, decltype(spec.specs)>, "Valid tags are...");

//         return static_cast<detected_t const&>(*this);
//     }
// };

// template <auto spec_v, typename... args_t>
// auto make_properties_2(args_t... args)
// {
//     return [&](auto... specs)
//     {
//         return property_2<spec_v, std::remove_cvref_t<decltype(property<specs>::make(args))>...>{ property<specs>::make(args)... };
//     }(spec_v.specs);
// };

// constexpr auto asdfadsf = make_properties_2<p1{}>(4, 5);
// constexpr int asdf      = asdfadsf.prop(props::rows).get();
// static_assert(asdf == 100);

// constexpr auto fa4afs = make_properties_2<p2{}>(asdfadsf, 10);
// static_assert(fa4afs.prop(props::rows) == 100);
// static_assert(fa4afs.prop(props::cols) == 100);
// static_assert(fa4afs.prop(props::count) == 100);

constexpr auto make_properties(is_tag_spec auto... specs)
{
    return properties_impl<no_mixin, property<specs>...>{};
}

constexpr auto make_properties(is_mixin_option auto mixin, is_tag_spec auto... specs)
{
    return properties_impl<mixin, property<specs>...>{};
}

template <auto... Values>
using properties = decltype(make_properties(Values...));

template <typename Base>
struct mixin : Base
{
};

// constexpr auto float_array = [](auto size)
// {
//     return type_code_v<std::array<float, size>>;
// };

// constexpr auto spec_1 = tag_spec{ type_factory_v<float_array>, options{ no_tag{} } };
// using only_specs      = properties<spec_1>;
// using with_options    = properties<mixin_option_v<mixin>, spec_1>;
