#pragma once

#include <basic_types.hpp>
#include <options.hpp>
#include <tag.hpp>
#include <type_tools.hpp>
#include <util/apply_values.hpp>

#include <cassert>
#include <tuple>
#include <type_traits>
#include <utility>

// @TODO move to other file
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

namespace phs
{

namespace detail
{
// forward declares
template <typename T>
constexpr auto unwrap_const_value();

struct runtime_marker
{
    template <typename T>
    constexpr operator T() const
    {
        return T{};
    }
};

template <typename storage_t, is_options auto opts = default_options>
struct runtime_value;

template <typename storage_t, storage_t Value, is_options auto opts = default_options>
struct constant_value;

template <typename type>
struct is_rv_impl : std::false_type
{
};

template <typename storage_t, auto options_t>
struct is_rv_impl<runtime_value<storage_t, options_t>> : std::true_type
{
};

template <typename type>
struct is_cv_impl : std::false_type
{
};

template <typename storage_t, storage_t value, auto opts>
struct is_cv_impl<constant_value<storage_t, value, opts>> : std::true_type
{
};

template <typename storage_t, storage_t value>
struct is_cv_impl<constant_value<storage_t, value>> : std::true_type
{
};

template <typename type_t>
concept is_crv_any = requires {
    { std::remove_cvref_t<type_t>::is_constant } -> std::convertible_to<bool>;
};

template <typename type_t, typename value_t>
concept is_crv = requires {
    { std::remove_cvref_t<type_t>::is_constant } -> std::convertible_to<bool>;
    requires std::is_convertible_v<typename std::remove_cvref_t<type_t>::value_t, value_t>;
};

template <typename type_t>
concept is_cv_any = is_crv_any<type_t> && std::remove_cvref_t<type_t>::is_constant;

template <typename type_t, typename value_t>
concept is_cv = is_crv<type_t, value_t> && std::remove_cvref_t<type_t>::is_constant;

template <typename type_t>
concept is_rv_any = is_crv_any<type_t> && !std::remove_cvref_t<type_t>::is_constant;

template <typename type_t, typename value_t>
concept is_rv = is_crv<type_t, value_t> && !std::remove_cvref_t<type_t>::is_constant;

template <typename T>
concept is_aggregate_value = requires { T::is_properties; };

template <typename T>
concept is_property = requires { T::is_property; };

template <is_cv_any T>
constexpr auto unwrap_value_v = std::remove_cvref_t<T>::static_value;

template <typename T, typename Tag>
constexpr auto subproperty_cast(T&& value, Tag) -> decltype(auto)
{
    using decayed_t = std::remove_cvref_t<T>;

    if constexpr (is_property<decayed_t>)
    {
        using new_type = decayed_t::template as_subproperty_of<Tag{}>;
        return static_cast<new_type>(std::forward<T>(value.untagged()));
    }
    else if constexpr (is_aggregate_value<decayed_t>)
    {
        using new_type = decayed_t::template as_subproperties_of<Tag{}>;
        return static_cast<new_type>(std::forward<T>(value));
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
    else if constexpr (is_crv_any<T>)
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
constexpr auto unwrap_value(T&& value) -> decltype(auto)
{
    using decayed_t = std::remove_cvref_t<T>;

    if constexpr (is_aggregate_value<decayed_t>)
    {
        return std::forward<T>(value);
    }
    else if constexpr (is_property<decayed_t>)
    {
        return unwrap_value(std::forward<T>(value).get());
    }
    else if constexpr (is_cv_any<decayed_t>)
    {
        return unwrap_value(std::forward<T>(value).get());
    }
    else if constexpr (is_rv_any<decayed_t>)
    {
        return unwrap_value(std::forward<T>(value).get());
    }
    else
    {
        return std::forward<T>(value);
    }
}

template <auto Func>
struct apply_wrapper
{
    static constexpr auto func = Func;

    template <typename... Args>
    __attribute__((always_inline)) constexpr auto operator()(Args const&... args) const;

    template <typename Rhs>
    __attribute__((always_inline)) constexpr auto operator|(Rhs const&) const
    {
        return apply_wrapper<[](auto const&... args)
                             {
                                 return Rhs::func(func(args...));
                             }>{};
    }
};

// Convenience function for creating apply_wrapper instances
template <auto Func>
constexpr auto apply_values = apply_wrapper<Func>{};

enum class mixin_options
{
    none,
    equals,
    equality,
    pointer,
    math_ops,
    callable,
};

// Helper to check if all types are constant values
template <typename... args_t>
constexpr bool all_constant_values = (is_cv_any<args_t> && ...);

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
    [[nodiscard]] constexpr auto get_class() const -> T const&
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
    [[nodiscard]] constexpr auto get_class() const -> T const&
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
    [[nodiscard]] constexpr auto get_class() const -> T const&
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
    [[nodiscard]] constexpr auto get_class() const -> T const&
    {
        return static_cast<T const&>(*this);
    }
};

template <typename T>
struct callable_mixin
{
    static constexpr auto is_callable_mixin = true;

    template <typename... args_t>
    constexpr auto operator()(args_t&&... args) const
    {
        constexpr auto func = T::static_value;
        return apply_values<func>(std::forward<args_t>(args)...);
    }
};

constexpr auto operator*(is_cv_any auto const& lhs, is_cv_any auto const& rhs)
    requires(unwrap_value(lhs) * unwrap_value(rhs), true)
{
    return apply_values<
        [](auto a, auto b) -> decltype(a * b)
        {
            return a * b;
        }>(lhs, rhs);
}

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
    [[nodiscard]] constexpr auto get_class() const -> T const&
    {
        return static_cast<T const&>(*this);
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

template <typename value_t, typename type, is_options auto opts = default_options>
struct mixins : conditional_mixin<supports_equals<value_t>, equals_mixin<type>>,
                conditional_mixin<supports_equality<value_t>, equality_mixin<type>>,
                conditional_mixin<supports_pointer<value_t>, pointer_mixin<type>>,
                conditional_mixin<supports_math_ops<value_t>, math_ops_mixin<type>>,
                conditional_mixin<supports_boolean_ops<value_t>, boolean_mixin<type>>,
                conditional_mixin<supports_integral_math_ops<value_t>, integral_math_ops_mixin<type>>,
                conditional_mixin<supports_call_operator<value_t> || opts.has_option(mixin_options::callable), callable_mixin<type>>
{
    using mixins_list = std::tuple<
        conditional_mixin<supports_equals<value_t>, equals_mixin<type>>,
        conditional_mixin<supports_equality<value_t>, equality_mixin<type>>,
        conditional_mixin<supports_pointer<value_t>, pointer_mixin<type>>,
        conditional_mixin<supports_math_ops<value_t>, math_ops_mixin<type>>,
        conditional_mixin<supports_boolean_ops<value_t>, boolean_mixin<type>>,
        conditional_mixin<supports_integral_math_ops<value_t>, integral_math_ops_mixin<type>>,
        conditional_mixin<supports_call_operator<value_t> || opts.has_option(mixin_options::callable), callable_mixin<type>>>;
};

template <typename storage_t, is_options auto opts>
struct runtime_value : mixins<storage_t, runtime_value<storage_t, opts>, opts>
{
    using value_t = storage_t;

    static constexpr auto tag          = opts.tag;
    static constexpr auto options      = opts;
    static constexpr auto is_constant  = false;
    static constexpr auto static_value = runtime_marker{};
    value_t value;

    template <typename input_t>
    constexpr runtime_value(input_t const& v) : value{ static_cast<storage_t>(v) }
    {
    }

    template <is_rv_any input_t>
    constexpr runtime_value(input_t const& v) : value{ static_cast<storage_t>(v.get()) }
    {
        static_assert(opts.tag.can_assign_from(input_t::options.tag));
    }

    [[nodiscard]] constexpr auto& get() const
    {
        return value;
    }
    [[nodiscard]] constexpr auto untagged() const
    {
        return runtime_value<storage_t, opts.untagged()>{ value };
    }

    constexpr operator value_t() const
    {
        return get();
    }

    template <typename other_t>
    constexpr auto cast_to()
    {
        constexpr auto other = static_cast<other_t>(get());
        return runtime_value<other_t, opts>{ other };
    }

    template <typename... options>
    constexpr auto with_options()
    {
        using new_t = runtime_value<storage_t, opts.template add_options<options...>()>;
        return new_t{ value };
    }
};

template <typename input_t>
runtime_value(input_t) -> runtime_value<typename std::remove_cvref_t<input_t>>;

struct const_init
{
};

template <typename storage_t, storage_t value, is_options auto opts>
struct constant_value : mixins<storage_t, constant_value<storage_t, value, opts>, opts>
{
    using value_t                 = storage_t;
    static constexpr auto options = opts;
    static constexpr auto tag     = opts.tag;

    template <typename Input>
    constexpr constant_value(Input v)
    {
        static_assert(Input::is_constant, "Value must be constant");
        static_assert(static_cast<value_t>(v) == value, "Value mismatch");
    }

    constexpr constant_value(const_init) {};
    constexpr constant_value() = default;

    static constexpr bool is_constant  = true;
    static constexpr auto static_value = value;

    [[nodiscard]] constexpr auto& get() const
    {
        return static_value;
    }

    static constexpr auto get_instance()
    {
        return constant_value<storage_t, value, opts>{};
    }

    [[nodiscard]] constexpr auto untagged() const
    {
        return constant_value<storage_t, value, opts.untagged()>{};
    }

    constexpr operator value_t() const
    {
        return get();
    }

    template <typename other_t>
    constexpr auto cast_to()
    {
        constexpr auto other = static_cast<other_t::value_t>(value);
        return constant_value<other_t, other, opts>{};
    }

    template <typename... options>
    constexpr auto with_options()
    {
        using new_t = constant_value<storage_t, value, opts.template add_options<options...>()>;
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
    requires(is_cv_any<Storage> && is_options<decltype(Options)>)
struct make_constant_value_impl<constant_value<Storage, Value, Options>>
{
    using type = constant_value<Storage, Value, Options>;
};

template <typename Storage, Storage Value, auto Options = default_options>
    requires(is_options<decltype(Options)>)
using make_constant_value = typename make_constant_value_impl<constant_value<Storage, Value, Options>>::type;

template <typename Storage, auto Value, is_options auto Options = default_options>
constexpr auto make_cr_value_type()
{
    // Don't make recursive values - unwrap if we detect storage is already a c_value
    if constexpr (requires { Storage::is_properties; })
    {
        using Subproperties = subproperty_cast_t<Storage, Options.tag>;
        using T             = Subproperties::template from_pack<Value>;
        return type_code<T>{};
    }
    else if constexpr (is_cv_any<Storage>)
    {
        static_assert(Storage::options.tag == Options.tag, "Storage tag must match Options tag");
        static_assert(Value == Storage::static_value, "Value must match Storage's static_value");
        return type_code<Storage>{};
    }
    else if constexpr (is_rv_any<Storage>)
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

template <typename storage_t, auto value, is_options auto options = default_options>
using cv_value = decltype(make_cr_value_type<storage_t, value, options>())::type;

template <typename input_t>
constexpr auto make_c_value(input_t input)
{
    if constexpr (is_cv_any<input_t>)
    {
        return cv_value<typename input_t::value_t, input_t::static_value, input_t::options>{};
    }
    else if constexpr (is_rv_any<input_t>)
    {
        return cv_value<typename input_t::value_t, runtime_marker{}, input_t::options>{};
    }
    else
    {
        return cv_value<std::remove_cvref_t<input_t>, runtime_marker{}, default_options>{ std::move(input) };
    }
}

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
constexpr auto cv{ cv_value<std::remove_cvref_t<decltype(V)>, V, Options>{} };

// @TODO dont do this
template <auto V, auto Options = default_options>
    requires(is_options<decltype(Options)>)
constexpr auto _cv{ cv_value<std::remove_cvref_t<decltype(V)>, V, Options>{} };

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
constexpr auto cv_func{ cv_value<std::remove_cvref_t<decltype(V)>, V, options{ no_tag{}, cv<mixin_options::callable> }>{} };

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

template <typename... concrete_types_t>
struct typed_invoke
{
    template <typename func_t>
    static constexpr auto call(func_t&& f, concrete_types_t... args)
    {
        return f(args...);
    }

    template <typename func_t>
    static constexpr auto call(func_t const& f, concrete_types_t... args)
    {
        return f(args...);
    }
};

template <auto func, typename... args_t>
constexpr auto apply_with_func(args_t const&... args)
{
    using result_type = std::remove_cvref_t<decltype(typed_invoke<unwrapped_type<args_t>...>::call(func, unwrap_value(args)...))>;

    // @TODO lets make some rigorous tests for this, beacuse the behavior is subtle....
    if constexpr (CAN_MATERIALIZE_CALL(func, unwrap_value(args)...))
    {
        // All arguments are constant - evaluate at compile time
        constexpr auto result = typed_invoke<unwrapped_type<args_t>...>::call(func, unwrap_value(args)...);
        if constexpr (is_cv_any<decltype(result)>)
        {
            return result;
        }
        else
        {
            return constant_value<result_type, unwrap_value(result)>{};
        }
    }
    else if constexpr ((is_crv_any<args_t> || ...))
    {
        // At least one argument is a c_value, so we want to return a c_value
        const auto result = typed_invoke<unwrapped_type<args_t>...>::call(func, unwrap_value(args)...);
        if constexpr (is_crv_any<decltype(result)>)
        {
            return result;
        }
        else
        {
            return make_c_value(unwrap_value(result));
        }
    }
    else
    {
        // NO values are c_values, so we just keep the "raw" value.
        return func(std::forward<decltype(args)>(args)...);
    }
}

template <auto func>
template <typename... args_t>
__attribute__((always_inline)) constexpr auto apply_wrapper<func>::operator()(args_t const&... args) const
{
    return detail::apply_with_func<func>(args...);
}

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
    struct base_impl : chain_mixins<tuple_cat_t<mixins_t, std::tuple<cv_value<storage_t, ConstValue, Spec.options>>>>
    {
        static constexpr auto is_property = true;

        using description_t = property;
        using base          = cv_value<storage_t, ConstValue, Spec.options>;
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

    static_assert(CAN_MATERIALIZE_CALL(func.static_value, cv<3>, cv<4>));
    constexpr auto func_actual = func.static_value;
    static_assert(CAN_MATERIALIZE_CALL(func_actual, cv<3>, cv<4>));
    constexpr auto func_actual_result = apply_values<func_actual>(cv<3>, cv<4>);
    static_assert(is_cv_any<decltype(func_actual_result)>);

    static_assert(is_cv_any<decltype(func_result_const)>);
    static_assert(!is_cv_any<decltype(func_result_nonconst)>);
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
    else if constexpr (is_cv_any<Base>)
    {
        return Base::static_value;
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
        using replace_with_const = instance_t<infer_base<PropertySpecs, ConstValue>::template replace_with_const<Spec, NewConstValue>::static_value...>;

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

} // namespace detail

using detail::_cv;
using detail::apply_values;
using detail::cv;
using detail::cv_func;
using detail::is_aggregate_value;
using detail::is_crv;
using detail::is_crv_any;
using detail::is_cv;
using detail::is_cv_any;
using detail::is_property;
using detail::is_rv;
using detail::is_rv_any;
using detail::is_tag_spec;
using detail::mixin_options;
using detail::properties;
using detail::property;
using detail::tag_spec;
using detail::unwrap_value;
using detail::unwrapped_type;

} // namespace phs