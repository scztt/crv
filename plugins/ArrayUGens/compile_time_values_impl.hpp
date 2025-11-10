#pragma once

#include <basic_types.hpp>
#include <options.hpp>
#include <tag.hpp>
#include <type_tools.hpp>
#include <util/apply_values.hpp>
#include <util/call_or_forward.hpp>
#include <util/forward_move.hpp>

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
concept is_aggregate_value = requires { std::remove_cvref_t<T>::is_properties; };

template <typename T>
concept is_property = requires { std::remove_cvref_t<T>::is_property; };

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
        using new_type = decayed_t::properties_base_t::template as_subproperties_of<Tag{}>;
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
                            }>(get_class(), other);
    }

    constexpr auto operator!=(auto const& other) const
    {
        return apply_values<[](auto a, auto b)
                            {
                                return a != b;
                            }>(get_class(), other);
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
    constexpr runtime_value(input_t const& v)
        : value{ static_cast<value_t>(unwrap_value(v)) }
    {
    }

    template <is_rv_any input_t>
    constexpr runtime_value(input_t const& v)
        : value{ static_cast<value_t>(unwrap_value(v)) }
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

    template <is_options auto options>
    using with_options_t = runtime_value<storage_t, options>;

    template <is_options auto... options>
    constexpr auto with_options()
    {
        return with_options_t{ value };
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

    template <is_options auto options>
    using with_options_t = constant_value<storage_t, value, options>;

    template <is_options auto options>
    constexpr auto with_options()
    {
        return with_options_t{};
    }

    // Equality operator - be more specific to avoid ambiguity with !=
    template <typename other_type_t>
    constexpr auto operator==(other_type_t const& other) const -> bool
    {
        return other == get();
    }
};

template <auto V>
concept is_runtime_marker_value = std::same_as<std::remove_cvref_t<decltype(V)>, runtime_marker>;

template <typename T>
struct make_runtime_value_impl;

template <typename storage_t, auto Options>
    requires(is_options<decltype(Options)>)
struct make_runtime_value_impl<runtime_value<storage_t, Options>>
{
    using type = runtime_value<storage_t, Options>;
};

template <typename storage_t, auto Options = default_options>
    requires(is_options<decltype(Options)>)
using make_runtime_value = typename make_runtime_value_impl<runtime_value<storage_t, Options>>::type;

template <typename storage_t>
struct make_constant_value_impl
{
    using type = constant_value<storage_t, storage_t{}, default_options>;
};

template <typename storage_t, storage_t Value, is_options auto Options>
    requires(is_cv_any<storage_t>)
struct make_constant_value_impl<constant_value<storage_t, Value, Options>>
{
    using type = constant_value<storage_t, Value, Options>;
};

template <typename storage_t, storage_t Value, auto Options = default_options>
    requires(is_options<decltype(Options)>)
using make_constant_value = typename make_constant_value_impl<constant_value<storage_t, Value, Options>>::type;

template <typename storage_t, auto value, is_options auto Options = default_options>
constexpr auto make_cr_value_type()
{
    // Don't make recursive values - unwrap if we detect storage is already a c_value
    if constexpr (requires { storage_t::is_properties; })
    {
        if constexpr (Options.tag == no_tag{})
        {
            return type_code<storage_t>{};
        }
        else
        {
            using _t              = storage_t::template from_pack<value>;
            using subproperties_t = subproperty_cast_t<storage_t, Options.tag>;

            return type_code<_t>{};
        }
    }
    else if constexpr (is_cv_any<storage_t>)
    {
        static_assert(storage_t::options.tag == Options.tag, "storage_t tag must match Options tag");
        static_assert(value == storage_t::static_value, "Value must match storage_t's static_value");
        return type_code<storage_t>{};
    }
    else if constexpr (is_rv_any<storage_t>)
    {
        return type_code<storage_t>{};
    }
    else if constexpr (is_runtime_marker_value<value>)
    {
        return type_code<runtime_value<storage_t, Options>>{};
    }
    else
    {
        return type_code<constant_value<storage_t, static_cast<storage_t>(value), Options>>{};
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
template <bool Value, is_options auto Options>
constexpr void tagged_value_assert_impl(
    constant_value<bool, Value, Options> const&, const char*, size_t, const char* = "Static assertion failed")
{
    // "Static assertion failed: " + std::string(message) + " at " + std::string(filename) + ":" + std::to_string(line);
    static_assert(Value);
}

template <is_options auto Options>
constexpr void tagged_value_assert_impl(
    runtime_value<bool, Options> const& condition, const char*, size_t, const char* = "Runtime assertion failed")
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

template <auto V, is_options auto Options = default_options>
constexpr auto cv{ cv_value<std::remove_cvref_t<decltype(V)>, V, Options>{} };

template <auto V, is_options auto Options = default_options>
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

template <auto V, is_options auto Options = default_options>
constexpr auto cv_func{ cv_value<std::remove_cvref_t<decltype(V)>, V, options{ no_tag{}, cv<mixin_options::callable> }>{} };

template <typename storage_t, auto Options = default_options>
    requires(is_options<decltype(Options)>)
struct tag_spec
{
    using storage                 = storage_t;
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
    template <typename tag_t>
    static constexpr auto with_storage(tag_t)
    {
        return tag_spec<typename tag_t::type, Options>{};
    }

    template <typename other_t>
    constexpr auto operator==(other_t const&) const -> bool
    {
        return std::is_same_v<tag_spec, other_t>;
    }
};

template <typename storage_t, is_options options_t_t>
tag_spec(type_code<storage_t>, options_t_t) -> tag_spec<storage_t, options_t_t{}>;

template <typename T>
struct is_tag_spec_impl : std::false_type
{
};

template <typename storage_t, is_options auto Options>
struct is_tag_spec_impl<tag_spec<storage_t, Options>> : std::true_type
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

template <typename value_t>
using as_crv_type = std::conditional_t<is_crv_any<value_t>, std::remove_cvref_t<value_t>, runtime_value<std::remove_cvref_t<value_t>>>;

template <typename _t>
concept is_crv_any_or_properties = is_crv_any<_t> || is_aggregate_value<_t>;

template <is_tag_spec auto spec_v>
struct property
{
    static constexpr auto spec = spec_v;
    static constexpr auto tag  = spec_v.tag;
    using storage_t            = decltype(spec_v)::storage;
    using mixins_t             = decltype(spec_v.options.mixins());

    static constexpr auto transform_spec(auto transform_func)
    {
        using new_spec = decltype(transform_func(spec_v));
        return property<new_spec{}>{};
    }

    template <auto transform_func>
    using transform_spec_t = decltype(transform_spec(transform_func));

    template <auto parent_spec>
    using as_subproperty = property<tag_spec{ type_code_v<storage_t>, spec_v.options.retagged(join_tags(parent_spec.tag, tag)) }>;

    template <is_crv_any_or_properties value_t>
    struct instance : value_t, mixin_all_tuple<mixins_t>::template mixin<instance<value_t>>
    {
        static constexpr auto is_property = true;

        using description_t = property;
        using value_base    = value_t;
        using mixin_base    = mixin_all_tuple<mixins_t>::template mixin<instance<value_t>>;

        static constexpr auto spec = spec_v;
        static constexpr auto tag  = spec_v.tag;
        using storage              = decltype(spec_v)::storage;

        template <auto parent_spec>
        using as_subproperty_of = property::as_subproperty<parent_spec>::template instance<value_t>;

        template <is_options auto options>
        using with_options_t = property<tag_spec{ type_code_v<storage_t>, options }>::template instance<value_t>;

        template <is_options auto options>
        constexpr auto with_options()
        {
            return with_options_t<options>{ this->get() };
        }

        template <is_tag_spec auto new_spec>
        constexpr auto as()
        {
            using new_t = property<new_spec>::template instance<value_t>;
            return new_t{ this->get() };
        }

        template <is_tag_spec auto search_spec, auto const_value>
        // @TODO require same type
        using replace_with_const =
            std::conditional_t<search_spec == spec_v, typename property<search_spec>::template instance<decltype(const_value)>, instance>;

        constexpr instance(auto v)
            : mixin_base{},
              value_base{ v }
        {
            if constexpr (requires { v.options.tag; })
            {
                static_assert(tag.can_assign_from(v.options.tag));
            }
        }
    };

    template <typename value_t>
    instance(value_t) -> instance<as_crv_type<value_t>()>;

    template <typename value_t>
    static constexpr auto make(value_t&& value)
    {
        if constexpr (is_property<value_t>)
        {
            static_assert(spec_v == std::remove_cvref_t<value_t>::spec, "Property spec mismatch");
            using type = std::remove_cvref_t<value_t>;
            return type{ value };
        }
        else if constexpr (is_aggregate_value<value_t>)
        {
            using type = instance<std::remove_cvref_t<decltype(value)>>;
            return type{ value };
        }
        else if constexpr (is_crv_any<value_t> && requires { static_cast<storage_t>(value); })
        {
            using type = std::remove_cvref_t<value_t>::template with_options_t<spec_v.options>;
            return instance<type>{ value };
        }
        else
        {
            using crv_t = decltype(make_c_value(value));
            return instance<crv_t>{ make_c_value(value) };
        }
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

template <typename spec_t>
constexpr auto matching_spec_index(spec_t spec, auto property_tuple)
{
    return std::apply(
        [&](auto... property)
        {
            size_t index = 0;
            ((property.spec == spec_t{} ? true : (index++, false)) || ...);
            // assert(index < sizeof...(property), "No matching property spec found.");
            return index;
        },
        property_tuple);
}

// template <typename Spec, auto ConstValue>
// using infer_base = Spec::template instance<ConstValue>;

template <is_mixin_option auto mixin, typename... property_specs_t>
struct properties_spec
{
    static constexpr auto specs = std::tuple<property_specs_t...>{};

    template <auto parent_tag>
    using as_subproperties_of = properties_spec<mixin, subproperty_cast_t<property_specs_t, parent_tag>...>;

    static constexpr auto transform_specs(auto transform_func)
    {
        return properties_spec<mixin, decltype(property_specs_t::transform_spec(transform_func))...>{};
    }

    template <auto transform_func>
    using transform_specs_t = decltype(transform_specs(transform_func));

    template <typename... property_instances_t>
    struct instance;

    template <typename... property_instances_t>
    struct instance : property_instances_t::template with_options_t<property_specs_t::spec.options>...,
                      std::conditional_t<
                          mixin == no_mixin, EmptyBase<instance<property_instances_t...>>,
                          typename decltype(mixin)::template mixin<instance<property_instances_t...>>>
    {

        static constexpr auto is_properties = true;

        // Use [[no_unique_address]] to allow EBO for potentially identical types
        // [[no_unique_address]] std::tuple<property_instances_t...> properties;

        // static_assert(sizeof...(property_specs_t) == sizeof...(property_instances_t), "Must provide a constant value for each
        // property.");

        // static constexpr auto is_properties = true;

        using properties_base_t = properties_spec;
        using subtypes          = std::tuple<typename property_instances_t::template with_options_t<property_specs_t::spec.options>...>;

        template <is_tag_spec auto spec, auto const_value>
        using replace_with_const =
            properties_base_t::instance<typename property_instances_t::template replace_with_const<spec, const_value>...>;

        auto get() const -> decltype(auto)
        {
            return *this;
        }

        template <typename other_t>
            requires(std::is_same_v<properties_base_t, typename other_t::properties_base_t>)
        constexpr auto operator==(const other_t& other) const -> bool
        {
            return ((prop(property_specs_t::spec) == other.prop(property_specs_t::spec)) && ...);
        }

        template <typename other_t>
            requires(std::is_same_v<properties_base_t, typename other_t::properties_base_t>)
        constexpr auto operator!=(const other_t& other) const -> bool
        {
            return !(*this == other);
        }

        constexpr auto transform(auto spec_transform, auto value_transform) const
        {
            using new_properties = decltype(transform_specs(spec_transform));

            auto leaf_value_transform = [&](auto value, auto tag)
            {
                using value_type = std::remove_cvref_t<decltype(value)>;
                if constexpr (is_aggregate_value<value_type>)
                {
                    return value.transform(spec_transform, value_transform);
                }
                else
                {
                    return value_transform(value.untagged(), tag);
                }
            };

            return new_properties::make(leaf_value_transform((*this)[property_specs_t::spec], property_specs_t::spec.tag)...);
        }

        constexpr instance(instance&)       = default;
        constexpr instance(const instance&) = default;

        template <typename... values_t>
            requires(sizeof...(values_t) == sizeof...(property_instances_t))
        constexpr instance(values_t... values)
            : std::conditional_t<
                  is_aggregate_value<property_instances_t>, property_instances_t,
                  typename property_instances_t::template with_options_t<property_specs_t::spec.options>>{ values }...,
              std::conditional_t<
                  mixin == no_mixin, EmptyBase<instance<property_instances_t...>>,
                  typename decltype(mixin)::template mixin<instance<property_instances_t...>>>{}
        {
        }

        template <typename spec_t>
        static constexpr auto prop_t(spec_t spec)
        {
            constexpr auto index = matching_spec_index(spec, specs);
            using detected_t     = std::tuple_element_t<index, subtypes>;
            return type_code<detected_t>{};
        }

        template <typename spec_t>
        constexpr auto prop(spec_t spec) const -> decltype(auto)
        {
            constexpr auto index = matching_spec_index(spec, specs);
            using detected_t     = std::tuple_element_t<index, subtypes>;

            static_assert(static_assert_extra_info<!std::is_void_v<detected_t>, spec_t>, "Property not found in subtypes.");
            static_assert(static_assert_extra_info<!std::is_void_v<detected_t>, decltype(property_specs_t::spec)...>, "Valid tags are...");

            if constexpr (is_aggregate_value<typename detected_t::description_t::storage_t>)
            {
                return static_cast<detected_t const&>(*this).get();
            }
            else
            {
                return static_cast<detected_t const&>(*this);
            }
        }

        template <typename first_spec_t, typename... specs_t>
        constexpr auto operator[](first_spec_t spec, specs_t... specs) const -> decltype(auto)
        {
            const auto& p = this->prop(spec);
            if constexpr (is_aggregate_value<std::remove_cvref_t<decltype(p)>>)
            {
                if constexpr (sizeof...(specs_t) > 0)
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
                static_assert(sizeof...(specs_t) == 0, "Cannot index into a non-aggregate value.");
                return p;
            }
        }

        template <size_t index>
        constexpr auto prop_at() const
        {
            using prop_t = std::tuple_element_t<index, subtypes>;
            return static_cast<prop_t const&>(*this);
        }

        template <typename new_t, size_t I = 0, typename... args_t>
        static constexpr auto as_const_impl(const auto& source, args_t... args)
        {
            if constexpr (I == std::tuple_size_v<subtypes>)
            {
                return new_t{ args... };
            }
            else
            {
                using new_sub_type = std::remove_cvref_t<std::tuple_element_t<I, typename new_t::subtypes>>;
                if constexpr (new_sub_type::is_constant)
                {
                    return as_const_impl<new_t, I + 1>(source, args..., const_init{});
                }
                else
                {
                    return as_const_impl<new_t, I + 1>(source, args..., source->template prop_at<I>());
                }
            }
        }

        template <typename spec_t>
        constexpr auto as_const(spec_t, auto new_const_value) const
        {
            using new_t = replace_with_const<spec_t{}, new_const_value>;
            return as_const_impl<new_t>(this);
        }

        template <typename spec_t>
        constexpr auto set(spec_t spec, auto new_value) const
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

    template <typename... property_types_t>
    static constexpr auto make_impl(property_types_t... values)
    {
        return instance<property_types_t...>{ values... };
    }

    template <typename... values_t>
    static constexpr auto make(values_t... values)
    {
        return make_impl<decltype(property_specs_t::make(values))...>(fwd(values)...);
    }

    template <typename value_t>
    static constexpr auto make(value_t&& value)
    {
        using decated_t = std::remove_cvref_t<value_t>;
        using subtypes  = decated_t::subtypes;

        return [&]<size_t... index>(std::index_sequence<index...>)
        {
            return make(value.template prop_at<index>()...);
        }(std::make_index_sequence<std::tuple_size_v<subtypes>>{});
    }
};

constexpr auto make_properties(is_tag_spec auto... specs)
{
    return properties_spec<no_mixin, property<specs>...>{};
}

constexpr auto make_properties(is_mixin_option auto mixin, is_tag_spec auto... specs)
{
    return properties_spec<mixin, property<specs>...>{};
}

template <auto... Values>
using properties = decltype(make_properties(Values...));

template <typename Base>
struct mixin : Base
{
};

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