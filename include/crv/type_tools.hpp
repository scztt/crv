#pragma once

#include <string_view>
#include <tuple>
#include <type_traits>

namespace crv
{

namespace detail
{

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

template <typename T>
constexpr auto get_real_type_name() -> std::string_view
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

template <typename T>
struct type_code
{
    using type = std::remove_cvref_t<T>;

    template <typename Other>
    static constexpr bool is_a(Other = {})
    {
        return std::is_same_v<T, std::remove_cvref_t<Other>>;
    }
};

template <auto factory_func>
struct type_factory_impl
{
    static constexpr auto is_a_type_factory = true;

    template <typename... Args>
    constexpr auto operator()(Args&&... args) const
    {
        return factory_func(std::forward<Args>(args)...);
    }
};

template <auto factory_func>
constexpr auto type_factory_v = type_factory_impl<factory_func>{};

template <typename T>
concept is_a_type_factory = requires { T::is_a_type_factory; };

constexpr auto is_a_type_factory_v = [](auto t)
{
    return is_a_type_factory<std::remove_cvref_t<decltype(t)>>;
};

template <typename T>
constexpr auto type_code_v = type_code<T>{};

template <auto Value>
using to_type = std::remove_cvref_t<decltype(Value)>;

template <auto Boolean, typename... T>
struct static_assert_extra_info_t : std::conditional<Boolean, std::true_type, std::false_type>::type
{
};

template <auto Boolean, typename... T>
constexpr auto static_assert_extra_info = static_assert_extra_info_t<Boolean, T...>{};

constexpr auto filter_items(auto condition_func, auto first, auto... remaining)
{
    if constexpr (condition_func(first))
    {
        if constexpr (sizeof...(remaining) == 0)
        {
            return std::make_tuple(first);
        }
        else
        {
            return std::tuple_cat(std::make_tuple(first), filter_items(condition_func, remaining...));
        }
    }
    else
    {
        if constexpr (sizeof...(remaining) == 0)
        {
            return std::make_tuple();
        }
        else
        {
            return filter_items(condition_func, remaining...);
        }
    }
}

constexpr auto filter_items(auto)
{
    return std::make_tuple();
}

template <typename T>
constexpr bool is_empty_v = std::is_empty_v<std::remove_cvref_t<T>>;

template <typename T>
constexpr auto is_empty(T) -> bool
{
    return is_empty_v<T>;
};

template <auto v>
struct value_holder;

template <typename _t>
concept is_structural_type = requires { typename value_holder<std::declval<_t>()>; };

template <typename T>
concept not_structural_type = !is_structural_type<T>;

} // namespace detail

using detail::filter_items;
using detail::get_real_type_name;
using detail::is_empty;
using detail::is_empty_v;
using detail::is_structural_type;
using detail::not_structural_type;
using detail::static_assert_extra_info;
using detail::type_code;
using detail::type_code_v;

} // namespace crv
