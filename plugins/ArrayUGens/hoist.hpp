#pragma once

#include <utility>

namespace hoist
{

namespace detail
{

struct no_hoist
{
};

template <template <auto> typename F, auto V1, auto V2, auto V3, auto V4, auto V5, auto V6, auto V7>
constexpr auto hoist_base(decltype(V1) value, auto... values)
{
    switch (value)
    {
    case V1:
        return F<V1>(std::forward<decltype(values)>(values)...);
    case V2:
        return F<V2>(std::forward<decltype(values)>(values)...);
    case V3:
        return F<V3>(std::forward<decltype(values)>(values)...);
    case V4:
        return F<V4>(std::forward<decltype(values)>(values)...);
    case V5:
        return F<V5>(std::forward<decltype(values)>(values)...);
    case V6:
        return F<V6>(std::forward<decltype(values)>(values)...);
    case V7:
        return F<V7>(std::forward<decltype(values)>(values)...);
    default:
        return F<no_hoist{}>(std::forward<decltype(values)>(values)...);
    }
}

template <template <auto> typename F, auto V1, auto V2, auto V3, auto V4, auto V5, auto V6, auto V7, auto V8>
constexpr auto hoist_base(decltype(V1) value, auto... values)
{
    switch (value)
    {
    case V1:
        return F<V1>{}(std::forward<decltype(values)>(values)...);
    case V2:
        return F<V2>{}(std::forward<decltype(values)>(values)...);
    case V3:
        return F<V3>{}(std::forward<decltype(values)>(values)...);
    case V4:
        return F<V4>{}(std::forward<decltype(values)>(values)...);
    case V5:
        return F<V5>{}(std::forward<decltype(values)>(values)...);
    case V6:
        return F<V6>{}(std::forward<decltype(values)>(values)...);
    case V7:
        return F<V7>{}(std::forward<decltype(values)>(values)...);
    case V8:
        return F<V8>{}(std::forward<decltype(values)>(values)...);
    default:
        return F<no_hoist{}>{}(std::forward<decltype(values)>(values)...);
    }
}

template <template <auto> typename F, auto V1, auto V2, auto V3, auto V4, auto V5, auto V6>
constexpr auto hoist_base(decltype(V1) value, auto... values)
{
    switch (value)
    {
    case V1:
        return F<V1>{}(std::forward<decltype(values)>(values)...);
    case V2:
        return F<V2>{}(std::forward<decltype(values)>(values)...);
    case V3:
        return F<V3>{}(std::forward<decltype(values)>(values)...);
    case V4:
        return F<V4>{}(std::forward<decltype(values)>(values)...);
    case V5:
        return F<V5>{}(std::forward<decltype(values)>(values)...);
    case V6:
        return F<V6>{}(std::forward<decltype(values)>(values)...);
    default:
        return F<no_hoist{}>{}(std::forward<decltype(values)>(values)...);
    }
}

template <template <auto> typename F, auto V1, auto V2, auto V3, auto V4, auto V5>
constexpr auto hoist_base(decltype(V1) value, auto... values)
{
    switch (value)
    {
    case V1:
        return F<V1>{}(std::forward<decltype(values)>(values)...);
    case V2:
        return F<V2>{}(std::forward<decltype(values)>(values)...);
    case V3:
        return F<V3>{}(std::forward<decltype(values)>(values)...);
    case V4:
        return F<V4>{}(std::forward<decltype(values)>(values)...);
    case V5:
        return F<V5>{}(std::forward<decltype(values)>(values)...);
    default:
        return F<no_hoist{}>{}(std::forward<decltype(values)>(values)...);
    }
}

template <template <auto> typename F, auto V1, auto V2, auto V3, auto V4>
constexpr auto hoist_base(decltype(V1) value, auto... values)
{
    switch (value)
    {
    case V1:
        return F<V1>{}(std::forward<decltype(values)>(values)...);
    case V2:
        return F<V2>{}(std::forward<decltype(values)>(values)...);
    case V3:
        return F<V3>{}(std::forward<decltype(values)>(values)...);
    case V4:
        return F<V4>{}(std::forward<decltype(values)>(values)...);
    default:
        return F<no_hoist{}>{}(std::forward<decltype(values)>(values)...);
    }
}

template <template <auto> typename F, auto V1, auto V2, auto V3>
constexpr auto hoist_base(decltype(V1) value, auto... values)
{
    switch (value)
    {
    case V1:
        return F<V1>{}(std::forward<decltype(values)>(values)...);
    case V2:
        return F<V2>{}(std::forward<decltype(values)>(values)...);
    case V3:
        return F<V3>{}(std::forward<decltype(values)>(values)...);
    default:
        return F<no_hoist{}>{}(std::forward<decltype(values)>(values)...);
    }
}

template <template <auto> typename F, auto V1, auto V2>
constexpr auto hoist_base(decltype(V1) value, auto... values)
{
    switch (value)
    {
    case V1:
        return F<V1>{}(std::forward<decltype(values)>(values)...);
    case V2:
        return F<V2>{}(std::forward<decltype(values)>(values)...);
    default:
        return F<no_hoist{}>{}(std::forward<decltype(values)>(values)...);
    }
}

template <template <auto> typename F, auto V1>
constexpr auto hoist_base(decltype(V1) value, auto... values)
{
    switch (value)
    {
    case V1:
        return F<V1>{}(std::forward<decltype(values)>(values)...);
    default:
        return F<no_hoist{}>{}(std::forward<decltype(values)>(values)...);
    }
}

template <auto Value>
struct as_const
{
    constexpr auto operator()(auto function, auto properties, auto spec)
    {
        return function(properties.as_const(spec, cv<Value>));
    }
};

template <>
struct as_const<no_hoist{}>
{
    constexpr auto operator()(auto function, auto properties, auto spec)
    {
        return function(properties);
    }
};

constexpr auto hoist_one_impl(auto function, auto properties, auto replacement)
{
    if constexpr (is_constant_value<decltype(properties[replacement.spec])>)
    {
        return function(properties);
    }
    else
    {
        auto&& value = properties[replacement.spec].get();
        return replacement.template hoist<as_const>(std::forward<decltype(value)>(value), function, properties, replacement.spec);
    }
};

} // namespace detail

template <auto Spec, decltype(Spec)::storage... Values>
struct values
{
    static constexpr auto spec = Spec;
    using storage              = decltype(Spec)::storage;

    template <template <auto> typename F>
    static constexpr auto hoist(const storage value, auto... values)
    {
        return detail::hoist_base<F, Values...>(value, std::forward<decltype(values)>(values)...);
    }

    static constexpr bool includes(const storage value)
    {
        return ((Values == value) || ...);
    }
};

constexpr auto hoisted(auto function, auto replacement, auto... replacements)
{
    if constexpr (sizeof...(replacements) == 0)
    {
        return [=](auto properties)
        {
            return detail::hoist_one_impl(function, properties, replacement);
        };
    }
    else
    {
        return [=](auto properties)
        {
            return hoisted(
                [=](auto new_properties)
                {
                    return detail::hoist_one_impl(function, new_properties, replacement);
                },
                replacements...)(properties);
        };
    }
}

} // namespace hoist