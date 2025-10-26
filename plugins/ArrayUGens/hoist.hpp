#pragma once

#include <compile_time_values.hpp>
#include <util/iterate.hpp>
#include <utility.hpp>

#include <utility>

namespace hoist
{

namespace detail
{

#if __has_builtin(__builtin_unreachable)
#define HOIST_UNREACHABLE() __builtin_unreachable()
#else
#define HOIST_UNREACHABLE() ((void)0) /* or std::abort() */
#endif

struct no_hoist
{
};

// Base: empty set of Vs -> unreachable (no match).
template <template <auto> typename F, class V, class... Args>
constexpr auto hoist_base_noswitch(V /*value*/, Args&&... /*args*/)
{
    HOIST_UNREACHABLE();
    if constexpr (!std::is_void_v<decltype(F<0>{}(std::declval<Args>()...))>)
    {
        using R = decltype(F<0>{}(std::declval<Args>()...));
        return R{}; // never executed
    }
}

// Step: check head, else recurse on tail.
template <template <auto> typename F, auto Head, auto... Tail, class V, class... Args>
constexpr auto hoist_base_noswitch(V value, Args&&... args)
{
    if (value == Head)
    {
        if constexpr (std::is_void_v<decltype(F<Head>{}(std::forward<Args>(args)...))>)
        {
            F<Head>{}(std::forward<Args>(args)...);
        }
        else
        {
            return F<Head>{}(std::forward<Args>(args)...);
        }
    }
    else
    {
        if constexpr (sizeof...(Tail) == 0)
        {
            HOIST_UNREACHABLE();
            if constexpr (!std::is_void_v<decltype(F<Head>{}(std::declval<Args>()...))>)
            {
                using R = decltype(F<Head>{}(std::declval<Args>()...));
                return R{}; // never executed
            }
        }
        else
        {
            return hoist_base_noswitch<F, Tail...>(value, std::forward<Args>(args)...);
        }
    }
}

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
    constexpr auto operator()(auto function, auto properties, auto)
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

constexpr auto hoist_one_range(auto function, auto properties, auto range)
{
    auto offset     = properties[range.start_spec].get();
    auto size_value = properties[range.size_spec];
    auto ranges     = range.partitions_needed(size_value.get());

    iterated_call<std::tuple_size_v<decltype(ranges)>>(
        [&](auto i)
        {
            auto [size, count] = std::get<i>(ranges);
            for (int j = 0; j < count; ++j)
            {
                static_assert(is_constant_value<decltype(size)>);
                auto new_properties = properties.set(range.start_spec, offset).as_const(range.size_spec, size);
                function(new_properties);
                offset += size;
            }
        });
}

constexpr auto is_power_of_two(size_t n)
{
    return n && ((n & (n - 1)) == 0);
}

} // namespace detail

template <auto Spec, decltype(Spec)::storage... Values>
struct values
{
    static constexpr auto spec = Spec;
    using storage              = decltype(Spec)::storage;

    template <template <auto> typename F>
    static constexpr auto hoist(const storage value, auto... values)
    {
        if constexpr (std::is_integral_v<decltype(Values...[0])>)
        {
            return detail::hoist_base<F, Values...>(value, std::forward<decltype(values)>(values)...);
        }
        else
        {
            return detail::hoist_base_noswitch<F, Values...>(value, std::forward<decltype(values)>(values)...);
        }
    }

    static constexpr bool includes(const storage value)
    {
        return ((Values == value) || ...);
    }
};

template <auto start_spec_v, auto size_spec_v, i32 max_size = 8>
struct range
{
    static constexpr auto size_spec  = size_spec_v;
    static constexpr auto start_spec = start_spec_v;
    using value_t                    = decltype(start_spec)::storage;

    static_assert(std::is_integral_v<value_t>);
    static_assert(std::is_same_v<value_t, typename decltype(size_spec)::storage>);
    static_assert(detail::is_power_of_two(max_size), "max_size must be a power of two.");

    range(auto...)
    {
    }

    template <is_constant_value size_t, typename count_t>
    struct partition
    {
        size_t size;
        count_t count;
    };

    template <auto partition_size = max_size>
        requires(detail::is_power_of_two(partition_size) && (partition_size <= max_size))
    static constexpr auto partitions_needed(auto size)
    {
        if constexpr (partition_size == 1)
        {
            return std::tuple{ partition{ cv<1>, size } };
        }
        else
        {
            auto count_for_size = size / partition_size;
            auto remainder      = size - (count_for_size * partition_size);
            auto p              = partition{ cv<partition_size>, count_for_size };
            return std::tuple_cat(std::tuple{ p }, partitions_needed<partition_size / 2>(remainder));
        }
    }
};

template <typename start_spec_t, typename size_spec_t, typename max_size_t>
range(start_spec_t, size_spec_t, max_size_t) -> range<start_spec_t{}, size_spec_t{}, max_size_t::const_value>;

template <typename start_spec_t, typename size_spec_t>
range(start_spec_t, size_spec_t) -> range<start_spec_t{}, size_spec_t{}>;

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

constexpr auto hoisted_range(auto const& function, auto const& range, auto const&... ranges)
{
    if constexpr (sizeof...(ranges) == 0)
    {
        return [=](auto properties)
        {
            return detail::hoist_one_range(function, properties, range);
        };
    }
    else
    {
        return [=](auto properties)
        {
            detail::hoist_one_range(
                [&](auto new_properties)
                {
                    return hoisted_range(function, ranges...)(new_properties);
                },
                properties,
                range);
        };
    }
}

} // namespace hoist