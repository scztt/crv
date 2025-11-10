#pragma once

namespace phs
{

struct empty_mixin
{
};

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

template <typename...>
struct no_mixin_class
{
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

template <typename Tuple>
using chain_mixins = chain_mixins_impl<Tuple>::type;

template <typename derived_t>
struct get_derived
{
    constexpr auto derived()
    {
        return static_cast<derived_t&>(*this);
    }

    constexpr auto derived() const
    {
        return static_cast<derived_t const&>(*this);
    }
};

// Base mixin that provides derived() casting - inherit from this to eliminate boilerplate
template <typename derived_t>
struct base_mixin
{
    constexpr auto derived()
    {
        return static_cast<derived_t&>(*this);
    }

    constexpr auto derived() const
    {
        return static_cast<derived_t const&>(*this);
    }
};

// Primary mixin_all for variadic template parameters
template <template <typename> typename... mixins_t>
struct mixin_all
{
    template <typename derived_t>
    struct mixin : mixins_t<derived_t>...
    {
    };
};

template <typename tuple_t>
struct mixin_all_tuple;

template <template <typename> typename... mixins_t>
struct mixin_all_tuple<std::tuple<mixin_option<mixins_t>...>>
{
    template <typename derived_t>
    struct mixin : mixins_t<derived_t>...
    {
    };
};

} // namespace phs