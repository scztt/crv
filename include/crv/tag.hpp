#pragma once

#include <crv/type_tools.hpp>

#include <type_traits>

namespace crv
{

template <typename... tags_t>
struct tag;

template <typename T>
struct is_tag_impl : std::false_type
{
};

template <typename... tags_t>
struct is_tag_impl<tag<tags_t...>> : std::true_type
{
};

template <typename T>
concept is_tag = is_tag_impl<std::remove_cvref_t<T>>::value;

template <typename... tags_t>
struct tag
{
    template <typename rhs_t>
    constexpr auto operator==(rhs_t const&) const
    {
        return static_cast<bool>(std::is_same_v<tag, rhs_t>);
    }

    template <typename rhs_t>
    constexpr auto can_assign_from(rhs_t const&) const
    {
        return std::is_same_v<tag, rhs_t> || std::is_same_v<tag<>, rhs_t>;
        ;
    }

    struct mixin : private tags_t...
    {
    };
};

template <is_tag lhs_t, is_tag rhs_t>
struct join_tags_impl;

template <typename... lhs_t, typename... rhs_t>
struct join_tags_impl<tag<lhs_t...>, tag<rhs_t...>>
{
    using type = tag<lhs_t..., rhs_t...>;
};

template <is_tag lhs_t, is_tag rhs_t>
using join_tags_t = typename join_tags_impl<lhs_t, rhs_t>::type;

constexpr auto join_tags(auto lhs, auto rhs)
{
    return join_tags_t<std::remove_cvref_t<decltype(lhs)>, std::remove_cvref_t<decltype(rhs)>>{};
}

template <typename... tags_t>
tag(tags_t...) -> tag<tags_t...>;

template <typename... tags_t>
tag(type_code<tags_t>...) -> tag<tags_t...>;

template <typename... tags_t>
constexpr auto tag_v = tag<tags_t...>{};

using no_tag            = tag<>;
constexpr auto no_tag_v = no_tag{};

} // namespace crv