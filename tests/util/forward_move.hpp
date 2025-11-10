#pragma once

#include <type_traits>

namespace phs
{
// @TODO: Verify correctness of these!

template <class type_t>
[[nodiscard]] constexpr auto fwd_as(std::remove_reference_t<type_t>& x) noexcept -> type_t&&
{
    return static_cast<type_t&&>(x);
}

template <class in_type_t>
[[nodiscard]] constexpr auto move_as(in_type_t&& x) noexcept -> std::remove_reference_t<in_type_t>&&
{
    using type_t = std::remove_reference_t<in_type_t>;
    return static_cast<type_t&&>(x);
}

inline constexpr auto fwd = [](auto&& x) noexcept -> decltype(auto)
{
    return static_cast<decltype(x)&&>(x);
};

inline constexpr auto move = [](auto&& x) noexcept -> decltype(auto)
{
    using type_t = std::remove_reference_t<decltype(x)>;
    return static_cast<type_t&&>(x);
};

} // namespace phs