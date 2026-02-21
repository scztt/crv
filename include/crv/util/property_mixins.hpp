#pragma once

#include <crv/mixin.hpp>

namespace crv
{

template <typename derived_t>
struct row_getter
{
    constexpr auto rows(this derived_t const& derived) -> decltype(auto)
    {
        return derived.get();
    }
};

template <typename derived_t>
struct col_getter
{
    constexpr auto cols(this derived_t const& derived) -> decltype(auto)
    {
        return derived.get();
    }
};

template <typename derived_t>
struct row_offset_getter
{
    constexpr auto row_offset(this derived_t const& derived) -> decltype(auto)
    {
        return derived.get();
    }
};

template <typename derived_t>
struct col_offset_getter
{
    constexpr auto col_offset(this derived_t const& derived) -> decltype(auto)
    {
        return derived.get();
    }
};

} // namespace crv