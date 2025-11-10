#pragma once

#include "mixin.hpp"

namespace phs
{

template <typename derived_t>
struct row_getter : base_mixin<derived_t>
{
constexpr auto rows() const -> decltype(auto)
    {
        return this->derived().get();
    }
};

template <typename derived_t>
struct col_getter : base_mixin<derived_t>
{
constexpr auto cols() const -> decltype(auto)
    {
        return this->derived().get();
    }
};

template <typename derived_t>
struct row_offset_getter : base_mixin<derived_t>
{
constexpr auto row_offset() const -> decltype(auto)
    {
        return this->derived().get();
    }
};

template <typename derived_t>
struct col_offset_getter : base_mixin<derived_t>
{
constexpr auto col_offset() const -> decltype(auto)
    {
        return this->derived().get();
    }
};

} // namespace phs