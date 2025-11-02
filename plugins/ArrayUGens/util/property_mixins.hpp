#pragma once

#include <utility>

namespace phs
{

template <typename base_t>
struct row_getter : base_t
{
    [[nodiscard]] constexpr auto rows() const -> decltype(auto)
    {
        return this->get();
    }
};

template <typename base_t>
struct col_getter : base_t
{
    [[nodiscard]] constexpr auto cols() const -> decltype(auto)
    {
        return this->get();
    }
};

template <typename base_t>
struct row_offset_getter : base_t
{
    [[nodiscard]] constexpr auto row_offset() const -> decltype(auto)
    {
        return this->get();
    }
};

template <typename base_t>
struct col_offset_getter : base_t
{
    [[nodiscard]] constexpr auto col_offset() const -> decltype(auto)
    {
        return this->get();
    }
};

} // namespace phs