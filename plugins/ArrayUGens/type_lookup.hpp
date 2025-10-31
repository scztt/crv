#pragma once

#include <type_traits>

namespace phs
{

template <auto Key>
struct reader
{
    constexpr auto friend get(reader<Key>);
};

template <auto key, typename value_t>
struct writer
{
    constexpr auto friend get(reader<key>)
    {
        return std::type_identity<value_t>{};
    }
};

} // namespace phs