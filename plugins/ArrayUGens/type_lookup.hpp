#pragma once

#include <type_traits>

template <auto Key>
struct reader
{
    constexpr auto friend get(reader<Key>);
};

template <auto Key, typename Value>
struct writer
{
    // static constexpr auto Key = unique_id<Writer>();
    constexpr auto friend get(reader<Key>) { return std::type_identity<Value>{}; }
};
