#pragma once

#include <basic_types.hpp>

namespace phs
{

template <auto Id>
struct counter
{
    using tag = counter;
    struct generator
    {
        friend consteval auto is_defined(tag)
        {
            return true;
        }
    };
    friend consteval auto is_defined(tag);
    template <typename Tag = tag, auto = is_defined(Tag{})>
    static consteval auto exists(auto)
    {
        return true;
    }
    static consteval auto exists(...)
    {
        return generator(), false;
    }
};

template <typename T, auto Id = int{}>
consteval auto unique_id() -> u64
{
    if constexpr (counter<Id>::exists(Id))
    {
        return unique_id<T, Id + 1>();
    }
    else
    {
        return Id;
    }
}

using uid = decltype(unique_id<void>());

} // namespace phs