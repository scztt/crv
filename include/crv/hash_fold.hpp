#pragma once

#include <crv/basic_types.hpp>

namespace crv
{

constexpr auto mix64(u64 x) -> u64
{
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}
constexpr auto hash_fold(u64 seed) -> u64
{
    return mix64(seed);
}

template <class... Xs>
constexpr auto hash_fold(u64 seed, u64 x0, Xs... xs) -> u64
{
    return hash_fold(mix64(seed ^ x0), xs...);
}

} // namespace crv