#pragma once

#include <basic_types.hpp>

// -----------------------
// tiny consteval hash
// -----------------------
constexpr u64 mix64(u64 x)
{
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}
constexpr u64 hash_fold(u64 seed)
{
    return mix64(seed);
}

template <class... Xs>
constexpr u64 hash_fold(u64 seed, u64 x0, Xs... xs)
{
    return hash_fold(mix64(seed ^ x0), xs...);
}
