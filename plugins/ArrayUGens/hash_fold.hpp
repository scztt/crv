#pragma once

#include <cstdint>
#include <type_traits>

// -----------------------
// tiny consteval hash
// -----------------------
consteval std::uint64_t mix64(std::uint64_t x)
{
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}
consteval std::uint64_t hash_fold(std::uint64_t seed) { return mix64(seed); }

template <class... Xs>
consteval std::uint64_t hash_fold(std::uint64_t seed, std::uint64_t x0, Xs... xs)
{
    return hash_fold(mix64(seed ^ x0), xs...);
}
