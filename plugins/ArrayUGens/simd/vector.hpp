#pragma once

#include <cstddef>
#include <type_traits>

// ==============================================================================
//                           BASIC SIMD VECTOR TYPE
// ==============================================================================

namespace phs::simd
{

// GCC vector extension for SIMD operations
template <typename T, size_t size>
using vector = T __attribute__((__vector_size__(sizeof(T) * size)));

template <typename T>
struct vector_size_impl
{
    using real_t                 = std::remove_cvref_t<decltype(unwrap_value(std::declval<std::remove_cvref_t<T>>()))>;
    using value_t                = std::remove_cvref_t<decltype(std::remove_cvref_t<real_t>()[0])>;
    static constexpr size_t size = sizeof(real_t) / sizeof(std::remove_cvref_t<decltype(unwrap_value(std::declval<std::remove_cvref_t<T>>())[0])>);
};

template <typename T>
constexpr auto vector_size_v = vector_size_impl<T>::size;

} // namespace phs::simd
