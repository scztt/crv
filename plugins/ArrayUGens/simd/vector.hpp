#pragma once

#include <cstddef>

// ==============================================================================
//                           BASIC SIMD VECTOR TYPE
// ==============================================================================

namespace simd
{

// GCC vector extension for SIMD operations
template <typename T, size_t size>
using vector = T __attribute__((__vector_size__(sizeof(T) * size)));

} // namespace simd
