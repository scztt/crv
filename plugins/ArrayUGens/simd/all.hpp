// SUBTLE: no #pragma once because this should just forward to other headers

// ==============================================================================
//                           SIMD ALL-IN-ONE HEADER
// ==============================================================================
//
// This header includes all SIMD functionality in the correct order:
// 1. Basic vector type
// 2. Vector operations
// 3. Block class
// 4. Block operations
// 5. Block operators
//
// Use this header whenever you need SIMD functionality.
//

#include <simd/block.hpp>
#include <simd/block_functions.hpp>
#include <simd/block_operators.hpp>
#include <simd/vector.hpp>
#include <simd/vector_functions.hpp>