// SUBTLE: no #pragma once because this should just forward to other headers

///////////////////////////////////////////////////////
// SIMD ALL-IN-ONE HEADER
///////////////////////////////////////////////////////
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

#include <crv/simd/block.hpp>
#include <crv/simd/block_functions.hpp>
#include <crv/simd/block_operators.hpp>
#include <crv/simd/vector.hpp>
#include <crv/simd/vector_functions.hpp>