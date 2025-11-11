#pragma once

#include <basic_types.hpp>
#include <simd/vector.hpp>

#include <cassert>
#include <initializer_list>
#include <type_traits>
#include <utility>

// Platform-specific SIMD intrinsics
#ifdef __ARM_NEON
#include <arm_neon.h>
#elif defined(__x86_64__)
#include <immintrin.h>
#endif

namespace phs::simd
{

namespace detail
{

// ==============================================================================
//                           BASIC VECTOR OPERATIONS
// ==============================================================================

template <typename T, size_t size>
auto make_vector(std::initializer_list<T> values)
{
    assert(size == values.size() && "Initializer list size must match vector size");
    return [&]<size_t... Is>(std::index_sequence<Is...>)
    {
        return vector<T, size>{ (*(values.begin() + Is))... };
    }(std::make_index_sequence<size>{});
};

template <typename T, size_t size>
constexpr auto steps_v = []<auto... Is>(std::integer_sequence<size_t, Is...>)
{
    return vector<T, size>{ (static_cast<T>(Is))... };
}(std::make_integer_sequence<size_t, size>{});

// ==============================================================================
//                           BROADCAST OPERATIONS
// ==============================================================================

// Optimized broadcast functions
template <size_t size, typename T>
    requires(std::is_arithmetic_v<std::remove_cvref_t<T>>)
constexpr inline auto vector_filled(T value) -> vector<T, size>
{
    using DecayedT = std::remove_cvref_t<T>;
#ifdef __ARM_NEON
    if constexpr (std::is_same_v<DecayedT, float>)
    {
        if constexpr (size == 4)
        {
            return vdupq_n_f32(value);
        }
        else if constexpr (size == 8)
        {
            auto low  = vdupq_n_f32(value);
            auto high = vdupq_n_f32(value);
            vector<float, 8> result;
            for (int i = 0; i < 4; ++i)
            {
                result[i]     = low[i];
                result[i + 4] = high[i];
            }
            return result;
        }
    }
#elif defined(__x86_64__)
    if constexpr (std::is_same_v<DecayedT, float>)
    {
        if constexpr (size == 4)
        {
            return _mm_set1_ps(value);
        }
        else if constexpr (size == 8)
        {
            return _mm256_set1_ps(value);
        }
    }
#endif
    // Fallback for other types/sizes
    using result_t = vector<DecayedT, size>;
    return [&]<std::size_t... I>(auto value, std::index_sequence<I...>)
    {
        return result_t{ ((void)I, value)... };
    }(value, std::make_index_sequence<size>{});
}

// Simple concatenation - let the compiler optimize this
template <size_t size, size_t smaller_size, typename T>
inline auto vector_filled(vector<T, smaller_size> value) -> vector<T, size>
{
    static_assert(size >= smaller_size, "Target size must be >= source size");

    if constexpr (size == smaller_size)
    {
        return value;
    }
    else if constexpr (size == smaller_size * 2)
    {
        vector<T, size> result;
        for (size_t i = 0; i < smaller_size; ++i)
        {
            result[i] = value[i];
        }
        for (size_t i = 0; i < smaller_size; ++i)
        {
            result[i + smaller_size] = value[i];
        }
        return result;
    }
    else
    {
        vector<T, size> result;
        for (size_t i = 0; i < size; ++i)
        {
            result[i] = value[i % smaller_size];
        }
        return result;
    }
};

// ==============================================================================
//                           TRANSPOSE OPERATIONS
// ==============================================================================

template <typename T, size_t rows, size_t cols, axis input_axis>
inline auto transpose_vector(const vector<T, rows * cols>& input) -> vector<T, rows * cols>
{
    vector<T, rows * cols> result;

    if constexpr (input_axis == axis::row) // column-major
    {
        for (size_t i = 0; i < rows * cols; ++i)
        {
            auto row          = i % rows;
            auto col          = i / rows;
            auto new_index    = row * cols + col;
            result[new_index] = input[i];
        }
    }
    else // row-major
    {
        for (size_t i = 0; i < rows * cols; ++i)
        {
            auto row          = i / cols;
            auto col          = i % cols;
            auto new_index    = col * rows + row;
            result[new_index] = input[i];
        }
    }

    return result;
}

// ==============================================================================
//                           GATHER LOAD OPERATIONS
// ==============================================================================

template <size_t size, typename T, typename OffsetT>
auto gather_load(const T* base_ptr, const vector<OffsetT, size>& offsets)
{
    vector<T, size> result;

    __builtin_prefetch(base_ptr);

    const T* __restrict__ ptr      = base_ptr;
    const size_t* __restrict__ idx = reinterpret_cast<const size_t*>(&offsets);

    for (size_t i = 0; i < size; ++i)
    {
        result[i] = ptr[idx[i]];
    }

    return result;
}

// ==============================================================================
//                           FOR_EACH OPERATIONS
// ==============================================================================

template <size_t size, typename T, typename Func>
auto for_each(const vector<T, size>& input, Func function)
{
    return [&]<size_t... Is>(std::index_sequence<Is...>)
    {
        return vector<T, size>{ function(input[Is])... };
    }(std::make_index_sequence<size>());
}

// Divide a vector into chunks and add them as vectors
// e.g. vector<T, 8> with chunk_size=2 -> vector<T, 2> (sum of 4 chunks)
template <size_t chunk_size, typename T, size_t size>
    requires(size % chunk_size == 0)
constexpr inline auto chunk_sum(const vector<T, size>& vec) -> vector<T, chunk_size>
{
    constexpr size_t num_chunks = size / chunk_size;
    vector<T, chunk_size> result{};

    // Add each chunk to the result
    for (size_t chunk = 0; chunk < num_chunks; ++chunk)
    {
        // Reinterpret cast to get chunk as a vector
        const auto& chunk_vec = reinterpret_cast<const vector<T, chunk_size>&>(reinterpret_cast<const T*>(&vec)[chunk * chunk_size]);

        // Add this chunk to result
        for (size_t i = 0; i < chunk_size; ++i)
        {
            result[i] += chunk_vec[i];
        }
    }

    return result;
}

// Reduce a vector by summing consecutive pairs into a smaller vector
// e.g. {1, 2, 3, 4} -> {1+2, 3+4} (size 4 -> size 2 with reduction_factor=2)
template <size_t reduction_factor, typename T, size_t size>
    requires(size % reduction_factor == 0)
constexpr inline auto chunk_reduce(const vector<T, size>& vec) -> vector<T, size / reduction_factor>
{
    constexpr size_t result_size = size / reduction_factor;
    vector<T, result_size> result{};

    for (size_t i = 0; i < result_size; ++i)
    {
        T sum = T{ 0 };
        for (size_t j = 0; j < reduction_factor; ++j)
        {
            sum += vec[i * reduction_factor + j];
        }
        result[i] = sum;
    }

    return result;
}

// ==============================================================================
//                           UTILITY FUNCTIONS
// ==============================================================================

template <typename new_value_t, size_t size, typename T>
constexpr auto cast(const vector<T, size>& vec) -> vector<new_value_t, size>
{
    if constexpr (std::is_same_v<new_value_t, T>)
    {
        return vec;
    }
    else
    {
        return __builtin_convertvector(vec, vector<new_value_t, size>);
    }
}

template <typename type_t, size_t size>
auto maybe_broadcast(auto value)
{
    if constexpr (requires { value[0]; })
    {
        using vector_value_t = std::remove_cvref_t<decltype(value[0])>;
        if constexpr (std::is_same_v<vector_value_t, type_t>)
        {
            return value;
        }
        else
        {
            vector<type_t, size> result;
            for (size_t i = 0; i < size; ++i)
            {
                result[i] = static_cast<type_t>(value[i]);
            }
            return result;
        }
    }
    else
    {
        return vector_filled<size>(static_cast<type_t>(value));
    }
}

} // namespace detail

// ==============================================================================
//                           PUBLIC API
// ==============================================================================

template <typename T, size_t size>
constexpr auto steps_v = detail::steps_v<T, size>;

using detail::make_vector;

using detail::cast;
using detail::chunk_reduce;
using detail::chunk_sum;
using detail::for_each;
using detail::gather_load;
using detail::maybe_broadcast;
using detail::transpose_vector;
using detail::vector_filled;

} // namespace phs::simd