#pragma once

#include <numerics.hpp>
#include <util/is_vector.hpp>

// ==============================================================================
//                           LEGACY COMPATIBILITY LAYER
// ==============================================================================

enum class axis
{
    row,
    col
};

// ==============================================================================
//                           GRAPH INPUT TOKEN
// ==============================================================================

// Token for representing external inputs in computation graphs
template <u32 input_index>
struct input_token
{
    static constexpr auto index = input_index;
};

template <typename T>
struct is_input_token_impl : std::false_type
{
};

template <u32 input_index>
struct is_input_token_impl<input_token<input_index>> : std::true_type
{
};

template <typename T>
concept is_input_token = is_input_token_impl<T>::value;