#pragma once

#include <numerics.hpp>
#include <type_traits>
#include <util/is_vector.hpp>

#include <tuple>

namespace phs
{

namespace detail
{

template <u32 input_index>
struct input_token
{
    static constexpr auto index = input_index;
};

template <typename T>
struct is_input_token_impl : std::false_type
{
};

template <auto input_index>
struct is_input_token_impl<input_token<input_index>> : std::true_type
{
};

struct no_state
{
};

template <typename type>
concept is_no_state = std::is_same_v<type, no_state>;

} // namespace detail

enum class axis
{
    row,
    col
};

using detail::input_token;
using detail::is_no_state;
using detail::no_state;

constexpr no_state no_state_v;

template <typename T>
concept is_input_token = detail::is_input_token_impl<T>::value;

template <auto... Values>
struct value_tuple
{
    static constexpr auto operator[](std::size_t index)
    {
        static_assert(index < sizeof...(Values), "Index out of bounds");
        return std::get<index>(std::make_tuple(Values...));
    }
};

} // namespace phs