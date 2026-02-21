#pragma once

#include <crv/simd/all.hpp>

template <typename T>
concept is_arithmetic = std::is_arithmetic_v<std::remove_cvref_t<T>>;

template <typename T>
concept supports_add_sub = is_arithmetic<T> || std::is_pointer_v<T>;
