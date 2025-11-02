#pragma once

#include <compile_time_values_impl.hpp>

template <typename type>
concept is_zero = requires {
    { unwrap_value(type{}) } -> std::convertible_to<decltype(0)>;
} && (unwrap_value(type{}) == 0);

#define DEFINE_BINOP(op_symbol)                                                                                                                                                                                                                                                                            \
    template <typename lhs_t, typename rhs_t>                                                                                                                                                                                                                                                              \
        requires(is_crv_any<lhs_t> || is_crv_any<rhs_t>) && requires(lhs_t&& lhs, rhs_t&& rhs) { unwrap_value(lhs) op_symbol unwrap_value(rhs); }                                                                                                                                                          \
    constexpr auto operator op_symbol(lhs_t&& lhs, rhs_t&& rhs)                                                                                                                                                                                                                                            \
    {                                                                                                                                                                                                                                                                                                      \
        return apply_values<[](auto&& a, auto&& b)                                                                                                                                                                                                                                                         \
                            {                                                                                                                                                                                                                                                                              \
                                return a op_symbol b;                                                                                                                                                                                                                                                      \
                            }>(std::forward<lhs_t>(lhs), std::forward<rhs_t>(rhs));                                                                                                                                                                                                                        \
    }

namespace phs
{

namespace detail
{

DEFINE_BINOP(+);
DEFINE_BINOP(-);
DEFINE_BINOP(*);
DEFINE_BINOP(/);
DEFINE_BINOP(%);
DEFINE_BINOP(==);
DEFINE_BINOP(<);
DEFINE_BINOP(<=);
DEFINE_BINOP(>);
DEFINE_BINOP(>=);
DEFINE_BINOP(<=>);

} // namespace detail

using detail::operator+;
using detail::operator-;
using detail::operator*;
using detail::operator/;
using detail::operator%;
using detail::operator==;
using detail::operator<;
using detail::operator<=;
using detail::operator>;
using detail::operator>=;
using detail::operator<=>;

} // namespace phs
