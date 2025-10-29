#pragma once

#include <tuple>

template <auto... Fields>
struct FieldList
{
    constexpr static auto ptrs{ std::make_tuple(Fields...) };
    using types = std::tuple<decltype(get_member_type(Fields))...>;
};

// Basic FOR_EACH with commas
#define PARENS ()
#define EXPAND(...) EXPAND4(EXPAND4(EXPAND4(EXPAND4(__VA_ARGS__))))
#define EXPAND4(...) EXPAND3(EXPAND3(EXPAND3(EXPAND3(__VA_ARGS__))))
#define EXPAND3(...) EXPAND2(EXPAND2(EXPAND2(EXPAND2(__VA_ARGS__))))
#define EXPAND2(...) EXPAND1(EXPAND1(EXPAND1(EXPAND1(__VA_ARGS__))))
#define EXPAND1(...) __VA_ARGS__

#define FOR_EACH(macro, ...) __VA_OPT__(EXPAND(FOR_EACH_HELPER(macro, __VA_ARGS__)))
#define FOR_EACH_HELPER(macro, a1, ...) macro(a1) __VA_OPT__(, ) __VA_OPT__(FOR_EACH_AGAIN PARENS(macro, __VA_ARGS__))
#define FOR_EACH_AGAIN() FOR_EACH_HELPER

#define FIELD_REF(field_name) &this_t::field_name

#define DEFINE_FIELDS(...)                                                                                                                                                                                                                                                                                 \
    struct _self_macro_self_type_tag;                                                                                                                                                                                                                                                                      \
    auto _self_macro_self_type_tag() -> ::self_macro::store_with_type<struct _self_macro_self_type_tag, typename ::self_macro::detail::remove_pointer<decltype(this)>::type, void>;                                                                                                                        \
    using this_t      = ::self_macro::retrieve<struct _self_macro_self_type_tag>;                                                                                                                                                                                                                          \
    using field_list  = FieldList<FOR_EACH(FIELD_REF, __VA_ARGS__)>;                                                                                                                                                                                                                                       \
    using field_types = typename field_list::types;                                                                                                                                                                                                                                                        \
    constexpr static auto field_ptrs()                                                                                                                                                                                                                                                                     \
    {                                                                                                                                                                                                                                                                                                      \
        return field_list::ptrs;                                                                                                                                                                                                                                                                           \
    }

// clang-format off
#define THIRD_PARTY_INCLUDES_BEGIN                                                                                                                                                                                                                                                                         \
    _Pragma("GCC diagnostic push") \
    _Pragma("GCC diagnostic ignored \"-Wunused-parameter\"") \
    _Pragma("GCC diagnostic ignored \"-Wunused-variable\"") \
    _Pragma("GCC diagnostic ignored \"-Wunused-function\"") \
    _Pragma("GCC diagnostic ignored \"-Wsign-compare\"") \
    _Pragma("GCC diagnostic ignored \"-Wsign-conversion\"") \
    _Pragma("GCC diagnostic ignored \"-Wconversion\"") \
    _Pragma("GCC diagnostic ignored \"-Wdeprecated-declarations\"") \
    _Pragma("GCC diagnostic ignored \"-Wshadow\"") \
    _Pragma("GCC diagnostic ignored \"-Wold-style-cast\"") \
    _Pragma("GCC diagnostic ignored \"-Wundef\"") \
    _Pragma("GCC diagnostic ignored \"-Wswitch-default\"") \
    _Pragma("GCC diagnostic ignored \"-Wformat-nonliteral\"") \
    _Pragma("clang diagnostic push") \
    _Pragma("clang diagnostic ignored \"-Wunused-parameter\"") \
    _Pragma("clang diagnostic ignored \"-Wunused-variable\"") \
    _Pragma("clang diagnostic ignored \"-Wconversion\"") \
    _Pragma("clang diagnostic ignored \"-Wsign-conversion\"") \
    _Pragma("clang diagnostic ignored \"-Wdeprecated-declarations\"") \
    _Pragma("clang diagnostic ignored \"-Wshadow\"") \
    _Pragma("clang diagnostic ignored \"-Wundef\"") \
    _Pragma("clang diagnostic ignored \"-Wswitch-default\"") \
    _Pragma("clang diagnostic ignored \"-Wformat-nonliteral\"") \
    _Pragma("clang diagnostic ignored \"-Wnan-infinity-disabled\"")

#define THIRD_PARTY_INCLUDES_END \
    _Pragma("GCC diagnostic pop") \
    _Pragma("clang diagnostic pop")

// clang-format on
