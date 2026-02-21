#include <crv/compile_time_values.hpp>
#include <iostream>

using namespace crv;

template <auto v>
struct value_holder
{
    static constexpr auto value = v;
};

constexpr auto func(is_cv_any auto val)
{
    return value_holder<val>{};
}

// auto test()
// {
//     constexpr auto f       = cv_func<[](auto in)
//                                      {
//                                    return in;
//                                      }>;
//     decltype(f)::type asdf = "asdf";

//     is_cv_impl<decltype(f)> asdsfsddf = 100;

//     static_assert(is_cv_impl<decltype(f)>::value);
//     return func(f);
// }

constexpr auto lookup(type_code<int> foo)
{
    return 42;
}

constexpr auto lookup(type_code<float> foo)
{
    return 43;
}

static_assert(lookup(type_code<int>{}) == 42);
static_assert(lookup(type_code<float>{}) == 43);

template <typename T>
int asdf(T tuple)
{
    auto foo         = std::tuple{ 1, 2.0, "asdf" };
    auto [... elems] = foo;
    // auto result = test().value(cv<value_holder<10>{}>);
    // static_assert(is_cv_any<decltype(result)>);
    // std::cout << result;
}