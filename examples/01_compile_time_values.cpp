///////////////////////////////////////////////////////
// Example 1: Compile-time / runtime values
///////////////////////////////////////////////////////
//
// The library provides a uniform interface for values that can be either:
//
//   - cv<V>  : a constant_value (the value is in the type)
//   - rv<T>{x} : a runtime_value (the value is in a field)
//
// Both expose the same interface (.get(), implicit conversion, concepts), so
// the same template code works with either. apply_values lets you apply a
// function to a mix of cv/rv args, and it preserves the cv-ness automatically:
// all-cv args -> cv result, any rv -> rv result.
//
// This is the foundation everything else in the library builds on.
///////////////////////////////////////////////////////

#include <crv/compile_time_values.hpp>

#include <cstdio>
#include <print>

using namespace crv;
using crv::detail::runtime_value; // runtime_value lives in `detail`; bring it into scope

namespace example_01
{

void run()
{
    std::printf("=== Example 1: compile-time / runtime values ===\n\n");

    //////////////////////////////////////////////////////////////////////////////-
    // 1.  cv<V> is a value-in-a-type.
    //////////////////////////////////////////////////////////////////////////////-
    constexpr auto zero      = cv<0.0>;
    constexpr auto forty_two = cv<42>;

    static_assert(is_cv_any<decltype(zero)>);
    static_assert(is_cv<decltype(zero), double>);
    static_assert(zero.get() == 0.0);
    static_assert(forty_two.get() == 42);

    // The value is in the type, so you can use it as a template argument.
    static_assert(decltype(forty_two)::static_value == 42);

    std::printf("cv<0.0>.get() = %g\n", zero.get());
    std::printf("cv<42>.get()  = %d\n", forty_two.get());

    //////////////////////////////////////////////////////////////////////////////-
    // 2.  runtime_value<T> is a value-in-a-field, but shares the same shape.
    //////////////////////////////////////////////////////////////////////////////-
    auto x = runtime_value<double>{ 3.14 };
    auto n = runtime_value<int>{ 7 };

    static_assert(is_rv_any<decltype(x)>);
    static_assert(is_rv<decltype(x), double>);
    static_assert(!decltype(x)::is_constant);

    std::printf("rv<double>{3.14}.get() = %g\n", x.get());
    std::printf("rv<int>{7}.get()       = %d\n", n.get());

    // Both cv and rv satisfy is_crv_any -- which is what you constrain on
    // when you don't care which kind it is.
    static_assert(is_crv_any<decltype(zero)>);
    static_assert(is_crv_any<decltype(x)>);

    //////////////////////////////////////////////////////////////////////////////-
    // 3.  unwrap_value is the universal "give me the raw value" function.
    //////////////////////////////////////////////////////////////////////////////-
    std::printf("\nunwrap_value works on either kind:\n");
    std::printf("  unwrap_value(cv<42>)        = %d\n", unwrap_value(forty_two));
    std::printf("  unwrap_value(rv<int>{7})    = %d\n", unwrap_value(n));
    std::printf("  unwrap_value(99) (raw int)  = %d\n", unwrap_value(99));

    //////////////////////////////////////////////////////////////////////////////-
    // 4.  apply_values: the applicative.
    //
    //     apply_values<F>(args...) does this:
    //
    //       (a) if all args are cv (or raw constants) AND F can be evaluated
    //           at compile time, returns a cv<F(args...)>.
    //       (b) otherwise, evaluates F at runtime and returns a runtime_value.
    //
    //     Either way, the result is wrapped in the right kind automatically.
    //////////////////////////////////////////////////////////////////////////////-
    constexpr auto add = apply_values<[](auto a, auto b)
                                      {
                                          return a + b;
                                      }>;

    // All-cv: result is cv.
    constexpr auto cv_sum = add(cv<3>, cv<4>);
    static_assert(is_cv_any<decltype(cv_sum)>);
    static_assert(cv_sum.get() == 7);
    std::printf("\nadd(cv<3>, cv<4>) -> cv<%d>\n", cv_sum.get());

    // Mixed cv + rv: result is rv (the cv decayed because we lost compile-time
    // knowledge as soon as a runtime value entered the computation).
    auto rv_b      = runtime_value<int>{ 4 };
    auto mixed_sum = add(cv<3>, rv_b);
    static_assert(is_rv_any<decltype(mixed_sum)>);
    std::printf("add(cv<3>, rv{4})  -> rv{%d}\n", unwrap_value(mixed_sum));

    // All-rv: result is rv.
    auto rv_a   = runtime_value<int>{ 10 };
    auto rv_sum = add(rv_a, rv_b);
    static_assert(is_rv_any<decltype(rv_sum)>);
    std::printf("add(rv{10}, rv{4}) -> rv{%d}\n", unwrap_value(rv_sum));

    //////////////////////////////////////////////////////////////////////////////-
    // 5.  Why this is interesting: a function that takes is_crv_any can
    //     dispatch on whether its inputs are known at compile time. For
    //     example: amplitude modulation where amp==0 elides the multiply.
    //////////////////////////////////////////////////////////////////////////////-
    auto am_dispatch = [](auto signal, is_crv_any auto amp)
    {
        if constexpr (is_cv_any<decltype(amp)>)
        {
            if constexpr (decltype(amp)::static_value == 0)
            {
                std::printf("  amp is cv<0> -> elide the multiply, return %g\n", signal);
                return signal;
            }
            else
            {
                auto result = signal * static_cast<double>(amp.get());
                std::printf("  amp is cv<%g>  -> compile-time mul, return %g\n", static_cast<double>(amp.get()), result);
                return result;
            }
        }
        else
        {
            auto result = signal * static_cast<double>(amp.get());
            std::printf("  amp is rv{%g} -> runtime mul, return %g\n", static_cast<double>(amp.get()), result);
            return result;
        }
    };

    std::printf("\nDispatch on cv vs rv (am_dispatch with signal=1.0):\n");
    am_dispatch(1.0, cv<0.0>);
    am_dispatch(1.0, cv<0.5>);
    am_dispatch(1.0, runtime_value<double>{ 0.5 });

    std::printf("\n");
}

} // namespace example_01
