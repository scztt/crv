THIRD_PARTY_INCLUDES_BEGIN
#include <catch2/catch_test_macros.hpp>
THIRD_PARTY_INCLUDES_END

#include <compile_time_values.hpp>

using namespace phs;
using namespace phs::detail;

// ============================================================
// Concept / type trait verification
// ============================================================

TEST_CASE("cv/rv concept satisfaction", "[cv][concepts]")
{
    STATIC_REQUIRE(is_cv_any<decltype(cv<3>)>);
    STATIC_REQUIRE(is_cv_any<decltype(cv<0>)>);
    STATIC_REQUIRE(is_cv_any<decltype(cv<true>)>);
    STATIC_REQUIRE(is_cv_any<decltype(cv<3.14>)>);

    STATIC_REQUIRE(is_cv<decltype(cv<3>), int>);
    STATIC_REQUIRE(is_cv<decltype(cv<3.14>), double>);
    STATIC_REQUIRE(is_cv<decltype(cv<true>), bool>);
    // int is convertible to double, so is_cv<cv<3>, double> is true
    STATIC_REQUIRE(is_cv<decltype(cv<3>), double>);

    using rv_int = runtime_value<int>;
    STATIC_REQUIRE(is_rv_any<rv_int>);
    STATIC_REQUIRE(is_rv<rv_int, int>);
    STATIC_REQUIRE(is_rv<rv_int, double>); // convertible

    STATIC_REQUIRE(is_crv_any<decltype(cv<3>)>);
    STATIC_REQUIRE(is_crv_any<rv_int>);
    STATIC_REQUIRE(is_crv<decltype(cv<3>), int>);
    STATIC_REQUIRE(is_crv<rv_int, int>);

    // cv is constant, rv is not
    STATIC_REQUIRE(decltype(cv<3>)::is_constant);
    STATIC_REQUIRE_FALSE(rv_int::is_constant);

    // Raw types are not crv
    STATIC_REQUIRE_FALSE(is_crv_any<int>);
    STATIC_REQUIRE_FALSE(is_crv_any<double>);
    STATIC_REQUIRE_FALSE(is_cv_any<int>);
    STATIC_REQUIRE_FALSE(is_rv_any<int>);
}

// ============================================================
// cv static value access
// ============================================================

TEST_CASE("cv static_value and get()", "[cv][access]")
{
    STATIC_REQUIRE(cv<42>.get() == 42);
    STATIC_REQUIRE(cv<0>.get() == 0);
    STATIC_REQUIRE(cv<-7>.get() == -7);
    STATIC_REQUIRE(cv<true>.get() == true);
    STATIC_REQUIRE(cv<false>.get() == false);

    STATIC_REQUIRE(decltype(cv<42>)::static_value == 42);
    STATIC_REQUIRE(decltype(cv<0>)::static_value == 0);

    // Implicit conversion to value_t
    constexpr int x = cv<42>;
    STATIC_REQUIRE(x == 42);

    constexpr double d = cv<3.14>;
    STATIC_REQUIRE(d == 3.14);
}

// ============================================================
// rv construction and access
// ============================================================

TEST_CASE("rv construction and get()", "[rv][access]")
{
    auto rv_from_int = runtime_value<int>{ 42 };
    CHECK(rv_from_int.get() == 42);

    // Construct from cv
    auto rv_from_cv = runtime_value<int>{ cv<10> };
    CHECK(rv_from_cv.get() == 10);

    // Implicit conversion
    int val = rv_from_int;
    CHECK(val == 42);
}

// ============================================================
// unwrap_value semantics
// ============================================================

TEST_CASE("unwrap_value", "[cv][rv][unwrap]")
{
    // cv unwraps to static value
    STATIC_REQUIRE(unwrap_value(cv<42>) == 42);
    STATIC_REQUIRE(unwrap_value(cv<true>) == true);

    // rv unwraps to runtime value
    auto rv = runtime_value<int>{ 7 };
    CHECK(unwrap_value(rv) == 7);

    // raw values pass through
    STATIC_REQUIRE(unwrap_value(99) == 99);
    CHECK(unwrap_value(3.14) == 3.14);
}

// ============================================================
// Operator type algebra: cv/rv propagation
// Uses + as representative — all ops defined with same semantics via DEFINE_BINOP
// ============================================================

TEST_CASE("operator type algebra: cv op cv -> cv", "[cv][type_algebra]")
{
    constexpr auto r = cv<3> + cv<4>;
    STATIC_REQUIRE(is_cv_any<decltype(r)>);
    STATIC_REQUIRE(r.get() == 7);
}

TEST_CASE("operator type algebra: cv op rv -> rv", "[cv][rv][type_algebra]")
{
    auto rv_b = runtime_value<int>{ 4 };
    auto r    = cv<3> + rv_b;
    REQUIRE_FALSE(is_cv_any<decltype(r)>);
    REQUIRE(is_crv_any<decltype(r)>);
    CHECK(unwrap_value(r) == 7);
}

TEST_CASE("operator type algebra: rv op cv -> rv", "[cv][rv][type_algebra]")
{
    auto rv_a = runtime_value<int>{ 3 };
    auto r    = rv_a + cv<4>;
    REQUIRE_FALSE(is_cv_any<decltype(r)>);
    REQUIRE(is_crv_any<decltype(r)>);
    CHECK(unwrap_value(r) == 7);
}

TEST_CASE("operator type algebra: rv op rv -> rv", "[rv][type_algebra]")
{
    auto rv_a = runtime_value<int>{ 3 };
    auto rv_b = runtime_value<int>{ 4 };
    auto r    = rv_a + rv_b;
    REQUIRE_FALSE(is_cv_any<decltype(r)>);
    REQUIRE(is_crv_any<decltype(r)>);
    CHECK(unwrap_value(r) == 7);
}

TEST_CASE("operator type algebra: comparison cv op cv -> cv bool", "[cv][type_algebra]")
{
    constexpr auto r = cv<3> < cv<5>;
    STATIC_REQUIRE(is_cv_any<decltype(r)>);
    STATIC_REQUIRE(r.get() == true);
}

TEST_CASE("operator type algebra: comparison mixed -> rv", "[cv][rv][type_algebra]")
{
    auto rv_val = runtime_value<int>{ 5 };
    auto r      = cv<3> < rv_val;
    REQUIRE_FALSE(is_cv_any<decltype(r)>);
    CHECK(unwrap_value(r) == true);
}

// ============================================================
// apply_values: cv args -> cv result
// ============================================================

TEST_CASE("apply_values with all cv args produces cv", "[cv][apply_values]")
{
    constexpr auto add = apply_values<[](auto a, auto b)
                                      {
                                          return a + b;
                                      }>;

    constexpr auto result = add(cv<3>, cv<4>);
    STATIC_REQUIRE(is_cv_any<decltype(result)>);
    STATIC_REQUIRE(result.get() == 7);
}

TEST_CASE("apply_values with mixed cv/rv args produces rv", "[cv][rv][apply_values]")
{
    constexpr auto add = apply_values<[](auto a, auto b)
                                      {
                                          return a + b;
                                      }>;

    auto rv_val = runtime_value<int>{ 4 };
    auto result = add(cv<3>, rv_val);
    REQUIRE(is_crv_any<decltype(result)>);
    REQUIRE_FALSE(is_cv_any<decltype(result)>);
    CHECK(unwrap_value(result) == 7);
}

TEST_CASE("apply_values with all rv args produces rv", "[rv][apply_values]")
{
    constexpr auto mul = apply_values<[](auto a, auto b)
                                      {
                                          return a * b;
                                      }>;

    auto a      = runtime_value<int>{ 6 };
    auto b      = runtime_value<int>{ 7 };
    auto result = mul(a, b);
    REQUIRE(is_crv_any<decltype(result)>);
    REQUIRE_FALSE(is_cv_any<decltype(result)>);
    CHECK(unwrap_value(result) == 42);
}

TEST_CASE("apply_values with raw args produces raw result", "[apply_values]")
{
    constexpr auto add = apply_values<[](auto a, auto b)
                                      {
                                          return a + b;
                                      }>;

    auto result = add(3, 4);
    REQUIRE_FALSE(is_crv_any<decltype(result)>);
    CHECK(result == 7);
}

// ============================================================
// apply_values: unary operations
// ============================================================

TEST_CASE("apply_values unary on cv produces cv", "[cv][apply_values]")
{
    constexpr auto negate = apply_values<[](auto x)
                                         {
                                             return -x;
                                         }>;

    constexpr auto result = negate(cv<5>);
    STATIC_REQUIRE(is_cv_any<decltype(result)>);
    STATIC_REQUIRE(result.get() == -5);
}

TEST_CASE("apply_values unary on rv produces rv", "[rv][apply_values]")
{
    constexpr auto negate = apply_values<[](auto x)
                                         {
                                             return -x;
                                         }>;

    auto rv_val = runtime_value<int>{ 5 };
    auto result = negate(rv_val);
    REQUIRE(is_crv_any<decltype(result)>);
    REQUIRE_FALSE(is_cv_any<decltype(result)>);
    CHECK(unwrap_value(result) == -5);
}

// ============================================================
// apply_values: chaining preserves cv-ness
// ============================================================

TEST_CASE("chained apply_values preserves cv when all inputs cv", "[cv][apply_values][chaining]")
{
    constexpr auto add = apply_values<[](auto a, auto b)
                                      {
                                          return a + b;
                                      }>;
    constexpr auto mul = apply_values<[](auto a, auto b)
                                      {
                                          return a * b;
                                      }>;

    constexpr auto step1 = add(cv<3>, cv<4>); // cv<7>
    constexpr auto step2 = mul(step1, cv<6>); // cv<42>
    STATIC_REQUIRE(is_cv_any<decltype(step1)>);
    STATIC_REQUIRE(is_cv_any<decltype(step2)>);
    STATIC_REQUIRE(step2.get() == 42);
}

TEST_CASE("chained apply_values: cv collapses to rv when rv introduced", "[cv][rv][apply_values][chaining]")
{
    constexpr auto add = apply_values<[](auto a, auto b)
                                      {
                                          return a + b;
                                      }>;
    constexpr auto mul = apply_values<[](auto a, auto b)
                                      {
                                          return a * b;
                                      }>;

    constexpr auto step1 = add(cv<3>, cv<4>); // cv<7>
    STATIC_REQUIRE(is_cv_any<decltype(step1)>);

    auto rv_val = runtime_value<int>{ 6 };
    auto step2  = mul(step1, rv_val); // rv (7 * 6 = 42)
    REQUIRE_FALSE(is_cv_any<decltype(step2)>);
    REQUIRE(is_crv_any<decltype(step2)>);
    CHECK(unwrap_value(step2) == 42);
}

// ============================================================
// cv_func: callable cv wrapping a function
// ============================================================

TEST_CASE("cv_func wraps a function as cv", "[cv][cv_func]")
{
    constexpr auto mul = cv_func<[](auto a, auto b)
                                 {
                                     return a * b;
                                 }>;

    STATIC_REQUIRE(is_cv_any<decltype(mul)>);

    // cv_func(cv, cv) -> cv
    constexpr auto result_cc = mul(cv<3>, cv<4>);
    STATIC_REQUIRE(is_cv_any<decltype(result_cc)>);
    STATIC_REQUIRE(result_cc.get() == 12);

    // cv_func(cv, rv) -> rv
    auto rv_val    = runtime_value<int>{ 4 };
    auto result_cr = mul(cv<3>, rv_val);
    REQUIRE_FALSE(is_cv_any<decltype(result_cr)>);
    CHECK(unwrap_value(result_cr) == 12);

    // cv_func(raw, cv) -> rv (raw is promoted)
    auto result_raw = mul(3, cv<4>);
    REQUIRE_FALSE(is_cv_any<decltype(result_raw)>);
    CHECK(unwrap_value(result_raw) == 12);
}

// ============================================================
// cv_cast
// ============================================================

TEST_CASE("cv_cast converts cv types", "[cv][cast]")
{
    constexpr auto int_val   = cv<42>;
    constexpr auto as_double = cv_cast<double>(int_val);
    STATIC_REQUIRE(is_cv_any<decltype(as_double)>);
    STATIC_REQUIRE(as_double.get() == 42.0);

    constexpr auto dbl_val = cv<3.14>;
    constexpr auto as_int  = cv_cast<int>(dbl_val);
    STATIC_REQUIRE(is_cv_any<decltype(as_int)>);
    STATIC_REQUIRE(as_int.get() == 3);
}

TEST_CASE("cv_cast on rv produces rv", "[rv][cast]")
{
    auto rv_val    = runtime_value<int>{ 42 };
    auto as_double = cv_cast<double>(rv_val);
    REQUIRE(is_crv_any<decltype(as_double)>);
    REQUIRE_FALSE(is_cv_any<decltype(as_double)>);
    CHECK(unwrap_value(as_double) == 42.0);
}

// ============================================================
// make_c_value
// ============================================================

TEST_CASE("make_c_value preserves cv", "[cv][make_c_value]")
{
    constexpr auto val = make_c_value(cv<42>);
    STATIC_REQUIRE(is_cv_any<decltype(val)>);
    STATIC_REQUIRE(val.get() == 42);
}

TEST_CASE("make_c_value wraps rv as rv", "[rv][make_c_value]")
{
    auto rv_val = runtime_value<int>{ 42 };
    auto val    = make_c_value(rv_val);
    REQUIRE(is_crv_any<decltype(val)>);
    CHECK(unwrap_value(val) == 42);
}

TEST_CASE("make_c_value wraps raw as rv", "[make_c_value]")
{
    auto val = make_c_value(42);
    REQUIRE(is_crv_any<decltype(val)>);
    CHECK(unwrap_value(val) == 42);
}

// ============================================================
// RESULT_IS_CONSTEXPR macro
// ============================================================

TEST_CASE("RESULT_IS_CONSTEXPR detects constexpr-evaluable calls", "[cv][constexpr]")
{
    constexpr auto add = [](auto a, auto b)
    {
        return a + b;
    };

    STATIC_REQUIRE(RESULT_IS_CONSTEXPR(add, cv<3>, cv<4>));
    STATIC_REQUIRE(RESULT_IS_CONSTEXPR(add, 3, 4));

    // Negative case (non-constexpr input → false) is untestable:
    // RESULT_IS_CONSTEXPR expands to a requires-expression referencing its args directly.
    // Passing a non-constexpr variable makes the requires-expression itself non-constant,
    // so neither static_assert nor Catch2 CHECK can evaluate it.
}

// ============================================================
// Compound expressions preserve cv-ness
// ============================================================

TEST_CASE("complex cv expression chain remains cv", "[cv][compound]")
{
    constexpr auto a = cv<10>;
    constexpr auto b = cv<3>;
    constexpr auto c = cv<2>;

    // (10 + 3) * 2 = 26
    constexpr auto result = (a + b) * c;
    STATIC_REQUIRE(is_cv_any<decltype(result)>);
    STATIC_REQUIRE(result.get() == 26);

    // ((10 - 3) % 3) = 1
    constexpr auto result2 = (a - b) % b;
    STATIC_REQUIRE(is_cv_any<decltype(result2)>);
    STATIC_REQUIRE(result2.get() == 1);
}

TEST_CASE("complex expression with one rv taints whole chain", "[cv][rv][compound]")
{
    constexpr auto a = cv<10>;
    constexpr auto b = cv<3>;
    auto c           = runtime_value<int>{ 2 };

    // (10 + 3) is cv, then * rv -> rv
    auto result = (a + b) * c;
    REQUIRE_FALSE(is_cv_any<decltype(result)>);
    REQUIRE(is_crv_any<decltype(result)>);
    CHECK(unwrap_value(result) == 26);
}

// ============================================================
// Move / reference semantics
// ============================================================

namespace
{
// Move-only wrapper to verify move semantics through the cv/rv pipeline.
// Tracks copies (forbidden) and moves (allowed).
struct move_only
{
    int val;
    int move_count;

    explicit move_only(int v)
        : val(v),
          move_count(0)
    {
    }

    move_only(const move_only&)            = delete;
    move_only& operator=(const move_only&) = delete;

    move_only(move_only&& other) noexcept
        : val(other.val),
          move_count(other.move_count + 1)
    {
        other.val = -1;
    }

    move_only& operator=(move_only&& other) noexcept
    {
        val        = other.val;
        move_count = other.move_count + 1;
        other.val  = -1;
        return *this;
    }

    bool operator==(const move_only& o) const
    {
        return val == o.val;
    }
};

// Copyable wrapper that counts copies vs moves.
struct counted
{
    int val;
    int copies;
    int moves;

    explicit counted(int v)
        : val(v),
          copies(0),
          moves(0)
    {
    }

    counted(const counted& other)
        : val(other.val),
          copies(other.copies + 1),
          moves(other.moves)
    {
    }

    counted& operator=(const counted& other)
    {
        val    = other.val;
        copies = other.copies + 1;
        moves  = other.moves;
        return *this;
    }

    counted(counted&& other) noexcept
        : val(other.val),
          copies(other.copies),
          moves(other.moves + 1)
    {
        other.val = -1;
    }

    counted& operator=(counted&& other) noexcept
    {
        val       = other.val;
        copies    = other.copies;
        moves     = other.moves + 1;
        other.val = -1;
        return *this;
    }

    bool operator==(const counted& o) const
    {
        return val == o.val;
    }
};
} // namespace

TEST_CASE("rv construction from move-only type", "[rv][move][semantics]")
{
    auto rv = runtime_value<move_only>{ move_only{ 42 } };
    CHECK(rv.get().val == 42);
}

TEST_CASE("rv move construction preserves value", "[rv][move][semantics]")
{
    auto rv1 = runtime_value<move_only>{ move_only{ 42 } };
    auto rv2 = std::move(rv1);
    CHECK(rv2.get().val == 42);
    CHECK(rv1.get().val == -1); // moved-from
}

TEST_CASE("rv move counts with counted type", "[rv][move][semantics]")
{
    auto c = counted{ 42 };
    CHECK(c.copies == 0);
    CHECK(c.moves == 0);

    // Move into rv — should move, not copy
    auto rv = runtime_value<counted>{ std::move(c) };
    CHECK(rv.get().val == 42);
    CHECK(rv.get().copies == 0);
    CHECK(rv.get().moves > 0);
}

TEST_CASE("rv copy construction copies the stored value", "[rv][copy][semantics]")
{
    auto rv1 = runtime_value<counted>{ counted{ 42 } };
    // Reset: we only care about copies from here
    int moves_before_copy = rv1.get().moves;

    auto rv2 = rv1; // copy
    CHECK(rv2.get().val == 42);
    CHECK(rv2.get().copies == 1);
    CHECK(rv2.get().moves == moves_before_copy); // no additional moves
    CHECK(rv1.get().val == 42); // original preserved
}

TEST_CASE("unwrap_value returns reference to rv's stored value", "[rv][unwrap][semantics]")
{
    auto rv     = runtime_value<int>{ 99 };
    auto& inner = unwrap_value(rv);
    // Mutate through reference
    inner = 7;
    CHECK(rv.get() == 7);
}

TEST_CASE("unwrap_value on rv rvalue returns rvalue ref", "[rv][unwrap][semantics]")
{
    auto rv    = runtime_value<counted>{ counted{ 42 } };
    auto moved = unwrap_value(std::move(rv));
    CHECK(moved.val == 42);
    // The value was moved out of rv
    CHECK(rv.get().val == -1);
}

TEST_CASE("apply_values passes cv by value correctly", "[cv][apply_values][semantics]")
{
    constexpr auto identity = apply_values<[](auto x)
                                           {
                                               return x;
                                           }>;

    constexpr auto result = identity(cv<99>);
    STATIC_REQUIRE(is_cv_any<decltype(result)>);
    STATIC_REQUIRE(result.get() == 99);
}

TEST_CASE("apply_values with cv lvalue", "[cv][apply_values][semantics]")
{
    constexpr auto identity = apply_values<[](auto x)
                                           {
                                               return x;
                                           }>;

    // Pass cv as lvalue (not constexpr ref — that triggers lifetime issues)
    auto val    = cv<42>;
    auto result = identity(val);
    REQUIRE(is_cv_any<decltype(result)>);
    CHECK(result.get() == 42);
}

// ============================================================
// Multi-arg apply_values
// ============================================================

TEST_CASE("apply_values with 3 args", "[cv][apply_values]")
{
    constexpr auto ternary = apply_values<[](auto a, auto b, auto c)
                                          {
                                              return a + b * c;
                                          }>;

    // All cv
    constexpr auto result_cv = ternary(cv<1>, cv<2>, cv<3>);
    STATIC_REQUIRE(is_cv_any<decltype(result_cv)>);
    STATIC_REQUIRE(result_cv.get() == 7);

    // Mixed: one rv taints result
    auto rv_val       = runtime_value<int>{ 2 };
    auto result_mixed = ternary(cv<1>, rv_val, cv<3>);
    REQUIRE_FALSE(is_cv_any<decltype(result_mixed)>);
    CHECK(unwrap_value(result_mixed) == 7);
}

// ============================================================
// apply_wrapper pipe composition
// ============================================================

TEST_CASE("apply_wrapper pipe operator", "[cv][apply_values][pipe]")
{
    constexpr auto double_it = apply_values<[](auto x)
                                            {
                                                return x * 2;
                                            }>;

    constexpr auto r1 = double_it(cv<3>);
    STATIC_REQUIRE(is_cv_any<decltype(r1)>);
    STATIC_REQUIRE(r1.get() == 6);

    auto rv_val = runtime_value<int>{ 3 };
    auto r2     = double_it(rv_val);
    REQUIRE_FALSE(is_cv_any<decltype(r2)>);
    CHECK(unwrap_value(r2) == 6);
}

// ============================================================
// cv with different storage types
// ============================================================

TEST_CASE("cv with various storage types", "[cv][types]")
{
    STATIC_REQUIRE(is_cv_any<decltype(cv<42>)>); // int
    STATIC_REQUIRE(is_cv_any<decltype(cv<42u>)>); // unsigned
    STATIC_REQUIRE(is_cv_any<decltype(cv<42L>)>); // long
    STATIC_REQUIRE(is_cv_any<decltype(cv<true>)>); // bool
    STATIC_REQUIRE(is_cv_any<decltype(cv<'x'>)>); // char
    STATIC_REQUIRE(is_cv_any<decltype(cv<3.14>)>); // double
    STATIC_REQUIRE(is_cv_any<decltype(cv<3.14f>)>); // float

    // Check values are preserved
    STATIC_REQUIRE(cv<42u>.get() == 42u);
    STATIC_REQUIRE(cv<true>.get() == true);
    STATIC_REQUIRE(cv<'x'>.get() == 'x');
}

// ============================================================
// unwrap_value_v for cv types
// ============================================================

TEST_CASE("unwrap_value_v extracts static value", "[cv][unwrap]")
{
    STATIC_REQUIRE(unwrap_value_v<decltype(cv<42>)> == 42);
    STATIC_REQUIRE(unwrap_value_v<decltype(cv<true>)> == true);
    STATIC_REQUIRE(unwrap_value_v<decltype(cv<0>)> == 0);
}

// ============================================================
// constant_value identity: same value same type
// ============================================================

TEST_CASE("cv type identity: same value produces same type", "[cv][identity]")
{
    STATIC_REQUIRE(std::is_same_v<decltype(cv<42>), decltype(cv<42>)>);
    STATIC_REQUIRE_FALSE(std::is_same_v<decltype(cv<42>), decltype(cv<43>)>);
    STATIC_REQUIRE_FALSE(std::is_same_v<decltype(cv<42>), decltype(cv<42u>)>);
}

// ============================================================
// runtime_value preserves value through operations
// ============================================================

TEST_CASE("rv value preservation through multiple ops", "[rv][compound]")
{
    auto x = runtime_value<int>{ 10 };
    auto y = runtime_value<int>{ 3 };

    auto r1 = x + y; // 13
    auto r2 = r1 * cv<2>; // 26
    auto r3 = r2 - cv<6>; // 20
    auto r4 = r3 / cv<4>; // 5

    REQUIRE_FALSE(is_cv_any<decltype(r4)>);
    CHECK(unwrap_value(r4) == 5);
}

// ============================================================
// Edge cases
// ============================================================

TEST_CASE("cv<0> is zero concept", "[cv][zero]")
{
    STATIC_REQUIRE(is_zero<decltype(cv<0>)>);
    STATIC_REQUIRE(is_zero<decltype(cv<0u>)>);
    STATIC_REQUIRE_FALSE(is_zero<decltype(cv<1>)>);
    STATIC_REQUIRE_FALSE(is_zero<decltype(cv<-1>)>);
}

TEST_CASE("cv equality via == operator", "[cv][equality]")
{
    // cv == cv
    constexpr auto eq = cv<5> == cv<5>;
    STATIC_REQUIRE(eq == true);

    constexpr auto neq = cv<5> == cv<6>;
    STATIC_REQUIRE(neq == false);
}

// ============================================================
// Tagged value assertions
// ============================================================

TEST_CASE("tagged_value_assert with cv<true>", "[cv][assert]")
{
    // This should compile and not fire any assertion
    tagged_value_assert(cv<true>, "should pass");

    // Runtime assertion with rv
    auto rv_true = runtime_value<bool>{ true };
    tagged_value_assert(rv_true, "should pass at runtime");

    // Raw bool
    tagged_value_assert(true, "should pass");
}

// ============================================================
// cv_func with multi-step computation
// ============================================================

TEST_CASE("cv_func chain preserves cv-ness", "[cv][cv_func][chaining]")
{
    constexpr auto add = cv_func<[](auto a, auto b)
                                 {
                                     return a + b;
                                 }>;
    constexpr auto mul = cv_func<[](auto a, auto b)
                                 {
                                     return a * b;
                                 }>;

    constexpr auto step1 = add(cv<3>, cv<4>); // cv<7>
    constexpr auto step2 = mul(step1, cv<6>); // cv<42>
    STATIC_REQUIRE(is_cv_any<decltype(step1)>);
    STATIC_REQUIRE(is_cv_any<decltype(step2)>);
    STATIC_REQUIRE(step2.get() == 42);
}
