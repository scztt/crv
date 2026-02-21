#include <concepts>
#include <functional>
#include <type_traits>
#include <utility>

// ---- tiny “wildcard” to probe arity existence (never executed) ---------------
namespace detail
{
struct wildcard
{
    template <class T>
        requires(!std::is_void_v<T>)
    constexpr operator T&() const noexcept;
    template <class T>
        requires(!std::is_void_v<T>)
    constexpr operator T&&() const noexcept;

    // add common capability stubs if your constrained call-ops require them:
    template <std::size_t, std::size_t, class... A>
    constexpr auto load_simd(A&&...) const noexcept
    {
        return *this;
    }
    template <class I>
    constexpr auto operator[](I&&) const noexcept
    {
        return *this;
    }
    constexpr auto size() const noexcept
    {
        return 0;
    }
};

template <std::size_t... I>
constexpr auto any_args(std::index_sequence<I...>) -> std::tuple<std::conditional_t<(I % 2 == 0), wildcard&, wildcard&&>...>;

template <std::size_t N>
using any_args_t = decltype(any_args(std::make_index_sequence<N>{}));

template <class F, std::size_t N>
consteval bool callable_at_arity()
{
    return []<std::size_t... I>(std::index_sequence<I...>)
    {
        return requires(F&& f, std::tuple_element_t<I, any_args_t<N>>... xs) {
            { std::forward<F>(f)(static_cast<std::tuple_element_t<I, any_args_t<N>>>(xs)...) };
        };
    }(std::make_index_sequence<N>{});
}

template <class...>
inline constexpr bool dependent_false = false;
} // namespace detail

// ---- dispatcher overloads ----------------------------------------------------

// 1) Exactly invocable with these Args -> call
template <class T, class... Args>
    requires std::invocable<T&&, Args&&...>
auto call_or_forward(T&& t, Args&&... args) -> decltype(auto)
{
    return std::invoke(std::forward<T>(t), std::forward<Args>(args)...);
}

// 2) Not invocable with these Args, but callable at this arity somehow -> hard error
template <class T, class... Args>
    requires(!std::invocable<T &&, Args && ...> && detail::callable_at_arity<std::remove_cvref_t<T>, sizeof...(Args)>())
auto call_or_forward(T&&, Args&&...) -> decltype(auto)
{
    static_assert(
        detail::dependent_false<T>,
        "Node holds a callable, but it's not invocable with these argument types.\n"
        "You likely wired the wrong types into this node. Fix the args, or wrap the "
        "callable to prevent auto-invocation.");
    // no return
}

// 3) Not callable at this arity at all -> just forward the value
template <class T, class... Args>
    requires(!detail::callable_at_arity<std::remove_cvref_t<T>, sizeof...(Args)>())
auto call_or_forward(T&& t, Args&&...) -> decltype(auto)
{
    return std::forward<T>(t);
}
