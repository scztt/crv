#pragma once

namespace phs
{

template <auto Func>
struct apply_wrapper
{
    static constexpr auto func = Func;

    template <typename... Args>
    __attribute__((always_inline)) constexpr auto operator()(Args const&... args) const;

    template <typename Rhs>
    __attribute__((always_inline)) constexpr auto operator|(Rhs const&) const
    {
        return apply_wrapper<[](auto const&... args)
                             {
                                 return Rhs::func(func(args...));
                             }>{};
    }
};

// Convenience function for creating apply_wrapper instances
template <auto Func>
constexpr auto apply_values = apply_wrapper<Func>{};

} // namespace phs