#pragma once

#include <tuple>
#include <utility>

template <typename... Args>
class forwarder
{
    std::tuple<Args&&...> args_; // Store forwarding references

public:
    explicit forwarder(Args&&... args)
        : args_(std::forward<Args>(args)...)
    {
    }

    forwarder(const forwarder&)            = delete;
    forwarder& operator=(const forwarder&) = delete;
    forwarder(forwarder&&)                 = default;
    forwarder& operator=(forwarder&&)      = default;

    template <typename T>
    T construct() &&
    {
        return std::apply(
            [](Args&&... args) -> T
            {
                return T(std::forward<Args>(args)...);
            },
            std::move(args_));
    }
};

// Perfect forwarding deduction guide - NO decay!
template <typename... Args>
forwarder(Args&&...) -> forwarder<Args&&...>;
