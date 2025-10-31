#pragma once

namespace phs
{

template <class... functions_t>
struct overload : functions_t...
{
    using functions_t::operator()...;
};

template <class... functions_t>
overload(functions_t...) -> overload<functions_t...>;

} // namespace phs