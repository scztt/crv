#pragma once

#include <basic_types.hpp>
#include <compile_time_values.hpp>
#include <mixin.hpp>
#include <tag.hpp>

#include <type_traits>

namespace phs
{

// @TODO: Ensure we dont have multiple tags in our options
template <auto Tag, auto... Options>
    requires(is_tag<decltype(Tag)> && (std::is_empty_v<decltype(Options)> && ...))
struct options : value_tuple<Options...>
{
    using base = value_tuple<Options...>;

    constexpr explicit options(auto...) {};

    static constexpr bool has_option(auto detect)
    {
        return ((detect == Options) || ...);
    }

    template <template <typename> typename selector_t, size_t I = 0>
    static constexpr auto get_option_impl()
    {
        if constexpr (selector_t<std::remove_cvref_t<decltype(Options...[I])>>::value)
        {
            return Options...[I];
        }
        else
        {
            if constexpr (I + 1 < sizeof...(Options))
            {
                return get_option<selector_t, I + 1>();
            }
            else
            {
                static_assert(false);
                return no_mixin;
            }
        }
    }

    template <template <typename> typename selector_t>
    static constexpr auto get_option()
    {
        return get_option_impl<selector_t>();
    }

    static constexpr auto tag = Tag;
    using tag_t               = decltype(Tag);

    template <typename new_tag_t>
    static constexpr auto retagged(new_tag_t)
    {
        return options<new_tag_t{}, Options...>{};
    };

    static constexpr auto untagged()
    {
        return options<no_tag{}, Options...>{};
    }

    [[nodiscard]] constexpr auto mixins() const
    {
        return filter_items(
            [](auto item)
            {
                return requires { decltype(item)::is_mixin_option; } && item.is_mixin_option;
            },
            Options...);
    }

    template <auto... new_options>
    static constexpr auto add_options()
    {
        return options<Tag, Options..., new_options...>{};
    }
};

template <auto v>
struct upper_bound_option
{
    static constexpr auto value = v;
};

template <auto v>
struct lower_bound_option
{
    static constexpr auto value = v;
};

template <is_tag tag_t, typename... options_t>
    requires(!(std::is_empty_v<tag_t> && (std::is_empty_v<options_t> && ...)))
options(const tag_t tag, const options_t... opts) -> options<tag_t{}, opts...>;

template <is_tag tag_t, typename... options_t>
    requires(std::is_empty_v<tag_t> && (std::is_empty_v<options_t> && ...))
options(tag_t, options_t...) -> options<tag_t{}, options_t{}...>;

constexpr auto default_options = options<no_tag{}>{};

template <typename T>
struct is_options_impl : std::false_type
{
};

template <auto tag, auto... options_v>
struct is_options_impl<options<tag, options_v...>> : std::true_type
{
};

template <typename T>
concept is_options = is_options_impl<std::remove_cvref_t<T>>::value;

} // namespace phs