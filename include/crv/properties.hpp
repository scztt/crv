#pragma once

#include <crv/compile_time_values_impl.hpp>

namespace crv
{
namespace detail
{

// ------

template <is_tag_spec auto spec_v>
struct property
{
    static constexpr auto spec = spec_v;
    static constexpr auto tag  = spec_v.tag;
    using storage_t            = decltype(spec_v)::storage;
    using mixins_t             = decltype(spec_v.options.mixins());

    static constexpr auto transform_spec(auto transform_func)
    {
        using new_spec = decltype(transform_func(spec_v));
        return property<new_spec{}>{};
    }

    template <auto transform_func>
    using transform_spec_t = decltype(transform_spec(transform_func));

    template <auto parent_spec>
    using as_subproperty = property<tag_spec{ type_code_v<storage_t>, spec_v.options.retagged(join_tags(parent_spec.tag, tag)) }>;

    template <is_crv_any_or_properties value_t>
    struct instance : value_t, mixin_all_tuple<mixins_t>::template mixin<instance<value_t>>
    {
        static constexpr auto is_property = true;

        using description_t = property;
        using value_base    = value_t;
        using mixin_base    = mixin_all_tuple<mixins_t>::template mixin<instance<value_t>>;

        static constexpr auto spec = spec_v;
        static constexpr auto tag  = spec_v.tag;
        using storage              = decltype(spec_v)::storage;

        template <auto parent_spec>
        using as_subproperty_of = property::as_subproperty<parent_spec>::template instance<value_t>;

        template <is_options auto options>
        using with_options_t = property<tag_spec{ type_code_v<storage_t>, options }>::template instance<value_t>;

        template <is_options auto options>
        constexpr auto with_options()
        {
            return with_options_t<options>{ this->get() };
        }

        template <is_tag_spec auto new_spec>
        constexpr auto as()
        {
            using new_t = property<new_spec>::template instance<value_t>;
            return new_t{ this->get() };
        }

        template <is_tag_spec auto search_spec, auto const_value>
        // @TODO require same type
        using replace_with_const =
            std::conditional_t<search_spec == spec_v, decltype(property<search_spec>::make(cv<const_value>)), instance>;

        constexpr instance(auto v)
            : value_base{ v },
              mixin_base{}

        {
            if constexpr (requires { v.options.tag; })
            {
                static_assert(tag.can_assign_from(v.options.tag));
            }
        }
    };

    template <typename value_t>
    instance(value_t) -> instance<as_crv_type<value_t>()>;

    template <typename value_t>
    static constexpr auto make(value_t&& value)
    {
        if constexpr (is_property<value_t>)
        {
            static_assert(spec_v == std::remove_cvref_t<value_t>::spec, "Property spec mismatch");
            using type = std::remove_cvref_t<value_t>;
            return type{ value };
        }
        else if constexpr (is_aggregate_value<value_t>)
        {
            using type = instance<std::remove_cvref_t<decltype(value)>>;
            return type{ value };
        }
        else if constexpr (is_crv_any<value_t> && requires { static_cast<storage_t>(value); })
        {
            using type = std::remove_cvref_t<value_t>::template with_options_t<spec_v.options>;
            return instance<type>{ value };
        }
        else
        {
            using crv_t = decltype(make_c_value(value));
            return instance<crv_t>{ make_c_value(value) };
        }
    }
};

template <typename T>
struct is_callable : std::false_type
{
};

template <typename T>
struct is_callable<callable_mixin<T>> : std::true_type
{
};

inline void static_test_1()
{
    constexpr auto test_callable_opts = options{ no_tag{}, cv<mixin_options::callable> };
    constexpr auto func =
        cv<[](auto a, auto b)
           {
               return a * b;
           },
           test_callable_opts>;

    static_assert(test_callable_opts.has_option(mixin_options::callable), "Callable option should be set");

    constexpr auto func_result_const    = func(cv<3>, cv<4>); // Should be c_value<int, 12>
    constexpr auto func_result_nonconst = func(3, cv<4>); // Should be c_value<int, 12>

    static_assert(RESULT_IS_CONSTEXPR(func.static_value, cv<3>, cv<4>));
    constexpr auto func_actual = func.static_value;
    static_assert(RESULT_IS_CONSTEXPR(func_actual, cv<3>, cv<4>));
    constexpr auto func_actual_result = apply_values<func_actual>(cv<3>, cv<4>);
    static_assert(is_cv_any<decltype(func_actual_result)>);

    static_assert(is_cv_any<decltype(func_result_const)>);
    static_assert(!is_cv_any<decltype(func_result_nonconst)>);
}

template <auto... Consts>
struct const_pack
{
    template <template <auto...> typename BaseT>
    using apply = BaseT<Consts...>;

    static constexpr auto append(auto newConst)
    {
        return const_pack<Consts..., newConst>{};
    }

    static constexpr auto size   = sizeof...(Consts);
    static constexpr auto values = std::make_tuple(Consts...);

    template <size_t Index, auto Value, size_t I, typename Pack>
    static constexpr auto replace_impl()
    {
        if constexpr (Index == I)
        {
            using Next = decltype(Pack::append(Value));
            return replace_impl<Index, Value, I + 1, Next>();
        }
        else if constexpr (Index == size)
        {
            return Pack{};
        }
        else
        {
            using Next = decltype(Pack::append(std::get<I>(values)));
            return replace_impl<Index, Value, I + 1, Next>();
        }
    }

    template <size_t Index, auto Value>
    static constexpr auto replace()
    {
        return replace_impl<Index, Value, 0, const_pack<>>();
    }
};

template <auto V>
concept is_const_pack = requires { V.values; };

template <typename T>
concept has_const_values = requires(T t) { typename T::const_values_t; };

template <typename T>
concept has_subtypes = requires(T t) { typename T::subtypes; };

template <auto Spec, typename Tuple, std::size_t I = 0>
consteval auto matching_type_index_impl()
{
    if constexpr (I >= std::tuple_size_v<Tuple>)
    {
        static_assert(std::is_same_v<decltype(Spec), void>, "Spec is:");
        static_assert(false, "No matching type found in tuple.");
        return -1;
    };

    using T = std::tuple_element_t<I, Tuple>;

    if constexpr (requires { T::spec; })
    {
        if constexpr (T::spec == Spec)
        {
            return I;
        }
        else
        {
            return matching_type_index_impl<Spec, Tuple, I + 1>();
        }
    }
    else
    {
        return -1;
    }
}

template <auto Spec, typename Tuple>
constexpr auto matching_type_index = matching_type_index_impl<Spec, Tuple>();

template <typename spec_t>
constexpr auto matching_spec_index(spec_t, auto property_tuple)
{
    return std::apply(
        [&](auto... property)
        {
            size_t index = 0;
            (void)((property.spec == spec_t{} || (index++, false)) || ...);
            // assert(index < sizeof...(property), "No matching property spec found.");
            return index;
        },
        property_tuple);
}

// template <typename Spec, auto ConstValue>
// using infer_base = Spec::template instance<ConstValue>;

template <is_mixin_option auto mixin, typename... property_specs_t>
struct properties_spec
{
    static constexpr auto specs = std::tuple<property_specs_t...>{};

    template <auto parent_tag>
    using as_subproperties_of = properties_spec<mixin, subproperty_cast_t<property_specs_t, parent_tag>...>;

    static constexpr auto transform_specs(auto transform_func)
    {
        return properties_spec<mixin, decltype(property_specs_t::transform_spec(transform_func))...>{};
    }

    template <auto transform_func>
    using transform_specs_t = decltype(transform_specs(transform_func));

    template <typename... property_instances_t>
    struct instance;

    template <typename... property_instances_t>
    struct instance : property_instances_t::template with_options_t<property_specs_t::spec.options>...,
                      std::conditional_t<
                          mixin == no_mixin, EmptyBase<instance<property_instances_t...>>,
                          typename decltype(mixin)::template mixin<instance<property_instances_t...>>>
    {

        static constexpr auto is_properties = true;

        // Use [[no_unique_address]] to allow EBO for potentially identical types
        // [[no_unique_address]] std::tuple<property_instances_t...> properties;

        // static_assert(sizeof...(property_specs_t) == sizeof...(property_instances_t), "Must provide a constant value for each
        // property.");

        using properties_base_t = properties_spec;
        using subtypes          = std::tuple<typename property_instances_t::template with_options_t<property_specs_t::spec.options>...>;

        template <is_tag_spec auto spec, auto const_value>
        using replace_with_const =
            properties_base_t::instance<typename property_instances_t::template replace_with_const<spec, const_value>...>;

        auto get() const -> decltype(auto)
        {
            return *this;
        }

        template <size_t index>
        friend auto get(instance&& props)
        {
            constexpr auto spec = std::tuple_element_t<index, std::tuple<property_specs_t...>>::spec;
            return props->prop(spec);
        }

        template <typename other_t>
            requires(std::is_same_v<properties_base_t, typename other_t::properties_base_t>)
        constexpr auto operator==(const other_t& other) const -> bool
        {
            return ((prop(property_specs_t::spec) == other.prop(property_specs_t::spec)) && ...);
        }

        template <typename other_t>
            requires(std::is_same_v<properties_base_t, typename other_t::properties_base_t>)
        constexpr auto operator!=(const other_t& other) const -> bool
        {
            return !(*this == other);
        }

        constexpr auto transform(auto spec_transform, auto value_transform) const
        {
            using new_properties = decltype(transform_specs(spec_transform));

            auto leaf_value_transform = [&](auto value, auto spec)
            {
                using value_type = std::remove_cvref_t<decltype(value)>;
                if constexpr (is_aggregate_value<value_type>)
                {
                    return value.transform(spec_transform, value_transform);
                }
                else
                {
                    return value_transform(value.untagged(), spec);
                }
            };

            return new_properties::make(leaf_value_transform((*this)[property_specs_t::spec], property_specs_t::spec)...);
        }

        constexpr instance(instance&)       = default;
        constexpr instance(const instance&) = default;

        template <typename... values_t>
            requires(sizeof...(values_t) == sizeof...(property_instances_t))
        constexpr instance(values_t... values)
            : std::conditional_t<
                  is_aggregate_value<property_instances_t>, property_instances_t,
                  typename property_instances_t::template with_options_t<property_specs_t::spec.options>>{ values }...,
              std::conditional_t<
                  mixin == no_mixin, EmptyBase<instance<property_instances_t...>>,
                  typename decltype(mixin)::template mixin<instance<property_instances_t...>>>{}
        {
        }

        template <typename spec_t>
        static constexpr auto prop_t(spec_t spec)
        {
            constexpr auto index = matching_spec_index(spec, specs);
            using detected_t     = std::tuple_element_t<index, subtypes>;
            return type_code<detected_t>{};
        }

        template <typename spec_t>
        constexpr auto prop(spec_t spec) const -> decltype(auto)
        {
            constexpr auto index = matching_spec_index(spec, specs);
            using detected_t     = std::tuple_element_t<index, subtypes>;

            static_assert(static_assert_extra_info<!std::is_void_v<detected_t>, spec_t>, "Property not found in subtypes.");
            static_assert(static_assert_extra_info<!std::is_void_v<detected_t>, decltype(property_specs_t::spec)...>, "Valid tags are...");

            if constexpr (is_aggregate_value<typename detected_t::description_t::storage_t>)
            {
                return static_cast<detected_t const&>(*this).get();
            }
            else
            {
                return static_cast<detected_t const&>(*this);
            }
        }

        template <is_tag_spec first_spec_t, is_tag_spec... specs_t>
        constexpr auto operator[](first_spec_t spec, specs_t... rest_specs) const -> decltype(auto)
        {
            const auto& p = this->prop(spec);
            if constexpr (is_aggregate_value<std::remove_cvref_t<decltype(p)>>)
            {
                if constexpr (sizeof...(specs_t) > 0)
                {
                    return p[rest_specs...];
                }
                else
                {
                    return p;
                }
            }
            else
            {
                static_assert(sizeof...(specs_t) == 0, "Cannot index into a non-aggregate value.");
                return p;
            }
        }

        template <size_t index>
        constexpr auto prop_at() const
        {
            using prop_t = std::tuple_element_t<index, subtypes>;
            return static_cast<prop_t const&>(*this);
        }

        template <typename new_t, size_t I = 0, typename... args_t>
        static constexpr auto as_const_impl(const auto& source, args_t... args)
        {
            if constexpr (I == std::tuple_size_v<subtypes>)
            {
                return new_t{ args... };
            }
            else
            {
                using new_sub_type = std::remove_cvref_t<std::tuple_element_t<I, typename new_t::subtypes>>;
                if constexpr (new_sub_type::is_constant)
                {
                    return as_const_impl<new_t, I + 1>(source, args..., const_init{});
                }
                else
                {
                    return as_const_impl<new_t, I + 1>(source, args..., source->template prop_at<I>());
                }
            }
        }

        template <typename spec_t>
        constexpr auto as_const(spec_t, auto new_const_value) const
        {
            using new_t = replace_with_const<spec_t{}, new_const_value>;
            return as_const_impl<new_t>(this);
        }

        constexpr auto set(is_tag_spec auto target_spec, auto new_value) const
        {
            return transform(
                [](auto s)
                {
                    return s;
                },
                [&](auto value, auto spec)
                {
                    if constexpr (target_spec.tag == spec.tag)
                    {
                        return new_value;
                    }
                    else
                    {
                        return value;
                    }
                });
        }
    };

    template <typename... property_types_t>
    static constexpr auto make_impl(property_types_t... values)
    {
        return instance<property_types_t...>{ values... };
    }

    template <typename... values_t>
    static constexpr auto make(values_t... values)
    {
        return make_impl<decltype(property_specs_t::make(values))...>(fwd(values)...);
    }

    template <typename value_t>
        requires(sizeof...(property_specs_t) != 1)
    static constexpr auto make(value_t&& value)
    {
        using decated_t = std::remove_cvref_t<value_t>;
        using subtypes  = decated_t::subtypes;

        return [&]<size_t... index>(std::index_sequence<index...>)
        {
            return make(value.template prop_at<index>()...);
        }(std::make_index_sequence<std::tuple_size_v<subtypes>>{});
    }
};

constexpr auto make_properties(is_tag_spec auto... specs)
{
    return properties_spec<no_mixin, property<specs>...>{};
}

constexpr auto make_properties(is_mixin_option auto mixin, is_tag_spec auto... specs)
{
    return properties_spec<mixin, property<specs>...>{};
}

template <auto... Values>
using properties = decltype(make_properties(Values...));

template <typename Base>
struct mixin : Base
{
};

} // namespace detail

using detail::mixin;
using detail::properties;
using detail::property;

} // namespace crv
