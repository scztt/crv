#include <compile_time_values.hpp>
#include <compile_time_values_impl.hpp>

using namespace phs;

template <typename storage_t, storage_t value>
struct constant_value
{
    using value_t = storage_t;

    static constexpr bool is_constant  = true;
    static constexpr auto static_value = value;

    constexpr operator value_t() const
    {
        return get();
    }

    constexpr auto get() const -> auto&
    {
        return static_value;
    }
};

// applicative
template <auto func, typename... args_t>
constexpr auto apply_with_func(args_t&&... args)
{
    using result_type = std::remove_cvref_t<decltype(typed_invoke<unwrapped_type<args_t>...>::call(func, unwrap_value(args)...))>;

    if constexpr (RESULT_IS_CONSTEXPR(func, unwrap_value(args)...))
    {
        // All arguments are constant - evaluate at compile time
        constexpr auto result = typed_invoke<unwrapped_type<args_t>...>::call(func, unwrap_value(args)...);
        if constexpr (is_cv_any<decltype(result)>)
        {
            return result;
        }
        else
        {
            return constant_value<result_type, unwrap_value(result)>{};
        }
    }
    else if constexpr ((is_crv_any<args_t> || ...))
    {
        // At least one argument is a c_value, so we want to return a c_value
        const auto result = typed_invoke<unwrapped_type<args_t>...>::call(func, unwrap_value(args)...);
        if constexpr (is_crv_any<decltype(result)>)
        {
            return result;
        }
        else
        {
            return make_c_value(unwrap_value(result));
        }
    }
    else
    {
        // NO values are c_values, so we just keep the "raw" value.
        return func(std::forward<decltype(args)>(args)...);
    }
}

template <auto function, typename... args_t>
auto apply_with_func(args_t&&... args)
{
    if constexpr (/* all constant_values or all is constexpr) */)
    {
        constexpr auto result = func(args...);

        if constexpr (is_cv_any<decltype(result)>)
        {
            return result;
        }
        else
        {
            return constant_value<decltype(result), result>;
        }
    }
    else if /*...*/
    {
    }
};

struct values
{
    float freq;
    float amp;
};

auto params = cv<values{ 440.0f, 0.5f }>;

template <is_crv<float> freq_t, is_crv<float> amp_t>
struct values
{
    freq_t freq;
    amp_t amp;
};

namespace props
{
constexpr auto freq  = tag_spec{ type_code_v<double>, options{ tag_v<struct freq_tag> } };
constexpr auto amp   = tag_spec{ type_code_v<double>, options{ tag_v<struct amp_tag> } };
constexpr auto input = tag_spec{ type_code_v<block_memory<double>>, options{ tag_v<struct input_tag> } };
}; // namespace props

template <typename... property_specs_t>
struct properties_spec
{
    static constexpr auto specs = std::tuple<property_specs_t...>{};

    template <typename... property_instances_t>
    struct instance : property_instances_t...
    {
        using subtypes = std::tuple<property_instances_t...>;

        template <typename spec_t>
        constexpr auto prop(spec_t spec) const -> decltype(auto)
        {
            constexpr auto index = matching_spec_index(spec, specs);
            using detected_t     = std::tuple_element_t<index, subtypes>;

            static_assert(static_assert_extra_info<!std::is_void_v<detected_t>, spec_t>, "Property not found in subtypes.");
            static_assert(static_assert_extra_info<!std::is_void_v<detected_t>, decltype(property_specs_t::spec)...>, "Valid tags are...");

            return static_cast<detected_t const&>(*this);
        }

        template <typename spec_t>
        constexpr auto operator[](spec_t spec) const -> decltype(auto)
        {
            return this->prop(spec);
        };
    };
};

template <is_tag_spec auto spec_v>
struct property
{
    using storage_t = decltype(spec_v)::storage;
    using mixins_t  = decltype(spec_v.options.mixins());

    template <is_crv<storage_t> value_t>
    struct instance : value_t, mixin_all_tuple<mixins_t>::template mixin<instance<value_t>>
    {
    }
};

template <typename derived_t>
struct size_accessor_mixin
{
    auto rows(this derived_t const& derived)
    {
        return derived[props::rows];
    }

    auto cols(this derived_t const& derived)
    {
        return derived[props::rows];
    }
};

struct props_example
{
    template <typename spec_t>
    constexpr auto operator[](spec_t spec) const -> decltype(auto)
    {
        constexpr auto index = matching_spec_index(spec, specs);
        using detected_t     = std::tuple_element_t<index, subtypes>;

        return static_cast<detected_t const&>(*this);
    }

}

using inputs_t = properties<props::input, props::freq, props::amp, props::waveform>;

constexpr auto amp_hoist      = hoist::values<props::rows, 0.0, 1.0>{};
constexpr auto waveform_hoist = hoist::values<props::waveform, sine, tri, saw, square>{};

auto process_hoisted = hoist::hoisted(
    [](auto inputs)
    {
        return amplitude_modulation(inputs[props::input], inputs[props::freq], inputs[props::amp], inputs[props::waveform]);
    },
    amp_hoist, waveform_hoist);

auto inputs = inputs_t{ buffer, freq, amp, waveform };
auto result = process_hoisted(inputs);

// clang-format off
// what does it do? ideally...
switch (waveform)
{
    case sine:
        if (amp == 0.0) return func_1();
        if (amp == 1.0) return func_2();
        func(3);
    case tri:
        if (amp == 0.0) return func_1();
        if (amp == 1.0) return func_2();
        func(3);
    // ...
}
// clang-format on

constexpr auto hoisted(auto function, auto replacement, auto... replacements)
{
    if constexpr (sizeof...(replacements) == 0)
    {
        return [=](auto properties)
        {
            return detail::hoist_one_impl(function, properties, replacement);
        };
    }
    else
    {
        return [=](auto properties)
        {
            return hoisted(
                [=](auto new_properties)
                {
                    return detail::hoist_one_impl(function, new_properties, replacement);
                },
                replacements...)(properties);
        };
    }
}

constexpr auto hoist_one_impl(auto&& function, auto&& properties, auto replacement)
{
    if constexpr (is_cv_any<decltype(properties[replacement.spec])>)
    {
        return function(fwd(properties));
    }
    else
    {
        auto&& value = properties[replacement.spec].get();
        return replacement.template hoist<as_const>(fwd(value), fwd(function), fwd(properties), replacement.spec);
    }
};

template <template <auto> typename func_t, auto hoist_value, auto... remaining_values, class runtime_value_t, class... args_t>
constexpr auto hoist_base_noswitch(runtime_value_t value, args_t&&... args)
{
    if (value == hoist_value)
    {
        return func_t<hoist_value>{}(std::forward<args_t>(args)...);
    }
    else
    {
        if constexpr (sizeof...(remaining_values) == 0)
        {
            return func_t<no_hoist{}>{}(std::forward<args_t>(args)...);
        }
        else
        {
            return hoist_base_noswitch<func_t, remaining_values...>(value, std::forward<args_t>(args)...);
        }
    }
}

constexpr auto make_node(auto value, auto... inputs)
{
    const auto node_id = cv_hash_fold(make_instance_id(value), make_instance_id(inputs)...);

    const auto created_node = node{ value, make_instance_id(inputs)... };

    constexpr auto writer_instance = writer<created_node.id, decltype(created_node)>{};

    return created_node;

    // if constexpr (is_cv_any<decltype(node.id)> || VALID_AS_TEMPLATE_ARGUMENT(node.id))
    // {
    //     constexpr auto writer_instance = writer<unwrap_value(node.id), decltype(node)>{};
    //     (void)writer_instance;
    //     return node;
    // }
    // else
    // {
    //     return node; // NO LONGER CONSTEXPR!
    // }
}

template <auto id>
struct counter
{
    using tag = counter;
    struct generator
    {
        friend consteval auto is_defined(tag)
        {
            return true;
        }
    };
    friend consteval auto is_defined(tag);

    template <typename tag_t = tag, auto = is_defined(tag_t{})>
    static consteval auto exists(auto)
    {
        return true;
    }
    static consteval auto exists(...)
    {
        return generator(), false;
    }
};

template <typename T, auto Id = int{}>
consteval auto unique_id() -> u64
{
    if constexpr (counter<Id>::exists(Id))
    {
        return unique_id<T, Id + 1>();
    }
    else
    {
        return Id;
    }
}

using uid = decltype(unique_id<void>());

constexpr auto A = make_node(cv<1>);
constexpr auto B = make_node(add_op, A, cv<10>);
constexpr auto C = make_node(mul_op, A, cv<10>);
constexpr auto D = make_node(divide_op, B, C);

constexpr auto graph = make_graph(D);

// #1 Describe the output
template <is_tag_spec auto spec_v>
struct feed_output
{
    static constexpr auto spec = spec;
};

// #2 integrate into our graph
using inputs_t  = properties<props::freq, props::decay, props::feed>;
using outputs_t = properties<props::signal, props::feed>;

namespace n = node;

auto delay_time = cv<1.0> / n::input(props::freq);
auto t60_decay  = n::pow(cv<10>, cv<-3>* delay_time / n::input(props::decay));
auto feedback   = (n::input(props::feed) * t60_decay) >> n::one_pole(_in) >> n::delay(_in, delay_time);

auto impulse = nodes::impulse(nodes::input(props::freq));
auto signal  = impulse + feedback_in;

auto output = outputs_t::make{ signal, signal };
auto graph  = make_graph(output);

// #3 process the graph
auto inputs          = inputs_t::make(freq, previous_state[props::feed]);
auto [result, state] = visit_fold_stateful(visitor, graph, previous_state);

template <typename T, size_t rows_v, size_t cols_v, axis axis_v>
struct block
{
    simd::vector<T, rows_v * cols_v> data;
};

template <typename derived_t>
struct block_memory
{
    template <size_t result_rows, size_t result_cols, axis result_axis = axis::col>
    constexpr auto load_block(T* ptr, auto row_offset, auto col_offset) const -> simd::block<T, result_rows, result_cols, result_axis>;
};