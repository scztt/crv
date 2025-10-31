#pragma once

#include <graph/digraph.hpp>
#include <graph/graph_processing.hpp>
#include <interpolation.hpp>
#include <util/apply.hpp>

#include <iostream>
#include <string>

namespace phs::nodes
{

using namespace digraph;

// Define cursor_input_tag here so users don't need to
struct cursor_input_tag
{
};

template <auto tag, auto description>
struct cursor_output_tag
{
    static constexpr auto desc = description;
};

// Helper to check if something is a node (has .id and .input_count)
template <typename T>
concept is_node = requires(T t) {
    { t.id };
    { t.input_count };
};

// Binary operation helpers - use digraph's operators instead
// The digraph namespace already provides operators for CNode types

// Input token wrapper for indexed inputs
template <size_t I>
constexpr auto input()
{
    return make_node(input_token<I>{});
}

// Named input wrapper
template <typename TagSpec>
constexpr auto input(TagSpec spec)
{
    return make_node(spec);
}

// Position input wrapper - no arguments needed
constexpr auto cursor()
{
    return make_node(cursor_input_tag{});
}

constexpr auto output_cursor(auto)
{
    return make_node(cursor_input_tag{});
}

// Define generic operations inline
namespace ops
{

template <size_t out_rows, size_t out_cols>
constexpr auto load = [](auto obj, auto cursor)
{
    constexpr auto r = unwrap_value(cursor[props::rows]);
    constexpr auto c = unwrap_value(cursor[props::cols]);

    static_assert(r == out_rows, "Row count mismatch in load operation");
    static_assert(c == out_cols, "Column count mismatch in load operation");

    // @TODO temporarily clip sizes, but fix this later with numeric constraints...
    auto row_offset = apply::clip(cursor[props::row_offset], 0, obj.rows() - out_rows);
    auto col_offset = apply::clip(cursor[props::col_offset], 0, obj.cols() - out_cols);

    return obj.template load_simd<r, c>(row_offset, col_offset);
};

constexpr auto load_n = [](auto obj, auto rows, auto cols)
{
    constexpr auto row_count = unwrap_value(rows).rows;
    constexpr auto col_count = unwrap_value(cols).cols;
    using value_t            = std::remove_cv_t<decltype(obj.load_scalar(0, 0))>;
    using result_t           = simd::block<value_t, row_count, col_count, axis::row>;

    auto row_offset = math::clamp(rows, cv<0>, obj.rows() - row_count);
    auto col_offset = math::clamp(cols, cv<0>, obj.cols() - col_count);

    return obj.load_scalar(row_offset, col_offset);
    // return iterated_make<result_t, row_count, col_count>(
    //     [&]<size_t r, size_t c>()
    //     {
    //         // @TODO handle clipping with numeric constraints later
    //         return obj.load_scalar(unwrap_value(row_offset)[r, c], unwrap_value(col_offset)[r, c]);
    //     });
};

} // namespace ops

template <auto options>
struct load_op
{
    template <typename... Args>
    constexpr auto operator()(Args&&... args) const
    {
        constexpr auto rows = options[props::rows];
        constexpr auto cols = options[props::cols];
        return ops::load<rows, cols>(std::forward<Args>(args)...);
    }
};

// Load operation wrapper
constexpr auto load(auto... args)
{
    return make_node(node_with_options<load_op>{}, make_node(std::forward<decltype(args)>(args))...);
}

constexpr auto load_n(auto memory, auto rows, auto cols)
{
    return make_node(ops::load_n, make_node(memory), make_node(rows), make_node(cols));
}

template <auto options, interpolation::method method_v>
struct interpolated_load_op
{
    template <typename... Args>
    constexpr auto operator()(Args&&... args) const
    {
        constexpr auto rows = options[props::rows];
        constexpr auto cols = options[props::cols];
        return interpolation::interpolated_load<rows, cols, method_v>(std::forward<Args>(args)...);
    }
};

template <interpolation::method method_v = interpolation::method::linear>
constexpr auto interpolated_load(auto... args)
{
    return make_node(node_with_options<interpolated_load_op, method_v>{}, make_node(std::forward<decltype(args)>(args))...);
}

template <auto rows, auto cols>
constexpr auto bilinear_fold(auto values, auto row_fracs, auto col_fracs)
{
    constexpr auto fold = [](auto values, auto row_fracs, auto col_fracs)
    {
        using result_t = std::remove_cvref_t<decltype(values[0, 0])>;

        return interpolation::bilinear_fold<result_t, rows, cols, axis::col>(values, row_fracs, col_fracs);
    };

    return make_node(fold, make_node(values), make_node(row_fracs), make_node(col_fracs));
};

// Property accessor node - takes a tag_spec and returns value[spec]
// For span types, returns a simd::block with the appropriate axis
template <auto Spec>
struct property_accessor_op
{
    template <typename T>
    constexpr auto operator()(T const& value) const
    {
        return value[Spec];
    }
};

template <typename spec_t>
constexpr auto property(auto input, spec_t)
{
    return make_node(property_accessor_op<spec_t{}>{}, make_node(input));
}

template <typename prop_t>
constexpr auto split_properties(auto input)
{
    return std::apply(
        [&](auto... specs)
        {
            return std::make_tuple(property(input, specs)...);
        },
        prop_t::specs);
}

template <typename T>
constexpr auto cast(auto value)
{
    return make_node(apply::cast<T>, make_node(value));
}

constexpr auto clip(auto value, auto min_val, auto max_val)
{
    return make_node(apply::clip, make_node(value), make_node(min_val), make_node(max_val));
}

constexpr auto linlin(auto value, auto in_lo, auto in_hi, auto out_lo, auto out_hi)
{
    return make_node(math::linlin, make_node(value), make_node(in_lo), make_node(in_hi), make_node(out_lo), make_node(out_hi));
}

namespace detail
{

auto partition_collect_times(auto end_time, auto node, auto... others)
{
    if constexpr (sizeof...(others) == 0)
    {
        static_assert(false && "Not enough values provided");
    }
    else if constexpr (sizeof...(others) == 1)
    {
        return std::tuple{};
    }
    else
    {
        return std::tuple_cat(std::tuple{ end_time }, collect_times(others...));
    }
}

auto partition_collect_parts(auto end_time, auto node, auto... others)
{
    if constexpr (sizeof...(others) == 0)
    {
        static_assert(false && "Not enough values provided");
    }
    else if constexpr (sizeof...(others) == 1)
    {
        return std::tuple{};
    }
    else
    {
        return std::tuple_cat(std::tuple{ make_node(node) }, collect_times(others...));
    }
}

}; // namespace detail

constexpr auto partition(auto... times_and_nodes)
{
    constexpr auto times = detail::partition_collect_times(times_and_nodes...);
    constexpr auto nodes = detail::partition_collect_parts(times_and_nodes...);
}

template <typename t, axis axis_v = axis::col>
constexpr auto steps(auto start, auto step, auto count)
{
    return make_node(
        [](auto start_val, auto step_val, auto count)
        {
            constexpr size_t c = unwrap_value(count);
            if constexpr (axis_v == axis::row)
            {
                t start = start_val;
                return interpolation::steps_row<t, c, 1>(start_val, step_val);
            }
            else
            {
                t start = start_val;
                t step  = step_val;
                return interpolation::steps_col<t, 1, c>(start_val, step_val);
            }
        },
        make_node(start),
        make_node(step),
        make_node(count));
}

constexpr auto compute_interpolation_indices(auto row_positions, auto col_positions)
{
    // static_assert(row_positions.rows == col_positions.rows, "Row positions must be a column vector and column positions must be a row vector.");
    // static_assert(row_positions.cols == col_positions.cols, "Row positions must be a column vector and column positions must be a row vector.");

    return make_node(
        apply_values<[](auto row_positions, auto col_positions)
                     {
                         auto result = interpolation::compute_interpolation_indices<row_positions.rows, col_positions.cols, axis::col>(row_positions, col_positions);
                         //  static_assert(std::get<0>(result).rows == row_positions.rows, "Result must have 4 components");
                         //  static_assert(std::get<0>(result).cols == col_positions.cols, "Result must have 4 columns");
                         return result;
                     }>,
        make_node(row_positions),
        make_node(col_positions));
}

template <size_t N>
constexpr auto decompose(auto node)
{
    return iterated<N>(
        []<size_t... Is>(auto node)
        {
            return std::tuple{ make_node(
                []<typename T>(T const& val)
                {
                    return std::get<Is>(val);
                },
                make_node(node))... };
        })(node);
}

template <typename prop_t>
constexpr auto as_properties(auto... inputs)
{
    constexpr auto make_func = [](auto... args)
    {
        return prop_t::make(std::forward<decltype(args)>(args)...);
    };
    return make_node(make_func, make_node(inputs)...);
}

// Polynomial evaluation node using Horner's method
// coefficients are in order: c_0, c_1, c_2, ...
// So polynomial(x, a, b, c) evaluates a + bx + cx^2
template <typename... Coeffs>
struct polynomial_op
{
    template <typename T, typename... CoefTypes>
    constexpr auto operator()(T x_val, CoefTypes... coefs) const
    {
        using base_t = std::remove_cvref_t<T>;
        // Check if this is a simd::block by checking for the axis member type
        if constexpr (requires { typename base_t::axis_t; })
        {
            // Apply polynomial element-wise to simd::block
            using result_t = base_t;
            using elem_t   = typename base_t::value_type;
            simd::vector<elem_t, base_t::size> result;
            for (size_t i = 0; i < base_t::size; ++i)
            {
                elem_t res   = elem_t{ 0 };
                elem_t x_pow = elem_t{ 1 };
                elem_t x     = x_val.value[i];
                ((res += coefs * x_pow, x_pow *= x), ...);
                result[i] = res;
            }
            return result_t(result);
        }
        else
        {
            // Simple polynomial evaluation for scalars
            using elem_t  = T;
            elem_t result = elem_t{ 0 };
            elem_t x_pow  = elem_t{ 1 };
            ((result += coefs * x_pow, x_pow *= x_val), ...);
            return result;
        }
    }
};

template <typename... Coeffs>
constexpr auto polynomial(auto x, Coeffs... coefficients)
{
    constexpr auto apply = apply_values<polynomial_op<Coeffs...>{}>;
    return make_node(apply, x, make_node(coefficients)...);
}

// Basic trig nodes - handle both scalar and simd::block inputs
constexpr auto sin_op = [](auto val)
{
    using base_t = std::remove_cvref_t<decltype(unwrap_value(val))>;
    // Check if this is a simd::block by checking for the axis member type
    if constexpr (simd::is_block<base_t>)
    {
        return apply_values<[](auto v)
                            {
                                return simd::for_each(
                                    [](auto v)
                                    {
                                        return std::sin(v);
                                    },
                                    v);
                            }>(val);
    }
    else
    {
        return apply_values<[](auto v)
                            {
                                return std::sin(v);
                            }>(val);
    }
};

constexpr auto sin(auto x)
{
    return make_node(apply_values<sin_op>, make_node(x));
}

struct cos_op
{
    template <typename T>
    constexpr auto operator()(T val) const
    {
        using base_t = std::remove_cvref_t<T>;
        // Check if this is a simd::block by checking for the axis member type
        if constexpr (requires { typename base_t::axis_t; })
        {
            // Apply cos element-wise to simd::block
            using result_t      = base_t;
            constexpr auto size = base_t::rows * base_t::cols;
            simd::vector<typename base_t::value_type, size> result;
            for (size_t i = 0; i < size; ++i)
            {
                result[i] = std::cos(val.value[i]);
            }
            return result_t(result);
        }
        else
        {
            return std::cos(val);
        }
    }
};

constexpr auto cos(auto x)
{
    return make_node(cos_op{}, make_node(x));
}

constexpr auto print(auto input, std::string label)
{
    return make_node(
        [&](auto value)
        {
            std::cout << label << " ->> " << unwrap_value(value) << std::endl;
            return value;
        },
        make_node(input));
}

constexpr auto span_values(auto span)
{
    return make_node(
        [](auto span_val)
        {
            using base_t = std::remove_cvref_t<decltype(span_val)>;
            // Check if this is a span type
            if constexpr (is_row_span<base_t>)
            {
                auto rows    = span_val[props::rows];
                auto offset  = span_val[props::row_offset];
                using elem_t = unwrapped_type<decltype(offset)>;

                static_assert(is_cv_any<decltype(rows)>, "Row span size must be compile-time constant");
                constexpr auto base_val = simd::steps_v<elem_t, unwrap_value(rows)>;
                using result_t          = simd::block<elem_t, unwrap_value(rows), 1, axis::col>;

                constexpr auto add = [](auto base, auto offset) -> result_t
                {
                    return result_t(base + offset);
                };

                return apply_values<add>(base_val, offset);
            }
            else if constexpr (is_col_span<base_t>)
            {
                auto cols    = span_val[props::cols];
                auto offset  = span_val[props::col_offset];
                using elem_t = unwrapped_type<decltype(offset)>;

                static_assert(is_cv_any<decltype(cols)>, "Col span size must be compile-time constant");
                constexpr auto base_val = simd::steps_v<elem_t, unwrap_value(cols)>;
                using result_t          = simd::block<elem_t, 1, unwrap_value(cols), axis::col>;

                constexpr auto add = [](auto base, auto offset) -> result_t
                {
                    return result_t(base + offset);
                };

                return apply_values<add>(base_val, offset);
            }
            else
            {
                throw std::runtime_error("span_values called on non-span type");
            }
        },
        span);
}

struct tan_op
{
    template <typename T>
    constexpr auto operator()(T val) const
    {
        using base_t = std::remove_cvref_t<T>;
        // Check if this is a simd::block by checking for the axis member type
        if constexpr (requires { typename base_t::axis_t; })
        {
            // Apply tan element-wise to simd::block
            using result_t      = base_t;
            constexpr auto size = base_t::rows * base_t::cols;
            simd::vector<typename base_t::value_type, size> result;
            for (size_t i = 0; i < size; ++i)
            {
                result[i] = std::tan(val.value[i]);
            }
            return result_t(result);
        }
        else
        {
            return std::tan(val);
        }
    } // namespace nodes
};

constexpr auto tan(auto x)
{
    return make_node(tan_op{}, make_node(x));
}

// Constant node helper
template <auto Value>
constexpr auto constant()
{
    return make_node(_cv<Value>);
}

// Constant node for runtime values
template <typename T>
constexpr auto constant(T&& value)
{
    return make_node(std::forward<T>(value));
}

// Pi constant
constexpr auto pi()
{
    constexpr double PI = 3.14159265358979323846;
    return make_node(_cv<PI>);
}

} // namespace phs::nodes