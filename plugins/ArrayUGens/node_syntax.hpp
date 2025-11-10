#pragma once

#include "graph_helpers.hpp"
#include "hoist.hpp"
#include "simd/block.hpp"
#include <graph/digraph.hpp>
#include <graph/graph_processing.hpp>
#include <interpolation.hpp>
#include <span>
#include <type_traits>
#include <util/apply.hpp>

#include <iostream>
#include <string>

namespace phs
{
template <size_t rows, size_t cols, typename inputs_tuple_t>
struct graph_visitor;
}

namespace phs::nodes
{

using namespace digraph;

// Define cursor_input_tag here so users don't need to
struct cursor_input_tag
{
};

template <typename T>
concept is_cursor_input_tag = std::is_same_v<std::remove_cvref_t<T>, nodes::cursor_input_tag>;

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

template <interpolation::method method_v>
struct interpolated_load_op
{
    template <auto options>
    struct node
    {
        template <typename... Args>
        constexpr auto operator()(Args&&... args) const
        {
            constexpr auto rows = options[props::rows];
            constexpr auto cols = options[props::cols];
            return interpolation::interpolated_load<rows, cols, method_v>(std::forward<Args>(args)...);
        }
    };
};

template <interpolation::method method_v = interpolation::method::linear>
constexpr auto interpolated_load(auto... args)
{
    return make_node(node_with_options<interpolated_load_op<method_v>::template node>{}, make_node(std::forward<decltype(args)>(args))...);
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

template <auto... specs>
struct property_setter_op
{
    template <u32 idx>
    constexpr auto recursive_set(auto value) const
    {
        if constexpr (idx == sizeof...(specs))
        {
            return value;
        }
        else
        {
            constexpr auto spec = std::get<idx>(std::tuple{ specs... });
            return recursive_set<idx + 1>(value.set(spec, std::get<idx + 1>(std::tuple{ specs... })));
        }
    }

    template <typename T>
    constexpr auto operator()(T const& value, auto&&... new_values) const
    {
        return recursive_set<0>(value);
    }
};

template <typename spec_t>
constexpr auto property(auto input, spec_t)
{
    return make_node(property_accessor_op<spec_t{}>{}, make_node(input));
}

constexpr auto set_properties(auto input, auto... pairs)
{
    return iterated<sizeof...(pairs) / 2>(
        [&]<size_t... idx>()
        {
            auto op = property_setter_op<decltype(pairs...[idx * 2]){}...>{};
            return make_node(op, make_node(input), make_node(pairs...[idx * 2 + 1])...);
        })();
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

struct partition_op
{
    // @TODO this is O(size-of-end_indices) - but normally we would run this incrementally
    // so we would only need to do a single "have we passed the last end index" check each time
    static constexpr auto find_span(auto const& index, auto const&... spans)
    {
        size_t current_end = 0;
        size_t span_index  = 0;
        ((index < (current_end += spans) ? false : (++span_index, false)), ...);
        return span_index;
    }

    auto operator()(auto&& value, auto&&... span_values) const
    {
        return find_span(value, span_values...);
    };
};

} // namespace detail

constexpr auto partition(auto... spans)
{
    return [spans...](auto value)
    {
        return make_node(detail::partition_op{}, make_node(value), make_node(spans)...);
    };
}

namespace detail
{

template <typename output_node_t>
struct subgraph_op
{
    output_node_t proto_graph;

    constexpr auto id() const
    {
        return proto_graph.id;
    }

    template <typename... args_t>
    constexpr auto operator()(auto&& cursor, args_t&&... inputs) const
    {
        auto inputs_tuple = std::tuple{ fwd(inputs)... };
        auto rows         = cursor[props::rows];
        auto cols         = cursor[props::cols];

        auto graph = make_graph(proto_graph);
        auto visitor =
            graph_visitor<rows, cols, decltype(inputs_tuple)>{ move(inputs_tuple), cursor[props::row_offset], cursor[props::col_offset] };
        return digraph::visit_map(visitor, graph);
    }
};

template <typename coerced_resut_t, typename... output_nodes_t>
struct subgraph_switch_op
{
    std::tuple<output_nodes_t...> proto_graphs;

    constexpr auto id() const
    {
        return std::apply(
            [](auto&&... graphs)
            {
                return cv_hash_fold(graphs.id...);
            },
            proto_graphs);
    }

    template <typename... args_t>
    constexpr auto operator()(size_t index, auto&& cursor, args_t&&... inputs) const
    {
        auto inputs_tuple = std::tuple{ fwd(inputs)... };
        auto rows         = cursor[props::rows];
        auto cols         = cursor[props::cols];

        // @TODO: We need a way to normalize trivially different types across each of the different graphs...
        return hoist::integer_hoist<sizeof...(output_nodes_t)>(
            index,
            [&]<u32 idx>()
            {
                auto graph   = make_graph(std::get<idx>(proto_graphs));
                auto visitor = graph_visitor<rows, cols, decltype(inputs_tuple)>{ move(inputs_tuple), cursor[props::row_offset],
                                                                                  cursor[props::col_offset] };
                if constexpr (std::is_void_v<coerced_resut_t>)
                {
                    return digraph::visit_fold(visitor, graph);
                }
                else
                {
                    return static_cast<coerced_resut_t>(digraph::visit_fold(visitor, graph));
                }
            });
    }
};

} // namespace detail

constexpr auto subgraph(auto cursor, auto graph)
{
    auto op = detail::subgraph_op{ graph };

    return [op = move(op), cursor](auto... inputs)
    {
        return make_node(move(op), make_node(cursor), make_node(fwd(inputs))...);
    };
}

template <typename coerced_resut_t = void>
constexpr auto subgraph_switch(auto index, auto cursor, auto... output_nodes)
{
    auto ops =
        detail::subgraph_switch_op<coerced_resut_t, std::remove_cvref_t<decltype(output_nodes)>...>{ std::make_tuple(output_nodes...) };

    return [ops = move(ops), index, cursor]()
    {
        return make_node(ops, make_node(index), make_node(cursor));
    };
}

template <typename _t, axis axis_v = axis::col>
constexpr auto steps(auto start, auto step, auto count)
{
    return make_node(
        [](auto start_val, auto step_val, auto count)
        {
            constexpr size_t c = unwrap_value(count);
            if constexpr (axis_v == axis::row)
            {
                return interpolation::steps_row<_t, c, 1>(start_val, step_val);
            }
            else
            {
                return interpolation::steps_col<_t, 1, c>(start_val, step_val);
            }
        },
        make_node(start), make_node(step), make_node(count));
}

constexpr auto compute_interpolation_indices(auto row_positions, auto col_positions)
{
    // static_assert(row_positions.rows == col_positions.rows, "Row positions must be a column vector and column positions must be a row
    // vector."); static_assert(row_positions.cols == col_positions.cols, "Row positions must be a column vector and column positions must
    // be a row vector.");

    return make_node(
        apply_values<[](auto row_positions, auto col_positions)
                     {
                         auto result = interpolation::compute_interpolation_indices<row_positions.rows, col_positions.cols, axis::col>(
                             row_positions, col_positions);
                         //  static_assert(std::get<0>(result).rows == row_positions.rows, "Result must have 4 components");
                         //  static_assert(std::get<0>(result).cols == col_positions.cols, "Result must have 4 columns");
                         return result;
                     }>,
        make_node(row_positions), make_node(col_positions));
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

constexpr auto mul_add_coefs_rest(auto accum, auto x_val, auto coef, auto... coefs)
{
    auto result = accum * x_val + coef;
    if constexpr (sizeof...(coefs) == 0)
    {
        return result;
    }
    else
    {
        return mul_add_coefs_rest(result, x_val, coefs...);
    }
}

constexpr auto mul_add_coefs(auto x_val, auto coef, auto... coefs)
{
    auto result = coef;
    if constexpr (sizeof...(coefs) == 0)
    {
        return result;
    }
    else
    {
        return mul_add_coefs_rest(result, x_val, coefs...);
    }
}

template <typename... coeffs_t>
struct polynomial_op
{
    constexpr auto operator()(auto x_val, auto... coefs) const
    {
        using base_t = std::remove_cvref_t<decltype(unwrap_value(x_val))>;

        auto result = mul_add_coefs(x_val, coefs...);
        return result;
    }
};

template <typename... coeffs_t>
constexpr auto polynomial(auto x, coeffs_t... coefficients)
{
    // Reverse coefficient order so that first coeff is highest degree
    return make_node(polynomial_op<coeffs_t...>{}, x, make_node(coefficients)...);
}

// Basic trig nodes - handle both scalar and simd::block inputs
template <math::sin_algo algo = math::sin_algo::pure>
constexpr auto sin_op = [](auto val)
{
    if constexpr (simd::is_block<decltype(unwrap_value(val))>)
    {
        constexpr auto f = [](auto v)
        {
            return simd::for_each(
                [](auto v)
                {
                    return math::sin(v);
                },
                v);
        };
        return apply_values<f>(val);
    }
    else
    {
        return math::sin(val);
    }
};

template <math::sin_algo algo = math::sin_algo::pure>
constexpr auto sin(auto x)
{
    return make_node(sin_op<algo>, make_node(x));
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