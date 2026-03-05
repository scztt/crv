#pragma once

#include <crv/compile_time_values_impl.hpp>
#include <crv/graph/digraph.hpp>
#include <crv/graph/graph_processing.hpp>
#include <crv/graph_pipe.hpp>
#include <crv/hoist.hpp>
#include <crv/interpolation.hpp>
#include <crv/simd/block.hpp>
#include <crv/util/apply.hpp>

#include <iostream>
#include <string>
#include <type_traits>

namespace crv
{
template <size_t rows, size_t cols, typename inputs_tuple_t>
struct graph_visitor;
}

namespace crv::nodes
{

using namespace digraph;
using graph_pipe::make_deferrable;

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

constexpr auto in_range = make_deferrable(
    [](auto value, auto min, auto max)
    {
        return make_node(
            [](auto value, auto min, auto max) -> std::remove_cvref_t<decltype(value)>
            {
                return (value >= min) * (value <= max);
            },
            make_node(value), make_node(min), make_node(max));
    });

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

// Unclamped variant: caller guarantees indices are in bounds (e.g. by pre-clamping float positions)
constexpr auto load_n_unclamped = [](auto obj, auto rows, auto cols)
{
    return obj.load_scalar(rows, cols);
};

} // namespace ops

template <auto options>
struct load_op
{
    constexpr auto operator()(auto&&... args) const
    {
        constexpr auto rows = options[props::rows];
        constexpr auto cols = options[props::cols];
        return ops::load<rows, cols>(fwd(args)...);
    }
};

// Load operation wrapper
constexpr auto load(auto&&... args)
{
    return make_node(node_with_options<load_op>{}, make_node(fwd(args))...);
}

constexpr auto load_n = make_deferrable(
    [](auto memory, auto rows, auto cols)
    {
        return make_node(ops::load_n, make_node(memory), make_node(rows), make_node(cols));
    });

constexpr auto load_n_unclamped = make_deferrable(
    [](auto memory, auto rows, auto cols)
    {
        return make_node(ops::load_n_unclamped, make_node(memory), make_node(rows), make_node(cols));
    });

template <interpolation::method method_v>
struct interpolated_load_op
{
    template <auto options>
    struct node
    {
        constexpr auto operator()(auto&&... args) const
        {
            constexpr auto rows = options[props::rows];
            constexpr auto cols = options[props::cols];
            return interpolation::interpolated_load<rows, cols, method_v>(fwd(args)...);
        }
    };
};

template <interpolation::method method_v = interpolation::method::linear>
constexpr auto interpolated_load(auto&&... args)
{
    return make_node(node_with_options<interpolated_load_op<method_v>::template node>{}, make_node(fwd(args))...);
}

constexpr auto bilinear_fold = make_deferrable(
    [](auto values, auto row_fracs, auto col_fracs, is_cv_any auto rows, is_cv_any auto cols)
    {
        constexpr auto fold = [](auto values, auto row_fracs, auto col_fracs, auto rows, auto cols)
        {
            using result_t = std::remove_cvref_t<decltype(values[0, 0])>;

            return interpolation::bilinear_fold<result_t, rows, cols, axis::col>(values, row_fracs, col_fracs);
        };

        return make_node(fold, make_node(values), make_node(row_fracs), make_node(col_fracs), make_node(rows), make_node(cols));
    });

// ── Generalized N-tap interpolation node wrappers ──

constexpr auto replicate_Nx = make_deferrable(
    [](auto node, is_cv_any auto N)
    {
        return make_node(
            [](auto val, auto N)
            {
                return apply_values<[](auto val)
                                    {
                                        return interpolation::replicate_Nx<decltype(N){}>(val);
                                    }>(val);
            },
            make_node(node), make_node(N));
    });

constexpr auto extract_every_Nth = make_deferrable(
    [](auto node, is_cv_any auto N, is_cv_any auto offset)
    {
        return make_node(
            [](auto val, auto N, auto offset)
            {
                return interpolation::extract_every_Nth<decltype(N){}, decltype(offset){}>(val);
            },
            make_node(node), make_node(N), make_node(offset));
    });

constexpr auto stack_Nx = make_deferrable(
    [](is_cv_any auto N, auto... nodes)
    {
        constexpr auto op = [](auto N, auto... blocks)
        {
            return interpolation::stack_Nx<decltype(N){}>(std::array{ blocks... });
        };
        return make_node(op, make_node(N), make_node(nodes)...);
    });

constexpr auto compute_interp_indices_1d = make_deferrable(
    [](auto positions, is_cv_any auto mode)
    {
        return make_node(
            [](auto positions, auto mode)
            {
                constexpr auto m = decltype(mode){};
                return interpolation::compute_interp_indices_1d<m, unwrap_value(positions).rows, unwrap_value(positions).cols, axis::col>(
                    unwrap_value(positions));
            },
            make_node(positions), make_node(mode));
    });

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
    constexpr auto operator()(T const& value, auto&&...) const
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

constexpr auto make_cursor(auto row_offset, auto col_offset, auto rows, auto cols)
{
    return make_node(
        [](auto row_offset, auto col_offset, auto rows, auto cols)
        {
            return cursor::make(row_offset, col_offset, rows, cols);
        },
        make_node(row_offset), make_node(col_offset), make_node(rows), make_node(cols));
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

constexpr auto clip = make_deferrable(
    [](auto value, auto min_val, auto max_val)
    {
        return make_node(apply::clip, make_node(value), make_node(min_val), make_node(max_val));
    });

constexpr auto clamp = make_deferrable(
    [](auto value, auto min_val, auto max_val)
    {
        return make_node(math::clamp, make_node(value), make_node(min_val), make_node(max_val));
    });

constexpr auto linlin = make_deferrable(
    [](auto value, auto in_lo, auto in_hi, auto out_lo, auto out_hi)
    {
        return make_node(math::linlin, make_node(value), make_node(in_lo), make_node(in_hi), make_node(out_lo), make_node(out_hi));
    });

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
        (void)((index < (current_end += spans) ? false : (++span_index, false)), ...);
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

// subgraph_sum_op: evaluate `node` over `count` voices in batches of
// `voice_block` × `sample_block`, summing the voice axis into the outer
// cursor's `1 × cols` output.
//
template <u64 voice_block, u64 sample_block, typename value_t, typename output_node_t>
struct subgraph_sum_op
{
    output_node_t node;

    constexpr auto id() const
    {
        return cv_hash_fold(cv<make_type_id<subgraph_sum_op>()>, make_instance_id(node));
    }

    template <typename... input_props_t>
    auto operator()(auto&& cursor, size_t count, input_props_t&&... inputs) const
    {
        auto inputs_tuple = std::tuple{ fwd(inputs)... };

        constexpr auto cols = cursor[props::cols];

        static_assert(cols % sample_block == 0, "sample_block must divide the outer cursor's cols");

        auto graph = make_graph(node);

        using result_t = simd::block<value_t, 1, cols, axis::col>;
        result_t summed_result{ 0 };

        const size_t row_offset = static_cast<size_t>(cursor[props::row_offset].get());
        const size_t col_offset = static_cast<size_t>(cursor[props::col_offset].get());

        // Walk one voice batch (of `vblock` voices) across all sample-block
        // columns of the outer cursor, accumulating into summed_result.
        auto run_voice_batch = [&]<u64 vblock>(std::integral_constant<u64, vblock>, size_t v_base)
        {
            for (size_t c = 0; c < cols; c += sample_block)
            {
                auto visitor    = graph_visitor<vblock, sample_block, decltype(inputs_tuple)>{ inputs_tuple, v_base, col_offset + c };
                auto result     = digraph::visit_fold(visitor, graph);
                auto const& blk = unwrap_value(result);
                auto folded     = blk.template fold_sum<axis::row>();

                for (size_t cc = 0; cc < sample_block; ++cc)
                {
                    summed_result.set(cv<0>, c + cc, summed_result.at(cv<0>, c + cc) + folded.at(0, cc));
                }
            }
        };

        // Main loop: voice_block voices per batch.
        const size_t main_count = (count / voice_block) * voice_block;
        for (size_t v = 0; v < main_count; v += voice_block)
        {
            run_voice_batch(std::integral_constant<u64, voice_block>{}, row_offset + v);
        }

        // Tail: 1 voice at a time. Skipped at compile time when voice_block == 1.
        if constexpr (voice_block > 1)
        {
            for (size_t v = main_count; v < count; ++v)
            {
                run_voice_batch(std::integral_constant<u64, 1>{}, row_offset + v);
            }
        }

        return summed_result;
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

// Sum the output of `output_node` over `count` voices, in batches of
// `voice_block` × `sample_block`. The outer cursor's `cols` must divide
// evenly by `sample_block`. Voices that don't divide evenly by voice_block
// are handled by a tail loop at voice_block=1.
//
// Call as: subgraph_sum<vblock, sblock>(count_node, cursor_node, output_node)
template <u64 voice_block = 8, u64 sample_block = 8, typename result_t = double>
constexpr auto subgraph_sum(auto count, auto cursor, auto output_node)
{
    auto ops = detail::subgraph_sum_op<voice_block, sample_block, result_t, decltype(output_node)>{ output_node };

    return [ops = move(ops), count, cursor](auto... inputs)
    {
        return make_node(ops, make_node(cursor), make_node(count), make_node(inputs)...);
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

constexpr auto resize_wrap = make_deferrable(
    [](auto node, auto rows, auto cols)
    {
        return make_node(
            [](auto value, auto rows, auto cols)
            {
                using value_t = decltype(value)::value_type;

                constexpr auto target_rows = rows;
                constexpr auto target_cols = cols;

                using target_t = simd::block<value_t, target_rows, target_cols, decltype(value)::storage_axis>;

                target_t result;

                for (size_t r = 0; r < target_rows; ++r)
                {
                    for (size_t c = 0; c < target_cols; ++c)
                    {
                        result.set(r, c, value.at(r % value.rows, c % value.cols));
                    }
                }

                return result;
            },
            make_node(node), make_node(rows), make_node(cols));
    });

constexpr auto compute_interpolation_indices = make_deferrable(
    [](auto row_positions, auto col_positions)
    {
        // static_assert(row_positions.rows == col_positions.rows, "Row positions must be a column vector and column positions must be a row
        // vector."); static_assert(row_positions.cols == col_positions.cols, "Row positions must be a column vector and column positions
        // must be a row vector.");

        return make_node(
            apply_values<[](auto row_positions, auto col_positions)
                         {
                             auto result = interpolation::compute_interpolation_indices<row_positions.rows, col_positions.cols, axis::col>(
                                 row_positions, col_positions);
                             //  static_assert(std::get<0>(resul t).rows == row_positions.rows, "Result must have 4 components");
                             //  static_assert(std::get<0>(result).cols == col_positions.cols, "Result must have 4 columns");
                             return result;
                         }>,
            make_node(row_positions), make_node(col_positions));
    });

constexpr auto decompose = [](auto node, is_cv_any auto N)
{
    return iterated<N>(
        []<size_t... Is>(auto node)
        {
            return std::tuple{ make_node(
                []<typename T>(T const& val)
                {
                    if constexpr (is_aggregate_value<T>)
                    {
                        constexpr auto spec = std::get<Is>(std::remove_cvref_t<T>::properties_base_t::specs);
                        return val.prop(spec);
                    }
                    else
                    {
                        return std::get<Is>(unwrap_value(val));
                    }
                },
                make_node(node))... };
        })(node);
};

template <typename prop_t>
constexpr auto as_properties(auto... inputs)
{
    constexpr auto make_func = [](auto... args)
    {
        return prop_t::make(fwd(args)...);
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
    // TODO(perf): when visit_fold's deduction recursion is eliminated, this
    // should declare output_t = decay-of-first-input-block. Polynomial
    // evaluation is elementwise on the input block, so output matches input
    // shape (not the cursor's shape). Stub left here as a breadcrumb for the
    // planned `nodes have explicit return types` refactor.

    constexpr auto operator()(auto x_val, auto... coefs) const
    {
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

// Fused Horner interpolation fold via apply_values.
// Drops into the raw SIMD interp_fold_1d which evaluates the interpolation
// polynomial in Horner form directly on loaded values.
constexpr auto interp_fold_1d = make_deferrable(
    [](auto values, auto fracs, is_cv_any auto mode)
    {
        return make_node(
            [](auto values, auto fracs, auto mode)
            {
                using T          = std::remove_cvref_t<decltype(unwrap_value(values)[0, 0])>;
                constexpr auto m = decltype(mode){};
                return ::crv::interpolation::interp_fold_1d<m, T, unwrap_value(values).rows, unwrap_value(values).cols, axis::col>(
                    unwrap_value(values), unwrap_value(fracs));
            },
            make_node(values), make_node(fracs), make_node(mode));
    });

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
                    return math::sin<algo>(v);
                },
                v);
        };
        return apply_values<f>(val);
    }
    else
    {
        return math::sin<algo>(val);
    }
};

constexpr auto sin = make_deferrable(
    [](auto x)
    {
        return make_node(sin_op<>, make_node(x));
    });

constexpr auto sin_fast = make_deferrable(
    [](auto x)
    {
        return make_node(sin_op<math::sin_algo::fast>, make_node(x));
    });

constexpr auto broadcast_mul = make_deferrable(
    [](auto a, auto b)
    {
        return make_node(
            [](auto a, auto b)
            {
                constexpr auto broadcast_func = [](auto a, auto b)
                {
                    return simd::broadcast_mul(a, b);
                };
                return apply_values<broadcast_func>(a, b);
            },
            make_node(a), make_node(b));
    });

// Voice-vectorized variant: result block uses axis::row layout so adjacent
// voices (rows) pack into adjacent SIMD lanes. Pair with a partial graph that
// feeds subgraph_sum a voice-major output -- the .2d ops will then fold N
// voices per slot instead of N samples.
constexpr auto broadcast_mul_row = make_deferrable(
    [](auto a, auto b)
    {
        return make_node(
            [](auto a, auto b)
            {
                constexpr auto broadcast_func = [](auto a, auto b)
                {
                    return simd::broadcast_mul<axis::row>(a, b);
                };
                return apply_values<broadcast_func>(a, b);
            },
            make_node(a), make_node(b));
    });

constexpr auto assert_shape(auto value, auto expected_rows, auto expected_cols)
{
    return make_node(
        [](auto value, auto expected_rows, auto expected_cols)
        {
            constexpr auto actual_rows = decltype(value)::rows;
            constexpr auto actual_cols = decltype(value)::cols;

            static_assert(actual_rows == unwrap_value(expected_rows), "Row count mismatch in assert_shape");
            static_assert(actual_cols == unwrap_value(expected_cols), "Column count mismatch in assert_shape");

            return value;
        },
        make_node(value), make_node(expected_rows), make_node(expected_cols));
}

template <math::sin_algo algo = math::sin_algo::pure>
constexpr auto cos_op = [](auto val)
{
    if constexpr (algo == math::sin_algo::fast && simd::is_block<decltype(unwrap_value(val))>)
    {
        // Fast algo: call cos_fast directly on the block (all ops are block-aware).
        // This avoids per-element dispatch and enables SIMD vectorization.
        constexpr auto f = [](auto v)
        {
            return math::detail::cos_fast(v);
        };
        return apply_values<f>(val);
    }
    else if constexpr (simd::is_block<decltype(unwrap_value(val))>)
    {
        // Pure/poly: per-element dispatch (std::cos is scalar-only)
        constexpr auto f = [](auto v)
        {
            return simd::for_each(
                [](auto v)
                {
                    return math::cos<algo>(v);
                },
                v);
        };
        return apply_values<f>(val);
    }
    else
    {
        return math::cos<algo>(val);
    }
};

constexpr auto cos = make_deferrable(
    [](auto x)
    {
        return make_node(cos_op<>, make_node(x));
    });

constexpr auto cos_fast = make_deferrable(
    [](auto x)
    {
        return make_node(cos_op<math::sin_algo::fast>, make_node(x));
    });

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

constexpr auto tan_op = [](auto val)
{
    if constexpr (simd::is_block<decltype(unwrap_value(val))>)
    {
        constexpr auto f = [](auto v)
        {
            return simd::for_each(
                [](auto v)
                {
                    return std::tan(v);
                },
                v);
        };
        return apply_values<f>(val);
    }
    else
    {
        return std::tan(val);
    }
};

constexpr auto tan = make_deferrable(
    [](auto x)
    {
        return make_node(tan_op, make_node(x));
    });

// Constant node helper
template <auto Value>
constexpr auto constant()
{
    return make_node(_cv<Value>);
}

constexpr auto n(auto value, auto... inputs)
{
    return make_node(value, make_node(fwd(inputs))...);
}

// Constant node for runtime values
constexpr auto constant(auto&& value)
{
    return make_node(fwd(value));
}

// Pi constant
template <typename _t = double>
constexpr auto pi()
{
    constexpr _t PI = 3.14159265358979323846;
    return make_node(_cv<PI>);
}

} // namespace crv::nodes