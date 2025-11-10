#pragma once

#include <compile_time_values.hpp>
#include <simd/block.hpp>
#include <simd/vector.hpp>
#include <strided_load.hpp>
#include <util/property_definitions.hpp>

namespace phs
{

namespace detail
{

template <typename T>
struct memory_util
{
    static constexpr auto size_of       = cv<sizeof(T)>;
    static constexpr auto alignment_max = cv<alignof(simd::vector<T, 16>)>;

    template <typename prop_t_t>
    using base_t = std::remove_cvref_t<prop_t_t>::properties_base_t;

    template <size_t N>
    static constexpr auto is_aligned(const auto& p)
    {
        return is_aligned<N>(p, cv<0>);
    };

    template <size_t N>
    static constexpr auto is_aligned(const auto& p, auto offset)
    {
        return apply_values<[=](auto alignment)
                            {
                                return alignment % cv<alignof(simd::vector<T, N>)> == 0;
                            }>(new_alignment(p, offset));
    };

    static constexpr auto new_alignment(const auto& p, auto offset)
    {
        return p.prop(props::alignment) + (offset * size_of) % alignment_max;
    }

    static constexpr auto increment(const auto& p, auto offset)
    {
        const auto new_ptr = p.prop(props::data_ptr<T>) + offset;

        return base_t<decltype(p)>::make(new_ptr, new_alignment(p, offset));
    }

    static constexpr auto next(const auto& p, auto steps)
    {
        return increment(p, steps);
    }

    template <size_t N>
    static auto load_simd(const auto& p, auto index) -> simd::vector<T, N>
    {
        const auto ptr     = p.prop(props::data_ptr<T>) + index;
        const auto aligned = is_aligned<N>(index);

        if constexpr (is_cv_any<decltype(aligned)> && aligned.get())
        {
            return *reinterpret_cast<const simd::vector<T, N>*>(ptr.get());
        }
        else
        {
            simd::vector<T, N> vec;
            std::memcpy(&vec, ptr, sizeof(vec));
            return vec;
        }
    }

    static constexpr auto load_scalar(const auto& p, auto indices) -> T
    {
        return *(p.prop(props::data_ptr<T>) + indices);
    }
};

template <typename T>
struct memory_mixin
{
    using value_type = T;
    using util       = memory_util<value_type>;

    enum class direction
    {
        row_major,
        col_major
    };

    static constexpr auto size_of       = cv<sizeof(T)>;
    static constexpr auto alignment_max = cv<alignof(simd::vector<T, 16>)>;

    template <typename derived_t>
    struct mixin
    {
        constexpr auto derived()
        {
            return static_cast<derived_t*>(this);
        }

        constexpr auto derived() const
        {
            return static_cast<derived_t const*>(this);
        }

        template <size_t N>
        constexpr auto is_aligned() const
        {
            return util::is_aligned<N>(*this);
        }

        template <size_t N>
        [[nodiscard]] constexpr auto is_aligned(auto offset) const
        {
            return util::template is_aligned<N>(*derived(), offset);
        }

        constexpr auto new_alignment(auto offset) const
        {
            return util::new_alignment(*derived(), offset);
        }

        [[nodiscard]] constexpr auto increment(auto offset) const
        {
            return util::increment(*derived(), offset);
        }

        constexpr auto next(auto steps) const
        {
            return util::next(*derived(), steps);
        }

        template <size_t N>
        auto load_simd(auto index) const -> simd::vector<value_type, N>
        {
            return util::template load_simd<N>(*derived(), index);
        }

        auto load_scalar(auto index) const -> value_type
        {
            return util::load_scalar(*derived(), index);
        }
    };

    template <typename derived_t>
    struct bounded_mixin
    {
        constexpr auto derived()
        {
            return static_cast<derived_t*>(this);
        }
        constexpr auto derived() const
        {
            return static_cast<derived_t const*>(this);
        }

        [[nodiscard]] constexpr auto slice(auto offset, auto length) const
        {
            tagged_value_assert(offset + length <= derived()->prop(props::length), "Slice out of bounds in memory view");

            const auto new_ptr       = derived()->prop(props::data_ptr<T>) + offset;
            const auto new_alignment = derived()->prop(props::alignment) + ((offset * size_of) % alignment_max);

            return derived_t::properties_base_t::make(new_ptr, new_alignment, length);
        }

        constexpr auto operator[](auto begin, auto end) const
        {
            return slice(begin, end - begin);
        }
    };

    template <typename derived_t>
    struct block_memory
    {
        constexpr auto derived()
        {
            return static_cast<derived_t*>(this);
        }
        constexpr auto derived() const
        {
            return static_cast<derived_t const*>(this);
        }

        [[nodiscard]] constexpr auto block_size() const
        {
            return derived()->prop(props::rows) * derived()->prop(props::cols);
        }

        constexpr auto pointer_offset(auto row_offset, auto col_offset) const
        {
            // @TODO re-enable bounds checks
            // tagged_value_assert(row_offset < derived()->prop(props::rows), "Row offset out of bounds in block memory view");
            // tagged_value_assert(col_offset < derived()->prop(props::cols), "Column offset out of bounds in block memory view");

            return row_offset * derived()->prop(props::row_stride) + col_offset * derived()->prop(props::col_stride);
        }

        constexpr auto slice(auto row_offset, auto col_offset, auto rows, auto cols) const
        {
            tagged_value_assert(row_offset + rows <= derived()->prop(props::rows), "Row slice out of bounds in block memory view");
            tagged_value_assert(col_offset + cols <= derived()->prop(props::cols), "Column slice out of bounds in block memory view");

            const auto memory_increment = derived()->pointer_offset(row_offset, col_offset);
            const auto new_ptr          = derived()->prop(props::data_ptr<T>) + memory_increment;
            const auto new_alignment    = derived()->prop(props::alignment) + ((memory_increment * size_of) % alignment_max);

            return derived_t::properties_base_t::make(new_ptr, new_alignment, derived()->prop(props::alignment), rows, cols, derived()->prop(props::row_stride), derived()->prop(props::col_stride));
        }

        constexpr auto at(auto row, auto col) const
        {
            if constexpr (is_row_span<decltype(row)> || is_col_span<decltype(col)>)
            {
                return slice(row[props::row_offset], col[props::col_offset], row[props::rows], col[props::cols]);
            }
            else if constexpr (simd::is_block<decltype(unwrap_value(row))> || simd::is_block<decltype(unwrap_value(col))>)
            {
                // @TODO dont unwrap?
                const auto offset = unwrap_value(derived()->pointer_offset(row, col));
                auto values       = simd::gather_load<offset.size()>((T const*)derived()->prop(props::data_ptr<T>), offset.raw());

                using result_t = simd::block<value_type, offset.rows, offset.cols, offset.storage_axis>;
                return result_t{ values };
            }
            else
            {
                auto new_ptr = derived()->prop(props::data_ptr<T>) + derived()->pointer_offset(row, col);
                return *new_ptr;
            }
        }

        constexpr auto operator[](auto row, auto col) const
        {
            return at(row, col);
        }

        constexpr auto load_scalar(auto row_offset, auto col_offset) const
        {
            return at(row_offset, col_offset);
        }

        // Utility function to handle SIMD loading with different strides
        template <typename result_t, size_t total_values>
        static auto load_simd_with_stride(auto ptr, auto is_aligned, auto stride) -> result_t
        {
            if (stride == 0)
            {
                return simd::vector_filled<total_values>(*ptr);
            }

            if (stride == 1)
            {
                if (is_aligned)
                {
                    // Perfect alignment - hint to compiler for movaps on Intel
                    auto aligned_ptr = __builtin_assume_aligned(ptr.get(), alignof(result_t));
                    return *reinterpret_cast<const result_t*>(aligned_ptr);
                }
                else
                {
                    return *reinterpret_cast<const result_t*>(ptr.get());
                }
            }

            // Optimized strided loads using platform intrinsics
            static_assert(is_cv_any<decltype(stride)>);
            if constexpr (is_cv_any<decltype(stride)>)
            {
                constexpr auto stride_val = stride.get();
                if constexpr (stride_val == 2 && std::is_same_v<result_t, simd::vector<float, total_values>>)
                {
                    return strided_load_2<total_values>(ptr.get());
                }
                else if constexpr (stride_val == 3 && std::is_same_v<result_t, simd::vector<float, total_values>>)
                {
                    return strided_load_3<total_values>(ptr.get());
                }
                else if constexpr (stride_val == 4 && std::is_same_v<result_t, simd::vector<float, total_values>>)
                {
                    return strided_load_4<total_values>(ptr.get());
                }
                else
                {
                    // Generic fallback for other strides
                    result_t result;
                    for (size_t i = 0; i < total_values; ++i)
                    {
                        result[i] = ptr.get()[i * stride_val];
                    }
                    return result;
                }
            }
            else
            {
                // Runtime stride fallback
                result_t result;
                for (size_t i = 0; i < total_values; ++i)
                {
                    result[i] = ptr.get()[i * stride.get()];
                }
                return result;
            }
        }

        template <size_t rows, size_t cols>
        constexpr auto load_simd(auto row_offset, auto col_offset) const -> simd::block<value_type, rows, cols, axis::col>
        {
            using result_t              = simd::block<value_type, rows, cols, axis::col>;
            constexpr auto total_values = rows * cols;

            constexpr auto row_is_power_of_2 = (rows & (rows - 1)) == 0;
            constexpr auto col_is_power_of_2 = (cols & (cols - 1)) == 0;
            static_assert(row_is_power_of_2 && col_is_power_of_2, "Rows and Cols must be powers of two for SIMD loading");
            tagged_value_assert(row_offset + rows <= derived()->prop(props::rows), "Row slice out of bounds in block memory view");
            tagged_value_assert(col_offset + cols <= derived()->prop(props::cols), "Column slice out of bounds in block memory view");

            const auto row_stride = derived()->prop(props::row_stride);
            const auto col_stride = derived()->prop(props::col_stride);

            // Check for broadcast cases
            const bool row_broadcast = row_stride == 0;
            const bool col_broadcast = col_stride == 0;

            if (row_broadcast && col_broadcast)
            {
                // Both axes broadcast: fill entire block with single scalar
                const auto memory_increment = derived()->pointer_offset(row_offset, col_offset);
                const auto new_ptr          = derived()->prop(props::data_ptr<T>) + memory_increment;
                const auto scalar_value     = *new_ptr.get();

                return result_t(simd::vector_filled<total_values>(scalar_value));
            }
            else if (row_broadcast && rows > 1)
            {
                // Row broadcast: same row repeated for all rows
                // Load the single row directly (can't use recursive load_simd with row_stride=0)
                simd::vector<T, total_values> broadcasted;
                for (size_t c = 0; c < cols; ++c)
                {
                    const auto col_offset_val   = col_offset + c;
                    const auto memory_increment = derived()->pointer_offset(row_offset, col_offset_val);
                    const auto ptr              = derived()->prop(props::data_ptr<T>) + memory_increment;
                    const T value               = *ptr;

                    // Replicate this value for all rows in this column
                    for (size_t r = 0; r < rows; ++r)
                    {
                        broadcasted[c * rows + r] = value;
                    }
                }
                return result_t(broadcasted);
            }
            else if (col_broadcast && cols > 1)
            {
                // Column broadcast: same column repeated for all columns
                // Load the single column directly
                simd::vector<T, total_values> broadcasted;
                for (size_t c = 0; c < cols; ++c)
                {
                    for (size_t r = 0; r < rows; ++r)
                    {
                        const auto row_offset_val   = row_offset + r;
                        const auto memory_increment = derived()->pointer_offset(row_offset_val, col_offset);
                        const auto ptr              = derived()->prop(props::data_ptr<T>) + memory_increment;
                        broadcasted[c * rows + r]   = *ptr;
                    }
                }
                return result_t(broadcasted);
            }
            else if ((row_broadcast && rows == 1) || (col_broadcast && cols == 1))
            {
                // Single dimension broadcast: repeat single element across all positions
                const auto memory_increment = derived()->pointer_offset(row_offset, col_offset);
                const auto new_ptr          = derived()->prop(props::data_ptr<T>) + memory_increment;
                const auto scalar_value     = *new_ptr.get();
                return result_t(simd::vector_filled<total_values>(scalar_value));
            }

            // Handle 1D cases (row or column vectors) with strided loading
            if constexpr (rows == 1 || cols == 1)
            {
                const auto memory_increment = derived()->pointer_offset(row_offset, col_offset);
                const auto new_ptr          = derived()->prop(props::data_ptr<T>) + memory_increment;

                const auto new_alignment         = derived()->prop(props::alignment) + (memory_increment * size_of);
                const auto new_alignment_wrapped = new_alignment % cv<alignof(result_t)>;
                const auto is_aligned            = new_alignment_wrapped == cv<0>;

                // Choose stride based on layout direction
                if constexpr (cols > 1)
                {
                    return result_t(load_simd_with_stride<simd::vector<value_type, total_values>, total_values>(new_ptr, is_aligned, derived()->prop(props::col_stride)));
                }
                else
                {
                    return result_t(load_simd_with_stride<simd::vector<value_type, total_values>, total_values>(new_ptr, is_aligned, derived()->prop(props::row_stride)));
                }
            }
            else
            {
                // Handle 2D blocks - Normal 2D case: no broadcasting
                // Need to transpose for column-major storage
                simd::vector<value_type, total_values> result_vec;

                // Load data in column-major order
                for (size_t c = 0; c < cols; ++c)
                {
                    for (size_t r = 0; r < rows; ++r)
                    {
                        const auto memory_increment = derived()->pointer_offset(row_offset + r, col_offset + c);
                        const auto ptr              = derived()->prop(props::data_ptr<T>) + memory_increment;
                        result_vec[c * rows + r]    = *ptr;
                    }
                }

                return result_t(result_vec);
            }
        }
    };

    template <typename derived_t>
    struct properties_block_memory
    {
        constexpr auto derived()
        {
            return static_cast<derived_t*>(this);
        }

        constexpr auto derived() const
        {
            return static_cast<derived_t const*>(this);
        }

        constexpr auto pointer_offset(auto row_offset, auto col_offset) const
        {
            tagged_value_assert(row_offset < derived()->prop(props::rows), "Row offset out of bounds in block memory view");
            tagged_value_assert(col_offset < derived()->prop(props::cols), "Column offset out of bounds in block memory view");

            return row_offset * derived()->prop(props::row_stride) + col_offset * derived()->prop(props::col_stride);
        }
    };

    static constexpr auto option         = mixin_option_v<mixin>;
    static constexpr auto bounded_option = mixin_option_v<bounded_mixin>;
    static constexpr auto block_option   = mixin_option_v<block_memory>;
};

} // namespace detail

template <typename T>
using block_memory = properties<detail::memory_mixin<T>::block_option, props::data_ptr<T>, props::alignment, props::rows, props::cols, props::row_stride, props::col_stride>;

} // namespace phs