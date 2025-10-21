#pragma once

#include <numerics.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <utility>

// ==============================================================================
//                           BASIC SIMD TYPES
// ==============================================================================

enum class axis
{
    row,
    col
};

// GCC vector extension for SIMD operations
template <typename T, size_t size>
using simd_vector = T __attribute__((__vector_size__(sizeof(T) * size)));

template <typename T, size_t size>
constexpr auto simd_vector_steps_v = []<auto... Is>(std::integer_sequence<size_t, Is...>)
{
    return simd_vector<T, size>{ ((T)Is)... };
}(std::make_integer_sequence<size_t, size>{});

// Platform-specific SIMD intrinsics for broadcasts
#ifdef __ARM_NEON
#include <arm_neon.h>
#elif defined(__x86_64__)
#include <immintrin.h>
#endif

// Optimized broadcast functions
template <size_t size, typename T>
    requires(std::is_arithmetic_v<T>)
inline auto simd_vector_filled(T value) -> simd_vector<T, size>
{
#ifdef __ARM_NEON
    if constexpr (std::is_same_v<T, float>)
    {
        if constexpr (size == 4)
        {
            return vdupq_n_f32(value);
        }
        else if constexpr (size == 8)
        {
            auto low  = vdupq_n_f32(value);
            auto high = vdupq_n_f32(value);
            simd_vector<float, 8> result;
            for (int i = 0; i < 4; ++i)
            {
                result[i]     = low[i];
                result[i + 4] = high[i];
            }
            return result;
        }
    }
#elif defined(__x86_64__)
    if constexpr (std::is_same_v<T, float>)
    {
        if constexpr (size == 4)
        {
            return _mm_set1_ps(value);
        }
        else if constexpr (size == 8)
        {
            return _mm256_set1_ps(value);
        }
    }
#endif
    // Fallback for other types/sizes
    using result_t = simd_vector<T, size>;
    return [&]<std::size_t... I>(auto value, std::index_sequence<I...>)
    {
        return result_t{ ((void)I, value)... };
    }(value, std::make_index_sequence<size>{});
}

// Simple concatenation - let the compiler optimize this
template <size_t size, size_t smaller_size, typename T>
inline auto simd_vector_filled(simd_vector<T, smaller_size> value) -> simd_vector<T, size>
{
    static_assert(size >= smaller_size, "Target size must be >= source size");

    if constexpr (size == smaller_size)
    {
        // Same size, just return the input
        return value;
    }
    else if constexpr (size == smaller_size * 2)
    {
        // Common case: double the size by concatenating with itself
        simd_vector<T, size> result;
        // First half
        for (size_t i = 0; i < smaller_size; ++i)
        {
            result[i] = value[i];
        }
        // Second half (repeat pattern)
        for (size_t i = 0; i < smaller_size; ++i)
        {
            result[i + smaller_size] = value[i];
        }
        return result;
    }
    else
    {
        // General case: repeat the pattern as many times as needed
        simd_vector<T, size> result;
        for (size_t i = 0; i < size; ++i)
        {
            result[i] = value[i % smaller_size];
        }
        return result;
    }
};

// ==============================================================================
//                        SIMD BLOCK UTILITY FUNCTIONS
// ==============================================================================

// Reference implementation for transpose/axis conversion
template <typename T, size_t rows, size_t cols, axis from_axis, axis to_axis>
inline simd_vector<T, rows * cols> simd_transpose_block_reference(const simd_vector<T, rows * cols>& input)
{
    if constexpr (from_axis == to_axis)
    {
        return input; // No conversion needed
    }
    else
    {
        simd_vector<T, rows * cols> result;

        if constexpr (from_axis == axis::row && to_axis == axis::col)
        {
            // Row-major to column-major - optimized pattern for compiler auto-vectorization
            // This pattern generates optimal st4.4s instructions on ARM
            if constexpr (rows == 4 && cols == 4 && std::is_same_v<T, float>)
            {
                // Hint to compiler: this is a 4x4 float transpose - perfect for st4.4s
                // Use restrict pointers to hint that memory doesn't alias
                const float* __restrict__ src = reinterpret_cast<const float*>(&input);
                float* __restrict__ dst       = reinterpret_cast<float*>(&result);

#pragma unroll
                for (size_t r = 0; r < 4; ++r)
                {
#pragma unroll
                    for (size_t c = 0; c < 4; ++c)
                    {
                        dst[c * 4 + r] = src[r * 4 + c];
                    }
                }
            }
            else
            {
                // General case
                for (size_t r = 0; r < rows; ++r)
                {
                    for (size_t c = 0; c < cols; ++c)
                    {
                        result[c * rows + r] = input[r * cols + c];
                    }
                }
            }
        }
        else
        {
            // Column-major to row-major
            for (size_t r = 0; r < rows; ++r)
            {
                for (size_t c = 0; c < cols; ++c)
                {
                    result[r * cols + c] = input[c * rows + r];
                }
            }
        }

        return result;
    }
}

// Transpose function - uses reference implementation for optimal performance
// Modern compilers generate excellent auto-vectorized code (e.g., ARM st4.4s instructions)
// that consistently outperforms manual intrinsics for transpose operations
template <typename T, size_t rows, size_t cols, axis from_axis, axis to_axis>
inline simd_vector<T, rows * cols> simd_transpose_block(const simd_vector<T, rows * cols>& input)
{
    // Always use the reference implementation - it's faster due to superior auto-vectorization
    return simd_transpose_block_reference<T, rows, cols, from_axis, to_axis>(input);
}

template <typename T, size_t rows, size_t cols, axis axis_v>
struct simd_block
{
    simd_vector<T, rows * cols> value;

    // Constructors
    simd_block()                             = default;
    simd_block(const simd_block&)            = default;
    simd_block(simd_block&&)                 = default;
    simd_block& operator=(const simd_block&) = default;
    simd_block& operator=(simd_block&&)      = default;
    ~simd_block()                            = default;

    explicit simd_block(const simd_vector<T, rows * cols>& v) : value(v)
    {
    }
    explicit simd_block(simd_vector<T, rows * cols>&& v) : value(std::move(v))
    {
    }

    // Fill constructor
    explicit simd_block(T fill_value) : value(simd_vector_filled<rows * cols>(fill_value))
    {
    }

    // Initializer list constructor - supports nested lists for 2D initialization
    template <typename U = T>
    simd_block(std::initializer_list<std::initializer_list<U>> nested_list)
    {
        static_assert(std::is_convertible_v<U, T>, "Element type must be convertible to T");

        auto outer_it  = nested_list.begin();
        size_t row_idx = 0;

        for (; outer_it != nested_list.end() && row_idx < rows; ++outer_it, ++row_idx)
        {
            auto inner_it  = outer_it->begin();
            size_t col_idx = 0;

            for (; inner_it != outer_it->end() && col_idx < cols; ++inner_it, ++col_idx)
            {
                if constexpr (axis_v == axis::row)
                {
                    value[row_idx * cols + col_idx] = static_cast<T>(*inner_it);
                }
                else
                {
                    value[col_idx * rows + row_idx] = static_cast<T>(*inner_it);
                }
            }
        }
    }

    // Flat initializer list constructor - for 1D initialization
    template <typename U = T>
    simd_block(std::initializer_list<U> flat_list)
    {
        static_assert(std::is_convertible_v<U, T>, "Element type must be convertible to T");

        auto it = flat_list.begin();
        for (size_t i = 0; i < std::min(flat_list.size(), static_cast<size_t>(rows * cols)) && it != flat_list.end(); ++i, ++it)
        {
            value[i] = static_cast<T>(*it);
        }
    }

    // Raw simd access
    const simd_vector<T, rows * cols>& raw() const
    {
        return value;
    }
    simd_vector<T, rows * cols>& raw()
    {
        return value;
    }

    // Mutable raw access (alias for non-const raw)
    T* mutable_raw()
    {
        return reinterpret_cast<T*>(&value);
    }

    // 2D access
    T at(size_t row, size_t col) const
    {
        if constexpr (axis_v == axis::row)
        {
            return static_cast<T>(value[row * cols + col]);
        }
        else
        {
            return static_cast<T>(value[col * rows + row]);
        }
    }

    void set(size_t row, size_t col, T val)
    {
        if constexpr (axis_v == axis::row)
        {
            value[row * cols + col] = val;
        }
        else
        {
            value[col * rows + row] = val;
        }
    }

    // Convenience proxy for mutable access
    struct element_proxy
    {
        simd_block& block;
        size_t row, col;

        element_proxy(simd_block& b, size_t r, size_t c) : block(b), row(r), col(c)
        {
        }

        operator T() const
        {
            // Direct access to underlying storage to avoid recursion
            if constexpr (axis_v == axis::row)
            {
                return static_cast<T>(block.value[row * cols + col]);
            }
            else
            {
                return static_cast<T>(block.value[col * rows + row]);
            }
        }
        element_proxy& operator=(T val)
        {
            block.set(row, col, val);
            return *this;
        }
    };

    element_proxy at(size_t row, size_t col)
    {
        return element_proxy(*this, row, col);
    }

    // Convenience operators
    T operator()(size_t row, size_t col) const
    {
        return at(row, col);
    }
    element_proxy operator()(size_t row, size_t col)
    {
        return at(row, col);
    }

    // Type aliases
    using value_type = T;

    // Dimensions
    static constexpr size_t num_rows   = rows;
    static constexpr size_t num_cols   = cols;
    static constexpr axis storage_axis = axis_v;
    static constexpr size_t total_size = rows * cols;

    // Math operations (same shape blocks only)
    simd_block operator+(const simd_block& other) const
    {
        return simd_block(value + other.value);
    }
    simd_block operator-(const simd_block& other) const
    {
        return simd_block(value - other.value);
    }
    simd_block operator*(const simd_block& other) const
    {
        return simd_block(value * other.value);
    }
    simd_block operator/(const simd_block& other) const
    {
        return simd_block(value / other.value);
    }

    simd_block& operator+=(const simd_block& other)
    {
        value += other.value;
        return *this;
    }
    simd_block& operator-=(const simd_block& other)
    {
        value -= other.value;
        return *this;
    }
    simd_block& operator*=(const simd_block& other)
    {
        value *= other.value;
        return *this;
    }
    simd_block& operator/=(const simd_block& other)
    {
        value /= other.value;
        return *this;
    }

    // Equality operator for comparing blocks
    bool operator==(const simd_block& other) const
    {
        for (size_t i = 0; i < total_size; ++i)
        {
            if (static_cast<T>(value[i]) != static_cast<T>(other.value[i]))
            {
                return false;
            }
        }
        return true;
    }

    bool operator!=(const simd_block& other) const
    {
        return !(*this == other);
    }

    // Compare against raw simd_vector
    bool operator==(const simd_vector<T, rows * cols>& other_vec) const
    {
        for (size_t i = 0; i < total_size; ++i)
        {
            if (static_cast<T>(value[i]) != static_cast<T>(other_vec[i]))
            {
                return false;
            }
        }
        return true;
    }

    // Scalar operations
    simd_block operator+(T scalar) const
    {
        return simd_block(value + simd_vector_filled<total_size>(scalar));
    }
    simd_block operator-(T scalar) const
    {
        return simd_block(value - simd_vector_filled<total_size>(scalar));
    }
    simd_block operator*(T scalar) const
    {
        return simd_block(value * simd_vector_filled<total_size>(scalar));
    }
    simd_block operator/(T scalar) const
    {
        return simd_block(value / simd_vector_filled<total_size>(scalar));
    }

    simd_block& operator+=(T scalar)
    {
        value += simd_vector_filled<total_size>(scalar);
        return *this;
    }
    simd_block& operator-=(T scalar)
    {
        value -= simd_vector_filled<total_size>(scalar);
        return *this;
    }
    simd_block& operator*=(T scalar)
    {
        value *= simd_vector_filled<total_size>(scalar);
        return *this;
    }
    simd_block& operator/=(T scalar)
    {
        value /= simd_vector_filled<total_size>(scalar);
        return *this;
    }

    // Unary operations
    simd_block operator-() const
    {
        return simd_block(-value);
    }

    // Flop constructor - converts from opposite axis
    template <axis other_axis>
    explicit simd_block(const simd_block<T, rows, cols, other_axis>& other)
        requires(other_axis != axis_v)
        : value(simd_transpose_block<T, rows, cols, other_axis, axis_v>(other.value))
    {
    }

    // 2D slice method
    template <size_t slice_rows, size_t slice_cols>
    inline auto slice(size_t start_row, size_t start_col) const -> simd_block<T, slice_rows, slice_cols, axis_v>
    {
        return simd_slice<T, rows, cols, slice_rows, slice_cols, axis_v>(*this, start_row, start_col);
    }
};

// ==============================================================================
//                        SIMD BLOCK CONCATENATION FUNCTIONS
// ==============================================================================

// Reference implementation for horizontal concatenation
template <typename T, size_t rows, size_t cols1, size_t cols2, axis axis>
inline auto simd_hcat_reference(const simd_block<T, rows, cols1, axis>& left, const simd_block<T, rows, cols2, axis>& right) -> simd_block<T, rows, cols1 + cols2, axis>
{
    simd_vector<T, rows*(cols1 + cols2)> result;

    if constexpr (axis == axis::row)
    {
        // Row-major: copy row by row
        for (size_t r = 0; r < rows; ++r)
        {
            // Copy left block's row
            for (size_t c = 0; c < cols1; ++c)
            {
                result[r * (cols1 + cols2) + c] = left.at(r, c);
            }
            // Copy right block's row
            for (size_t c = 0; c < cols2; ++c)
            {
                result[r * (cols1 + cols2) + cols1 + c] = right.at(r, c);
            }
        }
    }
    else
    {
        // Column-major: convert to row-major, concatenate, convert back
        auto left_row   = simd_block<T, rows, cols1, axis::row>(left);
        auto right_row  = simd_block<T, rows, cols2, axis::row>(right);
        auto result_row = simd_hcat_reference(left_row, right_row);
        return simd_block<T, rows, cols1 + cols2, axis>(result_row);
    }

    return simd_block<T, rows, cols1 + cols2, axis>(result);
}

// Optimized horizontal concatenation for common sizes
template <typename T, size_t rows, size_t cols1, size_t cols2, axis axis>
inline auto simd_hcat(const simd_block<T, rows, cols1, axis>& left, const simd_block<T, rows, cols2, axis>& right) -> simd_block<T, rows, cols1 + cols2, axis>
{
    // For 32-bit types with small common sizes, use intrinsics optimizations
    if constexpr (sizeof(T) == 4 && axis == axis::row)
    {

        // 2x1 + 2x1 -> 2x2 (4 elements total)
        if constexpr (rows == 2 && cols1 == 1 && cols2 == 1)
        {
#ifdef __ARM_NEON
            float32x2_t left_vec  = vld1_f32(reinterpret_cast<const float*>(&left.raw()));
            float32x2_t right_vec = vld1_f32(reinterpret_cast<const float*>(&right.raw()));
            float32x4_t result    = vcombine_f32(left_vec, right_vec);

            simd_vector<T, 4> out;
            vst1q_f32(reinterpret_cast<float*>(&out), result);
            return simd_block<T, rows, cols1 + cols2, axis>(out);
#elif defined(__x86_64__)
            __m64 left_vec  = _mm_loadu_si64(reinterpret_cast<const float*>(&left.raw()));
            __m64 right_vec = _mm_loadu_si64(reinterpret_cast<const float*>(&right.raw()));
            __m128 result   = _mm_set_ps(reinterpret_cast<const float*>(&right.raw())[1], reinterpret_cast<const float*>(&right.raw())[0], reinterpret_cast<const float*>(&left.raw())[1], reinterpret_cast<const float*>(&left.raw())[0]);

            simd_vector<T, 4> out;
            _mm_storeu_ps(reinterpret_cast<float*>(&out), result);
            return simd_block<T, rows, cols1 + cols2, axis>(out);
#endif
        }

        // 1x2 + 1x2 -> 1x4 (4 elements total)
        else if constexpr (rows == 1 && cols1 == 2 && cols2 == 2)
        {
#ifdef __ARM_NEON
            float32x2_t left_vec  = vld1_f32(reinterpret_cast<const float*>(&left.raw()));
            float32x2_t right_vec = vld1_f32(reinterpret_cast<const float*>(&right.raw()));
            float32x4_t result    = vcombine_f32(left_vec, right_vec);

            simd_vector<T, 4> out;
            vst1q_f32(reinterpret_cast<float*>(&out), result);
            return simd_block<T, rows, cols1 + cols2, axis>(out);
#elif defined(__x86_64__)
            __m128 left_vec  = _mm_castsi128_ps(_mm_loadu_si64(reinterpret_cast<const float*>(&left.raw())));
            __m128 right_vec = _mm_castsi128_ps(_mm_loadu_si64(reinterpret_cast<const float*>(&right.raw())));
            __m128 result    = _mm_shuffle_ps(left_vec, right_vec, _MM_SHUFFLE(1, 0, 1, 0));

            simd_vector<T, 4> out;
            _mm_storeu_ps(reinterpret_cast<float*>(&out), result);
            return simd_block<T, rows, cols1 + cols2, axis>(out);
#endif
        }
    }
    // For 64-bit types with small common sizes
    else if constexpr (sizeof(T) == 8 && axis == axis::row)
    {
        // 2x1 + 2x1 -> 2x2 (4 elements total, each 64-bit)
        if constexpr (rows == 2 && cols1 == 1 && cols2 == 1)
        {
#ifdef __ARM_NEON
            // Load left=[a,b] and right=[c,d] where result should be [[a,c],[b,d]] in row-major
            float64x2_t left_vec  = vld1q_f64(reinterpret_cast<const double*>(&left.raw())); // [a, b]
            float64x2_t right_vec = vld1q_f64(reinterpret_cast<const double*>(&right.raw())); // [c, d]

            // Interleave to create [a, c, b, d]
            float64x2_t row0 = vzip1q_f64(left_vec, right_vec); // [a, c]
            float64x2_t row1 = vzip2q_f64(left_vec, right_vec); // [b, d]

            simd_vector<T, 4> out;
            vst1q_f64(reinterpret_cast<double*>(&out), row0);
            vst1q_f64(reinterpret_cast<double*>(&out) + 2, row1);
            return simd_block<T, rows, cols1 + cols2, axis>(out);
#elif defined(__x86_64__)
            // Load left=[a,b] and right=[c,d] where result should be [[a,c],[b,d]] in row-major
            __m128d left_vec  = _mm_loadu_pd(reinterpret_cast<const double*>(&left.raw())); // [a, b]
            __m128d right_vec = _mm_loadu_pd(reinterpret_cast<const double*>(&right.raw())); // [c, d]

            // Interleave to create [a, c, b, d]
            __m128d row0 = _mm_unpacklo_pd(left_vec, right_vec); // [a, c]
            __m128d row1 = _mm_unpackhi_pd(left_vec, right_vec); // [b, d]

            simd_vector<T, 4> out;
            _mm_storeu_pd(reinterpret_cast<double*>(&out), row0);
            _mm_storeu_pd(reinterpret_cast<double*>(&out) + 2, row1);
            return simd_block<T, rows, cols1 + cols2, axis>(out);
#endif
        }
    }

    // Fall back to reference implementation for other cases
    return simd_hcat_reference(left, right);
}

// Reference implementation for vertical concatenation
template <typename T, size_t rows1, size_t rows2, size_t cols, axis axis>
inline auto simd_vcat_reference(const simd_block<T, rows1, cols, axis>& top, const simd_block<T, rows2, cols, axis>& bottom) -> simd_block<T, rows1 + rows2, cols, axis>
{
    simd_vector<T, (rows1 + rows2) * cols> result;

    if constexpr (axis == axis::col)
    {
        // Column-major: copy column by column
        for (size_t c = 0; c < cols; ++c)
        {
            // Copy top block's column
            for (size_t r = 0; r < rows1; ++r)
            {
                result[c * (rows1 + rows2) + r] = top.at(r, c);
            }
            // Copy bottom block's column
            for (size_t r = 0; r < rows2; ++r)
            {
                result[c * (rows1 + rows2) + rows1 + r] = bottom.at(r, c);
            }
        }
    }
    else
    {
        // Row-major: convert to column-major, concatenate, convert back
        auto top_col    = simd_block<T, rows1, cols, axis::col>(top);
        auto bottom_col = simd_block<T, rows2, cols, axis::col>(bottom);
        auto result_col = simd_vcat_reference(top_col, bottom_col);
        return simd_block<T, rows1 + rows2, cols, axis>(result_col);
    }

    return simd_block<T, rows1 + rows2, cols, axis>(result);
}

// Optimized vertical concatenation for common sizes
template <typename T, size_t rows1, size_t rows2, size_t cols, axis axis>
inline auto simd_vcat(const simd_block<T, rows1, cols, axis>& top, const simd_block<T, rows2, cols, axis>& bottom) -> simd_block<T, rows1 + rows2, cols, axis>
{
    // For 32-bit types with small common sizes, use intrinsics optimizations
    if constexpr (sizeof(T) == 4 && axis == axis::col)
    {

        // 1x2 + 1x2 -> 2x2 (4 elements total)
        if constexpr (rows1 == 1 && rows2 == 1 && cols == 2)
        {
#ifdef __ARM_NEON
            float32x2_t top_vec    = vld1_f32(reinterpret_cast<const float*>(&top.raw()));
            float32x2_t bottom_vec = vld1_f32(reinterpret_cast<const float*>(&bottom.raw()));
            float32x4_t result     = vcombine_f32(top_vec, bottom_vec);

            simd_vector<T, 4> out;
            vst1q_f32(reinterpret_cast<float*>(&out), result);
            return simd_block<T, rows1 + rows2, cols, axis>(out);
#elif defined(__x86_64__)
            __m128 top_vec    = _mm_castsi128_ps(_mm_loadu_si64(reinterpret_cast<const float*>(&top.raw())));
            __m128 bottom_vec = _mm_castsi128_ps(_mm_loadu_si64(reinterpret_cast<const float*>(&bottom.raw())));
            __m128 result     = _mm_shuffle_ps(top_vec, bottom_vec, _MM_SHUFFLE(1, 0, 1, 0));

            simd_vector<T, 4> out;
            _mm_storeu_ps(reinterpret_cast<float*>(&out), result);
            return simd_block<T, rows1 + rows2, cols, axis>(out);
#endif
        }

        // 2x1 + 2x1 -> 4x1 (4 elements total)
        else if constexpr (rows1 == 2 && rows2 == 2 && cols == 1)
        {
#ifdef __ARM_NEON
            float32x2_t top_vec    = vld1_f32(reinterpret_cast<const float*>(&top.raw()));
            float32x2_t bottom_vec = vld1_f32(reinterpret_cast<const float*>(&bottom.raw()));
            float32x4_t result     = vcombine_f32(top_vec, bottom_vec);

            simd_vector<T, 4> out;
            vst1q_f32(reinterpret_cast<float*>(&out), result);
            return simd_block<T, rows1 + rows2, cols, axis>(out);
#elif defined(__x86_64__)
            __m128 result = _mm_set_ps(reinterpret_cast<const float*>(&bottom.raw())[1], reinterpret_cast<const float*>(&bottom.raw())[0], reinterpret_cast<const float*>(&top.raw())[1], reinterpret_cast<const float*>(&top.raw())[0]);

            simd_vector<T, 4> out;
            _mm_storeu_ps(reinterpret_cast<float*>(&out), result);
            return simd_block<T, rows1 + rows2, cols, axis>(out);
#endif
        }
    }
    // For 64-bit types with small common sizes
    else if constexpr (sizeof(T) == 8 && axis == axis::col)
    {
        // 1x2 + 1x2 -> 2x2 (4 elements total, each 64-bit)
        if constexpr (rows1 == 1 && rows2 == 1 && cols == 2)
        {
#ifdef __ARM_NEON
            // Load top=[a,b] and bottom=[c,d] where result should be [[a,b],[c,d]] in col-major: [a,c,b,d]
            float64x2_t top_vec    = vld1q_f64(reinterpret_cast<const double*>(&top.raw())); // [a, b]
            float64x2_t bottom_vec = vld1q_f64(reinterpret_cast<const double*>(&bottom.raw())); // [c, d]

            // Interleave to create [a, c, b, d] for column-major
            float64x2_t col0 = vzip1q_f64(top_vec, bottom_vec); // [a, c]
            float64x2_t col1 = vzip2q_f64(top_vec, bottom_vec); // [b, d]

            simd_vector<T, 4> out;
            vst1q_f64(reinterpret_cast<double*>(&out), col0);
            vst1q_f64(reinterpret_cast<double*>(&out) + 2, col1);
            return simd_block<T, rows1 + rows2, cols, axis>(out);
#elif defined(__x86_64__)
            // Load top=[a,b] and bottom=[c,d] where result should be [[a,b],[c,d]] in col-major: [a,c,b,d]
            __m128d top_vec    = _mm_loadu_pd(reinterpret_cast<const double*>(&top.raw())); // [a, b]
            __m128d bottom_vec = _mm_loadu_pd(reinterpret_cast<const double*>(&bottom.raw())); // [c, d]

            // Interleave to create [a, c, b, d] for column-major
            __m128d col0 = _mm_unpacklo_pd(top_vec, bottom_vec); // [a, c]
            __m128d col1 = _mm_unpackhi_pd(top_vec, bottom_vec); // [b, d]

            simd_vector<T, 4> out;
            _mm_storeu_pd(reinterpret_cast<double*>(&out), col0);
            _mm_storeu_pd(reinterpret_cast<double*>(&out) + 2, col1);
            return simd_block<T, rows1 + rows2, cols, axis>(out);
#endif
        }
    }

    // Fall back to reference implementation for other cases
    return simd_vcat_reference(top, bottom);
}

// ==============================================================================
//                           SIMD BLOCK SLICING FUNCTIONS
// ==============================================================================

// Reference implementation for 2D slice function
template <typename T, size_t src_rows, size_t src_cols, size_t slice_rows, size_t slice_cols, axis axis>
inline auto simd_slice_reference(const simd_block<T, src_rows, src_cols, axis>& source, size_t start_row, size_t start_col) -> simd_block<T, slice_rows, slice_cols, axis>
{
    static_assert(slice_rows <= src_rows, "Slice rows must not exceed source rows");
    static_assert(slice_cols <= src_cols, "Slice cols must not exceed source cols");

    simd_vector<T, slice_rows * slice_cols> result;

    if constexpr (axis == axis::row)
    {
        // Row-major: copy row by row
        for (size_t r = 0; r < slice_rows; ++r)
        {
            for (size_t c = 0; c < slice_cols; ++c)
            {
                result[r * slice_cols + c] = source.at(start_row + r, start_col + c);
            }
        }
    }
    else
    {
        // Column-major: copy column by column
        for (size_t c = 0; c < slice_cols; ++c)
        {
            for (size_t r = 0; r < slice_rows; ++r)
            {
                result[c * slice_rows + r] = source.at(start_row + r, start_col + c);
            }
        }
    }

    return simd_block<T, slice_rows, slice_cols, axis>(result);
}

// Optimized slicing for common sizes
template <typename T, size_t src_rows, size_t src_cols, size_t slice_rows, size_t slice_cols, axis axis>
inline auto simd_slice(const simd_block<T, src_rows, src_cols, axis>& source, size_t start_row, size_t start_col) -> simd_block<T, slice_rows, slice_cols, axis>
{
    static_assert(slice_rows <= src_rows, "Slice rows must not exceed source rows");
    static_assert(slice_cols <= src_cols, "Slice cols must not exceed source cols");

    // For now, skip intrinsics for slice operations - they need more careful analysis
    // Focus on getting transpose and concatenation right first

    // Fall back to reference implementation for all cases
    return simd_slice_reference<T, src_rows, src_cols, slice_rows, slice_cols, axis>(source, start_row, start_col);
}

// Scalar left-hand operators for simd_block
template <typename T, size_t rows, size_t cols, axis axis>
inline simd_block<T, rows, cols, axis> operator+(T scalar, const simd_block<T, rows, cols, axis>& block)
{
    return block + scalar;
}

template <typename T, size_t rows, size_t cols, axis axis>
inline simd_block<T, rows, cols, axis> operator*(T scalar, const simd_block<T, rows, cols, axis>& block)
{
    return block * scalar;
}

// ==============================================================================
//                           SIMD_BLOCK WRAPPER FUNCTIONS
// ==============================================================================

// Transpose operations for simd_block
template <typename T, size_t rows, size_t cols, axis axis_v>
inline auto simd_transpose_block(const simd_block<T, rows, cols, axis_v>& block)
{
    // Transpose switches from Row to Col or Col to Row
    constexpr axis target_axis = (axis_v == axis::row) ? axis::col : axis::row;
    auto transposed_vec        = simd_transpose_block<T, rows, cols, axis, target_axis>(block.raw());
    return simd_block<T, cols, rows, target_axis>(transposed_vec);
}

template <typename T, size_t rows, size_t cols, axis axis_v>
inline auto simd_transpose_block_reference(const simd_block<T, rows, cols, axis_v>& block)
{
    // Transpose switches from Row to Col or Col to Row
    constexpr axis target_axis = (axis_v == axis::row) ? axis::col : axis::row;
    auto transposed_vec        = simd_transpose_block_reference<T, rows, cols, axis, target_axis>(block.raw());
    return simd_block<T, cols, rows, target_axis>(transposed_vec);
}

// Note: simd_hcat and simd_vcat functions for simd_block are already defined above

// Note: simd_slice and simd_slice_reference functions for simd_block are already defined above

// Test functions for compilation (removed constexpr due to intrinsics)
// These will be optimized at runtime instead of compile-time

// ==============================================================================
//                           GRAPH INPUT TOKEN
// ==============================================================================

// Token for representing external inputs in computation graphs
template <size_t input_index>
struct input_token
{
    static constexpr auto index = input_index;
};

template <typename T>
concept is_input_token = requires { T::index; } && std::is_same_v<decltype(T::index), const size_t>;
