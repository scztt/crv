#pragma once

#include <basic_types.hpp> // For simd::block
#include <simd/block.hpp>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <tuple>
#include <utility>

// ==============================================================================
//                           META-ITERATOR DESIGN
// ==============================================================================
// Combines multiple iterators with different step patterns into a single
// meta-iterator that efficiently traverses an MxN space with minimal overhead
// ==============================================================================

namespace phs::meta_iter
{

// ==============================================================================
//                           ITERATOR CONCEPTS
// ==============================================================================

enum class iteration_type
{
    value, // iterator returns values for the current row/column
    delta, // iterator returns delta from previous iteration step
};

// Iterator concept - each iterator must have static step sizes, prepare_next(), and get()
template <typename T>
concept is_iterator = requires(T t) {
    // { std::remove_reference_t<T>::row_step } -> std::convertible_to<size_t>;
    // { std::remove_reference_t<T>::col_step } -> std::convertible_to<size_t>;
    // { std::remove_reference_t<T>::type } -> std::convertible_to<iteration_type>;
    // { t.prepare_next() } -> std::same_as<void>;
    { t.get() };
    // { t.get_delta() };
};

// Compile-time step pattern identification
template <size_t RowStep, size_t ColStep>
struct step_pattern
{
    static constexpr size_t row_step = RowStep;
    static constexpr size_t col_step = ColStep;
};

// Extract unique step patterns from iterator types
template <is_iterator... Iterators>
struct unique_step_patterns
{
    // TODO: Implement actual deduplication for identical step patterns
    // For now, assume each iterator might have unique steps
    using type = std::tuple<step_pattern<Iterators::row_step, Iterators::col_step>...>;
};

template <u32 row_step_v, u32 col_step_v, iteration_type type_v, typename polynomial_t>
struct polynomial_iterator
{
    static constexpr auto type     = type_v;
    static constexpr auto row_step = row_step_v;
    static constexpr auto col_step = col_step_v;

    const polynomial_t polynomial;

    polynomial_iterator(polynomial_t p)
        : polynomial{ std::move(p) }
    {
    }
};

// Lightweight step counter for a specific pattern
template <size_t RowStep, size_t ColStep>
struct step_counter
{
    size_t row_count = 0;
    size_t col_count = 0;

    // Check if this pattern should increment at current global position
    [[nodiscard]] constexpr bool should_increment(size_t global_row, size_t global_col) const
    {
        return (global_row % RowStep == 0) && (global_col % ColStep == 0);
    }

    // Update internal counters (for potential future use)
    constexpr void update(size_t global_row, size_t global_col)
    {
        row_count = global_row / RowStep;
        col_count = global_col / ColStep;
    }
};

// Meta-iterator that orchestrates multiple iterators with different step patterns
// Uses largest step size as meta-step, calls smaller iterators multiple times
template <size_t MetaRowStep, size_t MetaColStep, is_iterator... Iterators>
struct meta_iterator
{
    static constexpr auto row_step = MetaRowStep;
    static constexpr auto col_step = MetaColStep;

    std::tuple<Iterators...> iterators_;

    // Helper to conditionally increment an iterator if position matches its step pattern
    template <typename Iter>
    static constexpr void maybe_increment(Iter& iter, size_t current_row, size_t current_col)
    {
        using IterType = std::remove_reference_t<Iter>;
        // Check if this iterator should increment at the current position
        if ((current_row % IterType::row_step == 0) && (current_col % IterType::col_step == 0))
        {
            iter.prepare_next();
        }
    }

public:
    explicit meta_iterator(Iterators&&... iters)
        : iterators_(std::forward<Iterators>(iters)...)
    {
    }

    // Single step: increment each iterator if the position matches its pattern
    void step(size_t current_row = 0, size_t current_col = 0)
    {
        std::apply(
            [&](auto&... iters)
            {
                (maybe_increment(iters, current_row, current_col), ...);
            },
            iterators_);
    }

    // Access individual iterators
    template <size_t Index>
    constexpr auto& get()
    {
        return std::get<Index>(iterators_);
    }

    template <size_t Index>
    constexpr const auto& get() const
    {
        return std::get<Index>(iterators_);
    }
};

// Factory function for clean construction
template <size_t MetaRowStep, size_t MetaColStep, is_iterator... Iterators>
constexpr auto make_meta_iterator(Iterators&&... iters)
{
    return meta_iterator<MetaRowStep, MetaColStep, Iterators...>(std::forward<Iterators>(iters)...);
}

// Optimized version for same-step iterators (should be super efficient)
template <size_t RowStep, size_t ColStep, is_iterator... SameStepIterators>
    requires(
        ((std::remove_reference_t<SameStepIterators>::row_step == RowStep) && ...)
        && ((std::remove_reference_t<SameStepIterators>::col_step == ColStep) && ...))
struct alignas(16) uniform_meta_iterator
{
    static constexpr auto row_step = RowStep;
    static constexpr auto col_step = ColStep;

    alignas(16) std::tuple<SameStepIterators...> iterators_;

public:
    explicit uniform_meta_iterator(SameStepIterators&&... iters)
        : iterators_(std::forward<SameStepIterators>(iters)...)
    {
    }

    // Ultra-minimal loop - should compile to near-optimal assembly
    void traverse(size_t total_rows, size_t total_cols)
    {
        for (size_t row = 0; row < total_rows; row += RowStep)
        {
            for (size_t col = 0; col < total_cols; col += ColStep)
            {
                // Increment all iterators together (they all have same step)
                std::apply(
                    [](auto&... iters)
                    {
                        (iters.prepare_next(), ...);
                    },
                    iterators_);
            }
        }
    }

    // Single step for external control
    void step(size_t current_row, size_t current_col)
    {
        (void)current_row;
        (void)current_col; // Suppress unused parameter warnings
        assert((current_row % RowStep == 0) && (current_col % ColStep == 0) && "Uniform meta-iterator step called at invalid position");
        std::apply(
            [](auto&... iters)
            {
                (iters.prepare_next(), ...);
            },
            iterators_);
    }

    // Access individual iterators
    template <size_t Index>
    constexpr auto& get()
    {
        return std::get<Index>(iterators_);
    }

    template <size_t Index>
    constexpr const auto& get() const
    {
        return std::get<Index>(iterators_);
    }
};

// Factory for uniform step iterators
template <size_t RowStep, size_t ColStep, is_iterator... SameStepIterators>
    requires(
        ((std::remove_reference_t<SameStepIterators>::row_step == RowStep) && ...)
        && ((std::remove_reference_t<SameStepIterators>::col_step == ColStep) && ...))
constexpr auto make_uniform_meta_iterator(SameStepIterators&&... iters)
{
    return uniform_meta_iterator<RowStep, ColStep, SameStepIterators...>(std::forward<SameStepIterators>(iters)...);
}

// ==============================================================================
//                           ENHANCED ITERATOR TYPES
// ==============================================================================

// 1. Base SIMD iterator with get() method
template <typename T, size_t RowStep, size_t ColStep>
class simd_iterator
{
public:
    static constexpr size_t row_step   = RowStep;
    static constexpr size_t col_step   = ColStep;
    static constexpr size_t block_size = RowStep * ColStep;

    using value_type = T;
    using simd_type  = simd::block<T, RowStep, ColStep, axis::col>;

private:
    simd_type current_data;

public:
    explicit simd_iterator(T initial_value = T{})
        : current_data(initial_value)
    {
    }

    void prepare_next()
    {
        // Stub: advance to next block
        for (size_t i = 0; i < block_size; ++i)
        {
            current_data[i] = static_cast<T>(current_data[i] + 1); // Placeholder logic
        }
    }

    const simd_type& get() const
    {
        return current_data;
    }
    simd_type& get()
    {
        return current_data;
    }
};

// 2. Uniform meta-iterator - zero-cost forwarding to uniform iterators
template <size_t RowStep, size_t ColStep, is_iterator... SameStepIterators>
    requires(
        ((std::remove_reference_t<SameStepIterators>::row_step == RowStep) && ...)
        && ((std::remove_reference_t<SameStepIterators>::col_step == ColStep) && ...))
class uniform_simd_meta_iterator
{
public:
    static constexpr size_t row_step = RowStep;
    static constexpr size_t col_step = ColStep;

private:
    alignas(64) std::tuple<SameStepIterators...> iterators_;

public:
    explicit uniform_simd_meta_iterator(SameStepIterators&&... iters)
        : iterators_(std::forward<SameStepIterators>(iters)...)
    {
    }

    // Zero-cost forwarding - all iterators have same step size
    void prepare_next()
    {
        std::apply(
            [](auto&... iters)
            {
                (iters.prepare_next(), ...);
            },
            iterators_);
    }

    // Return tuple of all iterator get() results
    auto get() const
    {
        return std::apply(
            [](const auto&... iters)
            {
                return std::make_tuple(iters.get()...);
            },
            iterators_);
    }

    // Access individual iterators
    template <size_t Index>
    constexpr auto& get_iterator()
    {
        return std::get<Index>(iterators_);
    }

    template <size_t Index>
    constexpr const auto& get_iterator() const
    {
        return std::get<Index>(iterators_);
    }
};

// 3. Iterator merger - combines two iterators horizontally or vertically
template <typename Iter1, typename Iter2, bool Horizontal = true>
class iterator_merger
{
public:
    static constexpr size_t row_step =
        Horizontal ? (Iter1::row_step > Iter2::row_step ? Iter1::row_step : Iter2::row_step) : Iter1::row_step + Iter2::row_step;
    static constexpr size_t col_step =
        Horizontal ? Iter1::col_step + Iter2::col_step : (Iter1::col_step > Iter2::col_step ? Iter1::col_step : Iter2::col_step);

private:
    Iter1 iter1_;
    Iter2 iter2_;

public:
    explicit iterator_merger(Iter1&& iter1, Iter2&& iter2)
        : iter1_(std::forward<Iter1>(iter1)),
          iter2_(std::forward<Iter2>(iter2))
    {
    }

    void prepare_next()
    {
        iter1_.prepare_next();
        iter2_.prepare_next();
    }

    auto get() const
    {
        // TODO: Implement proper simd::block merging for iterator_merger
        static_assert(false, "iterator_merger not yet implemented for simd::block");
    }
};

// Helper functions for creating mergers
// TODO: Re-implement these helpers once simd::block merging is implemented
// template<typename Iter1, typename Iter2>
// constexpr auto merge_horizontal_iterators(Iter1&& iter1, Iter2&& iter2);
//
// template<typename Iter1, typename Iter2>
// constexpr auto merge_vertical_iterators(Iter1&& iter1, Iter2&& iter2);

// 4. Iterator adapter - extracts smaller blocks from larger iterator
template <typename InnerIterator, size_t AdapterRowStep, size_t AdapterColStep>
class iterator_adapter
{
public:
    static constexpr size_t row_step           = AdapterRowStep;
    static constexpr size_t col_step           = AdapterColStep;
    static constexpr size_t adapter_block_size = AdapterRowStep * AdapterColStep;

    static constexpr size_t inner_row_step   = InnerIterator::row_step;
    static constexpr size_t inner_col_step   = InnerIterator::col_step;
    static constexpr size_t inner_block_size = inner_row_step * inner_col_step;

    // How many adapter blocks fit in one inner block
    static constexpr size_t blocks_per_fetch = inner_block_size / adapter_block_size;
    static_assert(inner_block_size >= adapter_block_size, "Adapter block must be smaller than or equal to inner block");
    static_assert(inner_block_size % adapter_block_size == 0, "Inner block size must be divisible by adapter block size");

    using simd_type = simd::block<typename InnerIterator::value_type, AdapterRowStep, AdapterColStep, axis::col>;

private:
    InnerIterator inner_iter_;
    typename InnerIterator::simd_type cached_data_;
    size_t current_sub_block_ = 0;
    bool cache_valid_         = false;

public:
    explicit iterator_adapter(InnerIterator&& inner)
        : inner_iter_(std::forward<InnerIterator>(inner))
    {
    }

    void prepare_next()
    {
        current_sub_block_++;

        // Only fetch new data when we've exhausted current cache
        if (current_sub_block_ >= blocks_per_fetch)
        {
            inner_iter_.prepare_next();
            cached_data_       = inner_iter_.get();
            current_sub_block_ = 0;
            cache_valid_       = true;
        }
        else if (!cache_valid_)
        {
            // First call - need to fetch initial data
            cached_data_ = inner_iter_.get();
            cache_valid_ = true;
        }
    }

    simd_type get() const
    {
        assert(cache_valid_ && "Must call prepare_next() before get()");

        simd_type result;
        size_t start_offset = current_sub_block_ * adapter_block_size;

        for (size_t i = 0; i < adapter_block_size; ++i)
        {
            result[i] = cached_data_[start_offset + i];
        }

        return result;
    }
};

// Helper function for creating adapters
template <size_t AdapterRowStep, size_t AdapterColStep, typename InnerIterator>
constexpr auto make_iterator_adapter(InnerIterator&& inner)
{
    return iterator_adapter<InnerIterator, AdapterRowStep, AdapterColStep>(std::forward<InnerIterator>(inner));
}

// ==============================================================================
//                           SIMD BLOCK ITERATORS
// ==============================================================================

// Read iterator that reads from block_memory and returns simd::block
template <size_t Rows, size_t Cols, typename BlockMemoryRef>
class read_iterator
{
public:
    static constexpr size_t row_step = 1; // Always step by 1 for now
    static constexpr size_t col_step = 1;
    static constexpr size_t rows     = Rows;
    static constexpr size_t cols     = Cols;

    using memory_type     = std::remove_reference_t<BlockMemoryRef>;
    using value_type      = float; // TODO: deduce from memory_type
    using simd_block_type = simd::block<value_type, Rows, Cols, axis::col>;

private:
    BlockMemoryRef const& memory_ref_;
    size_t current_row_ = 0;
    size_t current_col_ = 0;

public:
    explicit read_iterator(BlockMemoryRef const& memory_ref)
        : memory_ref_(memory_ref)
    {
    }

    void prepare_next()
    {
        // Update position by column steps according to block size
        current_col_ += cols;
        if (current_col_ >= memory_ref_.cols())
        {
            current_col_ = 0;
            current_row_ += rows;
            if (current_row_ >= memory_ref_.rows())
            {
                current_row_ = 0; // Wrap around
            }
        }
    }

    simd_block_type get() const
    {
        return memory_ref_.template load_simd<Rows, Cols>(current_row_, current_col_);
    }

    // Access current position (for debugging)
    [[nodiscard]] size_t row() const
    {
        return current_row_;
    }
    [[nodiscard]] size_t col() const
    {
        return current_col_;
    }
};

// Operation iterator that applies a lambda to its inputs
template <size_t Rows, size_t Cols, typename Lambda>
class operation_iterator
{
public:
    static constexpr size_t row_step = 1; // No-op increment
    static constexpr size_t col_step = 1;
    static constexpr size_t rows     = Rows;
    static constexpr size_t cols     = Cols;

    using simd_block_type = simd::block<float, Rows, Cols, axis::col>; // TODO: deduce from lambda return type

private:
    Lambda lambda_;

public:
    operation_iterator(const Lambda& lambda)
        : lambda_(lambda)
    {
    }

    operation_iterator(Lambda&& lambda)
        : lambda_(std::move(lambda))
    {
    }

    void prepare_next()
    {
        // No-op: position handled by input iterators
    }

    // Variadic get that forwards arguments to the lambda
    template <typename... Args>
    auto get(Args&&... args) const
    {
        return lambda_(std::forward<Args>(args)...);
    }

    // Also provide parameter-less get for compatibility (calls lambda with no args)
    simd_block_type get() const
    {
        return lambda_();
    }
};

// Helper factory functions
template <size_t Rows, size_t Cols, typename BlockMemoryRef>
auto make_read_iterator(BlockMemoryRef const& memory_ref)
{
    return read_iterator<Rows, Cols, std::remove_cvref_t<BlockMemoryRef>>(memory_ref);
}

template <size_t Rows, size_t Cols, typename Lambda>
auto make_operation_iterator(Lambda&& lambda)
{
    using clean_lambda = std::remove_cvref_t<Lambda>;
    return operation_iterator<Rows, Cols, clean_lambda>(std::forward<Lambda>(lambda));
}

} // namespace phs::meta_iter

// ==============================================================================
//                              USAGE EXAMPLE
// ==============================================================================
#if 0
// Example iterator types
struct fast_iterator {
    static constexpr size_t row_step = 1;
    static constexpr size_t col_step = 1;
    void prepare_next() { /* process every element */ }
};

struct medium_iterator {
    static constexpr size_t row_step = 1;
    static constexpr size_t col_step = 4;
    void prepare_next() { /* process every 4th column */ }
};

struct slow_iterator {
    static constexpr size_t row_step = 4;
    static constexpr size_t col_step = 4;
    void prepare_next() { /* process every 4x4 block */ }
};

// Usage:
auto meta = meta_iter::make_meta_iterator<2, 2>(
    fast_iterator{}, medium_iterator{}, slow_iterator{});

meta.traverse(64, 64);  // Process 64x64 space with 2x2 meta-steps

// Optimized case - all iterators have same step:
auto uniform = meta_iter::make_uniform_meta_iterator<1, 1>(
    fast_iterator{}, fast_iterator{}, fast_iterator{});

uniform.traverse(64, 64);  // Should compile to super-clean loop
#endif
