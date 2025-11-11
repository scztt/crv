#pragma once

#include <cstddef>

namespace phs::meta_iter
{

// Configurable factor requirement - total area must be divisible by this
constexpr size_t area_factor = 2; // Set to 1 to allow all areas, or 2 to require even areas

// Basic transformation building blocks
enum class direction
{
    row,
    col
};

struct dim
{
    size_t rows;
    size_t cols;
    constexpr bool operator==(const dim& other) const
    {
        return rows == other.rows && cols == other.cols;
    }
};

struct iterator
{
    constexpr iterator(size_t row, size_t col)
        : dimensions{ row, col }
    {
    }
    const dim dimensions;

    constexpr bool operator==(const iterator& other) const
    {
        return dimensions == other.dimensions;
    }
    constexpr dim dim() const
    {
        return dimensions;
    }
};

template <typename inner_t>
struct grow
{
    size_t factor;
    direction dir;
    inner_t inner;

    constexpr dim dim() const
    {
        if (dir == direction::row)
        {
            return { inner.dim().rows * factor, inner.dim().cols };
        }
        else
        {
            return { inner.dim().rows, inner.dim().cols * factor };
        }
    }
    constexpr bool operator==(const grow<inner_t>& other) const
    {
        return factor == other.factor && dir == other.dir && inner == other.inner;
    }
};

template <typename inner_t>
struct shrink
{
    size_t factor;
    direction dir;
    inner_t inner;

    constexpr dim dim() const
    {
        if (dir == direction::row)
        {
            return { inner.dim().rows / factor, inner.dim().cols };
        }
        else
        {
            return { inner.dim().rows, inner.dim().cols / factor };
        }
    }

    constexpr bool operator==(const shrink<inner_t>& other) const
    {
        return factor == other.factor && dir == other.dir && inner == other.inner;
    }
};

template <typename inner_t>
struct parallel
{
    size_t count;
    direction dir;
    inner_t inner;

    constexpr dim dim() const
    {
        if (dir == direction::row)
        {
            return { inner.dim().rows * count, inner.dim().cols };
        }
        else
        {
            return { inner.dim().rows, inner.dim().cols * count };
        }
    }
    constexpr bool operator==(const parallel<inner_t>& other) const
    {
        return count == other.count && dir == other.dir && inner == other.inner;
    }
};

// Degenerate marker
struct degenerate
{
    constexpr bool operator==(const degenerate&) const
    {
        return true;
    }
};

// Axis specification for nested transformations
enum class transform_axis
{
    iteration_axis,
    cross_axis
};

// Template version for compile-time usage
template <dim source, dim target, direction iter_dir>
constexpr auto find_transform()
{
    // Direct match - return the source iterator
    if constexpr (source == target)
    {
        return iterator{ source.rows, source.cols };
    }
    else
    {
        constexpr auto source_iterator = iterator{ source.rows, source.cols };
        constexpr auto target_iterator = iterator{ target.rows, target.cols };

        // RULES:
        // 1) GROW along iteration axis (any factor allowed as long as total area divisible by AREA_FACTOR)
        // 2) SHRINK along iteration axis (only if total area divisible by AREA_FACTOR)
        // 3) PARALLEL across iteration axis (any factor allowed as long as total
        //   area divisible by AREA_FACTOR)
        // 4) DEGENERATE if we cannot reach the target by any of 1, 2, 3.

        constexpr auto iteration_axis = [=]()
        {
            if constexpr ((iter_dir == direction::col && source.cols > target.cols))
            {
                return shrink{ source.cols / target.cols, direction::col, source_iterator };
            }
            else if constexpr ((iter_dir == direction::col && source.cols < target.cols))
            {
                return grow{ target.cols / source.cols, direction::col, source_iterator };
            }
            else if constexpr ((iter_dir == direction::row && source.rows > target.rows))
            {
                return shrink{ source.rows / target.rows, direction::row, source_iterator };
            }
            else if constexpr ((iter_dir == direction::row && source.rows < target.rows))
            {
                return grow{ target.rows / source.rows, direction::row, source_iterator };
            }
            else
            {
                return source_iterator;
            }
        }();

        constexpr auto cross_axis = [=]()
        {
            if constexpr ((iter_dir == direction::col && source.rows < target.rows))
            {
                return parallel{ target.rows / source.rows, direction::row, iteration_axis };
            }
            else if constexpr ((iter_dir == direction::row && source.cols < target.cols))
            {
                return parallel{ target.cols / source.cols, direction::col, iteration_axis };
            }
            else if constexpr (
                (iter_dir == direction::col && source.rows == target.rows) || (iter_dir == direction::row && source.cols == target.cols))
            {
                return iteration_axis;
            }
            else
            {
                return degenerate{};
            }
        }();

        return cross_axis;
    }
}

// Unit tests as static assertions
namespace tests
{

// Direct transformations
static_assert(find_transform<{ 1, 4 }, { 1, 4 }, direction::col>() == iterator{ 1, 4 });
static_assert(find_transform<{ 2, 2 }, { 2, 2 }, direction::col>() == iterator{ 2, 2 });

// Growing transformations
static_assert(find_transform<{ 1, 2 }, { 1, 4 }, direction::col>() == grow{ 2, direction::col, iterator{ 1, 2 } });
static_assert(find_transform<{ 2, 1 }, { 4, 1 }, direction::row>() == grow{ 2, direction::row, iterator{ 2, 1 } });
static_assert(find_transform<{ 2, 1 }, { 6, 1 }, direction::row>() == grow{ 3, direction::row, iterator{ 2, 1 } });
static_assert(find_transform<{ 1, 2 }, { 1, 10 }, direction::col>() == grow{ 5, direction::col, iterator{ 1, 2 } });

// Shrinking transformations
static_assert(find_transform<{ 4, 4 }, { 1, 4 }, direction::row>() == shrink{ 4, direction::row, iterator{ 4, 4 } });
static_assert(find_transform<{ 4, 4 }, { 4, 1 }, direction::col>() == shrink{ 4, direction::col, iterator{ 4, 4 } });
static_assert(find_transform<{ 6, 1 }, { 2, 1 }, direction::row>() == shrink{ 3, direction::row, iterator{ 6, 1 } });
static_assert(find_transform<{ 1, 28 }, { 1, 4 }, direction::col>() == shrink{ 7, direction::col, iterator{ 1, 28 } });

// Parallel transformations
static_assert(find_transform<{ 1, 2 }, { 6, 2 }, direction::col>() == parallel{ 6, direction::row, iterator{ 1, 2 } });

// Direction-dependent behavior
static_assert(find_transform<{ 1, 2 }, { 1, 4 }, direction::row>() == parallel{ 2, direction::col, iterator{ 1, 2 } });
static_assert(find_transform<{ 2, 1 }, { 4, 1 }, direction::col>() == parallel{ 2, direction::row, iterator{ 2, 1 } });
static_assert(find_transform<{ 1, 2 }, { 2, 2 }, direction::col>() == parallel{ 2, direction::row, iterator{ 1, 2 } });
static_assert(find_transform<{ 2, 1 }, { 2, 2 }, direction::col>() == grow{ 2, direction::col, iterator{ 2, 1 } });
static_assert(find_transform<{ 1, 4 }, { 4, 4 }, direction::col>() == parallel{ 4, direction::row, iterator{ 1, 4 } });
static_assert(find_transform<{ 1, 4 }, { 4, 4 }, direction::row>() == grow{ 4, direction::row, iterator{ 1, 4 } });

// Multi-step transformations
static_assert(
    find_transform<{ 1, 1 }, { 2, 2 }, direction::col>() == parallel{ 2, direction::row, grow{ 2, direction::col, iterator{ 1, 1 } } });
static_assert(
    find_transform<{ 1, 1 }, { 2, 2 }, direction::row>() == parallel{ 2, direction::col, grow{ 2, direction::row, iterator{ 1, 1 } } });
static_assert(
    find_transform<{ 1, 2 }, { 4, 4 }, direction::col>() == parallel{ 4, direction::row, grow{ 2, direction::col, iterator{ 1, 2 } } });

// Complex reshaping
static_assert(
    find_transform<{ 1, 4 }, { 4, 1 }, direction::col>() == parallel{ 4, direction::row, shrink{ 4, direction::col, iterator{ 1, 4 } } });
static_assert(
    find_transform<{ 4, 1 }, { 1, 4 }, direction::row>() == parallel{ 4, direction::col, shrink{ 4, direction::row, iterator{ 4, 1 } } });
static_assert(
    find_transform<{ 2, 2 }, { 4, 1 }, direction::col>() == parallel{ 2, direction::row, shrink{ 2, direction::col, iterator{ 2, 2 } } });

// Degenerate cases
static_assert(find_transform<{ 2, 2 }, { 1, 4 }, direction::col>() == degenerate{});
static_assert(find_transform<{ 4, 1 }, { 1, 4 }, direction::col>() == degenerate{});
static_assert(find_transform<{ 4, 4 }, { 2, 2 }, direction::col>() == degenerate{});
static_assert(find_transform<{ 1, 4 }, { 4, 1 }, direction::row>() == degenerate{});

} // namespace tests

} // namespace phs::meta_iter