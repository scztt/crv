#pragma once

#include <compile_time_values.hpp>

#include <functional>

namespace phs::transformations
{

template <is_aggregate_value T>
using as_const_refs = T::template transform_specs_t<[](auto spec)
                                                    {
                                                        using storage = std::remove_cv_t<typename decltype(spec)::storage>;
                                                        return tag_spec{ type_code_v<storage const&>, spec.options };
                                                    }>;

} // namespace phs::transformations
