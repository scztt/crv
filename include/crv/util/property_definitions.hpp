#pragma once

#include <crv/compile_time_values.hpp>
#include <crv/util/property_mixins.hpp>

namespace crv
{

namespace props
{

constexpr auto rows   = tag_spec{ type_code_v<u32>, options{ tag_v<struct row_tag>, mixin_option<row_getter>{} } };
constexpr auto cols   = tag_spec{ type_code_v<u32>, options{ tag_v<struct col_tag>, mixin_option<col_getter>{} } };
constexpr auto rows_f = tag_spec{ type_code_v<float>, options{ tag_v<struct row_f_tag>, mixin_option<row_getter>{} } };
constexpr auto cols_f = tag_spec{ type_code_v<float>, options{ tag_v<struct col_f_tag>, mixin_option<col_getter>{} } };

constexpr auto row_offset   = tag_spec{ type_code_v<u32>, options{ tag_v<struct row_offset_tag> } };
constexpr auto col_offset   = tag_spec{ type_code_v<u32>, options{ tag_v<struct col_offset_tag> } };
constexpr auto row_offset_f = tag_spec{ type_code_v<float>, options{ tag_v<struct row_offset_f_tag> } };
constexpr auto col_offset_f = tag_spec{ type_code_v<float>, options{ tag_v<struct col_offset_f_tag> } };

constexpr auto fill_range = tag_spec{ type_code_v<bool>, options{ tag_v<struct fill_range_tag> } };

constexpr auto row_stride = tag_spec{ type_code_v<u32>, options{ tag_v<struct row_stride_tag> } };
constexpr auto col_stride = tag_spec{ type_code_v<u32>, options{ tag_v<struct col_stride_tag> } };

template <typename data_t_t>
constexpr auto data_ptr = tag_spec{ type_code_v<data_t_t const*>, options{ tag_v<struct data_ptr_tag> } };

template <typename data_t_t>
constexpr auto end_ptr = tag_spec{ type_code_v<data_t_t const*>, options{ tag_v<struct end_ptr_tag> } };

constexpr auto alignment = tag_spec{ type_code_v<unsigned char>, options{ tag_v<struct alignment_tag> } };
constexpr auto length    = tag_spec{ type_code_v<u32>, options{ tag_v<struct length_tag> } };

}; // namespace props

using has_rows     = property<props::rows>;
using has_size     = properties<props::rows, props::cols>;
using has_offset   = properties<props::row_offset, props::col_offset>;
using has_offset_f = properties<props::row_offset_f, props::col_offset_f>;
using has_scale    = properties<props::rows_f, props::cols_f>;
using row_span     = properties<props::row_offset, props::rows>;
using col_span     = properties<props::col_offset, props::cols>;

template <typename T>
concept is_size = std::is_same_v<typename std::remove_cvref_t<T>::properties_base_t, has_size>;

using cursor = properties<props::rows, props::cols, props::row_offset, props::col_offset>;
using area_f = properties<props::rows_f, props::cols_f, props::row_offset_f, props::col_offset_f>;

namespace props
{
constexpr auto size   = tag_spec{ type_code_v<has_size>, options{ tag_v<struct size_tag> } };
constexpr auto offset = tag_spec{ type_code_v<has_offset>, options{ tag_v<struct offset_tag> } };

} // namespace props

template <typename T>
concept is_row_span = std::is_same_v<typename std::remove_cvref_t<T>::properties_base_t, row_span>;

template <typename T>
concept is_col_span = std::is_same_v<typename std::remove_cvref_t<T>::properties_base_t, col_span>;

} // namespace crv