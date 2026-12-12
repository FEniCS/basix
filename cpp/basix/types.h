// Copyright (C) 2025 Paul T. Kühner
//
// This file is part of Basix (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    MIT

#pragma once

#include <basix/config.h>
#include <span>

#ifdef BASIX_USE_STD_MDSPAN
#include <mdspan>
#ifndef __cpp_lib_submdspan
#include <algorithm>
#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>
#endif
#else
// Keep the vendored implementation out of namespace std
#ifndef MDSPAN_IMPL_STANDARD_NAMESPACE
#define MDSPAN_IMPL_STANDARD_NAMESPACE Kokkos
#endif
#include "mdspan.hpp"
#if !MDSPAN_USE_BRACKET_OPERATOR
#error "Basix requires the mdspan multidimensional subscript operator[]"
#endif
#endif

namespace basix
{
/// @private mdspan namespace
///
/// Holds std::mdspan if Basix was configured to use the standard
/// library implementation (`BASIX_USE_STD_MDSPAN` is defined in
/// `basix/config.h`), and the vendored Kokkos reference implementation
/// otherwise. Elements are accessed with the multidimensional subscript
/// operator, e.g. `A[i, j]`.
namespace md
{
using std::dynamic_extent;

#ifdef BASIX_USE_STD_MDSPAN
using std::default_accessor;
using std::dextents;
using std::extents;
using std::layout_left;
using std::layout_right;
using std::layout_stride;
using std::mdspan;

#ifdef __cpp_lib_submdspan
using std::full_extent;
using std::full_extent_t;
using std::submdspan;
#else
/// @private Slice specifier that selects every index of an extent.
struct full_extent_t
{
  explicit full_extent_t() = default;
};

/// @private Slice specifier that selects every index of an extent.
inline constexpr full_extent_t full_extent{};

namespace impl
{
/// @private True if `S` is the full extent slice specifier.
template <typename S>
inline constexpr bool is_full_extent_v
    = std::is_same_v<std::remove_cvref_t<S>, full_extent_t>;

/// @private Pair-like range slice specifier `{first, last}`, which
/// selects the indices in `[first, last)`.
template <typename S, typename IndexType>
concept range_slice
    = requires { std::tuple_size<std::remove_cvref_t<S>>::value; }
      and std::tuple_size_v<std::remove_cvref_t<S>> == 2
      and std::convertible_to<std::tuple_element_t<0, std::remove_cvref_t<S>>,
                              IndexType>
      and std::convertible_to<std::tuple_element_t<1, std::remove_cvref_t<S>>,
                              IndexType>;

/// @private Slice specifier supported by the submdspan fallback.
template <typename S, typename IndexType>
concept slice_specifier = is_full_extent_v<S> or range_slice<S, IndexType>
                          or std::convertible_to<S, IndexType>;

/// @private Kind of a slice specifier.
enum class slice_kind
{
  index, ///< Single index, which drops the extent
  range, ///< Range `[first, last)`, which keeps the extent
  full   ///< full_extent, which keeps all of the extent
};

/// @private Kind of the slice specifier type `S`.
template <typename S, typename IndexType>
consteval slice_kind kind()
{
  if constexpr (is_full_extent_v<S>)
    return slice_kind::full;
  else if constexpr (range_slice<S, IndexType>)
    return slice_kind::range;
  else
    return slice_kind::index;
}

/// @private Static extents of the submdspan of an mdspan with extents
/// `E` that is sliced with slice specifiers of types `S...`. A
/// full_extent slice keeps the static extent and a range slice has a
/// dynamic extent.
template <typename E, typename... S>
consteval auto sub_static_extents()
{
  using I = typename E::index_type;
  constexpr std::array<slice_kind, sizeof...(S)> kinds{kind<S, I>()...};
  constexpr std::size_t rank = std::ranges::count_if(
      kinds, [](slice_kind k) { return k != slice_kind::index; });
  std::array<std::size_t, rank> ext{};
  std::size_t k = 0;
  for (std::size_t r = 0; r < kinds.size(); ++r)
  {
    if (kinds[r] == slice_kind::full)
      ext[k++] = E::static_extent(r);
    else if (kinds[r] == slice_kind::range)
      ext[k++] = dynamic_extent;
  }
  return ext;
}

/// @private Extents type with index type `I` and static extents `ext`.
template <typename I, auto ext, std::size_t... k>
auto make_extents_type(std::index_sequence<k...>) -> extents<I, ext[k]...>;

/// @private True if the slice kinds `kinds` are index slices, then at
/// most one range or full_extent slice, then only full_extent slices.
/// A layout_right mapping sliced this way stays contiguous.
template <std::size_t N>
consteval bool is_right_contiguous(std::array<slice_kind, N> kinds)
{
  std::size_t r = 0;
  while (r < N and kinds[r] == slice_kind::index)
    ++r;
  if (r < N)
    ++r;
  for (; r < N; ++r)
    if (kinds[r] != slice_kind::full)
      return false;
  return true;
}

/// @private Layout of the submdspan of an mdspan with layout `L` that
/// is sliced with slice specifiers of types `S...`.
///
/// Follows the C++26 std::submdspan rules: layout_right is kept if the
/// slices are index slices, then at most one range or full_extent
/// slice, then full_extent slices, and layout_left is kept for the
/// mirror image. The result is layout_stride otherwise.
template <typename L, typename I, typename... S>
consteval auto sub_layout()
{
  constexpr std::array<slice_kind, sizeof...(S)> kinds{kind<S, I>()...};
  constexpr std::array<slice_kind, sizeof...(S)> reversed = []
  {
    std::array<slice_kind, sizeof...(S)> k{kind<S, I>()...};
    std::ranges::reverse(k);
    return k;
  }();
  if constexpr (std::is_same_v<L, layout_right> and is_right_contiguous(kinds))
    return layout_right{};
  else if constexpr (std::is_same_v<L, layout_left>
                     and is_right_contiguous(reversed))
  {
    return layout_left{};
  }
  else
    return layout_stride{};
}
} // namespace impl

/// @private Fallback for C++26 std::submdspan, for standard libraries
/// that provide std::mdspan but not std::submdspan.
///
/// Supports an index, which drops the extent, a pair-like range
/// `{first, last}`, which keeps the indices in `[first, last)`, and
/// full_extent, which keeps all of the extent.
///
/// @param[in] x Strided mdspan to slice.
/// @param[in] slices Slice specifier for each extent of `x`.
/// @return View of the slice of `x`.
template <typename T, typename E, typename L, typename A, typename... S>
  requires(sizeof...(S) == E::rank()
           and (impl::slice_specifier<S, typename E::index_type> and ...)
           and (std::is_same_v<L, layout_left>
                or std::is_same_v<L, layout_right>
                or std::is_same_v<L, layout_stride>))
constexpr auto submdspan(const mdspan<T, E, L, A>& x, S... slices)
{
  using index_type = typename E::index_type;
  constexpr auto static_ext = impl::sub_static_extents<E, S...>();
  using sub_extents_type
      = decltype(impl::make_extents_type<index_type, static_ext>(
          std::make_index_sequence<static_ext.size()>()));
  using sub_layout_type = decltype(impl::sub_layout<L, index_type, S...>());
  using sub_mapping_type =
      typename sub_layout_type::template mapping<sub_extents_type>;
  using sub_accessor_type = typename A::offset_policy;

  // First index and kind of each slice, and the extent of each slice
  // that is kept
  constexpr std::array<impl::slice_kind, sizeof...(S)> kinds{
      impl::kind<S, index_type>()...};
  const std::array<std::array<index_type, 2>, sizeof...(S)> bounds{
      [](auto s) -> std::array<index_type, 2>
      {
        using slice_type = decltype(s);
        if constexpr (impl::is_full_extent_v<slice_type>)
          return {0, 0};
        else if constexpr (impl::range_slice<slice_type, index_type>)
        {
          return {static_cast<index_type>(std::get<0>(s)),
                  static_cast<index_type>(std::get<1>(s))};
        }
        else
          return {static_cast<index_type>(s), 0};
      }(slices)...};

  // Offset of the first entry of the slice, and the extents and strides
  // of the kept dimensions
  std::size_t offset = 0;
  std::array<index_type, static_ext.size()> ext{}, strides{};
  std::size_t k = 0;
  for (std::size_t r = 0; r < kinds.size(); ++r)
  {
    switch (kinds[r])
    {
    case impl::slice_kind::index:
      offset += static_cast<std::size_t>(bounds[r][0] * x.stride(r));
      break;
    case impl::slice_kind::range:
      assert(bounds[r][0] <= bounds[r][1] and bounds[r][1] <= x.extent(r));
      offset += static_cast<std::size_t>(bounds[r][0] * x.stride(r));
      ext[k] = bounds[r][1] - bounds[r][0];
      strides[k] = x.stride(r);
      ++k;
      break;
    case impl::slice_kind::full:
      ext[k] = x.extent(r);
      strides[k] = x.stride(r);
      ++k;
      break;
    }
  }

  sub_mapping_type map;
  if constexpr (std::is_same_v<sub_layout_type, layout_stride>)
    map = sub_mapping_type(sub_extents_type(ext), strides);
  else
    map = sub_mapping_type(sub_extents_type(ext));

  return mdspan<T, sub_extents_type, sub_layout_type, sub_accessor_type>(
      x.accessor().offset(x.data_handle(), offset), map,
      sub_accessor_type(x.accessor()));
}
#endif

#else
using MDSPAN_IMPL_STANDARD_NAMESPACE::default_accessor;
using MDSPAN_IMPL_STANDARD_NAMESPACE::dextents;
using MDSPAN_IMPL_STANDARD_NAMESPACE::extents;
using MDSPAN_IMPL_STANDARD_NAMESPACE::full_extent;
using MDSPAN_IMPL_STANDARD_NAMESPACE::full_extent_t;
using MDSPAN_IMPL_STANDARD_NAMESPACE::layout_left;
using MDSPAN_IMPL_STANDARD_NAMESPACE::layout_right;
using MDSPAN_IMPL_STANDARD_NAMESPACE::layout_stride;
using MDSPAN_IMPL_STANDARD_NAMESPACE::mdspan;
using MDSPAN_IMPL_STANDARD_NAMESPACE::submdspan;
#endif
} // namespace md
} // namespace basix
