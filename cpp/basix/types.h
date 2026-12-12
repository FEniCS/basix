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
#include <concepts>
#include <cstddef>
#include <functional>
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

/// @private Slice specifier supported by the submdspan fallback.
template <typename S, typename IndexType>
concept slice_specifier
    = is_full_extent_v<S> or std::convertible_to<S, IndexType>;

/// @private Static extents of the submdspan of an mdspan with extents
/// `E` that is sliced with slice specifiers of types `S...`.
template <typename E, typename... S>
consteval auto sub_static_extents()
{
  constexpr std::array<bool, sizeof...(S)> full{is_full_extent_v<S>...};
  std::array<std::size_t, (std::size_t{is_full_extent_v<S>} + ... + 0)> ext{};
  std::size_t k = 0;
  for (std::size_t r = 0; r < full.size(); ++r)
    if (full[r])
      ext[k++] = E::static_extent(r);
  return ext;
}

/// @private Extents type with index type `I` and static extents `ext`.
template <typename I, auto ext, std::size_t... k>
auto make_extents_type(std::index_sequence<k...>) -> extents<I, ext[k]...>;

/// @private Layout of the submdspan of an mdspan with layout `L` that
/// is sliced with slice specifiers of types `S...`.
///
/// Follows the C++26 std::submdspan rules for index and full_extent
/// slices: layout_right is kept if every index slice precedes every
/// full_extent slice, and layout_left is kept if every full_extent slice
/// precedes every index slice. The result is layout_stride otherwise.
template <typename L, typename... S>
consteval auto sub_layout()
{
  constexpr std::array<bool, sizeof...(S)> full{is_full_extent_v<S>...};
  if constexpr (std::is_same_v<L, layout_right>
                and std::ranges::is_sorted(full))
  {
    return layout_right{};
  }
  else if constexpr (std::is_same_v<L, layout_left>
                     and std::ranges::is_sorted(full, std::ranges::greater{}))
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
/// Supports the slice specifiers used by Basix: an index, which drops
/// the extent, and full_extent, which keeps all of it.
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
  using sub_layout_type = decltype(impl::sub_layout<L, S...>());
  using sub_mapping_type =
      typename sub_layout_type::template mapping<sub_extents_type>;
  using sub_accessor_type = typename A::offset_policy;

  // Offset of the first entry of the slice, and the extents and strides
  // of the kept dimensions
  constexpr std::array<bool, sizeof...(S)> full{impl::is_full_extent_v<S>...};
  const std::array<index_type, sizeof...(S)> first{
      [](auto s) -> index_type
      {
        if constexpr (impl::is_full_extent_v<decltype(s)>)
          return 0;
        else
          return static_cast<index_type>(s);
      }(slices)...};
  std::size_t offset = 0;
  std::array<index_type, static_ext.size()> ext{}, strides{};
  std::size_t k = 0;
  for (std::size_t r = 0; r < full.size(); ++r)
  {
    if (full[r])
    {
      ext[k] = x.extent(r);
      strides[k] = x.stride(r);
      ++k;
    }
    else
      offset += static_cast<std::size_t>(first[r] * x.stride(r));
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
