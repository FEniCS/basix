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
#endif

// The vendored implementation provides mdspan if the standard library
// does not, and submdspan if the standard library provides std::mdspan
// but not std::submdspan (C++26)
#if !defined(BASIX_USE_STD_MDSPAN) or !defined(__cpp_lib_submdspan)
// Keep the vendored implementation out of namespace std
#ifndef MDSPAN_IMPL_STANDARD_NAMESPACE
#define MDSPAN_IMPL_STANDARD_NAMESPACE Kokkos
#endif
#include "mdspan.hpp"
#endif

#if defined(BASIX_USE_STD_MDSPAN) and !defined(__cpp_lib_submdspan)
#include <array>
#include <cstddef>
#include <type_traits>
#endif

#if !defined(BASIX_USE_STD_MDSPAN) and !MDSPAN_USE_BRACKET_OPERATOR
#error "Basix requires the mdspan multidimensional subscript operator[]"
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
using MDSPAN_IMPL_STANDARD_NAMESPACE::full_extent;
using MDSPAN_IMPL_STANDARD_NAMESPACE::full_extent_t;

namespace impl
{
/// @private Namespace of the vendored mdspan implementation.
namespace kokkos = MDSPAN_IMPL_STANDARD_NAMESPACE;

/// @private Extents type of the vendored implementation that matches
/// the std::extents type `E`, and vice versa.
template <typename E>
struct convert_extents;

/// @private
template <typename I, std::size_t... e>
struct convert_extents<std::extents<I, e...>>
{
  using type = kokkos::extents<I, e...>;
};

/// @private
template <typename I, std::size_t... e>
struct convert_extents<kokkos::extents<I, e...>>
{
  using type = std::extents<I, e...>;
};

/// @private Layout of the vendored implementation that matches the
/// standard library layout `L`, and vice versa. A layout without a
/// match, such as a padded layout, maps to layout_stride.
template <typename L>
struct convert_layout
{
  using type = std::layout_stride;
};

/// @private
template <>
struct convert_layout<std::layout_left>
{
  using type = kokkos::layout_left;
};

/// @private
template <>
struct convert_layout<std::layout_right>
{
  using type = kokkos::layout_right;
};

/// @private
template <>
struct convert_layout<std::layout_stride>
{
  using type = kokkos::layout_stride;
};

/// @private
template <>
struct convert_layout<kokkos::layout_left>
{
  using type = std::layout_left;
};

/// @private
template <>
struct convert_layout<kokkos::layout_right>
{
  using type = std::layout_right;
};

/// @private Convert the layout mapping `m` to a mapping of layout `L`
/// with extents `E`, which describe the same extents and strides as
/// `m`.
template <typename L, typename E, typename M>
constexpr typename L::template mapping<E> convert_mapping(const M& m)
{
  using index_type = typename E::index_type;
  constexpr std::size_t rank = E::rank();
  std::array<index_type, rank> ext{}, strides{};
  if constexpr (rank > 0)
  {
    for (std::size_t r = 0; r < rank; ++r)
    {
      ext[r] = m.extents().extent(r);
      strides[r] = m.stride(r);
    }
  }

  if constexpr (std::is_same_v<L, std::layout_stride>
                or std::is_same_v<L, kokkos::layout_stride>)
  {
    return typename L::template mapping<E>(E(ext), strides);
  }
  else
    return typename L::template mapping<E>(E(ext));
}
} // namespace impl

/// @private C++26 std::submdspan for standard libraries that provide
/// std::mdspan but not std::submdspan.
///
/// Slices a view of the vendored implementation with its submdspan,
/// which supports the C++26 slice specifiers, and returns a std::mdspan
/// of the result. Padded result layouts are returned as layout_stride.
///
/// @param[in] x mdspan to slice.
/// @param[in] slices Slice specifier for each extent of `x`.
/// @return View of the slice of `x`.
template <typename T, typename E, typename L, typename... S>
  requires(sizeof...(S) == E::rank()
           and (std::is_same_v<L, layout_left>
                or std::is_same_v<L, layout_right>
                or std::is_same_v<L, layout_stride>))
constexpr auto submdspan(const mdspan<T, E, L, default_accessor<T>>& x,
                         S... slices)
{
  using kokkos_extents_type = typename impl::convert_extents<E>::type;
  using kokkos_layout_type = typename impl::convert_layout<L>::type;
  impl::kokkos::mdspan<T, kokkos_extents_type, kokkos_layout_type> kx(
      x.data_handle(),
      impl::convert_mapping<kokkos_layout_type, kokkos_extents_type>(
          x.mapping()));
  auto ks = impl::kokkos::submdspan(kx, slices...);

  using sub_type = decltype(ks);
  using sub_extents_type =
      typename impl::convert_extents<typename sub_type::extents_type>::type;
  using sub_layout_type =
      typename impl::convert_layout<typename sub_type::layout_type>::type;
  return mdspan<T, sub_extents_type, sub_layout_type>(
      ks.data_handle(),
      impl::convert_mapping<sub_layout_type, sub_extents_type>(ks.mapping()));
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
