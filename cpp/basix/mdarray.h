// Copyright (c) 2026 Garth N. Wells
// FEniCS Project
// SPDX-License-Identifier:    MIT

#pragma once

#include "types.h"
#include <cassert>
#include <cstddef>
#include <type_traits>
#include <utility>
#include <vector>

namespace basix
{
/// @private mdarray namespace
namespace mdex
{
/// @private Multidimensional array that owns its data.
///
/// A minimal owning counterpart of md::mdspan, modelled on the
/// proposed std::mdarray (P1684). It works with both std::mdspan and
/// the vendored Kokkos mdspan. Data is stored in a std::vector, and
/// elements are accessed with the multidimensional subscript operator,
/// e.g. `A[i, j]`.
///
/// @tparam T Value type.
/// @tparam Extents Extents type (an `md::extents`).
/// @tparam Layout Layout policy (`md::layout_right` or
/// `md::layout_left`).
template <typename T, typename Extents, typename Layout = md::layout_right>
class mdarray
{
public:
  /// Extents type
  using extents_type = Extents;
  /// Layout type
  using layout_type = Layout;
  /// Mapping type
  using mapping_type = typename layout_type::template mapping<extents_type>;
  /// Container type
  using container_type = std::vector<T>;
  /// Element type
  using element_type = T;
  /// Value type
  using value_type = T;
  /// Index type
  using index_type = typename extents_type::index_type;
  /// Size type
  using size_type = typename extents_type::size_type;
  /// Rank type
  using rank_type = typename extents_type::rank_type;
  /// Pointer type
  using pointer = T*;
  /// Const pointer type
  using const_pointer = const T*;
  /// Reference type
  using reference = T&;
  /// Const reference type
  using const_reference = const T&;
  /// View type
  using mdspan_type = md::mdspan<T, extents_type, layout_type>;
  /// Const view type
  using const_mdspan_type = md::mdspan<const T, extents_type, layout_type>;

  /// Create a value-initialised array with all dynamic extents equal
  /// to zero.
  mdarray() : _data(_map.required_span_size()) {}

  /// @brief Create a value-initialised array.
  /// @param[in] exts Dynamic extents of the array.
  template <typename... IndexTypes>
    requires(sizeof...(IndexTypes) == extents_type::rank_dynamic()
             and sizeof...(IndexTypes) > 0
             and (std::is_convertible_v<IndexTypes, index_type> and ...))
  explicit mdarray(IndexTypes... exts)
      : mdarray(extents_type(static_cast<index_type>(exts)...))
  {
  }

  /// @brief Create a value-initialised array.
  /// @param[in] ext Extents of the array.
  explicit mdarray(const extents_type& ext)
      : _map(ext), _data(_map.required_span_size())
  {
  }

  /// @brief Create an array with all entries equal to a value.
  /// @param[in] ext Extents of the array.
  /// @param[in] value Value of every entry.
  mdarray(const extents_type& ext, const value_type& value)
      : _map(ext), _data(_map.required_span_size(), value)
  {
  }

  /// @brief Create an array from a container.
  /// @param[in] ext Extents of the array.
  /// @param[in] data Entries of the array, ordered by the layout. Its
  /// size must be the number of entries in the array.
  mdarray(const extents_type& ext, container_type data)
      : _map(ext), _data(std::move(data))
  {
    assert(_data.size() == _map.required_span_size());
  }

  /// @brief Copy an array with different, but compatible, extents.
  ///
  /// For example, copy an array with static extents to an array with
  /// dynamic extents.
  ///
  /// @param[in] other Array to copy.
  template <typename OtherExtents>
    requires(!std::is_same_v<OtherExtents, extents_type>
             and std::is_constructible_v<extents_type, const OtherExtents&>)
  explicit(!std::is_convertible_v<const OtherExtents&, extents_type>)
      mdarray(const mdarray<T, OtherExtents, Layout>& other)
      : _map(extents_type(other.extents())), _data(other.container())
  {
  }

  /// @brief Access an entry.
  /// @param[in] indices Index of the entry in each extent.
  /// @return Reference to the entry.
  template <typename... IndexTypes>
    requires(sizeof...(IndexTypes) == extents_type::rank()
             and (std::is_convertible_v<IndexTypes, index_type> and ...))
  constexpr reference operator[](IndexTypes... indices)
  {
    return _data[_map(static_cast<index_type>(indices)...)];
  }

  /// @brief Access an entry.
  /// @param[in] indices Index of the entry in each extent.
  /// @return Const reference to the entry.
  template <typename... IndexTypes>
    requires(sizeof...(IndexTypes) == extents_type::rank()
             and (std::is_convertible_v<IndexTypes, index_type> and ...))
  constexpr const_reference operator[](IndexTypes... indices) const
  {
    return _data[_map(static_cast<index_type>(indices)...)];
  }

  /// Rank of the array.
  static constexpr rank_type rank() noexcept { return extents_type::rank(); }

  /// Number of dynamic extents.
  static constexpr rank_type rank_dynamic() noexcept
  {
    return extents_type::rank_dynamic();
  }

  /// @brief Static extent.
  /// @param[in] r Rank index.
  /// @return Static extent of rank index `r`.
  static constexpr std::size_t static_extent(rank_type r) noexcept
  {
    return extents_type::static_extent(r);
  }

  /// Extents of the array.
  constexpr const extents_type& extents() const noexcept
  {
    return _map.extents();
  }

  /// @brief Extent.
  /// @param[in] r Rank index.
  /// @return Extent of rank index `r`.
  constexpr index_type extent(rank_type r) const noexcept
  {
    return _map.extents().extent(r);
  }

  /// @brief Stride.
  /// @param[in] r Rank index.
  /// @return Stride of rank index `r`.
  constexpr index_type stride(rank_type r) const { return _map.stride(r); }

  /// Number of entries in the array.
  constexpr size_type size() const noexcept { return _data.size(); }

  /// True if the array has no entries.
  constexpr bool empty() const noexcept { return _data.empty(); }

  /// Layout mapping.
  constexpr const mapping_type& mapping() const noexcept { return _map; }

  /// Pointer to the entries.
  constexpr pointer data() noexcept { return _data.data(); }

  /// Pointer to the entries.
  constexpr const_pointer data() const noexcept { return _data.data(); }

  /// Container holding the entries.
  constexpr const container_type& container() const noexcept { return _data; }

  /// Move the container holding the entries out of the array.
  constexpr container_type&& extract_container() && noexcept
  {
    return std::move(_data);
  }

  /// View of the array.
  constexpr mdspan_type to_mdspan() noexcept
  {
    return mdspan_type(_data.data(), _map);
  }

  /// View of the array.
  constexpr const_mdspan_type to_mdspan() const noexcept
  {
    return const_mdspan_type(_data.data(), _map);
  }

  /// View of the array.
  constexpr operator mdspan_type() noexcept { return to_mdspan(); }

  /// View of the array.
  constexpr operator const_mdspan_type() const noexcept { return to_mdspan(); }

private:
  mapping_type _map;
  container_type _data;
};
} // namespace mdex
} // namespace basix
