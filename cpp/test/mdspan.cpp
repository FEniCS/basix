// Copyright (c) 2026 Garth N. Wells
// FEniCS Project
// SPDX-License-Identifier:    MIT

#include <array>
#include <basix/types.h>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace md = basix::md;

namespace
{
/// Data of a 3 x 4 x 5 array, with entry `100 i + 10 j + k` at `[i, j,
/// k]` for a layout_right array.
template <typename Layout>
std::array<int, 60> make_data()
{
  std::array<int, 60> data{};
  md::mdspan<int, md::extents<std::size_t, 3, 4, 5>, Layout> A(data.data());
  for (std::size_t i = 0; i < A.extent(0); ++i)
    for (std::size_t j = 0; j < A.extent(1); ++j)
      for (std::size_t k = 0; k < A.extent(2); ++k)
        A[i, j, k] = static_cast<int>(100 * i + 10 * j + k);
  return data;
}

/// Check submdspan of a 3 x 4 x 5 array with layout `Layout`, for index,
/// range and full_extent slices.
template <typename Layout>
void check_submdspan()
{
  std::array<int, 60> data = make_data<Layout>();
  md::mdspan<const int, md::dextents<std::size_t, 3>, Layout> A(data.data(), 3,
                                                                4, 5);

  // Index, full_extent and full_extent
  auto B = md::submdspan(A, 1, md::full_extent, md::full_extent);
  static_assert(decltype(B)::rank() == 2);
  REQUIRE(B.extent(0) == 4);
  REQUIRE(B.extent(1) == 5);
  for (std::size_t j = 0; j < B.extent(0); ++j)
    for (std::size_t k = 0; k < B.extent(1); ++k)
      CHECK(B[j, k] == A[1, j, k]);

  // Range, index and full_extent
  auto C = md::submdspan(A, std::pair(1, 3), 2, md::full_extent);
  static_assert(decltype(C)::rank() == 2);
  REQUIRE(C.extent(0) == 2);
  REQUIRE(C.extent(1) == 5);
  for (std::size_t i = 0; i < C.extent(0); ++i)
    for (std::size_t k = 0; k < C.extent(1); ++k)
      CHECK(C[i, k] == A[i + 1, 2, k]);

  // full_extent, range and index
  auto D = md::submdspan(A, md::full_extent, std::pair(1, 4), 3);
  static_assert(decltype(D)::rank() == 2);
  REQUIRE(D.extent(0) == 3);
  REQUIRE(D.extent(1) == 3);
  for (std::size_t i = 0; i < D.extent(0); ++i)
    for (std::size_t j = 0; j < D.extent(1); ++j)
      CHECK(D[i, j] == A[i, j + 1, 3]);

  // Index, index and range
  auto E = md::submdspan(A, 2, 3, std::pair(2, 5));
  static_assert(decltype(E)::rank() == 1);
  REQUIRE(E.extent(0) == 3);
  for (std::size_t k = 0; k < E.extent(0); ++k)
    CHECK(E[k] == A[2, 3, k + 2]);

  // All indices
  auto F = md::submdspan(A, 2, 1, 4);
  static_assert(decltype(F)::rank() == 0);
  CHECK(F[] == A[2, 1, 4]);
}
} // namespace

TEST_CASE("submdspan layout_right", "[mdspan]")
{
  check_submdspan<md::layout_right>();

  // Slices that keep a layout_right array contiguous keep its layout
  std::array<int, 60> data{};
  md::mdspan<int, md::dextents<std::size_t, 3>> A(data.data(), 3, 4, 5);
  static_assert(
      std::is_same_v<decltype(md::submdspan(A, 1, md::full_extent,
                                            md::full_extent))::layout_type,
                     md::layout_right>);
  static_assert(
      std::is_same_v<decltype(md::submdspan(A, 1, std::pair(1, 3),
                                            md::full_extent))::layout_type,
                     md::layout_right>);
}

TEST_CASE("submdspan layout_left", "[mdspan]")
{
  check_submdspan<md::layout_left>();
}

TEST_CASE("submdspan layout_stride", "[mdspan]")
{
  std::array<int, 60> data = make_data<md::layout_right>();
  md::mdspan<const int, md::dextents<std::size_t, 3>> A(data.data(), 3, 4, 5);

  // layout_stride view of A
  using mapping_t = md::layout_stride::mapping<md::dextents<std::size_t, 3>>;
  md::mdspan<const int, md::dextents<std::size_t, 3>, md::layout_stride> B(
      data.data(),
      mapping_t(A.extents(), std::array<std::size_t, 3>{20, 5, 1}));
  auto C = md::submdspan(B, std::pair(0, 3), 2, std::pair(1, 4));
  REQUIRE(C.extent(0) == 3);
  REQUIRE(C.extent(1) == 3);
  for (std::size_t i = 0; i < C.extent(0); ++i)
    for (std::size_t k = 0; k < C.extent(1); ++k)
      CHECK(C[i, k] == A[i, 2, k + 1]);
}
