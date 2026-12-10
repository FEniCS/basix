// Copyright (c) 2020 Chris Richardson
// FEniCS Project
// SPDX-License-Identifier:    MIT

#pragma once

#include <cstdint>

/// @brief Indexing.
namespace basix::indexing
{
/// @brief Compute trivial indexing in a 1D array (for completeness).
/// @param p Index in x
/// @return 1D Index
constexpr int idx(int p) { return p; }

/// Compute indexing in a 2D triangular array compressed into a 1D
/// array. This can be used to find the index of a derivative returned
/// by FiniteElement::tabulate(). For instance to find d2N/dx2, use
/// `FiniteElement::tabulate(2, points)[idx(2, 0)];`
/// @param p Index in x
/// @param q Index in y
/// @return 1D Index
constexpr int idx(int p, int q)
{
  const std::int64_t n = static_cast<std::int64_t>(p) + q;
  return static_cast<int>(n * (n + 1) / 2 + q);
}

/// @brief Compute indexing in a 3D tetrahedral array compressed into a
/// 1D array.
/// @param p Index in x.
/// @param q Index in y.
/// @param r Index in z.
/// @return 1D Index.
constexpr int idx(int p, int q, int r)
{
  const std::int64_t qr = static_cast<std::int64_t>(q) + r;
  const std::int64_t n = p + qr;
  return static_cast<int>(n * (n + 1) * (n + 2) / 6 + qr * (qr + 1) / 2 + r);
}
} // namespace basix::indexing
