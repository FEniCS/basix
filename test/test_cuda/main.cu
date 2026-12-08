// Copyright (c) 2026 Garth N. Wells
// FEniCS Project
// SPDX-License-Identifier:    MIT

// Compile the installed Basix headers with nvcc and use the library from
// a CUDA translation unit. nvcc runs its device pass over the whole file,
// so no kernel is needed, and the test runs without a GPU.

#include "basix_headers.h"
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <iostream>
#include <limits>
#include <vector>

namespace
{
/// Tabulate a P1 triangle element at a point and compare with the
/// barycentric coordinates of the point.
template <std::floating_point T>
bool check_tabulation()
{
  const basix::FiniteElement<T> element = basix::create_element<T>(
      basix::element::family::P, basix::cell::type::triangle, 1,
      basix::element::lagrange_variant::equispaced,
      basix::element::dpc_variant::unset, false);
  const std::array<T, 2> point{T(0.125), T(0.25)};
  const std::array<std::size_t, 4> shape = element.tabulate_shape(0, 1);
  std::vector<T> values(shape[0] * shape[1] * shape[2] * shape[3]);
  element.tabulate(0, point, {1, 2}, values);

  const std::array<T, 3> expected{T(0.625), T(0.125), T(0.25)};
  if (values.size() != expected.size())
  {
    std::cerr << "Unexpected number of values: " << values.size() << "\n";
    return false;
  }

  const T tol = 32 * std::numeric_limits<T>::epsilon();
  bool ok = true;
  for (std::size_t i = 0; i < expected.size(); ++i)
  {
    if (std::abs(values[i] - expected[i]) > tol)
    {
      std::cerr << "Basis function " << i << ": got " << values[i]
                << ", expected " << expected[i] << "\n";
      ok = false;
    }
  }
  return ok;
}
} // namespace

int main()
{
  const bool ok_float = check_tabulation<float>();
  const bool ok_double = check_tabulation<double>();
  return ok_float && ok_double ? 0 : 1;
}
