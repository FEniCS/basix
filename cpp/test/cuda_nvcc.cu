// Copyright (c) 2026 Garth N. Wells
// FEniCS Project
// SPDX-License-Identifier:    MIT

#include "cuda_headers.h"
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>

template class basix::FiniteElement<float>;
template class basix::FiniteElement<double>;

// Exercise the device compilation pass. The test runs without a GPU.
__global__ void cuda_compilation_kernel(int* value) { *value = 1; }

namespace
{
template <std::floating_point T>
bool check_tabulation()
{
  const basix::FiniteElement<T> element = basix::create_element<T>(
      basix::element::family::P, basix::cell::type::triangle, 1,
      basix::element::lagrange_variant::equispaced,
      basix::element::dpc_variant::unset, false);
  const std::array<T, 2> point{T(0.125), T(0.25)};
  const std::array<std::size_t, 4> shape = element.tabulate_shape(0, 1);
  if (shape != std::array<std::size_t, 4>{1, 1, 3, 1})
    return false;
  std::array<T, 3> values;
  element.tabulate(0, point, {1, 2}, values);

  // The P1 basis functions are the barycentric coordinates of the point.
  const T tol = 32 * std::numeric_limits<T>::epsilon();
  return std::abs(values[0] - T(0.625)) < tol
         && std::abs(values[1] - T(0.125)) < tol
         && std::abs(values[2] - T(0.25)) < tol;
}
} // namespace

bool check_cuda_tabulation()
{
  return check_tabulation<float>() && check_tabulation<double>();
}
