// Copyright (c) 2026 Garth N. Wells
// FEniCS Project
// SPDX-License-Identifier:    MIT

#include "cuda_headers.h"
#include <array>
#include <concepts>
#include <cstddef>
#include <vector>

template class basix::FiniteElement<float>;
template class basix::FiniteElement<double>;

// Exercise the device compilation pass. The test runs without a GPU.
__global__ void cuda_compilation_kernel(int* value) { *value = 1; }

template <std::floating_point T>
std::vector<T> tabulate_p1_nvcc()
{
  const basix::FiniteElement<T> element = basix::create_element<T>(
      basix::element::family::P, basix::cell::type::triangle, 1,
      basix::element::lagrange_variant::equispaced,
      basix::element::dpc_variant::unset, false);
  const std::array<T, 2> point{T(0.125), T(0.25)};
  const std::array<std::size_t, 4> shape = element.tabulate_shape(0, 1);
  std::vector<T> values(shape[0] * shape[1] * shape[2] * shape[3]);
  element.tabulate(0, point, {1, 2}, values);
  return values;
}

template std::vector<float> tabulate_p1_nvcc<float>();
template std::vector<double> tabulate_p1_nvcc<double>();
