// Copyright (c) 2022 Matthew Scroggs
// FEniCS Project
// SPDX-License-Identifier: MIT

// Exercise the public header before any other Basix header.
#include <basix/mdspan.hpp>

#include <basix/finite-element.h>
#include <basix/polyset.h>
#include <cstddef>

int main()
{
  auto element0 = basix::create_element<float>(
      basix::element::family::P, basix::cell::type::triangle, 1,
      basix::element::lagrange_variant::equispaced,
      basix::element::dpc_variant::unset, false);

  auto element1 = basix::create_element<double>(
      basix::element::family::P, basix::cell::type::triangle, 1,
      basix::element::lagrange_variant::equispaced,
      basix::element::dpc_variant::unset, false);

  const double x = 0.5;
  using extents_t = Kokkos::dextents<std::size_t, 2>;
  Kokkos::mdspan<const double, extents_t> points(&x, 1, 1);
  auto [values, shape]
      = basix::polyset::tabulate(basix::cell::type::interval,
                                 basix::polyset::type::standard, 1, 1, points);
  return values.size() == 4 ? 0 : 1;
}
