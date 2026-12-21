// Copyright (c) 2020 Chris Richardson and Matthew Scroggs
// FEniCS Project
// SPDX-License-Identifier:    MIT

#include "cell.h"
#include "quadrature-rules.h"
#include <array>
#include <concepts>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace basix;

//-----------------------------------------------------------------------------
template <std::floating_point T>
std::array<std::vector<T>, 2>
quadrature::impl::make_zienkiewicz_taylor_quadrature(cell::type celltype,
                                                     std::size_t m)
{
  if (celltype == cell::type::triangle)
  {
    if (m == 0 or m == 1)
    {
      // Scheme from Zienkiewicz and Taylor, 1 point, degree of precision 1
      return {std::vector<T>{1.0 / 3.0, 1.0 / 3.0}, {0.5}};
    }
    else
    {
      throw std::invalid_argument(
          "Zienkiewicz-Taylor not implemented for this order.");
    }
  }

  if (celltype == cell::type::tetrahedron)
  {
    if (m == 0 or m == 1)
    {
      // Scheme from Zienkiewicz and Taylor, 1 point, degree of precision 1
      return {std::vector<T>{0.25, 0.25, 0.25}, {1.0 / 6.0}};
    }
    else if (m == 2)
    {
      // Scheme from Zienkiewicz and Taylor, 4 points, degree of
      // precision 2
      constexpr T a = 0.585410196624969, b = 0.138196601125011;
      std::vector<T> x = {a, b, b, b, a, b, b, b, a, b, b, b};
      return {std::move(x), {1.0 / 24.0, 1.0 / 24.0, 1.0 / 24.0, 1.0 / 24.0}};
    }
    else if (m == 3)
    {
      // Scheme from Zienkiewicz and Taylor, 5 points, degree of
      // precision 3. Note: this scheme has a negative weight.
      std::vector<T> x{
          0.2500000000000000, 0.2500000000000000, 0.2500000000000000,
          0.5000000000000000, 0.1666666666666666, 0.1666666666666666,
          0.1666666666666666, 0.5000000000000000, 0.1666666666666666,
          0.1666666666666666, 0.1666666666666666, 0.5000000000000000,
          0.1666666666666666, 0.1666666666666666, 0.1666666666666666};
      std::vector<T> w{-0.8 / 6.0, 0.45 / 6.0, 0.45 / 6.0, 0.45 / 6.0,
                       0.45 / 6.0};
      return {std::move(x), std::move(w)};
    }
    else
    {
      throw std::invalid_argument(
          "Zienkiewicz-Taylor not implemented for this order.");
    }
  }

  throw std::invalid_argument(
      "Zienkiewicz-Taylor not implemented for this cell type.");
}
//-----------------------------------------------------------------------------
template std::array<std::vector<float>, 2>
quadrature::impl::make_zienkiewicz_taylor_quadrature<float>(cell::type,
                                                            std::size_t);
template std::array<std::vector<double>, 2>
quadrature::impl::make_zienkiewicz_taylor_quadrature<double>(cell::type,
                                                             std::size_t);
//-----------------------------------------------------------------------------
