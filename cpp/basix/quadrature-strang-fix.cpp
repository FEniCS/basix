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
quadrature::impl::make_strang_fix_quadrature(cell::type celltype, std::size_t m)
{
  if (celltype == cell::type::triangle)
  {
    if (m == 2)
    {
      // Scheme from Strang and Fix, 3 points, degree of precision 2
      std::vector<T> x
          = {1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0, 2.0 / 3.0, 1.0 / 6.0};
      std::vector<T> w = {1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0};
      return {std::move(x), std::move(w)};
    }
    else if (m == 3)
    {
      // Scheme from Strang and Fix, 6 points, degree of precision 3
      std::vector<T> x
          = {0.659027622374092, 0.231933368553031, 0.659027622374092,
             0.109039009072877, 0.231933368553031, 0.659027622374092,
             0.231933368553031, 0.109039009072877, 0.109039009072877,
             0.659027622374092, 0.109039009072877, 0.231933368553031};
      std::vector<T> w(6, 1.0 / 12.0);
      return {std::move(x), std::move(w)};
    }
    else if (m == 4)
    {
      // Scheme from Strang and Fix, 6 points, degree of precision 4
      std::vector<T> x
          = {0.816847572980459, 0.091576213509771, 0.091576213509771,
             0.816847572980459, 0.091576213509771, 0.091576213509771,
             0.108103018168070, 0.445948490915965, 0.445948490915965,
             0.108103018168070, 0.445948490915965, 0.445948490915965};
      std::vector<T> w
          = {0.054975871827661,  0.054975871827661,  0.054975871827661,
             0.1116907948390055, 0.1116907948390055, 0.1116907948390055};
      return {std::move(x), std::move(w)};
    }
    else if (m == 5)
    {
      // Scheme from Strang and Fix, 7 points, degree of precision 5
      std::vector<T> x
          = {0.33333333333333333, 0.33333333333333333, 0.79742698535308720,
             0.10128650732345633, 0.10128650732345633, 0.79742698535308720,
             0.10128650732345633, 0.10128650732345633, 0.05971587178976981,
             0.47014206410511505, 0.47014206410511505, 0.05971587178976981,
             0.47014206410511505, 0.47014206410511505};
      std::vector<T> w = {0.1125,
                          0.06296959027241358,
                          0.06296959027241358,
                          0.06296959027241358,
                          0.06619707639425308,
                          0.06619707639425308,
                          0.06619707639425308};
      return {std::move(x), std::move(w)};
    }
    else if (m == 6)
    {
      // Scheme from Strang and Fix, 12 points, degree of precision 6
      std::vector<T> x
          = {0.873821971016996, 0.063089014491502, 0.063089014491502,
             0.873821971016996, 0.063089014491502, 0.063089014491502,
             0.501426509658179, 0.249286745170910, 0.249286745170910,
             0.501426509658179, 0.249286745170910, 0.249286745170910,
             0.636502499121399, 0.310352451033785, 0.636502499121399,
             0.053145049844816, 0.310352451033785, 0.636502499121399,
             0.310352451033785, 0.053145049844816, 0.053145049844816,
             0.636502499121399, 0.053145049844816, 0.310352451033785};
      std::vector<T> w
          = {0.0254224531851035, 0.0254224531851035, 0.0254224531851035,
             0.0583931378631895, 0.0583931378631895, 0.0583931378631895,
             0.041425537809187,  0.041425537809187,  0.041425537809187,
             0.041425537809187,  0.041425537809187,  0.041425537809187};
      return {std::move(x), std::move(w)};
    }
    else
      throw std::invalid_argument("Strang-Fix not implemented for this order.");
  }

  throw std::invalid_argument("Strang-Fix not implemented for this cell type.");
}
//-----------------------------------------------------------------------------
template std::array<std::vector<float>, 2>
quadrature::impl::make_strang_fix_quadrature<float>(cell::type, std::size_t);
template std::array<std::vector<double>, 2>
quadrature::impl::make_strang_fix_quadrature<double>(cell::type, std::size_t);
//-----------------------------------------------------------------------------
