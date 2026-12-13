// Copyright (c) 2021 Chris Richardson & Matthew Scroggs
// FEniCS Project
// SPDX-License-Identifier:    MIT

#include "e-serendipity.h"
#include "e-lagrange.h"
#include "element-families.h"
#include "lattice.h"
#include "maps.h"
#include "math.h"
#include "moments.h"
#include "polynomials.h"
#include "polyset.h"
#include "quadrature.h"
#include "sobolev-spaces.h"
#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

using namespace basix;

namespace
{
//----------------------------------------------------------------------------
/// @return Coefficients (row-major) and their shape
template <std::floating_point T>
std::pair<std::vector<T>, std::array<std::size_t, 2>>
make_serendipity_space_2d(int degree)
{
  const std::size_t ndofs = degree == 1 ? 4 : degree * (degree + 3) / 2 + 3;

  // Evaluate the expansion polynomials at the quadrature points
  const auto [_pts, wts] = quadrature::make_quadrature<T>(
      quadrature::type::Default, cell::type::quadrilateral,
      polyset::type::standard, 2 * degree);
  impl::mdspan_t<const T, 2> pts(_pts.data(), wts.size(),
                                 _pts.size() / wts.size());
  const auto [_Pq, shape] = polyset::tabulate(
      cell::type::quadrilateral, polyset::type::standard, degree, 0, pts);
  impl::mdspan_t<const T, 3> Pq(_Pq.data(), shape);

  const std::size_t psize = Pq.extent(1);

  // Create coefficients for order (degree) polynomials
  std::vector<T> wcoeffs_b(ndofs * psize);
  impl::mdspan_t<T, 2> wcoeffs(wcoeffs_b.data(), ndofs, psize);
  int row_n = 0;
  for (int i = 0; i <= degree; ++i)
    for (int j = 0; j <= degree - i + (i == 1 || i == degree ? 1 : 0); ++j)
      wcoeffs[row_n++, i * (degree + 1) + j] = 1;

  assert(std::size_t(row_n) == ndofs);

  return {std::move(wcoeffs_b), {wcoeffs.extent(0), wcoeffs.extent(1)}};
}
//----------------------------------------------------------------------------
/// @return Coefficients (row-major) and their shape
template <std::floating_point T>
std::pair<std::vector<T>, std::array<std::size_t, 2>>
make_serendipity_space_3d(int degree)
{
  const std::size_t ndofs
      = degree == 0
            ? 1
            : (degree < 4
                   ? 12 * degree - 4
                   : (degree < 6 ? 3 * degree * degree - 3 * degree + 14
                                 : degree * (degree - 1) * (degree + 1) / 6
                                       + degree * degree + 5 * degree + 4));
  // Number of order (degree) polynomials

  // Evaluate the expansion polynomials at the quadrature points
  const auto [_pts, wts] = quadrature::make_quadrature<T>(
      quadrature::type::Default, cell::type::hexahedron,
      polyset::type::standard, 2 * degree);
  impl::mdspan_t<const T, 2> pts(_pts.data(), wts.size(),
                                 _pts.size() / wts.size());

  const auto [_Ph, shape] = polyset::tabulate(
      cell::type::hexahedron, polyset::type::standard, degree, 0, pts);
  impl::mdspan_t<const T, 3> Ph(_Ph.data(), shape);
  const std::size_t psize = Ph.extent(1);

  // Create coefficients for order (degree) polynomials
  std::vector<T> wcoeffs_b(ndofs * psize);
  impl::mdspan_t<T, 2> wcoeffs(wcoeffs_b.data(), ndofs, psize);
  int row_n = 0;

  for (int i = 0; i <= degree; ++i)
  {
    for (int j = 0; j <= degree - i + (i == 1 || i == degree ? 1 : 0); ++j)
    {
      for (int k = 0; k <= degree - i - j + (i == 1 || i == degree ? 1 : 0)
                               + (j == 1 || j == degree ? 1 : 0)
                               + (i + j == degree && i != 1 && i != degree
                                          && j != 1 && j != degree
                                      ? 1
                                      : 0);
           ++k)
      {
        wcoeffs[row_n++, i * (degree + 1) * (degree + 1) + j * (degree + 1) + k]
            = 1;
      }
    }
  }

  assert((std::size_t)row_n == ndofs);

  return {std::move(wcoeffs_b), {wcoeffs.extent(0), wcoeffs.extent(1)}};
}
//----------------------------------------------------------------------------
/// @return Coefficients (row-major) and their shape
template <std::floating_point T>
std::pair<std::vector<T>, std::array<std::size_t, 2>>
make_serendipity_div_space_2d(int degree)
{
  const std::size_t ndofs = degree * (degree + 3) + 4;

  // Evaluate the expansion polynomials at the quadrature points
  auto [_pts, wts] = quadrature::make_quadrature<T>(
      quadrature::type::Default, cell::type::quadrilateral,
      polyset::type::standard, 2 * degree + 2);
  impl::mdspan_t<const T, 2> pts(_pts.data(), wts.size(),
                                 _pts.size() / wts.size());
  const auto [_Pq, shape] = polyset::tabulate(
      cell::type::quadrilateral, polyset::type::standard, degree + 1, 0, pts);
  impl::mdspan_t<const T, 3> Pq(_Pq.data(), shape);

  const std::size_t psize = Pq.extent(1);
  const std::size_t nv
      = polyset::dim(cell::type::triangle, polyset::type::standard, degree);

  // Create coefficients for order (degree) vector polynomials
  std::vector<T> wcoeffs_b(ndofs * psize * 2);
  impl::mdspan_t<T, 2> wcoeffs(wcoeffs_b.data(), ndofs, psize * 2);
  int row_n = 0;
  for (int i = 0; i <= degree; ++i)
    for (int j = 0; j <= degree - i; ++j)
      for (int d = 0; d < 2; ++d)
        wcoeffs[row_n++, d * psize + i * (degree + 2) + j] = 1;

  std::vector<std::size_t> nonzero;
  for (int i = 0; i <= degree + 1; ++i)
    for (int j = i <= degree ? degree + 1 - i : 0; j <= degree + 1; ++j)
      nonzero.push_back(i * (degree + 2) + j);

  std::vector<T> integrand(wts.size());

  // Precompute pts(:,a)^degree once per a instead of recomputing it
  // inside the (k, d) loop below.
  std::array<std::vector<T>, 2> pow_a;
  for (std::size_t a = 0; a < 2; ++a)
  {
    pow_a[a].assign(wts.size(), 1.0);
    for (int i = 0; i < degree; ++i)
      for (std::size_t j = 0; j < wts.size(); ++j)
        pow_a[a][j] *= pts[j, a];
  }

  for (std::size_t k = 0; k < nonzero.size(); ++k)
  {
    for (std::size_t d = 0; d < 2; ++d)
    {
      for (std::size_t a = 0; a < 2; ++a)
      {
        for (std::size_t i = 0; i < integrand.size(); ++i)
          integrand[i] = wts[i] * Pq[0, nonzero[k], i];

        if (a == 0 and d == 0)
        {
          for (std::size_t i = 0; i < integrand.size(); ++i)
            integrand[i] *= pts[i, 0];
        }
        else if (a == 0 and d == 1)
        {
          for (std::size_t i = 0; i < integrand.size(); ++i)
            integrand[i] *= (degree + 1) * pts[i, 1];
        }
        else if (a == 1 and d == 0)
        {
          for (std::size_t i = 0; i < integrand.size(); ++i)
            integrand[i] *= (degree + 1) * pts[i, 0];
        }
        else if (a == 1 and d == 1)
        {
          for (std::size_t i = 0; i < integrand.size(); ++i)
            integrand[i] *= pts[i, 1];
        }

        for (std::size_t j = 0; j < integrand.size(); ++j)
          integrand[j] *= pow_a[a][j];

        wcoeffs[2 * nv + a, psize * d + nonzero[k]]
            = std::reduce(integrand.begin(), integrand.end(), 0.0);
      }
    }
  }

  math::orthogonalise(wcoeffs, 2 * nv);

  return {std::move(wcoeffs_b), {wcoeffs.extent(0), wcoeffs.extent(1)}};
}
//----------------------------------------------------------------------------
/// @return Coefficients (row-major) and their shape
template <std::floating_point T>
std::pair<std::vector<T>, std::array<std::size_t, 2>>
make_serendipity_div_space_3d(int degree)
{
  const std::size_t ndofs = (degree + 1) * (degree * (degree + 5) + 12) / 2;

  // Evaluate the expansion polynomials at the quadrature points
  const auto [_pts, wts] = quadrature::make_quadrature<T>(
      quadrature::type::Default, cell::type::hexahedron,
      polyset::type::standard, 2 * degree + 2);
  impl::mdspan_t<const T, 2> pts(_pts.data(), wts.size(),
                                 _pts.size() / wts.size());

  const auto [_Pq, shape] = polyset::tabulate(
      cell::type::hexahedron, polyset::type::standard, degree + 1, 0, pts);
  impl::mdspan_t<const T, 3> Pq(_Pq.data(), shape);

  const std::size_t psize = Pq.extent(1);
  const std::size_t nv
      = polyset::dim(cell::type::tetrahedron, polyset::type::standard, degree);

  // Create coefficients for order (degree) vector polynomials
  std::vector<T> wcoeffs_b(ndofs * psize * 3);
  impl::mdspan_t<T, 2> wcoeffs(wcoeffs_b.data(), ndofs, psize * 3);
  int row_n = 0;
  for (int i = 0; i <= degree; ++i)
  {
    for (int j = 0; j <= degree - i; ++j)
    {
      for (int k = 0; k <= degree - i - j; ++k)
      {
        for (int d = 0; d < 3; ++d)
        {
          wcoeffs[row_n++, d * psize + i * (degree + 2) * (degree + 2)
                               + j * (degree + 2) + k] = 1;
        }
      }
    }
  }

  std::vector<std::size_t> nonzero;
  for (int i = 0; i <= degree + 1; ++i)
  {
    for (int j = 0; j <= degree + 1; ++j)
    {
      for (int k = i + j <= degree ? degree + 1 - i - j : 0; k <= degree + 1;
           ++k)
      {
        nonzero.push_back(i * (degree + 2) * (degree + 2) + j * (degree + 2)
                          + k);
      }
    }
  }

  std::vector<T> integrand(wts.size());

  // Precompute pts(:,dim1(a))^index * pts(:,dim2(a))^(degree-index) once
  // per (a, index) instead of recomputing it inside the (k, d) loop
  // below.
  constexpr std::array<std::array<int, 2>, 3> pow_dims{
      {{1, 2}, {0, 2}, {0, 1}}};
  std::array<std::vector<std::vector<T>>, 3> pow_factor;
  for (std::size_t a = 0; a < 3; ++a)
  {
    const int dim1 = pow_dims[a][0];
    const int dim2 = pow_dims[a][1];
    pow_factor[a].resize(degree + 1);
    for (int index = 0; index <= degree; ++index)
    {
      std::vector<T>& p = pow_factor[a][index];
      p.assign(wts.size(), 1.0);
      for (int i = 0; i < index; ++i)
        for (std::size_t j = 0; j < wts.size(); ++j)
          p[j] *= pts[j, dim1];
      for (int i = 0; i < degree - index; ++i)
        for (std::size_t j = 0; j < wts.size(); ++j)
          p[j] *= pts[j, dim2];
    }
  }

  for (std::size_t k = 0; k < nonzero.size(); ++k)
  {
    for (std::size_t d = 0; d < 3; ++d)
    {
      for (std::size_t a = 0; a < 3; ++a)
      {
        for (int index = 0; index <= degree; ++index)
        {
          for (std::size_t i = 0; i < integrand.size(); ++i)
            integrand[i] = wts[i] * Pq[0, nonzero[k], i];

          if (a == 0)
          {
            if (d == 0)
            {
              for (std::size_t i = 0; i < integrand.size(); ++i)
                integrand[i] *= -(degree + 2) * pts[i, 0];
            }
            else if (d == 1)
            {
              for (std::size_t i = 0; i < integrand.size(); ++i)
                integrand[i] *= pts[i, 1];
            }
            else if (d == 2)
            {
              for (std::size_t i = 0; i < integrand.size(); ++i)
                integrand[i] *= pts[i, 2];
            }
          }
          else if (a == 1)
          {
            if (d == 0)
            {
              for (std::size_t i = 0; i < integrand.size(); ++i)
                integrand[i] *= -pts[i, 0];
            }
            else if (d == 1)
            {
              for (std::size_t i = 0; i < integrand.size(); ++i)
                integrand[i] *= (degree + 2) * pts[i, 1];
            }
            else if (d == 2)
            {
              for (std::size_t i = 0; i < integrand.size(); ++i)
                integrand[i] *= -pts[i, 2];
            }
          }
          else if (a == 2)
          {
            if (d == 0)
            {
              for (std::size_t i = 0; i < integrand.size(); ++i)
                integrand[i] *= pts[i, 0];
            }
            else if (d == 1)
            {
              for (std::size_t i = 0; i < integrand.size(); ++i)
                integrand[i] *= pts[i, 1];
            }
            else if (d == 2)
            {
              for (std::size_t i = 0; i < integrand.size(); ++i)
                integrand[i] *= -(degree + 2) * pts[i, 2];
            }
          }

          const std::vector<T>& p = pow_factor[a][index];
          for (std::size_t i = 0; i < integrand.size(); ++i)
            integrand[i] *= p[i];

          wcoeffs[3 * nv + 3 * index + a, psize * d + nonzero[k]]
              = std::reduce(integrand.begin(), integrand.end(), 0.0);
        }
      }
    }
  }

  math::orthogonalise(wcoeffs, 3 * nv);

  return {std::move(wcoeffs_b), {wcoeffs.extent(0), wcoeffs.extent(1)}};
}
//----------------------------------------------------------------------------
/// @return Coefficients (row-major) and their shape
template <std::floating_point T>
std::pair<std::vector<T>, std::array<std::size_t, 2>>
make_serendipity_curl_space_2d(int degree)
{
  const std::size_t ndofs = degree * (degree + 3) + 4;

  // Evaluate the expansion polynomials at the quadrature points
  const auto [_pts, wts] = quadrature::make_quadrature<T>(
      quadrature::type::Default, cell::type::quadrilateral,
      polyset::type::standard, 2 * degree + 2);
  impl::mdspan_t<const T, 2> pts(_pts.data(), wts.size(),
                                 _pts.size() / wts.size());
  const auto [_Pq, shape] = polyset::tabulate(
      cell::type::quadrilateral, polyset::type::standard, degree + 1, 0, pts);
  impl::mdspan_t<const T, 3> Pq(_Pq.data(), shape);

  const std::size_t psize = Pq.extent(1);
  const std::size_t nv
      = polyset::dim(cell::type::triangle, polyset::type::standard, degree);

  // Create coefficients for order (degree) vector polynomials
  std::vector<T> wcoeffs_b(ndofs * psize * 2);
  impl::mdspan_t<T, 2> wcoeffs(wcoeffs_b.data(), ndofs, psize * 2);
  int row_n = 0;
  for (int i = 0; i <= degree; ++i)
    for (int j = 0; j <= degree - i; ++j)
      for (int d = 0; d < 2; ++d)
        wcoeffs[row_n++, d * psize + i * (degree + 2) + j] = 1;

  std::vector<std::size_t> nonzero;
  for (int i = 0; i <= degree + 1; ++i)
    for (int j = i <= degree ? degree + 1 - i : 0; j <= degree + 1; ++j)
      nonzero.push_back(i * (degree + 2) + j);

  std::vector<T> integrand(wts.size());

  // Precompute pts(:,a)^degree for a = 0, 1 once, see the identical
  // hoist in make_serendipity_div_space_2d above for the rationale.
  std::array<std::vector<T>, 2> pow_a;
  for (std::size_t a = 0; a < 2; ++a)
  {
    pow_a[a].assign(wts.size(), 1.0);
    for (int i = 0; i < degree; ++i)
      for (std::size_t j = 0; j < wts.size(); ++j)
        pow_a[a][j] *= pts[j, a];
  }

  for (std::size_t k = 0; k < nonzero.size(); ++k)
  {
    for (std::size_t d = 0; d < 2; ++d)
    {
      for (std::size_t a = 0; a < 2; ++a)
      {
        for (std::size_t i = 0; i < integrand.size(); ++i)
          integrand[i] = wts[i] * Pq[0, nonzero[k], i];

        if (a == 0 and d == 0)
        {
          for (std::size_t i = 0; i < integrand.size(); ++i)
            integrand[i] *= (degree + 1) * pts[i, 1];
        }
        else if (a == 0 and d == 1)
        {
          for (std::size_t i = 0; i < integrand.size(); ++i)
            integrand[i] *= -pts[i, 0];
        }
        else if (a == 1 and d == 0)
        {
          for (std::size_t i = 0; i < integrand.size(); ++i)
            integrand[i] *= pts[i, 1];
        }
        else if (a == 1 and d == 1)
        {
          for (std::size_t i = 0; i < integrand.size(); ++i)
            integrand[i] *= -(degree + 1) * pts[i, 0];
        }

        for (std::size_t i = 0; i < integrand.size(); ++i)
          integrand[i] *= pow_a[a][i];

        wcoeffs[2 * nv + a, psize * d + nonzero[k]]
            = std::reduce(integrand.begin(), integrand.end(), 0.0);
      }
    }
  }

  math::orthogonalise(wcoeffs, 2 * nv);

  return {std::move(wcoeffs_b), {wcoeffs.extent(0), wcoeffs.extent(1)}};
}
//----------------------------------------------------------------------------
/// @return Coefficients (row-major) and their shape
template <std::floating_point T>
std::pair<std::vector<T>, std::array<std::size_t, 2>>
make_serendipity_curl_space_3d(int degree)
{
  const std::size_t ndofs = degree <= 3
                                ? 6 * (degree * (degree + 1) + 2)
                                : degree * (degree + 1) * (degree - 1) / 2
                                      + 3 * (degree * (degree + 4) + 3);

  // Evaluate the expansion polynomials at the quadrature points
  const auto [_pts, wts] = quadrature::make_quadrature<T>(
      quadrature::type::Default, cell::type::hexahedron,
      polyset::type::standard, 2 * degree + 2);
  impl::mdspan_t<const T, 2> pts(_pts.data(), wts.size(),
                                 _pts.size() / wts.size());
  const auto [_Pq, shape] = polyset::tabulate(
      cell::type::hexahedron, polyset::type::standard, degree + 1, 0, pts);
  impl::mdspan_t<const T, 3> Pq(_Pq.data(), shape);

  const std::size_t psize = Pq.extent(1);
  const std::size_t nv
      = polyset::dim(cell::type::tetrahedron, polyset::type::standard, degree);

  // Create coefficients for order (degree) vector polynomials
  std::vector<T> wcoeffs_b(ndofs * psize * 3);
  impl::mdspan_t<T, 2> wcoeffs(wcoeffs_b.data(), ndofs, psize * 3);
  int row_n = 0;
  for (int i = 0; i <= degree; ++i)
  {
    for (int j = 0; j <= degree - i; ++j)
    {
      for (int k = 0; k <= degree - i - j; ++k)
      {
        for (int d = 0; d < 3; ++d)
        {
          wcoeffs[row_n++, d * psize + i * (degree + 2) * (degree + 2)
                               + j * (degree + 2) + k] = 1;
        }
      }
    }
  }

  std::vector<std::size_t> nonzero;
  for (int i = 0; i <= degree + 1; ++i)
  {
    for (int j = 0; j <= degree + 1; ++j)
    {
      for (int k = i + j <= degree ? degree + 1 - i - j : 0; k <= degree + 1;
           ++k)
      {
        nonzero.push_back(i * (degree + 2) * (degree + 2) + j * (degree + 2)
                          + k);
      }
    }
  }

  std::vector<T> integrand(wts.size());

  // Precompute pts(:,dim1(a))^index * pts(:,dim2(a))^(degree-1-index), see
  // make_serendipity_div_space_3d above; a negative loop bound below
  // yields zero extra multiplications, as before.
  constexpr std::array<std::array<int, 2>, 3> pow_dims{
      {{0, 2}, {1, 2}, {0, 1}}};
  std::array<std::vector<std::vector<T>>, 3> pow_factor;
  for (std::size_t a = 0; a < 3; ++a)
  {
    const int dim1 = pow_dims[a][0];
    const int dim2 = pow_dims[a][1];
    pow_factor[a].resize(degree + 1);
    for (int index = 0; index <= degree; ++index)
    {
      std::vector<T>& p = pow_factor[a][index];
      p.assign(wts.size(), 1.0);
      for (int i = 0; i < index; ++i)
        for (std::size_t j = 0; j < wts.size(); ++j)
          p[j] *= pts[j, dim1];
      for (int i = 0; i < degree - 1 - index; ++i)
        for (std::size_t j = 0; j < wts.size(); ++j)
          p[j] *= pts[j, dim2];
    }
  }

  for (std::size_t k = 0; k < nonzero.size(); ++k)
  {
    for (std::size_t d = 0; d < 3; ++d)
    {
      for (std::size_t a = 0; a < (degree > 1 ? 3 : 2); ++a)
      {
        for (int index = 0; index <= degree; ++index)
        {
          for (std::size_t i = 0; i < integrand.size(); ++i)
            integrand[i] = wts[i] * Pq[0, nonzero[k], i];

          if (a == 0)
          {
            if (d == 0)
            {
              for (std::size_t i = 0; i < integrand.size(); ++i)
                integrand[i] *= pts[i, 1] * pts[i, 2];
            }
            else if (d == 1)
            {
              for (std::size_t i = 0; i < integrand.size(); ++i)
                integrand[i] *= 0;
            }
            else if (d == 2)
            {
              for (std::size_t i = 0; i < integrand.size(); ++i)
                integrand[i] *= -pts[i, 0] * pts[i, 1];
            }
          }
          else if (a == 1)
          {
            if (d == 0)
            {
              for (std::size_t i = 0; i < integrand.size(); ++i)
                integrand[i] *= 0;
            }
            else if (d == 1)
            {
              for (std::size_t i = 0; i < integrand.size(); ++i)
                integrand[i] *= pts[i, 0] * pts[i, 2];
            }
            else if (d == 2)
            {
              for (std::size_t i = 0; i < integrand.size(); ++i)
                integrand[i] *= -pts[i, 0] * pts[i, 1];
            }
          }
          else if (a == 2)
          {
            if (d == 0)
            {
              for (std::size_t i = 0; i < integrand.size(); ++i)
                integrand[i] *= pts[i, 1] * pts[i, 2];
            }
            else if (d == 1)
            {
              for (std::size_t i = 0; i < integrand.size(); ++i)
                integrand[i] *= -pts[i, 0] * pts[i, 2];
            }
            else if (d == 2)
            {
              for (std::size_t i = 0; i < integrand.size(); ++i)
                integrand[i] *= 0;
            }
          }

          const std::vector<T>& p = pow_factor[a][index];
          for (std::size_t i = 0; i < integrand.size(); ++i)
            integrand[i] *= p[i];

          wcoeffs[3 * nv + 3 * index + a, psize * d + nonzero[k]]
              = std::reduce(integrand.begin(), integrand.end(), 0.0);
        }
      }
    }
  }

  int c = 3 * nv + (degree > 1 ? 3 : 2) * degree;

  // Precompute, for each (d, i) pair below, the d2-loop factor (a product
  // of pts(:,d2)^i[d2], one power reduced and scaled by i[d2]) instead of
  // recomputing it inside the k loop.
  auto compute_d_factor
      = [&wts, &pts](int d, const std::array<int, 3>& i) -> std::vector<T>
  {
    std::vector<T> p(wts.size(), 1.0);
    for (int d2 = 0; d2 < 3; ++d2)
    {
      if (d == d2)
      {
        for (std::size_t j = 0; j < wts.size(); ++j)
          p[j] *= i[d2];
        for (int j = 0; j < i[d2] - 1; ++j)
          for (std::size_t j2 = 0; j2 < wts.size(); ++j2)
            p[j2] *= pts[j2, d2];
      }
      else
      {
        for (int j = 0; j < i[d2]; ++j)
          for (std::size_t j2 = 0; j2 < wts.size(); ++j2)
            p[j2] *= pts[j2, d2];
      }
    }
    return p;
  };

  for (int s = 1; s <= 3; ++s)
  {
    for (int i0 = 0; i0 <= s + degree + 1; ++i0)
    {
      for (int i1 = 0; i1 <= s + degree + 1 - i0; ++i1)
      {
        if ((i0 == 1 ? 1 : 0) + (i1 == 1 ? 1 : 0)
                + (s + degree == i0 + i1 ? 1 : 0)
            >= s)
        {
          std::array<int, 3> i = {i0, i1, s + degree + 1 - i0 - i1};

          std::array<std::vector<T>, 3> d_factor
              = {compute_d_factor(0, i), compute_d_factor(1, i),
                 compute_d_factor(2, i)};

          for (std::size_t k = 0; k < nonzero.size(); ++k)
          {
            for (int d = 0; d < 3; ++d)
            {
              const std::vector<T>& p = d_factor[d];
              for (std::size_t j = 0; j < integrand.size(); ++j)
                integrand[j] = wts[j] * Pq[0, nonzero[k], j] * p[j];

              wcoeffs[c, psize * d + nonzero[k]]
                  = std::reduce(integrand.begin(), integrand.end(), 0.0);
            }
          }
          ++c;
        }
      }
    }
  }

  assert((std::size_t)c == ndofs);

  math::orthogonalise(wcoeffs, 3 * nv);

  return {std::move(wcoeffs_b), {wcoeffs.extent(0), wcoeffs.extent(1)}};
}
//----------------------------------------------------------------------------
template <std::floating_point T>
FiniteElement<T> create_legendre_dpc(cell::type celltype, int degree,
                                     bool discontinuous)
{
  if (!discontinuous)
    throw std::invalid_argument("Legendre variant must be discontinuous");

  cell::type simplex_type;
  switch (celltype)
  {
  case cell::type::quadrilateral:
    simplex_type = cell::type::triangle;
    break;
  case cell::type::hexahedron:
    simplex_type = cell::type::tetrahedron;
    break;
  default:
    throw std::invalid_argument("Invalid cell type");
  }

  const std::size_t tdim = cell::topological_dimension(celltype);
  const std::size_t psize
      = polyset::dim(celltype, polyset::type::standard, degree);
  const std::size_t ndofs
      = polyset::dim(simplex_type, polyset::type::standard, degree);

  const auto [_pts, wts] = quadrature::make_quadrature<T>(
      quadrature::type::Default, celltype, polyset::type::standard, degree * 2);
  impl::mdspan_t<const T, 2> pts(_pts.data(), wts.size(),
                                 _pts.size() / wts.size());

  // Evaluate moment space at quadrature points
  const auto [_phi, shape] = polynomials::tabulate(polynomials::type::legendre,
                                                   celltype, degree, pts);
  impl::mdspan_t<const T, 2> phi(_phi.data(), shape);

  std::array<std::vector<std::vector<T>>, 4> x_data, M_data;
  std::array<std::vector<std::array<std::size_t, 2>>, 4> x_shape;
  std::array<std::vector<std::array<std::size_t, 4>>, 4> M_shape;

  for (std::size_t i = 0; i < tdim; ++i)
  {
    const std::size_t num_ent = cell::num_sub_entities(celltype, i);
    x_data[i].resize(num_ent);
    x_shape[i].assign(num_ent, {0, tdim});
    M_data[i].resize(num_ent);
    M_shape[i].assign(num_ent, {0, 1, 0, 1});
  }

  x_data[tdim].push_back(_pts);
  x_shape[tdim].push_back({pts.extent(0), pts.extent(1)});
  impl::mdspan_t<T, 4> _M = impl::emplace_back(M_data[tdim], M_shape[tdim],
                                               {ndofs, 1, pts.extent(0), 1});

  std::vector<T> wcoeffs_b(ndofs * psize);
  impl::mdspan_t<T, 2> wcoeffs(wcoeffs_b.data(), ndofs, psize);
  if (celltype == cell::type::quadrilateral)
  {
    int row_n = 0;
    for (int i = 0; i <= degree; ++i)
    {
      for (int j = 0; j <= degree - i; ++j)
      {
        for (std::size_t k = 0; k < wts.size(); ++k)
          _M[row_n, 0, k, 0] = phi[i * (degree + 1) + j, k] * wts[k];
        wcoeffs[row_n, i * (degree + 1) + j] = 1;
        ++row_n;
      }
    }
  }
  else
  {
    int row_n = 0;
    for (int i = 0; i <= degree; ++i)
    {
      for (int j = 0; j <= degree - i; ++j)
      {
        for (int k = 0; k <= degree - i - j; ++k)
        {
          for (std::size_t l = 0; l < wts.size(); ++l)
          {
            _M[row_n, 0, l, 0]
                = phi[i * (degree + 1) * (degree + 1) + j * (degree + 1) + k, l]
                  * wts[l];
          }
          wcoeffs[row_n, i * (degree + 1) * (degree + 1) + j * (degree + 1) + k]
              = 1;
          ++row_n;
        }
      }
    }
  }

  return FiniteElement<T>(
      element::family::DPC, celltype, polyset::type::standard, degree, {},
      wcoeffs, impl::to_mdspan(x_data, x_shape),
      impl::to_mdspan(M_data, M_shape), 0, maps::type::identity,
      sobolev::space::L2, discontinuous, degree, degree,
      element::lagrange_variant::unset, element::dpc_variant::legendre);
}
//-----------------------------------------------------------------------------
/// @return Points (row-major) and their shape (num_points, tdim)
template <std::floating_point T>
std::pair<std::vector<T>, std::array<std::size_t, 2>>
make_dpc_points(cell::type celltype, int degree, element::dpc_variant variant)
{
  auto to_mdspan = [](auto& x, auto shape)
  { return impl::mdspan_t<const T, 2>(x.data(), shape); };

  if (degree == 0)
  {
    const auto [data, shape]
        = lattice::create<T>(celltype, 0, lattice::type::equispaced, true);
    return {data, shape};
  }

  if (variant == element::dpc_variant::simplex_equispaced
      or variant == element::dpc_variant::simplex_gll)
  {
    lattice::type latticetype;
    lattice::simplex_method latticesm = lattice::simplex_method::isaac;
    if (variant == element::dpc_variant::simplex_equispaced)
      latticetype = lattice::type::equispaced;
    else if (variant == element::dpc_variant::simplex_gll)
      latticetype = lattice::type::gll;

    switch (celltype)
    {
    case cell::type::quadrilateral:
    {
      const auto [data, shape] = lattice::create<T>(
          cell::type::triangle, degree, latticetype, true, latticesm);
      return {data, shape};
    }
    case cell::type::hexahedron:
    {
      const auto [data, shape] = lattice::create<T>(
          cell::type::tetrahedron, degree, latticetype, true, latticesm);
      return {data, shape};
    }
    default:
      throw std::invalid_argument("Invalid cell type");
    }
  }
  else if (variant == element::dpc_variant::horizontal_equispaced
           or variant == element::dpc_variant::horizontal_gll)
  {
    lattice::type latticetype;
    if (variant == element::dpc_variant::horizontal_equispaced)
      latticetype = lattice::type::equispaced;
    else if (variant == element::dpc_variant::horizontal_gll)
      latticetype = lattice::type::gll;

    switch (celltype)
    {
    case cell::type::quadrilateral:
    {
      std::vector<T> pts_b(((degree + 2) * (degree + 1) / 2) * 2);
      impl::mdspan_t<T, 2> pts(pts_b.data(), (degree + 2) * (degree + 1) / 2,
                               2);
      std::size_t n = 0;
      for (int j = 0; j <= degree; ++j)
      {
        const auto [data, shape] = lattice::create<T>(
            cell::type::interval, degree - j, latticetype, true);
        auto interval_pts = to_mdspan(data, shape);
        for (int i = 0; i <= degree - j; ++i)
        {
          pts[n, 0] = interval_pts[i, 0];
          pts[n, 1] = j % 2 == 0 ? static_cast<T>(j / 2) / degree
                                 : 1 - static_cast<T>((j - 1) / 2) / degree;
          ++n;
        }
      }
      return {std::move(pts_b), {pts.extent(0), pts.extent(1)}};
    }
    case cell::type::hexahedron:
    {
      std::vector<T> pts_b(((degree + 3) * (degree + 2) * (degree + 1) / 6)
                           * 3);
      impl::mdspan_t<T, 2> pts(
          pts_b.data(), (degree + 3) * (degree + 2) * (degree + 1) / 6, 3);
      std::size_t n = 0;
      for (int k = 0; k <= degree; ++k)
      {
        for (int j = 0; j <= degree - k; ++j)
        {
          const auto [data, shape] = lattice::create<T>(
              cell::type::interval, degree - j - k, latticetype, true);
          auto interval_pts = to_mdspan(data, shape);
          for (int i = 0; i <= degree - j - k; ++i)
          {
            pts[n, 0] = interval_pts[i, 0];
            pts[n, 1]
                = degree - k == 0
                      ? 0.5
                      : (j % 2 == 0
                             ? static_cast<T>(j / 2) / (degree - k)
                             : 1 - static_cast<T>((j - 1) / 2) / (degree - k));
            pts[n, 2] = k % 2 == 0 ? static_cast<T>(k / 2) / degree
                                   : 1 - static_cast<T>((k - 1) / 2) / degree;
            ++n;
          }
        }
      }
      return {std::move(pts_b), {pts.extent(0), pts.extent(1)}};
    }
    default:
      throw std::invalid_argument("Invalid cell type");
    }
  }
  else if (variant == element::dpc_variant::diagonal_equispaced
           or variant == element::dpc_variant::diagonal_gll)
  {
    lattice::type latticetype;
    lattice::simplex_method latticesm = lattice::simplex_method::isaac;
    if (variant == element::dpc_variant::diagonal_equispaced)
      latticetype = lattice::type::equispaced;
    else if (variant == element::dpc_variant::diagonal_gll)
      latticetype = lattice::type::gll;

    switch (celltype)
    {
    case cell::type::quadrilateral:
    {
      std::vector<T> pts_b(((degree + 2) * (degree + 1) / 2) * 2);
      impl::mdspan_t<T, 2> pts(pts_b.data(), (degree + 2) * (degree + 1) / 2,
                               2);
      const T gap
          = static_cast<T>(2 * (degree + 1)) / (degree * degree + degree + 1);

      std::size_t n = 0;
      for (int j = 0; j <= degree; ++j)
      {
        const auto [data, shape]
            = lattice::create<T>(cell::type::interval, j, latticetype, true);
        auto interval_pts = to_mdspan(data, shape);
        const T y = gap * (j % 2 == 0 ? j / 2 : degree - (j - 1) / 2);
        const T coord0 = y < 1 ? y : y - 1;
        const T coord1 = y < 1 ? 0 : 1;
        for (int i = 0; i <= j; ++i)
        {
          const T x = interval_pts[i, 0];
          pts[n, 0] = coord0 * (1 - x) + coord1 * x;
          pts[n, 1] = coord1 * (1 - x) + coord0 * x;
          ++n;
        }
      }
      return {std::move(pts_b), {pts.extent(0), pts.extent(1)}};
    }
    case cell::type::hexahedron:
    {
      std::vector<T> pts_b(((degree + 3) * (degree + 2) * (degree + 1) / 6)
                           * 3);
      impl::mdspan_t<T, 2> pts(
          pts_b.data(), (degree + 3) * (degree + 2) * (degree + 1) / 6, 3);

      const T gap = static_cast<T>(3 * degree) / (degree * degree + 1);

      std::size_t n = 0;
      for (int k = 0; k <= degree; ++k)
      {
        const T z = gap * (k % 2 == 0 ? k / 2 : degree - (k - 1) / 2);
        const auto [data, shape] = lattice::create<T>(
            cell::type::triangle, k, latticetype, true, latticesm);
        auto triangle_pts = to_mdspan(data, shape);
        if (z < 1)
        {
          for (std::size_t p = 0; p < triangle_pts.extent(0); ++p)
          {
            const T coord0 = triangle_pts[p, 0];
            const T coord1 = triangle_pts[p, 1];
            pts[n, 0] = coord0 * z;
            pts[n, 1] = coord1 * z;
            pts[n, 2] = (1 - coord0 - coord1) * z;
            ++n;
          }
        }
        else if (z > 2)
        {
          for (std::size_t p = 0; p < triangle_pts.extent(0); ++p)
          {
            const T coord0 = triangle_pts[p, 0];
            const T coord1 = triangle_pts[p, 1];
            pts[n, 0] = 1 - (3 - z) * coord0;
            pts[n, 1] = 1 - (3 - z) * coord1;
            pts[n, 2] = 1 - (3 - z) * (1 - coord0 - coord1);
            ++n;
          }
        }
        else
        {
          for (std::size_t p = 0; p < triangle_pts.extent(0); ++p)
          {
            const T coord0 = triangle_pts[p, 0];
            const T coord1 = triangle_pts[p, 1];
            pts[n, 0] = 1 - (2 - z) * coord0 - coord1;
            pts[n, 1] = coord0 + (z - 1) * coord1;
            pts[n, 2] = z - 1 - (z - 1) * coord0 + (2 - z) * coord1;
            ++n;
          }
        }
      }
      return {std::move(pts_b), {pts.extent(0), pts.extent(1)}};
    }
    default:
      throw std::invalid_argument("Invalid cell type");
    }
  }
  else
    throw std::invalid_argument("Unsupported_variant");
}
//----------------------------------------------------------------------------
} // namespace

//----------------------------------------------------------------------------
template <std::floating_point T>
FiniteElement<T> element::create_serendipity(cell::type celltype, int degree,
                                             element::lagrange_variant lvariant,
                                             element::dpc_variant dvariant,
                                             bool discontinuous)
{
  if (degree == 0)
    throw std::invalid_argument("Cannot create degree 0 serendipity");

  if (celltype != cell::type::interval and celltype != cell::type::quadrilateral
      and celltype != cell::type::hexahedron)
  {
    throw std::invalid_argument("Invalid celltype");
  }

  if (lvariant == element::lagrange_variant::unset)
  {
    if (degree < 3)
      lvariant = element::lagrange_variant::equispaced;
    else
    {
      throw std::invalid_argument(
          "serendipity elements of degree > 2 need to be "
          "given a Lagrange variant.");
    }
  }

  if (dvariant == element::dpc_variant::unset
      and celltype != cell::type::interval)
  {
    if (degree == 4)
      dvariant = element::dpc_variant::simplex_equispaced;
    if (degree > 4)
    {
      throw std::invalid_argument(
          "serendipity elements of degree > 4 need to be given a DPC variant.");
    }
  }

  const std::size_t tdim = cell::topological_dimension(celltype);

  std::array<std::vector<std::vector<T>>, 4> x_data, M_data;
  std::array<std::vector<std::array<std::size_t, 2>>, 4> x_shape;
  std::array<std::vector<std::array<std::size_t, 4>>, 4> M_shape;

  // dim 0 (vertices)
  const auto [gdata, gshape] = cell::geometry<T>(celltype);
  impl::mdspan_t<const T, 2> geometry(gdata.data(), gshape);
  for (std::size_t i = 0; i < geometry.extent(0); ++i)
  {
    impl::mdspan_t<T, 2> _x
        = impl::emplace_back(x_data[0], x_shape[0], {1, geometry.extent(1)});
    for (std::size_t j = 0; j < geometry.extent(1); ++j)
      _x[0, j] = geometry[i, j];

    impl::mdspan_t<T, 4> _M
        = impl::emplace_back(M_data[0], M_shape[0], {1, 1, 1, 1});
    _M[0, 0, 0, 0] = 1.0;
  }

  if (degree >= 2)
  {
    FiniteElement moment_space = element::create_lagrange<T>(
        cell::type::interval, degree - 2, lvariant, true);
    auto [_x, xshape, _M, Mshape] = moments::make_integral_moments<T>(
        moment_space, celltype, polyset::type::standard, 1, 2 * degree - 2);
    assert(_x.size() == _M.size());
    for (std::size_t i = 0; i < _x.size(); ++i)
    {
      x_data[1].push_back(std::move(_x[i]));
      x_shape[1].push_back(xshape);
      M_data[1].push_back(std::move(_M[i]));
      M_shape[1].push_back(Mshape);
    }
  }
  else
  {
    const std::size_t num_ent = cell::num_sub_entities(celltype, 1);
    x_data[1].resize(num_ent);
    x_shape[1].assign(num_ent, {0, tdim});
    M_data[1].resize(num_ent);
    M_shape[1].assign(num_ent, {0, 1, 0, 1});
  }

  if (tdim >= 2)
  {
    if (degree >= 4)
    {
      FiniteElement moment_space = element::create_dpc<T>(
          cell::type::quadrilateral, degree - 4, dvariant, true);
      auto [_x, xshape, _M, Mshape] = moments::make_integral_moments<T>(
          moment_space, celltype, polyset::type::standard, 1, 2 * degree - 4);
      assert(_x.size() == _M.size());
      for (std::size_t i = 0; i < _x.size(); ++i)
      {
        x_data[2].push_back(std::move(_x[i]));
        x_shape[2].push_back(xshape);
        M_data[2].push_back(std::move(_M[i]));
        M_shape[2].push_back(Mshape);
      }
    }
    else
    {
      const std::size_t num_ent = cell::num_sub_entities(celltype, 2);
      x_data[2].resize(num_ent);
      x_shape[2].assign(num_ent, {0, tdim});
      M_data[2].resize(num_ent);
      M_shape[2].assign(num_ent, {0, 1, 0, 1});
    }
  }

  if (tdim == 3)
  {
    if (degree >= 6)
    {
      auto [_x, xshape, _M, Mshape] = moments::make_integral_moments<T>(
          element::create_dpc<T>(cell::type::hexahedron, degree - 6, dvariant,
                                 true),
          celltype, polyset::type::standard, 1, 2 * degree - 6);
      assert(_x.size() == _M.size());
      for (std::size_t i = 0; i < _x.size(); ++i)
      {
        x_data[3].push_back(std::move(_x[i]));
        x_shape[3].push_back(xshape);
        M_data[3].push_back(std::move(_M[i]));
        M_shape[3].push_back(Mshape);
      }
    }
    else
    {
      const std::size_t num_ent = cell::num_sub_entities(celltype, 3);
      x_data[3].resize(num_ent);
      x_shape[3].assign(num_ent, {0, tdim});
      M_data[3].resize(num_ent);
      M_shape[3].assign(num_ent, {0, 1, 0, 1});
    }
  }

  std::vector<T> wbuffer;
  std::array<std::size_t, 2> wshape;
  if (tdim == 1)
  {
    wbuffer = math::eye<T>(degree + 1);
    wshape = {static_cast<std::size_t>(degree + 1),
              static_cast<std::size_t>(degree + 1)};
  }
  else if (tdim == 2)
  {
    std::tie(wbuffer, wshape) = make_serendipity_space_2d<T>(degree);
  }
  else if (tdim == 3)
  {
    std::tie(wbuffer, wshape) = make_serendipity_space_3d<T>(degree);
  }
  else
  {
    throw std::invalid_argument("Unsupported tdim");
  }

  std::array<std::vector<mdspan_t<const T, 2>>, 4> xview
      = impl::to_mdspan(x_data, x_shape);
  std::array<std::vector<mdspan_t<const T, 4>>, 4> Mview
      = impl::to_mdspan(M_data, M_shape);
  std::array<std::vector<std::vector<T>>, 4> xbuffer;
  std::array<std::vector<std::vector<T>>, 4> Mbuffer;
  if (discontinuous)
  {
    std::array<std::vector<std::array<std::size_t, 2>>, 4> xshape;
    std::array<std::vector<std::array<std::size_t, 4>>, 4> Mshape;
    std::tie(xbuffer, xshape, Mbuffer, Mshape)
        = element::make_discontinuous(xview, Mview, tdim, 1);
    xview = impl::to_mdspan(xbuffer, xshape);
    Mview = impl::to_mdspan(Mbuffer, Mshape);
  }

  sobolev::space space
      = discontinuous ? sobolev::space::L2 : sobolev::space::H1;
  return FiniteElement<T>(
      element::family::serendipity, celltype, polyset::type::standard, degree,
      {}, impl::mdspan_t<const T, 2>(wbuffer.data(), wshape), xview, Mview, 0,
      maps::type::identity, space, discontinuous,
      degree < static_cast<int>(tdim) ? 1 : degree / tdim, degree, lvariant,
      dvariant);
}
//----------------------------------------------------------------------------
template <std::floating_point T>
FiniteElement<T> element::create_dpc(cell::type celltype, int degree,
                                     element::dpc_variant variant,
                                     bool discontinuous)
{
  // Only tabulate for scalar. Vector spaces can easily be built from
  // the scalar space.
  if (!discontinuous)
    throw std::invalid_argument("Cannot create a continuous DPC element.");

  if (variant == element::dpc_variant::unset)
  {
    if (degree == 0)
      variant = element::dpc_variant::simplex_equispaced;
    else
    {
      throw std::invalid_argument(
          "DPC elements of degree > 0 need to be given a variant.");
    }
  }

  cell::type simplex_type;
  switch (celltype)
  {
  case cell::type::quadrilateral:
    simplex_type = cell::type::triangle;
    break;
  case cell::type::hexahedron:
    simplex_type = cell::type::tetrahedron;
    break;
  default:
    throw std::invalid_argument("Invalid cell type");
  }

  if (variant == element::dpc_variant::legendre)
    return create_legendre_dpc<T>(celltype, degree, discontinuous);

  const std::size_t ndofs
      = polyset::dim(simplex_type, polyset::type::standard, degree);
  const std::size_t psize
      = polyset::dim(celltype, polyset::type::standard, degree);
  std::vector<T> wcoeffs_b(ndofs * psize);
  impl::mdspan_t<T, 2> wcoeffs(wcoeffs_b.data(), ndofs, psize);
  if (celltype == cell::type::quadrilateral)
  {
    int row_n = 0;
    for (int i = 0; i <= degree; ++i)
      for (int j = 0; j <= degree - i; ++j)
        wcoeffs[row_n++, i * (degree + 1) + j] = 1;
  }
  else
  {
    int row_n = 0;
    for (int i = 0; i <= degree; ++i)
    {
      for (int j = 0; j <= degree - i; ++j)
      {
        for (int k = 0; k <= degree - i - j; ++k)
        {
          wcoeffs[row_n++,
                  i * (degree + 1) * (degree + 1) + j * (degree + 1) + k] = 1;
        }
      }
    }
  }

  std::array<std::vector<std::vector<T>>, 4> x_data, M_data;
  std::array<std::vector<std::array<std::size_t, 2>>, 4> x_shape;
  std::array<std::vector<std::array<std::size_t, 4>>, 4> M_shape;

  const std::size_t tdim = cell::topological_dimension(celltype);
  for (std::size_t i = 0; i < tdim; ++i)
  {
    const std::size_t num_ent = cell::num_sub_entities(celltype, i);
    x_data[i].resize(num_ent);
    x_shape[i].assign(num_ent, {0, tdim});
    M_data[i].resize(num_ent);
    M_shape[i].assign(num_ent, {0, 1, 0, 1});
  }

  impl::mdspan_t<T, 4> _M
      = impl::emplace_back(M_data[tdim], M_shape[tdim], {ndofs, 1, ndofs, 1});
  for (std::size_t i = 0; i < _M.extent(0); ++i)
    _M[i, 0, i, 0] = 1.0;

  auto [pt, ptshape] = make_dpc_points<T>(celltype, degree, variant);
  x_data[tdim].push_back(std::move(pt));
  x_shape[tdim].push_back(ptshape);
  return FiniteElement<T>(
      element::family::DPC, celltype, polyset::type::standard, degree, {},
      wcoeffs, impl::to_mdspan(x_data, x_shape),
      impl::to_mdspan(M_data, M_shape), 0, maps::type::identity,
      sobolev::space::L2, discontinuous, degree, degree,
      element::lagrange_variant::unset, variant);
}
//-----------------------------------------------------------------------------
template <std::floating_point T>
FiniteElement<T> element::create_serendipity_div(
    cell::type celltype, int degree, element::lagrange_variant lvariant,
    element::dpc_variant dvariant, bool discontinuous)
{
  if (degree == 0)
    throw std::invalid_argument("Cannot create degree 0 serendipity");

  if (celltype != cell::type::quadrilateral
      and celltype != cell::type::hexahedron)
  {
    throw std::invalid_argument("Invalid celltype");
  }

  const std::size_t tdim = cell::topological_dimension(celltype);
  const cell::type facettype
      = (tdim == 2) ? cell::type::interval : cell::type::quadrilateral;

  std::array<std::vector<std::vector<T>>, 4> x_data, M_data;
  std::array<std::vector<std::array<std::size_t, 2>>, 4> x_shape;
  std::array<std::vector<std::array<std::size_t, 4>>, 4> M_shape;

  for (std::size_t i = 0; i < tdim - 1; ++i)
  {
    const std::size_t num_ent = cell::num_sub_entities(celltype, i);
    x_data[i].resize(num_ent);
    x_shape[i].assign(num_ent, {0, tdim});
    M_data[i].resize(num_ent);
    M_shape[i].assign(num_ent, {0, tdim, 0, 1});
  }

  {
    FiniteElement facet_moment_space
        = facettype == cell::type::interval
              ? element::create_lagrange<T>(facettype, degree, lvariant, true)
              : element::create_dpc<T>(facettype, degree, dvariant, true);
    auto [_x, xshape, _M, Mshape] = moments::make_normal_integral_moments<T>(
        facet_moment_space, celltype, polyset::type::standard, tdim,
        2 * degree + 1);
    assert(_x.size() == _M.size());
    for (std::size_t i = 0; i < _x.size(); ++i)
    {
      x_data[tdim - 1].push_back(std::move(_x[i]));
      x_shape[tdim - 1].push_back(xshape);
      M_data[tdim - 1].push_back(std::move(_M[i]));
      M_shape[tdim - 1].push_back(Mshape);
    }
  }

  if (degree >= 2)
  {
    FiniteElement cell_moment_space
        = element::create_dpc<T>(celltype, degree - 2, dvariant, true);
    auto [_x, xshape, _M, Mshape] = moments::make_integral_moments<T>(
        cell_moment_space, celltype, polyset::type::standard, tdim,
        2 * degree - 1);
    assert(_x.size() == _M.size());
    for (std::size_t i = 0; i < _x.size(); ++i)
    {
      x_data[tdim].push_back(std::move(_x[i]));
      x_shape[tdim].push_back(xshape);
      M_data[tdim].push_back(std::move(_M[i]));
      M_shape[tdim].push_back(Mshape);
    }
  }
  else
  {
    const std::size_t num_ent = cell::num_sub_entities(celltype, tdim);
    x_data[tdim].resize(num_ent);
    x_shape[tdim].assign(num_ent, {0, tdim});
    M_data[tdim].resize(num_ent);
    M_shape[tdim].assign(num_ent, {0, tdim, 0, 1});
  }

  std::vector<T> wbuffer;
  std::array<std::size_t, 2> wshape;
  if (tdim == 2)
  {
    std::tie(wbuffer, wshape) = make_serendipity_div_space_2d<T>(degree);
  }
  else if (tdim == 3)
  {
    std::tie(wbuffer, wshape) = make_serendipity_div_space_3d<T>(degree);
  }
  else
    throw std::invalid_argument("Unsupported tdim");

  std::array<std::vector<mdspan_t<const T, 2>>, 4> xview
      = impl::to_mdspan(x_data, x_shape);
  std::array<std::vector<mdspan_t<const T, 4>>, 4> Mview
      = impl::to_mdspan(M_data, M_shape);
  std::array<std::vector<std::vector<T>>, 4> xbuffer;
  std::array<std::vector<std::vector<T>>, 4> Mbuffer;
  if (discontinuous)
  {
    std::array<std::vector<std::array<std::size_t, 2>>, 4> xshape;
    std::array<std::vector<std::array<std::size_t, 4>>, 4> Mshape;
    std::tie(xbuffer, xshape, Mbuffer, Mshape)
        = element::make_discontinuous(xview, Mview, tdim, tdim);
    xview = impl::to_mdspan(xbuffer, xshape);
    Mview = impl::to_mdspan(Mbuffer, Mshape);
  }

  sobolev::space space
      = discontinuous ? sobolev::space::L2 : sobolev::space::HDiv;
  return FiniteElement<T>(
      element::family::BDM, celltype, polyset::type::standard, degree, {tdim},
      impl::mdspan_t<const T, 2>(wbuffer.data(), wshape), xview, Mview, 0,
      maps::type::contravariantPiola, space, discontinuous, degree / tdim,
      degree + 1, lvariant, dvariant);
}
//-----------------------------------------------------------------------------
template <std::floating_point T>
FiniteElement<T> element::create_serendipity_curl(
    cell::type celltype, int degree, element::lagrange_variant lvariant,
    element::dpc_variant dvariant, bool discontinuous)
{
  if (degree == 0)
    throw std::invalid_argument("Cannot create degree 0 serendipity");

  if (celltype != cell::type::quadrilateral
      and celltype != cell::type::hexahedron)
  {
    throw std::invalid_argument("Invalid celltype");
  }

  const std::size_t tdim = cell::topological_dimension(celltype);

  // Evaluate the expansion polynomials at the quadrature points
  const auto [_Qpts, wts]
      = quadrature::make_quadrature<T>(quadrature::type::Default, celltype,
                                       polyset::type::standard, 2 * degree + 1);
  impl::mdspan_t<const T, 2> Qpts(_Qpts.data(), wts.size(),
                                  _Qpts.size() / wts.size());

  std::vector<T> wbuffer;
  std::array<std::size_t, 2> wshape;
  if (tdim == 2)
  {
    std::tie(wbuffer, wshape) = make_serendipity_curl_space_2d<T>(degree);
  }
  else if (tdim == 3)
  {
    std::tie(wbuffer, wshape) = make_serendipity_curl_space_3d<T>(degree);
  }
  else
  {
    throw std::invalid_argument("Unsupported tdim");
  }

  std::array<std::vector<std::vector<T>>, 4> x_data, M_data;
  std::array<std::vector<std::array<std::size_t, 2>>, 4> x_shape;
  std::array<std::vector<std::array<std::size_t, 4>>, 4> M_shape;
  {
    const std::size_t num_ent = cell::num_sub_entities(celltype, 0);
    x_data[0].resize(num_ent);
    x_shape[0].assign(num_ent, {0, tdim});
    M_data[0].resize(num_ent);
    M_shape[0].assign(num_ent, {0, tdim, 0, 1});
  }

  {
    FiniteElement edge_moment_space = element::create_lagrange<T>(
        cell::type::interval, degree, lvariant, true);
    auto [_x, xshape, _M, Mshape] = moments::make_tangent_integral_moments<T>(
        edge_moment_space, celltype, polyset::type::standard, tdim,
        2 * degree + 1);
    assert(_x.size() == _M.size());
    for (std::size_t i = 0; i < _x.size(); ++i)
    {
      x_data[1].push_back(std::move(_x[i]));
      x_shape[1].push_back(xshape);
      M_data[1].push_back(std::move(_M[i]));
      M_shape[1].push_back(Mshape);
    }
  }

  if (degree >= 2)
  {
    // Face integral moment
    FiniteElement moment_space = element::create_dpc<T>(
        cell::type::quadrilateral, degree - 2, dvariant, true);
    auto [_x, xshape, _M, Mshape] = moments::make_integral_moments<T>(
        moment_space, celltype, polyset::type::standard, tdim, 2 * degree - 1);
    assert(_x.size() == _M.size());
    for (std::size_t i = 0; i < _x.size(); ++i)
    {
      x_data[2].push_back(std::move(_x[i]));
      x_shape[2].push_back(xshape);
      M_data[2].push_back(std::move(_M[i]));
      M_shape[2].push_back(Mshape);
    }
  }
  else
  {
    const std::size_t num_ent = cell::num_sub_entities(celltype, 2);
    x_data[2].resize(num_ent);
    x_shape[2].assign(num_ent, {0, tdim});
    M_data[2].resize(num_ent);
    M_shape[2].assign(num_ent, {0, tdim, 0, 1});
  }

  if (tdim == 3)
  {
    if (degree >= 4)
    {
      // Interior integral moment
      auto [_x, xshape, _M, Mshape] = moments::make_integral_moments<T>(
          element::create_dpc<T>(cell::type::hexahedron, degree - 4, dvariant,
                                 true),
          celltype, polyset::type::standard, tdim, 2 * degree - 3);
      assert(_x.size() == _M.size());
      for (std::size_t i = 0; i < _x.size(); ++i)
      {
        x_data[3].push_back(std::move(_x[i]));
        x_shape[3].push_back(xshape);
        M_data[3].push_back(std::move(_M[i]));
        M_shape[3].push_back(Mshape);
      }
    }
    else
    {
      const std::size_t num_ent = cell::num_sub_entities(celltype, 3);
      x_data[3].resize(num_ent);
      x_shape[3].assign(num_ent, {0, tdim});
      M_data[3].resize(num_ent);
      M_shape[3].assign(num_ent, {0, tdim, 0, 1});
    }
  }

  std::array<std::vector<mdspan_t<const T, 2>>, 4> xview
      = impl::to_mdspan(x_data, x_shape);
  std::array<std::vector<mdspan_t<const T, 4>>, 4> Mview
      = impl::to_mdspan(M_data, M_shape);
  std::array<std::vector<std::vector<T>>, 4> xbuffer;
  std::array<std::vector<std::vector<T>>, 4> Mbuffer;
  if (discontinuous)
  {
    std::array<std::vector<std::array<std::size_t, 2>>, 4> xshape;
    std::array<std::vector<std::array<std::size_t, 4>>, 4> Mshape;
    std::tie(xbuffer, xshape, Mbuffer, Mshape)
        = element::make_discontinuous(xview, Mview, tdim, tdim);
    xview = impl::to_mdspan(xbuffer, xshape);
    Mview = impl::to_mdspan(Mbuffer, Mshape);
  }

  sobolev::space space
      = discontinuous ? sobolev::space::L2 : sobolev::space::HCurl;
  return FiniteElement<T>(
      element::family::N2E, celltype, polyset::type::standard, degree, {tdim},
      impl::mdspan_t<const T, 2>(wbuffer.data(), wshape), xview, Mview, 0,
      maps::type::covariantPiola, space, discontinuous,
      (degree == 2 && tdim == 3) ? 1 : degree / tdim, degree + 1, lvariant,
      dvariant);
}
//-----------------------------------------------------------------------------
/// @cond DOXYGEN_SHOULD_SKIP_THIS
template FiniteElement<float>
element::create_serendipity(cell::type, int, element::lagrange_variant,
                            element::dpc_variant, bool);
template FiniteElement<double>
element::create_serendipity(cell::type, int, element::lagrange_variant,
                            element::dpc_variant, bool);

template FiniteElement<float> element::create_dpc(cell::type, int,
                                                  element::dpc_variant, bool);
template FiniteElement<double> element::create_dpc(cell::type, int,
                                                   element::dpc_variant, bool);

template FiniteElement<float>
element::create_serendipity_div(cell::type, int, element::lagrange_variant,
                                element::dpc_variant, bool);
template FiniteElement<double>
element::create_serendipity_div(cell::type, int, element::lagrange_variant,
                                element::dpc_variant, bool);

template FiniteElement<float>
element::create_serendipity_curl(cell::type, int, element::lagrange_variant,
                                 element::dpc_variant, bool);
template FiniteElement<double>
element::create_serendipity_curl(cell::type, int, element::lagrange_variant,
                                 element::dpc_variant, bool);
/// @endcond
//-----------------------------------------------------------------------------
