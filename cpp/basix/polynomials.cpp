// Copyright (c) 2021 Matthew Scroggs
// FEniCS Project
// SPDX-License-Identifier:    MIT

#include "polynomials.h"
#include "indexing.h"
#include "polyset.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace basix;
using namespace basix::indexing;

namespace
{
template <typename T, std::size_t d>
using mdspan_t = md::mdspan<T, md::dextents<std::size_t, d>>;

//-----------------------------------------------------------------------------
/// Compute coefficients in the Jacobi Polynomial recurrence relation
template <typename T>
constexpr std::array<T, 3> jrc(int a, int n)
{
  T an = (a + 2 * n + 1) * (a + 2 * n + 2)
         / static_cast<T>(2 * (n + 1) * (a + n + 1));
  T bn = a * a * (a + 2 * n + 1)
         / static_cast<T>(2 * (n + 1) * (a + n + 1) * (a + 2 * n));
  T cn = n * (a + n) * (a + 2 * n + 2)
         / static_cast<T>((n + 1) * (a + n + 1) * (a + 2 * n));
  return {an, bn, cn};
}
//-----------------------------------------------------------------------------
// Advance to the next exponent tuple in Bernstein tabulation order.
// Start with (degree, 0, ..., 0).
void advance_bernstein_powers(std::span<int> powers)
{
  int remaining = powers[0];
  for (std::size_t i = 1; i < powers.size(); ++i)
  {
    if (remaining > 0)
    {
      powers[0] = remaining - 1;
      ++powers[i];
      return;
    }
    remaining += powers[i];
    powers[i] = 0;
  }
}
//-----------------------------------------------------------------------------
// Largest degree d for which d! is finite in double precision
constexpr int max_unscaled_bernstein_degree = 170;

// Largest barycentric coordinate magnitude for the unscaled path
constexpr double max_unscaled_bernstein_coordinate = 2;

template <std::floating_point T>
void tabulate_bernstein_unscaled(mdspan_t<T, 2> values,
                                 mdspan_t<const T, 2> lambdas, int degree)
{
  std::vector<double> factorials(static_cast<std::size_t>(degree) + 1);
  factorials[0] = 1;
  for (int k = 1; k <= degree; ++k)
    factorials[k] = factorials[k - 1] * k;

  // factors[l, k, j] = lambdas[l, j]^k
  std::vector<double> factors_b(lambdas.extent(0) * (degree + 1)
                                * lambdas.extent(1));
  mdspan_t<double, 3> factors(factors_b.data(), lambdas.extent(0), degree + 1,
                              lambdas.extent(1));
  for (std::size_t l = 0; l < factors.extent(0); ++l)
  {
    for (std::size_t j = 0; j < factors.extent(2); ++j)
      factors[l, 0, j] = 1;
    for (int k = 1; k <= degree; ++k)
    {
      for (std::size_t j = 0; j < factors.extent(2); ++j)
        factors[l, k, j] = factors[l, k - 1, j] * lambdas[l, j];
    }
  }

  std::vector<int> powers(lambdas.extent(0), 0);
  powers[0] = degree;
  std::vector<double> row_buffer(std::same_as<T, double> ? 0
                                                         : values.extent(1));
  for (std::size_t n = 0; n < values.extent(0); ++n)
  {
    double coefficient = factorials[degree];
    for (int power : powers)
      coefficient /= factorials[power];

    double* row = row_buffer.data();
    if constexpr (std::same_as<T, double>)
      row = &values[n, 0];
    std::fill_n(row, values.extent(1), coefficient);
    for (std::size_t l = 0; l < factors.extent(0); ++l)
    {
      const double* power = &factors[l, powers[l], 0];
      for (std::size_t j = 0; j < values.extent(1); ++j)
        row[j] *= power[j];
    }
    if constexpr (!std::same_as<T, double>)
      std::copy_n(row, values.extent(1), &values[n, 0]);
    advance_bernstein_powers(powers);
  }
}
//-----------------------------------------------------------------------------
// Store the fraction and base-2 exponent separately until evaluation.
struct BernsteinFactor
{
  double fraction = 1;
  std::int64_t exponent = 0;
};
//-----------------------------------------------------------------------------
template <std::floating_point T>
std::pair<std::vector<T>, std::array<std::size_t, 2>>
tabulate_bernstein(cell::type celltype, int d, mdspan_t<const T, 2> x)
{
  if (celltype != cell::type::interval and celltype != cell::type::triangle
      and celltype != cell::type::tetrahedron)
  {
    throw std::invalid_argument("not implemented yet");
  }

  const std::size_t pdim = dim(polynomials::type::bernstein, celltype, d);

  std::array<std::size_t, 2> shape = {pdim, x.extent(0)};
  std::vector<T> values_b(shape[0] * shape[1]);
  if (values_b.empty())
    return {std::move(values_b), shape};
  if (d == 0)
  {
    std::ranges::fill(values_b, T(1));
    return {std::move(values_b), shape};
  }
  mdspan_t<T, 2> values(values_b.data(), shape);

  std::vector<T> lambdas_b((x.extent(1) + 1) * x.extent(0));
  mdspan_t<T, 2> lambdas(lambdas_b.data(), x.extent(1) + 1, x.extent(0));
  for (std::size_t j = 0; j < lambdas.extent(1); ++j)
    lambdas[0, j] = 1.0;
  for (std::size_t i = 0; i < x.extent(1); ++i)
  {
    for (std::size_t j = 0; j < x.extent(0); ++j)
    {
      lambdas[0, j] -= x[j, i];
      lambdas[i + 1, j] = x[j, i];
    }
  }

  // The path is chosen by overflow risk only. With |lambda_l| <= 2 and
  // d <= 170, d! is finite and each coefficient, power and partial
  // product is at most 8^d <= 2^510. Small coordinates may underflow,
  // but the final value is at most 2^d times any partial product, so
  // the absolute error is below 2^(d - 1074) and negligible.
  if (d <= max_unscaled_bernstein_degree
      and std::ranges::all_of(
          lambdas_b, [](T lambda)
          { return std::abs(lambda) <= max_unscaled_bernstein_coordinate; }))
  {
    tabulate_bernstein_unscaled<T>(values, lambdas, d);
    return {std::move(values_b), shape};
  }

  // Precompute k! and lambda^k with separate exponents. The coefficient
  // d! / (k_0! ... k_tdim!) and the powers can then be combined before
  // rounding to the output type's exponent range.
  std::vector<BernsteinFactor> factorials(static_cast<std::size_t>(d) + 1);
  for (int k = 1; k <= d; ++k)
  {
    const BernsteinFactor& prev = factorials[k - 1];
    int exponent = 0;
    const double fraction = std::frexp(prev.fraction * k, &exponent);
    factorials[k] = {fraction, prev.exponent + exponent};
  }

  // factors[l, k, j] = lambdas[l, j]^k, with a separate exponent
  std::vector<BernsteinFactor> factors_b(lambdas.extent(0)
                                         * (static_cast<std::size_t>(d) + 1)
                                         * lambdas.extent(1));
  mdspan_t<BernsteinFactor, 3> factors(factors_b.data(), lambdas.extent(0),
                                       static_cast<std::size_t>(d) + 1,
                                       lambdas.extent(1));
  for (std::size_t l = 0; l < factors.extent(0); ++l)
  {
    for (std::size_t j = 0; j < factors.extent(2); ++j)
    {
      int exponent = 0;
      factors[l, 1, j] = {std::frexp(lambdas[l, j], &exponent), exponent};
    }
    for (int k = 2; k <= d; ++k)
    {
      for (std::size_t j = 0; j < factors.extent(2); ++j)
      {
        const BernsteinFactor& lambda = factors[l, 1, j];
        const BernsteinFactor& prev = factors[l, k - 1, j];
        int exponent = 0;
        const double fraction
            = std::frexp(prev.fraction * lambda.fraction, &exponent);
        factors[l, k, j]
            = {fraction, prev.exponent + lambda.exponent + exponent};
      }
    }
  }

  std::vector<int> powers(lambdas.extent(0), 0);
  powers[0] = d;
  constexpr std::int64_t min_exponent = std::numeric_limits<int>::min();
  constexpr std::int64_t max_exponent = std::numeric_limits<int>::max();
  for (std::size_t n = 0; n < pdim; ++n)
  {
    BernsteinFactor coefficient = factorials.back();
    for (int power : powers)
    {
      coefficient.fraction /= factorials[power].fraction;
      coefficient.exponent -= factorials[power].exponent;
    }

    for (std::size_t j = 0; j < values.extent(1); ++j)
    {
      BernsteinFactor value = coefficient;
      for (std::size_t l = 0; l < factors.extent(0); ++l)
      {
        const BernsteinFactor& factor = factors[l, powers[l], j];
        value.fraction *= factor.fraction;
        value.exponent += factor.exponent;
      }
      const int exponent = static_cast<int>(
          std::clamp(value.exponent, min_exponent, max_exponent));
      values[n, j] = std::ldexp(value.fraction, exponent);
    }

    advance_bernstein_powers(powers);
  }

  return {std::move(values_b), shape};
}
//-----------------------------------------------------------------------------
template <typename T>
void tabulate_lagrange_pyramid(
    md::mdspan<T, md::dextents<std::size_t, 2>> P, std::size_t n,
    md::mdspan<const T, md::dextents<std::size_t, 2>> x)
{
  // The recurrence formulae used in this function are derived in
  // https://doi.org/10.5281/zenodo.15281516 (Scroggs, 2025)
  assert(x.extent(1) == 3);
  assert(P.extent(0) == (n + 1) * (n + 2) * (2 * n + 3) / 6);
  assert(P.extent(1) == x.extent(0));

  // Indexing for pyramidal basis functions
  auto pyr_idx = [n](std::size_t p, std::size_t q, std::size_t r) -> std::size_t
  {
    std::size_t rv = n - r + 1;
    std::size_t r0 = r * (n + 1) * (n - r + 2) + (2 * r - 1) * (r - 1) * r / 6;
    return r0 + p * rv + q;
  };

  const auto x0 = md::submdspan(x, md::full_extent, 0);
  const auto x1 = md::submdspan(x, md::full_extent, 1);
  const auto x2 = md::submdspan(x, md::full_extent, 2);

  // Traverse derivatives in increasing order
  std::fill(P.data_handle(), P.data_handle() + P.size(), T(0));

  if (n == 0)
  {
    for (std::size_t j = 0; j < P.extent(1); ++j)
      P[pyr_idx(0, 0, 0), j] = std::sqrt(3);
    return;
  }

  for (std::size_t j = 0; j < P.extent(1); ++j)
    P[pyr_idx(0, 0, 0), j] = 1.0;

  // r = 0
  for (std::size_t p = 0; p <= n; ++p)
  {
    if (p > 0)
    {
      const T a = static_cast<T>(p - 1) / static_cast<T>(p);
      auto p00 = md::submdspan(P, pyr_idx(p, 0, 0), md::full_extent);
      auto p1 = md::submdspan(P, pyr_idx(p - 1, 0, 0), md::full_extent);
      for (std::size_t i = 0; i < p00.size(); ++i)
        p00[i] = (a + 1.0) * (x0[i] * 2.0 + x2[i] - 1.0) * p1[i];

      if (p > 1)
      {
        auto p2 = md::submdspan(P, pyr_idx(p - 2, 0, 0), md::full_extent);
        for (std::size_t i = 0; i < p00.size(); ++i)
        {
          T f2 = 1.0 - x2[i];
          p00[i] -= a * f2 * f2 * p2[i];
        }
      }
    }

    for (std::size_t q = 1; q < n + 1; ++q)
    {
      const T a = static_cast<T>(q - 1) / static_cast<T>(q);
      auto r_pq = md::submdspan(P, pyr_idx(p, q, 0), md::full_extent);

      auto _p = md::submdspan(P, pyr_idx(p, q - 1, 0), md::full_extent);
      if (q <= p)
      {
        for (std::size_t i = 0; i < r_pq.size(); ++i)
        {
          const T x1over = x2[i] == 1.0 ? 0.0 : x1[i] / (1.0 - x2[i]);
          r_pq[i] = (a + 1.0) * (2.0 * x1over - 1.0) * _p[i];
        }
      }
      else
      {
        for (std::size_t i = 0; i < r_pq.size(); ++i)
          r_pq[i] = (a + 1.0) * (2.0 * x1[i] + x2[i] - 1.0) * _p[i];
      }

      if (q > 1)
      {
        auto _p2 = md::submdspan(P, pyr_idx(p, q - 2, 0), md::full_extent);
        if (q <= p)
        {
          for (std::size_t i = 0; i < r_pq.size(); ++i)
            r_pq[i] -= a * _p2[i];
        }
        else if (q == p + 1)
        {
          for (std::size_t i = 0; i < r_pq.size(); ++i)
            r_pq[i] -= a * (1.0 - x2[i]) * _p2[i];
        }
        else
        {
          for (std::size_t i = 0; i < r_pq.size(); ++i)
          {
            const T f2 = 1.0 - x2[i];
            r_pq[i] -= a * f2 * f2 * _p2[i];
          }
        }
      }
    }
  }

  // Extend into r > 0
  for (std::size_t r = 1; r <= n; ++r)
  {
    for (std::size_t p = 0; p <= n - r; ++p)
    {
      for (std::size_t q = 0; q <= n - r; ++q)
      {
        auto [ar, br, cr] = jrc<T>(2 * std::max(p, q) + 2, r - 1);
        auto r_pqr = md::submdspan(P, pyr_idx(p, q, r), md::full_extent);
        auto _r0 = md::submdspan(P, pyr_idx(p, q, r - 1), md::full_extent);
        for (std::size_t i = 0; i < r_pqr.size(); ++i)
          r_pqr[i] = _r0[i] * (2.0 * x2[i] * ar + br - ar);
        if (r > 1)
        {
          auto _r = md::submdspan(P, pyr_idx(p, q, r - 2), md::full_extent);
          for (std::size_t i = 0; i < r_pqr.size(); ++i)
            r_pqr[i] -= _r[i] * cr;
        }
      }
    }
  }

  for (std::size_t r = 0; r <= n; ++r)
  {
    for (std::size_t p = 0; p <= n - r; ++p)
    {
      for (std::size_t q = 0; q <= n - r; ++q)
      {
        auto pqr = md::submdspan(P, pyr_idx(p, q, r), md::full_extent);
        for (std::size_t i = 0; i < pqr.extent(0); ++i)
        {
          pqr[i] *= std::sqrt(2 * (q + 0.5) * (p + 0.5)
                              * (std::max(p, q) + r + 1.5))
                    * 2;
        }
      }
    }
  }
}
//-----------------------------------------------------------------------------
} // namespace

//-----------------------------------------------------------------------------
std::vector<std::size_t>
polynomials::impl::interior_bernstein_indices(cell::type entity, int degree)
{
  if (entity != cell::type::interval and entity != cell::type::triangle
      and entity != cell::type::tetrahedron)
  {
    throw std::invalid_argument(
        "Interior Bernstein indices are only defined for "
        "intervals, triangles, and tetrahedra.");
  }
  std::vector<int> powers(cell::topological_dimension(entity) + 1, 0);
  powers[0] = degree;
  std::vector<std::size_t> indices;
  const std::size_t dim
      = polynomials::dim(polynomials::type::bernstein, entity, degree);
  for (std::size_t index = 0; index < dim; ++index)
  {
    if (std::ranges::find(powers, 0) == powers.end())
      indices.push_back(index);
    advance_bernstein_powers(powers);
  }
  return indices;
}

//-----------------------------------------------------------------------------
template <std::floating_point T>
std::pair<std::vector<T>, std::array<std::size_t, 2>>
polynomials::tabulate(polynomials::type polytype, cell::type celltype, int d,
                      md::mdspan<const T, md::dextents<std::size_t, 2>> x)
{
  switch (polytype)
  {
  case polynomials::type::legendre:
  {
    auto [values, shape]
        = polyset::tabulate(celltype, polyset::type::standard, d, 0, x);
    assert(shape[0] == 1);
    return {std::move(values), {shape[1], shape[2]}};
  }
  case polynomials::type::lagrange:
  {
    if (celltype == cell::type::pyramid)
    {
      std::array<std::size_t, 2> shape
          = {(std::size_t)dim(polynomials::type::lagrange, celltype, d),
             x.extent(0)};
      std::vector<T> P(shape[0] * shape[1]);
      md::mdspan<T, md::dextents<std::size_t, 2>> _P(P.data(), shape);

      tabulate_lagrange_pyramid(_P, d, x);
      return {std::move(P), {shape[0], shape[1]}};
    }
    else
    {
      auto [values, shape]
          = polyset::tabulate(celltype, polyset::type::standard, d, 0, x);
      assert(shape[0] == 1);
      return {std::move(values), {shape[1], shape[2]}};
    }
  }
  case polynomials::type::bernstein:
  {
    auto [values, shape] = tabulate_bernstein(celltype, d, x);
    return {std::move(values), std::move(shape)};
  }
  default:
    throw std::invalid_argument("not implemented yet");
  }
}
//-----------------------------------------------------------------------------
int polynomials::dim(polynomials::type ptype, cell::type celltype, int d)
{
  if (ptype == polynomials::type::lagrange && celltype == cell::type::pyramid)
    return (d + 1) * (d + 2) * (2 * d + 3) / 6;
  return polyset::dim(celltype, polyset::type::standard, d);
}
//-----------------------------------------------------------------------------
/// @cond DOXYGEN_SHOULD_SKIP_THIS
template std::pair<std::vector<float>, std::array<std::size_t, 2>>
polynomials::tabulate(polynomials::type, cell::type, int,
                      md::mdspan<const float, md::dextents<std::size_t, 2>>);
template std::pair<std::vector<double>, std::array<std::size_t, 2>>
polynomials::tabulate(polynomials::type, cell::type, int,
                      md::mdspan<const double, md::dextents<std::size_t, 2>>);
/// @endcond
//-----------------------------------------------------------------------------
