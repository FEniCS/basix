// Copyright (c) 2026 Garth N. Wells
// FEniCS Project
// SPDX-License-Identifier:    MIT

#include <algorithm>
#include <basix/cell.h>
#include <basix/polyset.h>
#include <basix/quadrature.h>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/generators/catch_generators_range.hpp>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <utility>
#include <vector>

using namespace basix;

TEST_CASE("Quadrature weights sum to the reference cell volume", "[quadrature]")
{
  auto celltype = GENERATE(cell::type::interval, cell::type::triangle,
                           cell::type::tetrahedron, cell::type::quadrilateral,
                           cell::type::hexahedron, cell::type::prism,
                           cell::type::pyramid);
  auto m = GENERATE(range(1, 9));
  auto [pts, wts] = quadrature::make_quadrature<double>(
      quadrature::type::Default, celltype, polyset::type::standard, m);

  const std::size_t tdim = cell::topological_dimension(celltype);
  REQUIRE(!wts.empty());
  REQUIRE(pts.size() == wts.size() * tdim);

  // Integrating the constant 1 gives the cell volume
  CHECK(std::reduce(wts.begin(), wts.end())
        == Catch::Approx(cell::volume<double>(celltype)).margin(1e-12));

  // Points lie in the unit (hyper)cube containing the reference cell
  for (double x : pts)
  {
    CHECK(x >= -1e-12);
    CHECK(x <= 1.0 + 1e-12);
  }
}

TEST_CASE("Gauss-Jacobi rules are exact to degree 2m - 1", "[quadrature]")
{
  // gauss_jacobi_rule(a, m) integrates f(x) (1 - x)^a over [0, 1], and is
  // exact for f a polynomial of degree 2m - 1. For f = x^k the exact value
  // is the Beta function B(k + 1, a + 1) = k! a! / (k + a + 1)!.
  const int m = 5;
  auto a = GENERATE(0, 1, 2);
  auto [pts, wts]
      = quadrature::gauss_jacobi_rule<double>(static_cast<double>(a), m);
  REQUIRE(pts.size() == static_cast<std::size_t>(m));
  REQUIRE(wts.size() == static_cast<std::size_t>(m));

  for (int k = 0; k < 2 * m; ++k)
  {
    double q = 0.0;
    for (std::size_t i = 0; i < pts.size(); ++i)
      q += wts[i] * std::pow(pts[i], k);

    double exact = 1.0;
    for (int i = 1; i <= a; ++i)
      exact *= i;
    for (int i = 1; i <= a + 1; ++i)
      exact /= (k + i);

    CHECK(q == Catch::Approx(exact).margin(1e-13));
  }
}

TEST_CASE("Gauss-Lobatto-Legendre points include the interval endpoints",
          "[quadrature]")
{
  auto m = GENERATE(range(2, 7));
  auto pts = quadrature::get_gll_points<double>(m);
  REQUIRE(pts.size() == static_cast<std::size_t>(m));

  std::ranges::sort(pts);
  CHECK(pts.front() == Catch::Approx(0.0).margin(1e-14));
  CHECK(pts.back() == Catch::Approx(1.0).margin(1e-14));

  // The points are symmetric about the midpoint of the interval
  for (std::size_t i = 0; i < pts.size(); ++i)
    CHECK(pts[i] + pts[pts.size() - 1 - i] == Catch::Approx(1.0).margin(1e-14));
}

TEST_CASE("Gauss-Legendre points lie inside the interval", "[quadrature]")
{
  auto m = GENERATE(range(1, 7));
  auto pts = quadrature::get_gl_points<double>(m);
  REQUIRE(pts.size() == static_cast<std::size_t>(m));

  std::ranges::sort(pts);
  CHECK(pts.front() > 0.0);
  CHECK(pts.back() < 1.0);
  for (std::size_t i = 0; i < pts.size(); ++i)
    CHECK(pts[i] + pts[pts.size() - 1 - i] == Catch::Approx(1.0).margin(1e-14));
}

TEST_CASE("The default quadrature rule agrees with the rule it selects",
          "[quadrature]")
{
  auto celltype = GENERATE(cell::type::interval, cell::type::triangle,
                           cell::type::tetrahedron, cell::type::quadrilateral,
                           cell::type::hexahedron);
  auto m = GENERATE(range(1, 9));

  auto [p0, w0] = quadrature::make_quadrature<double>(
      quadrature::type::Default, celltype, polyset::type::standard, m);
  auto [p1, w1] = quadrature::make_quadrature<double>(
      quadrature::get_default_rule(celltype, m), celltype,
      polyset::type::standard, m);

  REQUIRE(p0.size() == p1.size());
  REQUIRE(w0.size() == w1.size());
  for (std::size_t i = 0; i < p0.size(); ++i)
    CHECK(p0[i] == Catch::Approx(p1[i]).margin(1e-14));
  for (std::size_t i = 0; i < w0.size(); ++i)
    CHECK(w0[i] == Catch::Approx(w1[i]).margin(1e-14));
}

TEST_CASE("Tensor-product rules are products of the interval rule",
          "[quadrature]")
{
  auto rule = GENERATE(quadrature::type::gauss_jacobi, quadrature::type::gll);
  auto m = GENERATE(range(1, 9));
  auto [celltype, tdim]
      = GENERATE(std::pair{cell::type::quadrilateral, std::size_t(2)},
                 std::pair{cell::type::hexahedron, std::size_t(3)});

  auto [p1, w1] = quadrature::make_quadrature<double>(
      rule, cell::type::interval, polyset::type::standard, m);
  auto [p, w] = quadrature::make_quadrature<double>(rule, celltype,
                                                    polyset::type::standard, m);

  const std::size_t np = w1.size();
  REQUIRE(w.size() == static_cast<std::size_t>(std::pow(np, tdim)));
  REQUIRE(p.size() == w.size() * tdim);

  // Point i has multi-index given by the digits of i in base np, with
  // the last direction varying fastest
  for (std::size_t i = 0; i < w.size(); ++i)
  {
    double weight = 1.0;
    for (std::size_t d = tdim, s = i; d-- > 0; s /= np)
    {
      CHECK(p[i * tdim + d] == Catch::Approx(p1[s % np]).margin(1e-15));
      weight *= w1[s % np];
    }

    CHECK(w[i] == Catch::Approx(weight).margin(1e-15));
  }
}

TEST_CASE("Gauss-Legendre points match the interval quadrature rule",
          "[quadrature]")
{
  // A Gauss-Legendre rule that is exact to degree 2m - 1 uses m points,
  // which are the points returned by get_gl_points(m)
  auto m = GENERATE(range(1, 9));
  auto pts = quadrature::get_gl_points<double>(m);
  auto [p, w] = quadrature::make_quadrature<double>(
      quadrature::type::gauss_jacobi, cell::type::interval,
      polyset::type::standard, 2 * m - 1);

  REQUIRE(p.size() == pts.size());
  for (std::size_t i = 0; i < pts.size(); ++i)
    CHECK(pts[i] == Catch::Approx(p[i]).margin(1e-15));
}

namespace
{
/// Exact moment \f$\int_{-1}^{1} x^k (1 - x)^a (1 + x)^b \, dx\f$,
/// from \f$x = 2 t - 1\f$, the binomial expansion of \f$(2 t - 1)^k\f$
/// and the beta function.
double jacobi_moment(int k, double a, double b)
{
  double sum = 0;
  for (int j = 0; j <= k; ++j)
  {
    double binom = std::tgamma(k + 1.0)
                   / (std::tgamma(j + 1.0) * std::tgamma(k - j + 1.0));
    double beta = std::tgamma(j + b + 1) * std::tgamma(a + 1)
                  / std::tgamma(j + a + b + 2);
    double sign = (k - j) % 2 == 0 ? 1.0 : -1.0;
    sum += sign * binom * std::pow(2.0, j) * beta;
  }
  return std::pow(2.0, a + b + 1) * sum;
}
} // namespace

TEST_CASE("Rules with two prescribed points for an asymmetric Jacobi weight",
          "[quadrature]")
{
  // With a != b the diagonal recurrence coefficients are nonzero, which
  // the Legendre (a = b = 0) rules used elsewhere never exercise
  std::pair<double, double> ab
      = GENERATE(std::pair{1.0, 0.0}, std::pair{2.0, 1.0}, std::pair{0.5, 3.0});
  std::pair<double, double> x12
      = GENERATE(std::pair{-1.0, 1.0}, std::pair{-1.25, 1.5});
  int n = GENERATE(range(2, 7));
  auto [a, b] = ab;
  auto [x1, x2] = x12;

  auto [alpha, beta] = quadrature::impl::rec_jacobi<double>(n, a, b);
  auto [x, w] = quadrature::impl::lobatto<double>(alpha, beta, x1, x2);
  REQUIRE(x.size() == static_cast<std::size_t>(n));
  REQUIRE(w.size() == static_cast<std::size_t>(n));

  // Both prescribed points are nodes of the rule
  for (double xp : {x1, x2})
  {
    auto it = std::ranges::min_element(x, {}, [xp](double xi)
                                       { return std::abs(xi - xp); });
    CHECK(*it == Catch::Approx(xp).margin(1e-13));
  }

  // The rule is exact for polynomials of degree at most 2n - 3
  for (int k = 0; k <= 2 * n - 3; ++k)
  {
    double q = 0;
    for (int i = 0; i < n; ++i)
      q += w[i] * std::pow(x[i], k);
    CHECK(q == Catch::Approx(jacobi_moment(k, a, b)).margin(1e-12));
  }
}
