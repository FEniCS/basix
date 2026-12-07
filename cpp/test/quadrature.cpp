// Copyright (c) 2026 Garth N. Wells
// FEniCS Project
// SPDX-License-Identifier:    MIT

#include <algorithm>
#include <array>
#include <basix/cell.h>
#include <basix/polyset.h>
#include <basix/quadrature.h>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/generators/catch_generators_range.hpp>
#include <cmath>
#include <cstddef>
#include <functional>
#include <numeric>
#include <ranges>
#include <stdexcept>
#include <tuple>
#include <type_traits>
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

TEMPLATE_TEST_CASE("Worku-Hicken-Zingg triangle rules are exact",
                   "[quadrature]", float, double)
{
  // Integral of x^a y^b over the reference triangle is a! b! / (a + b + 2)!
  auto m = GENERATE(1, 2, 3, 10, 30, 31, 50, 51, 79, 80, 81, 82, 83, 84);
  auto [pts, wts] = quadrature::make_quadrature<TestType>(
      quadrature::type::worku_hicken_zingg, cell::type::triangle,
      polyset::type::standard, m);
  REQUIRE(pts.size() == 2 * wts.size());
  CHECK(std::ranges::all_of(wts, [](TestType w) { return w > 0; }));

  const double rtol = std::is_same_v<TestType, float> ? 1e-4 : 1e-12;
  for (int a = 0; a <= m; ++a)
  {
    for (int b = 0; a + b <= m; ++b)
    {
      double q = 0.0;
      for (std::size_t i = 0; i < wts.size(); ++i)
      {
        q += static_cast<double>(wts[i]) * std::pow(pts[2 * i], a)
             * std::pow(pts[2 * i + 1], b);
      }
      const double exact = std::exp(std::lgamma(a + 1) + std::lgamma(b + 1)
                                    - std::lgamma(a + b + 3));
      CAPTURE(m, a, b);
      CHECK(q == Catch::Approx(exact).epsilon(rtol));
    }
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

TEST_CASE("Quadrature rejects a negative degree", "[quadrature]")
{
  auto rule = GENERATE(
      quadrature::type::Default, quadrature::type::gauss_jacobi,
      quadrature::type::gll, quadrature::type::xiao_gimbutas,
      quadrature::type::worku_hicken_zingg, quadrature::type::witherden_vincent,
      quadrature::type::zienkiewicz_taylor, quadrature::type::keast,
      quadrature::type::strang_fix);
  auto celltype = GENERATE(cell::type::interval, cell::type::triangle,
                           cell::type::tetrahedron);
  auto m = GENERATE(-1, -3);
  CHECK_THROWS_AS(quadrature::make_quadrature<double>(
                      rule, celltype, polyset::type::standard, m),
                  std::invalid_argument);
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

TEST_CASE("Symmetric quadrature rules are invariant under the cell symmetries",
          "[quadrature]")
{
  // Each symmetry maps a point (x, y) of the reference cell to a point
  // of the same cell.
  using map_t = std::function<std::array<double, 2>(double, double)>;
  auto [celltype, mmax, maps] = GENERATE(
      std::tuple{cell::type::interval, 40,
                 std::vector<map_t>{[](double x, double)
                                    { return std::array{1 - x, 0.0}; }}},
      std::tuple{
          cell::type::triangle, 84,
          std::vector<map_t>{
              [](double x, double y) { return std::array{y, x}; },
              [](double x, double y) { return std::array{1 - x - y, y}; },
              [](double x, double y) { return std::array{y, 1 - x - y}; }}},
      std::tuple{cell::type::quadrilateral, 30,
                 std::vector<map_t>{
                     [](double x, double y) { return std::array{y, x}; },
                     [](double x, double y) { return std::array{1 - x, y}; }}});

  const std::size_t tdim = cell::topological_dimension(celltype);
  for (int m = 0; m <= mmax; ++m)
  {
    CAPTURE(static_cast<int>(celltype), m);
    auto [pts, wts] = quadrature::make_quadrature<double>(
        quadrature::get_symmetric_rule(celltype, m), celltype,
        polyset::type::standard, m);
    REQUIRE(!wts.empty());
    REQUIRE(pts.size() == wts.size() * tdim);
    const auto point_indices = std::views::iota(std::size_t{0}, wts.size());
    for (const map_t& f : maps)
    {
      for (std::size_t i : point_indices)
      {
        const std::array<double, 2> q
            = f(pts[i * tdim], tdim == 2 ? pts[i * tdim + 1] : 0.0);
        const auto matches_point_and_weight
            = [&pts, &wts, &q, tdim, i](std::size_t j)
        {
          double d = 0.0;
          for (std::size_t k = 0; k < tdim; ++k)
            d += std::abs(pts[j * tdim + k] - q[k]);
          return d < 1e-12 and std::abs(wts[i] - wts[j]) < 1e-12;
        };
        CAPTURE(i, q[0], q[1]);
        CHECK(std::ranges::any_of(point_indices, matches_point_and_weight));
      }
    }
  }
}

namespace
{
/// Exact integral of x^a y^b z^c over a Basix reference cell
double monomial_integral(cell::type celltype, std::array<int, 3> e)
{
  auto factorial = [](int n)
  {
    double f = 1.0;
    for (int i = 2; i <= n; ++i)
      f *= i;
    return f;
  };

  auto [a, b, c] = e;
  switch (celltype)
  {
  case cell::type::triangle:
    return factorial(a) * factorial(b) / factorial(a + b + 2);
  case cell::type::quadrilateral:
    return 1.0 / ((a + 1) * (b + 1));
  case cell::type::tetrahedron:
    return factorial(a) * factorial(b) * factorial(c)
           / factorial(a + b + c + 3);
  case cell::type::hexahedron:
    return 1.0 / ((a + 1) * (b + 1) * (c + 1));
  case cell::type::prism:
    return factorial(a) * factorial(b) / (factorial(a + b + 2) * (c + 1));
  case cell::type::pyramid:
    return factorial(c) * factorial(a + b + 2)
           / ((a + 1) * (b + 1) * factorial(a + b + c + 3));
  default:
    throw std::runtime_error("Unsupported cell type");
  }
}
} // namespace

TEST_CASE("Witherden-Vincent rules are exact to their degree", "[quadrature]")
{
  auto [celltype, max_degree] = GENERATE(
      std::pair{cell::type::triangle, 20},
      std::pair{cell::type::quadrilateral, 21},
      std::pair{cell::type::tetrahedron, 10},
      std::pair{cell::type::hexahedron, 11}, std::pair{cell::type::prism, 10},
      std::pair{cell::type::pyramid, 10});
  auto m = GENERATE_COPY(range(1, max_degree + 1));

  auto [pts, wts] = quadrature::make_quadrature<double>(
      quadrature::type::witherden_vincent, celltype, polyset::type::standard,
      m);
  const std::size_t tdim = cell::topological_dimension(celltype);
  REQUIRE(pts.size() == wts.size() * tdim);

  // All weights are positive and sum to the reference cell volume
  CHECK(std::ranges::all_of(wts, [](double w) { return w > 0.0; }));
  CHECK(std::reduce(wts.begin(), wts.end())
        == Catch::Approx(cell::volume<double>(celltype)).margin(1e-12));

  // Monomials of total degree at most m are integrated exactly
  for (int a = 0; a <= m; ++a)
  {
    for (int b = 0; b <= m - a; ++b)
    {
      for (int c = 0; c <= (tdim == 3 ? m - a - b : 0); ++c)
      {
        double q = 0.0;
        for (std::size_t i = 0; i < wts.size(); ++i)
        {
          double f
              = std::pow(pts[i * tdim], a) * std::pow(pts[i * tdim + 1], b);
          if (tdim == 3)
            f *= std::pow(pts[i * tdim + 2], c);
          q += wts[i] * f;
        }
        CHECK(q
              == Catch::Approx(monomial_integral(celltype, {a, b, c}))
                     .margin(1e-12));
      }
    }
  }
}

TEST_CASE("Witherden-Vincent rules reject degrees above the maximum",
          "[quadrature]")
{
  CHECK_THROWS(quadrature::make_quadrature<double>(
      quadrature::type::witherden_vincent, cell::type::hexahedron,
      polyset::type::standard, 12));
}
