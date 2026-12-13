// Copyright (c) 2026 Garth N. Wells
// FEniCS Project
// SPDX-License-Identifier:    MIT

#include <algorithm>
#include <array>
#include <basix/cell.h>
#include <basix/indexing.h>
#include <basix/mdspan.hpp>
#include <basix/polynomials.h>
#include <basix/polyset.h>
#include <basix/quadrature.h>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

using namespace basix;

TEST_CASE("Polyset dimensions match the tabulated array", "[polyset]")
{
  auto celltype = GENERATE(cell::type::point, cell::type::interval,
                           cell::type::triangle, cell::type::tetrahedron,
                           cell::type::quadrilateral, cell::type::hexahedron,
                           cell::type::prism, cell::type::pyramid);
  auto d = GENERATE(0, 1, 2, 3);
  auto nd = GENERATE(0, 1, 2);

  auto [pts, wts] = quadrature::make_quadrature<double>(
      quadrature::type::Default, celltype, polyset::type::standard, 2);
  const std::size_t tdim = cell::topological_dimension(celltype);
  md::mdspan<const double, md::dextents<std::size_t, 2>> x(pts.data(),
                                                           wts.size(), tdim);

  auto [P, shape]
      = polyset::tabulate<double>(celltype, polyset::type::standard, d, nd, x);
  CHECK(shape[0] == static_cast<std::size_t>(polyset::nderivs(celltype, nd)));
  CHECK(shape[1]
        == static_cast<std::size_t>(
            polyset::dim(celltype, polyset::type::standard, d)));
  CHECK(shape[2] == wts.size());
  REQUIRE(P.size() == shape[0] * shape[1] * shape[2]);
}

TEST_CASE("The orthonormal polyset is orthonormal", "[polyset]")
{
  // The polyset on a pyramid is rational, so a standard quadrature rule
  // does not integrate products of its members exactly.
  auto celltype = GENERATE(cell::type::interval, cell::type::triangle,
                           cell::type::tetrahedron, cell::type::quadrilateral,
                           cell::type::hexahedron, cell::type::prism);
  auto d = GENERATE(1, 2, 3, 4);

  auto [pts, wts] = quadrature::make_quadrature<double>(
      quadrature::type::Default, celltype, polyset::type::standard, 2 * d);
  const std::size_t tdim = cell::topological_dimension(celltype);
  md::mdspan<const double, md::dextents<std::size_t, 2>> x(pts.data(),
                                                           wts.size(), tdim);

  auto [_P, shape]
      = polyset::tabulate<double>(celltype, polyset::type::standard, d, 0, x);
  md::mdspan<const double, md::dextents<std::size_t, 3>> P(_P.data(), shape);

  for (std::size_t i = 0; i < shape[1]; ++i)
  {
    for (std::size_t j = 0; j <= i; ++j)
    {
      double integral = 0.0;
      for (std::size_t q = 0; q < shape[2]; ++q)
        integral += wts[q] * P(0, i, q) * P(0, j, q);
      CHECK(integral == Catch::Approx(i == j ? 1.0 : 0.0).margin(1e-11));
    }
  }
}

TEST_CASE("Polyset derivatives match a finite difference approximation",
          "[polyset]")
{
  auto celltype = GENERATE(cell::type::interval, cell::type::triangle,
                           cell::type::tetrahedron, cell::type::quadrilateral,
                           cell::type::hexahedron);
  const int d = 3;
  const std::size_t tdim = cell::topological_dimension(celltype);
  const double h = 1e-5;

  // A point in the interior of every reference cell considered here
  std::vector<double> x0(tdim, 0.2);

  // Build the stencil x0, x0 +/- h e_j for each direction j
  std::vector<double> pts;
  pts.insert(pts.end(), x0.begin(), x0.end());
  for (std::size_t j = 0; j < tdim; ++j)
  {
    for (double s : {h, -h})
    {
      std::vector<double> p = x0;
      p[j] += s;
      pts.insert(pts.end(), p.begin(), p.end());
    }
  }
  const std::size_t npts = 1 + 2 * tdim;
  md::mdspan<const double, md::dextents<std::size_t, 2>> x(pts.data(), npts,
                                                           tdim);

  auto [_P, shape]
      = polyset::tabulate<double>(celltype, polyset::type::standard, d, 1, x);
  md::mdspan<const double, md::dextents<std::size_t, 3>> P(_P.data(), shape);

  for (std::size_t j = 0; j < tdim; ++j)
  {
    // Index of the first derivative in direction j
    const std::size_t deriv = tdim == 1 ? indexing::idx(1)
                              : tdim == 2
                                  ? indexing::idx(j == 0, j == 1)
                                  : indexing::idx(j == 0, j == 1, j == 2);
    for (std::size_t i = 0; i < shape[1]; ++i)
    {
      const double fd = (P(0, i, 1 + 2 * j) - P(0, i, 2 + 2 * j)) / (2.0 * h);
      CHECK(P(deriv, i, 0) == Catch::Approx(fd).margin(1e-7));
    }
  }
}

TEST_CASE("Derivative indexing is triangular", "[polyset]")
{
  CHECK(indexing::idx(0) == 0);
  CHECK(indexing::idx(3) == 3);

  // 2D: (0,0), (1,0), (0,1), (2,0), (1,1), (0,2), ...
  CHECK(indexing::idx(0, 0) == 0);
  CHECK(indexing::idx(1, 0) == 1);
  CHECK(indexing::idx(0, 1) == 2);
  CHECK(indexing::idx(2, 0) == 3);
  CHECK(indexing::idx(1, 1) == 4);
  CHECK(indexing::idx(0, 2) == 5);

  // 3D: (0,0,0), (1,0,0), (0,1,0), (0,0,1), (2,0,0), ...
  CHECK(indexing::idx(0, 0, 0) == 0);
  CHECK(indexing::idx(1, 0, 0) == 1);
  CHECK(indexing::idx(0, 1, 0) == 2);
  CHECK(indexing::idx(0, 0, 1) == 3);
  CHECK(indexing::idx(2, 0, 0) == 4);

  // The index of the (n + 1)-th order derivatives starts where the
  // n-th order block ends, i.e. the map is a bijection onto [0, nderivs)
  for (int n = 0; n < 5; ++n)
  {
    std::vector<bool> seen(polyset::nderivs(cell::type::tetrahedron, n), false);
    for (int p = 0; p <= n; ++p)
    {
      for (int q = 0; p + q <= n; ++q)
      {
        for (int r = 0; p + q + r <= n; ++r)
        {
          const int i = indexing::idx(p, q, r);
          REQUIRE(i < static_cast<int>(seen.size()));
          REQUIRE(!seen[i]);
          seen[i] = true;
        }
      }
    }
    CHECK(std::ranges::all_of(seen, [](bool b) { return b; }));
  }
}

TEST_CASE("The number of derivatives is C(n + tdim, tdim)", "[polyset]")
{
  auto celltype = GENERATE(cell::type::point, cell::type::interval,
                           cell::type::triangle, cell::type::tetrahedron,
                           cell::type::quadrilateral, cell::type::hexahedron,
                           cell::type::prism, cell::type::pyramid);
  const std::size_t tdim = cell::topological_dimension(celltype);

  // Includes orders where the 32-bit product (n + 1)(n + 2)(n + 3)
  // overflows (n >= 1290) but the count itself fits in an int
  const std::array<int, 8> orders = {0, 1, 2, 5, 25, 1289, 1290, 2000};
  const std::array<std::array<int, 8>, 4> expected = {{
      {1, 1, 1, 1, 1, 1, 1, 1},
      {1, 2, 3, 6, 26, 1290, 1291, 2001},
      {1, 3, 6, 21, 351, 832695, 833986, 2003001},
      {1, 4, 10, 56, 3276, 358613980, 359447966, 1337337001},
  }};
  for (std::size_t i = 0; i < orders.size(); ++i)
    CHECK(polyset::nderivs(celltype, orders[i]) == expected[tdim][i]);

  CHECK_THROWS_AS(polyset::nderivs(celltype, -1), std::invalid_argument);
}

TEST_CASE("Derivative counts that do not fit in an int throw", "[polyset]")
{
  // C(3003, 3) and C(70003, 2) exceed INT_MAX
  CHECK_THROWS_AS(polyset::nderivs(cell::type::tetrahedron, 3000),
                  std::invalid_argument);
  CHECK_THROWS_AS(polyset::nderivs(cell::type::triangle, 70000),
                  std::invalid_argument);
  CHECK_THROWS_AS(
      polyset::nderivs(cell::type::interval, std::numeric_limits<int>::max()),
      std::invalid_argument);
}

TEST_CASE("Derivative indexing handles large representable indices",
          "[polyset]")
{
  CHECK(indexing::idx(0, 50000) == 1250075000);
  CHECK(indexing::idx(0, 0, 1290) == 359447965);
}

TEMPLATE_TEST_CASE("High degree Bernstein tabulation stays finite",
                   "[polynomials]", float, double)
{
  // At the midpoint the central binomial coefficient or an intermediate
  // product exceeds the range of TestType, while the basis value is finite.
  constexpr bool single_precision = std::is_same_v<TestType, float>;
  constexpr int degree = single_precision ? 132 : 1024;
  const std::array<TestType, 3> pts{0, 0.5, 1};
  const md::mdspan<const TestType, md::dextents<std::size_t, 2>> x(
      pts.data(), pts.size(), 1);
  const auto [data, shape] = polynomials::tabulate(
      polynomials::type::bernstein, cell::type::interval, degree, x);
  const md::mdspan<const TestType, md::dextents<std::size_t, 2>> values(
      data.data(), shape);
  for (std::size_t j = 0; j < pts.size(); ++j)
  {
    TestType sum = 0;
    for (std::size_t i = 0; i < values.extent(0); ++i)
      sum += values(i, j);
    CHECK(sum == Catch::Approx(1));
  }
  CHECK(values(0, 0) == 1);
  CHECK(values(degree, 2) == 1);
  const double central_value
      = single_precision ? 0.06931553447442225 : 0.024927805892979546;
  CHECK(values(degree / 2, 1) == Catch::Approx(central_value));
}
