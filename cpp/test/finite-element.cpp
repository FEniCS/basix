// Copyright (c) 2026 Garth N. Wells
// FEniCS Project
// SPDX-License-Identifier:    MIT

#include <algorithm>
#include <array>
#include <basix/cell.h>
#include <basix/dof-transformations.h>
#include <basix/element-families.h>
#include <basix/finite-element.h>
#include <basix/maps.h>
#include <basix/mdspan.hpp>
#include <basix/moments.h>
#include <basix/polyset.h>
#include <basix/quadrature.h>
#include <basix/sobolev-spaces.h>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <numeric>
#include <ranges>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace basix;

namespace
{
/// Create a Lagrange element of the given degree on the given cell
FiniteElement<double> lagrange(cell::type celltype, int degree)
{
  return create_element<double>(element::family::P, celltype, degree,
                                element::lagrange_variant::equispaced,
                                element::dpc_variant::unset, false);
}
} // namespace

TEST_CASE(
    "Permutation classification rejects two rows selecting the same column",
    "[finite-element]")
{
  const auto permutations = doftransforms::as_permutations<double>(
      {{cell::type::interval, {{1, 0, 1, 0}, {1, 2, 2}}}}, 0.0);
  CHECK_FALSE(permutations.has_value());
}

TEST_CASE("Equispaced Lagrange permutes face DOFs in lattice order",
          "[finite-element]")
{
  const FiniteElement<double> e = lagrange(cell::type::tetrahedron, 4);
  std::vector<std::int32_t> labels(e.dim());
  std::iota(labels.begin(), labels.end(), 0);
  const std::vector<int>& face = e.entity_dofs()[2][0];
  REQUIRE(face.size() == 3);

  // One rotation of face 0 sends its three interior nodes 0 -> 1 -> 2 -> 0.
  constexpr std::uint32_t cell_info = 1u << 1;
  std::vector<std::int32_t> expected = labels;
  expected[face[0]] = labels[face[2]];
  expected[face[1]] = labels[face[0]];
  expected[face[2]] = labels[face[1]];

  std::vector<std::int32_t> actual = labels;
  e.permute(actual, cell_info);
  CHECK(actual == expected);
  e.permute_inv(actual, cell_info);
  CHECK(actual == labels);
}

TEST_CASE("Supplied DOF permutations are checked against the element",
          "[finite-element]")
{
  using mdspan2_t = md::mdspan<const double, md::dextents<std::size_t, 2>>;
  using mdspan4_t = md::mdspan<const double, md::dextents<std::size_t, 4>>;
  using perms_t = std::map<cell::type, std::vector<std::vector<std::size_t>>>;

  // Degree 3 Lagrange on a triangle has two DOFs on each edge
  const FiniteElement<double> e = lagrange(cell::type::triangle, 3);
  std::array<std::vector<mdspan2_t>, 4> x;
  std::array<std::vector<mdspan4_t>, 4> M;
  for (std::size_t d = 0; d < 4; ++d)
  {
    for (const auto& [data, shape] : e.x()[d])
      x[d].emplace_back(data.data(), shape);
    for (const auto& [data, shape] : e.M()[d])
      M[d].emplace_back(data.data(), shape);
  }
  const std::pair<std::vector<double>, std::array<std::size_t, 2>>& wcoeffs
      = e.wcoeffs();

  const auto create = [&x, &M, &wcoeffs](perms_t perms)
  {
    return FiniteElement<double>(
        element::family::P, cell::type::triangle, polyset::type::standard, 3,
        {}, mdspan2_t(wcoeffs.first.data(), wcoeffs.second), x, M, 0,
        maps::type::identity, sobolev::space::H1, false, 3, 3,
        element::lagrange_variant::equispaced, element::dpc_variant::unset, {},
        std::move(perms));
  };

  const FiniteElement<double> f = create({{cell::type::interval, {{1, 0}}}});
  CHECK(f.dof_transformations_are_permutations());
  CHECK(f.entity_transformations() == e.entity_transformations());

  // Too many transformations, wrong size, not a permutation, missing
  // and extra sub-entity types
  CHECK_THROWS_AS(create({{cell::type::interval, {{1, 0}, {1, 0}}}}),
                  std::invalid_argument);
  CHECK_THROWS_AS(create({{cell::type::interval, {{0}}}}),
                  std::invalid_argument);
  CHECK_THROWS_AS(create({{cell::type::interval, {{0, 0}}}}),
                  std::invalid_argument);
  CHECK_THROWS_AS(create({{cell::type::interval, {{0, 2}}}}),
                  std::invalid_argument);
  CHECK_THROWS_AS(create({{cell::type::triangle, {{}, {}}}}),
                  std::invalid_argument);
  CHECK_THROWS_AS(create({{cell::type::interval, {{1, 0}}},
                          {cell::type::triangle, {{}, {}}}}),
                  std::invalid_argument);
}

TEST_CASE("Lagrange elements are a partition of unity", "[finite-element]")
{
  auto celltype = GENERATE(cell::type::interval, cell::type::triangle,
                           cell::type::tetrahedron, cell::type::quadrilateral,
                           cell::type::hexahedron, cell::type::prism,
                           cell::type::pyramid);
  auto degree = GENERATE(1, 2, 3);
  auto e = lagrange(celltype, degree);

  auto [pts, wts] = quadrature::make_quadrature<double>(
      quadrature::type::Default, celltype, polyset::type::standard, 3);
  const std::size_t tdim = cell::topological_dimension(celltype);

  const auto shape = e.tabulate_shape(1, wts.size());
  std::vector<double> _T(shape[0] * shape[1] * shape[2] * shape[3]);
  e.tabulate(1, pts, {wts.size(), tdim}, _T);
  md::mdspan<const double, md::dextents<std::size_t, 4>> T(_T.data(), shape);
  REQUIRE(shape == e.tabulate_shape(1, wts.size()));
  REQUIRE(shape[2] == static_cast<std::size_t>(e.dim()));
  REQUIRE(shape[3] == 1);

  for (std::size_t p = 0; p < shape[1]; ++p)
  {
    // The basis functions sum to 1 ...
    double sum = 0.0;
    for (std::size_t i = 0; i < shape[2]; ++i)
      sum += T(0, p, i, 0);
    CHECK(sum == Catch::Approx(1.0).margin(1e-12));

    // ... so all of their derivatives sum to 0
    for (std::size_t d = 1; d < shape[0]; ++d)
    {
      double dsum = 0.0;
      for (std::size_t i = 0; i < shape[2]; ++i)
        dsum += T(d, p, i, 0);
      CHECK(dsum == Catch::Approx(0.0).margin(1e-10));
    }
  }
}

TEST_CASE("The Lagrange basis is a Kronecker delta at the element points",
          "[finite-element]")
{
  auto celltype = GENERATE(cell::type::interval, cell::type::triangle,
                           cell::type::tetrahedron, cell::type::quadrilateral,
                           cell::type::hexahedron, cell::type::prism,
                           cell::type::pyramid);
  auto degree = GENERATE(1, 2, 3);
  auto e = lagrange(celltype, degree);

  const auto& [x, xshape] = e.points();
  REQUIRE(xshape[0] == static_cast<std::size_t>(e.dim()));

  const auto shape = e.tabulate_shape(0, xshape[0]);
  std::vector<double> _T(shape[0] * shape[1] * shape[2] * shape[3]);
  e.tabulate(0, x, xshape, _T);
  md::mdspan<const double, md::dextents<std::size_t, 4>> T(_T.data(), shape);
  for (std::size_t p = 0; p < shape[1]; ++p)
    for (std::size_t i = 0; i < shape[2]; ++i)
      CHECK(T(0, p, i, 0) == Catch::Approx(p == i ? 1.0 : 0.0).margin(1e-11));
}

TEST_CASE("Entity DOFs partition the element degrees of freedom",
          "[finite-element]")
{
  auto celltype = GENERATE(cell::type::interval, cell::type::triangle,
                           cell::type::tetrahedron, cell::type::quadrilateral,
                           cell::type::hexahedron, cell::type::prism,
                           cell::type::pyramid);
  auto degree = GENERATE(1, 2, 3);
  auto e = lagrange(celltype, degree);

  const int tdim = cell::topological_dimension(celltype);
  const auto& edofs = e.entity_dofs();
  REQUIRE(edofs.size() == static_cast<std::size_t>(tdim) + 1);

  std::vector<int> count(e.dim(), 0);
  for (int dim = 0; dim <= tdim; ++dim)
  {
    REQUIRE(static_cast<int>(edofs[dim].size())
            == cell::num_sub_entities(celltype, dim));
    for (const auto& dofs : edofs[dim])
    {
      for (int dof : dofs)
      {
        REQUIRE(dof >= 0);
        REQUIRE(dof < e.dim());
        ++count[dof];
      }
    }
  }

  // Every DOF is associated with exactly one entity
  CHECK(std::ranges::all_of(count, [](int c) { return c == 1; }));

  // A degree-1 Lagrange element has exactly one DOF per vertex
  if (degree == 1)
  {
    for (const auto& dofs : edofs[0])
      CHECK(dofs.size() == 1);
  }
}

TEST_CASE("Discontinuous elements put all DOFs on the cell interior",
          "[finite-element]")
{
  auto celltype = GENERATE(cell::type::interval, cell::type::triangle,
                           cell::type::tetrahedron, cell::type::quadrilateral,
                           cell::type::hexahedron);
  auto degree = GENERATE(1, 2);
  auto e = create_element<double>(element::family::P, celltype, degree,
                                  element::lagrange_variant::equispaced,
                                  element::dpc_variant::unset, true);
  CHECK(e.discontinuous());
  CHECK(e.dim() == lagrange(celltype, degree).dim());
  CHECK(e.sobolev_space() == sobolev::space::L2);

  const int tdim = cell::topological_dimension(celltype);
  const auto& edofs = e.entity_dofs();
  for (int dim = 0; dim < tdim; ++dim)
    for (const auto& dofs : edofs[dim])
      CHECK(dofs.empty());
  REQUIRE(edofs[tdim].size() == 1);
  CHECK(static_cast<int>(edofs[tdim][0].size()) == e.dim());
}

TEST_CASE("Elements compare and hash by their definition", "[finite-element]")
{
  auto e0 = lagrange(cell::type::triangle, 2);
  auto e1 = lagrange(cell::type::triangle, 2);
  auto e2 = lagrange(cell::type::triangle, 3);
  auto e3 = lagrange(cell::type::quadrilateral, 2);

  CHECK(e0 == e1);
  CHECK(e0.hash() == e1.hash());

  CHECK(!(e0 == e2));
  CHECK(e0.hash() != e2.hash());

  CHECK(!(e0 == e3));
  CHECK(e0.hash() != e3.hash());

  // A Lagrange variant is part of the element's identity
  auto e4 = create_element<double>(element::family::P, cell::type::triangle, 2,
                                   element::lagrange_variant::gll_warped,
                                   element::dpc_variant::unset, false);
  CHECK(!(e0 == e4));
}

TEST_CASE("Vector-valued element families have the expected properties",
          "[finite-element]")
{
  auto celltype = GENERATE(cell::type::triangle, cell::type::tetrahedron);
  const std::size_t tdim = cell::topological_dimension(celltype);

  SECTION("Raviart-Thomas")
  {
    auto e = create_element<double>(element::family::RT, celltype, 1,
                                    element::lagrange_variant::unset,
                                    element::dpc_variant::unset, false);
    CHECK(e.value_shape() == std::vector<std::size_t>{tdim});
    CHECK(e.map_type() == maps::type::contravariantPiola);
    CHECK(e.sobolev_space() == sobolev::space::HDiv);
    CHECK(e.dim()
          == cell::num_sub_entities(celltype, static_cast<int>(tdim) - 1));
  }

  SECTION("Nedelec (first kind)")
  {
    auto e = create_element<double>(element::family::N1E, celltype, 1,
                                    element::lagrange_variant::unset,
                                    element::dpc_variant::unset, false);
    CHECK(e.value_shape() == std::vector<std::size_t>{tdim});
    CHECK(e.map_type() == maps::type::covariantPiola);
    CHECK(e.sobolev_space() == sobolev::space::HCurl);
    CHECK(e.dim() == cell::num_sub_entities(celltype, 1));
  }
}

TEST_CASE("Lagrange elements are H1 and embed degree-k polynomials",
          "[finite-element]")
{
  auto celltype = GENERATE(cell::type::interval, cell::type::triangle,
                           cell::type::tetrahedron, cell::type::quadrilateral,
                           cell::type::hexahedron);
  auto degree = GENERATE(1, 2, 3);
  auto e = lagrange(celltype, degree);

  CHECK(e.family() == element::family::P);
  CHECK(e.cell_type() == celltype);
  CHECK(e.degree() == degree);
  CHECK(e.sobolev_space() == sobolev::space::H1);
  CHECK(e.map_type() == maps::type::identity);
  CHECK(e.value_shape().empty());
  CHECK(!e.discontinuous());
  CHECK(e.embedded_subdegree() == degree);
  CHECK(e.embedded_superdegree() >= degree);
}

TEST_CASE("Face interpolation points are invariant under the face symmetries",
          "[finite-element]")
{
  // Face 0 of the reference tetrahedron lies on x + y + z = 1, with
  // barycentric coordinates (x, y, z). Its symmetries permute (x, y, z).
  const element::family family = GENERATE(
      element::family::RT, element::family::N1E, element::family::N2E,
      element::family::BDM, element::family::Regge, element::family::HHJ);
  const int degree = GENERATE(1, 2, 3, 4);
  const bool tensor
      = family == element::family::Regge or family == element::family::HHJ;
  const bool dpc
      = family == element::family::N2E or family == element::family::BDM;
  const FiniteElement<double> e = create_element<double>(
      family, cell::type::tetrahedron, degree,
      tensor ? element::lagrange_variant::unset
             : element::lagrange_variant::legendre,
      dpc ? element::dpc_variant::legendre : element::dpc_variant::unset,
      false);
  const auto& [pts, shape] = e.x()[2][0];
  const auto point_indices = std::views::iota(std::size_t{0}, shape[0]);
  CAPTURE(static_cast<int>(family), degree);
  for (std::size_t i : point_indices)
  {
    std::array<double, 3> p{pts[i * 3], pts[i * 3 + 1], pts[i * 3 + 2]};
    std::ranges::sort(p);
    bool has_permutation = true;
    while (has_permutation)
    {
      const auto matches_point = [&pts, &p](std::size_t j)
      {
        return std::abs(pts[j * 3] - p[0]) + std::abs(pts[j * 3 + 1] - p[1])
                   + std::abs(pts[j * 3 + 2] - p[2])
               < 1e-12;
      };
      CHECK(std::ranges::any_of(point_indices, matches_point));
      has_permutation = std::ranges::next_permutation(p).found;
    }
  }
}

TEST_CASE("Triangle cell moments accept quadrature degrees above the symmetric "
          "face limit",
          "[finite-element]")
{
  const FiniteElement<double> V = lagrange(cell::type::triangle, 1);
  CHECK_NOTHROW(moments::make_integral_moments(V, cell::type::tetrahedron,
                                               polyset::type::standard, 1, 84));
  CHECK_NOTHROW(moments::make_integral_moments(V, cell::type::triangle,
                                               polyset::type::standard, 1, 85));
  CHECK_THROWS_AS(moments::make_integral_moments(V, cell::type::tetrahedron,
                                                 polyset::type::standard, 1,
                                                 85),
                  std::invalid_argument);
}

TEST_CASE("Tabulate rejects a negative order and a wrongly sized output",
          "[finite-element]")
{
  const FiniteElement<double> e = lagrange(cell::type::triangle, 2);
  const std::vector<double> x = {0.2, 0.3, 0.5, 0.1};
  const std::array<std::size_t, 2> xshape = {2, 2};
  md::mdspan<const double, md::dextents<std::size_t, 2>> _x(x.data(), xshape);

  const std::array<std::size_t, 4> shape = e.tabulate_shape(2, xshape[0]);
  std::vector<double> data(shape[0] * shape[1] * shape[2] * shape[3]);
  CHECK_NOTHROW(e.tabulate(2, x, xshape, data));
  CHECK_THROWS_AS(
      e.tabulate(2, x, xshape, std::span(data).first(data.size() - 1)),
      std::invalid_argument);
  CHECK_THROWS_AS(e.tabulate(2, std::span(x).first(x.size() - 1), xshape, data),
                  std::invalid_argument);
  CHECK_THROWS_AS(e.tabulate(-1, x, xshape, data), std::invalid_argument);
  CHECK_THROWS_AS(e.tabulate(-1, _x,
                             md::mdspan<double, md::dextents<std::size_t, 4>>(
                                 data.data(), shape)),
                  std::invalid_argument);

  // Too few derivative rows, and each other extent off by one
  for (std::size_t i = 0; i < shape.size(); ++i)
  {
    std::array<std::size_t, 4> bad_shape = shape;
    bad_shape[i] += (i == 0) ? -1 : 1;
    std::vector<double> bad(bad_shape[0] * bad_shape[1] * bad_shape[2]
                            * bad_shape[3]);
    CHECK_THROWS_AS(e.tabulate(2, _x,
                               md::mdspan<double, md::dextents<std::size_t, 4>>(
                                   bad.data(), bad_shape)),
                    std::invalid_argument);
  }
}

TEST_CASE("Tabulate shape and values are right at high derivative orders",
          "[finite-element]")
{
  auto celltype = GENERATE(cell::type::interval, cell::type::triangle,
                           cell::type::tetrahedron, cell::type::quadrilateral,
                           cell::type::hexahedron, cell::type::prism,
                           cell::type::pyramid);
  const std::size_t tdim = cell::topological_dimension(celltype);
  const FiniteElement<double> e = lagrange(celltype, 1);

  // C(nd + tdim, tdim) for tdim = 1, 2, 3. The product of all factors
  // before dividing overflowed 64 bits from nd = 19 (nd = 20 on the
  // interval) (#1100).
  const std::array<int, 6> orders = {0, 1, 2, 19, 20, 25};
  const std::array<std::array<std::size_t, 6>, 3> counts = {{
      {1, 2, 3, 20, 21, 26},
      {1, 3, 6, 210, 231, 351},
      {1, 4, 10, 1540, 1771, 3276},
  }};
  const bool simplex = celltype == cell::type::interval
                       or celltype == cell::type::triangle
                       or celltype == cell::type::tetrahedron;

  const std::vector<double> x(tdim, 0.2);
  const std::size_t ndofs = e.dim();

  // Reference tabulation up to order 2, to check the leading rows of
  // each higher-order tabulation against
  const std::array<std::size_t, 4> shape2 = e.tabulate_shape(2, 1);
  std::vector<double> data2(shape2[0] * shape2[1] * shape2[2] * shape2[3]);
  e.tabulate(2, x, {1, tdim}, data2);

  for (std::size_t i = 0; i < orders.size(); ++i)
  {
    const std::array<std::size_t, 4> shape = e.tabulate_shape(orders[i], 1);
    CHECK(shape
          == std::array<std::size_t, 4>{counts[tdim - 1][i], 1, ndofs, 1});

    std::vector<double> data(shape[0] * shape[1] * shape[2] * shape[3]);
    e.tabulate(orders[i], x, {1, tdim}, data);
    for (std::size_t d = 0; d < shape[0]; ++d)
    {
      const std::span<const double> row
          = std::span(data).subspan(d * ndofs, ndofs);

      // P1 is a partition of unity, so every derivative of the sum is
      // zero. Pyramid derivatives are large at high orders, so scale the
      // tolerance by each row's largest value.
      double scale = 1.0;
      for (double v : row)
        scale = std::max(scale, std::abs(v));
      const double sum = std::accumulate(row.begin(), row.end(), 0.0);
      CHECK(std::abs(sum - (d == 0 ? 1.0 : 0.0)) <= 1e-12 * scale);

      // The leading rows match the order 2 tabulation
      if (d < shape2[0])
      {
        for (std::size_t k = 0; k < ndofs; ++k)
          CHECK(row[k] == Catch::Approx(data2[d * ndofs + k]).margin(1e-12));
      }

      // On simplices P1 is linear, so derivatives of order 2 and higher
      // are zero
      if (simplex and d > tdim)
      {
        for (double v : row)
          CHECK(std::abs(v) <= 1e-12);
      }
    }
  }
}
