// Copyright (c) 2020-2022 Chris Richardson, Matthew Scroggs and Garth N. Wells
// FEniCS Project
// SPDX-License-Identifier:    MIT

#include "e-lagrange.h"
#include "lattice.h"
#include "maps.h"
#include "math.h"
#include "mdspan.hpp"
#include "moments.h"
#include "polynomials.h"
#include "polyset.h"
#include "quadrature.h"
#include "sobolev-spaces.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <map>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

using namespace basix;
namespace md = md::MDSPAN_IMPL_PROPOSED_NAMESPACE;

namespace
{
//----------------------------------------------------------------------------
// Entity-interior nodes follow lattice::create order (first coordinate
// fastest). perm[row] is the source node for that row.
std::vector<std::vector<std::size_t>>
equispaced_permutations(cell::type entity, int degree, std::size_t ndofs)
{
  switch (entity)
  {
  case cell::type::interval:
  {
    std::vector<std::vector<std::size_t>> perms(
        1, std::vector<std::size_t>(ndofs));
    for (std::size_t i = 0; i < ndofs; ++i)
      perms[0][ndofs - 1 - i] = i;
    return perms;
  }
  case cell::type::triangle:
  {
    std::vector<std::vector<std::size_t>> perms(
        2, std::vector<std::size_t>(ndofs));
    // Row j of the triangular lattice has degree - 1 - j points.
    const auto index = [degree](int i, int j)
    { return (j - 1) * (2 * degree - 2 - j) / 2 + i - 1; };
    for (int j = 1; j < degree - 1; ++j)
    {
      for (int i = 1; i < degree - j; ++i)
      {
        const int col = index(i, j);
        perms[0][index(degree - i - j, i)] = col;
        perms[1][index(j, i)] = col;
      }
    }
    return perms;
  }
  case cell::type::quadrilateral:
  {
    std::vector<std::vector<std::size_t>> perms(
        2, std::vector<std::size_t>(ndofs));
    const std::size_t n = degree - 1;
    for (std::size_t j = 0; j < n; ++j)
    {
      for (std::size_t i = 0; i < n; ++i)
      {
        perms[0][i * n + n - 1 - j] = j * n + i;
        perms[1][i * n + j] = j * n + i;
      }
    }
    return perms;
  }
  default:
    throw std::invalid_argument("Equispaced entity permutations require an "
                                "interval, triangle or quadrilateral");
  }
}
//-----------------------------------------------------------------------------
std::tuple<lattice::type, lattice::simplex_method, bool>
variant_to_lattice(cell::type celltype, element::lagrange_variant variant)
{
  switch (variant)
  {
  case element::lagrange_variant::equispaced:
    return {lattice::type::equispaced, lattice::simplex_method::none, true};
  case element::lagrange_variant::gll_warped:
    return {lattice::type::gll, lattice::simplex_method::warp, true};
  case element::lagrange_variant::gll_isaac:
    return {lattice::type::gll, lattice::simplex_method::isaac, true};
  case element::lagrange_variant::gll_centroid:
    return {lattice::type::gll, lattice::simplex_method::centroid, true};
  case element::lagrange_variant::chebyshev_warped:
  {
    if (celltype == cell::type::interval
        or celltype == cell::type::quadrilateral
        or celltype == cell::type::hexahedron)
    {
      return {lattice::type::chebyshev, lattice::simplex_method::none, false};
    }
    else
    {
      // TODO: is this the best thing to do for simplices?
      return {lattice::type::chebyshev_plus_endpoints,
              lattice::simplex_method::warp, false};
    }
  }
  case element::lagrange_variant::chebyshev_isaac:
  {
    if (celltype == cell::type::interval
        or celltype == cell::type::quadrilateral
        or celltype == cell::type::hexahedron)
    {
      return {lattice::type::chebyshev, lattice::simplex_method::none, false};
    }
    else
    {
      // TODO: is this the best thing to do for simplices?
      return {lattice::type::chebyshev_plus_endpoints,
              lattice::simplex_method::isaac, false};
    }
  }
  case element::lagrange_variant::chebyshev_centroid:
    return {lattice::type::chebyshev, lattice::simplex_method::centroid, false};
  case element::lagrange_variant::gl_warped:
  {
    if (celltype == cell::type::interval
        or celltype == cell::type::quadrilateral
        or celltype == cell::type::hexahedron)
    {
      return {lattice::type::gl, lattice::simplex_method::none, false};
    }
    else
    {
      // TODO: is this the best thing to do for simplices?
      return {lattice::type::gl_plus_endpoints, lattice::simplex_method::warp,
              false};
    }
  }
  case element::lagrange_variant::gl_isaac:
  {
    if (celltype == cell::type::interval
        or celltype == cell::type::quadrilateral
        or celltype == cell::type::hexahedron)
    {
      return {lattice::type::gl, lattice::simplex_method::none, false};
    }
    else
    {
      // TODO: is this the best thing to do for simplices?
      return {lattice::type::gl_plus_endpoints, lattice::simplex_method::isaac,
              false};
    }
  }
  case element::lagrange_variant::gl_centroid:
    return {lattice::type::gl, lattice::simplex_method::centroid, false};
  default:
    throw std::runtime_error("Unsupported variant");
  }
}
//-----------------------------------------------------------------------------
template <std::floating_point T>
FiniteElement<T> create_d_lagrange(cell::type celltype, int degree,
                                   element::lagrange_variant variant,
                                   lattice::type lattice_type,
                                   lattice::simplex_method simplex_method,
                                   std::vector<int> dof_ordering)
{
  if (celltype == cell::type::prism or celltype == cell::type::pyramid)
  {
    throw std::runtime_error(
        "This variant is not yet supported on prisms and pyramids.");
  }

  const std::size_t tdim = cell::topological_dimension(celltype);
  const std::size_t ndofs
      = polyset::dim(celltype, polyset::type::standard, degree);
  const std::vector<std::vector<std::vector<int>>> topology
      = cell::topology(celltype);

  std::array<std::vector<impl::mdarray_t<T, 2>>, 4> x;
  std::array<std::vector<impl::mdarray_t<T, 4>>, 4> M;
  for (std::size_t i = 0; i < tdim; ++i)
  {
    std::size_t num_ent = cell::num_sub_entities(celltype, i);
    x[i] = std::vector<impl::mdarray_t<T, 2>>(num_ent,
                                              impl::mdarray_t<T, 2>(0, tdim));
    M[i] = std::vector<impl::mdarray_t<T, 4>>(
        num_ent, impl::mdarray_t<T, 4>(0, 1, 0, 1));
  }

  const int lattice_degree
      = celltype == cell::type::triangle
            ? degree + 3
            : (celltype == cell::type::tetrahedron ? degree + 4 : degree + 2);

  // Create points in interior
  const auto [pt, shape] = lattice::create<T>(
      celltype, lattice_degree, lattice_type, false, simplex_method);
  x[tdim].emplace_back(shape, pt);

  const std::size_t num_dofs = shape[0];
  auto& _M = M[tdim].emplace_back(num_dofs, 1, num_dofs, 1);
  for (std::size_t i = 0; i < _M.extent(0); ++i)
    _M(i, 0, i, 0) = 1.0;

  return FiniteElement(
      element::family::P, celltype, polyset::type::standard, degree, {},
      impl::mdspan_t<const T, 2>(math::eye<T>(ndofs).data(), ndofs, ndofs),
      impl::to_mdspan(x), impl::to_mdspan(M), 0, maps::type::identity,
      sobolev::space::L2, true, degree, degree, variant,
      element::dpc_variant::unset, std::move(dof_ordering));
}
//----------------------------------------------------------------------------
template <std::floating_point T>
FiniteElement<T>
create_d_iso(cell::type celltype, int degree, element::lagrange_variant variant,
             lattice::type lattice_type, lattice::simplex_method simplex_method)
{
  if (celltype == cell::type::prism or celltype == cell::type::pyramid)
  {
    throw std::runtime_error(
        "This variant is not yet supported on prisms and pyramids.");
  }

  const std::size_t tdim = cell::topological_dimension(celltype);
  const std::size_t ndofs
      = polyset::dim(celltype, polyset::type::macroedge, degree);
  const std::vector<std::vector<std::vector<int>>> topology
      = cell::topology(celltype);

  std::array<std::vector<impl::mdarray_t<T, 2>>, 4> x;
  std::array<std::vector<impl::mdarray_t<T, 4>>, 4> M;
  for (std::size_t i = 0; i < tdim; ++i)
  {
    std::size_t num_ent = cell::num_sub_entities(celltype, i);
    x[i] = std::vector<impl::mdarray_t<T, 2>>(num_ent,
                                              impl::mdarray_t<T, 2>(0, tdim));
    M[i] = std::vector<impl::mdarray_t<T, 4>>(
        num_ent, impl::mdarray_t<T, 4>(0, 1, 0, 1));
  }

  const int lattice_degree
      = celltype == cell::type::triangle
            ? 2 * degree + 3
            : (celltype == cell::type::tetrahedron ? 2 * degree + 4
                                                   : 2 * degree + 2);

  // Create points in interior
  const auto [pt, shape] = lattice::create<T>(
      celltype, lattice_degree, lattice_type, false, simplex_method);
  x[tdim].emplace_back(shape, pt);

  const std::size_t num_dofs = shape[0];
  auto& _M = M[tdim].emplace_back(num_dofs, 1, num_dofs, 1);
  for (std::size_t i = 0; i < _M.extent(0); ++i)
    _M(i, 0, i, 0) = 1.0;

  return FiniteElement(
      element::family::iso, celltype, polyset::type::macroedge, degree, {},
      impl::mdspan_t<const T, 2>(math::eye<T>(ndofs).data(), ndofs, ndofs),
      impl::to_mdspan(x), impl::to_mdspan(M), 0, maps::type::identity,
      sobolev::space::L2, true, degree, degree, variant,
      element::dpc_variant::unset);
}
//----------------------------------------------------------------------------
template <std::floating_point T>
FiniteElement<T> create_legendre(cell::type celltype, int degree,
                                 bool discontinuous,
                                 std::vector<int> dof_ordering)
{
  if (!discontinuous)
    throw std::runtime_error("Legendre variant must be discontinuous");

  const std::size_t tdim = cell::topological_dimension(celltype);
  const std::size_t ndofs
      = polyset::dim(celltype, polyset::type::standard, degree);
  const std::vector<std::vector<std::vector<int>>> topology
      = cell::topology(celltype);

  std::array<std::vector<impl::mdarray_t<T, 2>>, 4> x;
  std::array<std::vector<impl::mdarray_t<T, 4>>, 4> M;

  // Evaluate moment space at quadrature points
  const auto [_pts, wts] = quadrature::make_quadrature<T>(
      quadrature::type::Default, celltype, polyset::type::standard, degree * 2);
  assert(!wts.empty());
  impl::mdspan_t<const T, 2> pts(_pts.data(), wts.size(),
                                 _pts.size() / wts.size());
  const auto [_phi, pshape] = polynomials::tabulate(polynomials::type::legendre,
                                                    celltype, degree, pts);
  impl::mdspan_t<const T, 2> phi(_phi.data(), pshape);
  for (std::size_t d = 0; d < tdim; ++d)
  {
    for (std::size_t e = 0; e < topology[d].size(); ++e)
    {
      x[d].emplace_back(0, tdim);
      M[d].emplace_back(0, 1, 0, 1);
    }
  }

  auto& _x = x[tdim].emplace_back(pts.extents());
  std::copy_n(pts.data_handle(), pts.size(), _x.data());
  auto& _M = M[tdim].emplace_back(ndofs, 1, pts.extent(0), 1);
  for (std::size_t i = 0; i < ndofs; ++i)
    for (std::size_t j = 0; j < pts.extent(0); ++j)
      _M(i, 0, j, 0) = phi(i, j) * wts[j];

  sobolev::space space
      = discontinuous ? sobolev::space::L2 : sobolev::space::H1;
  return FiniteElement<T>(
      element::family::P, celltype, polyset::type::standard, degree, {},
      impl::mdspan_t<T, 2>(math::eye<T>(ndofs).data(), ndofs, ndofs),
      impl::to_mdspan(x), impl::to_mdspan(M), 0, maps::type::identity, space,
      discontinuous, degree, degree, element::lagrange_variant::legendre,
      element::dpc_variant::unset, std::move(dof_ordering));
}
//-----------------------------------------------------------------------------
template <std::floating_point T>
FiniteElement<T> create_bernstein(cell::type celltype, int degree,
                                  bool discontinuous,
                                  std::vector<int> dof_ordering)
{
  assert(degree > 0);
  if (celltype != cell::type::interval and celltype != cell::type::triangle
      and celltype != cell::type::tetrahedron)
  {
    throw std::runtime_error(
        "Bernstein elements are currently only supported on simplices.");
  }

  const std::size_t tdim = cell::topological_dimension(celltype);
  const std::vector<std::vector<std::vector<int>>> topology
      = cell::topology(celltype);

  std::array<std::vector<impl::mdarray_t<T, 2>>, 4> x;
  std::array<std::vector<impl::mdarray_t<T, 4>>, 4> M;

  const std::array<std::size_t, 4> nb
      = {1,
         static_cast<std::size_t>(polynomials::dim(
             polynomials::type::bernstein, cell::type::interval, degree)),
         static_cast<std::size_t>(polynomials::dim(
             polynomials::type::bernstein, cell::type::triangle, degree)),
         static_cast<std::size_t>(polynomials::dim(
             polynomials::type::bernstein, cell::type::tetrahedron, degree))};

  constexpr std::array<cell::type, 4> ct
      = {cell::type::point, cell::type::interval, cell::type::triangle,
         cell::type::tetrahedron};

  const std::array<std::size_t, 4> nb_interior
      = {1, degree < 2 ? 0 : nb[1] - 2, degree < 3 ? 0 : nb[2] + 3 - 3 * nb[1],
         degree < 4 ? 0 : nb[3] + 6 * nb[1] - 4 * nb[2] - 4};

  std::array<std::vector<int>, 4> bernstein_bubbles;
  bernstein_bubbles[0].push_back(0);
  { // scope
    int ib = 0;
    for (int i = 0; i <= degree; ++i)
    {
      if (i > 0 and i < degree)
      {
        bernstein_bubbles[1].push_back(ib);
      }
      ++ib;
    }
  }
  { // scope
    int ib = 0;
    for (int i = 0; i <= degree; ++i)
    {
      for (int j = 0; j <= degree - i; ++j)
      {
        if (i > 0 and j > 0 and i + j < degree)
          bernstein_bubbles[2].push_back(ib);
        ++ib;
      }
    }
  }
  { // scope
    int ib = 0;
    for (int i = 0; i <= degree; ++i)
    {
      for (int j = 0; j <= degree - i; ++j)
      {
        for (int k = 0; k <= degree - i - j; ++k)
        {
          if (i > 0 and j > 0 and k > 0 and i + j + k < degree)
            bernstein_bubbles[3].push_back(ib);
          ++ib;
        }
      }
    }
  }

  for (std::size_t v = 0; v < topology[0].size(); ++v)
  {
    const auto [entity, shape] = cell::sub_entity_geometry<T>(celltype, 0, v);
    x[0].emplace_back(shape, entity);
    M[0].emplace_back(std::array<std::size_t, 4>{1, 1, 1, 1}, 1);
  }

  for (std::size_t d = 1; d <= tdim; ++d)
  {
    if (nb_interior[d] == 0)
    {
      for (std::size_t e = 0; e < topology[d].size(); ++e)
      {
        x[d].emplace_back(0, tdim);
        M[d].emplace_back(0, 1, 0, 1);
      }
    }
    else
    {
      const auto [_pts, wts]
          = quadrature::make_quadrature<T>(quadrature::type::Default, ct[d],
                                           polyset::type::standard, degree * 2);
      assert(!wts.empty());
      impl::mdspan_t<const T, 2> pts(_pts.data(), wts.size(),
                                     _pts.size() / wts.size());

      const auto [_phi, pshape] = polynomials::tabulate(
          polynomials::type::legendre, ct[d], degree, pts);
      impl::mdspan_t<const T, 2> phi(_phi.data(), pshape);
      const auto [_bern, bshape] = polynomials::tabulate(
          polynomials::type::bernstein, ct[d], degree, pts);
      impl::mdspan_t<const T, 2> bern(_bern.data(), bshape);

      assert(phi.extent(0) == nb[d]);
      const std::size_t npts = pts.extent(0);

      // mat = phi * (wts * bern)^T, computed via BLAS (math::dot) rather
      // than a triple loop.
      impl::mdarray_t<T, 2> mat(nb[d], nb[d]);
      {
        std::vector<T> Bb(wts.size() * nb[d]);
        impl::mdspan_t<T, 2> B(Bb.data(), wts.size(), nb[d]);
        for (std::size_t k = 0; k < wts.size(); ++k)
          for (std::size_t j = 0; j < nb[d]; ++j)
            B(k, j) = wts[k] * bern(j, k);
        math::dot(phi, B, impl::mdspan_t<T, 2>(mat.data(), mat.extents()));
      }

      impl::mdarray_t<T, 2> minv(mat.extents());
      {
        std::vector<T> id = math::eye<T>(nb[d]);
        impl::mdspan_t<T, 2> _id(id.data(), nb[d], nb[d]);
        impl::mdspan_t<T, 2> _mat(mat.data(), mat.extents());
        std::vector<T> minv_data = math::solve<T>(_mat, _id);
        std::ranges::copy(minv_data, minv.data());
      }

      // The interior "bubble" dof interpolation matrix for dimension d is
      // the same for every entity of that dimension (only the physical
      // point mapping x[d][e] differs), so compute it once here via
      // math::dot rather than once per entity with a per-point loop.
      const std::size_t nbub = bernstein_bubbles[d].size();
      impl::mdarray_t<T, 2> moment(nbub, npts);
      {
        impl::mdarray_t<T, 2> minv_bubbles(nbub, nb[d]);
        for (std::size_t i = 0; i < nbub; ++i)
          for (std::size_t k = 0; k < nb[d]; ++k)
            minv_bubbles(i, k) = minv(bernstein_bubbles[d][i], k);

        math::dot(impl::mdspan_t<const T, 2>(minv_bubbles.data(),
                                             minv_bubbles.extents()),
                  phi, impl::mdspan_t<T, 2>(moment.data(), moment.extents()));
        for (std::size_t i = 0; i < nbub; ++i)
          for (std::size_t p = 0; p < npts; ++p)
            moment(i, p) *= wts[p];
      }

      M[d] = std::vector<impl::mdarray_t<T, 4>>(
          cell::num_sub_entities(celltype, d),
          impl::mdarray_t<T, 4>(nb_interior[d], 1, npts, 1));
      for (std::size_t e = 0; e < topology[d].size(); ++e)
      {
        auto [_entity_x, shape] = cell::sub_entity_geometry<T>(celltype, d, e);
        impl::mdspan_t<T, 2> entity_x(_entity_x.data(), shape);
        std::span<const T> x0(entity_x.data_handle(), shape[1]);
        {
          auto& _x = x[d].emplace_back(pts.extent(0), shape[1]);
          for (std::size_t i = 0; i < _x.extent(0); ++i)
            for (std::size_t j = 0; j < _x.extent(1); ++j)
              _x(i, j) = x0[j];
        }

        for (std::size_t j = 0; j < pts.extent(0); ++j)
          for (std::size_t k0 = 0; k0 < pts.extent(1); ++k0)
            for (std::size_t k1 = 0; k1 < shape[1]; ++k1)
              x[d][e](j, k1) += (entity_x(k0 + 1, k1) - x0[k1]) * pts(j, k0);

        for (std::size_t i = 0; i < nbub; ++i)
          for (std::size_t p = 0; p < npts; ++p)
            M[d][e](i, 0, p, 0) = moment(i, p);
      }
    }
  }

  sobolev::space space
      = discontinuous ? sobolev::space::L2 : sobolev::space::H1;
  const std::size_t ndofs
      = polyset::dim(celltype, polyset::type::standard, degree);
  return FiniteElement<T>(
      element::family::P, celltype, polyset::type::standard, degree, {},
      impl::mdspan_t<T, 2>(math::eye<T>(ndofs).data(), ndofs, ndofs),
      impl::to_mdspan(x), impl::to_mdspan(M), 0, maps::type::identity, space,
      discontinuous, degree, degree, element::lagrange_variant::bernstein,
      element::dpc_variant::unset, std::move(dof_ordering));
}
//-----------------------------------------------------------------------------
} // namespace

//----------------------------------------------------------------------------
template <std::floating_point T>
FiniteElement<T>
basix::element::create_lagrange(cell::type celltype, int degree,
                                lagrange_variant variant, bool discontinuous,
                                const std::vector<int>& dof_ordering)
{
  if (celltype == cell::type::point)
  {
    if (degree != 0)
      throw std::runtime_error("Can only create order 0 Lagrange on a point");

    std::array<std::vector<impl::mdarray_t<T, 2>>, 4> x;
    std::array<std::vector<impl::mdarray_t<T, 4>>, 4> M;
    x[0].emplace_back(1, 0);
    M[0].emplace_back(md::dextents<std::size_t, 4>{1, 1, 1, 1}, 1);
    return FiniteElement<T>(
        family::P, cell::type::point, polyset::type::standard, 0, {},
        impl::mdspan_t<T, 2>(math::eye<T>(1).data(), 1, 1), impl::to_mdspan(x),
        impl::to_mdspan(M), 0, maps::type::identity, sobolev::space::H1,
        discontinuous, degree, degree, element::lagrange_variant::unset,
        element::dpc_variant::unset, dof_ordering);
  }

  if (variant == lagrange_variant::legendre)
    return create_legendre<T>(celltype, degree, discontinuous, dof_ordering);

  if (variant == element::lagrange_variant::bernstein)
  {
    if (degree == 0)
      variant = lagrange_variant::unset;
    else
      return create_bernstein<T>(celltype, degree, discontinuous, dof_ordering);
  }

  if (variant == lagrange_variant::unset)
  {
    if (degree < 3)
      variant = element::lagrange_variant::gll_warped;
    else
    {
      throw std::runtime_error(
          "Lagrange elements of degree > 2 need to be given a variant.");
    }
  }

  auto [lattice_type, simplex_method, exterior]
      = variant_to_lattice(celltype, variant);

  if (!exterior)
  {
    // Points used to define this variant are all interior to the cell,
    // so this variant requires that the element is discontinuous
    if (!discontinuous)
    {
      throw std::runtime_error("This variant of Lagrange is only supported for "
                               "discontinuous elements");
    }
    return create_d_lagrange<T>(celltype, degree, variant, lattice_type,
                                simplex_method, dof_ordering);
  }

  const std::size_t tdim = cell::topological_dimension(celltype);
  const std::size_t psize
      = polyset::dim(celltype, polyset::type::standard, degree);
  const std::size_t ndofs
      = celltype == cell::type::pyramid
            ? polynomials::dim(polynomials::type::lagrange, celltype, degree)
            : psize;
  const std::vector<std::vector<std::vector<int>>> topology
      = cell::topology(celltype);

  std::vector<T> data = celltype == cell::type::pyramid
                            ? std::vector<T>(ndofs * psize)
                            : math::eye<T>(ndofs);
  impl::mdspan_t<T, 2> wcoeffs(data.data(), ndofs, psize);
  if (celltype == cell::type::pyramid)
  {
    const auto [_pts, wts] = quadrature::make_quadrature<T>(
        quadrature::type::Default, cell::type::pyramid, polyset::type::standard,
        2 * degree);
    impl::mdspan_t<const T, 2> pts(_pts.data(), wts.size(),
                                   _pts.size() / wts.size());

    const auto [_pset_table, shape] = polyset::tabulate(
        cell::type::pyramid, polyset::type::standard, degree, 0, pts);
    impl::mdspan_t<const T, 3> pset_table(_pset_table.data(), shape);
    const auto [_poly_table, shape2] = polynomials::tabulate(
        polynomials::type::lagrange, cell::type::pyramid, degree, pts);
    impl::mdspan_t<const T, 2> poly_table(_poly_table.data(), shape2);

    // wcoeffs = poly_table * (wts * pset_table)^T, computed via BLAS
    // (math::dot) rather than a triple loop; pset_table is transposed
    // into B since its natural layout has the point index last.
    std::vector<T> Bb(wts.size() * psize);
    impl::mdspan_t<T, 2> B(Bb.data(), wts.size(), psize);
    for (std::size_t k = 0; k < wts.size(); ++k)
      for (std::size_t j = 0; j < psize; ++j)
        B(k, j) = wts[k] * pset_table(0, j, k);

    math::dot(poly_table, B, wcoeffs);
  }

  std::array<std::vector<impl::mdarray_t<T, 2>>, 4> x;
  std::array<std::vector<impl::mdarray_t<T, 4>>, 4> M;
  std::map<cell::type, std::vector<std::vector<std::size_t>>> permutations;
  if (degree == 0)
  {
    if (!discontinuous)
    {
      throw std::runtime_error(
          "Cannot create a continuous order 0 Lagrange basis function");
    }

    for (std::size_t i = 0; i < tdim; ++i)
    {
      std::size_t num_entities = cell::num_sub_entities(celltype, i);
      x[i] = std::vector(num_entities, impl::mdarray_t<T, 2>(0, tdim));
      M[i] = std::vector(num_entities, impl::mdarray_t<T, 4>(0, 1, 0, 1));
    }

    const auto [pt, shape]
        = lattice::create<T>(celltype, 0, lattice_type, true, simplex_method);
    x[tdim].emplace_back(md::dextents<std::size_t, 2>{shape[0], shape[1]}, pt);
    auto& _M = M[tdim].emplace_back(shape[0], 1, shape[0], 1);
    std::fill(_M.data(), _M.data() + _M.size(), T(0));
    for (std::size_t i = 0; i < shape[0]; ++i)
      _M(i, 0, i, 0) = 1;
  }
  else
  {
    // Create points at nodes, ordered by topology (vertices first)
    for (std::size_t dim = 0; dim <= tdim; ++dim)
    {
      // Loop over entities of dimension 'dim'
      for (std::size_t e = 0; e < topology[dim].size(); ++e)
      {
        const auto [entity_x, entity_x_shape]
            = cell::sub_entity_geometry<T>(celltype, dim, e);
        if (dim == 0)
        {
          x[dim].emplace_back(md::dextents<std::size_t, 2>{entity_x_shape[0],
                                                           entity_x_shape[1]},
                              entity_x);
          auto& _M
              = M[dim].emplace_back(entity_x_shape[0], 1, entity_x_shape[0], 1);
          std::fill(_M.data(), _M.data() + _M.size(), T(0));
          for (std::size_t i = 0; i < entity_x_shape[0]; ++i)
            _M(i, 0, i, 0) = 1;
        }
        else if (dim == tdim)
        {
          const auto [pt, shape] = lattice::create<T>(
              celltype, degree, lattice_type, false, simplex_method);
          x[dim].emplace_back(md::dextents<std::size_t, 2>{shape[0], shape[1]},
                              pt);
          auto& _M = M[dim].emplace_back(shape[0], 1, shape[0], 1);
          std::fill(_M.data(), _M.data() + _M.size(), T(0));
          for (std::size_t i = 0; i < shape[0]; ++i)
            _M(i, 0, i, 0) = 1;
        }
        else
        {
          cell::type ct = cell::sub_entity_type(celltype, dim, e);
          const auto [pt, shape] = lattice::create<T>(ct, degree, lattice_type,
                                                      false, simplex_method);
          if (variant == lagrange_variant::equispaced and !discontinuous
              and !permutations.contains(ct))
          {
            permutations.emplace(ct,
                                 equispaced_permutations(ct, degree, shape[0]));
          }
          impl::mdspan_t<const T, 2> lattice(pt.data(), shape);
          std::span<const T> x0(entity_x.data(), entity_x_shape[1]);
          impl::mdspan_t<const T, 2> entity_x_view(entity_x.data(),
                                                   entity_x_shape);

          auto& _x = x[dim].emplace_back(shape[0], entity_x_shape[1]);
          for (std::size_t i = 0; i < shape[0]; ++i)
            for (std::size_t j = 0; j < entity_x_shape[1]; ++j)
              _x(i, j) = x0[j];

          for (std::size_t j = 0; j < shape[0]; ++j)
            for (std::size_t k = 0; k < shape[1]; ++k)
              for (std::size_t q = 0; q < tdim; ++q)
                _x(j, q) += (entity_x_view(k + 1, q) - x0[q]) * lattice(j, k);

          auto& _M = M[dim].emplace_back(shape[0], 1, shape[0], 1);
          std::fill(_M.data(), _M.data() + _M.size(), T(0));
          for (std::size_t i = 0; i < shape[0]; ++i)
            _M(i, 0, i, 0) = 1;
        }
      }
    }
  }

  std::array<std::vector<mdspan_t<const T, 2>>, 4> xview = impl::to_mdspan(x);
  std::array<std::vector<mdspan_t<const T, 4>>, 4> Mview = impl::to_mdspan(M);
  std::array<std::vector<std::vector<T>>, 4> xbuffer;
  std::array<std::vector<std::vector<T>>, 4> Mbuffer;
  if (discontinuous)
  {
    std::array<std::vector<std::array<std::size_t, 2>>, 4> xshape;
    std::array<std::vector<std::array<std::size_t, 4>>, 4> Mshape;
    std::tie(xbuffer, xshape, Mbuffer, Mshape)
        = make_discontinuous(xview, Mview, tdim, 1);
    xview = impl::to_mdspan(xbuffer, xshape);
    Mview = impl::to_mdspan(Mbuffer, Mshape);
  }

  sobolev::space space
      = discontinuous ? sobolev::space::L2 : sobolev::space::H1;

  return FiniteElement<T>(
      family::P, celltype, polyset::type::standard, degree, {}, wcoeffs, xview,
      Mview, 0, maps::type::identity, space, discontinuous, degree, degree,
      variant, dpc_variant::unset, dof_ordering, std::move(permutations));
}
//-----------------------------------------------------------------------------
template <std::floating_point T>
FiniteElement<T> basix::element::create_iso(cell::type celltype, int degree,
                                            lagrange_variant variant,
                                            bool discontinuous)
{
  if (celltype != cell::type::interval && celltype != cell::type::quadrilateral
      && celltype != cell::type::hexahedron && celltype != cell::type::triangle
      && celltype != cell::type::tetrahedron)
  {
    throw std::runtime_error(
        "Can currently only create iso elements on "
        "intervals, triangles, tetrahedra, quadrilaterals, and hexahedra");
  }

  if (variant == lagrange_variant::unset)
  {
    if (degree < 3)
      variant = element::lagrange_variant::gll_warped;
    else
    {
      throw std::runtime_error(
          "Lagrange elements of degree > 2 need to be given a variant.");
    }
  }

  auto [lattice_type, simplex_method, exterior]
      = variant_to_lattice(celltype, variant);

  if (!exterior)
  {
    // Points used to define this variant are all interior to the cell,
    // so this variant requires that the element is discontinuous
    if (!discontinuous)
    {
      throw std::runtime_error("This variant of Lagrange is only supported for "
                               "discontinuous elements");
    }
    return create_d_iso<T>(celltype, degree, variant, lattice_type,
                           simplex_method);
  }

  const std::size_t tdim = cell::topological_dimension(celltype);
  const std::size_t ndofs
      = polyset::dim(celltype, polyset::type::macroedge, degree);
  const std::vector<std::vector<std::vector<int>>> topology
      = cell::topology(celltype);

  std::array<std::vector<impl::mdarray_t<T, 2>>, 4> x;
  std::array<std::vector<impl::mdarray_t<T, 4>>, 4> M;
  if (degree == 0)
  {
    if (!discontinuous)
    {
      throw std::runtime_error(
          "Cannot create a continuous order 0 Lagrange basis function");
    }

    for (std::size_t i = 0; i < tdim; ++i)
    {
      std::size_t num_entities = cell::num_sub_entities(celltype, i);
      x[i] = std::vector(num_entities, impl::mdarray_t<T, 2>(0, tdim));
      M[i] = std::vector(num_entities, impl::mdarray_t<T, 4>(0, 1, 0, 1));
    }

    const auto [pt, shape]
        = lattice::create<T>(celltype, 0, lattice_type, true, simplex_method);
    x[tdim].emplace_back(std::array<std::size_t, 2>{shape[0], shape[1]}, pt);
    auto& _M = M[tdim].emplace_back(
        std::array<std::size_t, 4>{shape[0], 1, shape[0], 1}, 0);
    for (std::size_t i = 0; i < shape[0]; ++i)
      _M(i, 0, i, 0) = 1;
  }
  else
  {
    // Create points at nodes, ordered by topology (vertices first)
    for (std::size_t dim = 0; dim <= tdim; ++dim)
    {
      // Loop over entities of dimension 'dim'
      for (std::size_t e = 0; e < topology[dim].size(); ++e)
      {
        const auto [entity_x, entity_x_shape]
            = cell::sub_entity_geometry<T>(celltype, dim, e);
        if (dim == 0)
        {
          x[dim].emplace_back(entity_x_shape, entity_x);
          auto& _M = M[dim].emplace_back(
              std::array<std::size_t, 4>{entity_x_shape[0], 1,
                                         entity_x_shape[0], 1},
              0);
          for (std::size_t i = 0; i < entity_x_shape[0]; ++i)
            _M(i, 0, i, 0) = 1;
        }
        else if (dim == tdim)
        {
          const auto [pt, shape] = lattice::create<T>(
              celltype, 2 * degree, lattice_type, false, simplex_method);
          x[dim].emplace_back(shape, pt);
          auto& _M = M[dim].emplace_back(
              std::array<std::size_t, 4>{shape[0], 1, shape[0], 1}, 0);
          for (std::size_t i = 0; i < shape[0]; ++i)
            _M(i, 0, i, 0) = 1;
        }
        else
        {
          cell::type ct = cell::sub_entity_type(celltype, dim, e);
          const auto [pt, shape] = lattice::create<T>(
              ct, 2 * degree, lattice_type, false, simplex_method);
          impl::mdspan_t<const T, 2> lattice(pt.data(), shape);
          std::span<const T> x0(entity_x.data(), entity_x_shape[1]);
          impl::mdspan_t<const T, 2> entity_x_view(entity_x.data(),
                                                   entity_x_shape);

          auto& _x = x[dim].emplace_back(shape[0], entity_x_shape[1]);
          for (std::size_t i = 0; i < shape[0]; ++i)
            for (std::size_t j = 0; j < entity_x_shape[1]; ++j)
              _x(i, j) = x0[j];

          for (std::size_t j = 0; j < shape[0]; ++j)
            for (std::size_t k = 0; k < shape[1]; ++k)
              for (std::size_t q = 0; q < tdim; ++q)
                _x(j, q) += (entity_x_view(k + 1, q) - x0[q]) * lattice(j, k);

          auto& _M = M[dim].emplace_back(shape[0], 1, shape[0], 1);
          std::fill(_M.data(), _M.data() + _M.size(), T(0));
          for (std::size_t i = 0; i < shape[0]; ++i)
            _M(i, 0, i, 0) = 1;
        }
      }
    }
  }

  std::array<std::vector<mdspan_t<const T, 2>>, 4> xview = impl::to_mdspan(x);
  std::array<std::vector<mdspan_t<const T, 4>>, 4> Mview = impl::to_mdspan(M);
  std::array<std::vector<std::vector<T>>, 4> xbuffer;
  std::array<std::vector<std::vector<T>>, 4> Mbuffer;
  if (discontinuous)
  {
    std::array<std::vector<std::array<std::size_t, 2>>, 4> xshape;
    std::array<std::vector<std::array<std::size_t, 4>>, 4> Mshape;
    std::tie(xbuffer, xshape, Mbuffer, Mshape)
        = make_discontinuous(xview, Mview, tdim, 1);
    xview = impl::to_mdspan(xbuffer, xshape);
    Mview = impl::to_mdspan(Mbuffer, Mshape);
  }

  sobolev::space space
      = discontinuous ? sobolev::space::L2 : sobolev::space::H1;
  return FiniteElement<T>(
      family::iso, celltype, polyset::type::macroedge, degree, {},
      impl::mdspan_t<T, 2>(math::eye<T>(ndofs).data(), ndofs, ndofs), xview,
      Mview, 0, maps::type::identity, space, discontinuous, degree, degree,
      variant, dpc_variant::unset);
}
//-----------------------------------------------------------------------------
/// @cond DOXYGEN_SHOULD_SKIP_THIS
template FiniteElement<float> element::create_lagrange(cell::type, int,
                                                       lagrange_variant, bool,
                                                       const std::vector<int>&);
template FiniteElement<double>
element::create_lagrange(cell::type, int, lagrange_variant, bool,
                         const std::vector<int>&);
template FiniteElement<float> element::create_iso(cell::type, int,
                                                  lagrange_variant, bool);
template FiniteElement<double> element::create_iso(cell::type, int,
                                                   lagrange_variant, bool);
/// @endcond
//-----------------------------------------------------------------------------
