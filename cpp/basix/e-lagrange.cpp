// Copyright (c) 2020-2022 Chris Richardson, Matthew Scroggs and Garth N. Wells
// FEniCS Project
// SPDX-License-Identifier:    MIT

#include "e-lagrange.h"
#include "cell.h"
#include "lattice.h"
#include "maps.h"
#include "math.h"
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

namespace
{
//----------------------------------------------------------------------------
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
    throw std::invalid_argument("Unsupported variant");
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
    throw std::invalid_argument(
        "This variant is not yet supported on prisms and pyramids.");
  }

  const std::size_t tdim = cell::topological_dimension(celltype);
  const std::size_t ndofs
      = polyset::dim(celltype, polyset::type::standard, degree);
  const std::vector<std::vector<std::vector<int>>> topology
      = cell::topology(celltype);

  std::array<std::vector<std::vector<T>>, 4> x_data, M_data;
  std::array<std::vector<std::array<std::size_t, 2>>, 4> x_shape;
  std::array<std::vector<std::array<std::size_t, 4>>, 4> M_shape;
  for (std::size_t i = 0; i < tdim; ++i)
  {
    std::size_t num_ent = cell::num_sub_entities(celltype, i);
    x_data[i].resize(num_ent);
    x_shape[i].assign(num_ent, {0, tdim});
    M_data[i].resize(num_ent);
    M_shape[i].assign(num_ent, {0, 1, 0, 1});
  }

  const int lattice_degree
      = celltype == cell::type::triangle
            ? degree + 3
            : (celltype == cell::type::tetrahedron ? degree + 4 : degree + 2);

  // Create points in interior
  const auto [pt, shape] = lattice::create<T>(
      celltype, lattice_degree, lattice_type, false, simplex_method);
  x_data[tdim].push_back(pt);
  x_shape[tdim].push_back(shape);

  const std::size_t num_dofs = shape[0];
  impl::mdspan_t<T, 4> _M = impl::emplace_back(M_data[tdim], M_shape[tdim],
                                               {num_dofs, 1, num_dofs, 1});
  for (std::size_t i = 0; i < _M.extent(0); ++i)
    _M[i, 0, i, 0] = 1.0;

  return FiniteElement(
      element::family::P, celltype, polyset::type::standard, degree, {},
      impl::mdspan_t<const T, 2>(math::eye<T>(ndofs).data(), ndofs, ndofs),
      impl::to_mdspan(x_data, x_shape), impl::to_mdspan(M_data, M_shape), 0,
      maps::type::identity, sobolev::space::L2, true, degree, degree, variant,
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
    throw std::invalid_argument(
        "This variant is not yet supported on prisms and pyramids.");
  }

  const std::size_t tdim = cell::topological_dimension(celltype);
  const std::size_t ndofs
      = polyset::dim(celltype, polyset::type::macroedge, degree);
  const std::vector<std::vector<std::vector<int>>> topology
      = cell::topology(celltype);

  std::array<std::vector<std::vector<T>>, 4> x_data, M_data;
  std::array<std::vector<std::array<std::size_t, 2>>, 4> x_shape;
  std::array<std::vector<std::array<std::size_t, 4>>, 4> M_shape;
  for (std::size_t i = 0; i < tdim; ++i)
  {
    std::size_t num_ent = cell::num_sub_entities(celltype, i);
    x_data[i].resize(num_ent);
    x_shape[i].assign(num_ent, {0, tdim});
    M_data[i].resize(num_ent);
    M_shape[i].assign(num_ent, {0, 1, 0, 1});
  }

  const int lattice_degree
      = celltype == cell::type::triangle
            ? 2 * degree + 3
            : (celltype == cell::type::tetrahedron ? 2 * degree + 4
                                                   : 2 * degree + 2);

  // Create points in interior
  const auto [pt, shape] = lattice::create<T>(
      celltype, lattice_degree, lattice_type, false, simplex_method);
  x_data[tdim].push_back(pt);
  x_shape[tdim].push_back(shape);

  const std::size_t num_dofs = shape[0];
  impl::mdspan_t<T, 4> _M = impl::emplace_back(M_data[tdim], M_shape[tdim],
                                               {num_dofs, 1, num_dofs, 1});
  for (std::size_t i = 0; i < _M.extent(0); ++i)
    _M[i, 0, i, 0] = 1.0;

  return FiniteElement(
      element::family::iso, celltype, polyset::type::macroedge, degree, {},
      impl::mdspan_t<const T, 2>(math::eye<T>(ndofs).data(), ndofs, ndofs),
      impl::to_mdspan(x_data, x_shape), impl::to_mdspan(M_data, M_shape), 0,
      maps::type::identity, sobolev::space::L2, true, degree, degree, variant,
      element::dpc_variant::unset);
}
//----------------------------------------------------------------------------
template <std::floating_point T>
FiniteElement<T> create_legendre(cell::type celltype, int degree,
                                 bool discontinuous,
                                 std::vector<int> dof_ordering)
{
  if (!discontinuous)
    throw std::invalid_argument("Legendre variant must be discontinuous");

  const std::size_t tdim = cell::topological_dimension(celltype);
  const std::size_t ndofs
      = polyset::dim(celltype, polyset::type::standard, degree);
  const std::vector<std::vector<std::vector<int>>> topology
      = cell::topology(celltype);

  std::array<std::vector<std::vector<T>>, 4> x_data, M_data;
  std::array<std::vector<std::array<std::size_t, 2>>, 4> x_shape;
  std::array<std::vector<std::array<std::size_t, 4>>, 4> M_shape;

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
      impl::emplace_back(x_data[d], x_shape[d], {0, tdim});
      impl::emplace_back(M_data[d], M_shape[d], {0, 1, 0, 1});
    }
  }

  x_data[tdim].emplace_back(pts.data_handle(), pts.data_handle() + pts.size());
  x_shape[tdim].push_back({pts.extent(0), pts.extent(1)});
  impl::mdspan_t<T, 4> _M = impl::emplace_back(M_data[tdim], M_shape[tdim],
                                               {ndofs, 1, pts.extent(0), 1});
  for (std::size_t i = 0; i < ndofs; ++i)
    for (std::size_t j = 0; j < pts.extent(0); ++j)
      _M[i, 0, j, 0] = phi[i, j] * wts[j];

  sobolev::space space
      = discontinuous ? sobolev::space::L2 : sobolev::space::H1;
  return FiniteElement<T>(
      element::family::P, celltype, polyset::type::standard, degree, {},
      impl::mdspan_t<T, 2>(math::eye<T>(ndofs).data(), ndofs, ndofs),
      impl::to_mdspan(x_data, x_shape), impl::to_mdspan(M_data, M_shape), 0,
      maps::type::identity, space, discontinuous, degree, degree,
      element::lagrange_variant::legendre, element::dpc_variant::unset,
      std::move(dof_ordering));
}
//-----------------------------------------------------------------------------
std::map<cell::type, std::vector<std::vector<std::size_t>>>
lattice_permutations(cell::type celltype, int degree, bool discontinuous)
{
  std::map<cell::type, std::vector<std::vector<std::size_t>>> perms;
  if (discontinuous)
    return perms;

  const auto types = cell::subentity_types(celltype);
  for (std::size_t d = 1; d + 1 < types.size(); ++d)
  {
    for (cell::type entity : types[d])
    {
      auto [it, inserted] = perms.try_emplace(entity);
      if (inserted)
        it->second = lattice::interior_permutations(entity, degree);
    }
  }
  return perms;
}
//-----------------------------------------------------------------------------
/// @return Interpolation points and matrices (buffers and shapes, as
/// returned by element::make_discontinuous)
template <std::floating_point T>
std::tuple<std::array<std::vector<std::vector<T>>, 4>,
           std::array<std::vector<std::array<std::size_t, 2>>, 4>,
           std::array<std::vector<std::vector<T>>, 4>,
           std::array<std::vector<std::array<std::size_t, 4>>, 4>>
bernstein_interpolation_data(cell::type celltype, int degree)
{
  assert(degree > 0);
  if (celltype != cell::type::interval and celltype != cell::type::triangle
      and celltype != cell::type::tetrahedron)
  {
    throw std::invalid_argument(
        "Bernstein elements are currently only supported on simplices.");
  }

  const std::size_t tdim = cell::topological_dimension(celltype);
  const std::vector<std::vector<std::vector<int>>> topology
      = cell::topology(celltype);

  std::array<std::vector<std::vector<T>>, 4> x_data, M_data;
  std::array<std::vector<std::array<std::size_t, 2>>, 4> x_shape;
  std::array<std::vector<std::array<std::size_t, 4>>, 4> M_shape;

  constexpr std::array<cell::type, 4> ct
      = {cell::type::point, cell::type::interval, cell::type::triangle,
         cell::type::tetrahedron};

  for (std::size_t v = 0; v < topology[0].size(); ++v)
  {
    const auto [entity, shape] = cell::sub_entity_geometry<T>(celltype, 0, v);
    x_data[0].push_back(entity);
    x_shape[0].push_back(shape);
    M_shape[0].push_back({1, 1, 1, 1});
    M_data[0].emplace_back(1, 1);
  }

  for (std::size_t d = 1; d <= tdim; ++d)
  {
    const std::vector<std::size_t> indices
        = polynomials::impl::interior_bernstein_indices(ct[d], degree);
    const std::size_t nbub = indices.size();
    if (nbub == 0)
    {
      for (std::size_t e = 0; e < topology[d].size(); ++e)
      {
        impl::emplace_back(x_data[d], x_shape[d], {0, tdim});
        impl::emplace_back(M_data[d], M_shape[d], {0, 1, 0, 1});
      }
    }
    else
    {
      const quadrature::type rule
          = d == tdim ? quadrature::type::Default
                      : quadrature::get_symmetric_rule(ct[d], degree * 2);
      const auto [_pts, wts] = quadrature::make_quadrature<T>(
          rule, ct[d], polyset::type::standard, degree * 2);
      assert(!wts.empty());
      impl::mdspan_t<const T, 2> pts(_pts.data(), wts.size(),
                                     _pts.size() / wts.size());

      const auto [_phi, pshape] = polynomials::tabulate(
          polynomials::type::legendre, ct[d], degree, pts);
      impl::mdspan_t<const T, 2> phi(_phi.data(), pshape);
      const auto [_bern, bshape] = polynomials::tabulate(
          polynomials::type::bernstein, ct[d], degree, pts);
      impl::mdspan_t<const T, 2> bern(_bern.data(), bshape);

      const std::size_t nb = bern.extent(0);
      assert(phi.extent(0) == nb);
      const std::size_t npts = pts.extent(0);

      // mat = phi * (wts * bern)^T, computed via BLAS (math::dot) rather
      // than a triple loop.
      std::vector<T> mat_b(nb * nb);
      impl::mdspan_t<T, 2> mat(mat_b.data(), nb, nb);
      {
        std::vector<T> Bb(wts.size() * nb);
        impl::mdspan_t<T, 2> B(Bb.data(), wts.size(), nb);
        for (std::size_t k = 0; k < wts.size(); ++k)
          for (std::size_t j = 0; j < nb; ++j)
            B[k, j] = wts[k] * bern[j, k];
        math::dot(phi, B, mat);
      }

      const std::vector<T> minv_b = math::solve<T>(
          mat, impl::mdspan_t<const T, 2>(math::eye<T>(nb).data(), nb, nb));
      impl::mdspan_t<const T, 2> minv(minv_b.data(), nb, nb);

      // The interior "bubble" dof interpolation matrix for dimension d is
      // the same for every entity of that dimension (only the physical
      // point mapping x[d][e] differs), so compute it once here via
      // math::dot rather than once per entity with a per-point loop.
      std::vector<T> moment_b(nbub * npts);
      impl::mdspan_t<T, 2> moment(moment_b.data(), nbub, npts);
      {
        std::vector<T> minv_bubbles_b(nbub * nb);
        impl::mdspan_t<T, 2> minv_bubbles(minv_bubbles_b.data(), nbub, nb);
        for (std::size_t i = 0; i < nbub; ++i)
          for (std::size_t k = 0; k < nb; ++k)
            minv_bubbles[i, k] = minv[indices[i], k];

        math::dot(impl::mdspan_t<const T, 2>(minv_bubbles), phi, moment);
        for (std::size_t i = 0; i < nbub; ++i)
          for (std::size_t p = 0; p < npts; ++p)
            moment[i, p] *= wts[p];
      }

      for (std::size_t e = 0; e < topology[d].size(); ++e)
      {
        auto [_entity_x, shape] = cell::sub_entity_geometry<T>(celltype, d, e);
        impl::mdspan_t<T, 2> entity_x(_entity_x.data(), shape);
        std::span<const T> x0(entity_x.data_handle(), shape[1]);

        impl::mdspan_t<T, 2> _x = impl::emplace_back(x_data[d], x_shape[d],
                                                     {pts.extent(0), shape[1]});
        for (std::size_t i = 0; i < _x.extent(0); ++i)
          for (std::size_t j = 0; j < _x.extent(1); ++j)
            _x[i, j] = x0[j];
        for (std::size_t j = 0; j < pts.extent(0); ++j)
          for (std::size_t k0 = 0; k0 < pts.extent(1); ++k0)
            for (std::size_t k1 = 0; k1 < shape[1]; ++k1)
              _x[j, k1] += (entity_x[k0 + 1, k1] - x0[k1]) * pts[j, k0];

        impl::mdspan_t<T, 4> _M
            = impl::emplace_back(M_data[d], M_shape[d], {nbub, 1, npts, 1});
        for (std::size_t i = 0; i < nbub; ++i)
          for (std::size_t p = 0; p < npts; ++p)
            _M[i, 0, p, 0] = moment[i, p];
      }
    }
  }

  return {std::move(x_data), std::move(x_shape), std::move(M_data),
          std::move(M_shape)};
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
      throw std::invalid_argument(
          "Can only create order 0 Lagrange on a point");

    std::array<std::vector<std::vector<T>>, 4> x_data, M_data;
    std::array<std::vector<std::array<std::size_t, 2>>, 4> x_shape;
    std::array<std::vector<std::array<std::size_t, 4>>, 4> M_shape;
    impl::emplace_back(x_data[0], x_shape[0], {1, 0});
    M_shape[0].push_back({1, 1, 1, 1});
    M_data[0].emplace_back(1, 1);
    return FiniteElement<T>(
        family::P, cell::type::point, polyset::type::standard, 0, {},
        impl::mdspan_t<T, 2>(math::eye<T>(1).data(), 1, 1),
        impl::to_mdspan(x_data, x_shape), impl::to_mdspan(M_data, M_shape), 0,
        maps::type::identity, sobolev::space::H1, discontinuous, degree, degree,
        element::lagrange_variant::unset, element::dpc_variant::unset,
        dof_ordering);
  }

  if (variant == lagrange_variant::legendre)
    return create_legendre<T>(celltype, degree, discontinuous, dof_ordering);

  const std::size_t tdim = cell::topological_dimension(celltype);
  const auto create_from_interpolation_data
      = [celltype, degree, discontinuous, &variant, &dof_ordering,
         tdim](impl::mdspan_t<const T, 2> wcoeffs, const auto& x_data,
               const auto& x_shape, const auto& M_data, const auto& M_shape)
  {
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
          = make_discontinuous(xview, Mview, tdim, 1);
      xview = impl::to_mdspan(xbuffer, xshape);
      Mview = impl::to_mdspan(Mbuffer, Mshape);
    }

    const sobolev::space space
        = discontinuous ? sobolev::space::L2 : sobolev::space::H1;

    return FiniteElement<T>(
        family::P, celltype, polyset::type::standard, degree, {}, wcoeffs,
        xview, Mview, 0, maps::type::identity, space, discontinuous, degree,
        degree, variant, dpc_variant::unset, dof_ordering,
        lattice_permutations(celltype, degree, discontinuous));
  };

  if (variant == lagrange_variant::bernstein)
  {
    if (degree == 0)
      variant = lagrange_variant::unset;
    else
    {
      // The barycentric exponents of the interior moments follow the
      // ordering of the interior simplex lattice.
      const auto [x_data, x_shape, M_data, M_shape]
          = bernstein_interpolation_data<T>(celltype, degree);
      const std::size_t ndofs
          = polyset::dim(celltype, polyset::type::standard, degree);
      const std::vector<T> coeffs = math::eye<T>(ndofs);
      return create_from_interpolation_data(
          impl::mdspan_t<const T, 2>(coeffs.data(), ndofs, ndofs), x_data,
          x_shape, M_data, M_shape);
    }
  }

  if (variant == lagrange_variant::unset)
  {
    if (degree < 3)
      variant = element::lagrange_variant::gll_warped;
    else
    {
      throw std::invalid_argument(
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
      throw std::invalid_argument(
          "This variant of Lagrange is only supported for "
          "discontinuous elements");
    }
    return create_d_lagrange<T>(celltype, degree, variant, lattice_type,
                                simplex_method, dof_ordering);
  }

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
        B[k, j] = wts[k] * pset_table[0, j, k];

    math::dot(poly_table, B, wcoeffs);
  }

  std::array<std::vector<std::vector<T>>, 4> x_data, M_data;
  std::array<std::vector<std::array<std::size_t, 2>>, 4> x_shape;
  std::array<std::vector<std::array<std::size_t, 4>>, 4> M_shape;
  if (degree == 0)
  {
    if (!discontinuous)
    {
      throw std::invalid_argument(
          "Cannot create a continuous order 0 Lagrange basis function");
    }

    for (std::size_t i = 0; i < tdim; ++i)
    {
      std::size_t num_entities = cell::num_sub_entities(celltype, i);
      x_data[i].resize(num_entities);
      x_shape[i].assign(num_entities, {0, tdim});
      M_data[i].resize(num_entities);
      M_shape[i].assign(num_entities, {0, 1, 0, 1});
    }

    const auto [pt, shape]
        = lattice::create<T>(celltype, 0, lattice_type, true, simplex_method);
    x_data[tdim].push_back(pt);
    x_shape[tdim].push_back({shape[0], shape[1]});
    impl::mdspan_t<T, 4> _M = impl::emplace_back(M_data[tdim], M_shape[tdim],
                                                 {shape[0], 1, shape[0], 1});
    for (std::size_t i = 0; i < shape[0]; ++i)
      _M[i, 0, i, 0] = 1;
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
          x_data[dim].push_back(entity_x);
          x_shape[dim].push_back({entity_x_shape[0], entity_x_shape[1]});
          impl::mdspan_t<T, 4> _M = impl::emplace_back(
              M_data[dim], M_shape[dim],
              {entity_x_shape[0], 1, entity_x_shape[0], 1});
          for (std::size_t i = 0; i < entity_x_shape[0]; ++i)
            _M[i, 0, i, 0] = 1;
        }
        else if (dim == tdim)
        {
          const auto [pt, shape] = lattice::create<T>(
              celltype, degree, lattice_type, false, simplex_method);
          x_data[dim].push_back(pt);
          x_shape[dim].push_back({shape[0], shape[1]});
          impl::mdspan_t<T, 4> _M = impl::emplace_back(
              M_data[dim], M_shape[dim], {shape[0], 1, shape[0], 1});
          for (std::size_t i = 0; i < shape[0]; ++i)
            _M[i, 0, i, 0] = 1;
        }
        else
        {
          cell::type ct = cell::sub_entity_type(celltype, dim, e);
          const auto [pt, shape] = lattice::create<T>(ct, degree, lattice_type,
                                                      false, simplex_method);
          impl::mdspan_t<const T, 2> lattice(pt.data(), shape);
          std::span<const T> x0(entity_x.data(), entity_x_shape[1]);
          impl::mdspan_t<const T, 2> entity_x_view(entity_x.data(),
                                                   entity_x_shape);

          impl::mdspan_t<T, 2> _x = impl::emplace_back(
              x_data[dim], x_shape[dim], {shape[0], entity_x_shape[1]});
          for (std::size_t i = 0; i < shape[0]; ++i)
            for (std::size_t j = 0; j < entity_x_shape[1]; ++j)
              _x[i, j] = x0[j];

          for (std::size_t j = 0; j < shape[0]; ++j)
            for (std::size_t k = 0; k < shape[1]; ++k)
              for (std::size_t q = 0; q < tdim; ++q)
                _x[j, q] += (entity_x_view[k + 1, q] - x0[q]) * lattice[j, k];

          impl::mdspan_t<T, 4> _M = impl::emplace_back(
              M_data[dim], M_shape[dim], {shape[0], 1, shape[0], 1});
          for (std::size_t i = 0; i < shape[0]; ++i)
            _M[i, 0, i, 0] = 1;
        }
      }
    }
  }

  return create_from_interpolation_data(wcoeffs, x_data, x_shape, M_data,
                                        M_shape);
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
    throw std::invalid_argument(
        "Can currently only create iso elements on "
        "intervals, triangles, tetrahedra, quadrilaterals, and hexahedra");
  }

  if (variant == lagrange_variant::unset)
  {
    if (degree < 3)
      variant = element::lagrange_variant::gll_warped;
    else
    {
      throw std::invalid_argument(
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
      throw std::invalid_argument(
          "This variant of Lagrange is only supported for "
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

  std::array<std::vector<std::vector<T>>, 4> x_data, M_data;
  std::array<std::vector<std::array<std::size_t, 2>>, 4> x_shape;
  std::array<std::vector<std::array<std::size_t, 4>>, 4> M_shape;
  if (degree == 0)
  {
    if (!discontinuous)
    {
      throw std::invalid_argument(
          "Cannot create a continuous order 0 Lagrange basis function");
    }

    for (std::size_t i = 0; i < tdim; ++i)
    {
      std::size_t num_entities = cell::num_sub_entities(celltype, i);
      x_data[i].resize(num_entities);
      x_shape[i].assign(num_entities, {0, tdim});
      M_data[i].resize(num_entities);
      M_shape[i].assign(num_entities, {0, 1, 0, 1});
    }

    const auto [pt, shape]
        = lattice::create<T>(celltype, 0, lattice_type, true, simplex_method);
    x_data[tdim].push_back(pt);
    x_shape[tdim].push_back({shape[0], shape[1]});
    impl::mdspan_t<T, 4> _M = impl::emplace_back(M_data[tdim], M_shape[tdim],
                                                 {shape[0], 1, shape[0], 1});
    for (std::size_t i = 0; i < shape[0]; ++i)
      _M[i, 0, i, 0] = 1;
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
          x_data[dim].push_back(entity_x);
          x_shape[dim].push_back(entity_x_shape);
          impl::mdspan_t<T, 4> _M = impl::emplace_back(
              M_data[dim], M_shape[dim],
              {entity_x_shape[0], 1, entity_x_shape[0], 1});
          for (std::size_t i = 0; i < entity_x_shape[0]; ++i)
            _M[i, 0, i, 0] = 1;
        }
        else if (dim == tdim)
        {
          const auto [pt, shape] = lattice::create<T>(
              celltype, 2 * degree, lattice_type, false, simplex_method);
          x_data[dim].push_back(pt);
          x_shape[dim].push_back(shape);
          impl::mdspan_t<T, 4> _M = impl::emplace_back(
              M_data[dim], M_shape[dim], {shape[0], 1, shape[0], 1});
          for (std::size_t i = 0; i < shape[0]; ++i)
            _M[i, 0, i, 0] = 1;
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

          impl::mdspan_t<T, 2> _x = impl::emplace_back(
              x_data[dim], x_shape[dim], {shape[0], entity_x_shape[1]});
          for (std::size_t i = 0; i < shape[0]; ++i)
            for (std::size_t j = 0; j < entity_x_shape[1]; ++j)
              _x[i, j] = x0[j];

          for (std::size_t j = 0; j < shape[0]; ++j)
            for (std::size_t k = 0; k < shape[1]; ++k)
              for (std::size_t q = 0; q < tdim; ++q)
                _x[j, q] += (entity_x_view[k + 1, q] - x0[q]) * lattice[j, k];

          impl::mdspan_t<T, 4> _M = impl::emplace_back(
              M_data[dim], M_shape[dim], {shape[0], 1, shape[0], 1});
          for (std::size_t i = 0; i < shape[0]; ++i)
            _M[i, 0, i, 0] = 1;
        }
      }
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
      variant, dpc_variant::unset, {},
      lattice_permutations(celltype, 2 * degree, discontinuous));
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
