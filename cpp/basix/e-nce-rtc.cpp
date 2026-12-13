// Copyright (c) 2020 Chris Richardson & Matthew Scroggs
// FEniCS Project
// SPDX-License-Identifier:    MIT

#include "e-nce-rtc.h"
#include "e-lagrange.h"
#include "element-families.h"
#include "maps.h"
#include "moments.h"
#include "polyset.h"
#include "quadrature.h"
#include "sobolev-spaces.h"
#include <array>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

using namespace basix;

//----------------------------------------------------------------------------
template <std::floating_point T>
FiniteElement<T> basix::element::create_rtc(cell::type celltype, int degree,
                                            element::lagrange_variant lvariant,
                                            bool discontinuous)
{
  if (celltype != cell::type::quadrilateral
      and celltype != cell::type::hexahedron)
  {
    throw std::invalid_argument("Unsupported cell type");
  }

  if (degree < 1)
    throw std::invalid_argument("Degree must be at least 1");

  const std::size_t tdim = cell::topological_dimension(celltype);

  const cell::type facettype
      = (tdim == 2) ? cell::type::interval : cell::type::quadrilateral;

  // The number of order (degree) polynomials.
  //
  // Only a size is needed, so use polyset::dim directly rather than
  // tabulating the whole polynomial set just to read off its extent.
  const std::size_t psize
      = polyset::dim(celltype, polyset::type::standard, degree);

  const int facet_count = tdim == 2 ? 4 : 6;
  const int facet_dofs
      = polyset::dim(facettype, polyset::type::standard, degree - 1);
  const int internal_dofs = tdim == 2 ? 2 * degree * (degree - 1)
                                      : 3 * degree * degree * (degree - 1);
  const std::size_t ndofs = facet_count * facet_dofs + internal_dofs;

  // Create coefficients for order (degree-1) vector polynomials
  std::vector<T> wcoeffs_b(ndofs * psize * tdim);
  impl::mdspan_t<T, 2> wcoeffs(wcoeffs_b.data(), ndofs, psize * tdim);
  const int nv
      = polyset::dim(cell::type::interval, polyset::type::standard, degree);
  const int ns
      = polyset::dim(cell::type::interval, polyset::type::standard, degree - 1);
  int dof = 0;
  if (tdim == 2)
  {
    for (int i = 0; i < ns; ++i)
    {
      for (int j = 0; j < nv; ++j)
      {
        wcoeffs[dof++, j * nv + i] = 1;
        wcoeffs[dof++, psize + i * nv + j] = 1;
      }
    }
  }
  else
  {
    for (int i = 0; i < ns; ++i)
    {
      for (int j = 0; j < ns; ++j)
      {
        for (int k = 0; k < nv; ++k)
        {
          wcoeffs[dof++, k * nv * nv + j * nv + i] = 1;
          wcoeffs[dof++, psize + i * nv * nv + k * nv + j] = 1;
          wcoeffs[dof++, psize * 2 + j * nv * nv + i * nv + k] = 1;
        }
      }
    }
  }

  assert((std::size_t)dof == ndofs);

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
    FiniteElement<T> moment_space
        = element::create_lagrange<T>(facettype, degree - 1, lvariant, true);
    auto [_x, xshape, _M, Mshape] = moments::make_normal_integral_moments<T>(
        moment_space, celltype, polyset::type::standard, tdim, 2 * degree - 1);
    assert(_x.size() == _M.size());
    for (std::size_t i = 0; i < _x.size(); ++i)
    {
      x_data[tdim - 1].push_back(std::move(_x[i]));
      x_shape[tdim - 1].push_back({xshape[0], xshape[1]});
      M_data[tdim - 1].push_back(std::move(_M[i]));
      M_shape[tdim - 1].push_back({Mshape[0], Mshape[1], Mshape[2], Mshape[3]});
    }
  }

  // Add integral moments on interior
  if (degree > 1)
  {
    auto [_x, xshape, _M, Mshape] = moments::make_dot_integral_moments<T>(
        element::create_nce<T>(celltype, degree - 1, lvariant, true), celltype,
        polyset::type::standard, tdim, 2 * degree - 1);
    assert(_x.size() == _M.size());
    for (std::size_t i = 0; i < _x.size(); ++i)
    {
      x_data[tdim].push_back(std::move(_x[i]));
      x_shape[tdim].push_back({xshape[0], xshape[1]});
      M_data[tdim].push_back(std::move(_M[i]));
      M_shape[tdim].push_back({Mshape[0], Mshape[1], Mshape[2], Mshape[3]});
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
      element::family::RT, celltype, polyset::type::standard, degree, {tdim},
      wcoeffs, xview, Mview, 0, maps::type::contravariantPiola, space,
      discontinuous, degree - 1, degree, lvariant, element::dpc_variant::unset);
}
//-----------------------------------------------------------------------------
template <std::floating_point T>
FiniteElement<T> basix::element::create_nce(cell::type celltype, int degree,
                                            element::lagrange_variant lvariant,
                                            bool discontinuous)
{
  if (celltype != cell::type::quadrilateral
      and celltype != cell::type::hexahedron)
  {
    throw std::invalid_argument("Unsupported cell type");
  }

  if (degree < 1)
    throw std::invalid_argument("Degree must be at least 1");

  const std::size_t tdim = cell::topological_dimension(celltype);

  // The number of order (degree) polynomials.
  //
  // Only a size is needed, so use polyset::dim directly rather than
  // tabulating the whole polynomial set just to read off its extent.
  const int psize = polyset::dim(celltype, polyset::type::standard, degree);

  const int edge_count = tdim == 2 ? 4 : 12;
  const int edge_dofs
      = polyset::dim(cell::type::interval, polyset::type::standard, degree - 1);
  const int face_count = tdim == 2 ? 1 : 6;
  const int face_dofs = 2 * degree * (degree - 1);
  const int volume_count = tdim == 2 ? 0 : 1;
  const int volume_dofs = 3 * degree * (degree - 1) * (degree - 1);
  const std::size_t ndofs = edge_count * edge_dofs + face_count * face_dofs
                            + volume_count * volume_dofs;

  // Create coefficients for order (degree-1) vector polynomials
  std::vector<T> wcoeffs_b(ndofs * psize * tdim);
  impl::mdspan_t<T, 2> wcoeffs(wcoeffs_b.data(), ndofs, psize * tdim);

  const int nv
      = polyset::dim(cell::type::interval, polyset::type::standard, degree);
  const int ns
      = polyset::dim(cell::type::interval, polyset::type::standard, degree - 1);

  int dof = 0;
  if (tdim == 2)
  {
    for (int i = 0; i < ns; ++i)
    {
      for (int j = 0; j < nv; ++j)
      {
        wcoeffs[dof++, i * nv + j] = 1;
        wcoeffs[dof++, psize + j * nv + i] = 1;
      }
    }
  }
  else
  {
    for (int i = 0; i < ns; ++i)
    {
      for (int j = 0; j < nv; ++j)
      {
        for (int k = 0; k < nv; ++k)
        {
          wcoeffs[dof++, i * nv * nv + j * nv + k] = 1;
          wcoeffs[dof++, psize + k * nv * nv + i * nv + j] = 1;
          wcoeffs[dof++, psize * 2 + j * nv * nv + k * nv + i] = 1;
        }
      }
    }
  }

  assert((std::size_t)dof == ndofs);

  std::array<std::vector<std::vector<T>>, 4> x_data, M_data;
  std::array<std::vector<std::array<std::size_t, 2>>, 4> x_shape;
  std::array<std::vector<std::array<std::size_t, 4>>, 4> M_shape;

  const std::size_t num_vertices = cell::num_sub_entities(celltype, 0);
  x_data[0].resize(num_vertices);
  x_shape[0].assign(num_vertices, {0, tdim});
  M_data[0].resize(num_vertices);
  M_shape[0].assign(num_vertices, {0, tdim, 0, 1});

  {
    FiniteElement<T> edge_moment_space = element::create_lagrange<T>(
        cell::type::interval, degree - 1, lvariant, true);
    auto [_x, xshape, _M, Mshape] = moments::make_tangent_integral_moments<T>(
        edge_moment_space, celltype, polyset::type::standard, tdim,
        2 * degree - 1);
    assert(_x.size() == _M.size());
    for (std::size_t i = 0; i < _x.size(); ++i)
    {
      x_data[1].push_back(std::move(_x[i]));
      x_shape[1].push_back({xshape[0], xshape[1]});
      M_data[1].push_back(std::move(_M[i]));
      M_shape[1].push_back({Mshape[0], Mshape[1], Mshape[2], Mshape[3]});
    }
  }

  // Add integral moments on interior
  if (degree > 1)
  {
    // Face integral moment
    FiniteElement<T> moment_space = element::create_rtc<T>(
        cell::type::quadrilateral, degree - 1, lvariant, true);
    auto [_x, xshape, _M, Mshape] = moments::make_dot_integral_moments<T>(
        moment_space, celltype, polyset::type::standard, tdim, 2 * degree - 1);
    assert(_x.size() == _M.size());
    for (std::size_t i = 0; i < _x.size(); ++i)
    {
      x_data[2].push_back(std::move(_x[i]));
      x_shape[2].push_back({xshape[0], xshape[1]});
      M_data[2].push_back(std::move(_M[i]));
      M_shape[2].push_back({Mshape[0], Mshape[1], Mshape[2], Mshape[3]});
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
    if (degree > 1)
    {
      FiniteElement<T> moment_space = element::create_rtc<T>(
          cell::type::hexahedron, degree - 1, lvariant, true);
      auto [_x, xshape, _M, Mshape] = moments::make_dot_integral_moments<T>(
          moment_space, celltype, polyset::type::standard, tdim,
          2 * degree - 1);
      assert(_x.size() == _M.size());
      for (std::size_t i = 0; i < _x.size(); ++i)
      {
        x_data[3].push_back(std::move(_x[i]));
        x_shape[3].push_back({xshape[0], xshape[1]});
        M_data[3].push_back(std::move(_M[i]));
        M_shape[3].push_back({Mshape[0], Mshape[1], Mshape[2], Mshape[3]});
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
      element::family::N1E, celltype, polyset::type::standard, degree, {tdim},
      wcoeffs, xview, Mview, 0, maps::type::covariantPiola, space,
      discontinuous, degree - 1, degree, lvariant, element::dpc_variant::unset);
}
//-----------------------------------------------------------------------------
/// @cond DOXYGEN_SHOULD_SKIP_THIS
template FiniteElement<float>
basix::element::create_rtc(cell::type, int, element::lagrange_variant, bool);
template FiniteElement<double>
basix::element::create_rtc(cell::type, int, element::lagrange_variant, bool);

template FiniteElement<float>
basix::element::create_nce(cell::type, int, element::lagrange_variant, bool);
template FiniteElement<double>
basix::element::create_nce(cell::type, int, element::lagrange_variant, bool);
/// @endcond
//-----------------------------------------------------------------------------
