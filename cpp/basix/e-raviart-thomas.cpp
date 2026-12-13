// Copyright (c) 2020 Chris Richardson & Matthew Scroggs
// FEniCS Project
// SPDX-License-Identifier:    MIT

#include "e-raviart-thomas.h"
#include "e-lagrange.h"
#include "element-families.h"
#include "maps.h"
#include "math.h"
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
FiniteElement<T> basix::element::create_rt(cell::type celltype, int degree,
                                           element::lagrange_variant lvariant,
                                           bool discontinuous)
{
  if (celltype != cell::type::triangle and celltype != cell::type::tetrahedron)
    throw std::invalid_argument("Unsupported cell type");

  if (degree < 1)
    throw std::invalid_argument("Degree must be at least 1");

  const std::size_t tdim = cell::topological_dimension(celltype);
  const cell::type facettype
      = (tdim == 2) ? cell::type::interval : cell::type::triangle;

  // The number of order (degree-1) scalar polynomials
  const std::size_t nv
      = polyset::dim(celltype, polyset::type::standard, degree - 1);

  // The number of order (degree-2) scalar polynomials
  const std::size_t ns0
      = polyset::dim(celltype, polyset::type::standard, degree - 2);

  // The number of additional polynomials in the polynomial basis for
  // Raviart-Thomas
  const std::size_t ns
      = polyset::dim(facettype, polyset::type::standard, degree - 1);

  // Evaluate the expansion polynomials at the quadrature points
  const auto [_pts, wts] = quadrature::make_quadrature<T>(
      quadrature::type::Default, celltype, polyset::type::standard, 2 * degree);
  impl::mdspan_t<const T, 2> pts(_pts.data(), wts.size(),
                                 _pts.size() / wts.size());
  const auto [_phi, shape]
      = polyset::tabulate(celltype, polyset::type::standard, degree, 0, pts);
  impl::mdspan_t<const T, 3> phi(_phi.data(), shape);

  // The number of order (degree) polynomials
  const std::size_t psize = phi.extent(1);

  // Create coefficients for order (degree-1) vector polynomials
  std::vector<T> Bb((nv * tdim + ns) * psize * tdim);
  impl::mdspan_t<T, 2> B(Bb.data(), nv * tdim + ns, psize * tdim);
  for (std::size_t i = 0; i < tdim; ++i)
    for (std::size_t j = 0; j < nv; ++j)
      B[nv * i + j, psize * i + j] = 1.0;

  // Create coefficients for additional polynomials in Raviart-Thomas
  // polynomial basis, as tdim matrix-matrix products (via math::dot)
  // rather than an explicit quadruple loop.
  const std::size_t npts = wts.size();
  const std::size_t ncols = psize - nv;

  // Phi_cols(k1, kc) = phi(0, nv + kc, k1)
  std::vector<T> Phi_cols_b(npts * ncols);
  impl::mdspan_t<T, 2> Phi_cols(Phi_cols_b.data(), npts, ncols);
  for (std::size_t k1 = 0; k1 < npts; ++k1)
    for (std::size_t kc = 0; kc < ncols; ++kc)
      Phi_cols[k1, kc] = phi[0, nv + kc, k1];

  for (std::size_t j = 0; j < tdim; ++j)
  {
    // A(i, k1) = wts[k1] * pts(k1, j) * phi(0, ns0 + i, k1)
    std::vector<T> Ab(ns * npts);
    impl::mdspan_t<T, 2> A(Ab.data(), ns, npts);
    for (std::size_t i = 0; i < ns; ++i)
      for (std::size_t k1 = 0; k1 < npts; ++k1)
        A[i, k1] = wts[k1] * pts[k1, j] * phi[0, ns0 + i, k1];

    std::vector<T> Wb(ns * ncols);
    impl::mdspan_t<T, 2> W(Wb.data(), ns, ncols);
    math::dot(A, Phi_cols, W);

    for (std::size_t i = 0; i < ns; ++i)
      for (std::size_t kc = 0; kc < ncols; ++kc)
        B[nv * tdim + i, nv + kc + psize * j] = W[i, kc];
  }

  math::orthogonalise<T>(B, nv * tdim);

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

  // Add integral moments on facets
  {
    const FiniteElement facet_moment_space
        = element::create_lagrange<T>(facettype, degree - 1, lvariant, true);
    auto [_x, xshape, _M, Mshape] = moments::make_normal_integral_moments<T>(
        facet_moment_space, celltype, polyset::type::standard, tdim,
        2 * degree - 1);
    assert(_x.size() == _M.size());
    for (std::size_t i = 0; i < _x.size(); ++i)
    {
      x_data[tdim - 1].push_back(std::move(_x[i]));
      x_shape[tdim - 1].push_back(xshape);
      M_data[tdim - 1].push_back(std::move(_M[i]));
      M_shape[tdim - 1].push_back(Mshape);
    }
  }

  // Add integral moments on interior
  if (degree > 1)
  {
    // Interior integral moment
    auto [_x, xshape, _M, Mshape] = moments::make_integral_moments<T>(
        element::create_lagrange<T>(celltype, degree - 2, lvariant, true),
        celltype, polyset::type::standard, tdim, 2 * degree - 2);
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
      element::family::RT, celltype, polyset::type::standard, degree, {tdim}, B,
      xview, Mview, 0, maps::type::contravariantPiola, space, discontinuous,
      degree - 1, degree, lvariant, element::dpc_variant::unset);
}
//-----------------------------------------------------------------------------
/// @cond DOXYGEN_SHOULD_SKIP_THIS
template FiniteElement<float>
element::create_rt(cell::type, int, element::lagrange_variant, bool);
template FiniteElement<double>
element::create_rt(cell::type, int, element::lagrange_variant, bool);
/// @endcond
//-----------------------------------------------------------------------------
