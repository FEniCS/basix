// Copyright (c) 2020 Chris Richardson & Matthew Scroggs
// FEniCS Project
// SPDX-License-Identifier:    MIT

#include "e-nedelec.h"
#include "e-lagrange.h"
#include "e-raviart-thomas.h"
#include "element-families.h"
#include "maps.h"
#include "math.h"
#include "moments.h"
#include "polyset.h"
#include "quadrature.h"
#include "sobolev-spaces.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

using namespace basix;

namespace
{
//-----------------------------------------------------------------------------
/// @return Coefficients (row-major) and their shape
template <std::floating_point T>
std::pair<std::vector<T>, std::array<std::size_t, 2>>
create_nedelec_2d_space(int degree)
{
  // Number of order (degree) vector polynomials
  const std::size_t nv = degree * (degree + 1) / 2;

  // Number of order (degree-1) vector polynomials
  const std::size_t ns0 = (degree - 1) * degree / 2;

  // Number of additional polynomials in Nedelec set
  const std::size_t ns = degree;

  // Tabulate polynomial set at quadrature points
  const auto [_pts, wts] = quadrature::make_quadrature<T>(
      quadrature::type::Default, cell::type::triangle, polyset::type::standard,
      2 * degree);
  impl::mdspan_t<const T, 2> pts(_pts.data(), wts.size(),
                                 _pts.size() / wts.size());
  const auto [_phi, shape] = polyset::tabulate(
      cell::type::triangle, polyset::type::standard, degree, 0, pts);
  impl::mdspan_t<const T, 3> phi(_phi.data(), shape);

  const std::size_t psize = phi.extent(1);

  // Create coefficients for order (degree-1) vector polynomials
  std::vector<T> wcoeffs_b((nv * 2 + ns) * psize * 2);
  impl::mdspan_t<T, 2> wcoeffs(wcoeffs_b.data(), nv * 2 + ns, psize * 2);
  for (std::size_t i = 0; i < nv; ++i)
  {
    wcoeffs[i, i] = 1.0;
    wcoeffs[nv + i, psize + i] = 1.0;
  }

  // Create coefficients for the additional Nedelec polynomials, as a pair
  // of matrix-matrix products (via math::dot) rather than an explicit
  // triple loop.
  const std::size_t npts = wts.size();
  const std::size_t ncols = psize - nv;

  // B(k, jc) = phi(0, nv + jc, k)
  std::vector<T> Bb(npts * ncols);
  impl::mdspan_t<T, 2> B(Bb.data(), npts, ncols);
  for (std::size_t k = 0; k < npts; ++k)
    for (std::size_t jc = 0; jc < ncols; ++jc)
      B[k, jc] = phi[0, nv + jc, k];

  // A1(i, k) = wts[k] * pts(k, 1) * phi(0, ns0 + i, k)
  // A2(i, k) = wts[k] * pts(k, 0) * phi(0, ns0 + i, k)
  std::vector<T> A1b(ns * npts);
  std::vector<T> A2b(ns * npts);
  impl::mdspan_t<T, 2> A1(A1b.data(), ns, npts);
  impl::mdspan_t<T, 2> A2(A2b.data(), ns, npts);
  for (std::size_t i = 0; i < ns; ++i)
  {
    for (std::size_t k = 0; k < npts; ++k)
    {
      const T p = wts[k] * phi[0, ns0 + i, k];
      A1[i, k] = p * pts[k, 1];
      A2[i, k] = p * pts[k, 0];
    }
  }

  std::vector<T> R1b(ns * ncols), R2b(ns * ncols);
  impl::mdspan_t<T, 2> R1(R1b.data(), ns, ncols);
  impl::mdspan_t<T, 2> R2(R2b.data(), ns, ncols);
  math::dot(A1, B, R1);
  math::dot(A2, B, R2);

  for (std::size_t i = 0; i < ns; ++i)
  {
    for (std::size_t jc = 0; jc < ncols; ++jc)
    {
      wcoeffs[2 * nv + i, nv + jc] = R1[i, jc];
      wcoeffs[2 * nv + i, nv + jc + psize] = -R2[i, jc];
    }
  }

  math::orthogonalise<T>(wcoeffs, nv * 2);

  return {std::move(wcoeffs_b), {wcoeffs.extent(0), wcoeffs.extent(1)}};
}
//-----------------------------------------------------------------------------
/// @return Coefficients (row-major) and their shape
template <std::floating_point T>
std::pair<std::vector<T>, std::array<std::size_t, 2>>
create_nedelec_3d_space(int degree)
{
  // Reference tetrahedron
  const std::size_t tdim = 3;

  // Number of order (degree) vector polynomials
  const std::size_t nv = degree * (degree + 1) * (degree + 2) / 6;

  // Number of order (degree-1) vector polynomials
  const std::size_t ns0 = (degree - 1) * degree * (degree + 1) / 6;

  // Number of additional Nedelec polynomials that could be added
  const std::size_t ns = degree * (degree + 1) / 2;

  // Number of polynomials that would be included that are not
  // independent so are removed
  const std::size_t ns_remove = degree * (degree - 1) / 2;

  // Number of dofs in the space, ie size of polynomial set
  const std::size_t ndofs = 6 * degree + 4 * degree * (degree - 1)
                            + (degree - 2) * (degree - 1) * degree / 2;

  // Tabulate polynomial basis at quadrature points
  const auto [_pts, wts] = quadrature::make_quadrature<T>(
      quadrature::type::Default, cell::type::tetrahedron,
      polyset::type::standard, 2 * degree);
  impl::mdspan_t<const T, 2> pts(_pts.data(), wts.size(),
                                 _pts.size() / wts.size());
  const auto [_phi, shape] = polyset::tabulate(
      cell::type::tetrahedron, polyset::type::standard, degree, 0, pts);
  impl::mdspan_t<const T, 3> phi(_phi.data(), shape);
  const std::size_t psize = phi.extent(1);

  // Create coefficients for order (degree-1) polynomials
  std::vector<T> wcoeffs_b(ndofs * psize * tdim);
  impl::mdspan_t<T, 2> wcoeffs(wcoeffs_b.data(), ndofs, psize * tdim);
  for (std::size_t i = 0; i < tdim; ++i)
    for (std::size_t j = 0; j < nv; ++j)
      wcoeffs[i * nv + j, i * psize + j] = 1.0;

  // Create coefficients for additional Nedelec polynomials, as three
  // matrix-matrix products (via math::dot) rather than an explicit
  // quadruple loop; row/column targets and signs are unchanged.
  const std::size_t npts = wts.size();
  const std::size_t ncols = psize - nv;

  // B(k, jc) = phi(0, nv + jc, k)
  std::vector<T> Bb(npts * ncols);
  impl::mdspan_t<T, 2> B(Bb.data(), npts, ncols);
  for (std::size_t k = 0; k < npts; ++k)
    for (std::size_t jc = 0; jc < ncols; ++jc)
      B[k, jc] = phi[0, nv + jc, k];

  // A[dim](i, k) = wts[k] * pts(k, dim) * phi(0, ns0 + i, k)
  std::array<std::vector<T>, 3> Ab{std::vector<T>(ns * npts),
                                   std::vector<T>(ns * npts),
                                   std::vector<T>(ns * npts)};
  std::array<impl::mdspan_t<T, 2>, 3> A{
      impl::mdspan_t<T, 2>(Ab[0].data(), ns, npts),
      impl::mdspan_t<T, 2>(Ab[1].data(), ns, npts),
      impl::mdspan_t<T, 2>(Ab[2].data(), ns, npts)};
  for (std::size_t i = 0; i < ns; ++i)
  {
    for (std::size_t k = 0; k < npts; ++k)
    {
      const T p = wts[k] * phi[0, ns0 + i, k];
      A[0][i, k] = p * pts[k, 0];
      A[1][i, k] = p * pts[k, 1];
      A[2][i, k] = p * pts[k, 2];
    }
  }

  // W[dim] = A[dim] * B
  std::array<std::vector<T>, 3> Wb{std::vector<T>(ns * ncols),
                                   std::vector<T>(ns * ncols),
                                   std::vector<T>(ns * ncols)};
  std::array<impl::mdspan_t<T, 2>, 3> W{
      impl::mdspan_t<T, 2>(Wb[0].data(), ns, ncols),
      impl::mdspan_t<T, 2>(Wb[1].data(), ns, ncols),
      impl::mdspan_t<T, 2>(Wb[2].data(), ns, ncols)};
  for (int dim = 0; dim < 3; ++dim)
    math::dot(A[dim], B, W[dim]);

  for (std::size_t i = 0; i < ns; ++i)
  {
    for (std::size_t jc = 0; jc < ncols; ++jc)
    {
      const std::size_t j = nv + jc;
      const T w0 = W[0][i, jc];
      const T w1 = W[1][i, jc];
      const T w2 = W[2][i, jc];

      // dim = 2 (first original loop)
      if (i >= ns_remove)
        wcoeffs[tdim * nv + i - ns_remove, psize + j] = -w2;
      wcoeffs[tdim * nv + i + ns - ns_remove, j] = w2;

      // dim = 1 (second original loop)
      wcoeffs[tdim * nv + i + ns * 2 - ns_remove, j] = -w1;
      if (i >= ns_remove)
        wcoeffs[tdim * nv + i - ns_remove, psize * 2 + j] = w1;

      // dim = 0 (third original loop)
      wcoeffs[tdim * nv + i + ns - ns_remove, psize * 2 + j] = -w0;
      wcoeffs[tdim * nv + i + ns * 2 - ns_remove, psize + j] = w0;
    }
  }

  math::orthogonalise<T>(wcoeffs, nv * 3);

  return {std::move(wcoeffs_b), {wcoeffs.extent(0), wcoeffs.extent(1)}};
}
//-----------------------------------------------------------------------------
} // namespace

//-----------------------------------------------------------------------------
template <std::floating_point T>
FiniteElement<T> element::create_nedelec(cell::type celltype, int degree,
                                         lagrange_variant lvariant,
                                         bool discontinuous)
{
  if (degree < 1)
    throw std::invalid_argument("Degree must be at least 1");

  const std::size_t tdim = cell::topological_dimension(celltype);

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

  std::vector<T> wcoeffs;
  std::array<std::size_t, 2> wshape;
  switch (celltype)
  {
  case cell::type::triangle:
    std::tie(wcoeffs, wshape) = create_nedelec_2d_space<T>(degree);
    break;
  case cell::type::tetrahedron:
    std::tie(wcoeffs, wshape) = create_nedelec_3d_space<T>(degree);
    break;
  default:
    throw std::invalid_argument("Invalid celltype in Nedelec");
  }

  // Integral representation for the boundary (edge) dofs
  {
    FiniteElement edge_space = element::create_lagrange<T>(
        cell::type::interval, degree - 1, lvariant, true);
    auto [_x, xshape, _M, Mshape] = moments::make_tangent_integral_moments<T>(
        edge_space, celltype, polyset::type::standard, tdim, 2 * degree - 1);
    assert(_x.size() == _M.size());
    for (std::size_t i = 0; i < _x.size(); ++i)
    {
      x_data[1].push_back(std::move(_x[i]));
      x_shape[1].push_back({xshape[0], xshape[1]});
      M_data[1].push_back(std::move(_M[i]));
      M_shape[1].push_back({Mshape[0], Mshape[1], Mshape[2], Mshape[3]});
    }
  }

  // Face dofs
  if (degree > 1)
  {
    FiniteElement face_space = element::create_lagrange<T>(
        cell::type::triangle, degree - 2, lvariant, true);
    auto [_x, xshape, _M, Mshape] = moments::make_integral_moments<T>(
        face_space, celltype, polyset::type::standard, tdim, 2 * degree - 2);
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

  // Volume dofs
  if (tdim == 3)
  {
    if (degree > 2 and tdim == 3)
    {
      auto [_x, xshape, _M, Mshape] = moments::make_integral_moments<T>(
          element::create_lagrange<T>(cell::type::tetrahedron, degree - 3,
                                      lvariant, true),
          cell::type::tetrahedron, polyset::type::standard, 3, 2 * degree - 3);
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
    // std::tie(x, M) = element::make_discontinuous(x, M, tdim, tdim);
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
      impl::mdspan_t<T, 2>(wcoeffs.data(), wshape), xview, Mview, 0,
      maps::type::covariantPiola, space, discontinuous, degree - 1, degree,
      lvariant, element::dpc_variant::unset);
}
//-----------------------------------------------------------------------------
template <std::floating_point T>
FiniteElement<T> element::create_nedelec2(cell::type celltype, int degree,
                                          lagrange_variant lvariant,
                                          bool discontinuous)
{
  if (celltype != cell::type::triangle and celltype != cell::type::tetrahedron)
    throw std::invalid_argument("Invalid celltype in Nedelec");

  if (degree < 1)
    throw std::invalid_argument("Degree must be at least 1");

  std::array<std::vector<std::vector<T>>, 4> x_data, M_data;
  std::array<std::vector<std::array<std::size_t, 2>>, 4> x_shape;
  std::array<std::vector<std::array<std::size_t, 4>>, 4> M_shape;

  const std::size_t tdim = cell::topological_dimension(celltype);
  {
    const std::size_t num_ent = cell::num_sub_entities(celltype, 0);
    x_data[0].resize(num_ent);
    x_shape[0].assign(num_ent, {0, tdim});
    M_data[0].resize(num_ent);
    M_shape[0].assign(num_ent, {0, tdim, 0, 1});
  }

  // Integral representation for the edge dofs

  {
    FiniteElement edge_space = element::create_lagrange<T>(
        cell::type::interval, degree, lvariant, true);
    auto [_x, xshape, _M, Mshape] = moments::make_tangent_integral_moments<T>(
        edge_space, celltype, polyset::type::standard, tdim, 2 * degree);
    assert(_x.size() == _M.size());
    for (std::size_t i = 0; i < _x.size(); ++i)
    {
      x_data[1].push_back(std::move(_x[i]));
      x_shape[1].push_back({xshape[0], xshape[1]});
      M_data[1].push_back(std::move(_M[i]));
      M_shape[1].push_back({Mshape[0], Mshape[1], Mshape[2], Mshape[3]});
    }
  }

  if (degree > 1)
  {
    // Integral moments on faces
    FiniteElement face_space = element::create_rt<T>(
        cell::type::triangle, degree - 1, lvariant, true);
    auto [_x, xshape, _M, Mshape] = moments::make_dot_integral_moments<T>(
        face_space, celltype, polyset::type::standard, tdim, 2 * degree - 1);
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
    if (degree > 2)
    {
      auto [_x, xshape, _M, Mshape] = moments::make_dot_integral_moments<T>(
          element::create_rt<T>(cell::type::tetrahedron, degree - 2, lvariant,
                                true),
          celltype, polyset::type::standard, tdim, 2 * degree - 2);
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

  const std::size_t psize
      = polyset::dim(celltype, polyset::type::standard, degree);
  return FiniteElement<T>(
      element::family::N2E, celltype, polyset::type::standard, degree, {tdim},
      impl::mdspan_t<T, 2>(math::eye<T>(tdim * psize).data(), tdim * psize,
                           tdim * psize),
      xview, Mview, 0, maps::type::covariantPiola, sobolev::space::HCurl,
      discontinuous, degree, degree, lvariant, element::dpc_variant::unset);
}
//-----------------------------------------------------------------------------
/// @cond DOXYGEN_SHOULD_SKIP_THIS
template FiniteElement<float> element::create_nedelec(cell::type, int,
                                                      lagrange_variant, bool);
template FiniteElement<double> element::create_nedelec(cell::type, int,
                                                       lagrange_variant, bool);

template FiniteElement<float> element::create_nedelec2(cell::type, int,
                                                       lagrange_variant, bool);
template FiniteElement<double> element::create_nedelec2(cell::type, int,
                                                        lagrange_variant, bool);
/// @endcond
//-----------------------------------------------------------------------------
