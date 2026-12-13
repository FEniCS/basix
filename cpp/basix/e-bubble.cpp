// Copyright (c) 2020 Chris Richardson & Matthew Scroggs
// FEniCS Project
// SPDX-License-Identifier:    MIT

#include "e-bubble.h"
#include "element-families.h"
#include "lattice.h"
#include "maps.h"
#include "polyset.h"
#include "quadrature.h"
#include "sobolev-spaces.h"
#include <array>
#include <concepts>
#include <cstddef>
#include <stdexcept>
#include <vector>

using namespace basix;

//----------------------------------------------------------------------------
template <std::floating_point T>
FiniteElement<T> basix::element::create_bubble(cell::type celltype, int degree,
                                               bool discontinuous)
{
  if (discontinuous)
    throw std::invalid_argument(
        "Cannot create a discontinuous bubble element.");

  switch (celltype)
  {
  case cell::type::interval:
    if (degree < 2)
    {
      throw std::invalid_argument(
          "Bubble element on an interval must have degree at least 2");
    }
    break;
  case cell::type::triangle:
    if (degree < 3)
    {
      throw std::invalid_argument(
          "Bubble element on a triangle must have degree at least 3");
    }
    break;
  case cell::type::tetrahedron:
    if (degree < 4)
    {
      throw std::invalid_argument(
          "Bubble element on a tetrahedron must have degree at least 4");
    }
    break;
  case cell::type::quadrilateral:
    if (degree < 2)
    {
      throw std::invalid_argument("Bubble element on a quadrilateral interval "
                                  "must have degree at least 2");
    }
    break;
  case cell::type::hexahedron:
    if (degree < 2)
    {
      throw std::invalid_argument(
          "Bubble element on a hexahedron must have degree at least 2");
    }
    break;
  default:
    throw std::invalid_argument("Unsupported cell type");
  }

  const std::size_t tdim = cell::topological_dimension(celltype);

  std::array<std::vector<std::vector<T>>, 4> x_data, M_data;
  std::array<std::vector<std::array<std::size_t, 2>>, 4> x_shape;
  std::array<std::vector<std::array<std::size_t, 4>>, 4> M_shape;
  for (std::size_t i = 0; i < tdim; ++i)
  {
    const std::size_t num_ent = cell::num_sub_entities(celltype, i);
    x_data[i].resize(num_ent);
    x_shape[i].assign(num_ent, {0, tdim});
    M_data[i].resize(num_ent);
    M_shape[i].assign(num_ent, {0, 1, 0, 1});
  }

  // Evaluate the expansion polynomials at the quadrature points
  const auto [_pts, wts] = quadrature::make_quadrature<T>(
      quadrature::type::Default, celltype, polyset::type::standard, 2 * degree);
  impl::mdspan_t<const T, 2> pts(_pts.data(), wts.size(),
                                 _pts.size() / wts.size());
  const auto [_phi, phi_shape]
      = polyset::tabulate(celltype, polyset::type::standard, degree, 0, pts);
  impl::mdspan_t<const T, 3> phi(_phi.data(), phi_shape);

  // The number of order (degree) polynomials
  const std::size_t psize = phi.extent(1);

  // Create points at nodes on interior
  std::size_t ndofs = 0;
  {
    const auto [points, pshape] = lattice::create<T>(
        celltype, degree, lattice::type::equispaced, false);
    ndofs = pshape[0];
    x_data[tdim].push_back(points);
    x_shape[tdim].push_back(pshape);
  }

  auto create_phi1 = [](auto& phi, auto& buffer)
  {
    buffer.resize(phi.extent(1) * phi.extent(2));
    impl::mdspan_t<T, 2> phi1(buffer.data(), phi.extent(1), phi.extent(2));
    for (std::size_t i = 0; i < phi1.extent(0); ++i)
      for (std::size_t j = 0; j < phi1.extent(1); ++j)
        phi1[i, j] = phi[0, i, j];
    return phi1;
  };

  // Create coefficients for order (degree-1) vector polynomials
  std::vector<T> phi1_buffer;
  impl::mdspan_t<T, 2> phi1;
  std::vector<T> bubble;
  switch (celltype)
  {
  case cell::type::interval:
  {
    const auto [_phi1, shape] = polyset::tabulate(
        celltype, polyset::type::standard, degree - 2, 0, pts);
    impl::mdspan_t<const T, 3> p1(_phi1.data(), shape);
    phi1 = create_phi1(p1, phi1_buffer);
    for (std::size_t i = 0; i < pts.extent(0); ++i)
    {
      T x0 = pts[i, 0];
      bubble.push_back(x0 * (1.0 - x0));
    }
    break;
  }
  case cell::type::triangle:
  {
    const auto [_phi1, shape] = polyset::tabulate(
        celltype, polyset::type::standard, degree - 3, 0, pts);
    impl::mdspan_t<const T, 3> p1(_phi1.data(), shape);
    phi1 = create_phi1(p1, phi1_buffer);
    for (std::size_t i = 0; i < pts.extent(0); ++i)
    {
      T x0 = pts[i, 0];
      T x1 = pts[i, 1];
      bubble.push_back(x0 * x1 * (1.0 - x0 - x1));
    }
    break;
  }
  case cell::type::tetrahedron:
  {
    const auto [_phi1, shape] = polyset::tabulate(
        celltype, polyset::type::standard, degree - 4, 0, pts);
    impl::mdspan_t<const T, 3> p1(_phi1.data(), shape);
    phi1 = create_phi1(p1, phi1_buffer);
    for (std::size_t i = 0; i < pts.extent(0); ++i)
    {
      T x0 = pts[i, 0];
      T x1 = pts[i, 1];
      T x2 = pts[i, 2];
      bubble.push_back(x0 * x1 * x2 * (1 - x0 - x1 - x2));
    }
    break;
  }
  case cell::type::quadrilateral:
  {
    const auto [_phi1, shape] = polyset::tabulate(
        celltype, polyset::type::standard, degree - 2, 0, pts);
    impl::mdspan_t<const T, 3> p1(_phi1.data(), shape);
    phi1 = create_phi1(p1, phi1_buffer);
    for (std::size_t i = 0; i < pts.extent(0); ++i)
    {
      T x0 = pts[i, 0];
      T x1 = pts[i, 1];
      bubble.push_back(x0 * (1 - x0) * x1 * (1 - x1));
    }
    break;
  }
  case cell::type::hexahedron:
  {
    const auto [_phi1, shape] = polyset::tabulate(
        celltype, polyset::type::standard, degree - 2, 0, pts);
    impl::mdspan_t<const T, 3> p1(_phi1.data(), shape);
    phi1 = create_phi1(p1, phi1_buffer);
    for (std::size_t i = 0; i < pts.extent(0); ++i)
    {
      T x0 = pts[i, 0];
      T x1 = pts[i, 1];
      T x2 = pts[i, 2];
      bubble.push_back(x0 * (1 - x0) * x1 * (1 - x1) * x2 * (1 - x2));
    }
    break;
  }
  default:
    throw std::invalid_argument("Unknown cell type.");
  }

  // wcoeffs = phi1 * (wts * bubble * phi)^T, computed via BLAS (math::dot)
  // rather than a triple loop.
  std::vector<T> wcoeffs_b(ndofs * psize);
  impl::mdspan_t<T, 2> wcoeffs(wcoeffs_b.data(), ndofs, psize);
  std::vector<T> Bb(wts.size() * psize);
  impl::mdspan_t<T, 2> B(Bb.data(), wts.size(), psize);
  for (std::size_t k = 0; k < wts.size(); ++k)
    for (std::size_t j = 0; j < psize; ++j)
      B[k, j] = wts[k] * bubble[k] * phi[0, j, k];
  math::dot(phi1, B, wcoeffs);

  math::orthogonalise<T>(wcoeffs);

  impl::mdspan_t<T, 4> _M
      = impl::emplace_back(M_data[tdim], M_shape[tdim], {ndofs, 1, ndofs, 1});
  for (std::size_t i = 0; i < _M.extent(0); ++i)
    _M[i, 0, i, 0] = 1.0;

  sobolev::space space
      = discontinuous ? sobolev::space::L2 : sobolev::space::H1;
  return FiniteElement<T>(
      element::family::bubble, celltype, polyset::type::standard, degree, {},
      wcoeffs, impl::to_mdspan(x_data, x_shape),
      impl::to_mdspan(M_data, M_shape), 0, maps::type::identity, space,
      discontinuous, -1, degree, element::lagrange_variant::unset,
      element::dpc_variant::unset);
}
//-----------------------------------------------------------------------------
/// @cond DOXYGEN_SHOULD_SKIP_THIS
template FiniteElement<float> element::create_bubble(cell::type, int, bool);
template FiniteElement<double> element::create_bubble(cell::type, int, bool);
/// @endcond
//-----------------------------------------------------------------------------
