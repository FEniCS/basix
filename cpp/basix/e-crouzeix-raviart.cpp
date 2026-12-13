// Copyright (c) 2020-2025 Chris Richardson, Matthew Scroggs
// FEniCS Project
// SPDX-License-Identifier:    MIT

#include "e-crouzeix-raviart.h"
#include "cell.h"
#include "element-families.h"
#include "maps.h"
#include "math.h"
#include "quadrature.h"
#include "sobolev-spaces.h"
#include <array>
#include <concepts>
#include <cstddef>
#include <stdexcept>
#include <tuple>
#include <vector>

using namespace basix;

//-----------------------------------------------------------------------------
template <std::floating_point T>
FiniteElement<T> basix::element::create_cr(cell::type celltype, int degree,
                                           bool discontinuous)
{
  if (degree != 1)
    throw std::invalid_argument("Degree must be 1 for Crouzeix-Raviart");

  const std::size_t tdim = cell::topological_dimension(celltype);
  if (tdim < 2)
  {
    throw std::invalid_argument(
        "topological dim must be 2 or 3 for Crouzeix-Raviart");
  }

  if (celltype != cell::type::triangle and celltype != cell::type::tetrahedron
      and celltype != cell::type::quadrilateral
      and celltype != cell::type::hexahedron)
  {
    throw std::invalid_argument(
        "Crouzeix-Raviart is only defined on triangles, "
        "quadrilaterals, tetrahedra and hexahedra.");
  }

  const std::vector<std::vector<std::vector<int>>> topology
      = cell::topology(celltype);
  const std::vector<std::vector<int>>& facet_topology = topology[tdim - 1];
  const std::size_t ndofs = facet_topology.size();

  const auto [gdata, gshape] = cell::geometry<T>(celltype);
  impl::mdspan_t<const T, 2> geometry(gdata.data(), gshape);

  std::array<std::vector<std::vector<T>>, 4> x_data, M_data;
  std::array<std::vector<std::array<std::size_t, 2>>, 4> x_shape;
  std::array<std::vector<std::array<std::size_t, 4>>, 4> M_shape;
  for (std::size_t i = 0; i < tdim - 1; ++i)
  {
    const std::size_t num_ent = topology[i].size();
    x_data[i].resize(num_ent);
    x_shape[i].assign(num_ent, {0, tdim});
    M_data[i].resize(num_ent);
    M_shape[i].assign(num_ent, {0, 1, 0, 1});
  }

  // One point (the facet midpoint) and one unit weight per facet
  x_data[tdim - 1].assign(facet_topology.size(), std::vector<T>(tdim, 0));
  x_shape[tdim - 1].assign(facet_topology.size(), {1, tdim});
  M_data[tdim - 1].assign(facet_topology.size(), std::vector<T>(1, 1));
  M_shape[tdim - 1].assign(facet_topology.size(), {1, 1, 1, 1});

  // Compute facet midpoints
  for (std::size_t f = 0; f < facet_topology.size(); ++f)
  {
    const std::vector<int>& ft = facet_topology[f];
    std::vector<T>& _x = x_data[tdim - 1][f];
    for (std::size_t i = 0; i < ft.size(); ++i)
    {
      for (std::size_t j = 0; j < geometry.extent(1); ++j)
        _x[j] += geometry[ft[i], j] / ft.size();
    }
  }

  x_data[tdim].resize(topology[tdim].size());
  x_shape[tdim].assign(topology[tdim].size(), {0, tdim});
  M_data[tdim].resize(topology[tdim].size());
  M_shape[tdim].assign(topology[tdim].size(), {0, 1, 0, 1});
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
        = element::make_discontinuous(xview, Mview, tdim, 1);
    xview = impl::to_mdspan(xbuffer, xshape);
    Mview = impl::to_mdspan(Mbuffer, Mshape);
  }

  if (celltype == cell::type::triangle or celltype == cell::type::tetrahedron)
  {
    return FiniteElement<T>(
        element::family::CR, celltype, polyset::type::standard, 1, {},
        impl::mdspan_t<T, 2>(math::eye<T>(ndofs).data(), ndofs, ndofs), xview,
        Mview, 0, maps::type::identity, sobolev::space::L2, discontinuous,
        degree, degree, element::lagrange_variant::unset,
        element::dpc_variant::unset);
  }
  else if (celltype == cell::type::quadrilateral)
  {
    const auto [_pts, wts] = quadrature::make_quadrature<T>(
        quadrature::type::Default, cell::type::quadrilateral,
        polyset::type::standard, 6);
    impl::mdspan_t<const T, 2> pts(_pts.data(), wts.size(),
                                   _pts.size() / wts.size());

    const auto [_phi, shape] = polyset::tabulate(
        cell::type::quadrilateral, polyset::type::standard, degree + 1, 0, pts);
    impl::mdspan_t<const T, 3> phi(_phi.data(), shape);

    std::vector<T> wcoeffs_b(ndofs * 9);
    impl::mdspan_t<T, 2> wcoeffs(wcoeffs_b.data(), ndofs, 9);
    wcoeffs[0, 0] = 1;
    wcoeffs[1, 1] = 1;
    wcoeffs[2, 3] = 1;
    for (int i = 2; i < 9; ++i)
    {
      if (i != 3)
      {
        wcoeffs[3, i] = 0.0;
        for (std::size_t k = 0; k < wts.size(); ++k)
        {
          wcoeffs[3, i] += wts[k] * (pts[k, 0] + pts[k, 1])
                           * (pts[k, 0] - pts[k, 1]) * phi[0, i, k];
        }
      }
    }

    math::orthogonalise<T>(wcoeffs, 3);

    return FiniteElement<T>(
        element::family::CR, celltype, polyset::type::standard, 1, {}, wcoeffs,
        xview, Mview, 0, maps::type::identity, sobolev::space::L2,
        discontinuous, 0, degree + 1, element::lagrange_variant::unset,
        element::dpc_variant::unset);
  }
  else if (celltype == cell::type::hexahedron)
  {
    const auto [_pts, wts] = quadrature::make_quadrature<T>(
        quadrature::type::Default, cell::type::hexahedron,
        polyset::type::standard, 6);
    impl::mdspan_t<const T, 2> pts(_pts.data(), wts.size(),
                                   _pts.size() / wts.size());

    const auto [_phi, shape] = polyset::tabulate(
        cell::type::hexahedron, polyset::type::standard, degree + 1, 0, pts);
    impl::mdspan_t<const T, 3> phi(_phi.data(), shape);

    std::vector<T> wcoeffs_b(ndofs * 27);
    impl::mdspan_t<T, 2> wcoeffs(wcoeffs_b.data(), ndofs, 27);
    wcoeffs[0, 0] = 1;
    wcoeffs[1, 1] = 1;
    wcoeffs[2, 3] = 1;
    wcoeffs[3, 9] = 1;
    for (int i = 2; i < 27; ++i)
    {
      if (i != 3 and i != 9)
      {
        wcoeffs[4, i] = 0.0;
        wcoeffs[5, i] = 0.0;
        for (std::size_t k = 0; k < wts.size(); ++k)
        {
          wcoeffs[4, i] += wts[k] * (pts[k, 0] + pts[k, 1])
                           * (pts[k, 0] - pts[k, 1]) * phi[0, i, k];
          wcoeffs[5, i] += wts[k] * (pts[k, 0] + pts[k, 2])
                           * (pts[k, 0] - pts[k, 2]) * phi[0, i, k];
        }
      }
    }

    math::orthogonalise<T>(wcoeffs, 4);

    return FiniteElement<T>(
        element::family::CR, celltype, polyset::type::standard, 1, {}, wcoeffs,
        xview, Mview, 0, maps::type::identity, sobolev::space::L2,
        discontinuous, 0, degree + 1, element::lagrange_variant::unset,
        element::dpc_variant::unset);
  }
  else
  {
    throw std::invalid_argument("Invalid cell type");
  }
}
//-----------------------------------------------------------------------------
/// @cond DOXYGEN_SHOULD_SKIP_THIS
template FiniteElement<float> element::create_cr(cell::type, int, bool);
template FiniteElement<double> element::create_cr(cell::type, int, bool);
/// @endcond
//-----------------------------------------------------------------------------
