// Copyright (c) 2020 Chris Richardson
// FEniCS Project
// SPDX-License-Identifier:    MIT

#include "e-regge.h"
#include "e-lagrange.h"
#include "element-families.h"
#include "maps.h"
#include "math.h"
#include "polyset.h"
#include "quadrature.h"
#include "sobolev-spaces.h"
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <stdexcept>
#include <tuple>
#include <vector>

using namespace basix;

//-----------------------------------------------------------------------------
template <std::floating_point T>
FiniteElement<T> element::create_regge(cell::type celltype, int degree,
                                       bool discontinuous)
{
  if (celltype != cell::type::triangle and celltype != cell::type::tetrahedron)
    throw std::invalid_argument("Unsupported celltype");

  const std::size_t tdim = cell::topological_dimension(celltype);

  const int nc = tdim * (tdim + 1) / 2;
  const int basis_size
      = polyset::dim(celltype, polyset::type::standard, degree);
  const std::size_t ndofs = basis_size * nc;
  const std::size_t psize = basis_size * tdim * tdim;

  std::vector<T> wcoeffs_b(ndofs * psize);
  impl::mdspan_t<T, 2> wcoeffs(wcoeffs_b.data(), ndofs, psize);
  for (std::size_t i = 0; i < tdim; ++i)
  {
    for (std::size_t j = 0; j < tdim; ++j)
    {
      int xoff = i + tdim * j;
      int yoff = i + j;
      if (tdim == 3 and i > 0 and j > 0)
        ++yoff;

      std::size_t s = basis_size;
      for (std::size_t k = 0; k < s; ++k)
        wcoeffs[yoff * s + k, xoff * s + k] = i == j ? 1.0 : std::sqrt(0.5);
    }
  }

  const std::vector<std::vector<std::vector<int>>> topology
      = cell::topology(celltype);
  const auto [gbuffer, gshape] = cell::geometry<T>(celltype);
  impl::mdspan_t<const T, 2> geometry(gbuffer.data(), gshape);

  std::array<std::vector<std::vector<T>>, 4> x_data, M_data;
  std::array<std::vector<std::array<std::size_t, 2>>, 4> x_shape;
  std::array<std::vector<std::array<std::size_t, 4>>, 4> M_shape;

  {
    const std::size_t num_ent = cell::num_sub_entities(celltype, 0);
    x_data[0].resize(num_ent);
    x_shape[0].assign(num_ent, {0, tdim});
    M_data[0].resize(num_ent);
    M_shape[0].assign(num_ent, {0, tdim * tdim, 0, 1});
  }

  // Loop over edge and higher dimension entities
  for (std::size_t d = 1; d < topology.size(); ++d)
  {
    if (static_cast<std::size_t>(degree) + 1 < d)
    {
      for (std::size_t e = 0; e < topology[d].size(); ++e)
      {
        impl::emplace_back(x_data[d], x_shape[d], {0, tdim});
        impl::emplace_back(M_data[d], M_shape[d], {0, tdim * tdim, 0, 1});
      }
    }
    else
    {
      // ct, entity_ndofs, etc. depend only on the sub-entity type (same
      // for every entity of dimension d on a simplex), so compute once
      // per d rather than once per entity.
      cell::type ct = cell::sub_entity_type(celltype, d, 0);

      const std::size_t entity_ndofs
          = polyset::dim(ct, polyset::type::standard, degree + 1 - d);
      const int q_deg = degree + (degree + 1 - d);
      const quadrature::type rule
          = d == tdim ? quadrature::type::Default
                      : quadrature::get_symmetric_rule(ct, q_deg);
      const auto [_pts, wts] = quadrature::make_quadrature<T>(
          rule, ct, polyset::type::standard, q_deg);
      impl::mdspan_t<const T, 2> pts(_pts.data(), wts.size(),
                                     _pts.size() / wts.size());

      FiniteElement moment_space = create_lagrange<T>(
          ct, degree + 1 - d, element::lagrange_variant::legendre, true);
      const auto phishape = moment_space.tabulate_shape(0, pts.extent(0));
      std::vector<T> phib(phishape[0] * phishape[1] * phishape[2]
                          * phishape[3]);
      moment_space.tabulate(0, pts,
                            impl::mdspan_t<T, 4>(phib.data(), phishape));
      impl::mdspan_t<const T, 4> moment_values(phib.data(), phishape);

      // Loop over entities of dimension dim
      for (std::size_t e = 0; e < topology[d].size(); ++e)
      {
        // Entity coordinates
        const auto [ebuffer, eshape]
            = cell::sub_entity_geometry<T>(celltype, d, e);
        impl::mdspan_t<const T, 2> entity_x(ebuffer.data(), eshape);

        impl::mdspan_t<T, 2> _x
            = impl::emplace_back(x_data[d], x_shape[d], {pts.extent(0), tdim});

        // Copy points
        for (std::size_t p = 0; p < pts.extent(0); ++p)
        {
          for (std::size_t j = 0; j < entity_x.extent(1); ++j)
            _x[p, j] = entity_x[0, j];

          for (std::size_t i = 0; i < entity_x.extent(0) - 1; ++i)
            for (std::size_t j = 0; j < entity_x.extent(1); ++j)
              _x[p, j] += (entity_x[i + 1, j] - entity_x[0, j]) * pts[p, i];
        }

        // Store up outer(t, t) for all tangents
        const std::vector<int>& vert_ids = topology[d][e];
        const std::size_t ntangents = d * (d + 1) / 2;
        std::vector<T> vvt_b(ntangents * geometry.extent(1)
                             * geometry.extent(1));
        impl::mdspan_t<T, 3> vvt(vvt_b.data(), ntangents, geometry.extent(1),
                                 geometry.extent(1));
        std::vector<T> edge(geometry.extent(1));

        int c = 0;
        for (std::size_t s = 0; s < d; ++s)
        {
          for (std::size_t r = s + 1; r < d + 1; ++r)
          {
            for (std::size_t p = 0; p < geometry.extent(1); ++p)
              edge[p] = geometry[vert_ids[r], p] - geometry[vert_ids[s], p];

            // outer product v.v^T
            auto [buffer, shape] = math::outer(edge, edge);
            impl::mdspan_t<const T, 2> result(buffer.data(), shape);
            for (std::size_t i = 0; i < vvt.extent(1); ++i)
              for (std::size_t j = 0; j < vvt.extent(2); ++j)
                vvt[c, i, j] = result[i, j];

            ++c;
          }
        }

        impl::mdspan_t<T, 4> _M = impl::emplace_back(
            M_data[d], M_shape[d],
            {entity_ndofs * ntangents, tdim * tdim, pts.extent(0), 1});
        for (int n = 0; n < moment_space.dim(); ++n)
        {
          for (std::size_t j = 0; j < ntangents; ++j)
          {
            std::vector<T> vvt_flat;
            for (std::size_t i = 0; i < vvt.extent(1); ++i)
              for (std::size_t k = 0; k < vvt.extent(2); ++k)
                vvt_flat.push_back(vvt[j, i, k]);
            for (std::size_t q = 0; q < pts.extent(0); ++q)
            {
              for (std::size_t i = 0; i < tdim * tdim; ++i)
              {
                _M[n * ntangents + j, i, q, 0]
                    = vvt_flat[i] * wts[q] * moment_values[0, q, n, 0];
              }
            }
          }
        }
      }
    }
  }

  // Regge has (d+1) dofs on each edge, 3d(d+1)/2 on each face and
  // d(d-1)(d+1) on the interior in 3D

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
        = element::make_discontinuous(xview, Mview, tdim, tdim * tdim);
    xview = impl::to_mdspan(xbuffer, xshape);
    Mview = impl::to_mdspan(Mbuffer, Mshape);
  }

  sobolev::space space
      = discontinuous ? sobolev::space::L2 : sobolev::space::HEin;
  return FiniteElement<T>(
      element::family::Regge, celltype, polyset::type::standard, degree,
      {tdim, tdim}, wcoeffs, xview, Mview, 0, maps::type::doubleCovariantPiola,
      space, discontinuous, -1, degree, element::lagrange_variant::unset,
      element::dpc_variant::unset);
}
//-----------------------------------------------------------------------------
/// @cond DOXYGEN_SHOULD_SKIP_THIS
template FiniteElement<float> element::create_regge(cell::type, int, bool);
template FiniteElement<double> element::create_regge(cell::type, int, bool);
/// @endcond
//-----------------------------------------------------------------------------
