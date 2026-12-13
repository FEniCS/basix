// Copyright (c) 2020 Chris Richardson & Matthew Scroggs
// FEniCS Project
// SPDX-License-Identifier:    MIT

#include "e-hermite.h"
#include "element-families.h"
#include "lattice.h"
#include "maps.h"
#include "math.h"
#include "polyset.h"
#include "quadrature.h"
#include "sobolev-spaces.h"
#include <array>
#include <concepts>
#include <cstddef>
#include <stdexcept>
#include <tuple>
#include <vector>

using namespace basix;

//----------------------------------------------------------------------------
template <std::floating_point T>
FiniteElement<T> basix::element::create_hermite(cell::type celltype, int degree,
                                                bool discontinuous)
{
  if (celltype != cell::type::interval and celltype != cell::type::triangle
      and celltype != cell::type::tetrahedron)
  {
    throw std::invalid_argument("Unsupported cell type");
  }

  if (degree != 3)
    throw std::invalid_argument("Hermite element must have degree 3");

  const std::size_t tdim = cell::topological_dimension(celltype);
  const std::size_t ndofs
      = polyset::dim(celltype, polyset::type::standard, degree);
  const std::vector<std::vector<std::vector<int>>> topology
      = cell::topology(celltype);

  const auto [gdata, gshape] = cell::geometry<T>(celltype);
  impl::mdspan_t<const T, 2> geometry(gdata.data(), gshape);
  const std::size_t deriv_count = polyset::nderivs(celltype, 1);

  std::array<std::vector<std::vector<T>>, 4> x_data, M_data;
  std::array<std::vector<std::array<std::size_t, 2>>, 4> x_shape;
  std::array<std::vector<std::array<std::size_t, 4>>, 4> M_shape;

  // Loop over entities of dimension 'dim'
  for (std::size_t e = 0; e < topology[0].size(); ++e)
  {
    const auto [entity_x, entity_shape]
        = cell::sub_entity_geometry<T>(celltype, 0, e);
    x_data[0].push_back(entity_x);
    x_shape[0].push_back(entity_shape);
    impl::mdspan_t<T, 4> _M = impl::emplace_back(M_data[0], M_shape[0],
                                                 {1 + tdim, 1, 1, deriv_count});
    _M[0, 0, 0, 0] = 1;
    for (std::size_t d = 0; d < tdim; ++d)
      _M[d + 1, 0, 0, d + 1] = 1;
  }

  for (std::size_t e = 0; e < topology[1].size(); ++e)
  {
    impl::emplace_back(x_data[1], x_shape[1], {0, tdim});
    impl::emplace_back(M_data[1], M_shape[1], {0, 1, 0, deriv_count});
  }

  if (tdim >= 2)
  {
    for (std::size_t e = 0; e < topology[2].size(); ++e)
    {
      impl::mdspan_t<T, 2> _x
          = impl::emplace_back(x_data[2], x_shape[2], {1, tdim});
      for (auto p : topology[2][e])
        for (std::size_t i = 0; i < geometry.extent(1); ++i)
          _x[0, i] += geometry[p, i] / topology[2][e].size();
      impl::mdspan_t<T, 4> _M
          = impl::emplace_back(M_data[2], M_shape[2], {1, 1, 1, deriv_count});
      _M[0, 0, 0, 0] = 1;
    }
  }

  if (tdim == 3)
  {
    const std::size_t num_ent = cell::num_sub_entities(celltype, 3);
    x_data[3].resize(num_ent);
    x_shape[3].assign(num_ent, {0, tdim});
    M_data[3].resize(num_ent);
    M_shape[3].assign(num_ent, {0, 1, 0, deriv_count});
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
        = element::make_discontinuous(xview, Mview, tdim, 1);
    xview = impl::to_mdspan(xbuffer, xshape);
    Mview = impl::to_mdspan(Mbuffer, Mshape);
  }

  sobolev::space space
      = discontinuous ? sobolev::space::L2 : sobolev::space::H2;
  return FiniteElement<T>(
      element::family::Hermite, celltype, polyset::type::standard, degree, {},
      impl::mdspan_t<T, 2>(math::eye<T>(ndofs).data(), ndofs, ndofs), xview,
      Mview, 1, maps::type::identity, space, discontinuous, -1, degree,
      element::lagrange_variant::unset, element::dpc_variant::unset);
}
//-----------------------------------------------------------------------------
/// @cond DOXYGEN_SHOULD_SKIP_THIS
template FiniteElement<float> element::create_hermite(cell::type, int, bool);
template FiniteElement<double> element::create_hermite(cell::type, int, bool);
/// @endcond
//-----------------------------------------------------------------------------
