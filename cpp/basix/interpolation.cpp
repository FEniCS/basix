// Copyright (c) 2021 Matthew Scroggs
// FEniCS Project
// SPDX-License-Identifier:    MIT

#include "interpolation.h"
#include "finite-element.h"
#include "math.h"
#include <array>
#include <concepts>
#include <cstddef>
#include <exception>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace basix;

template <typename T, std::size_t D>
using mdspan_t = md::mdspan<T, md::dextents<std::size_t, D>>;

//----------------------------------------------------------------------------
template <std::floating_point T>
std::pair<std::vector<T>, std::array<std::size_t, 2>>
basix::compute_interpolation_operator(const FiniteElement<T>& element_from,
                                      const FiniteElement<T>& element_to)
{
  if (element_from.cell_type() != element_to.cell_type())
  {
    throw std::invalid_argument(
        "Cannot interpolate between elements defined on different cell types.");
  }

  const auto [points, pts_shape] = element_to.points();
  const int order = element_to.interpolation_nderivs();
  const auto tab_shape = element_from.tabulate_shape(order, pts_shape[0]);
  std::vector<T> tab_b(tab_shape[0] * tab_shape[1] * tab_shape[2]
                       * tab_shape[3]);
  element_from.tabulate(order, points, pts_shape, tab_b);
  mdspan_t<const T, 4> tab(tab_b.data(), tab_shape);
  const auto [imb, imshape] = element_to.interpolation_matrix();
  mdspan_t<const T, 2> i_m(imb.data(), imshape);

  const std::size_t dim_to = element_to.dim();
  const std::size_t dim_from = element_from.dim();
  const std::size_t nderivs = tab.extent(0);
  const std::size_t npts = tab.extent(1);

  const std::size_t vs_from = std::accumulate(
      element_from.value_shape().begin(), element_from.value_shape().end(),
      std::size_t{1}, std::multiplies{});
  const std::size_t vs_to = std::reduce(element_to.value_shape().begin(),
                                        element_to.value_shape().end(),
                                        std::size_t{1}, std::multiplies{});

  if (vs_from != vs_to)
  {
    mdspan_t<const T, 4> weights(imb.data(), dim_to, vs_to, npts, nderivs);
    if (vs_to == 1)
    {
      // Map element_from's components into element_to
      std::array<std::size_t, 2> shape = {dim_to * vs_from, dim_from};
      std::vector<T> outb(shape[0] * shape[1], 0.0);
      mdspan_t<T, 2> out(outb.data(), shape);
      for (std::size_t i = 0; i < vs_from; ++i)
        for (std::size_t j = 0; j < dim_to; ++j)
          for (std::size_t k = 0; k < dim_from; ++k)
            for (std::size_t l = 0; l < npts; ++l)
              for (std::size_t d = 0; d < nderivs; ++d)
                out(i + j * vs_from, k)
                    += weights(j, 0, l, d) * tab(d, l, k, i);

      return {std::move(outb), shape};
    }
    else if (vs_from == 1)
    {
      // Map duplicates of element_to to components of element_to
      std::array<std::size_t, 2> shape = {dim_to, dim_from * vs_to};
      std::vector<T> outb(shape[0] * shape[1], 0.0);
      mdspan_t<T, 2> out(outb.data(), shape);
      for (std::size_t i = 0; i < vs_to; ++i)
        for (std::size_t j = 0; j < dim_from; ++j)
          for (std::size_t k = 0; k < dim_to; ++k)
            for (std::size_t l = 0; l < npts; ++l)
              for (std::size_t d = 0; d < nderivs; ++d)
                out(k, i + j * vs_to) += weights(k, i, l, d) * tab(d, l, j, 0);

      return {std::move(outb), shape};
    }
    else
    {
      throw std::invalid_argument(
          "Cannot interpolate between elements with this "
          "combination of value sizes.");
    }
  }
  else
  {
    std::array<std::size_t, 2> shape = {dim_to, dim_from};
    std::vector<T> outb(shape[0] * shape[1], 0.0);
    mdspan_t<T, 2> out(outb.data(), shape);

    // Match the (component, point, derivative) column order of i_m.
    std::vector<T> Bb(tab_b.size());
    mdspan_t<T, 4> samples(Bb.data(), vs_from, npts, nderivs, dim_from);
    for (std::size_t k = 0; k < vs_from; ++k)
      for (std::size_t l = 0; l < npts; ++l)
        for (std::size_t d = 0; d < nderivs; ++d)
          for (std::size_t j = 0; j < dim_from; ++j)
            samples(k, l, d, j) = tab(d, l, j, k);

    mdspan_t<const T, 2> B(Bb.data(), i_m.extent(1), dim_from);
    math::dot(i_m, B, out);

    return {std::move(outb), shape};
  }
}
//----------------------------------------------------------------------------
/// @cond DOXYGEN_SHOULD_SKIP_THIS
template std::pair<std::vector<float>, std::array<std::size_t, 2>>
basix::compute_interpolation_operator(const FiniteElement<float>&,
                                      const FiniteElement<float>&);
template std::pair<std::vector<double>, std::array<std::size_t, 2>>
basix::compute_interpolation_operator(const FiniteElement<double>&,
                                      const FiniteElement<double>&);
/// @endcond
//-----------------------------------------------------------------------------
