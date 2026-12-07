// Copyright (c) 2020 Chris Richardson
// FEniCS Project
// SPDX-License-Identifier:    MIT

#pragma once

#include "cell.h"
#include "polyset.h"
#include <array>
#include <concepts>
#include <vector>

/// Quadrature rules
namespace basix::quadrature
{

/// @brief Quadrature type.
///
/// @note `witherden_vincent` denotes the symmetric rules of F. D.
/// Witherden and P. E. Vincent, "On the identification of symmetric
/// quadrature rules for finite element methods", Comput. Math. Appl. 69
/// (2015) 1232-1241, https://doi.org/10.1016/j.camwa.2015.03.017. They
/// are available on intervals, triangles, quadrilaterals, tetrahedra,
/// hexahedra, prisms and pyramids, and all have positive weights and
/// points inside the cell. On a pyramid the rules are exact for
/// polynomials only, unlike the collapsed Gauss-Jacobi rules, which are
/// also exact for the rational pyramid polyset.
enum class type
{
  Default = 0,
  gauss_jacobi = 1,
  gll = 2,
  xiao_gimbutas = 3,
  worku_hicken_zingg = 4,
  witherden_vincent = 5,
  zienkiewicz_taylor = 20,
  keast = 21,
  strang_fix = 22,
};

/// @brief Get the Gauss-Jacobi rule for the interval for integrating
/// f(x) * (1-x)^a on the interval [0, 1].
/// @tparam T The floating point type.
/// @param[in] a The exponent a.
/// @param[in] m The number of points.
/// @return Points and weights of a Gauss-Jacobi rule.
template <std::floating_point T>
std::array<std::vector<T>, 2> gauss_jacobi_rule(T a, int m);

/// @brief Make a quadrature rule on a reference cell.
/// @tparam T The floating point type.
/// @param[in] rule Type of quadrature rule (or use quadrature::Default).
/// @param[in] celltype Cell type.
/// @param[in] polytype Polyset type.
/// @param[in] m Maximum degree of polynomial that this quadrature rule
/// will integrate exactly. It must be non-negative, except on the point
/// cell, where it is ignored.
/// @return Points and weights. The points are flattened row-major with
/// shape `(num_points, gdim)`; the weights array has length
/// `num_points`. On the point cell, the unique point has no coordinates
/// and has weight one under zero-dimensional Lebesgue measure.
template <std::floating_point T>
std::array<std::vector<T>, 2> make_quadrature(const quadrature::type rule,
                                              cell::type celltype,
                                              polyset::type polytype, int m);

/// @brief Get the default quadrature type for the given cell and order.
/// @param[in] celltype Cell type.
/// @param[in] m Maximum degree of polynomial that this quadrature rule
/// will integrate exactly.
/// @return Quadrature type that will be used by default.
quadrature::type get_default_rule(cell::type celltype, int m);

/// @brief Get a quadrature rule invariant under the cell symmetries.
/// Integral moments on shared entities use this rule so that changing
/// the entity orientation preserves the quadrature points and weights.
/// @param[in] celltype Interval, triangle or quadrilateral.
/// @param[in] m Quadrature degree.
/// @return Symmetric quadrature type.
/// @throws std::runtime_error for unsupported cells or triangle degrees
/// above 84.
quadrature::type get_symmetric_rule(cell::type celltype, int m);

/// @brief Get Gauss-Lobatto-Legendre (GLL) points on the interval [0,
/// 1].
/// @tparam T The floating point type.
/// @param[in] m Number of points.
/// @return Array of GLL points.
template <std::floating_point T>
std::vector<T> get_gll_points(int m);

/// @brief Get Gauss-Legendre (GL) points on the interval [0, 1].
/// @tparam T The floating point type.
/// @param[in] m Number of points
/// @return Array of GL points.
template <std::floating_point T>
std::vector<T> get_gl_points(int m);

} // namespace basix::quadrature
