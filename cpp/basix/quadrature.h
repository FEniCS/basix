// Copyright (c) 2020 Chris Richardson
// FEniCS Project
// SPDX-License-Identifier:    MIT

#pragma once

#include "cell.h"
#include "polyset.h"
#include <array>
#include <concepts>
#include <span>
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
///
/// The `m`-point rule satisfies
/// \f[
///   \int_0^1 f(x) (1 - x)^a \, \mathrm{d} x
///     = \sum_{i = 0}^{m - 1} w_i f(x_i)
/// \f]
/// for every polynomial \f$f\f$ of degree at most \f$2 m - 1\f$,
/// the highest degree attainable with `m` points. The points are the
/// roots of the Jacobi polynomial \f$P_m^{(a, 0)}\f$ mapped to
/// \f$[0, 1]\f$; they lie in the open interval and the weights are
/// positive. Setting `a` to zero gives the Gauss-Legendre rule.
///
/// @tparam T The floating point type.
/// @param[in] a The exponent a, which must be greater than -1.
/// @param[in] m The number of points.
/// @return Points, in increasing order, and weights of a Gauss-Jacobi
/// rule.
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
///
/// These are the points of the `m`-point quadrature rule that has the
/// two endpoints of the interval among its points and is exact for
/// polynomials of degree at most \f$2 m - 3\f$. Prescribing the
/// endpoints costs two degrees relative to the Gauss-Legendre rule on
/// the same number of points, and in return gives a set of points that
/// can serve as the nodes of a nodal basis on a mesh of cells that
/// share their endpoints.
///
/// The two endpoints are returned first, in the order 0, 1, followed
/// by the interior points in increasing order, to match the Basix
/// ordering of degrees of freedom on an interval.
///
/// @tparam T The floating point type.
/// @param[in] m Number of points, at least two.
/// @return Array of GLL points.
template <std::floating_point T>
std::vector<T> get_gll_points(int m);

/// @brief Get Gauss-Legendre (GL) points on the interval [0, 1].
///
/// These are the points of the `m`-point quadrature rule that is exact
/// for polynomials of degree at most \f$2 m - 1\f$, which is the
/// highest degree attainable with `m` points. They are the roots of the
/// Legendre polynomial of degree `m` mapped to \f$[0, 1]\f$, and all
/// lie in the open interval.
///
/// @tparam T The floating point type.
/// @param[in] m Number of points
/// @return Array of GL points, in increasing order.
template <std::floating_point T>
std::vector<T> get_gl_points(int m);

namespace impl
{
/// @brief Three-term recurrence coefficients for the monic Jacobi
/// polynomials, orthogonal on \f$[-1, 1]\f$ with respect to the weight
/// \f$(1 - x)^a (1 + x)^b\f$.
///
/// @tparam T The floating point type.
/// @param[in] N Number of coefficients to compute.
/// @param[in] a Weight exponent \f$a > -1\f$.
/// @param[in] b Weight exponent \f$b > -1\f$.
/// @return Coefficients (0) \f$\alpha_0, \ldots, \alpha_{N - 1}\f$
/// and (1) \f$\beta_0, \ldots, \beta_{N - 1}\f$, where \f$\beta_0\f$
/// is the zeroth moment of the weight.
template <std::floating_point T>
std::array<std::vector<T>, 2> rec_jacobi(int N, T a, T b);

/// @brief Compute the quadrature rule on \f$[-1, 1]\f$ with two
/// prescribed points from three-term recurrence coefficients.
///
/// For \f$n\f$ pairs of coefficients, the rule has \f$n\f$ points,
/// includes \f$x_1\f$ and \f$x_2\f$, and is exact for polynomials of
/// degree at most \f$2 n - 3\f$ with respect to the weight the
/// coefficients define. Prescribing \f$\pm 1\f$ gives the
/// Gauss-Lobatto rule.
///
/// @tparam T The floating point type.
/// @param[in] alpha Diagonal recurrence coefficients, see rec_jacobi.
/// At least two are needed.
/// @param[in] beta Off-diagonal recurrence coefficients, see
/// rec_jacobi.
/// @param[in] xl1 First prescribed point \f$x_1 \le -1\f$.
/// @param[in] xl2 Second prescribed point \f$x_2 \ge 1\f$.
/// @return (0) points, in increasing order, and (1) weights.
/// @note The prescribed points must not lie inside \f$(-1, 1)\f$:
/// there the modified Jacobi matrix need not be real and the result
/// can be NaN.
template <std::floating_point T>
std::array<std::vector<T>, 2> lobatto(std::span<const T> alpha,
                                      std::span<const T> beta, T xl1, T xl2);
} // namespace impl

} // namespace basix::quadrature
