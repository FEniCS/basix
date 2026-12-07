// Copyright (c) 2020 Chris Richardson and Matthew Scroggs
// FEniCS Project
// SPDX-License-Identifier:    MIT

#include "quadrature.h"
#include "math.h"
#include "mdspan.hpp"
#include "quadrature-rules.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <iterator>
#include <limits>
#include <numbers>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace basix;

template <typename T, std::size_t d>
using mdspan_t = md::mdspan<T, md::dextents<std::size_t, d>>;

//----------------------------------------------------------------------------

/// @brief Three-term recurrence coefficients for the monic Jacobi
/// polynomials.
///
/// The monic Jacobi polynomials \f$\pi_k\f$, which are orthogonal on
/// \f$[-1, 1]\f$ with respect to the weight \f$w(x) = (1 - x)^a (1 +
/// x)^b\f$, satisfy
/// \f[
///   \pi_{k + 1}(x) = (x - \alpha_k) \pi_k(x) - \beta_k \pi_{k -
///   1}(x), \qquad \pi_{-1} = 0, \quad \pi_0 = 1,
/// \f]
/// with, writing \f$\nu_k = 2 k + a + b\f$,
/// \f[
///   \alpha_0 = \frac{b - a}{a + b + 2}, \qquad
///   \alpha_k = \frac{b^2 - a^2}{\nu_k (\nu_k + 2)}, \qquad
///   \beta_k = \frac{4 k (k + a) (k + b) (k + a + b)}
///                   {\nu_k^2 (\nu_k + 1) (\nu_k - 1)}
/// \f]
/// for \f$k \ge 1\f$. These are the monic polynomials, scaled
/// differently from the Jacobi polynomials \f$P_k^{(a, b)}\f$ that
/// ::jacobi_value_deriv evaluates.
///
/// The recurrence does not determine \f$\beta_0\f$. It is set to the
/// zeroth moment of the weight,
/// \f[
///   \beta_0 = \int_{-1}^{1} w(x) \, \mathrm{d} x
///            = \frac{2^{a + b + 1} \, \Gamma(a + 1) \, \Gamma(b +
///              1)}{\Gamma(a + b + 2)},
/// \f]
/// which is the normalisation ::gauss needs to scale the quadrature
/// weights.
///
/// Adapted from the MATLAB code by Dirk Laurie and Walter Gautschi,
/// http://www.cs.purdue.edu/archives/2002/wxg/codes/r_jacobi.m.
///
/// @param[in] N Number of coefficients to compute.
/// @param[in] a Weight exponent \f$a > -1\f$.
/// @param[in] b Weight exponent \f$b > -1\f$.
/// @return Coefficients (0) \f$\alpha_0, \ldots, \alpha_{N - 1}\f$
/// and (1) \f$\beta_0, \ldots, \beta_{N - 1}\f$.
template <std::floating_point T>
std::array<std::vector<T>, 2> quadrature::impl::rec_jacobi(int N, T a, T b)
{
  assert(N > 0);
  const T nu = (b - a) / (a + b + 2.0);
  const T mu = std::pow(2.0, (a + b + 1)) * std::tgamma(a + 1.0)
               * std::tgamma(b + 1.0) / std::tgamma(a + b + 2.0);

  std::vector<T> n(N - 1);
  std::iota(n.begin(), n.end(), T(1));
  std::vector<T> nab(n.size());
  std::ranges::transform(n, nab.begin(), [a, b](auto x)
                         { return static_cast<T>(2.0 * x + a + b); });

  std::vector<T> alpha(N);
  alpha.front() = nu;
  std::ranges::transform(
      nab, std::next(alpha.begin()), [a, b](auto nab)
      { return static_cast<T>((b * b - a * a) / (nab * (nab + 2.0))); });

  std::vector<T> beta(N);
  beta.front() = mu;
  std::ranges::transform(n, nab, std::next(beta.begin()),
                         [a, b](auto n, auto nab)
                         {
                           return static_cast<T>(
                               4 * (n + a) * (n + b) * n * (n + a + b)
                               / (nab * nab * (nab + 1.0) * (nab - 1.0)));
                         });

  return {std::move(alpha), std::move(beta)};
}
//----------------------------------------------------------------------------

namespace
{
/// @brief Compute a Gauss quadrature rule on \f$[-1, 1]\f$ from
/// three-term recurrence coefficients, using the Golub-Welsch
/// algorithm.
///
/// Given \f$n\f$ pairs of coefficients of the polynomials that are
/// orthogonal with respect to a weight \f$w\f$, this computes the
/// points \f$x_i\f$ and weights \f$w_i\f$ for which
/// \f[
///   \int_{-1}^{1} f(x) \, w(x) \, \mathrm{d} x
///     = \sum_{i = 0}^{n - 1} w_i f(x_i)
/// \f]
/// holds for every polynomial \f$f\f$ of degree at most \f$2 n -
/// 1\f$, the highest degree attainable with \f$n\f$ points.
///
/// The points are the eigenvalues of the symmetric tridiagonal Jacobi
/// matrix \f$J\f$ assembled from the coefficients,
/// \f[
///   J_{ii} = \alpha_i, \qquad
///   J_{i, i + 1} = J_{i + 1, i} = \sqrt{\beta_{i + 1}},
/// \f]
/// and the weights are
/// \f[
///   w_i = \beta_0 \, v_{0, i}^2,
/// \f]
/// where \f$v_{\cdot, i}\f$ is the eigenvector of \f$J\f$ for
/// \f$x_i\f$ scaled to unit length and \f$v_{0, i}\f$ is its first
/// component. See
/// https://en.wikipedia.org/wiki/Gaussian_quadrature#The_Golub-Welsch_algorithm.
///
/// @param[in] alpha Diagonal recurrence coefficients, see ::rec_jacobi.
/// @param[in] beta Off-diagonal recurrence coefficients, see
/// ::rec_jacobi. Note that `beta[0]` does not appear in \f$J\f$: it is
/// the zeroth moment of the weight and sets the scale of the weights.
/// @return (0) points, in increasing order, and (1) weights.
template <std::floating_point T>
std::array<std::vector<T>, 2> gauss(std::span<const T> alpha,
                                    std::span<const T> beta)
{
  assert(!alpha.empty());
  assert(alpha.size() == beta.size());
  std::vector<T> Abuffer(alpha.size() * alpha.size(), 0);
  mdspan_t<T, 2> A(Abuffer.data(), alpha.size(), alpha.size());
  for (std::size_t i = 0; i < alpha.size(); ++i)
    A(i, i) = alpha[i];
  for (std::size_t i = 0; i < alpha.size() - 1; ++i)
  {
    A(i + 1, i) = std::sqrt(beta[i + 1]);
    A(i, i + 1) = std::sqrt(beta[i + 1]);
  }

  auto [evals, evecs] = math::eigh<T>(Abuffer, alpha.size());

  // Determine weights from the first component of each eigenvector
  std::vector<T> w(alpha.size());
  for (std::size_t i = 0; i < alpha.size(); ++i)
    w[i] = beta[0] * evecs[i * alpha.size()] * evecs[i * alpha.size()];

  return {std::move(evals), std::move(w)};
}
//----------------------------------------------------------------------------
} // namespace

/// @brief Compute a quadrature rule on \f$[-1, 1]\f$ with two
/// prescribed points.
///
/// Given \f$n\f$ pairs of recurrence coefficients of the polynomials
/// that are orthogonal with respect to a weight \f$w\f$, this
/// computes the \f$n\f$-point rule that has \f$x_1\f$ and
/// \f$x_2\f$ among its points and is exact for every polynomial of
/// degree at most \f$2 n - 3\f$. Prescribing two points costs two
/// degrees relative to the Gauss rule of ::gauss on the same number of
/// points. Prescribing the ends of the interval gives the
/// Gauss-Lobatto rule.
///
/// Only the last pair of coefficients is changed. Let \f$\pi_k\f$ be
/// the monic orthogonal polynomials generated by the coefficients and
/// let
/// \f[
///   g(y) = -\frac{\pi_{n - 2}(y)}{\pi_{n - 1}(y)},
/// \f]
/// which the loop below evaluates as a continued fraction, running the
/// recurrence in the ratio of consecutive polynomials rather than in
/// the polynomials themselves. Replacing the last coefficients by
/// \f[
///   \alpha_{n - 1} = \frac{g(x_1) x_2 - g(x_2) x_1}{g(x_1) - g(x_2)},
///   \qquad
///   \beta_{n - 1} = \frac{x_2 - x_1}{g(x_1) - g(x_2)}
/// \f]
/// makes \f$x_1\f$ and \f$x_2\f$ eigenvalues of the Jacobi matrix,
/// so ::gauss returns them among the points. See Section 7 of G. H.
/// Golub, "Some modified matrix eigenvalue problems", SIAM Rev. 15
/// (1973) 318-334, https://doi.org/10.1137/1015032.
///
/// @param[in] alpha Diagonal recurrence coefficients, see ::rec_jacobi.
/// @param[in] beta Off-diagonal recurrence coefficients, see
/// ::rec_jacobi.
/// @param[in] xl1 First prescribed point \f$x_1\f$.
/// @param[in] xl2 Second prescribed point \f$x_2\f$.
/// @return (0) points, in increasing order, and (1) weights. With the
/// prescribed points at the ends of the interval they are the first and
/// last entries.
template <std::floating_point T>
std::array<std::vector<T>, 2>
quadrature::impl::lobatto(std::span<const T> alpha, std::span<const T> beta,
                          T xl1, T xl2)
{
  assert(alpha.size() >= 2);
  assert(alpha.size() == beta.size());

  // Evaluate the continued fraction for g(xl1) and g(xl2), running the
  // recurrence for pi_{k} / pi_{k - 1} rather than for pi_k itself
  T g1(0.0), g2(0.0);
  const std::size_t n = alpha.size();
  for (std::size_t i = 1; i < n - 1; ++i)
  {
    g1 = std::sqrt(beta[i])
         / (alpha[i - 1] - xl1 - std::sqrt(beta[i - 1]) * g1);
    g2 = std::sqrt(beta[i])
         / (alpha[i - 1] - xl2 - std::sqrt(beta[i - 1]) * g2);
  }
  g1 = 1.0 / (alpha[n - 2] - xl1 - std::sqrt(beta[n - 2]) * g1);
  g2 = 1.0 / (alpha[n - 2] - xl2 - std::sqrt(beta[n - 2]) * g2);

  std::vector<T> alpha_l(alpha.begin(), alpha.end());
  alpha_l[n - 1] = (g1 * xl2 - g2 * xl1) / (g1 - g2);
  std::vector<T> beta_l(beta.begin(), beta.end());
  beta_l[n - 1] = (xl2 - xl1) / (g1 - g2);

  return gauss(std::span<const T>(alpha_l), std::span<const T>(beta_l));
}
//----------------------------------------------------------------------------

namespace
{
//-----------------------------------------------------------------------------

/// @brief Evaluate the Jacobi polynomial \f$P_m^{(a, 0)}\f$ and its
/// first derivative at a point.
///
/// The Jacobi polynomials with weight exponents \f$(a, 0)\f$ start
/// from \f$P_0^{(a, 0)} = 1\f$ and \f$P_1^{(a, 0)}(x) =
/// \frac{1}{2} \left[ (a + 2) x + a \right]\f$, and satisfy, for
/// \f$j \ge 2\f$,
/// \f[
///   P_j^{(a, 0)}(x) = (c_1 x + c_2) P_{j - 1}^{(a, 0)}(x)
///                   - c_3 P_{j - 2}^{(a, 0)}(x),
/// \f]
/// where, with \f$d = 2 j (j + a) (2 j + a - 2)\f$,
/// \f[
///   c_1 = \frac{(2 j + a - 1)(2 j + a)}{2 j (j + a)}, \qquad
///   c_2 = \frac{(2 j + a - 1) a^2}{d}, \qquad
///   c_3 = \frac{2 (j + a - 1)(j - 1)(2 j + a)}{d}.
/// \f]
/// Differentiating the recurrence gives one of the same shape for the
/// derivatives, with an extra term,
/// \f[
///   \frac{\mathrm{d} P_j^{(a, 0)}}{\mathrm{d} x}
///     = (c_1 x + c_2) \frac{\mathrm{d} P_{j - 1}^{(a, 0)}}
///       {\mathrm{d} x}
///     - c_3 \frac{\mathrm{d} P_{j - 2}^{(a, 0)}}{\mathrm{d} x}
///     + c_1 P_{j - 1}^{(a, 0)},
/// \f]
/// so the two sequences are advanced together. Only the last two values
/// of each are kept, so no storage proportional to `m` is needed.
///
/// @param[in] a Jacobi weight exponent \f$a > -1\f$.
/// @param[in] m Degree of the polynomial.
/// @param[in] x Point in \f$[-1, 1]\f$ at which to evaluate.
/// @return (0) \f$P_m^{(a, 0)}(x)\f$ and (1) \f$\mathrm{d} P_m^{(a,
/// 0)} / \mathrm{d} x\,(x)\f$.
template <std::floating_point T>
std::array<T, 2> jacobi_value_deriv(T a, std::size_t m, T x)
{
  if (m == 0)
    return {1.0, 0.0};

  T p0 = 1.0, d0 = 0.0;
  T p1 = (x * (a + 2.0) + a) * 0.5, d1 = a * 0.5 + 1;
  if (m == 1)
    return {p1, d1};

  for (std::size_t j = 2; j < m + 1; ++j)
  {
    const T d = 2 * j * (j + a) * (2 * j + a - 2);
    const T c2 = (2 * j + a - 1) * (a * a) / d;
    const T c1 = (2 * j + a - 1) * (2 * j + a) / (2 * j * (j + a));
    const T c3 = 2 * (j + a - 1) * (j - 1) * (2 * j + a) / d;
    const T p2 = p1 * (x * c1 + c2) - p0 * c3;
    const T d2 = d1 * (x * c1 + c2) - d0 * c3 + c1 * p1;
    p0 = p1;
    p1 = p2;
    d0 = d1;
    d1 = d2;
  }

  return {p1, d1};
}
//-----------------------------------------------------------------------------

/// @brief Compute the `m` roots of \f$P_m^{(a, 0)}\f$ on \f$[-1,
/// 1]\f$.
///
/// The roots of a Jacobi polynomial are real, simple, and lie in the
/// open interval. They are found one at a time, in increasing order, by
/// Newton's method applied to the polynomial deflated by the roots
/// already located. With \f$x_0, \ldots, x_{k - 1}\f$ known, Newton's
/// method is applied to
/// \f[
///   F(x) = \frac{P_m^{(a, 0)}(x)}{\prod_{i < k} (x - x_i)},
/// \f]
/// which has the remaining roots of \f$P_m^{(a, 0)}\f$ but none of
/// those already found. Since \f$F' / F = P' / P - \sum_{i < k} (x -
/// x_i)^{-1}\f$, the Newton update needs no extra polynomial
/// evaluations,
/// \f[
///   \delta = \frac{P_m^{(a, 0)}(x)}
///     {\dfrac{\mathrm{d} P_m^{(a, 0)}}{\mathrm{d} x}(x)
///      - P_m^{(a, 0)}(x) \sum_{i < k} \dfrac{1}{x - x_i}},
/// \f]
/// and the iteration cannot fall back onto a root already found. The
/// initial guess for root \f$k\f$ is the Chebyshev point \f$-\cos
/// \left[ (2 k + 1) \pi / (2 m) \right]\f$, averaged with the
/// previous root to keep the iteration above it. Follows the pseudocode
/// of Karniadakis and Sherwin, "Spectral/hp Element Methods for
/// Computational Fluid Dynamics", 2nd ed., Appendix B.
///
/// @param[in] a Jacobi weight exponent \f$a > -1\f$.
/// @param[in] m Number of roots.
/// @return The roots, in increasing order.
template <std::floating_point T>
std::vector<T> compute_gauss_jacobi_points(T a, int m)
{
  // Newton's method converges quadratically: once an update falls below
  // sqrt(machine epsilon), one further update brings the root to
  // roundoff. Tying the tolerance to T stops the update stagnating at
  // roundoff above it, which in single precision would run every root
  // to max_iter.
  const T eps = std::sqrt(std::numeric_limits<T>::epsilon());
  constexpr int max_iter = 100;
  std::vector<T> x(m);
  for (int k = 0; k < m; ++k)
  {
    // Initial guess
    x[k] = -std::cos((2.0 * k + 1.0) * std::numbers::pi / (2.0 * m));
    if (k > 0)
      x[k] = 0.5 * (x[k] + x[k - 1]);

    bool converged = false;
    for (int j = 0; j < max_iter; ++j)
    {
      // Sum over the roots already found deflates the polynomial, so
      // that Newton's method cannot converge back onto one of them
      T s = 0;
      for (int i = 0; i < k; ++i)
        s += 1.0 / (x[k] - x[i]);

      auto [f, df] = jacobi_value_deriv<T>(a, m, x[k]);
      T delta = f / (df - f * s);
      x[k] -= delta;
      if (converged)
        break;
      converged = std::abs(delta) < eps;
    }
  }

  return x;
}
//-----------------------------------------------------------------------------

/// @brief Compute a Gauss-Jacobi quadrature rule on \f$[-1, 1]\f$.
///
/// The rule has `m` points and satisfies
/// \f[
///   \int_{-1}^{1} f(x) (1 - x)^a \, \mathrm{d} x
///     = \sum_{i = 0}^{m - 1} w_i f(x_i)
/// \f]
/// for every polynomial \f$f\f$ of degree at most \f$2 m - 1\f$. The
/// points are the roots \f$x_i\f$ of \f$P_m^{(a, 0)}\f$ and the
/// weights are
/// \f[
///   w_i = \frac{2^{a + 1}}
///              {(1 - x_i^2) \left[ \dfrac{\mathrm{d} P_m^{(a, 0)}}
///               {\mathrm{d} x}(x_i) \right]^2}.
/// \f]
/// All of the weights are positive and all of the points lie in the
/// open interval.
///
/// @param[in] a Jacobi weight exponent \f$a > -1\f$.
/// @param[in] m Number of points.
/// @return (0) points, in increasing order, and (1) weights.
template <std::floating_point T>
std::array<std::vector<T>, 2> compute_gauss_jacobi_rule(T a, int m)
{
  std::vector<T> pts = compute_gauss_jacobi_points<T>(a, m);
  const T a1 = std::pow(2.0, a + 1.0);
  std::vector<T> wts(m);
  for (int i = 0; i < m; ++i)
  {
    const T x = pts[i];
    const T df = jacobi_value_deriv<T>(a, m, x)[1];
    wts[i] = a1 / (1.0 - x * x) / (df * df);
  }

  return {std::move(pts), std::move(wts)};
}
//-----------------------------------------------------------------------------

/// @brief Carry a quadrature rule for the weight \f$(1 - x)^a\f$ from
/// \f$[-1, 1]\f$ over to \f$[0, 1]\f$, in place.
///
/// The map \f$X = (x + 1) / 2\f$ gives \f$\mathrm{d} x = 2 \,
/// \mathrm{d} X\f$ and \f$1 - x = 2 (1 - X)\f$, so
/// \f[
///   \int_{-1}^{1} f\!\left( \frac{x + 1}{2} \right) (1 - x)^a \,
///   \mathrm{d} x
///     = 2^{a + 1} \int_0^1 f(X) (1 - X)^a \, \mathrm{d} X,
/// \f]
/// and the weights are divided by \f$2^{a + 1}\f$. The degree of
/// exactness is unchanged.
///
/// @param[in,out] pts Points on \f$[-1, 1]\f$, mapped to \f$[0, 1]\f$.
/// @param[in,out] wts Weights, scaled to match.
/// @param[in] a Jacobi weight exponent; zero for an unweighted rule.
template <std::floating_point T>
void map_to_unit_interval(std::span<T> pts, std::span<T> wts, T a)
{
  assert(pts.size() == wts.size());
  const T s = std::pow(T(2), a + 1);
  for (std::size_t i = 0; i < pts.size(); ++i)
  {
    pts[i] = 0.5 * (pts[i] + 1.0);
    wts[i] /= s;
  }
}
//-----------------------------------------------------------------------------

/// @brief Compute a Gauss-Legendre quadrature rule on the reference
/// interval \f$[0, 1]\f$.
///
/// This is quadrature::gauss_jacobi_rule with weight exponent
/// \f$a = 0\f$, so the rule has `m` points, all of them in the open
/// interval, and
/// \f[
///   \int_0^1 f(X) \, \mathrm{d} X = \sum_{i = 0}^{m - 1} w_i f(X_i)
/// \f]
/// for every polynomial \f$f\f$ of degree at most \f$2 m - 1\f$.
/// No rule on `m` points is exact to a higher degree.
///
/// @param[in] m Number of points.
/// @return (0) points, in increasing order, and (1) weights.
template <std::floating_point T>
std::array<std::vector<T>, 2> make_quadrature_line(int m)
{
  return quadrature::gauss_jacobi_rule<T>(0, m);
}
//-----------------------------------------------------------------------------

/// @brief Form the tensor product of two quadrature rules.
///
/// Point \f$(i, j)\f$ of the product has the coordinates of point
/// \f$i\f$ of rule A followed by those of point \f$j\f$ of rule B, and
/// weight \f$w^A_i w^B_j\f$. Points are ordered with the index into
/// rule B varying fastest.
///
/// @param[in] pa Points of rule A, flattened row-major with shape
/// `(na, da)`.
/// @param[in] wa Weights of rule A, with size `na`.
/// @param[in] da Spatial dimension of rule A.
/// @param[in] pb Points of rule B, flattened row-major with shape
/// `(nb, db)`.
/// @param[in] wb Weights of rule B, with size `nb`.
/// @param[in] db Spatial dimension of rule B.
/// @return (0) points, flattened row-major with shape
/// `(na * nb, da + db)`, and (1) weights.
template <std::floating_point T>
std::array<std::vector<T>, 2>
tensor_product(std::span<const T> pa, std::span<const T> wa, std::size_t da,
               std::span<const T> pb, std::span<const T> wb, std::size_t db)
{
  assert(pa.size() == wa.size() * da);
  assert(pb.size() == wb.size() * db);

  const std::size_t dim = da + db;
  std::vector<T> pts(wa.size() * wb.size() * dim);
  std::vector<T> wts(wa.size() * wb.size());
  mdspan_t<const T, 2> xa(pa.data(), wa.size(), da);
  mdspan_t<const T, 2> xb(pb.data(), wb.size(), db);
  mdspan_t<T, 2> x(pts.data(), wts.size(), dim);
  std::size_t c = 0;
  for (std::size_t i = 0; i < wa.size(); ++i)
  {
    for (std::size_t j = 0; j < wb.size(); ++j, ++c)
    {
      for (std::size_t d = 0; d < da; ++d)
        x(c, d) = xa(i, d);
      for (std::size_t d = 0; d < db; ++d)
        x(c, da + d) = xb(j, d);
      wts[c] = wa[i] * wb[j];
    }
  }

  return {std::move(pts), std::move(wts)};
}
//-----------------------------------------------------------------------------

/// @brief Compute a quadrature rule on the reference triangle by
/// collapsing a tensor-product rule on the square.
///
/// The Duffy transformation
/// \f[
///   (u, v) \mapsto (X, Y) = \left( u (1 - v), \; v \right)
/// \f]
/// maps the unit square onto the reference triangle, degenerating the
/// edge \f$v = 1\f$ of the square to the vertex \f$(0, 1)\f$. Its
/// Jacobian determinant is \f$1 - v\f$, so
/// \f[
///   \int_0^1 \!\! \int_0^{1 - Y} f(X, Y) \, \mathrm{d} X \,
///   \mathrm{d} Y
///     = \int_0^1 \!\! \int_0^1 f\big( u (1 - v), v \big) (1 - v)
///       \, \mathrm{d} u \, \mathrm{d} v.
/// \f]
/// The factor \f$1 - v\f$ is absorbed exactly by taking a
/// Gauss-Jacobi rule with weight exponent \f$a = 1\f$ in the \f$v\f$
/// direction, alongside a Gauss-Legendre rule in \f$u\f$.
///
/// A polynomial of total degree \f$d\f$ on the triangle pulls back to
/// a combination of terms \f$u^p (1 - v)^p v^q\f$ with \f$p + q \le
/// d\f$, which is of degree at most \f$d\f$ in \f$u\f$ and at most
/// \f$d\f$ in \f$v\f$. Both one-dimensional rules are exact to
/// degree \f$2 m - 1\f$, so the \f$m^2\f$-point rule is exact for
/// polynomials of total degree \f$2 m - 1\f$, and no higher. It
/// therefore uses more points than a rule designed directly on the
/// triangle, but it is available at every degree.
///
/// @param[in] m Number of points in each direction.
/// @return (0) points, flattened row-major with shape `(m * m, 2)`, and
/// (1) weights.
template <std::floating_point T>
std::array<std::vector<T>, 2> make_quadrature_triangle_collapsed(std::size_t m)
{
  const auto [pu, wu] = quadrature::gauss_jacobi_rule<T>(0, m);
  const auto [pv, wv] = quadrature::gauss_jacobi_rule<T>(1, m);
  auto [pts, wts] = tensor_product<T>(pu, wu, 1, pv, wv, 1);
  mdspan_t<T, 2> x(pts.data(), wts.size(), 2);
  for (std::size_t i = 0; i < x.extent(0); ++i)
    x(i, 0) *= 1 - x(i, 1);

  return {std::move(pts), std::move(wts)};
}
//-----------------------------------------------------------------------------

/// @brief Compute a quadrature rule on the reference tetrahedron by
/// collapsing a tensor-product rule on the cube.
///
/// This is the three-dimensional counterpart of
/// ::make_quadrature_triangle_collapsed, collapsing the unit cube onto
/// the reference tetrahedron with
/// \f[
///   (u, v, w) \mapsto (X, Y, Z)
///     = \left( u (1 - v)(1 - w), \; v (1 - w), \; w \right).
/// \f]
/// The Jacobian determinant is \f$(1 - v)(1 - w)^2\f$, absorbed by
/// Gauss-Jacobi rules with weight exponents \f$a = 1\f$ in the
/// \f$v\f$ direction and \f$a = 2\f$ in the \f$w\f$ direction,
/// alongside a Gauss-Legendre rule in \f$u\f$. By the same counting
/// as for the triangle, the \f$m^3\f$-point rule is exact for
/// polynomials of total degree \f$2 m - 1\f$, and no higher.
///
/// @param[in] m Number of points in each direction.
/// @return (0) points, flattened row-major with shape `(m * m * m, 3)`,
/// and (1) weights.
template <std::floating_point T>
std::array<std::vector<T>, 2>
make_quadrature_tetrahedron_collapsed(std::size_t m)
{
  const auto [ptri, wtri] = make_quadrature_triangle_collapsed<T>(m);
  const auto [pw, ww] = quadrature::gauss_jacobi_rule<T>(2, m);
  auto [pts, wts] = tensor_product<T>(ptri, wtri, 2, pw, ww, 1);
  mdspan_t<T, 2> x(pts.data(), wts.size(), 3);
  for (std::size_t i = 0; i < x.extent(0); ++i)
  {
    x(i, 0) *= 1 - x(i, 2);
    x(i, 1) *= 1 - x(i, 2);
  }

  return {std::move(pts), std::move(wts)};
}
//-----------------------------------------------------------------------------

template <std::floating_point T>
std::array<std::vector<T>, 2> make_gauss_jacobi_quadrature(cell::type celltype,
                                                           std::size_t m)
{
  const std::size_t np = (m + 2) / 2;
  switch (celltype)
  {
  case cell::type::interval:
    return make_quadrature_line<T>(np);
  case cell::type::quadrilateral:
  {
    const auto [p, w] = make_quadrature_line<T>(np);
    return tensor_product<T>(p, w, 1, p, w, 1);
  }
  case cell::type::hexahedron:
  {
    const auto [p, w] = make_quadrature_line<T>(np);
    const auto [pq, wq] = tensor_product<T>(p, w, 1, p, w, 1);
    return tensor_product<T>(pq, wq, 2, p, w, 1);
  }
  case cell::type::prism:
  {
    const auto [pt, wt] = make_quadrature_triangle_collapsed<T>(np);
    const auto [pl, wl] = make_quadrature_line<T>(np);
    return tensor_product<T>(pt, wt, 2, pl, wl, 1);
  }
  case cell::type::pyramid:
  {
    auto [pts, wts]
        = make_gauss_jacobi_quadrature<T>(cell::type::hexahedron, m + 2);
    mdspan_t<T, 2> x(pts.data(), pts.size() / 3, 3);
    for (std::size_t i = 0; i < x.extent(0); ++i)
    {
      const auto z = x(i, 2);
      x(i, 0) *= (1 - z);
      x(i, 1) *= (1 - z);
      wts[i] *= (1 - z) * (1 - z);
    }
    return {std::move(pts), std::move(wts)};
  }
  case cell::type::triangle:
    return make_quadrature_triangle_collapsed<T>(np);
  case cell::type::tetrahedron:
    return make_quadrature_tetrahedron_collapsed<T>(np);
  default:
    throw std::runtime_error("Unsupported celltype for make_quadrature");
  }
}

//-----------------------------------------------------------------------------

/// @brief Compute a Gauss-Lobatto-Legendre quadrature rule on the
/// reference interval \f$[0, 1]\f$.
///
/// The rule has `m` points, two of which are the ends of the interval,
/// and satisfies
/// \f[
///   \int_0^1 f(X) \, \mathrm{d} X = \sum_{i = 0}^{m - 1} w_i f(X_i)
/// \f]
/// for every polynomial \f$f\f$ of degree at most \f$2 m - 3\f$.
/// Prescribing the two endpoints costs two degrees relative to the
/// Gauss-Legendre rule of ::make_quadrature_line on the same number of
/// points. It is what makes the rule useful for spectral element
/// methods, where the quadrature points double as the nodes of a nodal
/// basis and the mass matrix is then diagonal.
///
/// The rule comes from ::lobatto applied to the Legendre recurrence
/// coefficients, that is \f$a = b = 0\f$ in ::rec_jacobi, with
/// \f$\pm 1\f$ prescribed, carried over to \f$[0, 1]\f$ by \f$X =
/// (x + 1) / 2\f$ with the weights halved.
///
/// @param[in] m Number of points, at least two.
/// @return (0) points and (1) weights. The two endpoints come first, to
/// match the Basix ordering of degrees of freedom on an interval, and
/// the interior points follow in increasing order.
template <std::floating_point T>
std::array<std::vector<T>, 2> make_gll_line(int m)
{
  if (m < 2)
  {
    throw std::runtime_error(
        "Gauss-Lobatto-Legendre quadrature invalid for fewer than 2 points");
  }

  auto [alpha, beta] = quadrature::impl::rec_jacobi<T>(m, T(0), T(0));
  auto [pts, wts] = quadrature::impl::lobatto<T>(alpha, beta, T(-1), T(1));

  // Move the point at x = 1 to the front, after the point at x = -1,
  // and shift the interior points up
  std::rotate(pts.rbegin(), pts.rbegin() + 1, pts.rend() - 1);
  std::rotate(wts.rbegin(), wts.rbegin() + 1, wts.rend() - 1);

  map_to_unit_interval<T>(pts, wts, T(0));
  return {std::move(pts), std::move(wts)};
}
//-----------------------------------------------------------------------------
template <std::floating_point T>
std::array<std::vector<T>, 2> make_gll_quadrature(cell::type celltype,
                                                  std::size_t m)
{
  const std::size_t np = (m + 4) / 2;
  switch (celltype)
  {
  case cell::type::interval:
    return make_gll_line<T>(np);
  case cell::type::quadrilateral:
  {
    const auto [p, w] = make_gll_line<T>(np);
    return tensor_product<T>(p, w, 1, p, w, 1);
  }
  case cell::type::hexahedron:
  {
    const auto [p, w] = make_gll_line<T>(np);
    const auto [pq, wq] = tensor_product<T>(p, w, 1, p, w, 1);
    return tensor_product<T>(pq, wq, 2, p, w, 1);
  }
  case cell::type::prism:
    throw std::runtime_error("Prism not yet supported");
  case cell::type::pyramid:
    throw std::runtime_error("Pyramid not yet supported");
  case cell::type::triangle:
    throw std::runtime_error("Triangle not yet supported");
  case cell::type::tetrahedron:
    throw std::runtime_error("Tetrahedron not yet supported");
  default:
    throw std::runtime_error("Unsupported celltype for make_quadrature");
  }
}
//-----------------------------------------------------------------------------
template <std::floating_point T>
std::array<std::vector<T>, 2>
make_macroedge_quadrature(quadrature::type rule, cell::type celltype, int m)
{
  auto standard_q = quadrature::make_quadrature<T>(rule, celltype,
                                                   polyset::type::standard, m);
  if (m == 0)
  {
    return standard_q;
  }
  switch (celltype)
  {
  case cell::type::interval:
  {
    const std::size_t npts = standard_q[0].size();
    std::vector<T> x(npts * 2);
    std::vector<T> w(npts * 2);
    for (std::size_t i = 0; i < npts; ++i)
    {
      x[i] = 0.5 * standard_q[0][i];
      x[npts + i] = 0.5 + 0.5 * standard_q[0][i];
      w[i] = 0.5 * standard_q[1][i];
      w[npts + i] = 0.5 * standard_q[1][i];
    }
    return {std::move(x), std::move(w)};
  }
  case cell::type::triangle:
  {
    const std::size_t npts = standard_q[0].size() / 2;
    std::vector<T> x(npts * 8);
    std::vector<T> w(npts * 4);
    for (std::size_t i = 0; i < npts; ++i)
    {
      x[2 * i] = 0.5 * standard_q[0][2 * i];
      x[2 * i + 1] = 0.5 * standard_q[0][2 * i + 1];
      x[2 * (npts + i)] = 0.5 + 0.5 * standard_q[0][2 * i];
      x[2 * (npts + i) + 1] = 0.5 * standard_q[0][2 * i + 1];
      x[2 * (2 * npts + i)] = 0.5 * standard_q[0][2 * i];
      x[2 * (2 * npts + i) + 1] = 0.5 + 0.5 * standard_q[0][2 * i + 1];
      x[2 * (3 * npts + i)] = 0.5 - 0.5 * standard_q[0][2 * i];
      x[2 * (3 * npts + i) + 1] = 0.5 - 0.5 * standard_q[0][2 * i + 1];
      w[i] = 0.25 * standard_q[1][i];
      w[npts + i] = 0.25 * standard_q[1][i];
      w[2 * npts + i] = 0.25 * standard_q[1][i];
      w[3 * npts + i] = 0.25 * standard_q[1][i];
    }
    return {std::move(x), std::move(w)};
  }
  case cell::type::tetrahedron:
  {
    const std::size_t npts = standard_q[0].size() / 3;
    std::vector<T> x(npts * 24);
    std::vector<T> w(npts * 8);
    for (std::size_t i = 0; i < npts; ++i)
    {
      x[3 * i] = 0.5 * standard_q[0][3 * i];
      x[3 * i + 1] = 0.5 * standard_q[0][3 * i + 1];
      x[3 * i + 2] = 0.5 * standard_q[0][3 * i + 2];
      x[3 * (i + npts)] = 1.0 - 0.5 * standard_q[0][3 * i]
                          - 0.5 * standard_q[0][3 * i + 1]
                          - 0.5 * standard_q[0][3 * i + 2];
      x[3 * (i + npts) + 1] = 0.5 * standard_q[0][3 * i];
      x[3 * (i + npts) + 2] = 0.5 * standard_q[0][3 * i + 2];
      x[3 * (i + 2 * npts)] = 0.5 * standard_q[0][3 * i];
      x[3 * (i + 2 * npts) + 1] = 1.0 - 0.5 * standard_q[0][3 * i]
                                  - 0.5 * standard_q[0][3 * i + 1]
                                  - 0.5 * standard_q[0][3 * i + 2];
      x[3 * (i + 2 * npts) + 2] = 0.5 * standard_q[0][3 * i + 1];
      x[3 * (i + 3 * npts)] = 0.5 * standard_q[0][3 * i + 1];
      x[3 * (i + 3 * npts) + 1] = 0.5 * standard_q[0][3 * i];
      x[3 * (i + 3 * npts) + 2] = 1.0 - 0.5 * standard_q[0][3 * i]
                                  - 0.5 * standard_q[0][3 * i + 1]
                                  - 0.5 * standard_q[0][3 * i + 2];
      x[3 * (i + 4 * npts)] = 0.5 - 0.5 * standard_q[0][3 * i + 1]
                              - 0.5 * standard_q[0][3 * i + 2];
      x[3 * (i + 4 * npts) + 1] = 0.5 * standard_q[0][3 * i + 2];
      x[3 * (i + 4 * npts) + 2]
          = 0.5 - 0.5 * standard_q[0][3 * i] - 0.5 * standard_q[0][3 * i + 2];
      x[3 * (i + 5 * npts)] = 0.5 * standard_q[0][3 * i]
                              + 0.5 * standard_q[0][3 * i + 1]
                              + 0.5 * standard_q[0][3 * i + 2];
      x[3 * (i + 5 * npts) + 1] = 0.5 - 0.5 * standard_q[0][3 * i + 1]
                                  - 0.5 * standard_q[0][3 * i + 2];
      x[3 * (i + 5 * npts) + 2] = 0.5 * standard_q[0][3 * i + 1];
      x[3 * (i + 6 * npts)] = 0.5 - 0.5 * standard_q[0][3 * i + 1]
                              - 0.5 * standard_q[0][3 * i + 2];
      x[3 * (i + 6 * npts) + 1] = 0.5 * standard_q[0][3 * i]
                                  + 0.5 * standard_q[0][3 * i + 1]
                                  + 0.5 * standard_q[0][3 * i + 2];
      x[3 * (i + 6 * npts) + 2]
          = 0.5 - 0.5 * standard_q[0][3 * i] - 0.5 * standard_q[0][3 * i + 1];
      x[3 * (i + 7 * npts)] = 0.5 * standard_q[0][3 * i + 2];
      x[3 * (i + 7 * npts) + 1] = 0.5 - 0.5 * standard_q[0][3 * i + 1]
                                  - 0.5 * standard_q[0][3 * i + 2];
      x[3 * (i + 7 * npts) + 2] = 0.5 * standard_q[0][3 * i]
                                  + 0.5 * standard_q[0][3 * i + 1]
                                  + 0.5 * standard_q[0][3 * i + 2];
      w[i] = 0.125 * standard_q[1][i];
      w[npts + i] = 0.125 * standard_q[1][i];
      w[2 * npts + i] = 0.125 * standard_q[1][i];
      w[3 * npts + i] = 0.125 * standard_q[1][i];
      w[4 * npts + i] = 0.125 * standard_q[1][i];
      w[5 * npts + i] = 0.125 * standard_q[1][i];
      w[6 * npts + i] = 0.125 * standard_q[1][i];
      w[7 * npts + i] = 0.125 * standard_q[1][i];
    }
    return {std::move(x), std::move(w)};
  }
  case cell::type::quadrilateral:
  {
    const std::size_t npts = standard_q[0].size() / 2;
    std::vector<T> x(npts * 8);
    std::vector<T> w(npts * 4);
    for (std::size_t i = 0; i < npts; ++i)
    {
      x[2 * i] = 0.5 * standard_q[0][2 * i];
      x[2 * i + 1] = 0.5 * standard_q[0][2 * i + 1];
      x[2 * (npts + i)] = 0.5 + 0.5 * standard_q[0][2 * i];
      x[2 * (npts + i) + 1] = 0.5 * standard_q[0][2 * i + 1];
      x[2 * (2 * npts + i)] = 0.5 * standard_q[0][2 * i];
      x[2 * (2 * npts + i) + 1] = 0.5 + 0.5 * standard_q[0][2 * i + 1];
      x[2 * (3 * npts + i)] = 0.5 + 0.5 * standard_q[0][2 * i];
      x[2 * (3 * npts + i) + 1] = 0.5 + 0.5 * standard_q[0][2 * i + 1];
      w[i] = 0.25 * standard_q[1][i];
      w[npts + i] = 0.25 * standard_q[1][i];
      w[2 * npts + i] = 0.25 * standard_q[1][i];
      w[3 * npts + i] = 0.25 * standard_q[1][i];
    }
    return {std::move(x), std::move(w)};
  }
  case cell::type::hexahedron:
  {
    const std::size_t npts = standard_q[0].size() / 3;
    std::vector<T> x(npts * 24);
    std::vector<T> w(npts * 8);
    for (std::size_t i = 0; i < npts; ++i)
    {
      x[3 * i] = 0.5 * standard_q[0][3 * i];
      x[3 * i + 1] = 0.5 * standard_q[0][3 * i + 1];
      x[3 * i + 2] = 0.5 * standard_q[0][3 * i + 2];
      x[3 * (npts + i)] = 0.5 + 0.5 * standard_q[0][3 * i];
      x[3 * (npts + i) + 1] = 0.5 * standard_q[0][3 * i + 1];
      x[3 * (npts + i) + 2] = 0.5 * standard_q[0][3 * i + 2];
      x[3 * (2 * npts + i)] = 0.5 * standard_q[0][3 * i];
      x[3 * (2 * npts + i) + 1] = 0.5 + 0.5 * standard_q[0][3 * i + 1];
      x[3 * (2 * npts + i) + 2] = 0.5 * standard_q[0][3 * i + 2];
      x[3 * (3 * npts + i)] = 0.5 + 0.5 * standard_q[0][3 * i];
      x[3 * (3 * npts + i) + 1] = 0.5 + 0.5 * standard_q[0][3 * i + 1];
      x[3 * (3 * npts + i) + 2] = 0.5 * standard_q[0][3 * i + 2];
      x[3 * (4 * npts + i)] = 0.5 * standard_q[0][3 * i];
      x[3 * (4 * npts + i) + 1] = 0.5 * standard_q[0][3 * i + 1];
      x[3 * (4 * npts + i) + 2] = 0.5 + 0.5 * standard_q[0][3 * i + 2];
      x[3 * (5 * npts + i)] = 0.5 + 0.5 * standard_q[0][3 * i];
      x[3 * (5 * npts + i) + 1] = 0.5 * standard_q[0][3 * i + 1];
      x[3 * (5 * npts + i) + 2] = 0.5 + 0.5 * standard_q[0][3 * i + 2];
      x[3 * (6 * npts + i)] = 0.5 * standard_q[0][3 * i];
      x[3 * (6 * npts + i) + 1] = 0.5 + 0.5 * standard_q[0][3 * i + 1];
      x[3 * (6 * npts + i) + 2] = 0.5 + 0.5 * standard_q[0][3 * i + 2];
      x[3 * (7 * npts + i)] = 0.5 + 0.5 * standard_q[0][3 * i];
      x[3 * (7 * npts + i) + 1] = 0.5 + 0.5 * standard_q[0][3 * i + 1];
      x[3 * (7 * npts + i) + 2] = 0.5 + 0.5 * standard_q[0][3 * i + 2];
      w[i] = 0.125 * standard_q[1][i];
      w[npts + i] = 0.125 * standard_q[1][i];
      w[2 * npts + i] = 0.125 * standard_q[1][i];
      w[3 * npts + i] = 0.125 * standard_q[1][i];
      w[4 * npts + i] = 0.125 * standard_q[1][i];
      w[5 * npts + i] = 0.125 * standard_q[1][i];
      w[6 * npts + i] = 0.125 * standard_q[1][i];
      w[7 * npts + i] = 0.125 * standard_q[1][i];
    }
    return {std::move(x), std::move(w)};
  }
  default:
    throw std::runtime_error("Macro quadrature not supported on this cell.");
  }
}
//-----------------------------------------------------------------------------
} // namespace
//-----------------------------------------------------------------------------
quadrature::type quadrature::get_default_rule(cell::type celltype, int m)
{
  if (celltype == cell::type::triangle)
  {
    if (m <= 1)
      return type::zienkiewicz_taylor;
    else if (m == 3)
      return type::gauss_jacobi;
    else if (m <= 6)
      return type::strang_fix;
    else if (m <= 30)
      return type::xiao_gimbutas;
    else
      return type::gauss_jacobi;
  }
  else if (celltype == cell::type::tetrahedron)
  {
    if (m <= 3)
      return type::zienkiewicz_taylor;
    else if (m <= 15)
      return type::xiao_gimbutas;
    else
      return type::gauss_jacobi;
  }
  else
    return type::gauss_jacobi;
}
//-----------------------------------------------------------------------------
quadrature::type quadrature::get_symmetric_rule(cell::type celltype, int m)
{
  switch (celltype)
  {
  case cell::type::interval:
  case cell::type::quadrilateral:
    return type::gauss_jacobi;
  case cell::type::triangle:
  {
    if (m <= 1)
    {
      return type::zienkiewicz_taylor;
    }
    if (m <= 6)
    {
      return type::strang_fix;
    }
    if (m <= 30)
    {
      return type::xiao_gimbutas;
    }
    if (m <= 84)
    {
      return type::worku_hicken_zingg;
    }
    throw std::runtime_error(
        "Symmetric triangle quadrature is only available through degree 84.");
  }
  default:
    throw std::runtime_error(
        "Symmetric quadrature is only supported on intervals, triangles and "
        "quadrilaterals.");
  }
}
//-----------------------------------------------------------------------------
template <std::floating_point T>
std::array<std::vector<T>, 2> quadrature::gauss_jacobi_rule(T a, int m)
{
  auto [pts, wts] = compute_gauss_jacobi_rule<T>(a, m);
  map_to_unit_interval<T>(pts, wts, a);
  return {std::move(pts), std::move(wts)};
}
//-----------------------------------------------------------------------------
template <std::floating_point T>
std::array<std::vector<T>, 2>
quadrature::make_quadrature(quadrature::type rule, cell::type celltype,
                            polyset::type polytype, int m)
{
  if (celltype == cell::type::point)
    return {cell::geometry<T>(celltype).first, std::vector<T>{1}};

  if (m < 0)
  {
    throw std::invalid_argument("Quadrature degree must be non-negative, got "
                                + std::to_string(m) + ".");
  }

  switch (polytype)
  {
  case polyset::type::standard:
    switch (rule)
    {
    case quadrature::type::Default:
      return make_quadrature<T>(get_default_rule(celltype, m), celltype,
                                polytype, m);
    case quadrature::type::gauss_jacobi:
      return make_gauss_jacobi_quadrature<T>(celltype, m);
    case quadrature::type::gll:
      return make_gll_quadrature<T>(celltype, m);
    case quadrature::type::xiao_gimbutas:
      return impl::make_xiao_gimbutas_quadrature<T>(celltype, m);
    case quadrature::type::worku_hicken_zingg:
      return impl::make_worku_hicken_zingg_quadrature<T>(celltype, m);
    case quadrature::type::witherden_vincent:
      return impl::make_witherden_vincent_quadrature<T>(celltype, m);
    case quadrature::type::zienkiewicz_taylor:
      return impl::make_zienkiewicz_taylor_quadrature<T>(celltype, m);
    case quadrature::type::keast:
      return impl::make_keast_quadrature<T>(celltype, m);
    case quadrature::type::strang_fix:
      return impl::make_strang_fix_quadrature<T>(celltype, m);
    default:
      throw std::runtime_error("Unknown quadrature rule");
    }
  case polyset::type::macroedge:
    return make_macroedge_quadrature<T>(rule, celltype, m);
  default:
    throw std::runtime_error("Unsupported polyset type");
  }
}
//-----------------------------------------------------------------------------
template <std::floating_point T>
std::vector<T> quadrature::get_gl_points(int m)
{
  std::vector<T> pts = compute_gauss_jacobi_points<T>(0, m);
  for (T& x : pts)
    x = 0.5 * (x + 1.0);
  return pts;
}
//-----------------------------------------------------------------------------
template <std::floating_point T>
std::vector<T> quadrature::get_gll_points(int m)
{
  return make_gll_line<T>(m)[0];
}
//-----------------------------------------------------------------------------
/// @cond DOXYGEN_SHOULD_SKIP_THIS
template std::array<std::vector<float>, 2>
quadrature::make_quadrature(quadrature::type, cell::type, polyset::type, int);
template std::array<std::vector<double>, 2>
quadrature::make_quadrature(quadrature::type, cell::type, polyset::type, int);

template std::vector<float> quadrature::get_gl_points(int);
template std::vector<double> quadrature::get_gl_points(int);

template std::vector<float> quadrature::get_gll_points(int);
template std::vector<double> quadrature::get_gll_points(int);

template std::array<std::vector<float>, 2> quadrature::gauss_jacobi_rule(float,
                                                                         int);
template std::array<std::vector<double>, 2>
quadrature::gauss_jacobi_rule(double, int);

template std::array<std::vector<float>, 2>
quadrature::impl::rec_jacobi(int, float, float);
template std::array<std::vector<double>, 2>
quadrature::impl::rec_jacobi(int, double, double);

template std::array<std::vector<float>, 2>
quadrature::impl::lobatto(std::span<const float>, std::span<const float>, float,
                          float);
template std::array<std::vector<double>, 2>
quadrature::impl::lobatto(std::span<const double>, std::span<const double>,
                          double, double);
/// @endcond
//-----------------------------------------------------------------------------
