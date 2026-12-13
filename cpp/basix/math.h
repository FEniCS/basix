// Copyright (C) 2021-2024 Igor Baratta and Garth N. Wells
//
// This file is part of Basix (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    MIT

#pragma once

#include "types.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <format>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

extern "C"
{
  void ssyevd_(char* jobz, char* uplo, int* n, float* a, int* lda, float* w,
               float* work, int* lwork, int* iwork, int* liwork, int* info);
  void dsyevd_(char* jobz, char* uplo, int* n, double* a, int* lda, double* w,
               double* work, int* lwork, int* iwork, int* liwork, int* info);

  void sgesv_(int* N, int* NRHS, float* A, int* LDA, int* IPIV, float* B,
              int* LDB, int* INFO);
  void dgesv_(int* N, int* NRHS, double* A, int* LDA, int* IPIV, double* B,
              int* LDB, int* INFO);

  void sgemm_(char* transa, char* transb, int* m, int* n, int* k, float* alpha,
              float* a, int* lda, float* b, int* ldb, float* beta, float* c,
              int* ldc);
  void dgemm_(char* transa, char* transb, int* m, int* n, int* k, double* alpha,
              double* a, int* lda, double* b, int* ldb, double* beta, double* c,
              int* ldc);

  int sgetrf_(const int* m, const int* n, float* a, const int* lda, int* lpiv,
              int* info);
  int dgetrf_(const int* m, const int* n, double* a, const int* lda, int* lpiv,
              int* info);
}

/// @brief Mathematical functions.
///
/// @note Functions in this namespace are designed to be called multiple
/// times at runtime, so their performance is critical.
namespace basix::math
{
namespace impl
{
/// @brief Binomial coefficient \f$\binom{n}{k}\f$, in floating point.
///
/// Uses the symmetry \f$\binom{n}{k} = \binom{n}{n - k}\f$ to take
/// \f$m = \min(k, n - k)\f$ steps. Each step divides, so that every
/// intermediate value represents \f$\binom{n - m + i}{i}\f$. The result
/// is exact while each product \f$i\binom{n - m + i}{i}\f$ is at most
/// \f$2^{53}\f$. Larger products are subject to rounding and may
/// overflow the floating-point range.
/// @param[in] n Number of items.
/// @param[in] k Number chosen, \f$0 \le k \le n\f$.
/// @return \f$\binom{n}{k}\f$.
constexpr double binomial(int n, int k)
{
  assert(0 <= k and k <= n);
  const int m = std::min(k, n - k);
  double out = 1;
  for (int i = 1; i <= m; ++i)
    out = out * (n - m + i) / i;
  return out;
}

/// @brief Compute C = alpha A * B  + beta C using BLAS (GEMM).
/// @param[in] A Input matrix.
/// @param[in] Ashape Shape of `A`.
/// @param[in] B Input matrix.
/// @param[in] Bshape Shape of `B`.
/// @param[in,out] C Output matrix, size `Ashape[0] * Bshape[1]`. Read
/// when `beta != 0`.
/// @param[in] alpha Scalar multiplying `A * B`.
/// @param[in] beta Scalar multiplying the existing contents of `C`.
template <std::floating_point T>
void dot_blas(std::span<const T> A, std::array<std::size_t, 2> Ashape,
              std::span<const T> B, std::array<std::size_t, 2> Bshape,
              std::span<T> C, T alpha = 1, T beta = 0)
{
  static_assert(std::is_same_v<T, float> or std::is_same_v<T, double>);

  assert(Ashape[1] == Bshape[0]);
  assert(C.size() == Ashape[0] * Bshape[1]);

  int M = Ashape[0];
  int N = Bshape[1];
  int K = Ashape[1];

  int lda = K;
  int ldb = N;
  int ldc = N;
  char trans = 'N';
  if constexpr (std::is_same_v<T, float>)
  {
    sgemm_(&trans, &trans, &N, &M, &K, &alpha, const_cast<T*>(B.data()), &ldb,
           const_cast<T*>(A.data()), &lda, &beta, C.data(), &ldc);
  }
  else if constexpr (std::is_same_v<T, double>)
  {
    dgemm_(&trans, &trans, &N, &M, &K, &alpha, const_cast<T*>(B.data()), &ldb,
           const_cast<T*>(A.data()), &lda, &beta, C.data(), &ldc);
  }
}

} // namespace impl

/// @brief Compute the outer product of vectors `u` and `v`.
/// @param u The first vector.
/// @param v The second vector.
/// @return The outer product. The type will be the same as `u`.
template <typename U, typename V>
std::pair<std::vector<typename U::value_type>, std::array<std::size_t, 2>>
outer(const U& u, const V& v)
{
  std::vector<typename U::value_type> result(u.size() * v.size());
  for (std::size_t i = 0; i < u.size(); ++i)
    for (std::size_t j = 0; j < v.size(); ++j)
      result[i * v.size() + j] = u[i] * v[j];
  return {std::move(result), {u.size(), v.size()}};
}

/// @brief Compute the cross product u x v.
/// @param u The first vector. It must have size 3.
/// @param v The second vector. It must have size 3.
/// @return The cross product `u x v`. The type will be the same as `u`.
template <typename U, typename V>
std::array<typename U::value_type, 3> cross(const U& u, const V& v)
{
  assert(u.size() == 3);
  assert(v.size() == 3);
  return {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
          u[0] * v[1] - u[1] * v[0]};
}

/// @brief Compute the eigenvalues and eigenvectors of a square
/// symmetric matrix A.
/// @param[in] A Input matrix, row-major storage.
/// @param[in] n Number of rows.
/// @return Eigenvalues (0) and eigenvectors (1). The eigenvector array
/// uses column-major storage, with each column being an eigenvector.
/// @pre The matrix `A` must be symmetric.
template <std::floating_point T>
std::pair<std::vector<T>, std::vector<T>> eigh(std::span<const T> A,
                                               std::size_t n)
{
  if (A.size() != n * n)
    throw std::runtime_error("Matrix A must be n x n for eigh.");

  // Copy A
  std::vector<T> M(A.begin(), A.end());

  // Allocate storage for eigenvalues
  std::vector<T> w(n, 0);

  int N = n;
  char jobz = 'V'; // Compute eigenvalues and eigenvectors
  char uplo = 'L'; // Lower
  int ldA = n;
  int lwork = -1;
  int liwork = -1;
  int info;
  std::vector<T> work(1);
  std::vector<int> iwork(1);

  // Query optimal workspace size
  if constexpr (std::is_same_v<T, float>)
  {
    ssyevd_(&jobz, &uplo, &N, M.data(), &ldA, w.data(), work.data(), &lwork,
            iwork.data(), &liwork, &info);
  }
  else if constexpr (std::is_same_v<T, double>)
  {
    dsyevd_(&jobz, &uplo, &N, M.data(), &ldA, w.data(), work.data(), &lwork,
            iwork.data(), &liwork, &info);
  }

  if (info != 0)
    throw std::runtime_error("Could not find workspace size for syevd.");

  // Solve eigen problem
  work.resize(work[0]);
  iwork.resize(iwork[0]);
  lwork = work.size();
  liwork = iwork.size();
  if constexpr (std::is_same_v<T, float>)
  {
    ssyevd_(&jobz, &uplo, &N, M.data(), &ldA, w.data(), work.data(), &lwork,
            iwork.data(), &liwork, &info);
  }
  else if constexpr (std::is_same_v<T, double>)
  {
    dsyevd_(&jobz, &uplo, &N, M.data(), &ldA, w.data(), work.data(), &lwork,
            iwork.data(), &liwork, &info);
  }
  if (info != 0)
    throw std::runtime_error("Eigenvalue computation did not converge.");

  return {std::move(w), std::move(M)};
}

/// @brief Solve A X = B.
/// @param[in] A The matrix.
/// @param[in] B Right-hand side matrix/vector.
/// @return A^{-1} B.
template <std::floating_point T>
std::vector<T> solve(md::mdspan<const T, md::dextents<std::size_t, 2>> A,
                     md::mdspan<const T, md::dextents<std::size_t, 2>> B)
{
  if (A.extent(0) != A.extent(1))
    throw std::runtime_error("Matrix A must be square to solve A X = B.");
  if (A.extent(0) != B.extent(0))
  {
    throw std::runtime_error("Matrix A and matrix B must have the same "
                             "number of rows to solve A X = B.");
  }

  // Copy A and B to column-major storage
  using cmmdspan2_t
      = md::mdspan<T, md::dextents<std::size_t, 2>, md::layout_left>;
  std::vector<T> Ab(A.size()), Bb(B.size());
  cmmdspan2_t _A(Ab.data(), A.extents()), _B(Bb.data(), B.extents());
  for (std::size_t i = 0; i < A.extent(0); ++i)
    for (std::size_t j = 0; j < A.extent(1); ++j)
      _A[i, j] = A[i, j];
  for (std::size_t i = 0; i < B.extent(0); ++i)
    for (std::size_t j = 0; j < B.extent(1); ++j)
      _B[i, j] = B[i, j];

  int N = _A.extent(0);
  int nrhs = _B.extent(1);
  int lda = _A.extent(0);
  int ldb = _B.extent(0);

  // Pivot indices that define the permutation matrix for the LU solver
  std::vector<int> piv(N);
  int info;
  if constexpr (std::is_same_v<T, float>)
    sgesv_(&N, &nrhs, Ab.data(), &lda, piv.data(), Bb.data(), &ldb, &info);
  else if constexpr (std::is_same_v<T, double>)
    dgesv_(&N, &nrhs, Ab.data(), &lda, piv.data(), Bb.data(), &ldb, &info);
  if (info != 0)
    throw std::runtime_error(std::format("Call to dgesv failed: {}", info));

  // Copy result to row-major storage
  std::vector<T> rb(_B.extent(0) * _B.extent(1));
  md::mdspan<T, md::dextents<std::size_t, 2>> r(rb.data(), _B.extents());
  for (std::size_t i = 0; i < _B.extent(0); ++i)
    for (std::size_t j = 0; j < _B.extent(1); ++j)
      r[i, j] = _B[i, j];

  return rb;
}

/// @brief Check if A is a singular matrix.
/// @param[in] A The matrix.
/// @return A bool indicating if the matrix is singular.
template <std::floating_point T>
bool is_singular(md::mdspan<const T, md::dextents<std::size_t, 2>> A)
{
  if (A.extent(0) != A.extent(1))
  {
    throw std::runtime_error(
        "Matrix A must be square to test for singularity.");
  }

  // Copy to column major matrix
  std::vector<T> Ab(A.size());
  md::mdspan<T, md::dextents<std::size_t, 2>, md::layout_left> _A(Ab.data(),
                                                                  A.extents());
  for (std::size_t i = 0; i < A.extent(0); ++i)
    for (std::size_t j = 0; j < A.extent(1); ++j)
      _A[i, j] = A[i, j];

  std::vector<T> B(A.extent(0), 1);
  int N = _A.extent(0);
  int nrhs = 1;
  int lda = _A.extent(0);
  int ldb = B.size();

  // Pivot indices that define the permutation matrix for the LU solver
  std::vector<int> piv(N);
  int info;
  if constexpr (std::is_same_v<T, float>)
    sgesv_(&N, &nrhs, Ab.data(), &lda, piv.data(), B.data(), &ldb, &info);
  else if constexpr (std::is_same_v<T, double>)
    dgesv_(&N, &nrhs, Ab.data(), &lda, piv.data(), B.data(), &ldb, &info);

  if (info < 0)
  {
    throw std::runtime_error(
        std::format("dgesv failed due to invalid value: {}", info));
  }
  else if (info > 0)
    return true;
  else
    return false;
}

/// @brief Compute the LU decomposition of the transpose of a square
/// matrix A.
/// @param[in,out] A The matrix.
/// @return The LU permutation, in prepared format (see
/// precompute::prepare_permutation).
template <std::floating_point T>
std::vector<std::size_t>
transpose_lu(std::pair<std::vector<T>, std::array<std::size_t, 2>>& A)
{
  std::size_t dim = A.second[0];
  if (dim != A.second[1])
    throw std::runtime_error("Matrix A must be square for transpose_lu.");
  int N = dim;
  int info;
  std::vector<int> lu_perm(dim);

  // Comput LU decomposition of M
  if constexpr (std::is_same_v<T, float>)
    sgetrf_(&N, &N, A.first.data(), &N, lu_perm.data(), &info);
  else if constexpr (std::is_same_v<T, double>)
    dgetrf_(&N, &N, A.first.data(), &N, lu_perm.data(), &info);

  if (info != 0)
  {
    throw std::runtime_error(std::format("LU decomposition failed: {}", info));
  }

  std::vector<std::size_t> perm(dim);
  for (std::size_t i = 0; i < dim; ++i)
    perm[i] = static_cast<std::size_t>(lu_perm[i] - 1);

  return perm;
}

/// @brief Compute C = alpha A * B + beta C
/// @param[in] A Input matrix
/// @param[in] B Input matrix
/// @param[in,out] C Matrix to accumulate into (read when `beta != 0`).
/// Must be sized correctly before calling this function.
/// @param[in] alpha Scalar multiplying `A * B`.
/// @param[in] beta Scalar multiplying the existing contents of `C`.
template <typename U, typename V, typename W>
void dot(const U& A, const V& B, W&& C,
         typename std::decay_t<U>::value_type alpha = 1,
         typename std::decay_t<U>::value_type beta = 0)
{
  using T = typename std::decay_t<U>::value_type;

  if (A.extent(1) != B.extent(0))
  {
    throw std::runtime_error("Matrix dimension mismatch: A.extent(1) != "
                             "B.extent(0) in dot(A, B, C).");
  }
  if (C.extent(0) != A.extent(0) or C.extent(1) != B.extent(1))
  {
    throw std::runtime_error("Output matrix C has the wrong shape in "
                             "dot(A, B, C).");
  }
  if (A.extent(0) * B.extent(1) * A.extent(1) < 256)
  {
    for (std::size_t i = 0; i < A.extent(0); ++i)
    {
      for (std::size_t j = 0; j < B.extent(1); ++j)
      {
        T C0 = C[i, j];
        C[i, j] = 0;
        T& _C = C[i, j];
        for (std::size_t k = 0; k < A.extent(1); ++k)
          _C += A[i, k] * B[k, j];
        _C = alpha * _C + beta * C0;
      }
    }
  }
  else
  {
    static_assert(std::is_same_v<typename std::decay_t<U>::layout_type,
                                 md::layout_right>);
    static_assert(std::is_same_v<typename std::decay_t<V>::layout_type,
                                 md::layout_right>);
    static_assert(std::is_same_v<typename std::decay_t<W>::layout_type,
                                 md::layout_right>);
    static_assert(std::is_same_v<typename std::decay_t<V>::value_type, T>);
    static_assert(std::is_same_v<typename std::decay_t<W>::value_type, T>);
    impl::dot_blas<T>(
        std::span(A.data_handle(), A.size()), {A.extent(0), A.extent(1)},
        std::span(B.data_handle(), B.size()), {B.extent(0), B.extent(1)},
        std::span(C.data_handle(), C.size()), alpha, beta);
  }
}

/// @brief Build an identity matrix.
/// @param[in] n The number of rows/columns.
/// @return Identity matrix using row-major storage.
template <std::floating_point T>
std::vector<T> eye(std::size_t n)
{
  std::vector<T> I(n * n, 0);
  md::mdspan<T, md::dextents<std::size_t, 2>> Iview(I.data(), n, n);
  for (std::size_t i = 0; i < n; ++i)
    Iview[i, i] = 1;
  return I;
}

/// @brief Orthonormalise the rows of a matrix (in place).
/// @param[in,out] wcoeffs The matrix, orthonormalised on exit.
/// @param[in] start The row to start from. The rows before this should
/// already be orthonormal.
template <std::floating_point T>
void orthogonalise(md::mdspan<T, md::dextents<std::size_t, 2>> wcoeffs,
                   std::size_t start = 0)
{
  using mdspan2_t = md::mdspan<T, md::dextents<std::size_t, 2>>;
  using cmdspan2_t = md::mdspan<const T, md::dextents<std::size_t, 2>>;

  const std::size_t ndofs = wcoeffs.extent(0);
  const std::size_t psize = wcoeffs.extent(1);

  // Classical Gram-Schmidt: after normalising row i, its projection onto
  // every later row is subtracted. Rather than looping over each row j,
  // the projection coefficients for all remaining rows are computed as a
  // single matrix-vector product, and the subtraction as a single rank-1
  // update, both via BLAS (math::dot).
  std::vector<T> a_vec;
  std::vector<T> update;
  for (std::size_t i = start; i < ndofs; ++i)
  {
    T norm = 0;
    for (std::size_t k = 0; k < psize; ++k)
      norm += wcoeffs[i, k] * wcoeffs[i, k];

    norm = std::sqrt(norm);
    if (norm < 2 * std::numeric_limits<T>::epsilon())
    {
      throw std::runtime_error("Cannot orthogonalise the rows of a matrix "
                               "with incomplete row rank");
    }

    for (std::size_t k = 0; k < psize; ++k)
      wcoeffs[i, k] /= norm;

    const std::size_t nrem = ndofs - i - 1;
    if (nrem == 0)
      continue;

    // Row i viewed as a (psize, 1) column and a (1, psize) row (both are
    // just the same contiguous length-psize data), and the remaining
    // rows viewed as an (nrem, psize) block.
    cmdspan2_t row_col(&wcoeffs[i, 0], psize, 1);
    cmdspan2_t row_row(&wcoeffs[i, 0], 1, psize);
    cmdspan2_t tail(&wcoeffs[i + 1, 0], nrem, psize);

    // a = tail * row_i
    a_vec.resize(nrem);
    mdspan2_t a_view(a_vec.data(), nrem, 1);
    dot(tail, row_col, a_view);

    // update = a * row_i^T
    update.resize(nrem * psize);
    mdspan2_t update_view(update.data(), nrem, psize);
    dot(cmdspan2_t(a_vec.data(), nrem, 1), row_row, update_view);

    mdspan2_t tail_mut(&wcoeffs[i + 1, 0], nrem, psize);
    for (std::size_t j = 0; j < nrem; ++j)
      for (std::size_t k = 0; k < psize; ++k)
        tail_mut[j, k] -= update_view[j, k];
  }
}
} // namespace basix::math
