// Copyright (c) 2020 Chris Richardson & Matthew Scroggs
// FEniCS Project
// SPDX-License-Identifier:    MIT

#pragma once

#include "cell.h"
#include "maps.h"
#include "mdspan.hpp"
#include "polyset.h"
#include <array>
#include <concepts>
#include <cstddef>
#include <map>
#include <optional>
#include <utility>
#include <vector>

///
/// @brief Functions to compute the DOF transformations (rotations and
/// reflections of entity DOFs) needed by a finite element under a
/// change of entity orientation.
namespace basix::doftransforms
{
/// @brief Compute the entity DOF transformations for an element.
///
/// @param[in] cell_type The cell type
/// @param[in] x Interpolation points for the element. Indices are
/// (tdim, entity index, point index, dim)
/// @param[in] M Interpolation matrix for the element. Indices are
/// (tdim, entity index, dof, vs, point_index, derivative)
/// @param[in] coeffs The coefficients that define the basis functions
/// of the element in terms of the orthonormal basis. Shape is
/// (number of basis functions of the element, dim(Legendre
/// polynomials))
/// @param[in] degree The embedded superdegree of the element (the
/// lowest degree `n` such that the element's polynomial set is a
/// subspace of a Lagrange element of degree `n`)
/// @param[in] vs The value size of the element
/// @param[in] map_type The map type used by the element
/// @param[in] ptype The polyset type used by the element
/// @return Entity transformations. For each cell, the shape is
/// (ntransformation, ndofs, ndofs)
template <std::floating_point T>
std::map<cell::type, std::pair<std::vector<T>, std::array<std::size_t, 3>>>
compute_entity_transformations(
    cell::type cell_type,
    const std::array<
        std::vector<md::mdspan<const T, md::dextents<std::size_t, 2>>>, 4>& x,
    std::array<std::vector<md::mdspan<const T, md::dextents<std::size_t, 4>>>,
               4>
        M,
    md::mdspan<const T, md::dextents<std::size_t, 2>> coeffs, int degree,
    std::size_t vs, maps::type map_type, polyset::type ptype);

/// @brief Permutations represented by entity DOF transformations.
///
/// A matrix is accepted if each row's minimum, maximum and sum are
/// within `tol` of 0, 1 and 1, and no two rows have their maximum in
/// the same column.
///
/// @param[in] transformations Entity transformations, as returned by
/// compute_entity_transformations().
/// @param[in] tol Tolerance.
/// @return For each cell type, one permutation per transformation, with
/// `perm[row]` the column of the maximum of `row`. `std::nullopt` if
/// any matrix is not accepted.
template <std::floating_point T>
std::optional<std::map<cell::type, std::vector<std::vector<std::size_t>>>>
as_permutations(
    const std::map<cell::type,
                   std::pair<std::vector<T>, std::array<std::size_t, 3>>>&
        transformations,
    T tol);

/// @brief Entity DOF transformations of permutations.
/// @param[in] perms Permutations for each sub-entity type. Transformation
/// `i` of `type` is the matrix `P` with `P(row, perms[type][i][row]) = 1`
/// and zeros elsewhere.
/// @return Permutations for each sub-entity type, or `std::nullopt` if
/// any matrix is not accepted. `(*result)[type][i][row]` is the column
/// index of the largest entry in row `row` of transformation `i` of `type`.
template <std::floating_point T>
std::map<cell::type, std::pair<std::vector<T>, std::array<std::size_t, 3>>>
permutation_matrices(
    const std::map<cell::type, std::vector<std::vector<std::size_t>>>& perms);

} // namespace basix::doftransforms
