// Copyright (c) 2020 Chris Richardson and Matthew Scroggs
// FEniCS Project
// SPDX-License-Identifier:    MIT

#pragma once

#include "cell.h"
#include <array>
#include <concepts>
#include <cstddef>
#include <vector>

/// Tabulated quadrature rules. Each family is defined in its own
/// quadrature-<name>.cpp file. This header is internal and is not
/// installed.
namespace basix::quadrature::impl
{

/// @brief Make a Strang-Fix quadrature rule on a reference cell.
/// @tparam T The floating point type.
/// @param[in] celltype Cell type.
/// @param[in] m Maximum degree of polynomial that the rule integrates
/// exactly.
/// @return Points (flattened row-major, shape `(num_points, tdim)`) and
/// weights.
template <std::floating_point T>
std::array<std::vector<T>, 2> make_strang_fix_quadrature(cell::type celltype,
                                                         std::size_t m);

/// @brief Make a Zienkiewicz-Taylor quadrature rule on a reference cell.
/// @tparam T The floating point type.
/// @param[in] celltype Cell type.
/// @param[in] m Maximum degree of polynomial that the rule integrates
/// exactly.
/// @return Points (flattened row-major, shape `(num_points, tdim)`) and
/// weights.
template <std::floating_point T>
std::array<std::vector<T>, 2>
make_zienkiewicz_taylor_quadrature(cell::type celltype, std::size_t m);

/// @brief Make a Keast quadrature rule on a reference cell.
/// @tparam T The floating point type.
/// @param[in] celltype Cell type.
/// @param[in] m Maximum degree of polynomial that the rule integrates
/// exactly.
/// @return Points (flattened row-major, shape `(num_points, tdim)`) and
/// weights.
template <std::floating_point T>
std::array<std::vector<T>, 2> make_keast_quadrature(cell::type celltype,
                                                    std::size_t m);

/// @brief Make a Xiao-Gimbutas quadrature rule on a reference cell.
/// @tparam T The floating point type.
/// @param[in] celltype Cell type.
/// @param[in] m Maximum degree of polynomial that the rule integrates
/// exactly.
/// @return Points (flattened row-major, shape `(num_points, tdim)`) and
/// weights.
template <std::floating_point T>
std::array<std::vector<T>, 2> make_xiao_gimbutas_quadrature(cell::type celltype,
                                                            int m);

/// @brief Make a Worku-Hicken-Zingg quadrature rule on a reference cell.
/// @tparam T The floating point type.
/// @param[in] celltype Cell type.
/// @param[in] m Maximum degree of polynomial that the rule integrates
/// exactly.
/// @return Points (flattened row-major, shape `(num_points, tdim)`) and
/// weights.
template <std::floating_point T>
std::array<std::vector<T>, 2>
make_worku_hicken_zingg_quadrature(cell::type celltype, int m);

} // namespace basix::quadrature::impl
