# Copyright (c) 2020 Chris Richardson
# FEniCS Project
# SPDX-License-Identifier: MIT

import itertools
import math

import numpy as np
import pytest

import basix


@pytest.mark.parametrize("order", [1, 2, 3])
def test_quad(order):
    Lpts, Lwts = basix.make_quadrature(basix.CellType.interval, 2 * order + 1)
    Qwts = []
    Qpts = []
    for p, u in zip(Lpts, Lwts):
        for q, v in zip(Lpts, Lwts):
            Qpts.append([p[0], q[0]])
            Qwts.append(u * v)
    Qpts = np.array(Qpts)
    basis = basix.polynomials.tabulate_polynomial_set(
        basix.CellType.quadrilateral, basix.PolysetType.standard, order, 0, Qpts
    )[0]
    ndofs = basis.shape[0]

    mat = (basis * Qwts) @ basis.T

    assert np.allclose(mat, np.eye(ndofs))


@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_pyramid(order):
    Lpts, Lwts = basix.make_quadrature(basix.CellType.interval, 4 * order + 2)
    Qwts = []
    Qpts = []
    for p, u in zip(Lpts, Lwts):
        for q, v in zip(Lpts, Lwts):
            for r, w in zip(Lpts, Lwts):
                sc = 1.0 - r[0]
                Qpts.append([p[0] * sc, q[0] * sc, r[0]])
                Qwts.append(u * v * sc * sc * w)
    Qpts = np.array(Qpts)
    basis = basix.polynomials.tabulate_polynomial_set(
        basix.CellType.pyramid, basix.PolysetType.standard, order, 0, Qpts
    )[0]
    ndofs = basis.shape[0]

    mat = (basis * Qwts) @ basis.T

    assert np.allclose(mat, np.eye(ndofs))


@pytest.mark.parametrize("order", [1, 2, 3])
def test_hex(order):
    Lpts, Lwts = basix.make_quadrature(basix.CellType.interval, 2 * order + 1)
    Qwts = []
    Qpts = []
    for p, u in zip(Lpts, Lwts):
        for q, v in zip(Lpts, Lwts):
            for r, w in zip(Lpts, Lwts):
                Qpts.append([p[0], q[0], r[0]])
                Qwts.append(u * v * w)
    Qpts = np.array(Qpts)
    basis = basix.polynomials.tabulate_polynomial_set(
        basix.CellType.hexahedron, basix.PolysetType.standard, order, 0, Qpts
    )[0]
    ndofs = basis.shape[0]

    mat = (basis * Qwts) @ basis.T

    assert np.allclose(mat, np.eye(ndofs))


@pytest.mark.parametrize("order", [1, 2, 3])
def test_prism(order):
    Tpts, Twts = basix.make_quadrature(basix.CellType.triangle, 2 * order + 1)
    Lpts, Lwts = basix.make_quadrature(basix.CellType.interval, 2 * order + 1)
    Qwts = []
    Qpts = []
    for p, u in zip(Tpts, Twts):
        for q, v in zip(Lpts, Lwts):
            Qpts.append([p[0], p[1], q[0]])
            Qwts.append(u * v)
    Qpts = np.array(Qpts)
    basis = basix.polynomials.tabulate_polynomial_set(
        basix.CellType.prism, basix.PolysetType.standard, order, 0, Qpts
    )[0]
    ndofs = basis.shape[0]

    mat = (basis * Qwts) @ basis.T

    assert np.allclose(mat, np.eye(ndofs))


@pytest.mark.parametrize(
    "cell_type",
    [
        basix.CellType.interval,
        basix.CellType.triangle,
        basix.CellType.quadrilateral,
        basix.CellType.tetrahedron,
        basix.CellType.hexahedron,
        basix.CellType.prism,
        basix.CellType.pyramid,
    ],
)
@pytest.mark.parametrize("order", [0, 1, 2, 3, 4])
def test_standard(cell_type, order):
    Qpts, Qwts = basix.make_quadrature(cell_type, 2 * order + 1)
    basis = basix.polynomials.tabulate_polynomial_set(
        cell_type, basix.PolysetType.standard, order, 0, Qpts
    )[0]

    ndofs = basis.shape[0]
    mat = (basis * Qwts) @ basis.T

    assert np.allclose(mat, np.eye(ndofs))


@pytest.mark.parametrize(
    "cell_type",
    [
        basix.CellType.interval,
        basix.CellType.triangle,
        basix.CellType.tetrahedron,
        basix.CellType.quadrilateral,
        basix.CellType.hexahedron,
    ],
)
@pytest.mark.parametrize("order", [0, 1, 2, 3, 4])
def test_macroedge(cell_type, order):
    if cell_type == basix.CellType.triangle and order > 2:
        pytest.xfail("Degree > 2 edge macro polysets not implemented on triangles.")
    if cell_type == basix.CellType.tetrahedron and order > 1:
        pytest.xfail("Degree > 1 edge macro polysets not implemented on tetrahedra.")

    Qpts, Qwts = basix.make_quadrature(
        cell_type, 2 * order + 1, polyset_type=basix.PolysetType.macroedge
    )
    basis = basix.polynomials.tabulate_polynomial_set(
        cell_type, basix.PolysetType.macroedge, order, 0, Qpts
    )[0]

    ndofs = basis.shape[0]
    mat = (basis * Qwts) @ basis.T
    assert np.allclose(mat, np.eye(ndofs))


@pytest.mark.parametrize("cell_type", [basix.CellType.interval, basix.CellType.quadrilateral])
@pytest.mark.parametrize("order", [9, 12])
def test_macroedge_high_degree(cell_type, order):
    """Macroedge polysets are orthonormal at degrees where C(2n + 1 - k, n - k) overflows an int."""
    Qpts, Qwts = basix.make_quadrature(
        cell_type, 2 * order + 1, polyset_type=basix.PolysetType.macroedge
    )
    basis = basix.polynomials.tabulate_polynomial_set(
        cell_type, basix.PolysetType.macroedge, order, 0, Qpts
    )[0]
    mat = (basis * Qwts) @ basis.T
    assert np.allclose(mat, np.eye(basis.shape[0]))


@pytest.mark.parametrize(
    "cell_type",
    [basix.CellType.interval, basix.CellType.quadrilateral, basix.CellType.hexahedron],
)
@pytest.mark.parametrize("order", [1, 2, 3])
def test_macroedge_derivatives(cell_type, order):
    """Macroedge polyset derivatives give an exact Taylor expansion on each sub-cell.

    On a sub-cell each function is a polynomial of degree at most order in each
    variable, so its Taylor expansion about one point of the sub-cell is exact
    at any other point of it.
    """
    tdim = len(basix.geometry(cell_type)[0])
    rng = np.random.default_rng(0)
    corners = np.array(list(itertools.product([0.0, 0.5], repeat=tdim)))
    x = corners + 0.5 * rng.random(corners.shape)
    y = corners + 0.5 * rng.random(corners.shape)
    derivs = basix.polynomials.tabulate_polynomial_set(
        cell_type, basix.PolysetType.macroedge, order, tdim * order, x
    )
    values = basix.polynomials.tabulate_polynomial_set(
        cell_type, basix.PolysetType.macroedge, order, 0, y
    )[0]
    taylor = np.zeros_like(values)
    for alpha in itertools.product(range(order + 1), repeat=tdim):
        weight = np.prod(
            [(y[:, i] - x[:, i]) ** a / math.factorial(a) for i, a in enumerate(alpha)], axis=0
        )
        taylor += derivs[basix.index(*alpha)] * weight
    assert np.allclose(taylor, values, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("order", [1, 2])
def test_macroedge_high_derivative_order(order):
    """Macroedge derivatives above the degree are zero where C(d, d/2) overflows a double."""
    pts = np.array([[0.1], [0.3], [0.7], [0.9]])
    tab = basix.polynomials.tabulate_polynomial_set(
        basix.CellType.interval, basix.PolysetType.macroedge, order, 1030, pts
    )
    assert np.all(tab[order + 1 :] == 0)
