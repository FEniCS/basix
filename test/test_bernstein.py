# Copyright (c) 2022 Matthew Scroggs
# FEniCS Project
# SPDX-License-Identifier: MIT

from functools import cache

import numpy as np
import pytest
import sympy

import basix

from .utils import cached_create_element, cached_create_lattice

x = sympy.Symbol("x")
y = sympy.Symbol("y")
z = sympy.Symbol("z")


@cache
def _bernstein_tab(celltype, degree):
    pts = cached_create_lattice(celltype, 6, basix.LatticeType.equispaced, True)
    return basix.tabulate_polynomials(basix.PolynomialType.bernstein, celltype, degree, pts)


def get_bernstein_polynomials(celltype, degree):
    if celltype == basix.CellType.interval:
        if degree == 1:
            return [1 - x, x]
        if degree == 2:
            return [(1 - x) ** 2, x * (2 - 2 * x), x**2]
        if degree == 3:
            return [(1 - x) ** 3, 3 * x * (1 - x) ** 2, x**2 * (3 - 3 * x), x**3]
    if celltype == basix.CellType.triangle:
        if degree == 1:
            return [1 - x - y, x, y]
        if degree == 2:
            return [
                (1 - x - y) ** 2,
                2 * x * (1 - x - y),
                x**2,
                2 * y * (1 - x - y),
                2 * x * y,
                y**2,
            ]
        if degree == 3:
            return [
                (1 - x - y) ** 3,
                3 * x * (1 - x - y) ** 2,
                3 * x**2 * (1 - x - y),
                x**3,
                3 * y * (1 - x - y) ** 2,
                6 * x * y * (1 - x - y),
                3 * x**2 * y,
                3 * y**2 * (1 - x - y),
                3 * x * y**2,
                y**3,
            ]
    if celltype == basix.CellType.tetrahedron:
        if degree == 1:
            return [-x - y - z + 1, x, y, z]
        if degree == 2:
            return [
                (-x - y - z + 1) ** 2,
                x * (-2 * x - 2 * y - 2 * z + 2),
                x**2,
                y * (-2 * x - 2 * y - 2 * z + 2),
                2 * x * y,
                y**2,
                z * (-2 * x - 2 * y - 2 * z + 2),
                2 * x * z,
                2 * y * z,
                z**2,
            ]
        if degree == 3:
            return [
                (-x - y - z + 1) ** 3,
                3 * x * (-x - y - z + 1) ** 2,
                x**2 * (-3 * x - 3 * y - 3 * z + 3),
                x**3,
                3 * y * (-x - y - z + 1) ** 2,
                x * y * (-6 * x - 6 * y - 6 * z + 6),
                3 * x**2 * y,
                y**2 * (-3 * x - 3 * y - 3 * z + 3),
                3 * x * y**2,
                y**3,
                3 * z * (-x - y - z + 1) ** 2,
                x * z * (-6 * x - 6 * y - 6 * z + 6),
                3 * x**2 * z,
                y * z * (-6 * x - 6 * y - 6 * z + 6),
                6 * x * y * z,
                3 * y**2 * z,
                z**2 * (-3 * x - 3 * y - 3 * z + 3),
                3 * x * z**2,
                3 * y * z**2,
                z**3,
            ]

    raise NotImplementedError()


def get_bernstein_polynomials_entity_order(celltype, degree):
    if celltype == basix.CellType.interval:
        if degree == 1:
            return [1 - x, x]
        if degree == 2:
            return [(1 - x) ** 2, x**2, x * (2 - 2 * x)]
        if degree == 3:
            return [(1 - x) ** 3, x**3, 3 * x * (1 - x) ** 2, x**2 * (3 - 3 * x)]

    if celltype == basix.CellType.triangle:
        if degree == 1:
            return [1 - x - y, x, y]
        if degree == 2:
            return [
                (1 - x - y) ** 2,
                x**2,
                y**2,
                2 * x * y,
                2 * y * (1 - x - y),
                2 * x * (1 - x - y),
            ]
        if degree == 3:
            return [
                (1 - x - y) ** 3,
                x**3,
                y**3,
                3 * x**2 * y,
                3 * x * y**2,
                3 * y * (1 - x - y) ** 2,
                3 * y**2 * (1 - x - y),
                3 * x * (1 - x - y) ** 2,
                3 * x**2 * (1 - x - y),
                6 * x * y * (1 - x - y),
            ]
    raise NotImplementedError()


@pytest.mark.parametrize(
    "celltype", [basix.CellType.interval, basix.CellType.triangle, basix.CellType.tetrahedron]
)
@pytest.mark.parametrize("degree", range(1, 4))
def test_poly(celltype, degree):
    pts = cached_create_lattice(celltype, 6, basix.LatticeType.equispaced, True)
    wtab = _bernstein_tab(celltype, degree)
    bern = get_bernstein_polynomials(celltype, degree)
    wsym = np.array([[float(b.subs(list(zip([x, y, z], p)))) for p in pts] for b in bern])
    assert np.allclose(wtab, wsym)


@pytest.mark.parametrize("celltype", [basix.CellType.interval, basix.CellType.triangle])
@pytest.mark.parametrize("degree", range(1, 4))
def test_element(celltype, degree):
    bern = get_bernstein_polynomials_entity_order(celltype, degree)
    lagrange = cached_create_element(
        basix.ElementFamily.P, celltype, degree, (basix.LagrangeVariant.bernstein,)
    )
    pts = cached_create_lattice(celltype, 6, basix.LatticeType.equispaced, True)
    nderiv = 3
    wtab = lagrange.tabulate(nderiv, pts)

    if celltype == basix.CellType.interval:
        derivs = [(0,), (1,), (2,), (3,)]
    elif celltype == basix.CellType.triangle:
        derivs = [(n - i, i) for n in range(4) for i in range(n + 1)]
    else:
        raise NotImplementedError

    for k in derivs:
        wsym = np.zeros_like(wtab[0])
        for i, b in enumerate(bern):
            wd = b
            for v, n in zip([x, y, z], k):
                wd = sympy.diff(wd, v, n)
            for j, p in enumerate(pts):
                wsym[j, i] = wd.subs(list(zip([x, y, z], p)))

        assert np.allclose(wtab[basix.index(*k)], wsym)


@pytest.mark.parametrize(
    "celltype", [basix.CellType.interval, basix.CellType.triangle, basix.CellType.tetrahedron]
)
@pytest.mark.parametrize("degree", range(1, 6))
def test_basis_is_polynomials(celltype, degree):
    lagrange = cached_create_element(
        basix.ElementFamily.P, celltype, degree, (basix.LagrangeVariant.bernstein,)
    )
    pts = cached_create_lattice(celltype, 6, basix.LatticeType.equispaced, True)
    wtab = lagrange.tabulate(0, pts)[0, :, :, 0]
    bern = _bernstein_tab(celltype, degree)
    remaining = [i for i, _ in enumerate(bern)]
    for row in wtab.T:
        for i in remaining:
            if np.allclose(row, bern[i]):
                remaining.remove(i)
                break
        else:
            raise AssertionError

    assert len(remaining) == 0


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_triangle_edge_reversal(dtype):
    degree = 12
    element = basix.create_element(
        basix.ElementFamily.P,
        basix.CellType.triangle,
        degree,
        basix.LagrangeVariant.bernstein,
        dtype=dtype,
    )
    assert element.dof_transformations_are_permutations
    (reversal,) = element.entity_transformations()["interval"]
    np.testing.assert_array_equal(reversal, np.eye(degree - 1)[::-1])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_tetrahedron_face_symmetries(dtype):
    element = basix.create_element(
        basix.ElementFamily.P,
        basix.CellType.tetrahedron,
        4,
        basix.LagrangeVariant.bernstein,
        dtype=dtype,
    )
    assert element.dof_transformations_are_permutations
    rotation, reflection = element.entity_transformations()["triangle"]
    # The interior exponent triples are (2,1,1), (1,2,1), (1,1,2).
    # Rotation cycles the doubled exponent; reflection exchanges the last two.
    np.testing.assert_array_equal(rotation, [[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    np.testing.assert_array_equal(reflection, [[1, 0, 0], [0, 0, 1], [0, 1, 0]])


@pytest.mark.parametrize(
    "celltype", [basix.CellType.interval, basix.CellType.triangle, basix.CellType.tetrahedron]
)
@pytest.mark.parametrize("degree", range(1, 5))
def test_discontinuous(celltype, degree):
    lagrange = basix.create_element(
        basix.ElementFamily.P, celltype, degree, basix.LagrangeVariant.bernstein
    )
    dlagrange = basix.create_element(
        basix.ElementFamily.P,
        celltype,
        degree,
        basix.LagrangeVariant.bernstein,
        discontinuous=True,
    )
    assert dlagrange.dim == lagrange.dim
    assert dlagrange.entity_dofs[-1] == [list(range(lagrange.dim))]
    for dofs in dlagrange.entity_dofs[:-1]:
        assert all(len(d) == 0 for d in dofs)

    pts = cached_create_lattice(celltype, 6, basix.LatticeType.equispaced, True)
    assert np.allclose(dlagrange.tabulate(0, pts), lagrange.tabulate(0, pts))


@pytest.mark.parametrize(
    "celltype", [basix.CellType.interval, basix.CellType.triangle, basix.CellType.tetrahedron]
)
@pytest.mark.parametrize("degree", [12, 13, 20])
def test_partition_of_unity_high_degree(celltype, degree):
    """Bernstein polynomials sum to 1 at degrees where C(n, k) overflows a 32-bit int."""
    assert np.allclose(_bernstein_tab(celltype, degree).sum(axis=0), 1.0)


@pytest.mark.parametrize("celltype", [basix.CellType.interval, basix.CellType.triangle])
@pytest.mark.parametrize("degree", [13, 16])
def test_create_high_degree(celltype, degree):
    """High degree Bernstein Lagrange elements can be created and are a partition of unity."""
    lagrange = cached_create_element(
        basix.ElementFamily.P, celltype, degree, (basix.LagrangeVariant.bernstein,)
    )
    pts = cached_create_lattice(celltype, 6, basix.LatticeType.equispaced, True)
    assert np.allclose(lagrange.tabulate(0, pts)[0, :, :, 0].sum(axis=1), 1.0)
