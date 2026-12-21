# Copyright (C) 2007-2024 Anders Logg Garth N. Wells, Marie E. Rognes, Lizao Li, Matthew Scroggs

# This test was originally part of FFCx
# Copyright (C) 2007-2017 Anders Logg and Garth N. Wells
#
# This file is part of FFCx.
#
# FFCx is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# FFCx is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with FFCx. If not, see <http://www.gnu.org/licenses/>.
#
# Modified by Marie E. Rognes, 2010
# Modified by Lizao Li, 2016

import math
import random

import numpy as np
import pytest

import basix
import basix.ufl


def random_point(cell):
    vertices = basix.geometry(basix.CellType[cell])
    w = [random.random() for _ in vertices]
    return sum(v * i for v, i in zip(vertices, w)) / sum(w)


@pytest.mark.parametrize(
    "family, cell, degree, dim",
    [
        ("Lagrange", "triangle", 1, 3),
        ("Lagrange", "triangle", 2, 6),
        ("Lagrange", "triangle", 3, 10),
        ("DG", "triangle", 1, 3),
        ("DG", "triangle", 2, 6),
        ("DG", "triangle", 3, 10),
        ("Lagrange", "quadrilateral", 1, 4),
        ("Lagrange", "quadrilateral", 2, 9),
        ("Lagrange", "quadrilateral", 3, 16),
        ("Regge", "triangle", 0, 3),
        ("Regge", "triangle", 1, 9),
        ("Regge", "triangle", 2, 18),
        ("Regge", "triangle", 3, 30),
        ("HHJ", "triangle", 0, 3),
        ("HHJ", "triangle", 1, 9),
        ("HHJ", "triangle", 2, 18),
        ("HHJ", "triangle", 3, 30),
    ],
)
def test_dimension(family, cell, degree, dim):
    e = basix.ufl.element(family, cell, degree)
    assert e.dim == dim


@pytest.mark.parametrize(
    "family, cell, degree, functions",
    [
        ("Lagrange", "interval", 1, [lambda x: 1 - x[0], lambda x: x[0]]),
        (
            "Lagrange",
            "triangle",
            1,
            [lambda x: 1 - x[0] - x[1], lambda x: x[0], lambda x: x[1]],
        ),
        (
            "Lagrange",
            "tetrahedron",
            1,
            [
                lambda x: 1 - x[0] - x[1] - x[2],
                lambda x: x[0],
                lambda x: x[1],
                lambda x: x[2],
            ],
        ),
        (
            "Lagrange",
            "quadrilateral",
            1,
            [
                lambda x: (1 - x[0]) * (1 - x[1]),
                lambda x: x[0] * (1 - x[1]),
                lambda x: (1 - x[0]) * x[1],
                lambda x: x[0] * x[1],
            ],
        ),
        (
            "Lagrange",
            "hexahedron",
            1,
            [
                lambda x: (1 - x[0]) * (1 - x[1]) * (1 - x[2]),
                lambda x: x[0] * (1 - x[1]) * (1 - x[2]),
                lambda x: (1 - x[0]) * x[1] * (1 - x[2]),
                lambda x: x[0] * x[1] * (1 - x[2]),
                lambda x: (1 - x[0]) * (1 - x[1]) * x[2],
                lambda x: x[0] * (1 - x[1]) * x[2],
                lambda x: (1 - x[0]) * x[1] * x[2],
                lambda x: x[0] * x[1] * x[2],
            ],
        ),
        (
            "Brezzi-Douglas-Marini",
            "triangle",
            1,
            [
                lambda x: (-x[0], -x[1]),
                lambda x: (3**0.5 * x[0], -(3**0.5) * x[1]),
                lambda x: (x[0] - 1, x[1]),
                lambda x: (3**0.5 * (1 - x[0] - 2 * x[1]), 3**0.5 * x[1]),
                lambda x: (-x[0], 1 - x[1]),
                lambda x: (-(3**0.5) * x[0], 3**0.5 * (2 * x[0] + x[1] - 1)),
            ],
        ),
        (
            "Raviart-Thomas",
            "triangle",
            1,
            [
                lambda x: (-x[0], -x[1]),
                lambda x: (x[0] - 1, x[1]),
                lambda x: (-x[0], 1 - x[1]),
            ],
        ),
        (
            "Raviart-Thomas",
            "tetrahedron",
            1,
            [
                lambda x: (2**0.5 * x[0], 2**0.5 * x[1], 2**0.5 * x[2]),
                lambda x: (2**0.5 - 2**0.5 * x[0], -(2**0.5) * x[1], -(2**0.5) * x[2]),
                lambda x: (2**0.5 * x[0], 2**0.5 * x[1] - 2**0.5, 2**0.5 * x[2]),
                lambda x: (-(2**0.5) * x[0], -(2**0.5) * x[1], 2**0.5 - 2**0.5 * x[2]),
            ],
        ),
        (
            "N1curl",
            "triangle",
            1,
            [
                lambda x: (-x[1], x[0]),
                lambda x: (x[1], 1 - x[0]),
                lambda x: (1.0 - x[1], x[0]),
            ],
        ),
        (
            "N1curl",
            "tetrahedron",
            1,
            [
                lambda x: (0.0, -x[2], x[1]),
                lambda x: (-x[2], 0.0, x[0]),
                lambda x: (-x[1], x[0], 0.0),
                lambda x: (x[2], x[2], 1.0 - x[0] - x[1]),
                lambda x: (x[1], 1.0 - x[0] - x[2], x[1]),
                lambda x: (1.0 - x[1] - x[2], x[0], x[0]),
            ],
        ),
    ],
)
def test_values(family, cell, degree, functions):
    # Create element
    e = basix.ufl.element(family, cell, degree)

    # Get some points and check basis function values at points
    points = [random_point(cell) for i in range(5)]
    tables = e.tabulate(0, np.array(points, dtype=np.float64))[0]
    for x, t in zip(points, tables):
        for i, f in enumerate(functions):
            assert np.allclose(t[i :: len(functions)], f(x))


def test_hash():
    e0 = basix.create_element(basix.ElementFamily.P, basix.CellType.interval, 1)
    e1 = basix.create_element(basix.ElementFamily.P, basix.CellType.interval, 1)
    e2 = basix.create_element(
        basix.ElementFamily.P, basix.CellType.interval, 1, dof_ordering=[0, 1]
    )
    e3 = basix.create_element(basix.ElementFamily.P, basix.CellType.interval, 2)
    e4 = basix.create_element(basix.ElementFamily.P, basix.CellType.triangle, 1)

    wcoeffs = np.eye(3)
    z = np.zeros((0, 2))
    x = [
        [np.array([[0.0, 0.0]]), np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]])],
        [z, z, z],
        [z],
        [],
    ]
    z = np.zeros((0, 1, 0, 1))
    M = [
        [np.array([[[[1.0]]]]), np.array([[[[1.0]]]]), np.array([[[[1.0]]]])],
        [z, z, z],
        [z],
        [],
    ]
    e5 = basix.create_custom_element(
        basix.CellType.triangle,
        (),
        wcoeffs,
        x,
        M,
        0,
        basix.MapType.L2Piola,
        basix.SobolevSpace.L2,
        False,
        1,
        1,
        basix.PolysetType.standard,
    )

    e6 = basix.create_element(basix.ElementFamily.P, basix.CellType.quadrilateral, 2)
    e7 = basix.create_element(
        basix.ElementFamily.P,
        basix.CellType.quadrilateral,
        2,
        dof_ordering=basix.tp_dof_ordering(basix.ElementFamily.P, basix.CellType.quadrilateral, 2),
    )

    assert hash(e0) == hash(e1) == hash(e2)

    different_elements = [e2, e3, e4, e5, e6, e7]
    for i, d0 in enumerate(different_elements):
        for d1 in different_elements[:i]:
            assert hash(d0) != hash(d1)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_tabulation_storage(dtype):
    element = basix.create_element(basix.ElementFamily.P, basix.CellType.triangle, 1, dtype=dtype)
    points = np.array([[0.2, 0.3], [0.1, 0.6]], dtype=dtype)
    values = element.tabulate(1, points)
    expected = np.array(
        [
            [[[0.5], [0.2], [0.3]], [[0.3], [0.1], [0.6]]],
            [[[-1], [1], [0]], [[-1], [1], [0]]],
            [[[-1], [0], [1]], [[-1], [0], [1]]],
        ],
        dtype=dtype,
    )
    assert values.dtype == dtype
    assert values.flags.c_contiguous
    np.testing.assert_allclose(values, expected, atol=1e-6)

    # Each result owns storage that survives subsequent calls and the element.
    other = element.tabulate(1, points)
    other.fill(42)
    empty = element.tabulate(1, np.empty((0, 2), dtype=dtype))
    assert empty.shape == (3, 0, 3, 1)
    assert empty.dtype == dtype
    del element, points, other
    np.testing.assert_allclose(values, expected, atol=1e-6)


@pytest.mark.parametrize(
    "cell",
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
@pytest.mark.parametrize("n", range(26))
def test_tabulate_high_derivative_shape(cell, n):
    """Tabulating P1 to order n gives C(n + tdim, tdim) derivatives with correct values."""
    element = basix.create_element(basix.ElementFamily.P, cell, 1)
    tdim = len(basix.topology(cell)) - 1
    values = element.tabulate(n, np.full((1, tdim), 0.2))
    assert values.shape == (math.comb(n + tdim, tdim), 1, element.dim, 1)

    # P1 is a partition of unity, so every derivative of the sum is zero.
    # Pyramid derivatives are large at high orders, so scale the tolerance
    # by each row's largest value.
    rows = values[:, 0, :, 0]
    expected = np.zeros(rows.shape[0])
    expected[0] = 1.0
    scale = np.maximum(1.0, np.abs(rows).max(axis=1))
    assert np.allclose(rows.sum(axis=1), expected, rtol=0, atol=1e-12 * scale)

    # The leading rows match the order 2 tabulation
    low = element.tabulate(2, np.full((1, tdim), 0.2))
    m = min(values.shape[0], low.shape[0])
    assert np.allclose(values[:m], low[:m], rtol=0, atol=1e-12)

    # On simplices P1 is linear, so derivatives of order 2 and higher are zero
    if cell in (basix.CellType.interval, basix.CellType.triangle, basix.CellType.tetrahedron):
        assert np.allclose(values[tdim + 1 :], 0.0)


def test_hash_dof_ordering():
    """Orderings with the same offsets at different positions hash differently."""
    P, quad = basix.ElementFamily.P, basix.CellType.quadrilateral
    e0 = basix.create_element(P, quad, 1, dof_ordering=[1, 0, 2, 3])
    e1 = basix.create_element(P, quad, 1, dof_ordering=[0, 1, 3, 2])
    assert e0 != e1
    assert hash(e0) != hash(e1)


def test_hash_discontinuous():
    P, tri = basix.ElementFamily.P, basix.CellType.triangle
    e0 = basix.create_element(P, tri, 1)
    e1 = basix.create_element(P, tri, 1, discontinuous=True)
    assert e0 != e1
    assert hash(e0) != hash(e1)


def _custom_p1_triangle(wcoeffs):
    z = np.zeros((0, 2))
    x = [
        [np.array([[0.0, 0.0]]), np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]])],
        [z, z, z],
        [z],
        [],
    ]
    z = np.zeros((0, 1, 0, 1))
    M = [
        [np.array([[[[1.0]]]]), np.array([[[[1.0]]]]), np.array([[[[1.0]]]])],
        [z, z, z],
        [z],
        [],
    ]
    return basix.create_custom_element(
        basix.CellType.triangle,
        (),
        wcoeffs,
        x,
        M,
        0,
        basix.MapType.identity,
        basix.SobolevSpace.H1,
        False,
        1,
        1,
        basix.PolysetType.standard,
    )


def test_hash_custom_element():
    """Custom elements are equal, and hash equally, exactly when their data match."""
    e0 = _custom_p1_triangle(np.eye(3))
    e1 = _custom_p1_triangle(np.eye(3))
    assert e0 == e1
    assert hash(e0) == hash(e1)

    wcoeffs = np.eye(3)
    wcoeffs[0, 1] = 1.0e-12
    e2 = _custom_p1_triangle(wcoeffs)
    assert e0 != e2
    assert hash(e0) != hash(e2)


def test_tabulate_negative_order():
    """A negative derivative order raises an error."""
    element = basix.create_element(basix.ElementFamily.P, basix.CellType.triangle, 1)
    with pytest.raises(ValueError, match="non-negative"):
        element.tabulate(-1, np.zeros((1, 2)))
