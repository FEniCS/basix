# Copyright (c) 2022 Matthew Scroggs
# FEniCS Project
# SPDX-License-Identifier: MIT

import re

import numpy as np
import pytest

import basix
from basix import CellType

from .utils import cached_create_element, cached_create_lattice


def test_lagrange_custom_triangle_degree1():
    """Test Lagrange custom element.

    Test that Lagrange element created as a custom element agrees with
    built-in Lagrange.
    """
    wcoeffs = np.eye(3)
    z = np.zeros((0, 2))
    x = [
        [np.array([[0.0, 0.0]]), np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]])],
        [z, z, z],
        [z],
        [],
    ]
    z = np.zeros((0, 1, 0, 1))
    M = [[np.array([[[[1.0]]]]), np.array([[[[1.0]]]]), np.array([[[[1.0]]]])], [z, z, z], [z], []]

    lagrange = cached_create_element(basix.ElementFamily.P, CellType.triangle, 1)
    element = basix.create_custom_element(
        CellType.triangle,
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
    points = cached_create_lattice(CellType.triangle, 5, basix.LatticeType.equispaced, True)
    assert np.allclose(lagrange.tabulate(1, points), element.tabulate(1, points))
    assert np.allclose(lagrange.base_transformations(), element.base_transformations())


def test_lagrange_custom_triangle_degree1_l2piola():
    """Test a custom element with a L2 Piola map."""

    wcoeffs = np.eye(3)
    z = np.zeros((0, 2))
    x = [
        [np.array([[0.0, 0.0]]), np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]])],
        [z, z, z],
        [z],
        [],
    ]
    z = np.zeros((0, 1, 0, 1))
    M = [[np.array([[[[1.0]]]]), np.array([[[[1.0]]]]), np.array([[[[1.0]]]])], [z, z, z], [z], []]

    lagrange = cached_create_element(basix.ElementFamily.P, CellType.triangle, 1)
    element = basix.create_custom_element(
        CellType.triangle,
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
    points = cached_create_lattice(CellType.triangle, 5, basix.LatticeType.equispaced, True)
    assert np.allclose(lagrange.tabulate(1, points), element.tabulate(1, points))
    assert np.allclose(lagrange.base_transformations(), element.base_transformations())


def test_lagrange_custom_triangle_degree4():
    """Test that Lagrange element created as a custom element agrees with built-in Lagrange."""
    wcoeffs = np.eye(15)
    x = [
        [np.array([[0.0, 0.0]]), np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]])],
        [
            np.array([[0.75, 0.25], [0.5, 0.5], [0.25, 0.75]]),
            np.array([[0.0, 0.25], [0.0, 0.5], [0.0, 0.75]]),
            np.array([[0.25, 0.0], [0.5, 0.0], [0.75, 0.0]]),
        ],
        [np.array([[0.25, 0.25], [0.5, 0.25], [0.25, 0.5]])],
        [],
    ]
    ident = np.array([[[[1.0], [0.0], [0.0]]], [[[0.0], [1.0], [0.0]]], [[[0.0], [0.0], [1.0]]]])
    M = [
        [np.array([[[[1.0]]]]), np.array([[[[1.0]]]]), np.array([[[[1.0]]]])],
        [ident, ident, ident],
        [ident],
        [],
    ]

    lagrange = basix.create_element(
        basix.ElementFamily.P, CellType.triangle, 4, basix.LagrangeVariant.equispaced
    )
    element = basix.create_custom_element(
        CellType.triangle,
        (),
        wcoeffs,
        x,
        M,
        0,
        basix.MapType.identity,
        basix.SobolevSpace.H1,
        False,
        4,
        4,
        basix.PolysetType.standard,
    )

    points = cached_create_lattice(CellType.triangle, 5, basix.LatticeType.equispaced, True)
    assert np.allclose(lagrange.tabulate(1, points), element.tabulate(1, points))
    assert np.allclose(lagrange.base_transformations(), element.base_transformations())


def test_lagrange_custom_quadrilateral_degree1():
    """Test that Lagrange element created as a custom element agrees with built-in Lagrange."""
    wcoeffs = np.eye(4)
    z = np.zeros((0, 2))
    x = [
        [
            np.array([[0.0, 0.0]]),
            np.array([[1.0, 0.0]]),
            np.array([[0.0, 1.0]]),
            np.array([[1.0, 1.0]]),
        ],
        [z, z, z, z],
        [z],
        [],
    ]
    z = np.zeros((0, 1, 0, 1))
    M = [
        [
            np.array([[[[1.0]]]]),
            np.array([[[[1.0]]]]),
            np.array([[[[1.0]]]]),
            np.array([[[[1.0]]]]),
        ],
        [z, z, z, z],
        [z],
        [],
    ]

    lagrange = cached_create_element(basix.ElementFamily.P, CellType.quadrilateral, 1)
    element = basix.create_custom_element(
        CellType.quadrilateral,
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
    points = cached_create_lattice(CellType.quadrilateral, 5, basix.LatticeType.equispaced, True)
    assert np.allclose(lagrange.tabulate(1, points), element.tabulate(1, points))
    assert np.allclose(lagrange.base_transformations(), element.base_transformations())


def test_raviart_thomas_triangle_degree1():
    """Test custom  Raviart-Thomas element.

    Test that Raviart-Thomas element created as a custom element agrees
    with built-in Raviart-Thomas.
    """
    wcoeffs = np.zeros((3, 6))
    wcoeffs[0, 0] = 1
    wcoeffs[1, 3] = 1

    pts, wts = basix.make_quadrature(CellType.triangle, 2)
    poly = basix.tabulate_polynomials(basix.PolynomialType.legendre, CellType.triangle, 1, pts)
    for i in range(3):
        wcoeffs[2, i] = sum(pts[:, 0] * poly[i, :] * wts)
        wcoeffs[2, 3 + i] = sum(pts[:, 1] * poly[i, :] * wts)

    pts, wts = basix.make_quadrature(CellType.interval, 2)

    x = [[], [], [], []]
    for _ in range(3):
        x[0].append(np.zeros((0, 2)))
    x[1].append(np.array([[1 - p[0], p[0]] for p in pts]))
    x[1].append(np.array([[0, p[0]] for p in pts]))
    x[1].append(np.array([[p[0], 0] for p in pts]))
    x[2].append(np.zeros((0, 2)))

    M = [[], [], [], []]
    for _ in range(3):
        M[0].append(np.zeros((0, 2, 0, 1)))
    for normal in [[-1, -1], [-1, 0], [0, 1]]:
        mat = np.empty((1, 2, len(wts), 1))
        mat[0, 0, :, 0] = normal[0] * wts
        mat[0, 1, :, 0] = normal[1] * wts
        M[1].append(mat)
    M[2].append(np.zeros((0, 2, 0, 1)))

    element = basix.create_custom_element(
        CellType.triangle,
        (2,),
        wcoeffs,
        x,
        M,
        0,
        basix.MapType.contravariantPiola,
        basix.SobolevSpace.HDiv,
        False,
        0,
        1,
        basix.PolysetType.standard,
    )
    rt = basix.create_element(basix.ElementFamily.RT, CellType.triangle, 1)
    points = cached_create_lattice(CellType.triangle, 5, basix.LatticeType.equispaced, True)
    assert np.allclose(rt.tabulate(1, points), element.tabulate(1, points))
    assert np.allclose(rt.base_transformations(), element.base_transformations())


def create_lagrange1_quad(
    cell_type=CellType.quadrilateral,
    degree=1,
    wcoeffs=None,
    x=None,
    M=None,
    value_shape=None,
    interpolation_nderivs=0,
    discontinuous=False,
):
    """Attempt to create a Lagrange 1 element on a quad."""
    if wcoeffs is None:
        wcoeffs = np.eye(4)
    if x is None:
        z = np.zeros((0, 2))
        x = [
            [
                np.array([[0.0, 0.0]]),
                np.array([[1.0, 0.0]]),
                np.array([[0.0, 1.0]]),
                np.array([[1.0, 1.0]]),
            ],
            [z, z, z, z],
            [z],
            [],
        ]
    if M is None:
        z = np.zeros((0, 1, 0, 1))
        M = [
            [
                np.array([[[[1.0]]]]),
                np.array([[[[1.0]]]]),
                np.array([[[[1.0]]]]),
                np.array([[[[1.0]]]]),
            ],
            [z, z, z, z],
            [z],
            [],
        ]
    if value_shape is None:
        value_shape = []
    basix.create_custom_element(
        cell_type,
        value_shape,
        wcoeffs,
        x,
        M,
        interpolation_nderivs,
        basix.MapType.identity,
        basix.SobolevSpace.H1,
        discontinuous,
        1,
        degree,
        basix.PolysetType.standard,
    )


def test_create_lagrange1_quad():
    """Test that the above function works if no inputs are modified."""
    create_lagrange1_quad()


def test_wcoeffs_wrong_shape():
    """Test that a runtime error is thrown when wcoeffs is incorrect shape."""
    with pytest.raises(RuntimeError, match=re.escape("wcoeffs has incorrect number of")):
        create_lagrange1_quad(wcoeffs=np.eye(3))


def test_wcoeffs_too_few_rows():
    """Test that a runtime error is thrown when wcoeffs has too few rows."""
    with pytest.raises(RuntimeError, match=re.escape("wcoeffs has incorrect number of rows")):
        create_lagrange1_quad(
            wcoeffs=np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
        )


def test_wcoeffs_too_few_cols():
    """Test that a runtime error is thrown when wcoeffs has too few columns."""
    with pytest.raises(RuntimeError, match=re.escape("wcoeffs has incorrect number of columns")):
        create_lagrange1_quad(
            wcoeffs=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 1.0]])
        )


def test_wcoeffs_zero_row():
    """Test that a runtime error is thrown when wcoeffs has a row of zeros."""
    with pytest.raises(RuntimeError, match="Singular dual matrix"):
        create_lagrange1_quad(
            wcoeffs=np.array(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                ]
            )
        )


def test_wcoeffs_equal_rows():
    """Test that a runtime error is thrown when wcoeffs has two equal rows."""
    with pytest.raises(RuntimeError, match="Singular dual matrix"):
        create_lagrange1_quad(
            wcoeffs=np.array(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 1.0],
                    [0.0, 0.0, 1.0, 1.0],
                ]
            )
        )


def test_x_wrong_tdim():
    """Test that a runtime error is thrown when a point in x has incorrect tdim."""
    z = np.zeros((0, 2))
    x = [
        [
            np.array([[0.0, 0.0, 0.0]]),
            np.array([[1.0, 0.0]]),
            np.array([[0.0, 1.0]]),
            np.array([[1.0, 1.0]]),
        ],
        [z, z, z, z],
        [z],
        [],
    ]
    with pytest.raises(RuntimeError, match="x has a point with incorrect tdim"):
        create_lagrange1_quad(x=x)


def test_x_too_many_points():
    """Test that a runtime error is thrown when x has too many points."""
    z = np.zeros((0, 2))
    x = [
        [
            np.array([[0.0, 0.0]]),
            np.array([[1.0, 0.0]]),
            np.array([[0.0, 1.0]]),
            np.array([[1.0, 1.0]]),
        ],
        [z, z, z, z],
        [np.array([[0.5, 0.5]])],
        [],
    ]
    with pytest.raises(RuntimeError, match="M has incorrect shape"):
        create_lagrange1_quad(x=x)


def test_x_point_tdim_too_high():
    """Test that exception is raised when x has a point in an entity with a too high dimension."""
    z = np.zeros((0, 2))
    x = [
        [np.array([[0.0, 0.0]]), np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]]), z],
        [z, z, z, z],
        [z],
        [np.array([[1.0, 1.0]])],
    ]
    with pytest.raises(RuntimeError, match="x has incorrect number of entities"):
        create_lagrange1_quad(x=x)


def test_x_wrong_entity_count():
    """Test that a runtime error is thrown when x has incorrect number of edges."""
    z = np.zeros((0, 2))
    x = [
        [
            np.array([[0.0, 0.0]]),
            np.array([[1.0, 0.0]]),
            np.array([[0.0, 1.0]]),
            np.array([[1.0, 1.0]]),
        ],
        [z, z, z, z, z],
        [z],
        [],
    ]
    with pytest.raises(RuntimeError, match="x has incorrect number of entities"):
        create_lagrange1_quad(x=x)


def test_M_wrong_value_size():
    """Test that a runtime error is thrown when M has incorrect shape."""
    z = np.zeros((0, 1, 0, 1))
    M = [
        [
            np.array([[[[1.0], [1.0]]]]),
            np.array([[[[1.0]]]]),
            np.array([[[[1.0]]]]),
            np.array([[[[1.0]]]]),
        ],
        [z, z, z, z],
        [z],
        [],
    ]
    with pytest.raises(RuntimeError, match="M has incorrect shape"):
        create_lagrange1_quad(M=M)


def test_M_too_many_points():
    """Test that a runtime error is thrown when M is incorrect shape."""
    z = np.zeros((0, 1, 0, 1))
    M = [
        [
            np.array([[[[1.0]]]]),
            np.array([[[[1.0]]]]),
            np.array([[[[1.0]]]]),
            np.array([[[[1.0]]]]),
        ],
        [z, z, z, z],
        [np.array([[[[1.0]]]])],
        [],
    ]
    with pytest.raises(RuntimeError, match="wcoeffs has incorrect number of rows"):
        create_lagrange1_quad(M=M)

    z = np.zeros((0, 1, 0, 1))
    M = [
        [
            np.array([[[[1.0], [1.0]]]]),
            np.array([[[[1.0]]]]),
            np.array([[[[1.0]]]]),
            np.array([[[[1.0]]]]),
        ],
        [z, z, z, z],
        [z],
        [],
    ]
    with pytest.raises(RuntimeError, match="M has incorrect shape"):
        create_lagrange1_quad(M=M)


def test_M_wrong_entities():
    """Test that a runtime error is thrown when the shape of M does not match x."""
    z = np.zeros((0, 1, 0, 1))
    M = [
        [np.array([[[[1.0]]]]), np.array([[[[1.0]]]]), np.array([[[[1.0]]], [[[1.0]]]]), z],
        [z, z, z, z],
        [z],
        [],
    ]
    with pytest.raises(RuntimeError, match="M has incorrect shape"):
        create_lagrange1_quad(M=M)


def test_M_too_many_derivs():
    """Test that a runtime error is thrown when M is incorrect shape."""
    z = np.zeros((0, 1, 0, 1))
    M = [
        [
            np.array([[[[1.0]]]]),
            np.array([[[[1.0]]]]),
            np.array([[[[1.0, 1.0]]]]),
            np.array([[[[1.0]]]]),
        ],
        [z, z, z, z],
        [z],
        [],
    ]
    with pytest.raises(RuntimeError, match="M has incorrect shape"):
        create_lagrange1_quad(M=M)


def test_duplicate_point_evaluations():
    p1 = basix.create_element(basix.ElementFamily.P, CellType.interval, 1)
    x = p1.x
    # The linear Legendre polynomial vanishes at the midpoint, giving an
    # exactly zero row in the dual matrix when both DOFs evaluate there.
    x[0] = [np.array([[0.5]]), np.array([[0.5]])]
    with pytest.raises(RuntimeError, match="Singular dual matrix"):
        basix.create_custom_element(
            p1.cell_type,
            (),
            p1.wcoeffs,
            x,
            p1.M,
            0,
            p1.map_type,
            p1.sobolev_space,
            False,
            1,
            1,
            p1.polyset_type,
        )


def test_M_zero_row():
    """Test that a runtime error is thrown when M has a zero row."""
    z = np.zeros((0, 1, 0, 1))
    M = [
        [
            np.array([[[[1.0]]]]),
            np.array([[[[1.0]]]]),
            np.array([[[[1.0]]]]),
            np.array([[[[0.0]]]]),
        ],
        [z, z, z, z],
        [z],
        [],
    ]
    with pytest.raises(RuntimeError, match="Singular dual matrix"):
        create_lagrange1_quad(M=M)


def test_wrong_value_shape():
    """Test that a runtime error is thrown when value shape is wrong."""
    with pytest.raises(RuntimeError, match="wcoeffs has incorrect number of columns"):
        create_lagrange1_quad(value_shape=[2])


def test_wrong_cell_type():
    """Test that a runtime error is thrown when cell type is wrong."""
    with pytest.raises(RuntimeError, match="x has a point with incorrect tdim"):
        create_lagrange1_quad(cell_type=CellType.hexahedron)


def test_wrong_degree():
    """Test that a runtime error is thrown when degree is wrong."""
    with pytest.raises(RuntimeError, match="wcoeffs has incorrect number of columns"):
        create_lagrange1_quad(degree=0)


def test_wrong_discontinuous():
    """Test that a runtime error is thrown when discontinuous is wrong."""
    with pytest.raises(RuntimeError, match="Discontinuous element can only have interior DOFs"):
        create_lagrange1_quad(discontinuous=True)


def test_wrong_interpolation_nderivs():
    """Test that a runtime error is thrown when number of interpolation derivatives is wrong."""
    with pytest.raises(RuntimeError, match="M has incorrect shape"):
        create_lagrange1_quad(interpolation_nderivs=1)


@pytest.mark.parametrize("dim", range(4))
@pytest.mark.parametrize("component", range(3))
def test_point_outside_cell_gives_warning(dim, component):
    """Test the defining an element with a point outside the cell gives a warning."""
    lagrange = cached_create_element(
        basix.ElementFamily.P, CellType.tetrahedron, 4, (basix.LagrangeVariant.gll_warped,)
    )
    wcoeffs = lagrange.wcoeffs

    x = [[j.copy() for j in i] for i in lagrange.x]
    M = lagrange.M

    x[dim][0][0][component] = -1.0

    with pytest.warns(UserWarning):
        basix.create_custom_element(
            CellType.tetrahedron,
            (),
            wcoeffs,
            x,
            M,
            0,
            basix.MapType.identity,
            basix.SobolevSpace.H1,
            False,
            4,
            4,
            basix.PolysetType.standard,
        )


def test_mismatched_entity_dofs():
    """Test sub-entities of the same type must have the same number of DOFs.

    The DOF transformations are computed from a single representative
    sub-entity of each type and applied to every sub-entity of that type, so
    an element whose edges carry differing numbers of DOFs (for example an
    anisotropic tensor-product element on a hexahedron) cannot be
    represented. See https://github.com/FEniCS/basix/issues/1067.
    """
    lagrange = cached_create_element(
        basix.ElementFamily.P, CellType.quadrilateral, 2, (basix.LagrangeVariant.gll_warped,)
    )

    # Move the point evaluation on edge 1 onto edge 0, so that the four
    # edges hold 2, 0, 1 and 1 DOFs. This leaves the space, the DOFs and
    # hence the dual matrix unchanged; only the entity the DOF is attached
    # to differs.
    x = [[j.copy() for j in i] for i in lagrange.x]
    M = [[j.copy() for j in i] for i in lagrange.M]
    x[1][0] = np.vstack([x[1][0], x[1][1]])
    x[1][1] = np.zeros((0, 2))
    M[1][0] = np.zeros((2, 1, 2, 1))
    M[1][0][0, 0, 0, 0] = 1.0
    M[1][0][1, 0, 1, 0] = 1.0
    M[1][1] = np.zeros((0, 1, 0, 1))

    with pytest.raises(RuntimeError, match="same number of DOFs"):
        basix.create_custom_element(
            CellType.quadrilateral,
            (),
            lagrange.wcoeffs,
            x,
            M,
            0,
            basix.MapType.identity,
            basix.SobolevSpace.H1,
            False,
            2,
            2,
            basix.PolysetType.standard,
        )


@pytest.mark.parametrize(
    "family, cell, degree",
    [
        (basix.ElementFamily.P, CellType.pyramid, 1),
        (basix.ElementFamily.P, CellType.pyramid, 4),
        (basix.ElementFamily.N1E, CellType.tetrahedron, 4),
    ],
)
def test_restore_builtin_float32_wcoeffs(family, cell, degree):
    element = basix.create_element(
        family, cell, degree, basix.LagrangeVariant.equispaced, dtype=np.float32
    )
    restored = basix.create_custom_element(
        cell,
        element.value_shape,
        element.wcoeffs,
        element.x,
        element.M,
        element.interpolation_nderivs,
        element.map_type,
        element.sobolev_space,
        element.discontinuous,
        element.embedded_subdegree,
        element.embedded_superdegree,
        element.polyset_type,
        dtype=np.float32,
    )
    np.testing.assert_array_equal(restored.wcoeffs, element.wcoeffs)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_restore_custom_wcoeffs(dtype):
    p1 = basix.create_element(basix.ElementFamily.P, CellType.interval, 1, dtype=dtype)
    args = (p1.x, p1.M, 0, p1.map_type, p1.sobolev_space, False, 1, 1, p1.polyset_type)
    wcoeffs = np.array([[2, 0], [1, 1]], dtype=dtype)
    original = basix.create_custom_element(CellType.interval, (), wcoeffs, *args, dtype=dtype)
    points = np.array([[0.25], [0.75]], dtype=dtype)
    np.testing.assert_allclose(original.tabulate(1, points), p1.tabulate(1, points), atol=1e-6)
    np.testing.assert_array_equal(original.wcoeffs, wcoeffs)
    restored = basix.create_custom_element(
        CellType.interval, (), original.wcoeffs, *args, dtype=dtype
    )
    np.testing.assert_array_equal(restored.wcoeffs, original.wcoeffs)
    assert restored == original
    assert {original: 1}[restored] == 1
