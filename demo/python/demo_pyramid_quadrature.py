# .. Copyright (c) 2026 Anot
# .. FEniCS Project
# .. SPDX-License-Identifier: MIT
#
# ====================================
# Integrating a linear pyramid element
# ====================================
#
# The five-node Lagrange pyramid has a rational basis. On an affine cell with
# constant density and conductivity, one six-point rule integrates its mass
# and stiffness matrices exactly. This example constructs the points in Basix
# coordinates, tabulates the basis and compares both matrices with a
# higher-order rule.

"""Assemble the mass and stiffness matrices of a five-node pyramid."""

import numpy as np
import numpy.typing as npt

import basix

# Basix uses the unit-square base at :math:`z=0` and apex :math:`(0,0,1)`.
# Set :math:`t=1-z`. In the horizontal slice, let :math:`(u,v)` range over
# :math:`[-1,1]^2`, so :math:`(x,y)=(t(1+u)/2,t(1+v)/2)`. Four equal-weight
# points lie on a rotated square at :math:`t=\sqrt{3/5}`. The two points on
# the axis supply the missing first and second moments in height.

tau = np.sqrt(3 / 5)
a, b = np.sqrt(2 / 3), np.sqrt(2 / 9)
uv = np.array([[a, b], [-b, a], [-a, -b], [b, -a], [0, 0], [0, 0]])
mean = 3 * (1 - tau)
low = 0.1
high = (3 / 5 - low * mean) / (mean - low)
fraction = (mean - low) / (high - low)
t = np.array([tau, tau, tau, tau, low, high])
points = np.column_stack((t[:, None] * (1 + uv) / 2, 1 - t))
weights = np.array([1 / 16] * 4 + [(1 - fraction) / 12, fraction / 12])

# The weights sum to the reference volume, 1/3. Index zero on the first
# tabulation axis selects basis values. The next three select derivatives
# with respect to the reference coordinates. A constant, symmetric
# conductivity tensor also covers the change of metric under an affine map.

cell = basix.CellType.pyramid
element = basix.create_element(basix.ElementFamily.P, cell, 1, basix.LagrangeVariant.equispaced)
tensor = np.array([[2.0, 0.2, 0.1], [0.2, 3.0, -0.25], [0.1, -0.25, 4.0]])


def matrices(
    points: npt.ArrayLike, weights: npt.ArrayLike
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    points = np.asarray(points, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    table = np.asarray(element.tabulate(1, points))[:, :, :, 0]
    values = table[0]
    gradients = np.moveaxis(table[1:4], 0, -1)
    mass = values.T @ (weights[:, None] * values)
    products = np.einsum("qia,ab,qjb->qij", gradients, tensor, gradients)
    stiffness = np.einsum("q,qij->ij", weights, products)
    varying_stiffness = np.einsum("q,qij->ij", weights * (1 + points[:, 2]), products)
    return mass, stiffness, varying_stiffness


M, K, Kz = matrices(points, weights)
reference_points, reference_weights = basix.make_quadrature(cell, 8)
M_ref, K_ref, Kz_ref = matrices(reference_points, reference_weights)
np.testing.assert_allclose(M, M_ref, atol=1e-13, rtol=1e-12)
np.testing.assert_allclose(K, K_ref, atol=1e-13, rtol=1e-12)

# Changing the tensor to :math:`(1+z)A` introduces additional moments.
# The same six points now give a different stiffness matrix.

assert np.linalg.norm(Kz - Kz_ref) > 1e-5

# Bergot, Cohen and Duruflé describe the
# `rational pyramid space <https://www.math.u-bordeaux.fr/~durufle/article/BergotCohenDurufle.pdf>`_.
# The `six-point derivation
# <https://github.com/anotb/discovery-notes/tree/9a0b20eced7ca250143404d412bea6cc2eecfa22/pyramid-cubature/rational-element>`_
# gives the moment conditions and explains why five points cannot suffice.
