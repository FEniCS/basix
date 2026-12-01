# FEniCS Project
# SPDX-License-Identifier: MIT

import pytest

import basix


@pytest.mark.parametrize(
    ("cell", "degree", "message"),
    [
        (basix.CellType.triangle, 51, "not implemented"),
        (basix.CellType.quadrilateral, 2, "Xiao-Gimbutas"),
    ],
)
def test_unsupported_xiao_gimbutas_requests_report_value_error(cell, degree, message):
    with pytest.raises(ValueError, match=message):
        basix.make_quadrature(cell, degree, rule=basix.QuadratureType.xiao_gimbutas)
