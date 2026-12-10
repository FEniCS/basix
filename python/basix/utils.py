# Copyright (C) 2023-2024 Matthew Scroggs and Garth N. Wells
#
# This file is part of Basix (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    MIT
"""Utility functions."""

from basix._basixcpp import index as _index


def index(p: int | None = None, q: int | None = None, r: int | None = None) -> int:
    """Compute the index of a multi-index in a simplex of dimension 0 to 3.

    With no arguments, return the basis value index for a point.

    Args:
        p: Index in x.
        q: Index in y.
        r: Index in z.

    Returns:
        Index in a flattened 1D array.
    """
    if p is None:
        if q is not None or r is not None:
            raise TypeError("p is required when q or r is supplied")
        return 0
    if q is None:
        assert r is None
        return _index(p)
    elif r is None:
        return _index(p, q)
    else:
        return _index(p, q, r)
