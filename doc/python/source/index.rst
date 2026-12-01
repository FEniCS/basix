====================================
Basix Python interface documentation
====================================

Welcome to the Basix Python interface documentation.

Basix is a finite element definition and tabulation runtime library. It
is part of `FEniCSx <https://docs.fenicsproject.org>`_, alongside `UFL
<https://fenics.readthedocs.io/projects/ufl/en/latest>`_, `FFCx
<https://docs.fenicsproject.org/ffcx/main>`_ and DOLFINx (`C++ docs
<https://docs.fenicsproject.org/dolfinx/main/cpp>`_, `Python docs
<https://docs.fenicsproject.org/dolfinx/main/python>`_).


Basix can create finite elements on intervals, triangles,
quadrilaterals, tetrahedra, hexahedra, prisms, and pyramids.

Using Basix
===========
A Basix element can be created using the function
:meth:`basix.create_element`. This function will return a
:class:`basix.finite_element.FiniteElement` object.

The element can be tabulated using the function
:meth:`basix.finite_element.FiniteElement.tabulate`.

Changes in 0.12
===============

:func:`basix.create_custom_element` now stores the supplied ``wcoeffs``
and uses those rows directly in the dual solve. Earlier versions
orthogonalised the rows internally. If you relied on that step for a
poorly conditioned spanning basis, orthogonalise the rows before calling
the constructor. Its API documentation includes a NumPy QR example.


Table of contents
=================
.. autosummary::
   :toctree: _autosummary
   :recursive:

   basix

.. toctree::
   polyset-order
