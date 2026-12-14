"""Base mesh mix-in that stores shared state for the composite mesh object."""

from __future__ import annotations

from typing import Any, Dict

import ufl
from dolfinx import fem

#: Degree of the quadrature rule of a mesh whose parameters do not set ``Quadrature_Degree``.
DEFAULT_QUADRATURE_DEGREE = 4


class _MeshBase:
    """Root mix-in that stores the parameter object and the DOLFINx mesh.

    This is the first class in the Mesh MRO chain.  It forwards
    ``params`` to all subsequent mix-ins via cooperative ``super()``.

    Attributes
    ----------
    params : ParamsTemplate
        The simulation parameter object.

    Notes
    -----
    ``_MeshBase`` intentionally does very little.  Its main purpose is
    to provide a stable place for attributes shared by all later mesh
    mix-ins and to start the cooperative ``super().__init__`` chain.
    """

    def __init__(self, params: Any) -> None:

        self.params = params
        self.remesh_epoch = 0
        self.last_refinement_report = None
        if self.axisymmetric and getattr(params, "dim", None) != 2:
            raise ValueError(f"Axisymmetric meshes must be 2-D (the r-z plane), not dim = {getattr(params, 'dim', None)}.")

        super().__init__(params)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def axisymmetric(self) -> bool:
        """Whether the 2-D mesh is the r-z plane of an axisymmetric domain (``params.Axisymmetric``).

        The x coordinate is then the radius r, and all domain, boundary and
        lumped integrals carry the weight r (integrals per radian: multiply
        by 2 pi for the full revolution).
        """
        return bool(getattr(self.params, "Axisymmetric", False))

    @property
    def quadrature_degree(self) -> int:
        """Degree of the one quadrature rule of all integration on this mesh (``params.Quadrature_Degree``, default 4).

        Every measure the mesh hands out integrates with the default Basix
        rule of this degree, and the quadrature fields hold their values at
        the points of the same rule, so all terms of all weak forms, and
        each residual and its tangent, are evaluated at the same points.

        Raises
        ------
        ValueError
            If ``Quadrature_Degree`` is not a positive integer.
        """
        degree = getattr(self.params, "Quadrature_Degree", DEFAULT_QUADRATURE_DEGREE)
        if isinstance(degree, bool) or not isinstance(degree, int) or degree < 1:
            raise ValueError(f"Quadrature_Degree must be a positive integer, not {degree!r}.")
        return degree

    def Get_Measure(self, integral_type: str, mesh=None, subdomain_data=None):
        """Return a UFL measure (``"dx"``, ``"ds"`` or ``"dS"``) that integrates with the mesh's quadrature rule.

        The building block of the mesh's integrators. Models should use
        those (:meth:`Get_Domain_Integrator`, :meth:`Get_Field_Boundary_Integrator`,
        :meth:`Get_Interior_Facet_Integrator`), which add the subdomain
        restriction and the axisymmetric weight; this one is for measures
        they do not cover, e.g. on a submesh (``mesh``) or over facets
        given as ``subdomain_data``. It carries no axisymmetric weight.

        The measure carries the degree as UFL metadata. Calling a measure
        with ``metadata=``, ``degree=`` or ``scheme=`` replaces its whole
        metadata in UFL, so a term that needs another Basix scheme of the
        same degree (e.g. one with positive weights) declares both:
        ``dx(degree=mesh.quadrature_degree, scheme="Gauss-Jacobi")``.
        """
        metadata = {"quadrature_degree": self.quadrature_degree}
        return ufl.Measure(integral_type, domain=self.mesh if mesh is None else mesh, subdomain_data=subdomain_data,
                           metadata=metadata)

    def Get_Integration_Weight(self, domain=None):
        """Return the integration weight: the radius ``x[0]`` of ``domain`` (default: the mesh) if axisymmetric, else 1."""
        if not self.axisymmetric:
            return 1
        return ufl.SpatialCoordinate(self.mesh if domain is None else domain)[0]


class WeightedMeasure:
    """A UFL measure that multiplies every integrand by a weight (the radius of axisymmetric meshes).

    ``integrand * measure`` gives ``(integrand * weight) * measure``, and calling it (``measure(tags)``)
    restricts the underlying measure as for a plain UFL measure.
    """

    def __init__(self, measure, weight):
        self.measure = measure
        self.weight = weight

    def __call__(self, *args, **kwargs):
        return WeightedMeasure(self.measure(*args, **kwargs), self.weight)

    def __rmul__(self, integrand):
        return (integrand * self.weight) * self.measure
