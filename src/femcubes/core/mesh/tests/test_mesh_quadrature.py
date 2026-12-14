"""One quadrature rule per mesh: its degree, the measures that carry it, and the check in Compile_Form."""

import numpy as np
import pytest
import ufl
from dolfinx import fem
from mpi4py import MPI

from femcubes.core.base_model import BaseModel
from femcubes.core.mesh.mesh import Mesh
from femcubes.core.physics.physics import Physics
from femcubes.mesh_generators import two_squared


def _mesh(**settings):
    """PRIVATE: the TwoSquared sample mesh (domains left and right, interior facet group interface) with settings."""
    params = two_squared.Sample_Parameters()
    for name, value in settings.items():
        setattr(params, name, value)
    return Mesh(params)


def _metadata(form):
    """PRIVATE: the metadata of the only integral of a form."""
    (integral,) = form.integrals()
    return integral.metadata()


def _integral(mesh, form):
    """PRIVATE: the global value of a scalar form compiled with Compile_Form."""
    return mesh.mesh.comm.allreduce(fem.assemble_scalar(mesh.Compile_Form(form)), op=MPI.SUM)


@pytest.mark.parametrize("settings, degree", [({}, 4), ({"Quadrature_Degree": 2}, 2), ({"Quadrature_Degree": 6}, 6)])
def test_the_degree_is_quadrature_degree_with_default_four(settings, degree):
    mesh = _mesh(**settings)
    mesh.Add_Quadrature_Field("history", "History", ())

    assert mesh.quadrature_degree == degree
    assert mesh.field_definitions["history"].quadrature_degree == degree


@pytest.mark.parametrize("value", [0, -1, 2.0, True, "4"])
def test_a_degree_that_is_not_a_positive_integer_is_rejected(value):
    mesh = _mesh()
    mesh.params.Quadrature_Degree = value

    with pytest.raises(ValueError, match="Quadrature_Degree must be a positive integer"):
        mesh.quadrature_degree


def test_every_measure_of_the_mesh_carries_its_degree():
    mesh = _mesh(Quadrature_Degree=3)
    c = mesh.Add_Field("c", "Concentration", "CG", 1)
    theta = mesh.Add_Field("theta", "Coverage", "CG", 1, domain="interface")
    facet_mesh = theta.function_space.mesh
    measures = {
        "domain": mesh.Get_Domain_Integrator(),
        "subdomain": mesh.Get_Domain_Integrator("domain:left"),
        "boundary": mesh.get_Boundary_Integrator(),
        "field boundary": mesh.Get_Field_Boundary_Integrator("c", "left"),
        "interior facets": mesh.Get_Interior_Facet_Integrator(),
    }

    for name, measure in measures.items():
        assert _metadata(c * measure)["quadrature_degree"] == 3, name
    assert _metadata(mesh.Interface_Integral(c, "interface"))["quadrature_degree"] == 3
    assert _metadata(theta * mesh.Get_Measure("dx", mesh=facet_mesh))["quadrature_degree"] == 3


@pytest.mark.parametrize("degree", [2, 4])
def test_quadrature_fields_and_integrals_use_the_same_points(degree):
    # A nonpolynomial integrand integrates to the same value from its expression and from its values in a
    # quadrature field only if both use the same points.
    mesh = _mesh(Quadrature_Degree=degree)
    mesh.Add_Quadrature_Field("f", "Samples", ())
    x = ufl.SpatialCoordinate(mesh.mesh)
    expression = ufl.exp(3.0 * x[0]) * ufl.sin(5.0 * x[1])
    mesh.Set_From_Expression("f", expression)
    dx = mesh.Get_Domain_Integrator()

    from_field = _integral(mesh, mesh.Get_Field("f") * dx)
    from_expression = _integral(mesh, expression * dx)

    assert from_field == pytest.approx(from_expression, rel=1e-13, abs=1e-14)


def test_compile_form_accepts_the_mesh_rule_and_a_declared_scheme_of_its_degree():
    mesh = _mesh()
    c = mesh.Add_Field("c", "Concentration", "CG", 2)
    q = mesh.Add_Quadrature_Field("q", "Samples", ())
    dx = mesh.Get_Domain_Integrator()
    v = ufl.TestFunction(c.function_space)

    mesh.Compile_Form(q * v * dx + c * v * mesh.get_Boundary_Integrator())
    mesh.Compile_Form([c * v * dx, None])
    mesh.Compile_Form(c * v * dx(degree=mesh.quadrature_degree, scheme="Gauss-Jacobi"))


def test_compile_form_rejects_integrals_without_the_mesh_rule():
    mesh = _mesh()
    c = mesh.Add_Field("c", "Concentration", "CG", 2)
    q = mesh.Add_Quadrature_Field("q", "Samples", ())
    dx = mesh.Get_Domain_Integrator()
    v = ufl.TestFunction(c.function_space)
    wrong_degree = "does not use the mesh's quadrature degree 4"
    wrong_field = "contains a quadrature field that is not on the mesh's rule"

    cases = [
        (c * v * ufl.dx(domain=mesh.mesh), wrong_degree),                       # estimated degree
        (c * v * dx(metadata={"quadrature_rule": "Gauss-Jacobi"}), wrong_degree),  # metadata replaced, degree lost
        (c * v * dx(degree=2), wrong_degree),
        ([[c * v * dx], [c * v * ufl.ds(domain=mesh.mesh)]], wrong_degree),
        (q * v * dx(degree=4, scheme="Gauss-Jacobi"), wrong_field),             # FFCx would ignore the scheme
        (q * v * mesh.get_Boundary_Integrator(), wrong_field),                  # cell points on facets
    ]
    for form, message in cases:
        with pytest.raises(ValueError, match=message):
            mesh.Compile_Form(form)


class PlainMeasureReaction(BaseModel):
    """Test-only model: a reaction term integrated with a plain UFL measure (``plain``) or the mesh's measure."""

    MODEL_TYPE = "Test:PlainMeasureReaction"

    def __init__(self, name, params, mesh):
        super().__init__(name, params, mesh)
        self.plain = self.params.Models[self.name]["plain"]
        mesh.Add_Field("c", "Concentration", "CG", 1)
        mesh.Add_TestFunction("c", 0)

    def Get_Weak_Form(self, time_constant, dt_constant, step: int):
        dx = ufl.dx(domain=self.mesh.mesh) if self.plain else self.mesh.Get_Domain_Integrator()
        c, c_t, c_tr = (self.mesh.Get_Field("c", step=0), self.mesh.Get_TestFunction("c", 0), self.mesh.Get_Trial_Function("c", 0))
        return c_t * c_tr * dx, c_t * (c - 1.0) * dx


@pytest.mark.parametrize("plain", [True, False])
def test_the_weak_forms_of_a_step_are_checked_when_they_are_compiled(plain):
    params = two_squared.Sample_Parameters()
    params.Solution_Steps = {"c": 0}
    params.Field_Orders = {"c": 1}
    params.ModelNames = ["reaction"]
    params.Models = {"reaction": {"Type": PlainMeasureReaction.MODEL_TYPE, "plain": plain}}
    params.dt = 1.0
    mesh = Mesh(params)
    physics = Physics(mesh, params)
    physics.Initialize_Fields()

    if plain:
        with pytest.raises(ValueError, match="does not use the mesh's quadrature degree"):
            physics.Get_Kmat_Fvec(0)
    else:
        K, F = physics.Get_Kmat_Fvec(0)
        assert F.norm() > 0.0
