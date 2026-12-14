"""The family of the displacement of the solid models, set by ``Field_Families["u"]`` ("CG" by default).

Contracts: every model registering ``u`` reads the one setting, so the registrations agree; a family the models do not
support, or ``"CG_Bubble"`` of another order than 2, is rejected; with ``"CG_Bubble"`` a linear-elastic and a cohesive
viscoelastic solid pass the patch test exactly, as with ``"CG"``.
"""

import numpy as np
import pytest
import ufl
from dolfinx import fem
from mpi4py import MPI

from femcubes.core.mesh.mesh import Mesh
from femcubes.core.params_template import ParamsTemplate
from femcubes.core.physics.physics import Physics
from femcubes.core.solvers.time_solver import TimeSolver
from femcubes.solids.linear_elastic import LinearElastic
from femcubes.solids.tests.test_subdomain_solid_models import _assemble, _build_params as _two_square_params
from femcubes.poromechanics.tests.test_poroelastic import _build_params as _poroelastic_params
import femcubes.boundary

DISPLACEMENT_FIELDS = ("u", "uOld", "v", "vOld", "a", "aOld")
#: The models of the core that register u (the glaciology solids derive from them).
SOLID_MODELS = (
    "Solid:LinearElastic",
    "Solid:SplitLinearElastic",
    "Solid:ViscoElastic",
    "Solid:SplitViscoElastic",
    "Solid:Cohesive_LinearElastic",
    "Solid:Cohesive_ViscoElastic",
    "Solid:Cohesive_ViscoElastic_Kernel",
)
#: Imposed strain of the patch tests: small enough to stay below the strength of the cohesive solid.
STRAIN = 1.0e-5
LAME, SHEAR = 4.0e9, 3.0e9


def _patch_params(dim, model_type, families):
    """Uniaxial tension of a unit square (cube): normal displacements fixed on three faces, ``STRAIN`` on the fourth."""

    class Params(ParamsTemplate):
        MeshType = "Rectangle"
        Lx = 1.0
        Ly = 1.0
        dx = 0.5
        Materials = {"Solid": {
            "Lame": LAME, "Shear": SHEAR, "Bulk": LAME + 2.0 * SHEAR / 3.0, "Density": 1.0,
            "Inertia": False, "LE_Damping": 0.0,
            "Visc_Type": "Newtonian", "Viscosity": 1.0e10,
            "f_t": 1.0e6, "f_s": 2.0e6, "Gc": 1.0, "ell": 0.1,
        }}
        gravity = 0.0
        Solution_Steps = {"u": 0}
        Field_Orders = {"u": 2}
        start_time = 0.0
        end_time = 1.0
        dt = 1.0
        Newmark_Beta = 0.25
        Newmark_Gamma = 0.5
        output_dir = None

    params = Params()
    params.dim = dim
    if dim == 3:
        params.Lz = 1.0
    if families is not None:
        params.Field_Families = families
    # Faces normal to x, y (and z): the 2-D Rectangle names them left/right and bottom/top, the 3-D one front/back,
    # left/right and bottom/top.
    fixed = {2: (("left", "u_x"), ("bottom", "u_y")), 3: (("front", "u_x"), ("left", "u_y"), ("bottom", "u_z"))}[dim]
    pulled = {2: "right", 3: "back"}[dim]
    params.Models = {"Solid": {"Type": model_type, "Material": "Solid"}}
    for boundary, field in fixed:
        params.Models[f"Fix_{boundary}"] = {"Type": "Boundary:PrescribedValue", "boundary": boundary, "field": field, "value": 0.0}
    params.Models["Pull"] = {"Type": "Boundary:PrescribedValue", "boundary": pulled, "field": "u_x", "value": STRAIN}
    params.ModelNames = list(params.Models)
    return params


def _exact_displacement(dim, x):
    """Linear displacement of the patch test: plane strain in 2-D, uniaxial stress in 3-D."""
    if dim == 2:
        return ufl.as_vector((STRAIN * x[0], -LAME / (LAME + 2.0 * SHEAR) * STRAIN * x[1]))
    poisson = LAME / (2.0 * (LAME + SHEAR))
    return ufl.as_vector((STRAIN * x[0], -poisson * STRAIN * x[1], -poisson * STRAIN * x[2]))


def _solve(params, prepare=None):
    mesh = Mesh(params)
    if prepare is not None:
        prepare(mesh)
    physics = Physics(mesh, params)
    physics.Initialize_Fields()
    TimeSolver(params, physics).run()
    return mesh


def _relative_error(mesh, dim):
    u = mesh.Get_Field("u")
    exact = _exact_displacement(dim, ufl.SpatialCoordinate(mesh.mesh))
    measure = ufl.dx(metadata={"quadrature_degree": 8})
    error, norm = (mesh.mesh.comm.allreduce(fem.assemble_scalar(fem.form(ufl.inner(w, w) * measure)), op=MPI.SUM)
                   for w in (u - exact, exact))
    return np.sqrt(error / norm)


def _strain_deviation(mesh):
    """L2 norm of the deviation of the strain from its mean over the unit domain (zero for a homogeneous strain)."""
    strain = ufl.sym(ufl.grad(mesh.Get_Field("u")))
    comm = mesh.mesh.comm
    mean = ufl.as_matrix([[comm.allreduce(fem.assemble_scalar(fem.form(strain[i, j] * ufl.dx)), op=MPI.SUM)
                           for j in range(strain.ufl_shape[1])] for i in range(strain.ufl_shape[0])])
    measure = ufl.dx(metadata={"quadrature_degree": 8})
    return np.sqrt(comm.allreduce(fem.assemble_scalar(fem.form(ufl.inner(strain - mean, strain - mean) * measure)), op=MPI.SUM))


def _shared_u_params():
    """Two squares: a cohesive viscoelastic solid on the left and a linear-elastic one on the right, both registering u."""
    params = _two_square_params("Solid:Cohesive_ViscoElastic", {"Left": ("domain:left", "Ice"), "Right": ("domain:right", "Stiff")})
    params.Models["Right"] = {"Type": "Solid:LinearElastic", "Material": "Stiff", "domain": "domain:right"}
    return params


def _with_prescribed_phasefield(mesh):
    mesh.Add_Field("phasefield", "Prescribed damage", "CG", 1)
    mesh.Add_Field("phasefieldOld", "Previous damage", "CG", 1)


# ----------------------------------------------------------------------
# The setting
# ----------------------------------------------------------------------

def test_without_field_families_the_displacement_is_cg():
    physics, *_ = _assemble(_shared_u_params())
    for name in DISPLACEMENT_FIELDS:
        assert physics.mesh.field_definitions[name].family == "CG"


def test_models_sharing_u_register_it_in_the_family_of_field_families():
    params = _shared_u_params()
    params.Field_Orders["u"] = 2
    params.Quadrature_Degree = 4
    params.Field_Families = {"u": "CG_Bubble"}
    physics, _primary, K, F = _assemble(params)
    mesh = physics.mesh

    assert mesh.Get_Field_Support("u").domain_names == ("domain:left", "domain:right")
    for name in DISPLACEMENT_FIELDS:
        assert mesh.field_definitions[name].family == "CG_Bubble"
        assert mesh.field_definitions[name].degree == 2
    assert np.isfinite(K.norm()) and K.norm() > 0.0
    assert np.isfinite(F.norm()) and F.norm() > 0.0


@pytest.mark.parametrize("model_type", SOLID_MODELS)
def test_every_solid_model_registers_u_in_the_family_of_field_families(model_type):
    params = _two_square_params(model_type, {"Solid": (None, "Ice")})
    params.Field_Orders["u"] = 2
    params.Quadrature_Degree = 4
    params.Field_Families = {"u": "CG_Bubble"}
    physics, _primary, K, F = _assemble(params)

    for name in DISPLACEMENT_FIELDS:
        assert physics.mesh.field_definitions[name].family == "CG_Bubble"
    assert np.isfinite(K.norm()) and K.norm() > 0.0
    assert np.isfinite(F.norm())


def test_the_pore_pressure_model_registers_u_in_the_family_of_the_solid():
    params = _poroelastic_params(Monolithic=True)
    params.Field_Families = {"u": "CG_Bubble"}
    mesh = Mesh(params)
    physics = Physics(mesh, params)
    physics.Initialize_Fields()

    for name in DISPLACEMENT_FIELDS:
        assert mesh.field_definitions[name].family == "CG_Bubble"
    assert mesh.field_definitions["pw"].family == "CG"
    K, F = physics.Get_Kmat_Fvec(0)
    assert np.isfinite(K.norm()) and np.isfinite(F.norm())


def test_a_registration_of_u_in_another_family_conflicts():
    """What the setting avoids: a model registering u as CG after u exists in the bubble space."""
    params = _patch_params(2, "Solid:LinearElastic", None)
    mesh = Mesh(params)
    mesh.Add_Vector_Field("u", "Displacement [m]", "CG_Bubble", 2, 2)
    with pytest.raises(ValueError, match="Field 'u' is already registered with an incompatible definition"):
        LinearElastic("Solid", params, mesh)

    params.Field_Families = {"u": "CG_Bubble"}
    LinearElastic("Solid", params, mesh)
    assert mesh.field_definitions["aOld"].family == "CG_Bubble"


@pytest.mark.parametrize(
    "families, orders, message",
    [
        ({"u": "DG"}, {"u": 2}, r"Field_Families\['u'\] must be one of \['CG', 'CG_Bubble'\]"),
        ({"u": "CG_Bubble"}, {"u": 1}, "CG_Bubble fields are quadratic"),
        ({"u": "CG_Bubble"}, {"u": 3}, "CG_Bubble fields are quadratic"),
    ],
)
def test_an_unsupported_family_of_u_is_rejected(families, orders, message):
    params = _patch_params(2, "Solid:LinearElastic", families)
    params.Field_Orders = orders
    mesh = Mesh(params)
    with pytest.raises(ValueError, match=message):
        LinearElastic("Solid", params, mesh)
    assert "u" not in mesh.fields


# ----------------------------------------------------------------------
# Solves on the bubble space
# ----------------------------------------------------------------------

@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("family", ["CG", "CG_Bubble"])
def test_linear_elastic_patch_test_is_exact_for_both_families(dim, family):
    mesh = _solve(_patch_params(dim, "Solid:LinearElastic", {"u": family}))

    assert mesh.field_definitions["u"].family == family
    assert _relative_error(mesh, dim) < 1.0e-10
    sigma = mesh.Get_Field("sigma").x.array.reshape(-1, 6)
    if dim == 2:  # plane strain, sigma_yy = 0
        expected_xx, zero = 4.0 * SHEAR * (LAME + SHEAR) / (LAME + 2.0 * SHEAR) * STRAIN, [1, 3, 4, 5]
    else:  # uniaxial stress: Young's modulus
        expected_xx, zero = SHEAR * (3.0 * LAME + 2.0 * SHEAR) / (LAME + SHEAR) * STRAIN, [1, 2, 3, 4, 5]
    np.testing.assert_allclose(sigma[:, 0], expected_xx, rtol=1.0e-9)
    np.testing.assert_allclose(sigma[:, zero], 0.0, atol=1.0e-9 * expected_xx)


@pytest.mark.parametrize("dim", [2, pytest.param(3, marks=pytest.mark.full_model)])
def test_cohesive_viscoelastic_patch_test_is_exact_for_both_families(dim):
    """Creep over one step keeps the state homogeneous, which both spaces contain: the same stress at every point."""
    stresses = {}
    for family in ("CG", "CG_Bubble"):
        mesh = _solve(_patch_params(dim, "Solid:Cohesive_ViscoElastic", {"u": family}), prepare=_with_prescribed_phasefield)

        assert mesh.field_definitions["u"].family == family
        assert _strain_deviation(mesh) < 1.0e-10 * STRAIN
        sigma = mesh.Get_Field("sigma").x.array.reshape(-1, 6)
        np.testing.assert_allclose(sigma - sigma[0], 0.0, atol=1.0e-9 * np.abs(sigma[0]).max())
        assert np.abs(mesh.Get_Field("Plastic_Strain").x.array).max() > 0.0
        np.testing.assert_allclose(mesh.Get_Field("eta").x.array, 0.0, atol=1.0e-14)
        stresses[family] = sigma[0]
    assert stresses["CG"][0] > 0.0
    np.testing.assert_allclose(stresses["CG_Bubble"], stresses["CG"], rtol=0.0, atol=1.0e-9 * stresses["CG"][0])
