"""The tangent of the phase-field step is the derivative of its residual (at a fixed driving force).

Every block is compared with a central difference of the residual, at a state where the bounds of the
irreversibility methods are active in part of the domain and the driving force is a quadrature field, as the
solids write it. A quadrature rule that differs between a residual block and the tangent blocks of its derivative
(FFCx chooses one rule per block integral) shows up here as a relative error of order 1e-2.
"""

import numpy as np
import pytest
import ufl

import femcubes.solids  # noqa: F401  (registers Solid:PhaseField)
from femcubes.core.mesh.mesh import Mesh
from femcubes.core.params_template import ParamsTemplate
from femcubes.core.physics.physics import Physics
from femcubes.solids.phase_field import PhaseField

GC, ELL = 1.0, 0.25


def _phase_field_step(pf_formulation, method):
    """PRIVATE: physics of a phase-field step on a rectangle, its fields set to a state with a partly active bound."""

    class Params(ParamsTemplate):
        MeshType = "Rectangle"
        dim = 2
        Lx = 2.0
        Ly = 1.0
        dx = 0.125
        Global_Measures: dict = {}
        Materials: dict = {"Ice": {"Gc": GC, "ell": ELL, "kappa": 1.0e-3, "PF_formulation": pf_formulation}}
        Solution_Steps = {"phasefield": 0}
        Field_Orders = {"phasefield": 2}
        ModelNames: list = ["pf"]
        Models: dict = {"pf": {"Type": PhaseField.MODEL_TYPE, "Material": "Ice", "Irreversible_Method": method,
                               "CDF_field": "DrivingEnergy"}}
        t = 0.0
        dt = 1.0
        Plot_Fields: list = []
        Plot_Measures: list = []

    params = Params()
    mesh = Mesh(params)
    mesh.Add_Quadrature_Field("DrivingEnergy", "Crack driving energy", ())
    physics = Physics(mesh, params)
    physics.Initialize_Fields()
    x = ufl.SpatialCoordinate(mesh.mesh)
    s, c = ufl.sin(2.0 * np.pi * x[1]), ufl.cos(np.pi * x[0])
    mesh.Set_From_Expression("DrivingEnergy", GC / ELL * (0.5 + 0.25 * x[0]))
    mesh.Set_From_Expression("phasefieldOld", 0.25 + 0.0 * x[0])
    mesh.Set_From_Expression("phasefield", 0.2 + 0.1 * s)          # below and above phi_n
    if method == "AL":
        mesh.Set_From_Expression("LMultiplier_PF", 0.2 * c - 0.05)  # A = L + (phi - phi_n) changes sign
    if pf_formulation.startswith("HO"):
        mesh.Set_From_Expression("phasefield_grad", ufl.as_vector([0.1 * c, 0.2 * s]))
    return mesh, physics


CASES = [(f, m) for f in ("AT1", "AT2", "HO-AT1", "HO-AT2") for m in ("AL", "Penalty")]
CASES += [("AT2", "Hist"), ("HO-AT2", "Hist")]


@pytest.mark.parametrize("pf_formulation, method", CASES)
def test_tangent_is_the_derivative_of_the_residual(pf_formulation, method):
    mesh, physics = _phase_field_step(pf_formulation, method)
    K, F = physics.Get_Kmat_Fvec(0)
    names = mesh.step_fields[0]
    offsets = mesh.get_step_block_offsets(0)
    rng = np.random.default_rng(0)
    eps = 1.0e-7
    for j, column in enumerate(names):
        direction = F.duplicate()
        values = np.zeros(F.getLocalSize())
        values[offsets[j]:offsets[j + 1]] = rng.standard_normal(offsets[j + 1] - offsets[j])
        direction.setArray(values)
        tangent = F.duplicate()
        K.mult(direction, tangent)
        step = direction.copy()
        step.scale(eps)
        mesh.update_step_from_vector(step, 0)
        plus = physics.Get_Fvec(0).getArray().copy()
        step.scale(-2.0)
        mesh.update_step_from_vector(step, 0)
        minus = physics.Get_Fvec(0).getArray().copy()
        step.scale(-0.5)
        mesh.update_step_from_vector(step, 0)
        difference = (plus - minus) / (2.0 * eps)
        exact = tangent.getArray()
        for i, row in enumerate(names):
            rows = slice(offsets[i], offsets[i + 1])
            scale = max(np.linalg.norm(difference[rows]), np.linalg.norm(exact[rows]))
            if scale == 0.0:
                continue
            error = np.linalg.norm(difference[rows] - exact[rows]) / scale
            assert error < 1.0e-6, f"d F[{row}] / d {column}: relative error {error:.2e}"
