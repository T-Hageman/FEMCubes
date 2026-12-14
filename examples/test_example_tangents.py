"""The tangent of every step of every example is the derivative of its residual.

Each example case is set up as with ``--quick`` and run for its short time span (serially, in this process; the ice
shelf for one increment only); the
solution fields are then perturbed smoothly (by 10 %, and zero phase fields and multipliers by 0.05), so that bounds,
active sets and the nonlinear branches of the models are reached in parts of the domain. For every step and every
field block j of the step, the tangent applied to a random direction d_j is compared with the central difference of
the residual (steps 1e-6 and 1e-7 of the scaled direction, the smaller error kept) as the solvers assemble it (``Physics.Get_Fvec``: the weak forms and the ``Add_KF`` terms of all models,
with the fields of the other steps and the committed history fixed), on the rows without Dirichlet conditions. The
error of each block is relative to the largest response of its row block, ``max_j |K_ij d_j|``.

A residual integrated at other points than its tangent (one quadrature rule per block integral) shows up as an error
of order 1e-2; the expected error is that of the central difference, about 1e-8.

The blocks whose tangent is known not to be that derivative are listed in ``KNOWN_INEXACT`` with their measured
error and the reason. Such a block has to stay below ``KNOWN_FACTOR`` times its measured error, and above the
tolerance: a block that has become consistent fails the test until it is taken off the list. Every other block of the
same case is held to the tolerance. Run with::

    pytest examples/test_example_tangents.py -n 8
"""

import importlib.util
import inspect
import sys
from pathlib import Path

import numpy as np
import pytest
import ufl
from dolfinx import fem

from femcubes.core.mesh.mesh import Mesh
from femcubes.core.physics.physics import Physics
from femcubes.core.solvers.time_solver import TimeSolver

EXAMPLES = Path(__file__).resolve().parent
TOLERANCE = 1.0e-6

# (script, case); every case of every example.
CASES = [
    ("fracture/cohesive_phasefield.py", "full_plate"),
    ("fracture/cohesive_phasefield.py", "single_edge_notched"),
    ("fracture/cohesive_phasefield.py", "dynamic"),
    ("fracture/viscoelastic_fracture.py", None),
    ("fracture/torsion_cylinder.py", None),
    ("fracture/multidomain_tensile_bar.py", "at1"),
    ("fracture/multidomain_tensile_bar.py", "cohesive"),
    ("electrochemistry/corrosion_pit.py", None),
    ("electrochemistry/electrolyte_metal.py", None),
    *[("glaciology/ice_cliffs.py", case) for case in ("le_cohesive", "ve_cohesive", "le_split", "ve_split")],
    *[("glaciology/ice_shelf_front.py", case) for case in ("profile", "uniform")],
    ("glaciology/shallow_ice.py", "slope"),
    ("glaciology/shallow_ice.py", "flat"),
    *[("glaciology/tensile_ice.py", case) for case in ("ve", "le", "ve_cohesive", "le_cohesive")],
]

# Reasons of the known inexact blocks. Only the first is by design; the others are open.
_PICARD = "Picard-type viscosity linearization, documented in Glaciology:ShallowIce (by design)"
_SPECIES_E = "rows of the species with respect to E, the same with every quadrature rule and difference step; not resolved"
_SPECIES = "diagonal block of a species, the same with every difference step; not resolved"
_ICE = "displacement step of the ice model, 8.8e-3 with the difference step 1e-6; not resolved"
_VISCO = "displacement step, the same with every difference step: viscoelastic kernel; not resolved"

# Blocks whose tangent is not the derivative of the residual for another reason than the quadrature rule:
# {(script, case): {(step, row, column): (measured error, reason)}}.
KNOWN_FACTOR = 2.0
KNOWN_INEXACT = {
    ("glaciology/shallow_ice.py", "slope"): {(0, "v", "v"): (3.03e-1, _PICARD)},
    ("glaciology/shallow_ice.py", "flat"): {(0, "v", "v"): (2.95e-1, _PICARD)},
    ("electrochemistry/electrolyte_metal.py", None): {
        (0, "Na+", "E"): (1.66e-4, _SPECIES_E),
        (0, "Cl-", "E"): (1.72e-4, _SPECIES_E),
        (0, "OH-", "E"): (3.79e-5, _SPECIES_E),
        (0, "Na+", "Na+"): (5.41e-6, _SPECIES),
        (0, "Cl-", "Cl-"): (6.52e-6, _SPECIES),
        (0, "OH-", "OH-"): (7.86e-6, _SPECIES),
    },
    ("electrochemistry/corrosion_pit.py", None): {
        (0, "Na+", "E"): (1.96e-6, _SPECIES_E),
        (0, "Cl-", "E"): (3.00e-6, _SPECIES_E),
        (0, "FeOH+", "E"): (1.57e-6, _SPECIES_E),
    },
    ("glaciology/ice_shelf_front.py", "profile"): {(0, "u", "u"): (7.76e-3, _ICE)},
    ("glaciology/ice_shelf_front.py", "uniform"): {(0, "u", "u"): (7.76e-3, _ICE)},
    ("fracture/viscoelastic_fracture.py", None): {(0, "u", "u"): (2.36e-6, _VISCO)},
}


def _example_module(script):
    """PRIVATE: import an example script as a module (its ``__main__`` block does not run)."""
    path = EXAMPLES / script
    spec = importlib.util.spec_from_file_location(f"example_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _quick_state(script, case, output_dir):
    """PRIVATE: the physics of one example case at the end of its quick run."""
    module = _example_module(script)
    accepted = inspect.signature(module.build_params).parameters
    settings = {key: value for key, value in {"quick": True, "plots": False, "output_dir": output_dir}.items() if key in accepted}
    params = module.build_params(case, **settings) if case is not None and "case" in accepted else module.build_params(**settings)
    params.output_dir = str(output_dir)
    params.record_movie = False
    if script.endswith("ice_shelf_front.py"):
        params.end_time = params.start_time + 0.1 * params.dt  # one increment; its quick run cuts dt to minutes
    for name in ("Plot_Fields", "Plot_Measures", "Plot_RO_Fields", "Plot_Isosurfaces"):
        if hasattr(params, name):
            setattr(params, name, [])
    mesh = Mesh(params)
    physics = Physics(mesh, params)
    physics.Initialize_Fields()
    if script.endswith("shallow_ice.py"):
        # The initial state that the script sets in run()
        x = ufl.SpatialCoordinate(mesh.mesh)[0]
        mesh.Set_From_Expression("z", 0.02 * (params.Lx - x) if case == "slope" else 0.0 * x)
        mesh.Constant_Field("T", 0.0)
        front = max(4.0 * params.dx, params.Level_Set["Transition_Width"])
        mesh.Set_From_Expression("h", ufl.conditional(ufl.le(x, front), 100, 0.0))
        mesh.Set_From_Expression("LS", front - x)
        mesh.Copy_Field("LS", "LSOld")
        physics.commit()
    TimeSolver(params, physics).run()
    return mesh, physics


def _perturb(mesh, amplitude=0.1):
    """PRIVATE: add a smooth perturbation to every solution field on the mesh (not to global fields).

    The shape is interpolated into the field's space: the coefficients of the CG fields (Bernstein basis) are not
    nodal values. One-signed fields are scaled, so they keep their sign.
    """
    for names in mesh.step_fields.values():
        for name in names:
            if mesh.Is_Global_Field(name):
                continue
            field = mesh.fields[name]
            space = field.function_space
            lower, upper = space.mesh.geometry.x.min(axis=0), space.mesh.geometry.x.max(axis=0)
            size = np.where(upper > lower, upper - lower, 1.0)
            components = int(np.prod(space.value_shape)) if len(space.value_shape) else 1

            def shape(x, lower=lower, size=size, components=components):
                s = np.sin(2.0 * np.pi * (x[0] - lower[0]) / size[0] + 1.0) * np.cos(3.0 * np.pi * (x[1] - lower[1]) / size[1] + 0.5)
                return s if components == 1 else np.tile(s, (components, 1))

            bump = fem.Function(space)
            bump.interpolate(shape)
            values = field.x.array
            if np.any(values):
                if np.all(values >= 0.0) or np.all(values <= 0.0):
                    # scaled, and moved away from zero, so that no value sits exactly on a kink at 0 (e.g. the
                    # nodes without ice of a thickness field), where a central difference averages two branches
                    sign = 1.0 if np.all(values >= 0.0) else -1.0
                    values *= 1.0 + amplitude * bump.x.array
                    values += sign * 0.05 * amplitude * np.sqrt(np.mean(values ** 2)) * (2.0 + bump.x.array)
                else:
                    values += amplitude * np.sqrt(np.mean(values ** 2)) * bump.x.array
            elif "phasefield" in name or "Multiplier" in name:
                values += 0.5 * amplitude * bump.x.array
            field.x.scatter_forward()


def _tangent_errors(physics, step, eps, seed=0):
    """PRIVATE: ``{(row, column): |FD - K d| / max_j |K d_j| of the row block}`` of one step (serial)."""
    mesh = physics.mesh
    names = list(mesh.step_fields[step])
    offsets = mesh.get_step_block_offsets(step)
    K, F = physics.Get_Kmat_Fvec(step)
    K = K.copy()
    free = np.ones(F.getLocalSize(), dtype=bool)
    free[np.asarray(physics.Get_Dirichlet_Rows(step), dtype=np.int64)] = False
    rng = np.random.default_rng(seed)
    differences, responses = {}, {}
    for j, column in enumerate(names):
        a, b = offsets[j], offsets[j + 1]
        values = mesh.fields[column].x.array[: b - a]
        d = np.zeros(F.getLocalSize())
        d[a:b] = rng.standard_normal(b - a) * (np.sqrt(np.mean(values ** 2)) if np.any(values) else 1.0)
        d[~free] = 0.0
        direction, Kd = F.duplicate(), F.duplicate()
        direction.setArray(d)
        K.mult(direction, Kd)
        Kd = Kd.getArray().copy()
        direction.scale(eps)
        mesh.update_step_from_vector(direction, step)
        plus = physics.Get_Fvec(step).getArray().copy()
        direction.scale(-2.0)
        mesh.update_step_from_vector(direction, step)
        minus = physics.Get_Fvec(step).getArray().copy()
        direction.scale(-0.5)
        mesh.update_step_from_vector(direction, step)
        fd = (plus - minus) / (2.0 * eps)
        for i, row in enumerate(names):
            rows = np.zeros(F.getLocalSize(), dtype=bool)
            rows[offsets[i]:offsets[i + 1]] = True
            rows &= free
            differences[(row, column)] = np.linalg.norm(fd[rows] - Kd[rows])
            responses[(row, column)] = np.linalg.norm(Kd[rows])
    physics.Get_Fvec(step)
    scale = {row: max(responses[(row, column)] for column in names) for row in names}
    return {key: (value / scale[key[0]] if scale[key[0]] > 0.0 else 0.0) for key, value in differences.items()}


def _block_failures(step, errors, known):
    """PRIVATE: messages for the blocks ``errors`` (``{(row, column): error}``) of ``step`` that break their limit:
    the tolerance, or for a block in ``known`` (``{(step, row, column): (measured error, reason)}``) the band from
    the tolerance to ``KNOWN_FACTOR`` times its measured error."""
    failures = []
    for (row, column), error in errors.items():
        label = f"step {step}: d F[{row}] / d {column}: error {error:.2e}"
        if (step, row, column) not in known:
            if not error < TOLERANCE:
                failures.append(f"{label}, tolerance {TOLERANCE:.0e}")
            continue
        measured, reason = known[(step, row, column)]
        if not error < KNOWN_FACTOR * measured:
            failures.append(f"{label}, above {KNOWN_FACTOR:g} times the {measured:.2e} of KNOWN_INEXACT ({reason})")
        elif error < TOLERANCE:
            failures.append(f"{label}, consistent now: remove the block from KNOWN_INEXACT ({reason})")
    return failures


@pytest.mark.examples
@pytest.mark.slow
@pytest.mark.parametrize("script, case", CASES, ids=[f"{script} {case}" if case else script for script, case in CASES])
def test_the_tangent_of_every_step_is_the_derivative_of_its_residual(script, case, tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", [str(EXAMPLES / script)])
    mesh, physics = _quick_state(script, case, tmp_path)
    _perturb(mesh)

    known = KNOWN_INEXACT.get((script, case), {})
    failures, blocks = [], set()
    for step in sorted(mesh.step_fields):
        # A tangent error does not depend on the difference step; truncation (kinks, curvature) grows with it and
        # round-off falls with it, so the smaller of the two errors of each block is kept.
        coarse, fine = _tangent_errors(physics, step, 1.0e-6), _tangent_errors(physics, step, 1.0e-7)
        errors = {block: min(coarse[block], fine[block]) for block in coarse}
        blocks.update((step, *block) for block in errors)
        failures += _block_failures(step, errors, known)
    assert not failures, "\n".join(failures)
    assert set(known) <= blocks, f"KNOWN_INEXACT names blocks this case does not have: {sorted(set(known) - blocks)}"


def test_known_inexact_blocks_belong_to_listed_cases():
    assert set(KNOWN_INEXACT) <= set(CASES)


@pytest.mark.parametrize("error, expected", [
    (1.0e-9, []),                                   # consistent block
    (5.0e-6, ["tolerance"]),                        # inexact block that is not listed
])
def test_an_unlisted_block_is_held_to_the_tolerance(error, expected):
    failures = _block_failures(0, {("u", "u"): error}, {})
    assert len(failures) == len(expected) and all(word in failure for word, failure in zip(expected, failures))


@pytest.mark.parametrize("error, expected", [
    (1.0e-3, []),                                   # as measured
    (1.9e-3, []),                                   # inside the band
    (2.1e-3, ["above"]),                            # got worse
    (1.0e-9, ["remove the block"]),                 # fixed: the entry is stale
])
def test_a_listed_block_stays_between_the_tolerance_and_its_bound(error, expected):
    failures = _block_failures(0, {("u", "u"): error, ("u", "p"): 1.0e-9}, {(0, "u", "u"): (1.0e-3, "reason")})
    assert len(failures) == len(expected) and all(word in failure for word, failure in zip(expected, failures))
