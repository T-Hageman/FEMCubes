"""Tensile loading of a notched ice block, elastic or viscoelastic, with two fracture models.

A 200 x 130 m ice block with surface notches is fixed on its left edge and
bed, and pulled on its right edge at a constant velocity (``--rate``, by
default 3e-7 m/s, at which creep changes the response). The same set-up runs
with

* ``le`` / ``ve`` -- standard (HO-AT2) phase-field fracture of an elastic or
  viscoelastic (Glen creep) solid,
* ``le_cohesive`` / ``ve_cohesive`` -- the cohesive phase-field model (strength
  surface ``r2_opening``), without and with Glen creep.

All cases have the same tensile strength, fracture energy and phase-field
length scale (5 m), and use the higher-order crack density HO-AT2. The 10 m
background mesh is refined adaptively to elements of 2.5 m where the phase
field appears.

Run with::

    mpirun -n 8 python examples/glaciology/tensile_ice.py --case ve
    mpirun -n 8 python examples/glaciology/tensile_ice.py --case ve --rate 1e-5

Options: ``--rate`` (pulling velocity, m/s), ``--n-notches``, ``--quick``
(short smoke run), ``--no-plots``, ``--output-dir DIR`` (default
``results/tensile_ice/<case>`` next to this script).
"""
from pathlib import Path
from time import time

from femcubes import LinearSolver, Mesh, ParamsTemplate, Physics, TimeSolver
from femcubes.core.mesh.refinement import FieldThresholdIndicatorConfig, RefinementConfig
from femcubes.core.utils.example_utils import default_output_dir, parse_example_arguments
from femcubes.core.utils.maths_utils import ft_to_Gc
from femcubes.core.utils.mpi_utils import isolate_jit_cache, mprint

# Importing the model packages registers their models with Physics.
import femcubes.boundary  # noqa: F401
import femcubes.solids  # noqa: F401

# Solid model of each case (--case), and the extra command-line options with their defaults
SOLID_MODELS = {
    "ve": "Solid:ViscoElastic",
    "le": "Solid:LinearElastic",
    "ve_cohesive": "Solid:Cohesive_ViscoElastic",
    "le_cohesive": "Solid:Cohesive_LinearElastic",
}
CASES = list(SOLID_MODELS)
OPTIONS = {"rate": 3.0e-7, "n_notches": 1}
# Phase-field length scale (m), the same in all cases, and the element size of the refined crack band (m). The fully
# damaged core of the HO-AT2 profile is wider than that of AT2 at the same length scale, so ELL / 2 resolves it.
ELL = 5.0
CRACK_BAND_SIZE = ELL / 2
BACKGROUND_SIZE = 10.0          # Element size away from the crack (m)
# Displacement of the right edge per time step (m), and at which the run ends if the block has not failed (m)
DISPLACEMENT_STEP = 1.0e-4
DISPLACEMENT_END = 2.5e-2


def build_params(case: str = "ve", rate: float = 3.0e-7, n_notches: int = 1, quick: bool = False, plots: bool = True,
                 output_dir: Path | None = None):
    """Return the parameters of one case; ``quick`` gives a short run."""
    if case not in CASES:
        raise ValueError(f"Unknown case {case!r}; choose from {CASES}.")
    if rate <= 0.0:
        raise ValueError("rate must be positive.")
    if n_notches < 0:
        raise ValueError("n_notches must be non-negative.")
    cohesive = case in ("le_cohesive", "ve_cohesive")
    results_dir = output_dir  # the class body below has its own output_dir parameter

    class Params(ParamsTemplate):
        Global_Measures: dict = {}      # Scalar results of the models (forces, crack depth), filled during the run

        ## Mesh: geometry and element size, read by the mesh generator named in MeshType
        MeshType: str = "Rectangle_Notches"
        dx: float = BACKGROUND_SIZE     # Background element size (m)
        dim: int = 2
        Lx: float = 200.0               # Block length (m)
        Ly: float = 130.0               # Ice thickness (m); the bed is y = 0
        nNotches: int = n_notches       # Number of surface notches, evenly spaced along x
        Notch_Width: float = 1.0        # (m)
        Notch_Depth: float = 25.0       # Depth below the surface (m)

        ## Mesh refinement: refine where the phase field appears. The standard model damages the ice wherever it is
        ## strained, up to about 0.02 away from the notch at the peak load, so its threshold is 0.05; the cohesive
        ## model has a wide band of low phase field ahead of the crack, which a threshold of 0.1 leaves out
        MeshRefinement = RefinementConfig(
            enabled=True,
            # Mark the cells whose largest phase-field value is at least the threshold
            indicator=FieldThresholdIndicatorConfig(field="phasefield", threshold=0.1 if cohesive else 0.05,
                                                    reduction="cell_max", comparison="greater_equal"),
            target_h=CRACK_BAND_SIZE,   # Refine the marked cells down to this element size (m)
            buffer_layers=2,            # Also refine within buffer_layers * target_h of the marked cells
            check_interval=1,           # Check for refinement every n-th time step
            max_levels_per_step=6,      # Refinement passes per time step, each re-solving the same step
            max_events=int(1e99),       # Limit on the total number of refinements (none here)
            repartition=True,           # Rebalance the cells over the MPI ranks after a refinement ...
            repartition_imbalance_threshold=1.1,  # ... when max / mean cells per rank exceeds this
            replot_on_refinement=plots,  # Redraw the mesh plot after each refinement
            save_remesh_animations=False,  # No mesh_refinement.mp4
        )

        ## Materials (not every entry is used by every case)
        Materials: dict = {}
        Materials["Ice"] = {
            "Density": 910.0,           # (kg/m^3)
            "Youngs": 9.5e9,            # Young's modulus (Pa)
            "Poisson": 0.35,
            "Visc_Type": "Glen",        # Creep law of the viscoelastic cases (none in the elastic ones)
            "Glen_n": 3.0,              # Glen's flow law exponent
            "Glen_A": 1e-24,            # Glen's flow law rate factor (Pa^-n s^-1)
            "LE_Damping": 1.0e2,        # Damping coefficient (Pa s/m^2)
            "ell": ELL,                 # Phase-field length scale (m)
            "f_t": 0.4e6,               # Tensile strength (Pa)
            "f_s": 1.5e6,               # Shear strength (Pa); shapes the tensile part of r2_opening, cohesive models only
            "pf_damping": 0.0,          # Viscous damping of the phase field (J s/m^3)
            "PF_formulation": "HO-AT2",  # Phase-field crack density: "AT1", "AT2", or their higher-order "HO-" forms
            "FailureType": "r2_opening",  # Cohesive strength surface: opening along the principal directions only
            "Inertia": True,            # Include the inertia term
            "kappa": 1.0e-6,            # Residual stiffness of fully damaged material (-)
        }
        ice = Materials["Ice"]
        # Elastic constants derived from Youngs and Poisson, as read by the solid models
        ice["Shear"] = ice["Youngs"] / (2.0 * (1.0 + ice["Poisson"]))
        ice["Bulk"] = ice["Youngs"] / (3.0 * (1.0 - 2.0 * ice["Poisson"]))
        ice["Lame"] = ice["Shear"] * (2.0 * ice["Poisson"]) / (1.0 - 2.0 * ice["Poisson"])
        # Fracture energy (J/m^2), the same in all cases: the value at which the standard model at the length scale
        # ELL has the strength f_t, 798 J/m^2. The cohesive model has the strength f_t at any Gc and length scale.
        ice["Gc"] = ft_to_Gc(ice["f_t"], ice["Youngs"], ELL, ice["PF_formulation"])
        gravity: float = 0.0            # Gravitational acceleration along the last axis (m/s^2)

        ## Models: the fields, their staggered solution steps and the models acting on them
        Solution_Steps = {"u": 0, "phasefield": 1}  # Staggered step of each field: displacements first
        Field_Orders = {"u": 2, "phasefield": 2}  # Polynomial order of each field
        # Each entry is one model, built from its "Type"; boundary conditions are models as well
        Models: dict = {
            "Solid": {"Type": SOLID_MODELS[case],
                      "Material": "Ice",
                      "DamageModel": "PhaseField"
            },
            # Phase field driven by the solid's PsiField (cohesive) or ElasticEnergy; "Hist": the driving force
            # is kept at its maximum over time (history field)
            "pf": {"Type": "Solid:PhaseField",
                   "Material": "Ice",
                   "CDF_field": "PsiField" if cohesive else "ElasticEnergy",
                   "Irreversible_Method": "Hist"
            },
            "BC_Bottom": {"Type": "Boundary:PrescribedValue",
                          "boundary": "bottom",
                          "field": "u_y",
                          "value": 0.0
            },
            "BC_Left": {"Type": "Boundary:PrescribedValue",
                        "boundary": "left",
                        "field": "u_x",
                        "value": 0.0
            },
            # Right edge pulled at "rate" (m/s) through a penalty of stiffness "Dummy" (Pa/m); the run ends 50 steps
            # after the force has dropped below F_Cutoff times its peak
            "BC_Right": {"Type": "Boundary:DisplacementControl",
                         "boundary": "right",
                         "field": "u_x",
                         "rate": rate,
                         "Dummy": 1e12,
                         "F_Cutoff": 0.05
            },
            "CD": {"Type": "Solid:CrackDepthMeasure"},  # Writes the global measure Crack_Depth
        }
        ModelNames = list(Models)       # The models to build, in this order

        ## Solver: nonlinear and linear solvers of each time step
        Linear_Solver: LinearSolver = LinearSolver.LU  # Direct solver (MUMPS)
        n_passes: int = 5               # Maximum passes over the staggered steps; stops early once all have converged
        max_it: int = 30                # Maximum Newton iterations per step and pass
        line_search: bool = True
        line_search_lims: list = [1e-1, 1.0]  # Smallest and largest line-search step factor
        rel_tol: float = 1e-3           # Converged when the RMS residual is below rel_tol times that after the first update ...
        abs_tol: float = 1e-4           # ... or below abs_tol

        ## Time: steps of DISPLACEMENT_STEP of the right edge, up to DISPLACEMENT_END unless the block fails first
        ## (no spin-up: without gravity the block is unloaded before t = 0)
        start_time: float = 0.0
        end_time: float = DISPLACEMENT_END / rate
        dt: float = DISPLACEMENT_STEP / rate
        Newmark_Beta: float = 0.5625    # Newmark scheme with numerical damping
        Newmark_Gamma: float = 1.0
        # "Measure": a step whose Crack_Length_Change (from Solid:PhaseField) exceeds Target_Change (m) is
        # repeated with half the time step (down to dt_min). Otherwise dt grows by 1.2 per step up to dt_max.
        TimeStepControl = {"Type": "Measure",
                           "dt_min": 1.0e-8,
                           "dt_max": dt,
                           "Measure": "Crack_Length_Change",
                           "Target_Change": CRACK_BAND_SIZE
        }

        ## Output: time history file and live plots
        output_dir: str = str(results_dir / "Data") if results_dir is not None else None  # time_data.hdf5 (global measures)
        write_vtk: bool = False         # No field files
        write_hdf5: bool = False
        Plot_Fields: list = ["phasefield", "u_x"] if plots else []  # Fields plotted during the run
        Plot_Measures: list = [("BC_Right_u", "BC_Right_F"), ("t", "Crack_Depth")] if plots else []  # Global measures plotted as (x, y); "t" is the time
        record_movie: bool = plots and not quick  # Record the field plots as movies in movie_folder
        movie_fps: int = 10
        movie_folder: str = str(results_dir) if results_dir is not None else None

    params = Params()
    if quick:
        params.end_time = 2 * params.dt
    return params


def run(case: str = "ve", rate: float = 3.0e-7, n_notches: int = 1, quick: bool = False, plots: bool = True,
        output_dir: Path | None = None):
    """Run one case and save its figures to ``output_dir``."""
    isolate_jit_cache()
    output_dir = output_dir if output_dir is not None else default_output_dir(__file__, case)
    params = build_params(case, rate=rate, n_notches=n_notches, quick=quick, plots=plots, output_dir=output_dir)
    mprint(f"Case {case}, pulled at {rate:.2e} m/s, end time {params.end_time:.3e} s")

    start_time = time()
    mesh = Mesh(params)
    if plots:
        mesh.plot_mesh()
    physics = Physics(mesh, params)
    physics.Initialize_Fields()
    TimeSolver(params, physics).run()

    if plots:
        mesh.SavePlotsToFolder(str(output_dir))
        mprint(f"Figures saved to {output_dir}")
        mesh.Close_Plots()
    mprint(f"Run of case {case!r} finished in {time() - start_time:.1f} s")
    return mesh, physics


if __name__ == "__main__":
    args = parse_example_arguments(__file__, __doc__, cases=CASES, options=OPTIONS)
    run(args.case, **args.options, quick=args.quick, plots=args.plots, output_dir=args.output_dir)
