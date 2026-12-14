"""Dynamic fracture of a slotted cylinder in torsion (3-D).

A solid cylinder with a short surface slot at 45 degrees is twisted until it
breaks. Torsion loads the material in pure shear, whose largest principal
stress acts at 45 degrees to the axis, so the crack grows from the slot as a
helical surface. The strength-based cohesive model
(``Solid:Cohesive_LinearElastic``) uses the failure type
``r2_crack_frame``: the material fails by opening on the plane of the
largest principal stress, and the cohesive strain of a point that has
cracked is described in the frame of its crack, whose normal comes from the
phase field: an opening, a slip on the crack plane and, while the crack is
open, a strain in that plane. A crack that has opened then transfers no
stress, although the helical surface is nowhere aligned with the mesh.

Adaptive mesh refinement follows the cohesive strain (``etaNorm``). The run
ends by itself 50 steps after the torque has dropped below 5 % of its peak
(``Torque_Cutoff``). The phase field, its 0.5 isosurface (the crack), the
torque against the twist angle and the crack area are plotted.

The phase field uses the higher-order crack density ``HO-AT2`` with a quadratic
interpolation, which solves the phase field together with an auxiliary
gradient field. ``r2_crack_frame`` takes the crack normal from that field.

This is a long-running example: the full run reaches about 235 000 cells and
takes about 4.3 hours on 30 MPI ranks, with about 52 GB of memory. Run with::

    mpirun -n 30 python examples/fracture/torsion_cylinder.py

Options: ``--quick`` (short, coarse smoke run of the elastic loading only),
``--no-plots``, ``--output-dir DIR`` (default ``results/torsion_cylinder``
next to this script).
"""
from pathlib import Path
from time import time

from femcubes import LinearSolver, Mesh, ParamsTemplate, Physics, TimeSolver
from femcubes.core.mesh.refinement import FieldThresholdIndicatorConfig, RefinementConfig
from femcubes.core.utils.example_utils import default_output_dir, parse_example_arguments
from femcubes.core.utils.mpi_utils import isolate_jit_cache, mprint

# Importing the model packages registers their models with Physics.
import femcubes.boundary  # noqa: F401
import femcubes.solids  # noqa: F401


def build_params(quick: bool = False, plots: bool = True, output_dir: Path | None = None):
    """Return the parameters of the run; ``quick`` gives a coarse, short run."""
    results_dir = output_dir  # the class body below has its own output_dir parameter

    class Params(ParamsTemplate):
        ## Mesh: cylinder along z with a planar slot cut into its surface at mid-height
        MeshType: str = "Cylinder"
        dim: int = 3
        ell = 0.003                     # Phase-field length scale (m), also sets the refinement size
        R: float = 0.025                # Radius (m)
        Lz: float = 0.2                 # Length (m)
        dx: float = 0.005               # Background element size (m)
        slot_depth: float = 0.0075      # Radial depth of the slot (m)
        slot_length: float = 0.015      # Length of the slot along the surface (m)
        slot_width: float = 0.001       # Opening of the slot (m)
        slot_h: float = 0.5 * Lz        # Height of the slot centre (m)
        slot_angle: float = 45.0        # Angle of the slot with the circumferential direction (deg)

        ## Mesh refinement: refine where the cohesive strain etaNorm (written by the solid model) appears
        MeshRefinement = RefinementConfig(
            enabled=True,
            # Mark the cells whose largest etaNorm value is at least 1e-4, 3 % of the elastic strain f_t / Youngs at the strength
            indicator=FieldThresholdIndicatorConfig(field="etaNorm", threshold=1e-4, reduction="cell_max",
                                                    comparison="greater_equal"),
            target_h=ell,               # Refine the marked cells down to this element size (m)
            buffer_layers=1,            # Also refine within buffer_layers * target_h of the marked cells
            check_interval=1,           # Check for refinement every n-th time step
            max_levels_per_step=4,      # Refinement passes per time step, each re-solving the same step
            max_events=int(1e12),       # Limit on the total number of refinements (none here)
            repartition=True,           # Rebalance the cells over the MPI ranks after a refinement ...
            repartition_imbalance_threshold=1.1,  # ... when max / mean cells per rank exceeds this
            replot_on_refinement=plots,  # Redraw the mesh plot after each refinement
            save_remesh_animations=plots and not quick,  # Save mesh_refinement.mp4 in movie_folder
        )

        ## Materials: one entry per material, referred to by name from the models
        Materials: dict = {}
        Materials["PMMA"] = {
            "Density": 1180.0,          # (kg/m^3)
            "Youngs": 3.0e9,            # Young's modulus (Pa)
            "Poisson": 0.3,
            "LE_Damping": 0.0,          # Damping coefficient (Pa s/m^2)
            "Inertia": True,            # Include the inertia term: the crack runs dynamically
            "ell": ell,                 # Phase-field length scale (m), used by Solid:PhaseField
            "f_t": 10.0e6,              # Uniaxial tensile strength (Pa)
            "Gc": 166.7,                # Fracture energy (J/m^2)
            "PF_formulation": "HO-AT2",  # Phase-field crack density: higher-order AT2, needs a quadratic phase field
            "kappa": 1.0e-6,            # Residual strength of fully damaged material, as a fraction (-)
            # Cohesive strain in the frame of the crack: intact material fails by opening, also in pure shear;
            # a crack that has formed opens, slides on its plane and, while open, releases the strain in its
            # plane. The crack normal is that of the phase field, which needs a higher-order formulation.
            "FailureType": "r2_crack_frame",
            "f_s": 30.0e6,              # Shear strength of the plane of a crack (Pa)
            "f_c": 100.0e6,             # Strength of a crack in compression along its plane (Pa); default 10 f_t
            "k_release": 1.0,           # Strain released in the crack plane, relative to the opening (-); default for nu <= 1/3
            "kappa_s": 1.0e-7,          # Residual stiffness, as a fraction of the elastic stiffness (-); default 1e-7
        }
        # Elastic constants derived from Youngs and Poisson, as read by the solid model
        pmma = Materials["PMMA"]
        pmma["Shear"] = pmma["Youngs"] / (2.0 * (1.0 + pmma["Poisson"]))
        pmma["Bulk"] = pmma["Youngs"] / (3.0 * (1.0 - 2.0 * pmma["Poisson"]))
        pmma["Lame"] = pmma["Shear"] * (2.0 * pmma["Poisson"]) / (1.0 - 2.0 * pmma["Poisson"])
        gravity: float = 0.0            # Gravitational acceleration along the last axis (m/s^2)

        ## Models: the fields, their staggered solution steps and the models acting on them
        Solution_Steps = {"u": 0, "phasefield": 1}  # Staggered step of each field: displacements first, then the phase field
        Field_Orders = {"u": 2, "phasefield": 2}  # Polynomial order of each field

        # Each entry is one model, built from its "Type"; boundary conditions are models as well.
        # The solid writes the crack driving force PsiField, which the phase-field model reads.
        Models: dict = {
            "Solid": {"Type": "Solid:Cohesive_LinearElastic",
                      "Material": "PMMA",
                      "consistent_stiffness": True
            },
            # Irreversible_Method "Hist": the driving force is kept at its maximum over time (history field).
            # Gc_Mesh_Correction: fracture energy corrected for the element size around the cohesive zone.
            "pf": {"Type": "Solid:PhaseField",
                   "Material": "PMMA",
                   "CDF_field": "PsiField",
                   "Irreversible_Method": "Hist",
                   "Gc_Mesh_Correction": {"Coefficient": 0.33,
                                          "Source_Field": "etaNorm",
                                          "Source_Threshold": 1e-8,
                                          "Search_Radius": 2.0,
                                          "Reduction": "mean"}
            },
            # Clamped bottom
            "BC_Bottom_x": {"Type": "Boundary:PrescribedValue",
                            "boundary": "bottom",
                            "field": "u_x",
                            "value": 0.0
            },
            "BC_Bottom_y": {"Type": "Boundary:PrescribedValue",
                            "boundary": "bottom",
                            "field": "u_y",
                            "value": 0.0
            },
            "BC_Bottom_z": {"Type": "Boundary:PrescribedValue",
                            "boundary": "bottom",
                            "field": "u_z",
                            "value": 0.0
            },
            # The top rotates about the axis at "rate" (rad/s), enforced by a penalty of stiffness "Dummy" (Pa/m).
            # The run ends 50 steps (of the size at that moment) after the torque Twist_Torque has dropped below
            # Torque_Cutoff times its peak: the bar has then separated and its two halves rebound elastically.
            "Twist": {"Type": "Boundary:Torsion",
                      "boundary": "top",
                      "plane": "xy",
                      "rate": 1.0e-3,
                      "Dummy": 1.0e14,
                      "Torque_Cutoff": 0.05
            },
        }
        ModelNames = list(Models)       # The models to build, in this order

        ## Solver: nonlinear and linear solvers of each time step
        # GMRES with algebraic multigrid: a direct solver needs too much memory in 3-D. The phase-field step, with its
        # auxiliary gradient field, gets one multigrid per field (field split).
        Linear_Solver: LinearSolver = LinearSolver.GAMG
        GMRES_RelTol: float = 1e-6      # Relative tolerance of the linear solver
        GMRES_Max_Iter: int = 500       # Maximum iterations of the linear solver
        n_passes: int = 10              # Maximum passes over the staggered steps; stops early once all have converged
        max_it: int = 30                # Maximum Newton iterations per step and pass
        line_search: bool = True
        line_search_lims: list = [0.1, 1.0]  # Smallest and largest line-search step factor
        rel_tol: float = 1e-5           # Converged when the RMS residual is below rel_tol times that after the first update ...
        abs_tol: float = 1.0e-3         # ... or below abs_tol

        ## Time: time span (s), Newmark parameters and adaptive time step
        start_time: float = 0.0
        end_time: float = 80.0          # Not reached: Torque_Cutoff ends the run after the failure
        dt: float = 2.0
        Newmark_Beta: float = 0.5625    # Damped Newmark scheme (alpha = 0.5)
        Newmark_Gamma: float = 1.0
        # "Measure": a step whose Crack_Length_Change (the crack area in 3-D, from Solid:PhaseField) exceeds
        # Target_Change is repeated with a time step cut by dt_cut_factor (down to dt_min); otherwise dt grows
        # up to dt_max. The crack runs in steps of microseconds.
        TimeStepControl = {"Type": "Measure",
                           "dt_min": 1.0e-8,
                           "dt_max": dt,
                           "dt_cut_factor": 10.0,
                           "Measure": "Crack_Length_Change",
                           "Target_Change": 6.25e-5  # (m^2), about seven times ell squared
        }

        ## Output: field files and live plots
        output_dir: str = str(results_dir / "Data") if results_dir is not None and not quick else None  # Field files (None: none)
        write_vtk: bool = not quick     # VTK files of output_fields, for the crack surface in ParaView
        vtk_single_file: bool = False
        output_interval: int = 10       # Write the field files every n-th step
        output_fields: list = ["phasefield", "etaNorm"]
        write_hdf5: bool = False
        Plot_Fields: list = ["phasefield"] if plots else []  # Fields plotted during the run
        Plot_Isosurfaces: dict = {"phasefield": 0.5} if plots else {}  # Isosurfaces plotted during the run: the crack
        # Global measures plotted against each other, as (x, y); "t" is the time
        Plot_Measures: list = [("Twist_Angle", "Twist_Torque"), ("t", "Crack_Length")] if plots else []
        Plot_Interval: int = 10         # Update the field and mesh plots every n-th step (rank 0 renders them)
        record_movie: bool = plots and not quick  # Record the field plots as movies in movie_folder
        movie_fps: int = 10
        movie_folder: str = str(results_dir) if results_dir is not None else None

    params = Params()
    if quick:
        params.dx *= 2
        params.Lz = 0.1
        params.slot_h = 0.5 * params.Lz
        params.end_time = params.start_time + 3 * params.dt
    return params


def run(quick: bool = False, plots: bool = True, output_dir: Path | None = None):
    """Run the example and save its figures to ``output_dir``."""
    isolate_jit_cache()
    start_time = time()
    output_dir = output_dir if output_dir is not None else default_output_dir(__file__)
    params = build_params(quick=quick, plots=plots, output_dir=output_dir)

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
    mprint(f"Run finished in {time() - start_time:.1f} s")
    return mesh, physics


if __name__ == "__main__":
    args = parse_example_arguments(__file__, __doc__)
    run(quick=args.quick, plots=args.plots, output_dir=args.output_dir)
