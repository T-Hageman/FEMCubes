# Changelog

All notable changes to FEMCubes are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the version
numbers follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
While the major version is 0, minor releases may change the public interface.

## [Unreleased]

## [0.1.1] - 2026-12-14

### Added

- Example `fracture/torsion_cylinder.py`: dynamic fracture of a slotted cylinder
  in torsion in 3-D, with a helical crack, the failure type `r2_crack_frame`,
  `HO-AT2` and adaptive refinement; a long-running example (about 4.3 hours on 30
  MPI ranks), with its page in the documentation.
- `FailureType` `r2_crack_frame` of `Solid:Cohesive_ViscoElastic` and
  `Solid:Cohesive_LinearElastic`: the cohesive strain of a point that has
  cracked is described in the frame of its crack, as an opening, a slip on the
  crack plane and a strain in the crack plane that is bounded by the opening
  (`k_release`). The crack normal is that of the phase-field crack, from the
  gradient field of a higher-order phase field (`HO-AT1` or `HO-AT2`). An
  open, fully damaged crack is then free of stress also where the band of
  elements is not aligned with it (no stress locking), so that the band does
  not widen under mixed-mode loading such as torsion; a closed crack carries
  the compression normal to it and slides without friction. Intact material
  fails by opening, as with `r2_opening`. Material entries: `f_s` (shear
  strength of the crack plane) and the optional `f_c` (strength in compression
  along the crack, default 10 `f_t`), `k_release` (default 1, or
  (1 - nu) / (2 nu) for a Poisson ratio above 1/3) and `kappa_s` (residual
  stiffness, default 1e-7). Not available with `true_2d`, with creep, in
  `Solid:Cohesive_ViscoElastic_Kernel` or in
  `Glaciology:Cohesive_ViscoElastic`. The failure-surface page and
  `plot_FailureSurface` include it.
- `Boundary:Torsion`: optional `Torque_Cutoff`, which ends the run 50 steps
  after the torque has dropped below this fraction of its largest value, as
  `F_Cutoff` does for `Boundary:DisplacementControl`. The ratio is signed,
  so the reversed torque of the elastic rebound after a dynamic failure does
  not restore the end time. New measure `<name>_Torque_max`.
- Parameter `Plot_Interval` (default 1): the field and isosurface plots and
  their movie frames are updated every `Plot_Interval`-th time step and after
  the last step, and so is the mesh plot of the mesh refinement
  (`replot_on_refinement`, `save_remesh_animations`), which shows the mesh of
  the plotted step; the measure plots still receive every step. Rank 0
  renders the plots while the other ranks wait: in a 3-D run with about
  80 000 cells on 46 ranks, plotting at every step took 44 % of the run time.
  New public method `Mesh.Set_Plots_Due` and function
  `femcubes.core.mesh.refinement.refresh_mesh_plot`, used by `TimeSolver`.
- Documentation page with the strength surfaces of all cohesive failure
  types and their uniaxial and shear strengths.
- `Boundary:PathFollowingControl`: displacement loading that follows the
  equilibrium path through snap-back. The load grows at most at a set rate,
  and less, or decreases, when the largest strain increment outside the
  cracks would exceed its limit (control by maximum strain increment outside
  the crack, Loiseau and Lazarus, 2026). The Newton solver applies the load
  increment of such a model after each update and its line search, so all
  line searches remain available; other steps are not affected.
- Field family `"CG_Bubble"` of the mesh: quadratic Lagrange enriched with
  the cubic bubble of each cell and, in 3-D, the cubic bubble of each face
  and the quartic bubble of each cell (the displacement space of the
  Crouzeix-Raviart element). Order 2 only, on triangles and tetrahedra;
  refinement transfers such fields as other nodal fields.
- Parameter `Field_Families`, a dict from field names to element families
  next to `Field_Orders` (default `"CG"` for fields it does not name), read
  by the mesh through `Mesh.Get_Field_Family`. The displacement-based solid
  models and `PoroMechanics:PorePressure` take the family of `u` (and of its
  velocity, acceleration and committed values) from it, `"CG"` or
  `"CG_Bubble"`, so that all models registering `u` agree. Without the
  setting nothing changes.
- `Glaciology:ShallowIceBC` option `Front_Ocean_Stress`: the boundary is an
  ice front, on which the ice/ocean pressure difference acts as on the
  level-set front of `Glaciology:ShallowIce`. Without it, ice that reaches
  an outflow boundary sees a traction-free edge.
- `Glaciology:ShallowIce` output field `grounded` (1 on grounded ice, 0 on
  floating ice and where there is no ice), and global measures
  `<name>_Volume`, `<name>_Grounded_Area`, `<name>_Floating_Area` and
  `<name>_Outflow`; `Glaciology:ShallowIceBC` with an inflow thickness
  measures the ice entering through its boundary, `<name>_Inflow`.
- `TimeStepControl` type `"Measure"`: optional second criterion for long
  increments (`Large_Step_Measure`, `Large_Step_Target_Change`,
  `Large_Step_dt`, all three or none). A converged increment longer than
  `Large_Step_dt` is also repeated with a shorter step when the second
  measure exceeds its target, so that, for example, the quasi-static
  approach to a peak load and the dynamic crack growth after it can be
  controlled by different measures. Without the keys nothing changes.

### Changed

- `Linear_Solver` `GAMG` and `FIELDSPLIT`: the blocks of a mixed step without
  a Lagrange multiplier are combined multiplicatively (block Gauss-Seidel)
  instead of additively. The additive split ignored the coupling between the
  fields; for the higher-order phase field (`HO-AT1`, `HO-AT2`), whose
  auxiliary gradient is tied to the phase field by a penalty, it needed 120 to
  500 GMRES iterations where the multiplicative split needs 80 to 100.
- The `FailureType` names of the cohesive solids say which cohesive strains
  a type admits: `r2` is now `r2_coaxial` (one multiplier along the trial
  strain), `r2_DP` is `r2_coaxial_DP`, `r2_2L` is `r2_voldev` (independent
  volumetric and deviatoric parts), `r2_2L_DP` is `r2_voldev_DP` and
  `r2_2L_PSD` is `r2_opening` (opening along the principal directions);
  `r1` and `r1_DP` are unchanged. The `2L` (two multipliers) did not fit
  `r2_2L_PSD`, which has three. The old names are accepted with a
  `FutureWarning` until version 1.0.
- The `multidomain_tensile_bar` example loads the bar with
  `Boundary:PathFollowingControl` and has two cases: `at1`, an AT1 phase
  field driven by the elastic energy, and `cohesive`, the strength-based
  cohesive phase field with the same strength and fracture energy. Its
  notches are 0.25 mm wide instead of 1 mm, so that the crack starts from
  their middle.
- The `slope` case of the `shallow_ice` example is a valley: its centre
  line falls at 2 % from 300 m at the inflow to 100 m below sea level, and
  its bed rises by 250 m to the valley side, so that ice drains off the
  flanks and floats in the lower valley. The example runs from 0 to 100
  years (before: -50 to 50), applies the ice/ocean pressure on the outflow
  edge, plots the grounded ice and the new global measures, and solves the
  thickness step without a line search (`Step_Line_Searches`); a time step
  that was cut after a failed step grows back (step-wise time-step
  control). It uses the default quadrature degree 4 again: the failures of
  the thickness step that degree 6 avoided came from the old penalty on
  negative thickness and the inflow penalty.
- The `tensile_ice` example compares four cases, `ve`, `le`, `ve_cohesive`
  and `le_cohesive`, under the same load: the right edge is pulled at a
  constant velocity (`--rate`, default 3e-7 m/s, at which creep changes the
  response) from `t = 0`. The fluid cases `stokes` and `glen` are removed:
  with the velocity as unknown, the same boundary model applied a velocity
  ramp to them. The 50-hour spin-up, which did nothing without gravity, is
  removed. All cases share the fracture energy (798 J/m^2, at which the
  standard model has the tensile strength), the phase-field length scale
  (5 m; the cohesive cases had 10 m) and the damping coefficient
  (`le_cohesive` had 910 times more, left from an older definition of
  `LE_Damping`); the cohesive cases use the strength surface `r2_opening`.
  The 10 m mesh is refined adaptively to 2.5 m where the phase field
  appears, the quadrature degree is the default, and the example plots the
  force against the displacement and the crack depth, and writes
  `Data/time_data.hdf5`.
- The `ice_cliffs` example has four cases, `le_cohesive`, `ve_cohesive`,
  `le_split` and `ve_split`: the fluid cases `stokes` and `glen` are
  removed. All cases use the phase-field length scale 5 m on elements of
  2.5 m (the cohesive cases had 10 m, which delayed the crack onset of the
  elastic cliff to a water level of 128 m instead of the 152 to 163 m of the
  paper). The cliff takes the loading and damping of the paper: the water
  stands at 182 m during the spin-up (it stood at flotation, 177.6 m, from
  which the cracks of `ve_cohesive` started at t = 0, from the cohesive
  opening of the spin-up, before the water dropped), is lowered at 182 m
  per hour, and the damping coefficient is 1e6 Pa s/m^2 (was 1e4). The
  example writes `Data/time_data.hdf5`, and its documentation page compares
  the cases in one figure with the results of the paper and explains the
  stress state of the cliff after the spin-up (the page attributed the
  surface tension of the creeping cliff to a lithostatic state).
- The `ice_shelf_front` example writes the history of its global measures
  to `Data/time_data.hdf5`, and sets its largest time step with `dt_max`
  instead of a `time_list` of one entry; its results do not change. Its
  documentation page compares the two cases in one figure, gives the run
  times and the settings of the mesh and the solver, and explains the stress
  state of the shelf: the tension at the surface comes from the bending
  moment of the front and is there from the start, and the crevasses start
  once creep has opened the cohesive zones at the notch tips far enough. The
  page attributed the tension to creep relaxing the shelf towards a
  lithostatic state.
- The integration-point update of the strength surface `r2_opening` in
  `Solid:Cohesive_ViscoElastic`, `Solid:Cohesive_LinearElastic` and
  `Glaciology:Cohesive_ViscoElastic` inverts its 3 x 3 systems in closed
  form instead of with `numpy.linalg`, which called LAPACK once per
  integration point and took most of the run time of the update. The results
  are the same to round-off; on 8 ranks, the `ve_cohesive` case of the
  `tensile_ice` example (with a length scale of 10 m) took 21 instead of 73
  minutes, and `le_cohesive` 6 instead of 12. A singular system now gives a
  non-finite stress at its point instead of an exception, which would have
  stalled a parallel run when raised on one rank only.
- The integration-point updates of `Solid:Cohesive_ViscoElastic` and
  `Glaciology:Cohesive_ViscoElastic` are compiled C++, in the module of the
  C++ kernel: the reduced update of `r1` to `r2_voldev_DP` (numba before) and
  the principal-space update of `r2_opening` and `r2_crack_frame` (vectorized
  NumPy before). They solve the same equations with the same order of
  candidates, comparisons, tolerances and brackets, and agree with the old
  versions to round-off, except at the rare points where both versions
  decide a branch by round-off. In the notched ice block of the `tensile_ice`
  example (plane strain, four ranks), with the same time steps and Newton
  iterations, an update costs per point and call 0.76 instead of 1.46 µs
  (`r2_voldev` with Glen creep), 2.1 instead of 8.1 µs (`r2_opening` with
  Glen creep) and 0.32 instead of 6.8 µs (`r2_crack_frame`). The arrays that
  an update writes must be C-contiguous float64 arrays (a `TypeError`
  otherwise, as a copy would not be written back). Two failures of the old
  versions are gone: a plane-stress point that the reduced update hands to
  the C++ kernel raised a `ZeroDivisionError` (in the condensation of its
  zero tangent) before the kernel ran, which stalled a parallel run when
  raised on one rank only, and some infinite strains at a creeping
  `r2_opening` point raised a `RuntimeError`; they now give a non-finite
  stress, as other non-finite strains.
- `Glaciology:ShallowIce` no longer reads `ShallowIce_Print_Diagnostics`,
  which it did not use.
- numba is no longer a dependency. The conversions between tensors and their
  Mandel and Voigt vectors in `femcubes.core.utils.maths_utils`
  (`Tensor_To_Mandel`, `Voigt_To_Tensor_Stress` and the others, and
  `sign_nb`), its last users, are plain NumPy functions with the same
  results; they can no longer be called from numba-compiled code.
- `Glaciology:ShallowIceBC` lets ice of the thickness `h` enter as the
  upwind thickness of the inflow facets, so that exactly `h v.n` flows in.
  It drove the thickness towards `h` by a penalty before (option
  `h_penalty`, now rejected), which kept the edge at `h` by adding ice: in
  the `shallow_ice` example 5 to 6.5 % more than `h v.n`. Without an inflow
  velocity, no ice enters now.

### Fixed

- `Solid:ViscoElastic` returns, at weakly stressed integration points, the
  stress of the creep strain it stores and the derivative of that stress as
  its tangent. Its local iteration had an absolute tolerance of
  `1e-9 (lame + 2 shear)`, about 22 Pa for ice, below which it accepted its
  initial guess: the trial stress, stored with the creep strain of the step,
  and a tangent that included the creep. In the `ve` case of the
  `tensile_ice` example the tangent then differed from the derivative of the
  residual by 5e-6. The tolerance now follows the trial stress, as in the
  split kernel, and a point whose creep changes the stress by less than the
  tolerance returns the elastic state.
- The `F_Cutoff` of `Boundary:DisplacementControl` (and
  `Boundary:PathFollowingControl`) ends the run once the force has dropped
  below the cutoff while the load is applied, whatever the time step. It
  fired only while `t + dt > 100 dt` before, so a run whose time step had
  grown back after the failure carried on until a later failure cut the
  step, which made the end of a run depend on the time-step history (and,
  through it, on the number of MPI ranks).
- The force and displacement measures of `Boundary:DisplacementControl`
  use the target of the weak form, which is held at zero before `t = 0`
  unless `negativeTime` is set. They used `rate * (t + dt)` also during
  such a hold phase, so that an unloaded body reported a force of
  `Dummy * rate * t` (about 2e15 N/m in the 50-hour spin-up of the
  `tensile_ice` example). That force became the peak force, and with the
  cutoff above every case of that example ended 50 steps into the loading.
- The force scale of the `<name>_ArcLen` measure of
  `Boundary:DisplacementControl` is set from the force and displacement
  increments of the first step in which both change, as documented. It was
  set from the total force of the first step, and became infinite or NaN
  when that step did not change the applied displacement (a hold phase).
- The exact line search (`"Exact"` in `Step_Line_Searches`) no longer
  deadlocks in parallel runs in which only some ranks own Dirichlet rows.
- `Solid:Cohesive_ViscoElastic` and `Solid:Cohesive_LinearElastic` with
  `FailureType` `"r2_opening"` reject `f_t > sqrt(2/3) f_s`, as the C++ kernel
  of `Solid:Cohesive_ViscoElastic_Kernel` already did. Such input was
  accepted before and gave a uniaxial tensile strength well above `f_t`.
- `plot_FailureSurface` labels the axes of its invariant panel with the
  pressure and the von Mises stress that it plots.
- `r2_opening` with creep: the coupled creep-opening iteration of the
  integration-point update had no floor at the round-off of its residual,
  and its line search could stall at a kink of the opening. At time steps of
  1e4 relaxation times and more, 1-2 % of the opening points (n = 1) got a
  non-finite stress and failed the step. The floor is the new class
  attribute `COUPLED_ROUNDOFF`, and a line search on the incremental
  potential takes over where the one on the residual stalls.
- The iteration for the out-of-plane strain of the cohesive solids in plane
  stress could cycle between the two sides of a kink of `sigma_zz(e_zz)` up
  to its iteration cap, which gave a non-finite stress at that point. Once
  the root is bracketed, a Newton step now has to halve (as in `rtsafe`), or
  bisection takes over.
- The tangent of `r2_opening` jumped by up to 5e-7 of the elastic stiffness
  at the threshold for equal principal strains; the term is now computed
  without cancellation.
- The penalty of `Glaciology:ShallowIce` on non-positive thickness is
  10^6 times the lumped capacity `W/dt` instead of `10^9 W`. Where ice
  drains away, the transport gives a slightly negative thickness at some
  nodes, and the old penalty, 10^15 times the capacity at a time step of
  0.1 year, raised the residual by ten orders of magnitude: the line search
  rejected the Newton step, the thickness step failed, and every failure
  cut the time step by four.

## [0.1.0] - 2026-11-30

First public release. FEMCubes continues the code base that was developed
under the name IceCubes.

### Added

- Core framework (`femcubes.core`): mesh wrapper with named boundaries and
  subdomains, quadrature fields, adaptive mesh refinement with MPI
  repartitioning, output and plotting; physics assembly from model-type
  strings; staggered and monolithic nonlinear solvers with adaptive time
  stepping; direct and iterative linear solvers through PETSc.
- Solid mechanics (`femcubes.solids`): linear elastic, viscoelastic and Stokes
  models; phase-field fracture; strength-based cohesive phase-field fracture
  for elastic and viscoelastic solids, with the integration-point update in
  C++ kernels and in a reduced (invariant) form.
- Boundary conditions (`femcubes.boundary`): prescribed values and rates,
  external forces, displacement control and torsion.
- Glaciology (`femcubes.glaciology`): ice material laws, shallow-ice and
  shallow-shelf flow, basal and floating-ice friction, ocean pressure.
- Electrochemistry (`femcubes.electrochemistry`): electrolyte transport,
  metal-electrolyte interfaces, passivating surfaces, hydrogen diffusion.
- Poromechanics (`femcubes.poromechanics`): pore pressure and fracture flow.
- Mesh generators (`femcubes.mesh_generators`) for the bundled examples.
- Entry-point group `femcubes.plugins` for external model packages.
- Examples for fracture, glaciology and electrochemistry, each covered by a
  smoke test.
