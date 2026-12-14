Ice Cliffs
==========

This example simulates the growth of crevasses at a grounded ice cliff as the
water in front of it is lowered, with two fracture models, each for elastic
and for viscoelastic ice. Lowering the water removes the support of the cliff
face and brings the upper part of the cliff into horizontal tension, so that
crevasses grow from the surface :cite:p:`Hageman2026CMAME`. The set-up is a
smaller version of the ice-cliff case of :cite:t:`Hageman2026CMAME`
(Section 4.2; see :doc:`../../publications`): the same ice, strength
surface, loading and damping, on a shorter cliff and with a larger
phase-field length scale. Comparing the cases shows how the fracture model
and creep determine where crevasses form and how deep they grow.

Set-up
------

A :math:`300 \times 200\,\text{m}` grounded ice cliff (the paper's is
:math:`500\,\text{m}` long) in plane strain (mesh generator
``Rectangle_Notches``,
:doc:`../../api/mesh_generators/rectangle_notches`). Five surface notches,
:math:`0.5\,\text{m}` wide and :math:`10\,\text{m}` deep, stand for
pre-existing crevasses; they are :math:`50\,\text{m}` apart, the first
:math:`25\,\text{m}` from the left edge.

* Gravity acts in full from the start. The left edge is on rollers, so it
  acts as a symmetry plane; the bed is free-slip (``--base``, see below).
* The water against the cliff face (right edge) is
  ``glaciology:LoweringOceanPressure``
  (:doc:`../../api/glaciology/lowering_ocean_pressure`). During a 100-hour
  spin-up with hourly steps it stands at :math:`182\,\text{m}`,
  :math:`4\,\text{m}` above flotation, as in the paper. From :math:`t = 0`
  it is lowered at the rate of the paper (:math:`182\,\text{m}` in one hour)
  down to ``--water-end``, :math:`80\,\text{m}` by default, which ends the
  run at :math:`t = 2018\,\text{s}`.
* The phase field is held at zero during the spin-up (``Solid:PhaseField``
  with ``Negative_Time_Damage`` off, :doc:`../../api/solids/phase_field`),
  so that the spin-up gives the state of the buttressed cliff, with or
  without creep, before any crack can form.
* The ice has :math:`E = 9.5\,\text{GPa}`, :math:`\nu = 0.35`,
  :math:`\rho_i = 910\,\text{kg/m}^3`, the tensile strength
  :math:`f_t = 0.4\,\text{MPa}` and, in the viscoelastic cases, Glen's flow
  law with :math:`n = 3` and :math:`A = 10^{-24}\,\text{Pa}^{-3}\text{s}^{-1}`
  :cite:p:`Glen1955`. Inertia is included, with the damping coefficient of
  the paper, :math:`10^6\,\text{Pa}\,\text{s/m}^2`, and the numerical damping
  of the Newmark scheme (:math:`\beta = 0.5625`, :math:`\gamma = 1`)
  :cite:p:`Newmark1959`.
* All cases use the phase-field length scale :math:`\ell = 5\,\text{m}` (the
  paper: 1 to 4 m). The :math:`25\,\text{m}` background mesh is refined to
  elements of :math:`2.5\,\text{m}` (:math:`\ell/2`) where the ice has
  opened (cohesive cases) or where the phase field reaches 0.05 (standard
  cases), and in four layers around these cells (see
  :doc:`../../api/core/mesh`).
* Time steps of one hour during the spin-up, of :math:`1\,\text{s}` in the
  first 10 s of the lowering and of up to :math:`30\,\text{s}` after that. A
  step in which the cracks together grow by more than :math:`2\ell` is
  repeated with half the time step (the paper allowed :math:`5\,\text{m}`).
  Each step makes at most ten passes over the displacement and phase-field
  solves, both with Newton's method
  (:doc:`../../api/core/solvers/nonlinear`). The crack depth is recorded by
  ``Solid:CrackDepthMeasure``
  (:doc:`../../api/solids/crack_depth_measure`).

The case is selected with ``--case``; each solid model is combined with the
phase-field model ``Solid:PhaseField``:

``le_cohesive`` (default) / ``ve_cohesive``
   the cohesive phase-field model of the paper without and with Glen creep
   (``Solid:Cohesive_LinearElastic``,
   :doc:`../../api/solids/cohesive_linear_elastic`, and
   ``Solid:Cohesive_ViscoElastic``, :doc:`../../api/solids/cohesive_viscoelastic`)
   with the opening-only strength surface ``r2_opening``
   (:math:`f_s = 1.5\,\text{MPa}`; drawn in
   :doc:`../../api/solids/failure_surfaces`) and
   :math:`G_c = 10\,\text{J/m}^2`, so a cohesive length
   :math:`l_{ch} = E G_c/f_t^2 = 0.59\,\text{m}`; AT2 with a history field
   and the mesh correction :math:`G_c/(1 + 0.33\,h/\ell)`. With the
   opening-only surface, ice that has lost its cohesion beside a crevasse
   still carries the weight of the ice above it;
``le_split`` / ``ve_split``
   standard phase-field fracture (HO-AT1, ``NoTension`` split, the phase
   field kept irreversible and non-negative by an augmented Lagrangian) of an
   elastic or viscoelastic solid, with the stress split in the same way as
   the driving force, a consistent split (see
   :ref:`solids-split-consistency`; ``Solid:SplitLinearElastic``,
   :doc:`../../api/solids/split_linear_elastic`, and
   ``Solid:SplitViscoElastic``, :doc:`../../api/solids/split_viscoelastic`).
   The fracture energy follows from the tensile strength,
   :math:`G_c = 216\,\text{J/m}^2` (:math:`l_{ch} = 12.8\,\text{m}`). For
   ``ve_split`` the example sets ``"CreepCoupling": "PartialExplicit"`` (the
   model's default is ``EffectiveStress``; the options are described on its
   API page).

The bed is set with ``--base``:

``free_slip`` (default, as in the paper)
   only the vertical bed displacement fixed;
``frozen``
   no slip: both bed displacements fixed;
``floating``
   ocean pressure on the bed instead of a support;
``friction``
   linear basal friction (``glaciology:BasalFriction``,
   :doc:`../../api/glaciology/basal_friction`): a shear traction of
   ``--friction`` times the contact pressure times the sliding velocity.

The pressure and friction on the bed are reduced with the phase field
(``DamagedForces``) only for the standard phase-field cases. The cohesive
cases need no reduction: the damaged ice keeps carrying compression, so it
also carries the water pressure and the friction, as it carries its own
weight.

Options
-------

``--case`` (default ``le_cohesive``), ``--water-end`` (water level at the end
of the lowering in m, default 80; 0 gives the full lowering of the paper),
``--base`` (default ``free_slip``), ``--friction`` (linear friction
coefficient in s/m, default 0, used with ``--base friction``). The
phase-field length scale is not an option; it is set in the script
(``ELL``). The common options ``--quick``, ``--no-plots`` and
``--output-dir`` are described in :doc:`../index`; ``--quick`` runs a
2-hour spin-up and stops just after :math:`t = 0`.

Running
-------

.. code-block:: bash

   mpirun -n 8 python examples/glaciology/ice_cliffs.py
   mpirun -n 8 python examples/glaciology/ice_cliffs.py --case ve_cohesive --water-end 0

The figures and movies of the phase field and the displacement components,
the crack depth against time, and for the cohesive cases the strength
surface (``failure_surface.png``, drawn on one rank before the run starts,
about 10 s) are written to ``examples/glaciology/results/ice_cliffs/<case>/``,
or to the folder given by ``--output-dir``; the history of all global
measures is written to ``Data/time_data.hdf5`` in the same folder.

Run times with the default settings (lowering to 80 m) on 8 ranks, with all
plots and movies:

.. list-table::
   :header-rows: 1

   * - Case
     - Run time
     - Steps
     - Cells at the end
   * - ``le_cohesive``
     - 9 min
     - 258
     - 9 069
   * - ``ve_cohesive``
     - 14 min
     - 230
     - 14 080
   * - ``le_split``
     - 2 min
     - 190
     - 633
   * - ``ve_split``
     - 19 min
     - 215
     - 6 332

All runs start from 633 cells, and the spin-up takes 100 of the steps.
``ve_split`` needs no more Newton iterations than ``ve_cohesive``, but each
of its iterations costs more, so it takes longest despite the smallest
mesh.

Comparison of the cases
-----------------------

.. figure:: ../../_static/examples/ice_cliffs/crack_depth.png
   :width: 75%
   :align: center

   Depth of the deepest crevasse against the water level at the face, for
   the four cases with the default settings, and for the
   :math:`500\,\text{m}` cliff of the paper with :math:`\ell = 1\,\text{m}`
   (grey) :cite:p:`Hageman2026CMAME`.

.. figure:: ../../_static/examples/ice_cliffs/phasefield_matrix.png
   :width: 90%
   :align: center

   Phase field at the end of each case with the default settings (water at
   80 m): rows are the fracture models, columns elastic (left) and
   viscoelastic (right); each panel has its own colour scale.

The water pushes on the face with :math:`\tfrac12 \rho_w g h^2 =
166.5\,\text{MN/m}` at :math:`h = 182\,\text{m}`, less than the
:math:`\tfrac12 \rho_i g H^2 = 178.5\,\text{MN/m}` with which a lithostatic
column of ice would push outwards, and every vertical section of the cliff
carries the push of the water: the integral of :math:`\sigma_{xx}` over the
height is :math:`-166.5\,\text{MN/m}` at every section in the simulations.
How the cliff carries it depends on creep. The elastic cliff is laterally
confined under its own weight, so after the spin-up the ice
:math:`2\,\text{m}` below the surface is in compression, by 60 to
:math:`160\,\text{kPa}` away from the face. With creep, the deviatoric
stress relaxes during the spin-up towards the state of a spreading cliff, in
which it carries the difference between the two pushes: the mean
:math:`\sigma_{xx}-\sigma_{yy}` over the height is :math:`57\,\text{kPa}`
after the spin-up, against :math:`60\,\text{kPa}` for this force balance,
and the ice near the surface is in tension (8 to :math:`38\,\text{kPa}`).
Lowering the water removes part of the push, which the upper part of the
cliff has to make up with tension.

The elastic cohesive case therefore needs a larger drop of the water before
its notches crack, at 149 m, while the viscoelastic case cracks already at
177 m, after 5 m of lowering. From there on the crevasses of both deepen
steadily as the water drops; at the same water level the creeping cliff has
the deeper crevasses (72 against 55 m at 127 m, 119 against 101 m at 80 m),
as it started the lowering from tension rather than compression. The first
crevasses relieve the tension at the neighbouring notches before these
crack, so the elastic case ends with two crevasses and the viscoelastic case
with three, of the five notches.

During the spin-up, the stress concentration at the notch tips of the
creeping cliff already opens the ice, while the phase field is held at zero:
after the spin-up the largest cohesive strain is :math:`4.4 \times 10^{-4}`,
against :math:`1.1 \times 10^{-5}` without creep. Once released, the phase
field degrades these zones, and the first few metres of lowering let them
crack. The water level of the spin-up matters for this. In a run with the
water at flotation (177.6 m) during the spin-up, and the damping of
:math:`10^4\,\text{Pa}\,\text{s/m}^2` that the example used before, the
creeping cliff spread faster, the largest cohesive strain reached
:math:`1.6 \times 10^{-3}`, and the notches cracked within milliseconds of
:math:`t = 0`, before the water had dropped: the crevasses then came from
the spin-up rather than from the lowering.

The standard model needs a region about :math:`\ell` wide to reach its
strength. The :math:`0.5\,\text{m}` notches are narrow compared with
:math:`\ell = 5\,\text{m}`, so their stress concentration does not crack
the elastic cliff, which starts from compression: ``le_split`` has not
cracked when the water reaches 80 m, and its phase field stays below
:math:`4 \times 10^{-3}`. The cohesive model evaluates its strength surface
at each integration point, independent of the length scale
:cite:p:`Hageman2026b`, so the stress at the notch tips reaches it. With
creep, the standard model cracks at 128 m, from the notch furthest from the
face, and forms a single crevasse, 106 m deep at 80 m.

The cohesive cases agree with the paper, whose cliff is 500 m long. There,
with :math:`\ell = 1` to :math:`4\,\text{m}`, the elastic cliff cracked at
163 to 152 m of water, later for a larger :math:`\ell`, and its crevasses
were 54 to 56 m deep at 127 m and 95 to 97 m at 80 m; the viscoelastic cliff
cracked at 180 to 175 m, with crevasses of 67 to 70 m and 114 to 118 m
:cite:p:`Hageman2026CMAME`. Here the elastic cliff cracks at 149 m, which
continues that trend with :math:`\ell`, and both cases reach within 6 m of
the paper's depths.

Phase-field length scale
^^^^^^^^^^^^^^^^^^^^^^^^

With :math:`\ell = 10\,\text{m}` for the cohesive cases on the same
:math:`2.5\,\text{m}` elements, which the example used before, the elastic
cliff cracks only at 128 m of water, with crevasses of 45 m at 127 m and
97 m at 80 m (in a run with the earlier water level and damping, which do
not change the elastic case). The 0.5 m notches are narrow compared with either length
scale, as were those of the paper, whose crevasses also started later for a
larger :math:`\ell` :cite:p:`Hageman2026CMAME`; the depth at a given water
level depends less on :math:`\ell` than the onset. With
:math:`\ell = 5\,\text{m}` on elements of :math:`1.25\,\text{m}`
(:math:`\ell/4`, as in the paper), runs with the water at flotation gave the
same onset and depths within 2 m as on the :math:`2.5\,\text{m}` elements,
at about twice the run time (``ve_cohesive``: 32 minutes).

Mesh and solver settings
^^^^^^^^^^^^^^^^^^^^^^^^

The cohesive cases refine the mesh 138 (``le_cohesive``) and 175
(``ve_cohesive``) times, mostly along the growing crevasses; 5 and 16 of
these refinements come during the spin-up, at the notch tips that open
there. About
60 % of the solves of the cohesive cases, and half of those of
``ve_split``, end after the tenth staggered pass with the residual above its
tolerance, as in :doc:`tensile_ice`: the staggered scheme converges only
linearly while the phase field changes the stiffness. The time step was
halved 21, 13 and 8 times in ``le_cohesive``, ``ve_cohesive`` and
``ve_split`` to keep the crack growth per step below :math:`2\ell`.

Sample output
-------------

The figure below is from the default ``ve_cohesive`` case on 8 ranks; its
phase field is in the last panel of the comparison above.

.. figure:: ../../_static/examples/ice_cliffs/ve_cohesive_u_x.png
   :width: 60%
   :align: center

   Horizontal displacement (m) of ``ve_cohesive`` at the end of the
   simulation, with the water at 80 m.

The crevasses split the cliff into blocks that move towards the face as
the water drops; the displacement jumps across each crevasse, and the block
at the face tilts outwards, as the water no longer supports its upper part.

References
----------

.. bibliography::
   :filter: docname in docnames

Source code
-----------

.. literalinclude:: ../../../examples/glaciology/ice_cliffs.py
   :language: python
   :caption: examples/glaciology/ice_cliffs.py
