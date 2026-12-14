Cohesive Phase-Field Fracture
=============================

This example applies the strength-based cohesive phase-field model to steel
plates, on three benchmark geometries of :cite:t:`Hageman2026b`: a plate with
a hole under compression, a notched plate in shear, and a notched plate under
a sudden tensile load that makes the crack branch. In this model, cracks open
through fracture eigenstrains that develop once the stress reaches an
explicit strength surface :cite:p:`Vicentini2026`, and the phase field
degrades the strength rather than the stiffness. Crack nucleation is
therefore governed by the strength surface and crack growth by the fracture
energy, both independent of the phase-field length scale
:cite:p:`Hageman2026b`.

Set-up
------

All cases combine the cohesive solid model ``Solid:Cohesive_LinearElastic``
(:doc:`../../api/solids/cohesive_linear_elastic`, the cohesive solid of
:doc:`../../api/solids/cohesive_viscoelastic` without creep) with the
phase-field model ``Solid:PhaseField`` (:doc:`../../api/solids/phase_field`;
HO-AT2, length scale :math:`\ell = 10\,\text{mm}`, driven by the cohesive
energy ``PsiField``). The material is steel (:math:`E = 200\,\text{GPa}`,
:math:`\nu = 0.3`, tensile and shear strength :math:`150\,\text{MPa}`,
fracture energy :math:`20\,\text{kJ/m}^2`, failure potential ``r1``), with
inertia and a damping coefficient of
:math:`8 \times 10^9\,\text{Pa}\,\text{s/m}^2`. The mesh is refined
adaptively to :math:`\ell/2` wherever the cohesive strain (``etaNorm``) is
non-zero, and the time step is reduced so that the crack grows by at most
:math:`4\,\ell` per step (:math:`2\,\ell` for ``dynamic``). Each time step
makes at most five passes over the displacement and phase-field solves; a step
that has not converged after five passes keeps its last iterate. Compared with
20 passes, this halves the run time of ``full_plate`` and changes its peak
force by less than 2 %.

The displacements are solved with the exact line search of
:cite:t:`Heinzmann2026` (see :doc:`../../api/core/solvers/nonlinear`), which
takes the step length that minimizes the incremental energy along the Newton
direction. While the cracks grow, the default search, which halves the step
until the residual norm decreases, often finds no such decrease, and every
Newton solve that then fails rejects the time step and cuts it by four. A
Newton direction from a positive-definite tangent always decreases the
energy, so minimizing the energy instead keeps most of these solves
converging. For the same results, this shortens the run of ``dynamic`` by
44 % and that of ``full_plate`` by 23 %; in ``single_edge_notched``, whose
crack grows stably and where the default search shortens only 3 % of the
Newton steps, the run time is unchanged.

``full_plate``
   A :math:`1 \times 1\,\text{m}` plate with a central elliptical hole
   (semi-axes :math:`0.1` and :math:`0.083\,\text{m}`, ellipticity 1.2,
   rotated by 22.5°; mesh generator ``FullPlateWithHole``, with elements of
   :math:`10\,\text{mm}` within :math:`50\,\text{mm}` of the hole), fixed at
   the bottom and compressed from the top at :math:`3\,\mu\text{m/s}`
   (``Boundary:DisplacementControl``,
   :doc:`../../api/boundary/displacement_control`).
``single_edge_notched``
   A :math:`1 \times 1\,\text{m}` plate with a horizontal notch of
   :math:`0.5\,\text{m}` (mesh generator ``SingleEdgeNotched``), fixed at the
   bottom; the top is moved horizontally at :math:`1\,\mu\text{m/s}` with its
   vertical displacement held at zero. This case uses the opening-only
   strength surface ``r2_opening`` (failure types in
   :doc:`../../api/solids/cohesive_viscoelastic`), with which cracks only open
   and cracked material still carries compression. Its parameter
   :math:`f_s`, which for this surface only shapes the tensile part of the
   strength surface, is raised to :math:`187.5\,\text{MPa}`, as the surface
   needs :math:`f_t \leq \sqrt{2/3}\,f_s`.
``dynamic``
   A :math:`1 \times 0.5\,\text{m}` plate with a :math:`0.25\,\text{m}` notch,
   loaded by a traction of :math:`10\,\text{MPa}` applied at once on the top
   and bottom edges (``Boundary:ExternalForce``,
   :doc:`../../api/boundary/external_force`), without damping and with a
   fracture energy of :math:`1\,\text{kJ/m}^2` instead of
   :math:`20\,\text{kJ/m}^2`, and with the one-multiplier failure potential
   ``r2_coaxial`` instead of ``r1``.

The two displacement-controlled cases stop once the force has dropped below
10 % of its peak, or at :math:`t = 1\,500\,\text{s}`. The mesh generators
are described in :doc:`../../api/mesh_generators`.

Options
-------

``--case`` selects ``full_plate`` (default), ``single_edge_notched`` or
``dynamic``. The common options ``--quick``, ``--no-plots`` and
``--output-dir`` are described in :doc:`../index`; ``--quick`` doubles the
element size and runs five time steps.

Running
-------

.. code-block:: bash

   python examples/fracture/cohesive_phasefield.py --case full_plate
   mpirun -n 8 python examples/fracture/cohesive_phasefield.py --case dynamic

The figures (PNG), movies (MP4) of the fields, and animations of each mesh
refinement are written to
``examples/fracture/results/cohesive_phasefield/<case>/``, or to the folder
given by ``--output-dir``.

Run times with the default settings and all plots and movies:

.. list-table::
   :header-rows: 1

   * - Case
     - Ranks
     - Run time
     - Cells (initial / final)
     - End of the run
   * - ``full_plate``
     - 8
     - 11 min
     - 2 040 / 24 700
     - force drop, :math:`t = 211\,\text{s}`
   * - ``single_edge_notched``
     - 8
     - 18 min
     - 1 190 / 11 500
     - end time :math:`t = 1\,500\,\text{s}`
   * - ``dynamic``
     - 8
     - 31 min
     - 2 180 / 21 000
     - end time :math:`t = 10^{-3}\,\text{s}`, 334 steps

In ``full_plate`` and ``dynamic`` most of the time is spent while the cracks
grow fast: the time step is then reduced to keep the crack growth per step
below its limit, and the mesh is refined after almost every step. The crack of
``single_edge_notched`` grows stably, and its time step never drops below
:math:`10\,\text{s}`.

Sample output
-------------

Full plate with hole
^^^^^^^^^^^^^^^^^^^^

.. figure:: ../../_static/examples/cohesive_phasefield/full_plate_phasefield.png
   :width: 60%
   :align: center

   Phase field at the end of the simulation.

.. figure:: ../../_static/examples/cohesive_phasefield/full_plate_u_y.png
   :width: 60%
   :align: center

   Vertical displacement at the end of the simulation.

.. figure:: ../../_static/examples/cohesive_phasefield/full_plate_force.png
   :width: 55%
   :align: center

   Force on the top edge (N/m) against its displacement (m), both negative
   in compression.

Cohesive strain first appears at the sides of the hole at a force of
:math:`49\,\text{MN/m}`, about half the peak: there the hoop stress, about
three times the applied stress, reaches :math:`146\,\text{MPa}`, the
compressive strength of the ``r1`` surface in plane strain. The peak force is
1.8 times higher. Up to the peak, cohesive strain spreads over about
:math:`0.012\,\text{m}^2` beside the hole, two zones some
:math:`8\,\text{cm}` across, of the order of the cohesive length
:math:`E G_c / f_t^2 \approx 0.18\,\text{m}`, while the phase-field crack
has grown by only :math:`2\,\text{cm}` and the plate has lost 3 % of its
stiffness. These cohesive zones redistribute the stress concentration, so
that the load the plate carries is set by the fracture energy as well as by
the strength :cite:p:`Hageman2026b`.

Beyond the peak the crack growth is unstable: the cracks grow by
:math:`0.6\,\text{m}` within about :math:`2\,\text{s}`, while the top edge
moves by only a few micrometres, so that the force drops at an almost
constant displacement. In compression the ``r1`` surface limits the
deviatoric stress only, without pressure dependence, and the cracks follow
planes at about 50° to the loading direction, close to the 45° planes of
largest shear stress. Its volumetric penalty in compression keeps the crack
faces from interpenetrating, so the part of the plate above the cracks slides
down along them as a rigid block, as the jump in the vertical displacement
shows.

Single-edge-notched plate in shear
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. figure:: ../../_static/examples/cohesive_phasefield/single_edge_notched_phasefield.png
   :width: 60%
   :align: center

   Phase field at the end of the simulation.

.. figure:: ../../_static/examples/cohesive_phasefield/single_edge_notched_u_x.png
   :width: 60%
   :align: center

   Horizontal displacement at the end of the simulation.

.. figure:: ../../_static/examples/cohesive_phasefield/single_edge_notched_force.png
   :width: 55%
   :align: center

   Horizontal force on the top edge (N/m) against its horizontal displacement
   (m).

With the opening-only strength surface the crack can only open, and it kinks
out of the notch plane. It leaves the notch tip at about 67° below the notch
line, close to the 70.5° at which the maximum tangential stress criterion
predicts a crack under pure mode II loading to kink :cite:p:`Erdogan1963`, and
turns to about 50° further down, towards the 45° normal to the largest
principal stress of the shear loading. This is the tensile crack path of the
shear test of :cite:t:`Miehe2010a`.

The sharp notch concentrates the stress at its tip, so that the strength is
reached there already at a force of :math:`5.7\,\text{MN/m}`, a quarter of
the first maximum of :math:`24\,\text{MN/m}`. From then on a cohesive zone
forms at the tip, in which the strength surface bounds the stress, but the
crack grows only once the energy released at the tip exceeds the fracture
energy: at :math:`21\,\text{MN/m}` it has grown by only
:math:`3\,\text{mm}`. Nucleation and growth are thus controlled separately,
by the strength surface and by :math:`G_c` :cite:p:`Hageman2026b`. Once the crack approaches the bottom edge, the load is
carried by the part of the plate to the right of the crack, which connects the
top edge to the fixed bottom edge over the remaining :math:`0.2\,\text{m}`.
Its stiffness, 30 % of that of the intact plate, is the slope of the force at
the end of the run. As the plate does not separate, the force does not drop
below 10 % of its peak, and the run ends at the end time. The damaged layer
along the top edge near the right corner is an artefact of the boundary
conditions: the horizontal displacement prescribed on the top edge meets the
free right edge there, which concentrates the stress.

Dynamic crack branching
^^^^^^^^^^^^^^^^^^^^^^^

.. figure:: ../../_static/examples/cohesive_phasefield/dynamic_phasefield.png
   :width: 60%
   :align: center

   Phase field at the end of the simulation.

.. figure:: ../../_static/examples/cohesive_phasefield/dynamic_u_y.png
   :width: 60%
   :align: center

   Vertical displacement at the end of the simulation.

.. figure:: ../../_static/examples/cohesive_phasefield/dynamic_crack_length.png
   :width: 55%
   :align: center

   Crack length (m) against time (s).

The crack accelerates from the notch tip to about :math:`1\,150\,\text{m/s}`,
0.4 times the Rayleigh wave speed :math:`c_R \approx 2\,900\,\text{m/s}` of
the steel, the limiting speed of a tensile crack :cite:p:`Freund1990`, and
branches near the middle of the plate. After branching, crack length is
created at about :math:`2\,500\,\text{m/s}`, yet each arm runs at only
about :math:`1\,250\,\text{m/s}`: the energy that the loading supplies
beyond what a single tip can dissipate goes into additional crack surface
rather than into a faster tip. With the low fracture energy of this case this
additional surface is cheap compared to the elastic and kinetic energy
released by the fast crack, so that branching acts as an additional
dissipation mechanism :cite:p:`Hageman2026b`. Once the arms reach the loaded
edges, the plate is cut into three pieces, which the edge tractions pull
apart. The later secondary branches cut a small piece off near the end of each
arm; loaded by the same traction but with little mass, it moves fastest.
Throughout, the cracked material keeps its full density, as the phase field
degrades only the strength of the cohesive model.

References
----------

.. bibliography::
   :filter: docname in docnames

Source code
-----------

.. literalinclude:: ../../../examples/fracture/cohesive_phasefield.py
   :language: python
   :caption: examples/fracture/cohesive_phasefield.py
