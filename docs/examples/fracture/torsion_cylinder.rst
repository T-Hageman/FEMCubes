Torsion of a Slotted Cylinder
=============================

This example twists a cylinder with a short surface slot until it breaks, in
three dimensions and with inertia. Torsion loads the material in pure shear,
whose largest principal stress acts at 45 degrees to the axis, so that a
brittle bar in torsion breaks along a helical surface. The case tests two
things that plane problems do not: that the crack of the strength-based
cohesive phase-field model :cite:p:`Hageman2026b` follows the principal
stress as a curved surface, and that this surface, which no mesh follows and
whose faces open and slide as the bar untwists, releases its stress without
damaging the material beside it. The second point is what the failure type
``r2_crack_frame`` (:doc:`../../api/solids/failure_surfaces`) is for.

Set-up
------

The cylinder has a radius of :math:`25\,\text{mm}` and a length of
:math:`200\,\text{mm}` (``Cylinder`` mesh generator,
:doc:`../../api/mesh_generators/cylinder`). A planar slot of
:math:`15\,\text{mm}` length, :math:`7.5\,\text{mm}` depth and
:math:`1\,\text{mm}` width is cut into the surface at mid-height, at 45
degrees to the circumferential direction, normal to the largest principal
stress of the twist. The slot is a third of the length scale wide, so the
phase field sees it as a crack.

The material has :math:`E = 3\,\text{GPa}`, :math:`\nu = 0.3`,
:math:`\rho = 1180\,\text{kg/m}^3`, a tensile strength
:math:`f_t = 10\,\text{MPa}` and a fracture energy
:math:`G_c = 166.7\,\text{J/m}^2`, which gives a cohesive length
:math:`E G_c / f_t^2 = 5\,\text{mm}`. The phase-field length scale is
:math:`\ell = 3\,\text{mm}`.

``Solid:Cohesive_LinearElastic``
   (:doc:`../../api/solids/cohesive_linear_elastic`) with the failure type
   ``r2_crack_frame``. The material fails by opening on the plane of the
   largest principal stress once that stress reaches :math:`f_t`, also in
   pure shear. The cohesive strain of a point that has opened is described
   in the frame of its crack: an opening, a slip on the crack plane, limited
   by the degraded shear strength :math:`d\,f_s`
   (:math:`f_s = 30\,\text{MPa}`), and, in proportion to the opening, a
   strain in the crack plane. An open, fully damaged crack then carries no
   stress, and a closed one the compression normal to it. The remaining
   parameters have their default values (:math:`f_c = 10 f_t`,
   ``k_release = 1``, ``kappa_s`` :math:`= 10^{-7}`).
``Solid:PhaseField``
   (:doc:`../../api/solids/phase_field`) with the higher-order crack density
   ``HO-AT2`` and a quadratic interpolation, driven by the dissipation of
   the cohesive strain, with a history field for irreversibility and the
   correction of the fracture energy for the element size. Its auxiliary
   gradient field gives ``r2_crack_frame`` the normal of the crack.
``Boundary:Torsion``
   (:doc:`../../api/boundary/torsion`) rotates the top face about the axis
   at :math:`10^{-3}\,\text{rad/s}`; the bottom face is clamped. With
   ``Torque_Cutoff = 0.05`` the run ends 50 steps after the torque has
   dropped below 5 % of its peak, when the bar has separated and its two
   halves rebound.

The mesh starts with :math:`5\,\text{mm}` elements and is refined to
:math:`\ell` wherever the cohesive strain ``etaNorm`` exceeds
:math:`10^{-4}`, 3 % of the elastic strain :math:`f_t/E` at the strength,
with one buffer layer. Since the cohesive strain is zero outside the
cohesive zone, the refined zone follows the crack front closely. The time
step is :math:`2\,\text{s}` during the loading and is cut, down to fractions
of a microsecond, so that the crack area grows by at most
:math:`62.5\,\text{mm}^2` per step (``TimeStepControl`` ``"Measure"``).

The linear systems are solved with GMRES and algebraic multigrid
(``Linear_Solver = GAMG``, :doc:`../../api/core/solvers/linear`). With
``HO-AT2`` the phase-field step solves the phase field together with an
auxiliary gradient field, four unknowns per node, and is preconditioned by a
multiplicative field split with one multigrid per field.

Options
-------

The common options ``--quick``, ``--no-plots`` and ``--output-dir`` are
described in :doc:`../index`; ``--quick`` runs three steps of the elastic
loading on a shorter, coarser cylinder.

Running
-------

.. code-block:: bash

   mpirun -n 30 python examples/fracture/torsion_cylinder.py

This is a long-running example, outside the 15 minutes of the other
examples. With the default settings, with or without the plots and
movies:

.. list-table::
   :header-rows: 1

   * - Ranks
     - Run time
     - Steps
     - Cells at the end
     - Memory
   * - 30
     - 4.3 h
     - 259
     - 235 000
     - 52 GB

The figures and movies of the phase field, its 0.5 isosurface and the mesh
are written to ``examples/fracture/results/torsion_cylinder/``, or to the
folder given by ``--output-dir``, and the field files for ParaView to its
``Data`` subfolder. The figures below were made from those field files.

Sample output
-------------

.. figure:: ../../_static/examples/torsion_cylinder/torque.png
   :width: 100%
   :align: center

   Torque against the twist angle (left), and torque (middle) and crack area
   (right) against the time after the crack starts to grow.

The response is linear up to the peak torque of :math:`123\,\text{N m}` at a
twist of :math:`35.1\,\text{mrad}`. The nominal shear stress at the surface
is then :math:`2T/(\pi R^3) = 5.0\,\text{MPa}`, half the strength: the slot
concentrates the stress, and the crack starts when the stress at its ends,
which the cohesive zone bounds, reaches :math:`f_t`. Failure is unstable. The
twist is prescribed and does not change during the :math:`0.2\,\text{ms}` in
which the crack runs, so the torque drops at constant angle, at a rate set by
inertia alone. It does not stop at zero: the torque reverses and reaches
:math:`-31\,\text{N m}`, a quarter of the peak, as the upper half, released
from the lower one, swings back past its unloaded position.

.. figure:: ../../_static/examples/torsion_cylinder/crack_surface.png
   :width: 100%
   :align: center

   Crack surface (phase field 0.5) at four times after the crack starts to
   grow.

The crack grows from both ends of the slot as one helical surface, normal to
the largest principal stress of the twist, and no secondary cracks form on
its faces. Its front, measured as the largest distance from the slot,
advances at about :math:`550\,\text{m/s}` over the first
:math:`60\,\text{mm}`, 0.6 times the Rayleigh wave speed of the material
(:math:`917\,\text{m/s}`), and reaches the far side of the cylinder after
:math:`170\,\mu\text{s}`.

The last frame has a second crack, on one side of the clamped face. It forms
230 to :math:`250\,\mu\text{s}` after the first, when the bar has separated
and the torque has reversed, and it is absent from all earlier states. It
belongs to the rebound of the lower half against its rigid clamp and not to
the torsion test; the crack area after :math:`230\,\mu\text{s}` includes it.

The crack frame
---------------

.. figure:: ../../_static/examples/torsion_cylinder/band_width.png
   :width: 100%
   :align: center

   Mean width over the crack (volume over crack area) of the zone with a
   cohesive strain above :math:`10^{-2}` (left) and of the band with a phase
   field above 0.5 (right), against the crack area: ``r2_crack_frame``, and
   the same case with a cohesive strain of opening and slip only. The dashed
   line is the width of the phase-field profile of a crack without width.

The crack surface is curved in two directions, so the rows of elements that
cross it are aligned with it nowhere. The strain of such a row is the jump
of the crack times the direction across the row, and where that direction
differs from the crack normal it has a component in the plane of the crack
that neither an opening nor a slip of the crack can take
(:doc:`../../api/solids/failure_surfaces`). The figure shows the effect of
this component on a cohesive strain that is restricted to opening and slip,
an earlier form of the failure type. The stress that it leaves along the
crack makes the material beside the band yield, so that the zone of cohesive
strain widens with the crack, from 1.4 to :math:`3.4\,\text{mm}` on average,
and the phase-field band follows it. The opening of a crack in a bar that
has broken has no limit, and neither has this growth: it is the stress
locking of smeared-crack models :cite:p:`Jirasek1998`, which here damages
the material instead of only stiffening the response.

``r2_crack_frame`` releases the component in the crack plane as well, in
proportion to the opening. The zone of cohesive strain then stays between
1.6 and :math:`1.9\,\text{mm}` wide while the crack area grows from 10 to
:math:`50\,\text{cm}^2`, which is one row of elements (the elements in the
band measure about :math:`1.6\,\text{mm}`). The rebound differs as well:
:math:`210\,\mu\text{s}` after the crack started, the torque has reached
:math:`-20\,\text{N m}`, against :math:`-8\,\text{N m}` with opening and
slip only, which is consistent with a band that still transfers stress
between the two halves in the latter case.

Two alternatives to the frame of a crack do not give a single crack here. A
slip that is free in every direction relaxes the compression parallel to the
crack in the partly damaged material beside it, its dissipation drives the
phase field, and the same case grows side cracks normal to the crack
surface. A failure type with opening only (``r2_opening``) gives a single
crack, but its faces transfer shear when they close.

Model limitations
-----------------

.. figure:: ../../_static/examples/torsion_cylinder/section.png
   :width: 40%
   :align: center

   Phase field and mesh at the end of the run, on the plane through the axis
   and the centre of the slot. The plane cuts the helical crack obliquely,
   so the band appears wider than it is.

The phase-field band is wider than the profile of a crack without width. For
``HO-AT2`` that profile is :math:`(1 + 2|x|/\ell)\,e^{-2|x|/\ell}`, which
exceeds 0.5 over :math:`1.68\,\ell = 5.0\,\text{mm}`. The band reaches this
width behind the front and keeps growing slowly, to :math:`6.0\,\text{mm}`
on average when the crack has crossed the bar. This remaining growth is a
matter of resolution. The cohesive strain is confined to one row of
elements, and the driving force of the phase field, the dissipation of the
cohesive strain, keeps rising in that row as the crack opens. The phase
field of the whole row then tends to one, and the profile attaches to the
edges of the row instead of to a line. This bounds the width of the band at
the width of the profile plus that of the row, :math:`6.9\,\text{mm}` here,
and a finer mesh lowers the bound. The run ends before the band has reached
it, so the bound itself is not confirmed by this example.

The other limits are those of the failure type
(:doc:`../../api/solids/failure_surfaces`): the crack slides without
friction, and the sliding of a closed crack that is not yet fully damaged
damages it further; a closed crack carries stresses in its plane only up to
its contact pressure; and the crack normal needs the gradient field of a
higher-order phase field.

References
----------

.. bibliography::
   :filter: docname in docnames
