Ice Shelf Front
===============

This example simulates surface crevasses near the front of a floating ice
shelf whose temperature varies through its thickness. The creep rate of ice
depends strongly on temperature :cite:p:`Paterson1982,CuffeyPaterson2010`:
near the melting point it creeps about twenty times faster than at
:math:`-20\,^\circ\text{C}`. A temperature profile therefore changes how
the stress is distributed through the shelf, and so how deep crevasses
grow. The example compares a shelf with a cold surface and a warm base
against a shelf at uniform temperature, using the ice version of the
cohesive phase-field model of :cite:t:`Hageman2026CMAME`.

Set-up
------

A :math:`600 \times 200\,\text{m}` section of a floating ice shelf, from an
inland symmetry plane (left, held horizontally by
``Boundary:PrescribedValue``, :doc:`../../api/boundary/prescribed_value`) to
the ice front (right), in plane strain (mesh generator ``Rectangle_Notches``,
:doc:`../../api/mesh_generators/rectangle_notches`). Six surface notches,
:math:`0.5\,\text{m}` wide and :math:`10\,\text{m}` deep and
:math:`100\,\text{m}` apart, from :math:`50\,\text{m}` behind the inland
edge to :math:`50\,\text{m}` behind the front, stand for pre-existing
crevasses.

* Gravity and the hydrostatic ocean pressure (``glaciology:OceanPressure``,
  :doc:`../../api/glaciology/ocean_pressure`) on the front and the base act
  in full from :math:`t = 0`; there is no spin-up. The sea level is at the
  flotation height :math:`\rho_i H/\rho_w = 179\,\text{m}`. The pressure on
  the base follows the current height of the base, so it also holds the
  shelf vertically. It is not reduced with the phase field, as the cohesive
  model keeps carrying compression in failed ice.
* The crevasses are dry: no water pressure acts on the crack faces. Basal
  crevasses, which would be filled with sea water, are therefore not
  represented.
* The ice is ``Glaciology:Cohesive_ViscoElastic``
  (:doc:`../../api/glaciology/ice_cohesive_viscoelastic`) with the
  opening-only strength surface ``r2_opening`` (strength in compression
  :math:`f_s = 1.5\,\text{MPa}`; drawn in
  :doc:`../../api/solids/failure_surfaces`), and ``Glaciology:PhaseField``
  (:doc:`../../api/glaciology/ice_phasefield`) with AT2, history
  irreversibility and the mesh correction
  :math:`G_c/(1 + 0.33\,h/\ell)`. ``IceMaterial``
  (:doc:`../../api/glaciology/ice_material`) gives the properties as
  functions of the temperature :math:`T` and the porosity (zero here):
  :math:`E = 9.5\,\text{GPa}`, :math:`\nu = 0.35`,
  :math:`\rho_i = 917\,\text{kg/m}^3`, the tensile strength
  :math:`f_t = 0.2\,\text{MPa}` at every temperature :cite:p:`Vaughan1993`,
  :math:`G_c = 10\,\text{J/m}^2`, and Glen's flow law with :math:`n = 3`
  and the rate factor of :cite:t:`Paterson1982`. Only the creep depends on
  the temperature. The phase-field length scale is
  :math:`\ell = 10\,\text{m}`, about four times the cohesive length
  :math:`l_{ch} = E G_c/f_t^2 = 2.4\,\text{m}`.
* Inertia is included, with a damping coefficient of
  :math:`10^4\,\text{Pa}\,\text{s/m}^2` and the numerical damping of the
  Newmark scheme (:math:`\beta = 0.5625`, :math:`\gamma = 1`)
  :cite:p:`Newmark1959`.
* The temperature is set once, after the fields are initialized, and does
  not change during the run (no heat transport). Case ``profile``:
  linear from :math:`-20\,^\circ\text{C}` at the surface to
  :math:`-2\,^\circ\text{C}` at the base. Case ``uniform``: the mean,
  :math:`-11\,^\circ\text{C}`, everywhere.
* The :math:`25\,\text{m}` background mesh is refined to elements of
  :math:`2.5\,\text{m}` (:math:`\ell/4`) in the cells where the ice has
  opened (cohesive strain ``etaNorm`` at least :math:`3 \times 10^{-12}`)
  and in four layers around them, with up to six refinements per time step
  (see :doc:`../../api/core/mesh`).
* Ten days with time steps of up to three hours. A step in which the cracks
  together grow by more than :math:`2\ell` is repeated with a tenth of the
  time step, down to 1 ms (``"Measure"`` control,
  :doc:`../../api/core/solvers/time_stepping`); otherwise the step grows by
  a factor 1.2 per step. Each step makes at most ten passes over the
  displacement and phase-field solves
  (:doc:`../../api/core/solvers/nonlinear`). The crack depth, from the
  surface to the deepest point where the phase field exceeds 0.5, is
  recorded by ``Solid:CrackDepthMeasure``
  (:doc:`../../api/solids/crack_depth_measure`).

Options
-------

``--case`` (``profile`` or ``uniform``, default ``profile``), ``--ell``
(phase-field length scale in m, default 10; the refined element size follows
it), ``--days`` (simulated time, default 10). The common options
``--quick``, ``--no-plots`` and ``--output-dir`` are described in
:doc:`../index`; ``--quick`` runs two time steps.

Running
-------

.. code-block:: bash

   mpirun -n 8 python examples/glaciology/ice_shelf_front.py --case profile
   mpirun -n 8 python examples/glaciology/ice_shelf_front.py --case uniform

The figures (PNG) and movies (MP4) of the phase field, the horizontal
stress, the vertical displacement and the temperature, and the crack depth
against time, are written to
``examples/glaciology/results/ice_shelf_front/<case>/``, or to the folder
given by ``--output-dir``; the history of all global measures is written to
``Data/time_data.hdf5`` in the same folder.

Run times with the default settings on 8 ranks, with all plots and movies:

.. list-table::
   :header-rows: 1

   * - Case
     - Run time
     - Steps
     - Cells at the end
   * - ``profile``
     - 7 min
     - 111
     - 9 447
   * - ``uniform``
     - 9 min
     - 225
     - 7 752

Both runs start from 852 cells. 72 steps of each run take the full three
hours; the others are shortened while cracks grow. In ``uniform``, 86 steps
are shorter than the 27 s period at which the shelf bobs on the water, down
to 3 ms, while cracks at several notches run; ``profile`` needs no step
shorter than 269 s.

Comparison of the cases
-----------------------

.. figure:: ../../_static/examples/ice_shelf_front/crack_depth.png
   :width: 100%
   :align: center

   Depth of the deepest crevasse below the surface (left) and total length
   of the phase-field cracks (right) against time, on a logarithmic axis,
   for the two cases with the default settings.

.. figure:: ../../_static/examples/ice_shelf_front/phasefield.png
   :width: 100%
   :align: center

   Phase field in the upper 60 m of the shelf after ten days; the notches
   are the white lines at the surface, and the front is at the right edge.

Every vertical section of the shelf carries the force of the water on the
front: the integral of :math:`\sigma_{xx}` over the thickness is
:math:`-161\,\text{MN/m}` at every section in the simulations, less
compressive than the :math:`-180\,\text{MN/m}` of a lithostatic state. The
longitudinal deviatoric stress carries the difference and averages
:math:`\tau_{xx} = \tfrac14 \rho_i g H (1 - \rho_i/\rho_w) = 47\,\text{kPa}`
over the thickness :cite:p:`Weertman1957b`. With this mean spread
uniformly, the horizontal force of the ice would act 3 m higher than that
of the water on the front, so the section also carries a bending moment of
about :math:`0.5\,\text{GN m/m}` :cite:p:`Reeh1968`. As an elastic beam on
the water, the shelf has a flexural length
:math:`(E H^3 / (12 (1-\nu^2) \rho_w g))^{1/4} = 920\,\text{m}`, longer
than the section, so the moment does not decay behind the front:
:math:`\sigma_{xx}-\sigma_{yy}` rises from about :math:`30\,\text{kPa}` at
the base to :math:`150\,\text{kPa}` near the surface, and the ice
:math:`2\,\text{m}` below the surface carries a tension of 80 to
:math:`95\,\text{kPa}` on average between the notches. This stress state
is elastic: it is there from the first step, and creep changes it little
within ten days. Within :math:`35\,\text{m}` of the front, where the front face is free
of stress above the water line, the tension near the surface drops to about
:math:`25\,\text{kPa}`.

The tension between the notches stays below the stress at which ice starts
to open on the ``r2_opening`` surface, :math:`149\,\text{kPa}` at the
surface in elastic plane strain (with the out-of-plane stress
:math:`\nu\sigma_{xx}`). At the notch tips the stress concentration opens
the ice from the first step on, but the cracks do not start at once. Under
the constant load the ice around the notch tips creeps, and the cohesive
zones, already at the strength surface, take up part of this deformation as
opening: at uniform temperature, their largest cohesive strain grows from
:math:`2.3 \times 10^{-4}` after the first step to
:math:`4.5 \times 10^{-4}` after half a day. The model solves creep and
opening as one local problem :cite:p:`Hageman2026CMAME`, so that the ice
keeps opening at a constant load as it creeps. The phase field follows the
opening, and once it exceeds 0.5 below a notch, the crack runs to about
25 m depth within 20 minutes and stops; at uniform temperature this happens
first after 0.50 days. The notches crack one after another: first the one
:math:`150\,\text{m}` behind the front, then the four inland ones within
another quarter of a day, and last the one nearest the front, after 2.4
days, where the free front lowers the tension. As the force and the moment
are the same along the section, all six crevasses reach similar depths
(25.5 to 26.7 m after ten days at uniform temperature), and the front does
not stand out.

The crevasses stop at about 25 m, deeper than the 16 to 21 m at which
:math:`\sigma_{xx}` between the notches turns compressive. In the
zero-stress model of :cite:t:`Nye1955`, dry crevasses reach that depth and
no further; a crevasse concentrates the stress at its tip, and fracture
mechanics gives deeper crevasses where they are far apart, as here (100 m,
four times their depth), whereas closely spaced crevasses shield each other
:cite:p:`vanderVeen1998`. After the first run the crevasses deepen slowly as
the ice keeps creeping, at uniform temperature from 25.0 m after one day to
26.3 m after ten.

The temperature acts only through creep, so both cases start from the same
elastic state. At uniform temperature, creep relaxes part of the bending
stress in the upper half of the shelf, whose mean
:math:`\sigma_{xx}-\sigma_{yy}` falls from 120 kPa (elastic) to 108 to
110 kPa before the cracks start. With the profile, the warm lower ice
relaxes faster and the cold upper ice more slowly, and the upper half
carries 115 to 128 kPa; the ice :math:`2\,\text{m}` below the surface carries
about 10 % more tension between the notches (89 to 96 against 81 to
84 kPa). In steady creep without bending the difference would grow
further: with the same strain rate at every depth, the deviatoric stress
follows :math:`A^{-1/n}`, and the surface of ``profile`` would carry 1.44
times the mean. With more tension in the upper ice, the crevasses of
``profile`` run deeper, to 25.8 m against 24.5 m when the first crack stops,
and to 29.0 m against 26.3 m after ten days. They start later, after 0.60
days, despite the higher tension: the notch tips, 10 m below the surface,
are at :math:`-19\,^\circ\text{C}` instead of :math:`-11\,^\circ\text{C}`,
where the ice creeps 2.4 times more slowly, and the cohesive zones open more
slowly (largest cohesive strain after half a day :math:`3.3 \times 10^{-4}`
against :math:`4.5 \times 10^{-4}`). The last notch, nearest the front,
cracks only after 4.2 days, and its crevasse is the shallowest (26.8 m,
against 28.3 to 29.5 m).

The section ends at a symmetry plane 600 m behind the front, shorter than
the flexural length; in a longer shelf the moment of the front would decay
with distance from it. The temperature is fixed and the crevasses are dry,
so neither the warming of the ice nor water in the crevasses, which drives
them deeper :cite:p:`vanderVeen1998`, is represented.

Phase-field length scale
^^^^^^^^^^^^^^^^^^^^^^^^

With :math:`\ell = 5\,\text{m}` (``--ell 5``, elements of
:math:`1.25\,\text{m}`), the cracks start without waiting for creep. In the
first three-hour step, and still in a step of 18 minutes, the cracks grow
by 41 m together, so the time-step control shortens the first step to
10.8 s. The run then follows the shelf as it settles into flotation under
the suddenly applied loads, with a bobbing period of
:math:`2\pi\sqrt{\rho_i H/(\rho_w g)} = 27\,\text{s}`, and in both cases the
cracks reach 22 to 23 m within 12 s. The 0.5 m notches are narrow
compared with either length scale, as were the notches of the ice cliffs of
:cite:t:`Hageman2026CMAME` (Section 4.2), whose crevasses also started
earlier for a smaller :math:`\ell`. A shelf that has floated for years is
never loaded at once: with :math:`\ell = 10\,\text{m}` this does not matter,
as the first three-hour step is accepted and the cracks wait for creep, but
with :math:`\ell = 5\,\text{m}` the onset includes the response to the
sudden load. After ten days, the crevasses are 27.7 m (``profile``) and
25.8 m (``uniform``) deep, against 29.0 and 26.3 m with
:math:`\ell = 10\,\text{m}`. The final depth depends little on
:math:`\ell`, and the profile deepens the crevasses at both length scales,
by 1.9 m on the :math:`1.25\,\text{m}` elements and by 2.7 m on the
:math:`2.5\,\text{m}` elements, whereas the time at which the crevasses
start depends on :math:`\ell`. Each case with :math:`\ell = 5\,\text{m}`
takes 15 to 16 minutes on 8 ranks without plots and ends with about
13 000 cells.

Sample output
-------------

The figures below are from the default ``profile`` case on 8 ranks.

.. figure:: ../../_static/examples/ice_shelf_front/profile_temperature.png
   :width: 60%
   :align: center

   Temperature (C) of case ``profile``.

.. figure:: ../../_static/examples/ice_shelf_front/profile_sigma_xx.png
   :width: 60%
   :align: center

   Horizontal stress (Pa) of case ``profile`` after ten days.

The overburden dominates the horizontal stress, from
:math:`-1.8\,\text{MPa}` at the base to a tension of about
:math:`0.1\,\text{MPa}` at the surface; the crevasses release the tension
around them.

References
----------

.. bibliography::
   :filter: docname in docnames

Source code
-----------

.. literalinclude:: ../../../examples/glaciology/ice_shelf_front.py
   :language: python
   :caption: examples/glaciology/ice_shelf_front.py
