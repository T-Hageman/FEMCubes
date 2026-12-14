Tensile Ice Block
=================

This example pulls a notched block of ice at a constant velocity and compares
two fracture models, each for elastic ice and for ice that creeps following
Glen's flow law :cite:p:`Glen1955,CuffeyPaterson2010`. In the standard
phase-field model the elastic energy drives the crack, and the tensile
strength follows from the fracture energy and the phase-field length scale
:cite:p:`Pham2011,Tanne2018`. In the cohesive phase-field model a crack opens
where the stress reaches a strength surface, independent of the length scale
:cite:p:`Hageman2026b`, and with creep the two mechanisms compete
:cite:p:`Hageman2026CMAME`. All four cases share the elastic constants, the
tensile strength and the fracture energy, so that their differences come from
the models alone. The pulling velocity is chosen such that creep changes the
response without preventing fracture.

Set-up
------

A :math:`200 \times 130\,\text{m}` block of ice with a surface notch of
:math:`1\,\text{m}` width and :math:`25\,\text{m}` depth at its middle (mesh
generator ``Rectangle_Notches``,
:doc:`../../api/mesh_generators/rectangle_notches`; ``--n-notches`` spaces
several notches evenly along the surface), in plane strain and without
gravity. The left edge is fixed horizontally and the bed vertically, both free
to slide (``Boundary:PrescribedValue``,
:doc:`../../api/boundary/prescribed_value`). The right edge is pulled at
:math:`v = 3 \times 10^{-7}\,\text{m/s}` from :math:`t = 0`
(``Boundary:DisplacementControl``,
:doc:`../../api/boundary/displacement_control`), a mean strain rate
:math:`v/L = 1.5 \times 10^{-9}\,\text{s}^{-1}`.

* Ice is elastic (:math:`E = 9.5\,\text{GPa}`, :math:`\nu = 0.35`,
  :math:`\rho = 910\,\text{kg/m}^3`) and, in the viscoelastic cases, creeps
  following Glen's law with :math:`n = 3` and
  :math:`A = 10^{-24}\,\text{Pa}^{-3}\text{s}^{-1}`. Inertia is included,
  with a damping coefficient of :math:`100\,\text{Pa}\,\text{s/m}^2` and the
  numerical damping of the Newmark scheme (:math:`\beta = 0.5625`,
  :math:`\gamma = 1`) :cite:p:`Newmark1959`.
* All cases have the tensile strength :math:`f_t = 0.4\,\text{MPa}`, the
  fracture energy :math:`G_c = 798\,\text{J/m}^2`, the phase-field length
  scale :math:`\ell = 5\,\text{m}` and the higher-order crack density HO-AT2
  with a history field (``Solid:PhaseField``,
  :doc:`../../api/solids/phase_field`).
* The cases (``--case``):

  ``le`` / ``ve``
     standard phase-field fracture of elastic or viscoelastic ice
     (``Solid:LinearElastic``, :doc:`../../api/solids/linear_elastic`, and
     ``Solid:ViscoElastic``, :doc:`../../api/solids/viscoelastic`), driven by
     the elastic energy;
  ``le_cohesive`` / ``ve_cohesive``
     the cohesive phase-field model without and with creep
     (``Solid:Cohesive_LinearElastic``,
     :doc:`../../api/solids/cohesive_linear_elastic`, and
     ``Solid:Cohesive_ViscoElastic``,
     :doc:`../../api/solids/cohesive_viscoelastic`) with the opening-only
     strength surface ``r2_opening`` (shear strength :math:`1.5\,\text{MPa}`;
     drawn in :doc:`../../api/solids/failure_surfaces`), as in
     :doc:`ice_cliffs`.

* The :math:`10\,\text{m}` background mesh is refined to elements of
  :math:`2.5\,\text{m}` (:math:`\ell/2`) in the cells
  where the phase field reaches 0.05 (standard) or 0.1 (cohesive), and in
  two layers around them (see :doc:`../../api/core/mesh`). The fully damaged
  core of the HO-AT2 profile is wider than that of AT2 at the same length
  scale (half-width at a phase field of 0.9: :math:`0.27\,\ell` against
  :math:`0.10\,\ell`), so that :math:`\ell/2` resolves it.
* Load steps move the right edge by :math:`0.1\,\text{mm}` (333 s); a step
  in which the crack grows by more than one refined element is repeated with
  half the time step (``"Measure"`` control,
  :doc:`../../api/core/solvers/time_stepping`). Each step makes at most five
  passes over the displacement and phase-field solves
  (:doc:`../../api/core/solvers/nonlinear`). The simulation ends at a
  displacement of :math:`25\,\text{mm}`, or 50 steps after the force on the
  right edge has dropped below 5 % of its peak. The crack depth is recorded by
  ``Solid:CrackDepthMeasure`` (:doc:`../../api/solids/crack_depth_measure`).

The fracture energy is that of the standard model. Its homogeneous strength
is :math:`f_t = \sqrt{27 E G_c / (256\,\ell)}`
:cite:p:`Pham2011,Tanne2018`, so that :math:`f_t = 0.4\,\text{MPa}` at
:math:`\ell = 5\,\text{m}` needs :math:`G_c = 798\,\text{J/m}^2`. The
fracture toughness of ice, about :math:`0.1\,\text{MPa}\,\text{m}^{1/2}`
:cite:p:`Petrovic2003`, gives a fracture energy of the order of
:math:`1\,\text{J/m}^2`, at which the same strength would need
:math:`\ell \approx 6\,\text{mm}`: far below any element size that can be
used for a block of this size. The cohesive model takes its strength from
the strength surface and could use the fracture energy of ice; it uses
:math:`798\,\text{J/m}^2` as well, so that both models have the same
cohesive length :math:`l_{ch} = E G_c / f_t^2 \approx 47\,\text{m}`, about
half of the :math:`105\,\text{m}` ligament below the notch.

Options
-------

``--case`` selects the case (default ``ve``). ``--rate`` sets the pulling
velocity in m/s (default :math:`3 \times 10^{-7}`); the load step and the end
of the run are set in displacement, so they do not change with it. At
:math:`10^{-5}\,\text{m/s}` creep raises the peaks by about 1 % and delays
the load drop of ``ve_cohesive`` by 4 % of the displacement, so that the
viscoelastic cases nearly follow the elastic ones. At
:math:`10^{-7}\,\text{m/s}`, ``ve`` levels off at :math:`18.0\,\text{MN/m}`
and cracks at :math:`5.7\,\text{mm}`, while ``ve_cohesive`` levels off at the
same force and its crack starts only at :math:`18.6\,\text{mm}`: the steady
creep stress, :math:`0.16\,\text{MPa}` at this rate, keeps the mean stress
well below the :math:`0.30\,\text{MPa}` at which the ice starts to open (see
below), so that the ice opens only near the notch.
``--n-notches`` sets the number of notches (default 1; 0 gives an unnotched
block). The phase-field length scale is not an option; it is set in the
script (``ELL``). The common options ``--quick``,
``--no-plots`` and ``--output-dir`` are described in :doc:`../index`;
``--quick`` runs two load steps.

Running
-------

.. code-block:: bash

   mpirun -n 8 python examples/glaciology/tensile_ice.py
   mpirun -n 8 python examples/glaciology/tensile_ice.py --case ve_cohesive --rate 1e-5

The figures (PNG) and movies (MP4) of the phase field and the horizontal
displacement, the force on the right edge against its displacement and the
crack depth against time are written to
``examples/glaciology/results/tensile_ice/<case>/``, or to the folder given
by ``--output-dir``; the history of all global measures is written to
``Data/time_data.hdf5`` in the same folder.

Run times with the default settings on 8 ranks, with all plots and movies:

.. list-table::
   :header-rows: 1

   * - Case
     - Run time
     - Steps
     - Cells at the end
   * - ``le``
     - 3.5 min
     - 124
     - 5 180
   * - ``ve``
     - 4 min
     - 128
     - 5 240
   * - ``le_cohesive``
     - 5 min
     - 128
     - 4 865
   * - ``ve_cohesive``
     - 17 min
     - 264
     - 5 181

All runs start from 815 cells. The crack growth of ``ve_cohesive`` takes 145
of its 264 time steps, shortened to keep the crack growth per step below one
element, and 146 of its 209 refinements follow the crack.

Comparison of the cases
-----------------------

.. figure:: ../../_static/examples/tensile_ice/force_crack_depth.png
   :width: 100%
   :align: center

   Force on the right edge (MN/m, left) and crack depth below the surface
   (m, right) against the displacement of the right edge, for the four cases
   with the default settings.

.. figure:: ../../_static/examples/tensile_ice/phasefield_matrix.png
   :width: 90%
   :align: center

   Phase field at the end of each case: rows are the fracture models, columns
   elastic (left) and viscoelastic (right).

All cases respond with the same stiffness at first. The elastic standard
model stays linear up to its peak, :math:`17.4\,\text{MN/m}` at
:math:`2.75\,\text{mm}`, after which the crack runs to the bed at constant
displacement. The elastic cohesive model starts to open at the notch already
at :math:`3.2\,\text{MN/m}` (:math:`0.5\,\text{mm}`), where the stress
concentration first reaches the strength surface. The opening ice keeps
transmitting stress as it softens, and its cohesive zone grows to
:math:`7\,530\,\text{m}^2`, 29 % of the block, before the crack runs at
:math:`31.3\,\text{MN/m}` (:math:`5.45\,\text{mm}`).

Runs without a notch (``--n-notches 0``) show that the notch causes this
difference. Unnotched, the standard model fails at a mean stress of
:math:`0.38\,\text{MPa}`, and the cohesive model starts to open at
:math:`0.30\,\text{MPa}`. Both differ from :math:`f_t` through the plane
strain of the block. The out-of-plane stress :math:`\nu\sigma_{xx}` lowers
the elastic energy at a given :math:`\sigma_{xx}`, which raises the strength
of the standard model to :math:`f_t/\sqrt{1-\nu^2} = 0.43\,\text{MPa}`, and
it adds a tensile principal stress, which lowers the onset of opening on the
``r2_opening`` surface. With the notch, the cohesive model peaks at a mean
stress of :math:`0.30\,\text{MPa}` over the :math:`105\,\text{m}` of ice
below the notch, 98 % of the stress at which opening starts. The block is
small compared with the cohesive length, so that the cohesive zone spreads
through much of the ligament before the crack runs, and nearly the whole
ligament carries this stress. The standard model reaches only 44 % of its
net-section strength (:math:`0.38\,\text{MPa}` over :math:`105\,\text{m}`).
Its damage zone scales with :math:`\ell` rather than
with :math:`l_{ch}`, so that it responds to the stress concentration within a
few metres of the notch: a linear-elastic estimate puts the stress
:math:`2\,\text{m}` (:math:`0.4\,\ell`) ahead of the notch at 2.8 times the
mean stress, the ratio between its unnotched and notched peaks. The two
models share :math:`E`, :math:`f_t` and :math:`G_c`, and with them
:math:`l_{ch}`, but only the cohesive model has a process zone of that size.

Creep relaxes the stress at the notch, and both viscoelastic cases crack
later than their elastic counterparts. In the standard model the effect is
small: ``ve`` peaks at :math:`18.3\,\text{MN/m}` at :math:`3.25\,\text{mm}`,
5 % above ``le``, as its peak comes early, before much creep strain has
accumulated. The cohesive model needs larger displacements to reach its peak,
and creep then limits the force. In plane strain, Glen's law gives a steady
creep stress :math:`\sigma_{xx} = 2(\dot\varepsilon/A)^{1/n} = 0.23\,\text{MPa}`
at the mean strain rate, :math:`29.8\,\text{MN/m}` over the full section and
less with the faster creep near the notch, below the peak of
``le_cohesive``. ``ve_cohesive`` therefore levels off at
:math:`24.8\,\text{MN/m}` (:math:`9.3\,\text{mm}`) with a cohesive zone of
only :math:`1\,980\,\text{m}^2`, and its crack starts at
:math:`11.9\,\text{mm}`. After a fast start to a depth of 50 m at
:math:`12.7\,\text{mm}`, the crack grows stably, by 5 to 7 m per millimetre
of displacement, to 110 m at :math:`21.7\,\text{mm}`, and then breaks
through the last 20 m of the ligament at :math:`21.8\,\text{mm}`. In this
stable phase creep relaxes the stress at the crack tip, so that the crack
advances only as far as the imposed displacement loads it: the loading rate
sets the rate of crack growth, the competition between creep and cohesive
fracture of :cite:t:`Hageman2026CMAME`.

The force becomes negative after each final break: the released elastic
energy sets the two halves vibrating, and the numerical damping of the
Newmark scheme removes these vibrations within a few steps.

Phase-field length scale
^^^^^^^^^^^^^^^^^^^^^^^^

All cases use :math:`\ell = 5\,\text{m}`, but the length scale has a
different role in each model. In the standard model it is a material
parameter: at the same :math:`G_c` the strength scales with
:math:`1/\sqrt{\ell}` :cite:p:`Pham2011,Tanne2018`, so that
:math:`\ell = 10\,\text{m}` would lower it from :math:`0.40` to
:math:`0.28\,\text{MPa}`, and the peak forces with it. In the cohesive model
the strength surface is evaluated at each integration point, and
:math:`\ell` only sets the width over which the opening is spread. Varying
:math:`\ell` over an order of magnitude changed the peak loads of a plate
with a hole by less than 5 % :cite:p:`Hageman2026b` (Section 4.1.3), and
with creep the peak loads converge as :math:`\ell` decreases
:cite:p:`Hageman2026CMAME` (Section 3.4). In runs of this block with
:math:`\ell = 10\,\text{m}` on the same :math:`2.5\,\text{m}` elements
(``ELL = 10`` and ``CRACK_BAND_SIZE = 2.5`` in the script), ``le_cohesive``
peaks at :math:`31.4\,\text{MN/m}` (against :math:`31.3`) and
``ve_cohesive`` levels off at :math:`24.5\,\text{MN/m}` (against
:math:`24.8`).

What follows the peak depends more on :math:`\ell`. With
:math:`\ell = 10\,\text{m}`, the crack of ``ve_cohesive`` starts later, at
:math:`12.3` instead of :math:`11.9\,\text{mm}`, and at
:math:`10^{-7}\,\text{m/s}` not before :math:`20\,\text{mm}`, where that
run ended. The :math:`1\,\text{m}`
wide notch is narrow compared with either length scale, as were the
:math:`0.5\,\text{m}` notches in the ice cliffs of
:cite:t:`Hageman2026CMAME` (Section 4.2), whose crevasses also started
later for a larger :math:`\ell`. Once started, the crack jumps from 37 to
65 m and breaks through at :math:`17.0\,\text{mm}`, whereas with
:math:`\ell = 5\,\text{m}` it grows stably to 110 m and breaks through only
at :math:`21.8\,\text{mm}`.
Creep acts on the stresses at the crack tip, so that :math:`\ell` also has
to resolve the cohesive zone (Section 3.4 of the same paper).

Without a notch, the opening starts at :math:`0.30\,\text{MPa}` throughout
the block for both length scales, but nothing localizes it. As
:math:`f_t < \sqrt{2/3}\,f_s`, ``r2_opening`` opens all three directions under
tension, and in plane strain the out-of-plane opening puts
:math:`\sigma_{zz}` in compression, so that :math:`\sigma_{xx}` keeps rising
until the phase field degrades the strength. With the opening spread
uniformly, the phase field follows its homogeneous relation, which depends
on :math:`G_c/\ell` (:cite:t:`Hageman2026CMAME`, Section 2.1.5): the
unnotched block breaks at :math:`0.33\,\text{MPa}` with
:math:`\ell = 10\,\text{m}`, and still carries :math:`0.41\,\text{MPa}` at
:math:`20\,\text{mm}` with :math:`\ell = 5\,\text{m}`. The onset of
opening does not depend on :math:`\ell` in either case, and neither does the
peak where a crack localizes from a stress concentration; the response of
ice opened uniformly beyond the strength surface depends on :math:`\ell`
through :math:`G_c/\ell`, as the strength of the standard model does.

Mesh and solver settings
^^^^^^^^^^^^^^^^^^^^^^^^

On a uniform :math:`2.5\,\text{m}` mesh, the peak forces are up to about 2 %
higher than with the adaptive mesh: :math:`17.8` against
:math:`17.4\,\text{MN/m}` for ``le``, 0.6 % higher for ``le_cohesive``, and
the same for ``ve_cohesive``, whose crack starts within one load step of
that on the adaptive mesh. The difference of ``le`` comes mostly from the
load step rather than from the mesh: in a test of ``le`` at :math:`10^{-5}\,\text{m/s}`
with four times smaller load steps, the uniform and the adaptive mesh give
:math:`17.44` and :math:`17.30\,\text{MN/m}`, a difference of 0.8 %. An
augmented Lagrangian instead of the history field gives the same difference
as the history field, so the transfer of the history field to the refined
cells does not cause it.

Most solves end after the fifth staggered pass with the residual above its
tolerance (85 % in the standard cases, 67 % in ``le_cohesive`` and 73 % in
``ve_cohesive``): the staggered scheme converges only linearly while the
phase field changes the stiffness, and in the standard model the phase field
grows from the first load step on, as its damage has no threshold. The
phase field of such a step lags slightly behind the displacement, which
delays the crack. With up to 20 passes, the peaks of ``le`` and
``le_cohesive`` are 1.2 % and 0.4 % lower, and their load drops come 1.5 %
and 1.9 % earlier in displacement, at 2.5 and 1.3 times the run time.

Sample output
-------------

The figure below is from the default ``ve`` case on 8 ranks; its phase field
is in the second panel of the comparison above.

.. figure:: ../../_static/examples/tensile_ice/ve_u_x.png
   :width: 60%
   :align: center

   Horizontal displacement (m) of ``ve`` at the end of the simulation.

Once the crack has reached the bed, the right half of the block moves with
the pulled edge and the left half has unloaded to almost no displacement; the
displacement jumps across the crack band.

References
----------

.. bibliography::
   :filter: docname in docnames

Source code
-----------

.. literalinclude:: ../../../examples/glaciology/tensile_ice.py
   :language: python
   :caption: examples/glaciology/tensile_ice.py
