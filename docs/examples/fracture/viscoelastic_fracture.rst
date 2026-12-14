Creep and Cohesive Phase-Field Fracture
=======================================

This example pulls an ice plate with a central hole at a constant strain
rate, such that creep and cohesive fracture compete. Ice creeps under
sustained stress following Glen's flow law :cite:p:`Glen1955`, which relaxes
the stress concentrations at the hole, while the cohesive phase-field model
opens cracks once the stress reaches the strength surface. Which of the two
dominates depends on the loading rate and the fracture energy. This is the
plate-with-hole benchmark of :cite:t:`Hageman2026CMAME` (see
:doc:`../../publications`), at a phase-field length scale of
:math:`0.05\,\text{m}`, the second largest of its length-scale study, which
keeps the run short. The same cohesive model without creep is applied to steel
plates in :doc:`cohesive_phasefield`.

Set-up
------

A :math:`1 \times 1\,\text{m}` plate with a central hole of radius
:math:`R = 0.1\,\text{m}` (mesh generator ``FullPlateWithHole``,
:doc:`../../api/mesh_generators/full_plate_with_hole`). The bottom edge is
clamped (``Boundary:PrescribedValue``,
:doc:`../../api/boundary/prescribed_value`); the top edge is free to move
sideways and is pulled up at :math:`\dot\varepsilon L_y`
(``Boundary:DisplacementControl``,
:doc:`../../api/boundary/displacement_control`), with a nominal strain rate
:math:`\dot\varepsilon = 1.5 \times 10^{-9}\,\text{s}^{-1}`. The phase field
is held at zero in a :math:`0.1\,\text{m}` strip along the clamped edge
(``Solid:No_PhaseField``, :doc:`../../api/solids/no_phase_field`).

* The ice is modelled by ``Solid:Cohesive_ViscoElastic``
  (:doc:`../../api/solids/cohesive_viscoelastic`) as an intrinsic 2-D material
  (``true_2d``): elastic (:math:`E = 9.5\,\text{GPa}`, :math:`\nu = 0.35`),
  Glen creep (:math:`n = 3`,
  :math:`A = 10^{-24}\,\text{Pa}^{-3}\text{s}^{-1}`), and the ``r2_voldev``
  strength surface (tensile strength :math:`0.4\,\text{MPa}`, shear strength
  :math:`0.6\,\text{MPa}`; drawn in :doc:`../../api/solids/failure_surfaces`),
  with inertia and a damping coefficient of
  :math:`10^9\,\text{Pa}\,\text{s/m}^2` that keeps the crack growth quasi-static.
* The phase field ``Solid:PhaseField`` (:doc:`../../api/solids/phase_field`)
  uses AT2 with :math:`G_c = 5\,\text{J/m}^2`, :math:`\ell = 0.05\,\text{m}`
  and a history field, and corrects :math:`G_c` for the element size along
  the crack (``Gc_Mesh_Correction``, :math:`G_c / (1 + 0.33\,h/\ell)`), the
  first-order element-size error of cohesive phase-field models
  :cite:p:`Feng2026AMR`.
* The background element size is :math:`0.03\,\text{m}`, with elements of
  :math:`\min(0.01\,\text{m}, \ell/4)` within :math:`0.025\,\text{m}` of the
  hole. Cells with cohesive strain (``etaNorm``) and three layers around them
  are refined to :math:`\ell/4`, one level per time step.
* Time steps are :math:`200\,\text{s}` (a strain increment of
  :math:`3 \times 10^{-7}`), shortened so that the crack length grows by at
  most :math:`2.5\,\text{mm}` per step. The simulation ends at a top
  displacement of :math:`0.1\,\text{mm}`, or 50 steps after the force on the
  top edge has dropped below 10 % of its peak.
* Each time step makes at most five passes over the displacement and
  phase-field solves; a step that has not converged after five passes keeps
  its last iterate. The displacements are solved with the exact line search of
  :cite:t:`Heinzmann2026` (see :doc:`../../api/core/solvers/nonlinear`), as in
  :doc:`cohesive_phasefield`.

These are the settings of the paper, with four exceptions: elements of
:math:`10\,\text{mm}` instead of :math:`2\,\text{mm}` at the hole, a
refinement buffer of three instead of six layers, at most five instead of ten
staggered passes, and the exact instead of the default line search. The
results below are compared with the paper's run.

Once cohesive strain appears, half of the staggered passes reduce the
residual by less than a quarter, so most steps from then on end after their
fifth pass with the residual above its tolerance. With 20 passes, the peak is
the same and the load drop moves by less than 1 % of the displacement, while
the run takes 50 % longer. Unlike in :doc:`cohesive_phasefield`, no Newton
solve fails with the default line search, which halves the step until the
residual norm decreases. The exact search therefore gives the same curve in
the same run time; it is kept for consistency between the two examples.

Options
-------

``--rate`` selects the strain rate of the paper: ``low``
(:math:`1.0 \times 10^{-9}\,\text{s}^{-1}`), ``medium`` (default,
:math:`1.5 \times 10^{-9}\,\text{s}^{-1}`) or ``high``
(:math:`2.5 \times 10^{-9}\,\text{s}^{-1}`). ``--gc`` sets the fracture
energy in :math:`\text{J/m}^2` (default 5; the paper uses 1, 2.5, 5 and 10,
and for :math:`G_c \geq 10` the run continues to a displacement of
:math:`0.35\,\text{mm}`). ``--ell`` sets the phase-field length scale in m
(default 0.05; the paper uses 0.005 to 0.1), which also sets the refined
element size. The common options ``--quick``, ``--no-plots`` and
``--output-dir`` are described in :doc:`../index`; ``--quick`` uses coarser
elements (:math:`0.1\,\text{m}`, :math:`0.02\,\text{m}` at the hole) and runs
five time steps.

Running
-------

.. code-block:: bash

   mpirun -n 8 python examples/fracture/viscoelastic_fracture.py
   mpirun -n 8 python examples/fracture/viscoelastic_fracture.py --rate high --gc 10

The figures (PNG) and movies (MP4) of the phase field, the vertical
displacement and the vertical stress, the force-displacement curve and the
crack length are written to
``examples/fracture/results/viscoelastic_fracture/``, or to the folder given
by ``--output-dir``; the history of all global measures is written to
``Data/time_data.hdf5`` in the same folder.

On 8 ranks, the default run takes 15 min with all plots and movies;
``--quick`` takes about 15 s on 2 ranks. Most of the run time is spent while the cracks grow: 369 of the 563
steps are shortened to keep the crack growth below its limit, down to
:math:`1\,\text{ms}`, and the mesh is refined 150 times.

Sample output
-------------

The figures below are from the default run on 8 ranks. Adaptive refinement
increases the mesh from 3 100 to 9 070 cells, and the simulation ends after
563 steps, at a top displacement of :math:`0.073\,\text{mm}`, 50 steps
after the force has dropped below 10 % of its peak.

.. figure:: ../../_static/examples/viscoelastic_fracture/force.png
   :width: 55%
   :align: center

   Force on the top edge (N/m) against its displacement (m).

.. figure:: ../../_static/examples/viscoelastic_fracture/phasefield.png
   :width: 60%
   :align: center

   Phase field at the end of the simulation.

.. figure:: ../../_static/examples/viscoelastic_fracture/u_y.png
   :width: 60%
   :align: center

   Vertical displacement at the end of the simulation.

The force, which equals the mean vertical stress in Pa for the
:math:`1\,\text{m}` wide plate, first rises almost linearly and then bends
over as creep relaxes the stress concentration at the hole. Up to the first
cohesive strain, the response is governed by elasticity and creep alone;
from then on, creep in the bulk and the loss of cohesion at the crack
compete to dissipate the work of the imposed displacement
:cite:p:`Hageman2026CMAME`. The peak, at :math:`0.200\,\text{MPa}`, is
reached while the cohesive strain develops, before the phase field has
grown. Two horizontal cracks then run from the sides of the hole, where the
stresses are highest, to the plate edges. The force drops at constant
displacement in three bursts, in which the cracks grow unstably, with stable
growth in between. Behind the crack tips the phase field stays below one, as
it describes the gradual loss of cohesion rather than a traction-free crack.
The cracks therefore still transmit cohesive tractions, and the force decays
slowly once the plate is cut through.

The example reproduces the paper's run at this length scale: the peak force
to within 0.1 %, and a load drop that starts :math:`1\,\mu\text{m}` later,
about 3 % of the displacement. Six buffer layers and the default line search
give the same curve as the example, and 20 passes move the load drop by only
:math:`0.3\,\mu\text{m}`, which leaves the coarser elements at the hole as
the likely source of most of this difference.

The :math:`G_c` correction, which the paper also applies, matters more. On
elements of size :math:`h`, the regularized crack dissipates about
:math:`(1 + 0.33\,h/\ell)\,G_c` :cite:p:`Feng2026AMR`, about 8 % more than
the nominal fracture energy with :math:`h = \ell/4` along the crack. Without
the correction, the cracks therefore need a larger load to grow, and the
force has halved at a top displacement of :math:`46.1\,\mu\text{m}` instead
of :math:`43.1\,\mu\text{m}`. The length scale has an effect of the same
order. In the paper, reducing :math:`\ell` to :math:`0.02\,\text{m}` lowers
the peak by 1 % and starts the load drop :math:`3\,\mu\text{m}` earlier;
below :math:`0.02\,\text{m}` the curve changes little, with peaks within
0.3 % of each other.

References
----------

.. bibliography::
   :filter: docname in docnames

Source code
-----------

.. literalinclude:: ../../../examples/fracture/viscoelastic_fracture.py
   :language: python
   :caption: examples/fracture/viscoelastic_fracture.py
