Shallow Ice Advance
===================

This example simulates an ice sheet that flows into a valley and spreads over
its bed, which drops below sea level towards the outflow, so that the ice
becomes afloat there. The ice is described by the depth-integrated equations of the
shallow-shelf approximation :cite:p:`Macayeal1989,Greve2009`, in which the
velocity is taken constant over the ice thickness. The momentum balance then
reduces to a two-dimensional problem for the depth-averaged velocity in map
view, coupled to the mass balance for the ice thickness. The ice margin, along
which the ice advances over the initially ice-free bed, is tracked by a level
set.

Set-up
------

The domain is the upper half of a symmetric valley,
:math:`20 \times 5\,\text{km}` (mesh generator ``Rectangle``,
:doc:`../../api/mesh_generators`, element size :math:`200\,\text{m}`). The
unknowns are the depth-averaged velocity ``v``, the ice thickness ``h`` and
the level set ``LS`` that marks the ice margin, solved one after the other in
each time step.

* ``Glaciology:ShallowIce``
  (:class:`femcubes.glaciology.shallow_ice.ShallowIce`) gives the momentum
  and mass balance, with the difference between the ice and ocean pressures
  on the ice front (the water level defaults to :math:`z = 0`) and Budd-type
  basal friction :cite:p:`Budd1979`, a drag proportional to the effective
  pressure at the bed and to the velocity. It also marks the grounded ice
  and reports the ice volume, the grounded and floating areas and the
  outflow.
* ``Glaciology:ShallowIceBC``
  (:class:`femcubes.glaciology.shallow_ice_bc.ShallowIceBC`) sets the boundary
  values: ice of :math:`100\,\text{m}` thickness enters through the left edge
  with a velocity of :math:`10^{-5}\,\text{m/s}` (about 315 m/year), that is
  :math:`5\,\text{m}^3/\text{s}` over the half-width; the bottom edge (the
  valley centre line) and the top edge have zero normal velocity; and the
  right edge is an ice front, on which the ice/ocean pressure difference
  acts once the ice reaches it.
* ``Glaciology:LevelSet``
  (:class:`femcubes.glaciology.level_set.LevelSet`) moves the ice margin with
  the ice velocity. Every 10 steps it is rebuilt as the distance to the
  margin, capped at three times the transition width, the value the inflow
  edge imposes, so that the advected level set has no step at the inflow
  edge; the overshoots of such a step open spurious margins inside the ice.

Initially, 100 m of ice covers the first :math:`800\,\text{m}`. The
simulation covers 100 years in steps of 0.1 year (1000 steps); a step that
fails is repeated with a quarter of the time step, which then grows back by
a factor of 1.2 per step.

The bed is selected with ``--case``:

``slope`` (default)
   a valley, :math:`z = -100 + 0.02\,(L_x - x) + 10^{-5}\,y^2` (m): its
   centre line falls at 2 % from 300 m at the inflow to 100 m below sea level
   at the right edge, below sea level beyond :math:`x = 15\,\text{km}`, and
   the bed rises by 250 m towards the valley side, with a lateral slope of
   up to 10 %;
``flat``
   at :math:`z = 0`.

The velocity step uses Newton's method with a line search; its Jacobian
keeps the Glen viscosity fixed (a Picard-type linearization, see
:class:`~femcubes.glaciology.shallow_ice.ShallowIce`). The thickness step is
solved without a line search (``Step_Line_Searches = {1: "None"}``). Apart
from the penalty that keeps the thickness non-negative, it is linear: the
first Newton step solves the transport, which gives a slightly negative
thickness at a few nodes where the ice drains away, and the second adds the
penalty there. A residual-norm line search would shorten that first step,
since the residual of the newly penalized nodes rises, and then activate the
penalty over several iterations: in the ``slope`` case the thickness step
takes 6.5 iterations on average instead of 2, for the same result.

Options
-------

``--case`` (``slope`` or ``flat``). The common options ``--quick``,
``--no-plots`` and ``--output-dir`` are described in :doc:`../index`;
``--quick`` runs three steps.

Running
-------

.. code-block:: bash

   python examples/glaciology/shallow_ice.py
   mpirun -n 4 python examples/glaciology/shallow_ice.py --case flat

The figures and movies of the velocity components, the thickness, the bed
elevation ``z``, the ice phase of the level set and the grounded ice, a 3-D
view of the thickness (``RO_h``, vertical scale 10), and line plots of the
ice volume, the grounded and floating areas and the ice inflow and outflow
against time are written to ``examples/glaciology/results/shallow_ice/<case>/``,
or to the folder given by ``--output-dir``.

On four ranks, the 1000 steps of the ``slope`` case take about 18 min when
the field plots are drawn only at the end, as for the sample output below. By
default, the script draws the field plots and the movie frames at every step,
which makes each step several times slower; the run time with these default
settings has not been measured.

Sample output
-------------

The figures below are from the default ``slope`` case (44 000 degrees of
freedom) on four ranks, with the field plots drawn once at the end instead of
at every step and without the movies; the physics and the time stepping are
those of the script::

   mpirun -n 4 python docs/scripts/make_example_figures.py run \
       examples/glaciology/shallow_ice.py --final-plots-only -- --case slope

The time label of the field plots counts years of 365 days, whereas the
script uses years of 365.25 days, hence ``100 Y 25 D``; the line plots give
the time in seconds.

.. figure:: ../../_static/examples/shallow_ice/h.png
   :width: 70%
   :align: center

   Ice thickness after 100 years, with the ice margin (black line).

.. figure:: ../../_static/examples/shallow_ice/RO_h.png
   :width: 60%
   :align: center

   Ice thickness drawn on top of the bed, with a tenfold vertical exaggeration.

.. figure:: ../../_static/examples/shallow_ice/v_x.png
   :width: 70%
   :align: center

   Depth-averaged velocity in the flow direction after 100 years.

.. figure:: ../../_static/examples/shallow_ice/grounded.png
   :width: 70%
   :align: center

   Grounded ice (1) after 100 years; the ice beyond the grounding line near
   the right edge floats (0).

With Budd's law on a dry bed, the effective pressure is the ice overburden
:math:`\rho g h`, so the drag :math:`C \rho g h\,v` and the driving stress
:math:`\rho g h\,|\nabla s|` are both proportional to the thickness, and
where they balance the ice slides at :math:`v = |\nabla s|/C`, whatever its
thickness. Along the centre line, with a surface slope close to the 2 % of
the bed, this gives :math:`2 \times 10^{-5}\,\text{m/s}` (630 m/year), the
velocity of the grounded ice there. On the upper flank, the lateral slope of
up to 10 % drives the ice towards the centre line at up to
:math:`10^{-4}\,\text{m/s}`, ten times the inflow velocity, so the flank
drains: the margin bends away from the valley side right after the inflow
and settles about 3 km from the centre line, and the ice collects in the
valley centre, where it is up to 106 m thick.

Beyond :math:`x = 15\,\text{km}` the bed lies below sea level, and the water
pressure at the bed lowers the effective pressure, and with it the drag,
towards zero at flotation. The ice therefore speeds up and thins as it
approaches the grounding line, without a jump in the basal drag, and floats
where it is thinner than :math:`\rho_o/\rho \approx 1.12` times the water
depth: at the centre line, beyond about :math:`x = 18\,\text{km}` rather
than from :math:`x = 15\,\text{km}`, where the bed first drops below sea
level. Without basal drag, the floating ice reaches
:math:`3.8 \times 10^{-5}\,\text{m/s}` (1.2 km/year), driven by the
ice/ocean pressure difference at the front, which on the right edge is
applied as a boundary traction of :math:`\tfrac12\rho g h^2(1-\rho/\rho_o)`
per unit length :cite:p:`Macayeal1989`; a traction-free edge would leave
the floating ice without this tension.

.. figure:: ../../_static/examples/shallow_ice/volume.png
   :width: 60%
   :align: center

   Ice volume of the half valley (m³) against time (s).

.. figure:: ../../_static/examples/shallow_ice/floating_area.png
   :width: 60%
   :align: center

   Area of floating ice (m²) against time (s).

.. figure:: ../../_static/examples/shallow_ice/outflow.png
   :width: 60%
   :align: center

   Ice flux through the right edge (m³/s) against time (s).

The ice first floats after 12 years and reaches the right edge
after 17 years. The volume then levels off, within 1 % of its final
value after 52 years, and after 59 years the outflow is within 1 % of the
inflow of :math:`5\,\text{m}^3/\text{s}`: the ice has reached a steady
state, with 4.35 km³ of ice, 61 km² of grounded and 4.0 km² of
floating ice in the half valley. The floating area peaks at 4.5 km² after
25 years and then shrinks, while the grounded area grows from 57 to 61 km²:
as the ice thickens, the grounding line advances. The small steps in the
floating area come from the grounding indicator, which switches at the
quadrature points of each cell as the grounding line passes them.

The volume balance closes to within 0.2 % of the throughput: the volume
grows by :math:`0.009\,\text{m}^3/\text{s}` more than the inflow minus the
outflow, and 99 % of this is the ice that the penalty adds where the
transport would give a negative thickness, along the margin where the ice
drains away.

The script performs a single pass over the velocity, thickness and level-set
steps per time step (``n_passes = 1``), so the three steps are not iterated
to a converged coupled state, and every time step ends with the solver
warning ``Reached 1 staggered passes with residuals above tolerance``. The
error this leaves is small: with two passes per step, or with half the time
step, the ice volume after 100 years changes by 0.07 % and 0.25 %, the
grounded area by 0.3 % and 1 %, and the floating area, the outflow and the
largest velocity by less than 0.4 %; the ice first floats and leaves the
domain within 0.2 years of the same times. The velocity step needs about
17 Newton iterations per time step, as its Jacobian keeps the viscosity
fixed; the thickness step needs two.

References
----------

.. bibliography::
   :filter: docname in docnames

Source code
-----------

.. literalinclude:: ../../../examples/glaciology/shallow_ice.py
   :language: python
   :caption: examples/glaciology/shallow_ice.py
