Multi-Domain Tensile Bar
========================

This example pulls apart a double-edge-notched steel bar, with the phase field
solved only in the notched centre of the bar, and follows its
force-displacement path through snap-back. Restricting the fracture model to
the region where the crack is expected limits the phase-field degrees of
freedom to that region, and allows the fine mesh needed to resolve the phase
field to be used there only; the example shows how models are restricted to
named subdomains. Two crack models are compared on the same bar, with the
same tensile strength and fracture energy: an AT1 phase field driven by the
elastic energy :cite:p:`Pham2011`, and the strength-based cohesive phase
field of :cite:t:`Hageman2026b`.

Set-up
------

The bar is :math:`100 \times 20\,\text{mm}`, with a notch of
:math:`0.25\,\text{mm}` width and :math:`4\,\text{mm}` depth in the middle of
the top and bottom edges (plane strain). The ``NotchedTensileBar`` mesh
generator (:doc:`../../api/mesh_generators/notched_tensile_bar`) splits it
into three conforming subdomains: ``domain:left`` and ``domain:right``
(element size :math:`2\,\text{mm}`) and the :math:`20\,\text{mm}` wide
``domain:centre`` around the notches (element size :math:`0.25\,\text{mm}`).
The notches are a quarter of the phase-field length scale wide, so that the
phase field sees them as cracks: a notch as wide as :math:`\ell` has two
corners a length scale apart, and the crack starts from one of them, beside
the middle of the notch.

The steel has :math:`E = 210\,\text{GPa}`, :math:`\nu = 0.3` and a tensile
strength :math:`f_t = 500\,\text{MPa}`; the phase field has
:math:`\ell = 1\,\text{mm}`. Both cases use
:math:`G_c = 8\,\ell f_t^2 / (3E) = 3.17\,\text{kJ/m}^2`
(:func:`~femcubes.core.utils.maths_utils.ft_to_Gc`), the fracture energy at
which the AT1 model has the strength :math:`f_t` :cite:p:`Tanne2018`; the
cohesive model has the strength :math:`f_t` by construction.

``at1``
   All three subdomains are linear elastic (``Solid:LinearElastic``,
   :doc:`../../api/solids/linear_elastic`); in ``domain:centre`` the stiffness
   is degraded by the phase field (``Solid:PhaseField``,
   :doc:`../../api/solids/phase_field`; AT1), driven by the elastic energy
   (``CrackDrivingForce = "FullEnergy"``), with irreversibility through an
   augmented Lagrangian. AT1 has an elastic stage, and its crack band has a
   finite width.
``cohesive``
   ``domain:centre`` is the cohesive solid ``Solid:Cohesive_LinearElastic``
   (:doc:`../../api/solids/cohesive_linear_elastic`; failure potential ``r1``,
   shear strength :math:`f_t`), in which cracks open through fracture
   eigenstrains once the stress reaches the strength surface, and the phase
   field (AT2, with a history field) degrades the strength rather than the
   stiffness.

In both cases the phase field acts on ``domain:centre`` only, so it has
degrees of freedom only there. The left end is clamped
(``Boundary:PrescribedValue``, :doc:`../../api/boundary/prescribed_value`),
and the right end is loaded by ``Boundary:PathFollowingControl``
(:doc:`../../api/boundary/path_following_control`): its displacement grows by
at most :math:`5\,\mu\text{m}` per step (:math:`1\,\mu\text{m/s}` with steps
of :math:`5\,\text{s}`), and less, or decreases, when the
largest strain increment outside the crack in ``domain:centre`` would exceed
:math:`5 \times 10^{-4}` (``at1``) or :math:`1.5 \times 10^{-3}`
(``cohesive``) per step. This is the control by maximum strain increment
outside the crack of :cite:t:`Loiseau2026`. A cohesive crack opens while its
phase field is still small, so there the limit acts on the opening of the
cohesive zone, a strain of the order of the opening over the element size,
and needs the larger value. Each step makes at most ten passes over the
displacement and phase-field solves, and the run ends 50 steps after the
force has dropped below 5 % of its peak.

Every model names the subdomain it acts on in its ``"domain"`` entry.
Boundary names follow the same ``<boundary>:<subdomain>`` scheme: ``top``
covers ``top:left``, ``top:centre`` and ``top:right``.

Options
-------

``--case`` selects ``at1`` (default) or ``cohesive``. The common options
``--quick``, ``--no-plots`` and ``--output-dir`` are described in
:doc:`../index`; ``--quick`` uses a coarser mesh, a lower strength and three
time steps.

Running
-------

.. code-block:: bash

   python examples/fracture/multidomain_tensile_bar.py --case at1
   mpirun -n 8 python examples/fracture/multidomain_tensile_bar.py --case cohesive

The figures (PNG) and movies (MP4) of the phase field and the horizontal
displacement are written to
``examples/fracture/results/multidomain_tensile_bar/<case>/``, or to the
folder given by ``--output-dir``.

Run times with the default settings and all plots and movies (16 770 cells):

.. list-table::
   :header-rows: 1

   * - Case
     - Ranks
     - Run time
     - Steps
   * - ``at1``
     - 8
     - 12 min
     - 453
   * - ``cohesive``
     - 8
     - 11 min
     - 437

Sample output
-------------

In the phase-field figures, the outer subdomains are drawn without colour,
since the phase field does not exist there.

``at1``
^^^^^^^

.. figure:: ../../_static/examples/multidomain_tensile_bar/at1_force_displacement.png
   :width: 60%
   :align: center

   Force (N/m) against the displacement of the right end (m).

.. figure:: ../../_static/examples/multidomain_tensile_bar/at1_phasefield.png
   :width: 70%
   :align: center

   Phase field at the end of the simulation.

``cohesive``
^^^^^^^^^^^^

.. figure:: ../../_static/examples/multidomain_tensile_bar/cohesive_force_displacement.png
   :width: 60%
   :align: center

   Force (N/m) against the displacement of the right end (m).

.. figure:: ../../_static/examples/multidomain_tensile_bar/cohesive_phasefield.png
   :width: 70%
   :align: center

   Phase field at the end of the simulation.

Discussion
^^^^^^^^^^

In both cases the force peaks and then falls with the end displacement: the
path snaps back. At the peak of ``at1`` (:math:`4.88\,\text{MN/m}` at
:math:`113\,\mu\text{m}`, a mean stress over the ligament of
:math:`406\,\text{MPa}`) the bar stores
:math:`\tfrac{1}{2}F\bar{u} = 275\,\text{J/m}`, seven times the
:math:`38\,\text{J/m}` that a crack through the :math:`12\,\text{mm}`
ligament dissipates. In a quasi-static step, the work :math:`F\,\mathrm{d}\bar{u}`
equals the change of the elastic energy plus the energy dissipated by the
crack. When the unloading bar releases more elastic energy than the growing
crack can dissipate, the end must move back (:math:`\mathrm{d}\bar{u} < 0`),
here down to :math:`15\,\mu\text{m}`. Under displacement control, the crack
would instead cross the ligament in a single step at the peak, and the energy
between the two paths, which a real bar turns into kinetic energy, would be
lost in that jump. In the nearly vertical stretch of both curves, between
crack lengths of about 7 and 10 mm (``at1``), the crack grows at an almost
constant end displacement: there the released elastic energy nearly balances
the dissipation.

Path-following makes every step an equilibrium state, so the energy can be
checked. In ``at1``, the work along the path minus the elastic energy left at
the end, :math:`43.17\,\text{J/m}`, equals :math:`G_c` times the regularized
crack length :math:`\Gamma_\ell` (:math:`43.18\,\text{J/m}`): AT1 with its
irreversibility imposed through an augmented Lagrangian is variational, so
all the work that is not stored is dissipated by the crack.
:math:`\Gamma_\ell = 13.6\,\text{mm}` exceeds the ligament, as the
regularized crack length overestimates the crack on elements of
:math:`\ell/4`, and it grows further once the bar has been cut through.

The cohesive bar is weaker and less brittle. The stress at the notch roots
reaches :math:`f_t` at 30 % of the peak force; from then on, cohesive zones
open and carry the load at decreasing tractions, and the force peaks at
:math:`2.90\,\text{MN/m}`, 60 % of the ``at1`` peak. The bar then stores
only :math:`99\,\text{J/m}`, 2.6 times the fracture energy of the ligament,
and the path snaps back to :math:`26.5\,\mu\text{m}`, against
:math:`15\,\mu\text{m}` for ``at1``. Behind the crack tips the phase field
stays below one (0.92 at the end), as it describes the loss of cohesion
rather than a traction-free crack; the crack keeps transmitting tractions,
and the force decays slowly as the bar is pulled apart. The dissipated
energy, :math:`33.9\,\text{J/m}`, is within 4 % of :math:`G_c\Gamma_\ell`.

References
----------

.. bibliography::
   :filter: docname in docnames

Source code
-----------

.. literalinclude:: ../../../examples/fracture/multidomain_tensile_bar.py
   :language: python
   :caption: examples/fracture/multidomain_tensile_bar.py
