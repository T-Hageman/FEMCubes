Failure surfaces
================

The cohesive solids (:doc:`cohesive_viscoelastic`, :doc:`cohesive_viscoelastic_kernel` and
:doc:`cohesive_linear_elastic`) limit the stress through a strength surface, selected with
the material entry ``FailureType``. Cohesive eigenstrains, and with them cracks, develop
where the stress reaches this surface, and the phase field shrinks the surface as the
material is damaged. This page shows the surface of every supported failure type for intact
material, all with the same parameters, and explains what the two strengths ``f_t`` and
``f_s`` mean for each of them. The potentials are listed under *Failure types* in the class
documentation of :doc:`cohesive_viscoelastic`.

The name of a type gives its potential and the cohesive strains it admits. ``r1`` adds a
volumetric and a deviatoric term, ``r2`` takes the root of the sum of their squares
:cite:p:`Vicentini2026`. The suffix gives the cohesive strain: ``coaxial``, one multiplier
along the trial strain; ``voldev``, independent volumetric and deviatoric parts (as ``r1``);
``opening``, opening along the principal directions only; ``crack_frame``, an opening, a
slip and a strain in the crack plane, in the frame of the crack that has formed. ``_DP``
marks a Drucker-Prager-like shear strength in compression. Version 0.1 called ``r2_coaxial``, ``r2_coaxial_DP``,
``r2_voldev``, ``r2_voldev_DP`` and ``r2_opening`` ``r2``, ``r2_DP``, ``r2_2L``,
``r2_2L_DP`` and ``r2_2L_PSD``; these names are accepted with a ``FutureWarning`` until
version 1.0.

The figures are made with
:func:`~femcubes.solids.failure_surface_plot.plot_FailureSurface`, which evaluates the
strength indicator of the C++ kernel. Each has five panels: plane stress
(:math:`\sigma_3 = 0`), plane strain (:math:`\varepsilon_3 = 0`) and true 2-D
(``true_2d=True``) in the principal stresses :math:`\sigma_1` and :math:`\sigma_2`; the
axisymmetric stress states :math:`\sigma_1 = -p + 2q/3`,
:math:`\sigma_2 = \sigma_3 = -p - q/3`, with the pressure :math:`p` (positive in
compression) and the von Mises stress :math:`q`; and the 3-D surface in principal stress
space. The material of all figures, from ``docs/scripts/make_failure_surface_figures.py``,
which makes them:

.. literalinclude:: ../../scripts/make_failure_surface_figures.py
   :language: python
   :start-after: # [material]
   :end-before: # [end material]

To plot the surface of another material, call
``plot_FailureSurface(material, srange, save_path="surface.png")`` with the material
dictionary of the model.

Plane stress, plane strain and true 2-D
---------------------------------------

The three 2-D panels differ in the out-of-plane stress, which matters most under equal
biaxial compression, along the diagonal :math:`\sigma_1 = \sigma_2 < 0`. In plane stress
this state has the same magnitude of the deviatoric stress as uniaxial compression, so the
types without pressure dependence fail at the same stress. In plane strain the out-of-plane
stress :math:`\sigma_3 = \nu(\sigma_1 + \sigma_2)` cancels most of the deviator, and for
these types the strength in equal biaxial compression is the uniaxial compressive strength
divided by :math:`1 - 2\nu`, 2.5 times higher for :math:`\nu = 0.3`; this stretches the
plane-strain surfaces along the diagonal. For the Drucker-Prager-like types the factor is
larger still, as the pressure raises their shear strength. A true 2-D model has no out-of-plane stress at all, and an equal biaxial stress
has no in-plane deviator, so its surfaces are open along the diagonal: no type fails under
equal biaxial compression in true 2-D. The same parameters therefore give a different
compressive response in a plane-strain and a true 2-D simulation.

Strengths
---------

The two strengths enter the potentials differently, so that the same values of ``f_t`` and
``f_s`` give different strengths for each type. The stress at which cohesive strain starts
under uniaxial tension, uniaxial compression and pure shear (:math:`\sigma_1 = -\sigma_2 =
\tau`, the table gives :math:`\tau`), all with :math:`\sigma_3 = 0`, for the material above:

.. csv-table::
   :file: ../../_static/solids/failure_surfaces/strengths.csv
   :header-rows: 1

Only the ``r2_voldev`` types reproduce both strengths as given: ``f_t`` is their uniaxial
tensile strength and ``f_s`` their uniaxial compressive strength. For ``r1``, ``f_s`` bounds
the norm of the deviatoric stress by :math:`f_s/\sqrt2`, which gives a pure-shear strength
of :math:`f_s/2` and a uniaxial compressive strength of :math:`(\sqrt3/2)\,f_s`. For the
one-multiplier ``r2_coaxial``, the uniaxial tensile strength is governed by ``f_s`` rather than by
``f_t`` (see below). For ``r2_crack_frame``, intact material fails by opening only, with a
pure-shear strength equal to ``f_t``; its ``f_s`` is the shear strength of the plane of a
crack that has formed and does not appear in the table. Moving a material from one type to
another with the same ``f_t`` and ``f_s`` thus changes its strengths, by up to 74 % for this
material.

``r1``
------

The potential of :cite:t:`Vicentini2026` with two multipliers, one volumetric and one
deviatoric, each with its own term. The mean stress and the deviatoric stress are therefore
limited independently, by ``f_t`` in tension and by ``f_s``, and the surface has corners
where the two limits meet. In compression the volumetric term becomes a penalty: the
material never fails under hydrostatic compression, and compressive failure is shear at a
deviatoric stress that does not depend on the pressure. Under compression the cracks then
form along the planes of largest shear stress, as in the ``full_plate`` case of
:doc:`../../examples/fracture/cohesive_phasefield`.

.. figure:: ../../_static/solids/failure_surfaces/r1.png
   :alt: Strength surface of r1 in plane stress, plane strain, true 2-D, invariant space and 3-D principal stress space.

``r1_DP``
---------

``r1`` with a deviatoric limit that varies linearly with the volumetric strain through the
friction angle ``DP_phi``, in the manner of a Drucker-Prager criterion
:cite:p:`Hageman2026b`. Confinement then strengthens the material, as in frictional
materials, up to ``DP_q``, which bounds the strength at high pressure; here the uniaxial
compressive strength rises from :math:`1.73` to :math:`2.08\,\text{MPa}`. In tension the
deviatoric limit falls instead, down to :math:`f_s - (f_t/3)\tan\phi_{DP}`, so that
tension combined with shear fails earlier than in ``r1``; the uniaxial tensile strength
remains ``f_t``.

.. figure:: ../../_static/solids/failure_surfaces/r1_DP.png
   :alt: Strength surface of r1_DP in the five stress spaces.

``r2_coaxial``
--------------

The potential of :cite:t:`Vicentini2026` with one multiplier, which combines the volumetric
and deviatoric terms in one root. The two then interact: tension combined with shear fails
before either reaches its own limit, which rounds the tensile cap of the surface. The
cohesive strain follows the direction of the strain, and under a uniaxial stress this strain
is mostly deviatoric, because of the lateral contraction. The uniaxial tensile strength,
:math:`\tfrac13\sqrt{(1-2\nu)^2 f_t^2 + 4(1+\nu)^2 f_s^2}`, is therefore governed by
``f_s`` and the Poisson ratio rather than by ``f_t``: :math:`1.74\,\text{MPa}` here, for
:math:`f_t = 1\,\text{MPa}`. ``f_s`` is the uniaxial compressive strength.

.. figure:: ../../_static/solids/failure_surfaces/r2_coaxial.png
   :alt: Strength surface of r2_coaxial in the five stress spaces.

``r2_coaxial_DP``
-----------------

A one-multiplier type like ``r2_coaxial``, whose tension branch uses the terms of ``r1`` without the
rescaled deviatoric strength of ``r2_coaxial``, with a uniaxial tensile strength of
:math:`\tfrac13\sqrt{(1-2\nu)^2 f_t^2 + 3(1+\nu)^2 f_s^2}` (:math:`1.51\,\text{MPa}` here).
In compression the shear strength rises with the compressive volumetric strain through
``DP_phi``, up to ``DP_q``.

.. figure:: ../../_static/solids/failure_surfaces/r2_coaxial_DP.png
   :alt: Strength surface of r2_coaxial_DP in the five stress spaces.

``r2_voldev``
-------------

The potential of ``r2_coaxial`` with two multipliers, one volumetric and one deviatoric, and a
volumetric scale chosen such that ``f_t`` and ``f_s`` are the uniaxial tensile and
compressive strengths, which needs :math:`f_s > f_t` :cite:p:`Hageman2026CMAME`. In
compression only the deviatoric term remains, and the surface is the von Mises cylinder of
yield stress ``f_s``, with a pure-shear strength of :math:`f_s/\sqrt3`. Once the cohesion
is lost, the material carries only hydrostatic compression and flows like a fluid under any
deviatoric stress.

.. figure:: ../../_static/solids/failure_surfaces/r2_voldev.png
   :alt: Strength surface of r2_voldev in the five stress spaces.

``r2_voldev_DP``
----------------

``r2_voldev`` with, in compression, the deviatoric strength :math:`\min(f_s + p\tan\phi_{DP},
q_{DP})` raised with the pressure :math:`p` of the elastic strain, which raises the uniaxial
compressive strength from :math:`2.00` to :math:`2.48\,\text{MPa}` here; the tension branch
and with it the tensile strength ``f_t`` are those of ``r2_voldev``. As the strength depends on
the strain, the plotted surface is the onset of cohesive strain found with a small probe;
along the purely deviatoric direction it is the exact initial Drucker-Prager envelope.

.. figure:: ../../_static/solids/failure_surfaces/r2_voldev_DP.png
   :alt: Strength surface of r2_voldev_DP in the five stress spaces.

``r2_opening``
--------------

The potential of ``r2_voldev`` with the cohesive strain restricted to opening along the
principal directions :cite:p:`Hageman2026CMAME`. Only tensile principal stresses are
limited: there is no compressive failure, and fully damaged material is a no-tension
material that still transfers compression, which suits problems in which damaged material
is loaded in compression. ``f_t`` is the uniaxial tensile strength only for
:math:`f_t \leq \sqrt{2/3}\,f_s`, which the models require: beyond this bound uniaxial
tension can no longer open the lateral directions along with the loaded one, and opening
the loaded direction alone needs a much higher stress, about :math:`2.5\,f_t` for
:math:`f_s = 1.01\,f_t`. Within the bound, ``f_s`` only shapes the tensile part of the
surface, for example the pure-shear strength. As the opening directions are the three
principal directions, this type has no true 2-D form.

The restriction to opening also holds for a crack band that has formed. A slip between the
faces of a band is not an opening strain, so a fully damaged band is stress-free only while
its opening dominates its slip; for slip without opening it keeps 71 % of its shear
stiffness (:math:`\nu = 0.3`), with a compression normal to the band. When a formed crack
is loaded in mixed mode, as in the torsion of a bar, the stress that remains damages the
material next to the band, and the band widens as the crack grows. ``r2_opening`` therefore
suits cracks that open; for cracks whose faces also slide, ``r2_crack_frame`` below
describes the cohesive strain in the frame of the crack.

.. figure:: ../../_static/solids/failure_surfaces/r2_opening.png
   :alt: Strength surface of r2_opening in plane stress, plane strain, invariant space and 3-D principal stress space.

``r2_crack_frame``
------------------

The cohesive strain of a point that has cracked is described in the frame of its crack: an
opening normal to the crack, a slip on its plane and, while the crack is open, a strain in
its plane. This type differs from all others in that the response of a point depends on a
direction, the crack normal, which is taken from the phase field; the others are isotropic
functions of the strain and the damage. Intact material responds as with ``r2_opening``.

**Why opening and slip are not enough.** A crack with unit normal :math:`\mathbf{n}`,
opening :math:`w` and slip :math:`\mathbf{g}` (:math:`\mathbf{g}\perp\mathbf{n}`), smeared
over a band of width :math:`h`, is the strain
:math:`(w\,\mathbf{n}\otimes\mathbf{n} + \mathrm{sym}(\mathbf{n}\otimes\mathbf{g}))/h`. A
cohesive strain with these two parts releases every stress of an open crack, but only in
a band that is aligned with the crack. Across a row of elements the displacement changes
by the jump :math:`\mathbf{a}` of the crack in the direction :math:`\mathbf{m}` across the
row, which gives the strain :math:`\mathrm{sym}(\mathbf{a}\otimes\mathbf{m})/h`. The
direction :math:`\mathbf{m}` is set by the mesh. Where it differs from :math:`\mathbf{n}`,
the strain has the component :math:`(\mathbf{a}\cdot\mathbf{t})(\mathbf{m}\cdot\mathbf{t})/h`
along a direction :math:`\mathbf{t}` in the crack plane: the slip part of the jump times
the tangent of the misalignment, which no opening or slip of the crack can take. The
material then answers this component elastically, with a stress along the crack that
grows in proportion to the jump, however far the crack has opened. This is the stress
locking of smeared-crack models :cite:p:`Jirasek1998`. In a phase-field model it has a
second effect: the stress loads the partly damaged material at the sides of the band, the
cohesive strain that forms there drives the phase field, and the band widens for as long
as the crack keeps opening. In the torsion of a slotted cylinder
(:doc:`../../examples/fracture/torsion_cylinder`), where the crack is a helical surface
that no mesh follows, a cohesive strain of opening and slip alone lets the zone of
cohesive strain grow from one to more than two element rows behind the crack front.

**The cohesive strain.** With :math:`\mathbf{n}` the crack normal,

.. math::

    \boldsymbol\eta = a\,\mathbf{n}\otimes\mathbf{n} + \mathrm{sym}(\mathbf{n}\otimes\mathbf{g}) + \mathbf{M},
    \qquad a \geq 0, \qquad |M_i| \leq k\,a,

with the opening :math:`a`, the slip :math:`\mathbf{g}\perp\mathbf{n}` and the strain
:math:`\mathbf{M}` in the crack plane (:math:`\mathbf{M}\mathbf{n} = \mathbf{0}`,
principal values :math:`M_i`), and the potential

.. math::

    F = d_e\sqrt{f_t^2 a^2 + f_s^2\|\mathbf{g}\|^2 + f_t^2\|\mathbf{M}_+\|^2 + f_c^2\|\mathbf{M}_-\|^2},

in which :math:`\mathbf{M}_+` and :math:`\mathbf{M}_-` are the tensile and the compressive
part of :math:`\mathbf{M}`. The three parts take the three components of the strain of a
misaligned band, and each is limited to what a crack does:

* The opening is not negative: a crack does not interpenetrate, and a closed crack carries
  the compression normal to it as intact material does.
* The slip lies in the crack plane, and the shear traction on that plane is at most
  :math:`d_e f_s`. A slip in every direction (a deviatoric cohesive strain) would release
  the shear across the band as well, but with it every other shear stress of damaged
  material. Next to a crack that grew normal to the largest principal stress, the material
  is partly damaged and loaded by the stresses parallel to the crack, which the crack does
  not release; in torsion these are compressive and as large as the stress that opened the
  crack. With an isotropic slip this material yields, the slip adds to the crack driving
  force, and the damage spreads sideways. No isotropic criterion can separate the two
  cases, as the shear traction on the crack plane and the shear of a compression parallel
  to it are the same stress invariant.
* The strain in the crack plane is bounded by the opening, with :math:`k` = ``k_release``
  (default 1, or less for a Poisson ratio above 1/3, see below). The component of the
  band strain that it has to take is a fraction of the jump, so a bound in proportion to
  the opening is enough for an open crack, which is then free of stress. A closed crack
  (:math:`a = 0`) releases nothing in its plane. Without
  the bound, a closed, fully damaged band keeps its stiffness in one direction only, the
  normal one, and folds: in the test below, such a band collapsed while it was compressed
  and sheared.

For fully damaged material these limits combine to the set of stresses that a crack
carries,

.. math::

    \sigma_{nn} + k\,(|S_1| + |S_2|) \leq 0
    \qquad\text{without shear traction on the crack plane,}

with :math:`\sigma_{nn}` the stress normal to the crack and :math:`S_i` the principal
stresses in its plane: an open crack carries no stress, and a closed crack carries the
stresses in its plane up to its contact pressure over :math:`k`. The bound on :math:`k`
that follows is the price of the release: under a compressive strain normal to the crack
alone, the stresses in the plane are :math:`\nu/(1-\nu)` times the normal one, so a closed
crack has the normal stiffness of intact material only for :math:`k \leq (1-\nu)/(2\nu)`.
This is 1.17 for :math:`\nu = 0.3` and reaches 1 at :math:`\nu = 1/3`, so the default of
``k_release`` is :math:`\min(1, (1-\nu)/(2\nu))`; a larger value softens a closed crack in
compression. The strength ``f_c`` (default
:math:`10 f_t`) limits the release of a compression along a partly damaged crack. It is
left out of the crack driving force, which is the part of :math:`F/d_e` from the opening,
the slip and :math:`\mathbf{M}_+`: the release of a compressive strain in the crack plane
dissipates energy without growing the damage. A residual stiffness
:math:`\kappa_s\,\mathbb{C}` (``kappa_s``, default :math:`10^{-7}`) acts on the total
strain of every point, since fully damaged material with an open crack has no other.

**The crack normal.** The frame has to be that of the crack and not that of the strain,
as the strain of a misaligned element is the quantity that is wrong. The phase field
describes the crack as a band whose shape does not depend on the element directions, and
its derivatives give the normal:

.. math::

    \mathbf{T} = \ell^2\,\mathbf{q}\otimes\mathbf{q} + \ell^4\,\mathbf{H}\mathbf{H},
    \qquad \mathbf{H} = \mathrm{sym}(\nabla\mathbf{q}),

with :math:`\mathbf{q}` the gradient field of a higher-order phase field
(``PF_formulation`` ``"HO-AT1"`` or ``"HO-AT2"`` of :doc:`phase_field`), which makes the
second gradient available with :math:`C^0` elements. On the flanks of the band the
gradient is normal to the crack; on its centre line the gradient vanishes and the second
gradient has its one large principal value across the band. For the profile of
``HO-AT2``, :math:`(1 + 2|x|/\ell)\,e^{-2|x|/\ell}`, the component of :math:`\mathbf{T}`
across the band is 16 on the centre line and at least 0.25 where the phase field exceeds 0.2.
The normal of a point is the principal direction of the largest principal value of
:math:`\mathbf{T}`, where that value exceeds :math:`10^{-3}` (a phase field of about 0.01
for this profile) and twice the next one (one band direction, as opposed to the end of a
crack or a junction). Elsewhere it is the principal direction
of the largest principal cohesive strain that the point has reached, which is stored as
the tensor :math:`\mathbf{n}\otimes\mathbf{n}`; this tensor has no sign and is interpolated
to the new integration points when the mesh is refined. The normal is evaluated from the
current phase field in every update, so it follows the band as it forms; in a staggered
solution it is fixed during the iterations of the displacement.

A point has a crack once it has opened. Until then it has no frame: intact material, and
the partly damaged material next to a crack that has not opened itself, respond as with
``r2_opening`` and the potential :math:`d_e f_t\|\boldsymbol\eta\|`. The strength surface
of intact material (figure below) is therefore the rounded Rankine limit on the tensile
principal stresses alone, with no failure in compression, a pure-shear strength of ``f_t``
and a strength of :math:`f_t/\sqrt2` in equibiaxial tension; ``f_s`` and ``f_c`` do not
appear in it.

**Relation to other models and limits.** A crack direction in the state of a point is the
approach of the fixed and rotating smeared-crack models :cite:p:`Jirasek1998` and, within
phase-field fracture, of the directional decompositions of :cite:t:`Steinke2019`, which
split the stress with respect to the crack orientation. It is a departure from the
cohesive phase-field formulation of :cite:t:`Vicentini2026`, in which the cohesive strain
follows from an isotropic potential and the state of a point is a function of its strain
and damage. The following should be kept in mind:

* a crack exists only after an opening, so a shear failure of material that never opened
  (a mode-II crack starting in intact material under compression) is not described;
* each point has one crack, so that two cracks crossing at a point share one normal;
* the slip is frictionless: the shear limit does not depend on the normal stress. The slip
  is part of the crack driving force, so the sliding of a closed crack that is not yet
  fully damaged damages it further, and under compression also the partly damaged material
  at its sides (see the check below);
* a closed crack carries stresses in its plane only up to its contact pressure over
  ``k_release`` (see above);
* the normal needs the gradient field of a higher-order phase field. The type is not
  available for the true 2-D form, with creep, in the C++ kernel model and in the ice
  model.

**Check on a notched plate.** The figure below compares the type with ``r2_opening`` on the
single-edge-notched plate of :doc:`../../examples/fracture/cohesive_phasefield` (plane
strain, 1 m by 1 m, notch over half the width, bottom fixed, ``HO-AT2``,
:math:`f_s = 1.25 f_t`) in four stages: the top is pulled by 1 mm, which takes the crack
across the plate, moved back to close the crack, sheared by 0.5 mm with the crack closed,
and finally pressed down by 0.5 mm. The two types agree while the crack opens and when it
is compressed: the crack forms at the same force (34.4 MN/m), and the stiffness of the
plate with the closed crack in compression differs by 1.5 %. They differ in the shear
stage. With ``r2_opening`` the closed band carries a shear force of 19.6 MN/m at the end
of the stage, at a stiffness of 37.5 GN/m\ :sup:`2` (the shear modulus is 77 GPa),
through compressive struts across the band. With ``r2_crack_frame`` the force levels off
at 1.5 MN/m after 0.05 mm of sliding, a mean traction of 3 MPa on the crack, and reaches
2.0 MN/m at a stiffness of 0.37 GN/m\ :sup:`2`, a hundred times lower: the band slides
once its shear traction reaches :math:`d_e f_s`, which is 2.3 MPa for the phase field of
0.89 that the centre line of the band has after the tension stage (a crack density of the
AT2 type reaches one only for an unbounded driving force).

The check also shows what the frictionless slip costs. The crack measure, which with
``r2_opening`` grows by 1.5 % after the tension stage, grows by 1.7 % while the closed
crack slides and by 6.4 % in total when it has been compressed as well. The slip of the
band adds to its driving force, so its phase field rises further, to 0.91 on the centre
line. During the compression the shear force that the crack transmits rises with the
normal force, from 2.0 to 4.1 MN/m, and the zone of cohesive strain above
:math:`10^{-2}` widens from 4.4 to 6.7 mm (the elements measure 5 mm), which takes the
band with a phase field above 0.5 from 15.5 to 16.1 mm. This is consistent with the
shear limit :math:`d_e f_s` of the partly damaged material at the sides of the band,
which does not rise with the pressure on it: in the same test on a mesh of twice the
element size, the cohesive strain that appears there is a slip, without opening. A shear
limit that grows with the contact pressure (friction) is not part of this type. In the
shear case of that example, where the crack grows by
opening at an angle to the mesh, the two types give the same crack path (within two
elements), with a force that is 3 to 4 % lower for ``r2_crack_frame`` once the crack
grows.

.. figure:: ../../_static/solids/failure_surfaces/crack_frame_staged_test.png
   :alt: Normal force, shear force and growth of the crack measure of a notched plate that is cracked in tension, closed, sheared and compressed, for r2_opening and r2_crack_frame.

   Notched plate cracked in tension, closed, sheared and compressed: normal force (top
   left) and shear force (top right) on the top against time, the shear force against the
   shear displacement during the shear stage (bottom left), and the growth of the crack
   measure after the tension stage (bottom right).

.. figure:: ../../_static/solids/failure_surfaces/r2_crack_frame.png
   :alt: Strength surface of r2_crack_frame for intact material in plane stress, plane strain, invariant space and 3-D principal stress space.

References
----------

.. bibliography::
   :filter: docname in docnames
