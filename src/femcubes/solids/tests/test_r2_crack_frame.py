"""Tests of the failure type "r2_crack_frame": cohesive strain in the frame of a crack (opening, slip on
the crack plane and, while the crack is open, a strain in the crack plane)."""

import math

import numpy as np
import pytest

from femcubes.solids._principal_cve import (CRACK_HISTORY_SLOTS, PrincipalCVEUpdate, crack_frame_indicator,
                                            crack_frame_release,
                                            crack_frame_state, crack_frame_strengths, crack_normals,
                                            orientation_normals)

E, NU = 3.0e9, 0.3
MU = E / (2.0 * (1.0 + NU))
LAME = E * NU / ((1.0 + NU) * (1.0 - 2.0 * NU))
F_T, F_S, F_C = 10.0e6, 30.0e6, 100.0e6
KAPPA, KAPPA_S = 1.0e-6, 1.0e-7
SQRT2 = math.sqrt(2.0)
SHEAR_PAIRS = ((1, 2), (0, 2), (0, 1))


def _update(**kwargs):
    settings = dict(lame=LAME, shear=MU, f_t=F_T, f_s=F_S, kappa=KAPPA, failure_type="r2_crack_frame", f_c=F_C,
                    k_release=1.0, kappa_s=KAPPA_S)
    settings.update(kwargs)
    return PrincipalCVEUpdate(**settings)


def _mandel(tensors):
    return np.column_stack([tensors[:, 0, 0], tensors[:, 1, 1], tensors[:, 2, 2],
                            *(SQRT2 * tensors[:, a, b] for a, b in SHEAR_PAIRS)])


def _tensors(mandel):
    T = np.empty((mandel.shape[0], 3, 3))
    for a in range(3):
        T[:, a, a] = mandel[:, a]
    for comp, (a, b) in zip((3, 4, 5), SHEAR_PAIRS):
        T[:, a, b] = T[:, b, a] = mandel[:, comp] / SQRT2
    return T


def _plane(normal):
    """Mandel vectors of n n^T for the (not normalised) normals (m, 3)."""
    normal = np.atleast_2d(np.asarray(normal, dtype=float))
    normal = normal / np.linalg.norm(normal, axis=1)[:, None]
    return _mandel(normal[:, :, None] * normal[:, None, :])


def _history(n, normal=None, opening=1.0e-3):
    """Committed history of n points: no crack, or a crack with ``normal`` and its largest opening."""
    history = np.zeros((n, CRACK_HISTORY_SLOTS))
    if normal is not None:
        history[:, 1] = opening
        history[:, 2:] = _plane(normal)
    return history


def _run(update, strain, damage, history, orientation=None):
    n = damage.size
    out = {name: np.zeros(n * width) for name, width in
           (("stress", 6), ("eta", 6), ("strain_v", 6), ("tangent", 36), ("energy", 1), ("psi", 1), ("lambda_v", 1),
            ("history", CRACK_HISTORY_SLOTS))}
    strain = strain.ravel().copy()
    update(strain, 1.0, damage.copy(), out["stress"], out["eta"], np.zeros(n * 6), out["strain_v"], np.zeros(n * 6),
           out["tangent"], out["energy"], out["psi"], out["lambda_v"], out["history"], history.ravel().copy(),
           orientation=orientation)
    out = {name: value.reshape(n, -1) for name, value in out.items()}
    out["strain"] = strain.reshape(n, 6)
    return out


def _elastic(strain):
    stress = 2.0 * MU * strain
    stress[:, :3] += LAME * strain[:, :3].sum(axis=1)[:, None]
    return stress


def _frame(tensors, normal):
    """Components of symmetric tensors (m, 3, 3) in the frames of the normals (m, 3): the normal component
    (m), the vector of the shear on the plane (m, 3) and the part in the plane (m, 3, 3)."""
    Tn = np.einsum("pij,pj->pi", tensors, normal)
    a = (Tn * normal).sum(axis=1)
    proj = np.eye(3) - normal[:, :, None] * normal[:, None, :]
    return a, Tn - a[:, None] * normal, np.einsum("pik,pkl,plj->pij", proj, tensors, proj)


def _in_plane_values(in_plane, normal):
    """The two principal values (m, 2) of tensors in the plane with ``normal`` (the third, along it, is zero)."""
    w, Q = np.linalg.eigh(in_plane)
    along = np.abs(np.einsum("pik,pi->pk", Q, normal)).argmax(axis=1)
    keep = np.array([[k for k in range(3) if k != i] for i in along])
    return np.take_along_axis(w, keep, axis=1)


def _random(seed, n, amplitude=3.0e-3):
    rng = np.random.default_rng(seed)
    strain = rng.normal(size=(n, 6)) * amplitude
    damage = rng.uniform(0.0, 1.0, n) ** 2
    normal = rng.normal(size=(n, 3))
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    return rng, strain, damage, normal


@pytest.mark.parametrize("release", [1.0, 0.3])
def test_cohesive_strain_is_admissible_and_the_tractions_stay_within_the_strengths(release):
    _, strain, damage, normal = _random(1, 4000)
    out = _run(_update(k_release=release), strain, damage, _history(4000, normal))
    d = np.clip(damage, KAPPA, 1.0)
    assert np.isfinite(out["stress"]).all() and np.isfinite(out["tangent"]).all()
    scale = np.abs(out["eta"]).max(axis=1)
    a, slip, in_plane = _frame(_tensors(out["eta"]), normal)
    largest = np.abs(_in_plane_values(in_plane, normal)).max(axis=1)
    # a crack does not interpenetrate, and the strain in its plane is bounded by its opening
    assert (a >= -1.0e-12 * scale).all()
    assert (largest <= release * a + 1.0e-10 * scale).all()
    # the traction on the crack is limited by the degraded strengths, next to the residual stiffness
    residual = KAPPA_S * np.abs(_elastic(strain)).max(axis=1)
    normal_stress, shear_traction, _ = _frame(_tensors(out["stress"]), normal)
    assert (normal_stress <= d * F_T * (1.0 + 1.0e-6) + 2.0 * residual).all()
    assert (np.linalg.norm(shear_traction, axis=1) <= d * F_S * (1.0 + 1.0e-6) + 2.0 * residual).all()
    # the random states cover elastic points, open cracks on and inside the bound, and closed cracks that slip
    active = out["psi"][:, 0] > 0.0
    opened = active & (a > 1.0e-9 * scale)
    assert (~active).any() and (active & ~opened).any()
    assert (opened & (largest > 0.999 * release * a)).any() and (opened & (largest < 0.9 * release * a)).any()


def test_solution_is_the_minimiser_over_the_admissible_cohesive_strains():
    rng, strain, damage, normal = _random(2, 300)
    d = np.clip(damage, KAPPA, 1.0)
    ones = np.ones(300)
    release = 0.7
    res = crack_frame_state(strain, d, LAME * ones, MU * ones, F_T * ones, F_S * ones, F_C * ones, normal, release)

    def energy(eta):
        a, slip, in_plane = _frame(_tensors(eta), normal)
        values = _in_plane_values(in_plane, normal)
        potential = np.sqrt((F_T * a) ** 2 + (2.0 * F_S * np.linalg.norm(slip, axis=1)) ** 2
                            + (F_T * np.maximum(values, 0.0) ** 2).sum(axis=1) * F_T
                            + (F_C * np.minimum(values, 0.0) ** 2).sum(axis=1) * F_C)
        el = strain - eta
        return 0.5 * (_elastic(el) * el).sum(axis=1) + d * potential

    def admissible(eta):
        """The strain closest in its frame components: opening not negative, in-plane values within the bound."""
        a, slip, in_plane = _frame(_tensors(eta), normal)
        a = np.maximum(a, 0.0)
        w, Q = np.linalg.eigh(in_plane)
        w = np.clip(w, -release * a[:, None], release * a[:, None])
        tensors = (a[:, None, None] * normal[:, :, None] * normal[:, None, :]
                   + normal[:, :, None] * slip[:, None, :] + slip[:, :, None] * normal[:, None, :]
                   + np.einsum("pik,pk,pjk->pij", Q, w, Q))
        return _mandel(tensors)

    best = energy(res["eta"])
    np.testing.assert_allclose(admissible(res["eta"]), res["eta"], atol=1.0e-12 * np.abs(res["eta"]).max())
    np.testing.assert_allclose(best, res["elastic_energy"] + d * res["potential"], rtol=1.0e-10)
    for scale in (1.0e-2, 1.0e-4, 1.0e-6):
        for _ in range(40):
            other = admissible(res["eta"] + scale * 3.0e-3 * rng.normal(size=(300, 6)))
            assert (energy(other) >= best * (1.0 - 1.0e-11)).all()


def test_work_of_the_stress_on_the_cohesive_strain_is_the_degraded_potential():
    _, strain, damage, normal = _random(3, 500)
    d = np.clip(damage, KAPPA, 1.0)
    ones = np.ones(500)
    res = crack_frame_state(strain, d, LAME * ones, MU * ones, F_T * ones, F_S * ones, F_C * ones, normal, 1.0)
    active = res["potential"] > 0.0
    np.testing.assert_allclose(res["stress"], _elastic(strain - res["eta"]), rtol=1.0e-9, atol=1.0e-3)
    np.testing.assert_allclose((res["stress"] * res["eta"]).sum(axis=1)[active], (d * res["potential"])[active],
                               rtol=1.0e-5)
    # compression along the crack is part of the potential, but not of the driving force of the damage
    _, _, in_plane = _frame(_tensors(res["eta"]), normal)
    compressed = active & (_in_plane_values(in_plane, normal).min(axis=1) < -1.0e-9 * np.abs(res["eta"]).max(axis=1))
    assert compressed.any() and (active & ~compressed).any()
    assert (res["drive"][compressed] < res["potential"][compressed]).all()
    np.testing.assert_allclose(res["drive"][active & ~compressed], res["potential"][active & ~compressed], rtol=1.0e-12)


@pytest.mark.parametrize("with_crack", [True, False])
def test_update_tangent_matches_finite_differences(with_crack):
    _, strain, damage, normal = _random(4, 300)
    history = _history(300, normal if with_crack else None)
    update = _update()
    tangent = _run(update, strain, damage, history)["tangent"].reshape(300, 6, 6)
    np.testing.assert_allclose(tangent, tangent.transpose(0, 2, 1), atol=1.0e-9 * MU)
    step = 1.0e-9
    numeric = np.empty((300, 6, 6))
    for k in range(6):
        shift = np.zeros(6)
        shift[k] = step
        numeric[:, :, k] = (_run(update, strain + shift, damage, history)["stress"]
                            - _run(update, strain - shift, damage, history)["stress"]) / (2.0 * step)
    error = np.abs(numeric - tangent).max(axis=(1, 2)) / MU
    assert np.median(error) < 1.0e-6
    assert (error < 1.0e-3).mean() > 0.98      # the rest sit at a kink of the stress


@pytest.mark.parametrize("slip_sign", [1.0, -1.0])
def test_open_broken_crack_is_stress_free_for_a_band_that_is_not_aligned_with_it(slip_sign):
    """The strain of a band of elements across a crack is sym(jump x band direction). Where the band
    direction differs from the crack normal (here by 25 degrees), a jump with a slip part has a component in
    the crack plane, of either sign; an open, fully damaged crack releases it."""
    amount = 2.0e-2
    jump = np.array([1.0, 0.6 * slip_sign, 0.0])
    band = np.array([math.cos(math.radians(25.0)), math.sin(math.radians(25.0)), 0.0])
    tensor = 0.5 * amount * (np.outer(jump, band) + np.outer(band, jump))
    strain = _mandel(tensor[None])
    assert tensor[1, 1] * slip_sign > 1.0e-3            # strain in the crack plane (normal x)
    out = _run(_update(), strain, np.zeros(1), _history(1, [[1.0, 0.0, 0.0]]))
    elastic = np.abs(_elastic(strain)).max()
    assert np.abs(out["stress"]).max() < KAPPA * (F_T + F_S + F_C) + 10.0 * KAPPA_S * elastic
    assert np.abs(out["stress"]).max() < 1.0e-5 * elastic
    np.testing.assert_allclose(out["eta"], strain, atol=1.0e-5 * amount)


def test_closed_broken_crack_slides_and_carries_compression_normal_to_it():
    """Crack normal x, almost broken: under shear on the crack plane it slides at the degraded shear
    strength, and compression normal to it is carried as by intact material."""
    amount = 2.0e-3
    strain = np.zeros((2, 6))
    strain[0, 5] = SQRT2 * amount
    strain[1, 0] = -amount
    damage = np.full(2, 0.01)
    normal = np.array([[1.0, 0.0, 0.0]] * 2)
    out = _run(_update(), strain, damage, _history(2, normal))
    elastic = _elastic(strain)
    _, shear_traction, _ = _frame(_tensors(out["stress"]), normal)
    np.testing.assert_allclose(np.linalg.norm(shear_traction[0]), 0.01 * F_S, rtol=1.0e-4)
    assert np.abs(out["stress"][0]).max() < 1.0e-2 * np.abs(elastic[0]).max() + 2.0 * 0.01 * F_S
    np.testing.assert_allclose(out["stress"][1], (1.0 + KAPPA_S) * elastic[1], rtol=1.0e-12)
    assert out["psi"][1, 0] == 0.0 and out["psi"][0, 0] > 0.0


@pytest.mark.parametrize("release", [1.0, 0.3])
def test_broken_crack_carries_stress_in_its_plane_up_to_its_contact_pressure_over_the_release(release):
    """A fully damaged crack carries the stresses with sigma_nn + k (|S_1| + |S_2|) <= 0, S_i being the
    principal stresses in its plane: none while it is open, and in a closed crack those within the contact
    pressure over k."""
    _, strain, _, normal = _random(8, 2000)
    out = _run(_update(k_release=release), strain, np.zeros(2000), _history(2000, normal))
    normal_stress, shear_traction, in_plane = _frame(_tensors(out["stress"]), normal)
    small = 1.0e-5 * np.abs(_elastic(strain)).max(axis=1) + 3.0 * KAPPA * F_C     # residual strengths and stiffness
    assert (np.linalg.norm(shear_traction, axis=1) < small).all()
    assert (normal_stress + release * np.abs(_in_plane_values(in_plane, normal)).sum(axis=1) < small).all()
    assert (normal_stress < -1.0e6).any()               # closed cracks that carry compression
    # compression along the crack (normal x): beyond the limit for k = 1, which equalises the two stresses,
    # and on it for k = 0.3 with this Poisson ratio
    strain = np.zeros((1, 6))
    strain[0, 1] = -2.0e-3
    out = _run(_update(k_release=release), strain, np.zeros(1), _history(1, [[1.0, 0.0, 0.0]]))
    elastic = _elastic(strain)
    if release == 1.0:
        np.testing.assert_allclose(out["stress"][0, 0], out["stress"][0, 1], rtol=1.0e-3)
        assert out["stress"][0, 1] > 0.6 * elastic[0, 1]
    else:
        np.testing.assert_allclose(out["stress"], elastic, rtol=1.0e-5)


def test_without_a_crack_shear_only_opens():
    """Damaged material that has not opened before has no crack frame: under shear it opens normal to
    the tensile principal direction and keeps the compressive principal stress."""
    amount = 2.0e-3
    strain = np.zeros((1, 6))
    strain[0, 5] = SQRT2 * amount
    out = _run(_update(), strain, np.array([0.01]), _history(1))
    principal = np.linalg.eigvalsh(_tensors(out["stress"]))[0]
    assert principal[0] < -0.5 * 2.0 * MU * amount     # compression along the other diagonal is carried
    np.testing.assert_allclose(np.linalg.norm(np.maximum(principal, 0.0)), 0.01 * F_T, rtol=1.0e-4)
    # the direction recorded is the tensile diagonal (1, 1, 0)
    normal, has = crack_normals(out["history"][:, 2:])
    assert has.all()
    np.testing.assert_allclose(np.abs(normal[0]), [math.sqrt(0.5), math.sqrt(0.5), 0.0], atol=1.0e-12)
    assert out["history"][0, 1] > 0.0


def test_stored_direction_is_that_of_the_largest_opening_reached():
    update = _update()
    strain = np.zeros((1, 6))
    strain[0, 0] = 5.0e-3                              # uniaxial strain along x: opens along x
    first = _run(update, strain, np.array([0.5]), _history(1))
    normal, has = crack_normals(first["history"][:, 2:])
    assert has.all() and abs(normal[0, 0]) > 1.0 - 1.0e-12
    # a larger opening afterwards is stored; a smaller one and a closed crack keep the committed state
    larger = _run(update, 2.0 * strain, np.array([0.5]), first["history"])
    assert larger["history"][0, 1] > first["history"][0, 1]
    np.testing.assert_allclose(larger["history"][:, 2:], first["history"][:, 2:], atol=1.0e-12)
    for factor in (0.5, -1.0):
        kept = _run(update, factor * strain, np.array([0.5]), first["history"])
        np.testing.assert_array_equal(kept["history"][:, 1:], first["history"][:, 1:])


def test_crack_normals_have_no_sign_and_need_most_of_a_direction():
    normal = np.array([[0.6, 0.8, 0.0]])
    plane = _plane(normal)
    for weights in ((1.0, 0.0), (0.5, 0.5)):
        # n and -n give the same tensor, so their mean (transfer to a refined mesh) keeps the normal
        mixed = weights[0] * plane + weights[1] * _plane(-normal)
        found, has = crack_normals(mixed)
        assert has.all()
        np.testing.assert_allclose(np.abs(found), np.abs(normal), atol=1.0e-12)
    assert not crack_normals(0.4 * plane)[1].any()     # mostly points without a crack
    assert crack_normals(0.6 * plane)[1].all()


def test_orientation_normals_need_a_dominant_direction():
    q = np.array([0.6, 0.8, 0.0])
    other = np.array([-0.8, 0.6, 0.0])
    tensors = np.array([np.outer(q, q),                                      # the flank of a crack band
                        1.0e-4 * np.outer(q, q),                             # away from the crack
                        np.outer(q, q) + 0.6 * np.outer(other, other),       # two directions of similar size
                        np.outer(q, q) + 0.4 * np.outer(other, other)])
    normal, defined = orientation_normals(_mandel(tensors))
    np.testing.assert_array_equal(defined, [True, False, False, True])
    np.testing.assert_allclose(np.abs(normal[[0, 3]]), np.abs([q, q]), atol=1.0e-12)


def test_update_takes_the_normal_from_the_orientation_where_it_defines_one():
    """Two points with a crack stored normal to x, pulled along x. The orientation of the first point gives
    a crack normal to y, that of the second none."""
    strain = np.zeros((2, 6))
    strain[:, 0] = 5.0e-3
    damage = np.full(2, 0.01)
    update = _update()
    orientation = np.zeros((2, 6))
    orientation[0] = _plane([[0.0, 1.0, 0.0]])[0]
    out = _run(update, strain, damage, _history(2, [[1.0, 0.0, 0.0]] * 2), orientation=orientation)
    along_x = _run(update, strain, damage, _history(2, [[1.0, 0.0, 0.0]] * 2))
    along_y = _run(update, strain, damage, _history(2, [[0.0, 1.0, 0.0]] * 2))
    np.testing.assert_array_equal(out["stress"][1], along_x["stress"][1])
    np.testing.assert_array_equal(out["stress"][0], along_y["stress"][0])
    # the crack normal to x is stress-free up to its strength; a crack normal to y carries the stress along x
    assert out["stress"][1, 0] < 0.02 * F_T < 0.1 * out["stress"][0, 0]


def test_residual_stiffness_acts_on_the_total_strain():
    _, strain, damage, normal = _random(5, 200)
    history = _history(200, normal)
    low, high = (_run(_update(kappa_s=value), strain, damage, history) for value in (1.0e-7, 1.0e-3))
    elastic = _elastic(strain)
    difference = 1.0e-3 - 1.0e-7
    np.testing.assert_allclose(high["stress"] - low["stress"], difference * elastic, rtol=1.0e-9,
                               atol=1.0e-12 * np.abs(elastic).max())
    np.testing.assert_allclose(high["energy"] - low["energy"], difference * 0.5 * (elastic * strain).sum(axis=1)[:, None],
                               rtol=1.0e-9, atol=1.0e-12 * np.abs(low["energy"]).max())
    np.testing.assert_array_equal(high["eta"], low["eta"])
    np.testing.assert_array_equal(high["psi"], low["psi"])
    np.testing.assert_array_equal(high["psi"], high["history"][:, :1])


def test_plane_stress_keeps_the_constraints_and_the_stored_direction():
    _, strain, damage, normal = _random(6, 500)
    strain[:, [2, 3, 4]] = 0.0
    normal[:, 2] = 0.0
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    history = _history(500, normal)
    out = _run(_update(plane_stress=True), strain, damage, history)
    d = np.clip(damage, KAPPA, 1.0)
    assert np.isfinite(out["stress"]).all()
    assert np.abs(out["stress"][:, 2]).max() < 1.0e-6 * F_T
    normal_stress, shear_traction, _ = _frame(_tensors(out["stress"]), normal)
    assert (normal_stress <= d * F_T * (1.0 + 1.0e-6) + 1.0e-6 * F_T).all()
    assert (np.linalg.norm(shear_traction, axis=1) <= d * F_S * (1.0 + 1.0e-6) + 1.0e-6 * F_T).all()
    np.testing.assert_allclose(out["tangent"].reshape(500, 6, 6)[:, 2], 0.0)
    # the largest opening only grows
    assert (out["history"][:, 1] >= history[:, 1]).all()


def test_strength_indicator_of_intact_material_is_the_norm_of_the_tensile_principal_stresses():
    stress = np.array([[F_T, 0.0, 0.0], [F_T, -5.0 * F_T, 0.0], [F_T / SQRT2, F_T / SQRT2, 0.0],
                       [-F_T, -F_T, -F_T], [2.0 * F_T, 0.0, 0.0]])
    np.testing.assert_allclose(crack_frame_indicator(stress, F_T), [0.0, 0.0, 0.0, -1.0, 1.0], atol=1.0e-12)
    # the update starts to open at this surface: uniaxial stress just below and just above f_t
    strain = np.zeros((2, 6))
    strain[:, 0] = np.array([0.999, 1.001]) * F_T / E
    strain[:, 1] = strain[:, 2] = -NU * strain[:, 0]
    out = _run(_update(), strain, np.ones(2), _history(2))
    assert out["psi"][0, 0] == 0.0 and out["psi"][1, 0] > 0.0


@pytest.mark.parametrize("nu, expected", [(-0.1, 1.0), (0.0, 1.0), (0.2, 1.0), (1.0 / 3.0, 1.0), (0.4, 0.75), (0.45, 0.55 / 0.9)])
def test_default_release_keeps_the_normal_stiffness_of_a_closed_crack(nu, expected):
    shear = 1.0e9
    lame = 2.0 * shear * nu / (1.0 - 2.0 * nu)
    release = crack_frame_release(lame, shear)
    assert release == pytest.approx(expected)
    # uniaxial compressive strain normal to a fully damaged crack: elastic for the default, softer above it
    strain = np.array([[-1.0e-4, 0.0, 0.0, 0.0, 0.0, 0.0]])
    history = _history(1, [[1.0, 0.0, 0.0]])
    elastic = (lame + 2.0 * shear) * strain[0, 0]
    out = _run(_update(lame=lame, shear=shear, k_release=release), strain, np.zeros(1), history)
    assert out["stress"][0, 0] == pytest.approx(elastic, rel=1.0e-5)
    if nu > 0.35:
        out = _run(_update(lame=lame, shear=shear, k_release=1.0), strain, np.zeros(1), history)
        assert abs(out["stress"][0, 0]) < 0.95 * abs(elastic)


def test_invalid_input_is_rejected():
    with pytest.raises(ValueError, match="f_t > 0, f_s > 0 and f_c > 0"):
        crack_frame_strengths(F_T, 0.0, F_C)
    with pytest.raises(ValueError, match="f_t > 0, f_s > 0 and f_c > 0"):
        _update(f_t=-1.0)
    with pytest.raises(ValueError, match="f_t > 0, f_s > 0 and f_c > 0"):
        _update(f_c=0.0)
    with pytest.raises(ValueError, match="needs f_c, k_release and kappa_s"):
        _update(k_release=None)
    with pytest.raises(ValueError, match="k_release > 0"):
        _update(k_release=0.0)
    with pytest.raises(ValueError, match="0 < kappa_s <= 1"):
        _update(kappa_s=0.0)
    with pytest.raises(NotImplementedError, match="creep"):
        _update(viscosity=1.0e12)
    with pytest.raises(NotImplementedError, match="true_2d"):
        _update(true_2d=True)
    with pytest.raises(ValueError, match="principal-space update"):
        _update(failure_type="r1")
    opening = PrincipalCVEUpdate(lame=LAME, shear=MU, f_t=F_T, f_s=F_S, kappa=KAPPA)
    with pytest.raises(ValueError, match="takes no orientation"):
        _run(opening, np.zeros((1, 6)), np.ones(1), np.zeros((1, 2)), orientation=np.zeros((1, 6)))


@pytest.mark.parametrize("amplitude", [1.0e-2, 1.0])
def test_local_solve_converges_at_almost_broken_points_with_large_strains(amplitude):
    rng = np.random.default_rng(0)
    n = 5000
    strain = rng.normal(size=(n, 6)) * amplitude * rng.uniform(0.01, 1.0, (n, 1))
    damage = 10.0 ** rng.uniform(-6.0, -4.0, n)
    normal = rng.normal(size=(n, 3))
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    ones = np.ones(n)
    res = crack_frame_state(strain, damage, LAME * ones, MU * ones, F_T * ones, F_S * ones, F_C * ones, normal, 1.0)
    assert all(np.isfinite(value).all() for value in res.values())
    _, shear_traction, _ = _frame(_tensors(res["stress"]), normal)
    assert (np.linalg.norm(shear_traction, axis=1) <= damage * F_S * (1.0 + 1.0e-6) + 1.0e-9 * MU * amplitude).all()


def _rotations(rng, n):
    Q, R = np.linalg.qr(rng.normal(size=(n, 3, 3)))
    return Q * np.sign(np.einsum("pii->pi", R))[:, None, :]


def _mandel_rotations(R):
    """Mandel matrices (m, 6, 6) of the rotations R (m, 3, 3): mandel(R T R^T) = Q mandel(T)."""
    Q = np.empty((R.shape[0], 6, 6))
    for k in range(6):
        unit = np.zeros((R.shape[0], 6))
        unit[:, k] = 1.0
        Q[:, :, k] = _mandel(R @ _tensors(unit) @ np.swapaxes(R, 1, 2))
    return Q


def _degenerate_states(rng, n, kind):
    """Strains (n, 6) at which the frame of the crack with the normals (n, 3) is not unique."""
    normal = rng.normal(size=(n, 3))
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    nn = normal[:, :, None] * normal[:, None, :]
    in_plane = np.eye(3) - nn
    scale = 3.0e-3 * 10.0 ** rng.uniform(-1.0, 1.0, size=(n, 1, 1))
    slip = rng.normal(size=(n, 3))
    slip -= (slip * normal).sum(axis=1)[:, None] * normal
    slip = normal[:, :, None] * slip[:, None, :] + slip[:, :, None] * normal[:, None, :]
    X = rng.normal(size=(n, 3, 3))
    X = in_plane @ (X + np.swapaxes(X, 1, 2)) @ in_plane
    opening = rng.uniform(-0.5, 1.0, size=(n, 1, 1))
    T = {"along the normal": nn,
         "no shear on the plane": opening * nn + 0.5 * X / np.abs(X).max(axis=(1, 2))[:, None, None],
         "isotropic in the plane": opening * nn + rng.uniform(-1.0, 1.0, size=(n, 1, 1)) * in_plane,
         "isotropic in the plane, with slip": opening * nn + 0.5 * in_plane + 0.2 * slip}[kind]
    return _mandel(scale * T), normal


@pytest.mark.parametrize("release", [1.0, 0.5])
@pytest.mark.parametrize("kind", ["along the normal", "no shear on the plane", "isotropic in the plane",
                                  "isotropic in the plane, with slip"])
def test_states_with_a_frame_that_is_not_unique_give_rotation_and_sign_invariant_stresses(kind, release):
    """The eigensolvers return some in-plane directions and some sign of the normal; the stress, the cohesive
    strain and the energies may not depend on them."""
    rng = np.random.default_rng(51)
    n = 400
    strain, normal = _degenerate_states(rng, n, kind)
    damage = 10.0 ** rng.uniform(-6.0, 0.0, n)
    R = _rotations(rng, n)
    Q = _mandel_rotations(R)
    update = _update(k_release=release)
    a = _run(update, strain, damage, _history(n, normal))
    b = _run(update, np.einsum("pij,pj->pi", Q, strain), damage, _history(n, np.einsum("pij,pj->pi", R, normal)))
    assert np.count_nonzero(a["psi"][:, 0] > 0.0) > 100
    for name in ("stress", "eta"):
        expected = np.einsum("pij,pj->pi", Q, a[name])
        assert np.abs(b[name] - expected).max() <= 1e-9 * np.abs(a[name]).max(), name
    for name in ("energy", "psi"):
        np.testing.assert_allclose(b[name], a[name], rtol=1e-9, atol=1e-12 * np.abs(a[name]).max())
    np.testing.assert_allclose(b["history"][:, :2], a["history"][:, :2], rtol=1e-9, atol=1e-15)
    # the stored direction where the largest opening is unique
    w = np.linalg.eigvalsh(_tensors(a["eta"]))
    unique = (w[:, 2] - w[:, 1] > 1e-6 * np.abs(w).max(axis=1)) & (a["psi"][:, 0] > 0.0)
    expected = np.einsum("pij,pj->pi", Q, a["history"][:, 2:])
    assert np.abs(b["history"][unique, 2:] - expected[unique]).max() <= 1e-9
    # n and -n: the same state
    ones = np.ones(n)
    args = (np.clip(damage, KAPPA, 1.0), LAME * ones, MU * ones, F_T * ones, F_S * ones, F_C * ones)
    plus = crack_frame_state(strain, *args, normal, release)
    minus = crack_frame_state(strain, *args, -normal, release)
    for name in ("stress", "eta", "tangent", "potential", "drive", "elastic_energy", "opening"):
        np.testing.assert_allclose(minus[name], plus[name], rtol=1e-12, atol=1e-12 * np.abs(plus[name]).max())
    tangent = np.einsum("pik,pkl,pjl->pij", Q, a["tangent"].reshape(n, 6, 6), Q)
    assert np.abs(b["tangent"].reshape(n, 6, 6) - tangent).max() <= 1e-9 * (LAME + 2.0 * MU)


def test_tangent_for_a_strain_along_the_crack_normal_is_rotation_invariant():
    """Regression: the rotation term of the in-plane principal directions of M, (S_1 - S_2) / (M_1 - M_2), was a
    ratio of round-off for equal in-plane strains (M_1 - M_2 then comes from the round-off of the trial strain)."""
    rng = np.random.default_rng(52)
    n = 400
    strain, normal = _degenerate_states(rng, n, "along the normal")
    damage = 10.0 ** rng.uniform(-6.0, 0.0, n)
    R = _rotations(rng, n)
    Q = _mandel_rotations(R)
    update = _update()
    a = _run(update, strain, damage, _history(n, normal))
    b = _run(update, np.einsum("pij,pj->pi", Q, strain), damage, _history(n, np.einsum("pij,pj->pi", R, normal)))
    tangent = np.einsum("pik,pkl,pjl->pij", Q, a["tangent"].reshape(n, 6, 6), Q)
    assert np.abs(b["tangent"].reshape(n, 6, 6) - tangent).max() <= 1e-9 * (LAME + 2.0 * MU)


# states (lame, shear, f_t, f_c, k_release, strain, damage, normal) at which the update chose between the elastic
# and the opened stress by round-off
DECISION_STATES = [
    (1059588366.185116, 1578776898.0629575, 9432660.727597987, 7218995.5093163615, 2.0,
     [-0.0006714322669853696, -0.001184232864987009, -0.0002287474403129573, -0.0007360573844480583,
      0.0005542353514824357, 0.0012610568243951632], 0.0014925070294886265,
     [-0.5675567094978174, 0.7537489371645558, 0.331273182173433]),
    (1364151891.570523, 665861617.4731759, 13459022.407687638, 149871782.02514026, 1.0,
     [-0.0016628219648060513, -0.061755885397089476, -0.00476903864489144, -0.024269989864365692,
      -0.003982477171242636, -0.014331018295594045], 0.0002868830563057103,
     [-0.15615996713518476, -0.9516691889555857, -0.26446137611559806]),
    (9310344827.58621, 1034482758.6206896, 10.0e6, 100.0e6, 0.611,
     [-0.0005951187678856716, -0.00010916044587195434, 7.757810374212778e-05, -0.0001849044337508108,
      9.710263058151163e-05, 0.00010267025790814286], 1.0090508162489526e-06,
     [0.9764659543809261, -0.1728025849707744, -0.1290484659434793]),
    (67728514651.45952, 1382214584.723665, 7437125.341903261, 32366953.03167334, 0.5,
     [0.0016144060388272002, -0.05896773321004595, -0.27523967545670386, -0.022597798843620242,
      -0.005845548788259005, -0.10447616472627148], 0.04187920841227409,
     [-0.557329608584163, -0.8251663500853255, 0.09210972848882877]),
]


def _rotated_pairs(rng, strain, normal):
    """Random rotations of the pairs (strain, normal): their Mandel matrices, the strains and the normals."""
    R = _rotations(rng, strain.shape[0])
    Q = _mandel_rotations(R)
    return Q, np.einsum("pij,pj->pi", Q, strain), np.einsum("pij,pj->pi", R, normal)


def _trial_scale(strain, lame=LAME, shear=MU):
    return np.abs(2.0 * shear * strain + lame * np.outer(strain[:, :3].sum(axis=1), [1, 1, 1, 0, 0, 0])).max(axis=1)


def test_elastic_or_opened_state_does_not_depend_on_the_frame():
    """Regression: the candidates of the local problem were compared by energies (e - x) K (e - x) / 2 + ..., which
    cancel where x is small against e, and the elastic test used a large but finite rho. At these states the
    update returned the elastic or the opened stress depending on the frame of the eigensolvers."""
    rng = np.random.default_rng(54)
    m = 60
    for lame, shear, f_t, f_c, release, strain, damage, normal in DECISION_STATES:
        Q, strains, normals = _rotated_pairs(rng, np.tile(strain, (m, 1)), np.tile(normal, (m, 1)))
        update = _update(lame=lame, shear=shear, f_t=f_t, f_c=f_c, k_release=release)
        out = _run(update, strains, np.full(m, damage), _history(m, normals))
        assert (out["psi"][:, 0] > 0.0).all()
        stress = np.einsum("pji,pj->pi", Q, out["stress"])
        assert np.abs(stress - stress[0]).max() <= 1e-10 * _trial_scale(strains, lame, shear).max()
        np.testing.assert_allclose(out["psi"][:, 0], out["psi"][0, 0], rtol=1e-10)


@pytest.mark.parametrize("release", [0.5, 2.0])
def test_states_at_an_edge_of_the_admissible_strains_give_frame_invariant_stresses(release):
    """Trial stresses s in the crack frame with s . c close to zero for an edge c = (1, +-k, +-k) of the cone
    |M_i| <= k a: the candidates with and without the bounds then have almost the same energy."""
    rng = np.random.default_rng(55)
    n = 4000
    normal = rng.normal(size=(n, 3))
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    t1 = np.cross(normal, rng.normal(size=(n, 3)))
    t1 /= np.linalg.norm(t1, axis=1)[:, None]
    t2 = np.cross(normal, t1)
    edge = np.column_stack([np.ones(n), release * rng.choice([-1.0, 1.0], size=(n, 2))])
    s = rng.normal(size=(n, 3))
    s -= ((s * edge).sum(axis=1) / (edge * edge).sum(axis=1))[:, None] * edge
    distance = rng.choice([-1.0, 1.0], n) * 10.0 ** -rng.uniform(1.0, 15.0, n)
    s += (distance * np.linalg.norm(s, axis=1) / np.linalg.norm(edge, axis=1))[:, None] * edge
    a, m1, m2 = np.linalg.solve(2.0 * MU * np.eye(3) + LAME, s.T)
    slip = rng.normal(size=(n, 2)) * (rng.random(n) < 0.5)[:, None]

    def outer(u, v):
        return 0.5 * (u[:, :, None] * v[:, None, :] + v[:, :, None] * u[:, None, :])

    T = (a[:, None, None] * outer(normal, normal) + m1[:, None, None] * outer(t1, t1)
         + m2[:, None, None] * outer(t2, t2) + slip[:, :1, None] * outer(normal, t1) + slip[:, 1:, None] * outer(normal, t2))
    strain = _mandel(T)
    strain *= ((F_T / E) * 10.0 ** rng.uniform(-1.0, 2.0, n) / np.abs(strain).max(axis=1))[:, None]
    damage = 10.0 ** rng.uniform(-6.0, 0.0, n)
    update = _update(k_release=release)
    out = _run(update, strain, damage, _history(n, normal))
    Q, strains, normals = _rotated_pairs(rng, strain, normal)
    rotated = _run(update, strains, damage, _history(n, normals))
    assert np.count_nonzero(out["psi"][:, 0] > 0.0) > n // 4
    difference = np.abs(np.einsum("pji,pj->pi", Q, rotated["stress"]) - out["stress"]).max(axis=1)
    assert (difference <= 1e-10 * _trial_scale(strain)).all()
    np.testing.assert_array_equal(rotated["psi"][:, 0] > 0.0, out["psi"][:, 0] > 0.0)


# plane-stress states (strain, damage, history) of cracked points at which the iteration for e_zz did not converge
PLANE_STRESS_STATES = [
    ([0.17394633046491859, 0.02625618389552753, 0.00023230812950094794, 0.0, 0.0, -0.09557370810677072],
     2.2122592637885234e-05,
     [0.0, 0.007873492424998765, 0.8688518774132092, 0.13114812258679082, 0.0, 0.0, -0.0, -0.4773851537883242]),
    ([0.105003960289541, 0.0336861558249727, 0.08040130840390983, 0.0, 0.0, -0.008427840855508902],
     1.018721845928905e-05,
     [0.0, 3.4921187060266446e-05, 0.5870204492116338, 0.41297955078836635, 0.0, 0.0, -0.0, -0.696315218014091]),
    ([0.007093867863950556, 0.023560615519920818, 0.019569116631856377, 0.0, 0.0, 0.00273528454250849],
     2.014186746971652e-06,
     [0.0, 0.02602718959903456, 0.5282339125424482, 0.4717660874575519, 0.0, -0.0, -0.0, 0.7059785353430308]),
    ([0.0004794354185680802, 1.5919740082766583e-05, 0.0004229892652344992, 0.0, 0.0, 9.714768231106004e-05],
     1.0000001254621254e-06,
     [0.0, 0.013698057236116449, 0.011981799828166145, 0.71128353331683, 0.27673466685500386, 0.6274341585088957,
      0.08143438320231695, 0.1305561711852259]),
    ([0.008525535198272335, 0.008120789708654246, 0.009812763075287832, 0.0, 0.0, -0.004975144868401823],
     4.142870603355163e-05,
     [0.0, 0.028618330488045293, 0.40623697317549184, 0.22616732876113288, 0.36759569806337544,
      -0.40776987896380373, -0.5464997049104376, 0.4286666095396491]),
]


@pytest.mark.parametrize("release", [1.0, 2.0])
def test_plane_stress_converges_at_random_states_of_cracked_points(release):
    """Regression: the iteration for e_zz took any Newton step inside the bracket of known signs. Across a kink of
    sigma_zz(e_zz), where the active set of the local problem changes, the steps from either side landed near the
    other side, a two-cycle that shrank the bracket by a factor close to one per step, up to the iteration cap."""
    rng = np.random.default_rng(56)
    n = 3000
    strain = rng.normal(size=(n, 6)) * ((F_T / E) * 10.0 ** rng.uniform(-1.0, 2.0, n))[:, None]
    strain[:, 3:5] = 0.0
    normal = rng.normal(size=(n, 3))
    normal[rng.random(n) < 0.9, 2] = 0.0
    history = _history(n, normal)
    history[:, 1] = (F_T / E) * 10.0 ** rng.uniform(-2.0, 1.0, n)
    history[rng.random(n) < 0.25] = 0.0
    damage = 10.0 ** rng.uniform(-6.0, 0.0, n)
    if release == 1.0:
        strain = np.vstack([strain, [state[0] for state in PLANE_STRESS_STATES]])
        damage = np.concatenate([damage, [state[1] for state in PLANE_STRESS_STATES]])
        history = np.vstack([history, [state[2] for state in PLANE_STRESS_STATES]])
    out = _run(_update(k_release=release, plane_stress=True), strain, damage, history)
    assert np.isfinite(out["stress"]).all() and np.isfinite(out["tangent"]).all()
    stress = out["stress"]
    relative = np.maximum(np.clip(damage, KAPPA, 1.0) * F_C, np.abs(stress[:, 0]) + np.abs(stress[:, 1]))
    roundoff = (LAME + 2.0 * MU) * np.abs(out["strain"]).max(axis=1)
    assert (np.abs(stress[:, 2]) <= 1e-9 * relative + 1e-12 * roundoff).all()


@pytest.mark.parametrize("plane_stress", [False, True])
def test_per_point_properties_give_the_update_of_each_point(plane_stress):
    """Per-point arrays of lame, shear, f_t and f_c: each point is updated with its own values."""
    rng, strain, damage, normal = _random(53, 120)
    if plane_stress:
        strain[:, [3, 4]] = 0.0
        normal[:, 2] = 0.0
        normal /= np.linalg.norm(normal, axis=1)[:, None]
    history = _history(120, normal)
    history[::3] = 0.0                                       # some points without a crack
    orientation = np.zeros((120, 6))
    orientation[1::3] = _plane(rng.normal(size=(40, 3)) * [1.0, 1.0, 0.0 if plane_stress else 1.0])
    sets = [(LAME, MU, F_T, F_C), (0.5 * LAME, 1.5 * MU, 0.6 * F_T, 3.0 * F_T), (1.3 * LAME, 0.7 * MU, 1.4 * F_T, F_C)]
    which = rng.integers(0, len(sets), 120)
    lame, shear, f_t, f_c = (np.array([sets[k][j] for k in which]) for j in range(4))
    together = _run(_update(lame=lame, shear=shear, f_t=f_t, f_c=f_c, plane_stress=plane_stress), strain, damage,
                    history, orientation=orientation)
    assert np.count_nonzero(together["psi"][:, 0] > 0.0) > 30
    for k, (lame_k, shear_k, f_t_k, f_c_k) in enumerate(sets):
        sel = which == k
        alone = _run(_update(lame=lame_k, shear=shear_k, f_t=f_t_k, f_c=f_c_k, plane_stress=plane_stress),
                     strain[sel], damage[sel], history[sel], orientation=orientation[sel])
        for name, value in alone.items():
            np.testing.assert_array_equal(together[name][sel], value, err_msg=name)


def test_update_rejects_orientations_whose_size_does_not_match():
    with pytest.raises(ValueError, match="orientation must hold"):
        _run(_update(), np.zeros((2, 6)), np.ones(2), _history(2), orientation=np.zeros((1, 6)))
