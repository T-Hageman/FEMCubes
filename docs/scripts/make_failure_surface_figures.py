"""Make the strength-surface figures of the failure-surface page (``docs/api/solids/failure_surfaces.rst``).

Run from the repository root, in the FEniCSx environment::

    python docs/scripts/make_failure_surface_figures.py             # every failure type
    python docs/scripts/make_failure_surface_figures.py r1 r2_voldev    # selected types

For every supported ``FailureType`` it writes ``docs/_static/solids/failure_surfaces/<type>.png``
with :func:`femcubes.solids.failure_surface_plot.plot_FailureSurface`, for the material below,
and for all types ``strengths.csv``: the stress at which cohesive strain starts under uniaxial
tension, uniaxial compression and pure shear (principal stresses with sigma_3 = 0), evaluated with
the same strength indicator as the figures. The page includes the material verbatim, so its
snippet is exactly the input of the figures and the table.
"""
import argparse
import csv
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import brentq

from femcubes.solids._cohesive_viscoelastic_base import FAILURE_TYPES
from femcubes.solids._principal_cve import crack_frame_indicator
from femcubes.solids.cpp_kernels.cohesive_viscoelastic._cohesive_viscoelastic_kernels_cpp import (
    compute_strength_surface_point,
)
from femcubes.solids.failure_surface_plot import plot_FailureSurface

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "_static" / "solids" / "failure_surfaces"
WIDTH = 1500                    # width of the saved figures (px), stored with 256 colours

# [material]
youngs, poisson = 10.0e9, 0.3   # Young's modulus (Pa) and Poisson ratio
material = {
    "Shear": youngs / (2.0 * (1.0 + poisson)),
    "Bulk": youngs / (3.0 * (1.0 - 2.0 * poisson)),
    "Poisson": poisson,
    "f_t": 1.0e6,               # Tensile strength (Pa)
    "f_s": 2.0e6,               # Shear strength (Pa); its meaning depends on the type, see the table
    "DP_phi": 30.0,             # Friction angle of the *_DP types (deg)
    "DP_q": 4.0e6,              # Largest shear strength of the *_DP types (Pa)
}
srange = np.linspace(-6.0e6, 2.0e6, 161)  # Sampled principal stresses (Pa)
# [end material]


def make_figure(failure_type: str) -> Path:
    """Plot the strength surface of ``failure_type`` and save it, reduced to ``WIDTH``, in ``OUTPUT_DIR``."""
    path = OUTPUT_DIR / f"{failure_type}.png"
    with tempfile.TemporaryDirectory() as folder:
        full = plot_FailureSurface(dict(material, FailureType=failure_type), srange,
                                   save_path=Path(folder) / "surface.png")
        image = Image.open(full)
        image = image.resize((WIDTH, round(image.height * WIDTH / image.width)), Image.LANCZOS)
        image.convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT).save(path, optimize=True)
    return path


#: Stress states of the strength table, as principal stresses (sigma_1, sigma_2, sigma_3)
LOAD_CASES = {"Uniaxial tension": (1.0, 0.0, 0.0),
              "Uniaxial compression": (-1.0, 0.0, 0.0),
              "Pure shear": (1.0, -1.0, 0.0)}


def onset_stress(failure_type: str, direction) -> float:
    """Stress magnitude (Pa) along the principal-stress ``direction`` at which the strength indicator
    of ``failure_type`` first reaches zero, with the strain of the 3-D elastic constants; inf if
    it is not reached up to 100 times the largest strength."""
    shear, bulk = material["Shear"], material["Bulk"]
    compliance = np.linalg.inv(np.full((3, 3), bulk - 2.0 * shear / 3.0) + 2.0 * shear * np.eye(3))

    def indicator(scale):
        stress, strain = np.zeros(6), np.zeros(6)
        stress[:3] = scale * np.asarray(direction, dtype=float)
        strain[:3] = compliance @ stress[:3]
        if failure_type == "r2_crack_frame":
            return float(crack_frame_indicator(stress[:3], material["f_t"])[0])
        return compute_strength_surface_point(material["f_t"], material["f_s"], bulk, material["DP_phi"],
                                              material["DP_q"], failure_type, stress, strain, true_2d=False)

    scales = np.linspace(1.0e-3, 100.0, 20001) * max(material["f_t"], material["f_s"], material["DP_q"])
    values = np.array([indicator(scale) for scale in scales])
    crossing = np.flatnonzero((values[:-1] < 0.0) & (values[1:] >= 0.0))
    if crossing.size == 0:
        return np.inf
    return brentq(indicator, scales[crossing[0]], scales[crossing[0] + 1], xtol=1.0e-6 * material["f_t"])


def write_strength_table() -> Path:
    """Write the onset stresses of every failure type under ``LOAD_CASES`` (MPa) to ``strengths.csv``."""
    path = OUTPUT_DIR / "strengths.csv"
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["FailureType", *(f"{name} (MPa)" for name in LOAD_CASES)])
        for failure_type in FAILURE_TYPES:
            stresses = (onset_stress(failure_type, d) for d in LOAD_CASES.values())
            writer.writerow([f"``{failure_type}``", *("none" if np.isinf(s) else f"{s / 1e6:.2f}" for s in stresses)])
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("types", nargs="*", help=f"failure types to plot (default: all of {', '.join(FAILURE_TYPES)})")
    types = parser.parse_args().types or list(FAILURE_TYPES)
    unknown = [t for t in types if t not in FAILURE_TYPES]
    if unknown:
        parser.error(f"unknown failure types {unknown}; supported: {', '.join(FAILURE_TYPES)}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"table: {write_strength_table()}")
    for failure_type in types:
        print(f"{failure_type}: {make_figure(failure_type)}")
