"""Audit the pressure sweep, saved fields and sampled dynamics without rerunning relaxation."""

import argparse
import sys
from itertools import groupby
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _superfluid_archive import load_pair  # noqa: E402

sys.path[:0] = [
    str(HERE.parent / p) for p in ("src", "upstream/PxD-World/src", "upstream/PxD-TransJEPA/src")
]

from pxd_md_world.superfluid import (  # noqa: E402
    EV_PER_A3_TO_BAR,
    KINETIC_EV_A2,
    RHO0,
    density_kernel,
)
from pxd_md_world.units import KB_EV_PER_K as KB  # noqa: E402


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(record, **expected):
    for name, value in expected.items():
        actual = np.asarray(record[name])
        require(actual.shape == np.shape(value), f"Wrong dimensions for {name}")
        np.testing.assert_allclose(
            actual, value, rtol=1e-8, atol=1e-10, equal_nan=False, err_msg=name
        )


def audit_dispersion(model, critical, sweep, k, curves):
    c4, c6 = model["c4"], model["c6"]
    require(0 < c4 < np.inf and 0 <= c6 < np.inf and model["rho0"] == RHO0, "Model parameters")
    require(k.ndim == 1 and k[0] == 0 and k[-1] > 2 and (np.diff(k) > 0).all(), "k grid")
    require(curves.shape == (len(sweep), len(k)), "Dispersion shape")
    require(1.15 <= critical["density_ratio"] <= 1.30, "Critical density")
    require(10 < critical["pressure_bar"] < 35, "Critical pressure")
    check(sweep[0], density_ratio=1, roton_gap_k=8.65)
    require(abs(sweep[0]["k_rot"] - 1.93) < 1e-3, "SVP roton wave number")
    gaps = np.array([row["roton_gap_k"] for row in sweep])
    require((np.diff(gaps) <= 0).all() and gaps[-1] == 0, "Roton softening")
    require(
        any(
            row["phase"] == "supersolid"
            and row["unstable"]
            and row["pressure_bar"] > critical["pressure_bar"]
            for row in sweep
        ),
        "Missing supersolid above the uniform spinodal pressure",
    )

    kernel0 = density_kernel(0.0).item()
    for i, row in enumerate([*sweep, critical]):
        rho = row["density_ratio"] * RHO0
        check(row, mean_density=rho)
        d = rho - RHO0
        mu = kernel0 * d + c4 * d**3 + c6 * d**5
        pressure = (
            rho * mu - kernel0 * d**2 / 2 - c4 * d**4 / 4 - c6 * d**6 / 6
        ) * EV_PER_A3_TO_BAR
        q = np.append(k, row["k_rot"])
        eps = KINETIC_EV_A2 * q**2
        e2 = eps * (eps + 2 * rho * (density_kernel(q).numpy() + 3 * c4 * d**2 + 5 * c6 * d**4))
        require(1.6 <= q[-1] <= 2.5, "Roton wave number")
        if row is critical:
            check(row, pressure_bar=pressure)
            require(abs(e2[-1]) < 1e-6 * KB**2, "Nonzero critical gap")
        else:
            spectrum = np.sqrt(e2.clip(min=0)) / KB
            check(row, uniform_pressure_bar=pressure, roton_gap_k=spectrum[-1])
            require(row["unstable"] is bool(e2[-1] < 0), "Instability flag")
            np.testing.assert_allclose(curves[i], spectrum[:-1], atol=1e-8)


def audit_fields(model, sweep, rho, phase, structure, current):
    shape = (len(sweep), *model["shape"])
    require(
        rho.shape == phase.shape == structure.shape == current.shape == shape, "Sweep field shapes"
    )
    require((rho >= 0).all() and (np.abs(phase) <= np.pi).all(), "Density or phase range")
    dx, dy = model["dx"]
    dz = model["slab_thickness"]
    require(min(dx, dy, dz) > 0, "Grid spacing")
    dv = dx * dy * dz
    kx = 2 * np.pi * np.fft.fftfreq(shape[1], dx)[:, None]
    ky = 2 * np.pi * np.fft.fftfreq(shape[2], dy)[None, :]
    radius = np.hypot(kx, ky)
    kernel = density_kernel(radius).numpy()
    require(np.all(np.diff([r["mean_density"] for r in sweep]) > 0), "Sweep order")
    labels = [label for label, _ in groupby(row["phase"] for row in sweep)]
    require(labels == ["superfluid", "supersolid", "deep_solid"], "Phase sequence")
    for row, r, phi, sk, jx in zip(sweep, rho, phase, structure, current, strict=True):
        n = r.sum() * dv
        contrast = (r.max() - r.min()) / (r.max() + r.min())
        expected = abs(np.fft.fft2(r - r.mean()) * dv) ** 2 / n
        np.testing.assert_allclose(sk, expected, rtol=1e-8, atol=1e-11)
        peak = expected.max() / n
        # Use physical three-dimensional densities throughout, including slab volume.
        delta = r - RHO0
        potential = np.fft.ifft2(kernel * np.fft.fft2(delta)).real
        psi_hat = np.fft.fft2(np.sqrt(r) * np.exp(1j * phi), norm="ortho")
        kinetic = KINETIC_EV_A2 * np.sum(radius**2 * abs(psi_hat) ** 2)
        local = model["c4"] * delta**4 / 4 + model["c6"] * delta**6 / 6
        energy = dv * (kinetic + np.sum(delta * potential / 2 + local))
        mu_field = potential + model["c4"] * delta**3 + model["c6"] * delta**5
        mu = dv * (kinetic + np.sum(r * mu_field)) / n
        # The twist solver refines the reference state to a tighter residual than
        # the saved zero-twist field, so allow for its final density correction.
        bounds = np.asarray(row["leggett_axes"])
        expected_bounds = [1 / np.mean(r.mean() / r.mean(axis=i)) for i in (1, 0)]
        require(bounds.shape == (2,) and (bounds <= 1 + 1e-8).all(), "Leggett axes")
        np.testing.assert_allclose(bounds, expected_bounds, atol=5e-8, rtol=0)
        fs = np.asarray(row["f_s_axes"])
        require(
            fs.shape == (2,) and (fs >= 0).all() and (fs <= bounds + 1e-8).all(),
            "Directional Leggett inequality",
        )
        # Hellmann-Feynman: the spatially averaged current response is the
        # twist energy curvature up to finite-angle and relaxation errors.
        require(abs(jx.mean() - fs[0]) < 1e-4, "Current and stiffness disagree")
        require(0 <= row["f_s"] <= row["leggett"] + 1e-8 <= 1 + 2e-8, "Leggett inequality")
        check(
            row,
            mean_density=r.mean(),
            rho_min_ratio=r.min() / r.mean(),
            rho_max_ratio=r.max() / r.mean(),
            particle_number=n,
            energy_ev=energy,
            mu_ev=mu,
            mu_k=mu / KB,
            pressure_bar=EV_PER_A3_TO_BAR * (mu * n - energy) / (r.size * dv),
            bragg_peak=peak,
            contrast=contrast,
            f_s=fs.mean(),
            leggett=np.mean(bounds),
        )
        require(0 <= row["h6"] <= 1 and 0 <= row["k_peak"] <= radius.max(), "Bragg ring")
        if row["phase"] == "superfluid":
            require(contrast < 1e-4 and peak < 1e-6 and abs(fs.mean() - 1) < 1e-4, "Uniform SF")
            continue
        check(row, k_peak=radius.flat[expected.argmax()])
        require(contrast > 0.25 and peak > 1e-2 and 1.6 <= row["k_peak"] <= 2.3, "Crystal")
        require(
            0.1 < fs.mean() < 0.95 if row["phase"] == "supersolid" else fs.mean() < 0.1,
            "Crystal superfluid fraction",
        )
        # A single stripe also gives a large sixth angular harmonic. Check all six peaks.
        angles = np.sort(np.arctan2(ky, kx)[expected > expected.max() / 2])
        require(len(angles) == 6 and row["h6"] > 0.8, "Six strong Bragg peaks")
        np.testing.assert_allclose(
            np.diff(angles, append=angles[0] + 2 * np.pi), np.pi / 3, atol=0.05
        )


def audit_dynamics(report, raw):
    ref = report["sweep"][report["representative_index"]]
    require(ref["phase"] == "supersolid", "Representative supersolid")
    stability, quench, thermal = report["stability"], report["quench"], report["thermal"]
    for row in stability + quench + thermal:
        require(
            0 <= row["coherence"] <= 1 + 1e-8
            and 0 <= row["contrast"] <= 1
            and 0 <= row["bragg_peak"] <= 1
            and 0 <= row["h6"] <= 1
            and 0 <= row["k_peak"] < np.inf,
            "Dynamical order parameters",
        )
    for name, rows in (("stability", stability), ("quench", quench)):
        protocol = report["protocols"][name]
        steps, stride, dt = protocol["steps"], protocol["stride"], protocol["dt_fs"]
        require(steps > 0 and stride > 0 and 0 < dt < np.inf, "Invalid protocol")
        time = np.array([r["time_fs"] for r in rows])
        np.testing.assert_allclose(time, np.append(np.arange(0, steps, stride), steps) * dt)
        n = np.array([r["particle_number"] for r in rows])
        require(n[0] > 0 and np.max(abs(n / n[0] - 1)) < 1e-11, "Particle number drift")
        energy = np.array([r["energy_ev"] for r in rows])
        require(
            energy[0] != 0 and np.max(abs(energy / energy[0] - 1)) < 1e-5, f"{name} energy drift"
        )
    bath = report["protocols"]["thermal"]
    require(all(0 < bath[k] < np.inf for k in ("gamma_0", "steps", "dt_fs")), "Thermal bath")
    for key in ("energy_ev", "particle_number", "bragg_peak", "contrast"):
        check(stability[0], **{key: ref[key]})
    for key in ("contrast", "bragg_peak", "coherence"):
        require(np.ptp([r[key] for r in stability]) < 0.01, f"Unstable {key}")

    require([r["temperature_k"] for r in thermal] == [0.05, 0.5, 1.5, 2.5], "Temperatures")
    require(all(r["particle_number"] > 0 for r in thermal), "Thermal particle number")
    require(abs(thermal[0]["contrast"] - ref["contrast"]) < 0.05, "Low-T contrast")
    for key in ("bragg_peak", "coherence"):
        require(thermal[0][key] > thermal[-1][key], f"Thermal degradation of {key}")

    model = report["model"]
    dv = np.prod(model["dx"]) * model["slab_thickness"]
    frames, times = raw["quench_rho"], raw["quench_time_fs"]
    require(
        frames.shape == (len(times), *model["shape"])
        and len(times) >= 2
        and (frames >= 0).all()
        and (np.diff(times) > 0).all(),
        "Quench frames",
    )
    for row, t, r in zip(quench, times, frames, strict=True):
        peak = abs(np.fft.fft2(r - r.mean()) / r.sum()).max() ** 2
        check(
            row,
            time_fs=t,
            particle_number=r.sum() * dv,
            contrast=(r.max() - r.min()) / (r.max() + r.min()),
            bragg_peak=peak,
        )
    strongest = max(quench, key=lambda row: row["bragg_peak"])
    require(
        quench[0]["contrast"] < 0.05
        and max(r["contrast"] for r in quench) > 0.25
        and strongest["bragg_peak"] > 1e-3
        and 1.6 <= strongest["k_peak"] <= 2.3,
        "Quench growth",
    )


def verify(folder):
    report, raw = load_pair(folder, "supersolid_he4", "snapshots_sha256")
    require("PIMC" in report["caveat"], "Missing physical caveat")
    require(
        set(raw)
        == {
            "rho",
            "phase",
            "S_k",
            "current_x",
            "k",
            "dispersion_k",
            "quench_rho",
            "quench_time_fs",
            "report_sha256",
        },
        "Unexpected snapshot keys",
    )
    for key, a in raw.items():
        require(np.isfinite(a).all(), f"Non-finite {key}")
    model, sweep = report["model"], report["sweep"]
    audit_dispersion(model, report["critical"], sweep, raw["k"], raw["dispersion_k"])
    audit_fields(model, sweep, raw["rho"], raw["phase"], raw["S_k"], raw["current_x"])
    audit_dynamics(report, raw)
    print(f"Verified {len(sweep)} densities, seeded states, stability, quench and thermal sweep.")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=HERE)
    verify(parser.parse_args().input_dir)
