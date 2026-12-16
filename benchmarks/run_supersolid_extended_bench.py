"""Reproduce the extended mean-field experiments and held-out, one-thread timings."""

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(HERE.parent / p) for p in ("src", "upstream/PxD-World/src", "upstream/PxD-TransJEPA/src")
]

from pxd_md_world.superfluid import (  # noqa: E402
    HBAR_EV_FS,
    RHO0,
    SupersolidOTGPE,
    build_bicrystal_grain_boundary,
    compare_vortex_pinning,
    compute_dual_goldstone_spectra,
    compute_maxwell_coexistence,
    SupersolidCSLWMTrainer,
    verify_supersolid_3d,
)
from pxd_md_world.units import KB_EV_PER_K  # noqa: E402

A = 2 * math.pi / math.sqrt(3)


def collect(arrays, prefix, result):
    """Store tensor results losslessly, keeping scalar diagnostics in JSON."""
    scalars = {}
    for key, value in result.items():
        if isinstance(value, torch.Tensor):
            arrays[f"{prefix}_{key}"] = value.detach().cpu().numpy()
        else:
            scalars[key] = value
    return scalars


def grid(oracle):
    return dict(
        shape=oracle.shape,
        dx=oracle.dx,
        slab_thickness=oracle.slab_thickness,
        c4=oracle.c4,
        c6=oracle.c6,
    )


def maxwell(c4):
    model = SupersolidOTGPE((32, 32), (A / 16, math.pi / 16), c4=c4)
    densities = np.linspace(1.04, 1.56, 27) * RHO0
    return dict(model=grid(model), **compute_maxwell_coexistence(model, densities))


def vortex(arrays):
    # The default c4 crystal already has f_s ~ 0.11 at +16 bar. Increase
    # quartic repulsion in *both* runs to access f_s ~ 0.22 above +14 bar.
    model = SupersolidOTGPE((120, 120), (A / 10, math.pi / 10), c4=0.45)
    options = dict(
        rho_sf=0.8 * RHO0,
        rho_ss=1.65 * RHO0,
        steps=2000,
        stride=10,
        dt_fs=2.0,
        relax_steps=200,
        phase_steps=200,
        core_radius=1.0,
    )
    result = compare_vortex_pinning(model, **options)
    arrays["vortex_time_fs"] = result["time_fs"].numpy()
    report = dict(model=grid(model), **options, f_s=result["f_s"], coexistence=maxwell(model.c4))
    for phase in ("sf", "ss"):
        data = result[phase]
        report[phase] = dict(
            **collect(arrays, "vortex_" + phase, data),
            final_dy=float(data["dy"][-1]),
            max_core_density_ratio=float(data["core_density_ratio"].max()),
            max_norm_drift=float(data["norm_drift"].abs().max()),
            max_energy_drift=float(data["energy_drift"].abs().max()),
            winding_checked_steps=options["steps"] + 1,
        )
    report["drift_ratio"] = abs(report["ss"]["final_dy"] / report["sf"]["final_dy"])
    return report


def spectra(arrays):
    model = SupersolidOTGPE((300, 24), (A / 15, math.pi / 12))
    options = dict(steps=16384, dt_fs=11.0, modes=7, stride=16, amplitude=1e-3)
    report = dict(model=grid(model), **options)
    for phase, ratio in (("sf", 1.04), ("ss", 1.83)):
        rho = ratio * RHO0
        psi = model.relax_ground_state(rho, seed_amplitude=0 if phase == "sf" else 0.2)
        data = compute_dual_goldstone_spectra(model, psi, **options)
        collect(arrays, "spectra_" + phase, data)
        # Fit through the origin over the three lowest measured wave numbers.
        k = data["kx"][:3]
        slope = data["branches_k"][:, :3] @ k / k.square().sum()
        report[phase] = dict(
            mean_density=rho,
            branches_k=data["branches_k"].tolist(),
            speeds_m_s=(slope * (1e5 * KB_EV_PER_K / HBAR_EV_FS)).tolist(),
            resolution_k=float(data["energy_k"][1]),
        )
    return report


def grain(arrays):
    length = A * math.sqrt(13)
    model = SupersolidOTGPE(
        (120, 224), (2 * length / 120, 2 * math.sqrt(3) * length / 224), slab_thickness=6
    )
    options = dict(
        mean_density=2.5 * RHO0,
        tilt_deg=math.degrees(math.atan(math.sqrt(3) / 7)),
        twist=0.05,
        relax_steps=500,
        core_half_width=0.4,
    )
    data = build_bicrystal_grain_boundary(model, **options)
    y = torch.arange(model.shape[1], dtype=torch.float64) / model.shape[1]
    distance = ((y % 0.5) - 0.25).abs() * model.box[1]
    profile = data["current_profile"]
    sensitivity = {
        str(w): float(profile[distance <= w].mean() / profile[data["bulk_mask"]].mean())
        for w in (0.4, 0.8, 1.0, 1.8)
    }
    return dict(model=grid(model), ratio_by_half_width_a=sensitivity, **options) | collect(
        arrays, "grain", data
    )


def main():
    torch.set_num_threads(1)
    arrays = {}
    report = dict(
        schema=2,
        torch_version=str(torch.__version__),
        threads=1,
        rho0=RHO0,
        units="Å, fs, eV, bar, K, m/s. Bulk densities in Å^-3. Omega in pressure units.",
        scope="Finite periodic mean-field crystals. Pressure zero at uniform rho0. "
        "The two-branch equal-mu crossing has negative relative pressure, distinct from "
        "the uniform spinodal. Lattice spacing is constrained. This is no experimental "
        "phase boundary. PIMC does not support bulk superflow in perfect hcp helium-4. "
        "The effective mass is 4.002602 amu. Finite-k impulse spectra cannot establish "
        "gaplessness. Dipole drift compares two densities at a chosen registry over 4 ps. "
        "The noisy 3D branch depends on the grid and initial state.",
        evaluation="Train on four 40 fs movies, evaluate new shifts and acoustic noise at "
        "the same density, orientation and overlapping early times, out to 1600 fs. "
        "Development seed 51 excluded. Primary test fixed in advance at seed 10048. "
        "Timings are one-thread CPU complex128, full warm-up then eight rotated trials, "
        "including encoding and decoding, excluding fitting, initial state and diagnostics. "
        "Both propagators cache the kinetic map. All carriers retained. Speed ratios compare "
        "wall times at equal duration and output cadence, without matching accuracy. "
        "Macro oracle uses the same 10 fs step as CS-LWM. Frozen repeats the initial field. "
        "Density MSE in Å^-4, number-current MSE in Å^-2 fs^-2, density-weighted RMS "
        "phase chord distance includes global phase evolution.",
    )
    print("Relaxing both coexistence branches and releasing matched vortex dipoles", flush=True)
    report["maxwell"] = maxwell(0.18)
    report["vortex"] = vortex(arrays)
    print("Measuring density and current spectra", flush=True)
    report["spectra"] = spectra(arrays)
    print("Measuring bicrystal and three-dimensional twist responses", flush=True)
    report["grain"] = grain(arrays)
    options = dict(size=24, mean_density=1.83 * RHO0, seed=17, twist=0.05, relax_steps=800)
    report["solid3d"] = options | collect(arrays, "solid3d", verify_supersolid_3d(**options))
    collect_surrogates(report, arrays)
    save(report, arrays)


def collect_surrogates(report, arrays):
    print("Training and timing both latent models", flush=True)
    trainer = SupersolidCSLWMTrainer().fit()
    for index, name in enumerate(("surrogate", "surrogate_extra_1", "surrogate_extra_2")):
        trial = trainer.evaluate(repeats=8, test_index=index)
        report[name] = trial["metrics"]
        collect(arrays, name, trial["snapshots"])
    comparisons = {}
    for comparator in ("macro_oracle", "frozen", "baseline"):
        comparisons[comparator] = {
            key: sum(
                report[name]["cslwm"][key] < report[name][comparator][key]
                for name in ("surrogate", "surrogate_extra_1", "surrogate_extra_2")
            )
            for key in ("bragg_mae", "density_mse", "current_mse", "phase_error")
        }
    report["cslwm_lower_error_counts_out_of_three"] = comparisons


def save(report, arrays):
    report.pop("sha256", None)
    # Bind every JSON field to the snapshots and the entire NPZ to the JSON.
    canonical = json.dumps(report, sort_keys=True, allow_nan=False).encode()
    arrays["report_sha256"] = np.frombuffer(hashlib.sha256(canonical).digest(), dtype=np.uint8)
    archive = HERE / "supersolid_extended_snapshots.npz"
    np.savez_compressed(archive, **arrays)
    report["sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
    path = HERE / "supersolid_extended_benchmark.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path, archive, sep="\n")


if __name__ == "__main__":
    main()
