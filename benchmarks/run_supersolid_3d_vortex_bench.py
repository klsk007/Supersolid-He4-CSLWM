"""Reproduce the periodic mean-field vortex archive on a single CPU thread."""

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
    RHO0,
    SupersolidOTGPE,
    SupersolidOTGPE3D,
    benchmark_3d_supersolid_cslwm,
    simulate_3d_vortex_reconnection,
    sweep_vortex_induced_melting,
)


def collect(arrays, name, model, result, **metadata):
    """Keep the complex fields and traces losslessly, with scalar settings in JSON."""
    section = dict(shape=model.shape, dx=model.dx, c4=model.c4, c6=model.c6, **metadata)
    for key, value in vars(result).items():
        if isinstance(value, np.ndarray):
            arrays[f"{name}_{key}"] = value
        else:
            section[key] = value
    return section


def main():
    torch.set_num_threads(1)
    arrays = {}
    report = dict(
        schema=2,
        torch_version=str(torch.__version__),
        threads=torch.get_num_threads(),
        rho0=RHO0,
        units="Å, fs, eV per atom, bulk density Å⁻³, vortex density Å⁻², CPU times ms",
        scope="Finite periodic, single-order-parameter mean-field model of ⁴He. "
        "The seeded BCC branch is a local solution. Many-body PIMC finds an insulating "
        "ideal hcp crystal (Phys. Rev. Lett. 96, 105301). Peaks are coherent density "
        "powers |FFT(rho)_k / FFT(rho)_0|² at k ≠ 0 and may include vortex scattering.",
    )

    dx = math.sqrt(2) * math.pi / 8
    rho_ss = 1.83 * RHO0
    # Same bulk functional for both releases. A moderate quartic repulsion
    # allows the uniform control to remain weakly modulated around its cores.
    print("Comparing orthogonal vortex releases", flush=True)
    box = SupersolidOTGPE3D((24,) * 3, dx, c4=0.85)
    r = simulate_3d_vortex_reconnection(box, RHO0, rho_ss, stride=20)
    report["reconnection"] = collect(
        arrays,
        "reconnection",
        box,
        r,
        rho_sf=RHO0,
        rho_ss=rho_ss,
        rows=["fluid", "supersolid"],
        first_loop_fs=r.first_loop_fs.tolist(),
        event="First sampled graph with only contractible loops and no unresolved junctions",
        scope="Grid-scale topology at different densities. Interstitial cores and loop timing "
        "do not isolate pinning or determine a continuum reconnection time. Separation is "
        "between interpolated crossings and uses zero when fewer than two components exist.",
        initial_bragg=r.bragg[:, 0].tolist(),
        final_bragg=r.bragg[:, -1].tolist(),
        final_components=r.components[:, -1].tolist(),
        max_norm_drift=r.norm_drift.max(axis=1).tolist(),
        max_energy_drift=r.energy_drift.max(axis=1).tolist(),
        ss_core_ratio_until_sf_event=float(
            r.core_density_ratio[1, r.time_fs <= r.first_loop_fs[0]].mean()
        ),
        ss_final_cell_peak_std=float(r.local_bragg[1, -1].std()),
    )

    # Match the *realized* offset of four grid cells on the original 24³ mesh.
    print("Checking resolution at matched box, registry and realized offset", flush=True)
    refined = SupersolidOTGPE3D((36,) * 3, dx * 24 / 36, c4=box.c4)
    control = simulate_3d_vortex_reconnection(refined, RHO0, rho_ss, stride=20, offset_frac=4 / 24)
    report["mesh_control"] = dict(
        shape=refined.shape,
        dx=refined.dx,
        settings=control.settings,
        first_loop_fs=control.first_loop_fs.tolist(),
        f_s=control.f_s,
        scope="Same physical cell, densities, functional and nominal fixed-phase relaxation "
        "count. Graph resolution and preparation both change with mesh. Summary traces only.",
    )
    for key in ("components", "threading", "junctions", "norm_drift", "energy_drift", "f_s_axes"):
        arrays["mesh_control_" + key] = getattr(control, key)
    del control

    print("Relaxing six neutral vortex populations for eight placements", flush=True)
    a = 2 * math.pi / math.sqrt(3)
    slab = SupersolidOTGPE((96, 96), (3 * a / 96, 4 * math.pi / 96), c4=1.0)
    s = sweep_vortex_induced_melting(slab, 1.3 * RHO0)
    placements = [s] + [sweep_vortex_induced_melting(slab, 1.3 * RHO0, seed=i) for i in range(1, 8)]
    arrays["melting_other_fields"] = np.stack([p.fields for p in placements[1:]])
    for key in ("bragg_peak", "h6"):
        arrays["melting_all_" + key] = np.stack([getattr(p, key) for p in placements])
    counts = 2 * s.pair_counts
    half = [int(counts[order < order[0] / 2][0]) for order in (s.bragg_peak, s.h6)]
    report["melting"] = collect(
        arrays,
        "melting",
        slab,
        s,
        rho_ss=1.3 * RHO0,
        slab_thickness=slab.slab_thickness,
        vortex_counts=counts.tolist(),
        densities=s.vortex_density.tolist(),
        bragg=s.bragg_peak.tolist(),
        h6_order=s.h6.tolist(),
        density_contrast=s.contrast.tolist(),
        energy_per_atom_ev=s.excess_energy_ev.tolist(),
        kinetic_per_atom_ev=s.excess_kinetic_ev.tolist(),
        bragg_half_count=half[0],
        h6_half_count=half[1],
        placement_seeds=[p.seed for p in placements],
        both_monotone=sum(
            all((np.diff(y) < 0).all() for y in (p.h6, p.bragg_peak)) for p in placements
        ),
        scope="Half-order counts and values are for seed 0 only. The finite-cell fixed-phase "
        "response depends on placement. Neither monotonicity nor a universal melting threshold "
        "follows. h6 weights the sixth angular moment by six times the weakest sector fraction.",
    )

    report["cslwm"] = collect_cslwm(arrays, dx, rho_ss)
    save_report(report, arrays)


def collect_cslwm(arrays, dx, rho_ss):
    """Rerun the full prediction experiment, including both direct solvers."""
    print("Fitting and timing 3D CS-LWM and the dissipative control", flush=True)
    # Use the standard, more strongly modulated crystal for the folding test.
    crystal = SupersolidOTGPE3D((24,) * 3, dx)
    c = benchmark_3d_supersolid_cslwm(crystal, rho_ss, repeats=8)
    return collect(
        arrays,
        "cslwm",
        crystal,
        c,
        rho_ss=rho_ss,
        rows=["oracle", "cslwm", "dissipative"],
        coarse_shape=[n // c.settings["scale"] for n in crystal.shape],
        bragg_mae=c.bragg_mae.tolist(),
        relative_rmse=c.relative_rmse.tolist(),
        max_norm_drift=c.norm_drift.max(axis=1).tolist(),
        max_latent_norm_drift=float(c.latent_norm_drift.max()),
        median_ms=np.median(c.rollout_ms, axis=1).tolist(),
        macro_oracle_median_ms=float(np.median(c.macro_oracle_ms)),
        macro_oracle_relative_rmse=float(np.sqrt(np.mean(c.macro_oracle_rrmse**2))),
        scope="One held-out acoustic perturbation and phase on the training vortex geometry, "
        "using c4=0.18 instead of the release study's 0.85. All eight subbands retained. "
        "Single-thread CPU float64/complex128, rotating order after a full warm-up per solver. "
        "Includes encoding and decoded frames, excludes preparation, training and diagnostics. "
        "Speedup is relative to the fine step at equal physical time, without matching errors. "
        "The direct oracle at the macro step provides a separate cost and fidelity control.",
    )


def save_report(report, arrays):
    # Bind the canonical report excluding the reciprocal digest.
    canonical = json.dumps(report, sort_keys=True, allow_nan=False).encode()
    arrays["report_sha256"] = np.frombuffer(hashlib.sha256(canonical).digest(), dtype=np.uint8)
    archive = HERE / "supersolid_3d_vortex_snapshots.npz"
    np.savez_compressed(archive, **arrays)
    report["sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
    output = HERE / "supersolid_3d_vortex_benchmark.json"
    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(output, archive, sep="\n")


if __name__ == "__main__":
    main()
