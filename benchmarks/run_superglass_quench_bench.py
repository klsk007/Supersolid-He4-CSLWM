"""Generate the 2D helium quench sweep, lifetime and held-out CPU rollout archive."""

import argparse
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
    benchmark_superglass_cslwm,
    simulate_superglass_lifetime,
    sweep_quench_rates,
)

CAVEAT = (
    "The 2D nonlocal mean-field crystal carries flow. For 3D helium-4, many-body "
    "PIMC reported an insulating ideal hcp crystal and a superfluid disordered state "
    "after a simulated quench (Boninsegni et al., PRL 96, 105301, 2006, "
    "doi:10.1103/PhysRevLett.96.105301). Here one seeded, finite periodic slab "
    "shows nonmonotonic order versus ramp duration. High local bond order is "
    "compatible with a polycrystal. Neither a distinct glass phase nor a universal "
    "rate law follows. A nearly stationary initial state and a 12 ps window cannot "
    "establish kinetic arrest. The projected, number-restored bath is phenomenological. "
    "Discrete changes between cooled snapshots do not establish exponential decay."
)
DIAGNOSTICS = (
    "Linear density ramp from rho0, equal holds and fixed-N descent. "
    "All ramps share the same 1% white amplitude noise and weak commensurate "
    "triad near 2.08 inverse angstroms. Pressure is the relaxed branch estimate "
    "(mu*N-E)/V, not an imposed or coexistence pressure. psi is areal number "
    "amplitude. S_k = |dv FFT(|psi|^2)|^2/N is unshifted with zero DC and "
    "bragg_peak = max S_k/N. h6 weights the sixth angular moment by six times "
    "the weakest sector fraction in a ±10% shell about k_peak. ring_modes "
    "is (sum S)^2/sum(S^2) within 0.30 of k=2. Periodic Delaunay bonds supply "
    "global psi6 and mean local magnitude. f_s averages symmetric relaxed twist "
    "energy curvatures in x and y. twisted_psi axes follow ramp, direction, "
    "sign (-,+), x, y. current_x is the odd spectral current divided by uniform "
    "rigid flow. Its mean checks the x stiffness. Grid-scale oscillations give a "
    "nonzero range of y-averaged currents across x (current_x_slice_range). "
    "Local reversals and flow paths are unresolved on this grid. "
    "All excesses are relative to the longest ramp. T=0 uses pure Strang steps. "
    "Finite T uses projected SPGPE with initial mu, gamma0*(T/T_lambda)^4 and "
    "restoration of the initial N after each bath interval. Each interval has "
    "substeps fine steps. f_s_effective measures x stiffness by a fixed-density "
    "phase solve on harmonic faces. inherent_psi is a separately cooled copy "
    "of each sample (fixed-N descent with 180 fs preconditioner and 1e-10 eV "
    "residual target), never used to advance time. The reported rate is the negative "
    "slope of log(inherent excess / initial excess) versus time through zero. "
    "No estimate for unconverged cooling, nonpositive excess, net drop <=1% or nonnegative slope. "
    "The inverse rate extrapolates well beyond the observed window. CS-LWM and "
    "the baseline share four 48 fs amplitude-and-phase training movies and one "
    "fresh phase-only acoustic test excitation on the same glass. The test shares "
    "the first 48 fs of sample times and extends to 1536 fs. No new quench is "
    "tested. cs_ comparison rows follow fine oracle, CS-LWM and dissipative "
    "baseline. Timings are per-movie medians on one CPU thread in complex128 "
    "after two warm-up output steps, cycling the order of methods across trials. "
    "They include encoding and every decoded "
    "frame and exclude training and analysis. Both Strang maps cache dispersion. "
    "The untrained isometric encoder retains all carriers. Compare with both the "
    "same-step oracle and a time-independent prediction from the initial density."
)


def generate(folder: Path = HERE):
    torch.set_num_threads(1)
    # 16 by 9 rectangular two-site cells, close to the favored crystal spacing.
    shape = (120, 120)
    a = 4 * math.pi / (math.sqrt(3) * 2.08)
    dx = (16 * a / shape[0], 4 * math.pi / 2.08 * 9 / shape[1])
    oracle = SupersolidOTGPE(shape, dx, slab_thickness=6.0)
    target, twist, seed = 1.93 * RHO0, 0.05, 0
    model = dict(
        shape=shape,
        dx=dx,
        slab_thickness=oracle.slab_thickness,
        c4=oracle.c4,
        c6=oracle.c6,
        rho0=RHO0,
        rho_target=target,
        twist_rad=twist,
        seed=seed,
    )
    quench = dict(
        quench_times_fs=(0.0, 200.0, 800.0, 2400.0, 4800.0),
        hold_time_fs=2800.0,
        dt_fs=8.0,
        gamma=0.08,
        noise_amplitude=0.01,
        triad_amplitude=0.00022,
        relax_steps=2500,
        relax_dt_fs=180.0,
        tol=1e-10,
        twist_steps=300,
    )
    bath = dict(
        temperatures_k=(0.0, 0.05, 0.30, 0.80),
        steps=400,
        dt_fs=6.0,
        substeps=5,
        stride=40,
        seed=0,
        gamma0=8.0,
        cutoff_inv_a=2.5,
        inherent_steps=2500,
        phase_steps=300,
    )
    print("Running density ramps and paired x/y twists", flush=True)
    rows = sweep_quench_rates(oracle, target, seed=seed, twist_rad=twist, **quench)
    glass = rows[0]["psi"]
    arrays = {
        key: torch.stack([r.pop(key) for r in rows]).numpy()
        for key in ("psi", "S_k", "current_x", "twisted_psi")
    }
    for i, row in enumerate(rows):
        for key in ("centroids", "coordination"):
            arrays[f"{key}_{i}"] = row.pop(key).numpy()
        print(
            f"{row['quench_time_fs']:5g} fs  psi6 {row['psi6']:.4f}  h6 {row['h6']:.4f}  "
            f"defects {row['defect_fraction']:.4f}  f_s {row['f_s']:.6f}",
            flush=True,
        )

    print("Running free and thermal trajectories", flush=True)
    runs = simulate_superglass_lifetime(oracle, glass, rows[-1]["energy_per_atom_k"], **bath)
    arrays["lifetime_psi"] = torch.stack([r.pop("psi") for r in runs]).numpy()
    arrays["inherent_psi"] = torch.stack([r.pop("inherent_psi") for r in runs]).numpy()
    for run in runs:
        print(
            f"{run['temperature_k']:.2f} K  tau_fs {run['tau_relax_fs']}  "
            f"cooled excess {run['samples'][-1]['inherent_excess_k']:.6f} K/atom",
            flush=True,
        )

    print("Fitting and timing the held-out rollout", flush=True)
    cs = benchmark_superglass_cslwm(oracle, glass, repeats=8)
    arrays.update({f"cs_{key}": v for key, v in cs.pop("arrays").items()})
    print(f"CS-LWM speedup {cs['speedup']:.2f}x, norm drift {cs['latent_norm_drift']:.3g}")
    report = dict(
        caveat=CAVEAT,
        diagnostics=DIAGNOSTICS,
        model=model,
        units="Angstrom, fs, eV, bar, K. Bulk density in Å⁻³, areal density in Å⁻², energy per atom in K.",
        protocols=dict(quench=quench, lifetime=bath),
        sweep=rows,
        lifetime=runs,
        cslwm=cs,
    )
    _write_archive(folder, report, arrays)


def _write_archive(folder, report, arrays):
    canonical = json.dumps(report, sort_keys=True, allow_nan=False).encode()
    arrays["report_sha256"] = np.frombuffer(hashlib.sha256(canonical).digest(), dtype=np.uint8)
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / "superglass_quench_snapshots.npz"
    np.savez_compressed(archive, **arrays)
    report["sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
    path = folder / "superglass_quench_benchmark.json"
    path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8"
    )
    print(f"Wrote {path} and {archive}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    generate(parser.parse_args().output_dir)
