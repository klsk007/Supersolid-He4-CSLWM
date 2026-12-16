"""Regenerate the CPU ³He blockade study, its protocol and lossless snapshots."""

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
    HE3_MASS_AMU,
    RHO0,
    CoupledSupersolidHe3Oracle,
    SupersolidOTGPE,
    benchmark_he3_gb_cslwm,
    build_bicrystal_grain_boundary,
    scan_gb_binding_landscape,
    simulate_realtime_he3_capture,
    sweep_he3_blockade,
    sweep_thermal_unbinding,
)
from pxd_md_world.superfluid.he3_gb_blockade import (  # noqa: E402
    _ReferencedSlab,
    _current,
    _masks,
)


def collect(arrays, name, results):
    """Keep scalars and short lists in JSON and tensors losslessly in NPZ."""
    record = {}
    for key, value in results.items():
        if isinstance(value, torch.Tensor):
            arrays[f"{name}_{key}"] = value.detach().cpu().numpy()
        else:
            record[key] = value
    return record


@torch.no_grad()
def stationarity_control(coupled, report, arrays):
    """Freeze one site set so the three field solves probe the same Hamiltonian."""
    slab = coupled.oracle
    b = report["blockade"]
    twist, count = b["twist"], b["counts"][-1]
    target, cap = 1e-11, 2400

    def residual(field, sites, angle):
        potential = coupled.impurity_potential(sites)
        state = _ReferencedSlab(slab, potential, field, (angle, 0.0))
        return float(state.residual.norm() / field.norm())

    for name in ("blockade", "longer"):
        fields = torch.from_numpy(arrays[f"{name}_twisted_fields"][-1])
        sites = torch.from_numpy(arrays[f"{name}_twisted_positions"][:, -count:])
        report[name]["loaded_residual_ev"] = [
            residual(f, p, a) for f, p, a in zip(fields, sites, (-twist, twist))
        ]

    frozen = torch.from_numpy(arrays["blockade_positions"])
    prepared = torch.from_numpy(arrays["blockade_twisted_fields"][-1, 1])
    potential = coupled.impurity_potential(frozen)
    density = float(prepared.abs().square().mean()) / slab.slab_thickness

    def solve(start, angle):
        options = dict(steps=cap, dt_fs=b["dt_fs"], phase_twist=(angle, 0.0))
        state, _ = coupled.relax_coupled(start, frozen, **options)
        # Recenter the energy for a second pass without changing the gradient or tolerance.
        local = _ReferencedSlab(slab, potential, state, options["phase_twist"])
        return local.relax_ground_state(density, psi=state, tol=target, **options)

    base = solve(prepared.abs(), 0.0)
    angles = (0.0, -twist, twist)
    states = torch.stack([base, *(solve(base, angle) for angle in angles[1:])])
    residuals = [residual(f, frozen, a) for f, a in zip(states, angles)]
    if max(residuals) > target:
        raise RuntimeError(f"Unconverged frozen-site control: {residuals}")
    mean = base.abs().square().mean()
    current = 0.5 * sum(_current(slab, f, a, mean) for f, a in zip(states[1:], angles[1:]))
    core, bulk = _masks(slab, b["core_half_width"])
    rho = prepared.abs().square()
    arrays["fixed_fields"] = states.numpy()
    arrays["fixed_current_x"] = current.numpy()
    report["fixed"] = dict(
        protocol="M=12 fields at zero, negative and positive twist, with sites frozen at the "
        "160-step positive-twist coordinates. Start at the prepared modulus, then initialize "
        "both twists from the same zero-twist solution. Each solve has two passes, the second "
        "using analytically referenced energies. The residual is ||Hψ−μψ||/||ψ||. "
        "Mobile-run residuals use negative then positive twist. Current masks track the "
        "original planes even when the density rearranges. Stationarity is field-only.",
        steps_per_pass=cap,
        tolerance_ev=target,
        residual_ev=residuals,
        relative_density_change=float((base.abs().square() - rho).norm() / rho.norm()),
        force_max_ev_a=float(coupled.forces(base, frozen).norm(dim=1).max()),
        j_gb=float(current[:, core].mean()),
        j_bulk=float(current[:, bulk].mean()),
        f_s_parallel=float(current.mean()),
    )
    print(report["fixed"], flush=True)


def main():
    torch.set_num_threads(1)
    a = 2 * math.pi / math.sqrt(3)
    length = math.sqrt(13) * a
    # Two coincidence cells along the flow allow six separated sites per plane.
    shape = (80, 128)
    model = dict(
        shape=shape,
        dx=(2 * length / shape[0], 2 * math.sqrt(3) * length / shape[1]),
        slab_thickness=1.0,
        c4=0.18,
        c6=0.0,
    )
    coupling = dict(
        impurity_strength=0.003, impurity_width=0.80, pair_depth=0.0001, pair_distance=2.1
    )
    slab = SupersolidOTGPE(**model)
    coupled = CoupledSupersolidHe3Oracle(slab, **coupling)
    tilt_deg = math.degrees(math.atan(math.sqrt(3) / 7))
    density = 2.5 * RHO0
    relax_steps = 500
    twist = 0.05
    print("Relaxing the tilt bicrystal and a defect-free grain", flush=True)
    grain = build_bicrystal_grain_boundary(
        slab, density, tilt_deg=tilt_deg, relax_steps=relax_steps, twist=twist
    )
    psi = (grain["rho"] * slab.slab_thickness).sqrt().to(torch.complex128)
    arrays = {}
    report = dict(
        schema=2,
        torch_version=str(torch.__version__),
        threads=1,
        units="Å, fs, eV, amu, K, bar. Mean density in Å^-3, |psi|² and density samples in "
        "Å^-2, twists in radians, currents in rigid-response units, momenta in amu Å/fs.",
        scope="A mesoscopic mean-field ⁴He functional coupled to classical mobile excluded-volume "
        "³He impurities. Many-body PIMC predicts zero bulk superfluid fraction in defect-free "
        "hcp ⁴He (Phys. Rev. Lett. 96, 105301). This finite periodic slab omits ³He "
        "fermionic quantum exchange. Its clean pressure is the model proxy (mu N - E)/V. "
        "High imposed loadings, one crystal and a short bath sweep cannot establish dilute "
        "isotope thermodynamics or an equilibrium melting temperature.",
        model=model,
        coupling=coupling,
        he3_mass_amu=HE3_MASS_AMU,
        tilt_deg=tilt_deg,
        mean_density=density,
        he4_number=density * slab.volume,
        pressure_bar=grain["pressure_bar"],
        relax_steps=relax_steps,
    )

    def experiment(name, function, **options):
        print(f"Running {name}", flush=True)
        result = function(coupled, psi, **options)
        report[name] = options | collect(arrays, name, result)
        print(report[name], flush=True)

    experiment(
        "binding",
        scan_gb_binding_landscape,
        y_samples=64,
        relax_steps=100,
        dt_fs=120.0,
        radius_a=1.5 * a,
        core_half_width=0.4,
    )
    report["binding"]["reference"] = (
        "Core minimum minus grain-interior minimum on one line at x chosen for low "
        "frozen insertion cost on the first mirror plane. Relax at fixed number inside "
        "the disk, holding the far field at the clean solution. Screened controls locally "
        "relax the best frozen grid site per region (core, flank, interior). Neither "
        "comparison establishes the global minimum or an equilibrium binding free energy."
    )
    experiment(
        "blockade",
        sweep_he3_blockade,
        counts=(0, 2, 4, 6, 8, 12),
        twist=twist,
        f_s_bulk=grain["f_s_bulk"],
        core_half_width=0.4,
        relax_steps=160,
        dt_fs=120.0,
    )
    report["blockade"]["response"] = (
        "Odd current from ± twists with equal initial x registry on both interfaces. "
        "Spatial mean estimates a finite-iteration response. Blockade is relative to "
        "the excess over a single grain. Sites can move off the planes and extended "
        "descent can rearrange the crystal. No stationary-state convergence is assumed."
    )
    experiment(
        "longer",
        sweep_he3_blockade,
        counts=(0, 12),
        twist=twist,
        f_s_bulk=grain["f_s_bulk"],
        core_half_width=0.4,
        relax_steps=320,
        dt_fs=120.0,
    )
    report["longer"]["response"] = report["blockade"]["response"]
    stationarity_control(coupled, report, arrays)
    experiment(
        "capture",
        simulate_realtime_he3_capture,
        steps=1350,
        dt_fs=4.0,
        stride=15,
        offset_a=0.85,
        twist=twist,
        relax_steps=120,
        core_half_width=0.4,
    )
    report["capture"]["protocol"] = (
        "Sudden release from rest into clean counter-twisted fields. Current is odd in "
        "twist. The saved particle path and relative drifts refer to the positive twist."
    )
    experiment(
        "thermal",
        sweep_thermal_unbinding,
        temperatures_k=(0.05, 0.25, 0.60, 1.20),
        count=8,
        steps=320,
        dt_fs=20.0,
        substeps=4,
        sample_count=8,
        seed=17,
        gamma0=0.01,
        drag_per_fs=0.0003,
        occupancy_half_width=0.9,
        core_half_width=0.4,
        relax_steps=120,
        twist=twist,
        phase_steps=800,
    )
    report["thermal"]["protocol"] = (
        "One trajectory per temperature, paired Maxwell velocities and SPGPE/Langevin "
        "noise. Averages over the second half. The grand-canonical field exchanges "
        "particles with the bath. The phase-only fixed-density lattice response can rise "
        "as density rises and order falls. It does not measure superfluid recovery."
    )
    print("Training and timing held-out coupled rollouts", flush=True)
    trained = benchmark_he3_gb_cslwm(coupled, psi, repeats=8, evaluation_seed=20261216)
    report["surrogate"] = trained["metrics"]
    report["surrogate"]["protocol"] = (
        "Four training starts and one fresh independent draw of positions, momenta and "
        "weak field noise on the same crystal. Training and evaluation overlap in elapsed "
        "time up to 36 fs. The original fifth draw had been examined during development. "
        "Fine oracle, CS-LWM, unconstrained CNN and macro-step oracle at common output times. "
        "One latent or macro step per six fine steps. All Fourier carriers retained. "
        "Warmed median inference times rotate solver order, include encoding and all frame "
        "decodes, exclude fitting. Force errors use interval impulses per Cartesian component."
    )
    collect(arrays, "surrogate", trained["snapshots"])
    print(report["surrogate"], flush=True)

    # Hash all JSON fields other than the digest of the archive itself.
    canonical = json.dumps(report, sort_keys=True, allow_nan=False).encode()
    arrays["report_sha256"] = np.frombuffer(hashlib.sha256(canonical).digest(), dtype=np.uint8)
    archive = HERE / "he3_gb_blockade_snapshots.npz"
    np.savez_compressed(archive, **arrays)
    report["sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
    path = HERE / "he3_gb_blockade_benchmark.json"
    path.write_text(
        json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(path, archive, sep="\n")


if __name__ == "__main__":
    main()
