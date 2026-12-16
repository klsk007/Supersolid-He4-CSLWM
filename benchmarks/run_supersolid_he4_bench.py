"""Generate the seeded 4He slab sweep and real-time trajectories on one CPU thread."""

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

from pxd_md_world.superfluid import RHO0, SupersolidOTGPE  # noqa: E402
from pxd_md_world.units import KB_EV_PER_K  # noqa: E402

RATIOS = (
    1.0,
    1.06,
    1.10,
    1.13,
    1.15,
    1.156,
    1.16,
    1.20,
    1.30,
    1.40,
    1.50,
    1.65,
    1.83,
    1.88,
    1.93,
    2.00,
    2.30,
    2.75,
)
TWIST = 0.05
SEED = 17
CAVEAT = (
    "This single-order-parameter nonlocal TD-DFT models roton-softening mean-field "
    "supersolidity, also relevant to soft-core and dipolar quantum fluids. Many-body PIMC "
    "does not support bulk superflow in ideal defect-free hcp helium-4. Flow can occur "
    "along dislocations or grain boundaries. Pc denotes loss of linear stability of the "
    "uniform branch. Seeded, fixed-density minima need not be global equilibrium states. "
    "The pressure_bar field gives the relaxed (mu*N-E)/V and can become negative at the jump. "
    "The uniform_pressure_bar field labels the imposed density. Negative branch values "
    "are relative to the uniform rho0 reference. Neither the spinodal nor the jump "
    "is a Maxwell construction or an experimental freezing pressure. The finite periodic "
    "grid and imposed lattice spacing constrain the order. The phase names use thresholds "
    "on twist stiffness and Bragg order. The effective mass is 4.002602 amu (SVP calibration)."
)


def uniform_field(model, density):
    return torch.full(
        model.shape, math.sqrt(density * model.slab_thickness), dtype=torch.complex128
    )


def spinodal(model):
    """Bisect the first zero crossing of the uniform roton stiffness."""
    lo, hi = RHO0, 1.3 * RHO0
    if model.roton_gap(lo)[2] or not model.roton_gap(hi)[2]:
        raise ValueError("The calibration does not bracket a roton instability")
    for _ in range(48):
        mid = (lo + hi) / 2
        if model.roton_gap(mid)[2]:
            hi = mid
        else:
            lo = mid
    pressure = model.thermodynamic_state(uniform_field(model, lo))["pressure_bar"]
    return dict(
        mean_density=lo,
        density_ratio=lo / RHO0,
        pressure_bar=pressure,
        k_rot=model.roton_gap(lo)[0],
    )


def flow_map(model, field, density):
    """Odd part of the x current, cancelling twist-independent Nyquist currents."""
    q = TWIST / model.box[0]
    response = 0.0
    for sign in (-1, 1):
        psi = model.relax_ground_state(
            density, psi=field, phase_twist=(sign * TWIST, 0.0), tol=1e-11
        )
        momentum = torch.fft.ifft2((model.k[..., 0] + sign * q) * torch.fft.fft2(psi))
        response += sign * (psi.conj() * momentum).real
    return response / (2 * q * field.abs().square().mean())


def sweep(model, archive):
    rows, fields, structure, currents, curves = [], [], [], [], []
    k = torch.linspace(0, 3.6, 1801, dtype=torch.float64)
    for ratio in RATIOS:
        density = ratio * RHO0
        uniform = uniform_field(model, density)
        field = model.relax_ground_state(density, seed=SEED, tol=1e-11)
        # Compare the analytic uniform stationary solution at the same N.
        # Prefer the exact solution for energy ties within FFT round-off to
        # avoid assigning angular order to the infinitesimal seed remnant.
        e_uniform, e_relaxed = float(model.energy(uniform)), float(model.energy(field))
        if e_uniform <= e_relaxed or math.isclose(e_uniform, e_relaxed, rel_tol=1e-13):
            field = uniform
        state = model.thermodynamic_state(field)
        crystal = model.crystalline_observables(field)
        structure.append(crystal.pop("S_k"))
        flow = model.superfluid_fraction(field, twist=TWIST)
        phase = "superfluid"
        if crystal["contrast"] > 0.25 and crystal["bragg_peak"] > 0.01 and crystal["h6"] > 0.8:
            phase = "supersolid" if flow["f_s"] > 0.10 else "deep_solid"
        k_rot, gap, unstable = model.roton_gap(density)
        rows.append(
            dict(
                density_ratio=ratio,
                **state,
                mu_k=state["mu_ev"] / KB_EV_PER_K,
                uniform_pressure_bar=model.thermodynamic_state(uniform)["pressure_bar"],
                k_rot=k_rot,
                roton_gap_k=gap,
                unstable=unstable,
                **crystal,
                **flow,
                phase=phase,
            )
        )
        curves.append(model.bogoliubov_spectrum(k, density) / KB_EV_PER_K)
        currents.append(flow_map(model, field, density))
        fields.append(field)
        print(
            f"{ratio:5.3f}  {state['pressure_bar']:8.3f} bar  "
            f"gap {gap:5.2f} K  f_s {flow['f_s']:.5f}  {phase}",
            flush=True,
        )
    stack = torch.stack(fields)
    archive.update(
        rho=stack.abs().square().numpy() / model.slab_thickness,
        phase=stack.angle().numpy(),
        current_x=torch.stack(currents).numpy(),
        S_k=torch.stack(structure).numpy(),
        k=k.numpy(),
        dispersion_k=torch.stack(curves).numpy(),
    )
    return rows, fields


def order(model, psi):
    obs = model.crystalline_observables(psi)
    return dict(
        contrast=obs["contrast"],
        bragg_peak=obs["bragg_peak"],
        h6=obs["h6"],
        k_peak=obs["k_peak"],
        coherence=float(psi.mean().abs().square() / psi.abs().square().mean()),
    )


def trajectory(model, initial, *, steps, dt_fs, stride):
    fields = model.rollout(initial, steps, dt_fs, stride=stride)
    rows = []
    for i, psi in enumerate(fields):
        rows.append(
            dict(
                time_fs=min(steps, stride * i) * dt_fs,
                energy_ev=float(model.energy(psi)),
                particle_number=float(model.dv * psi.abs().square().sum()),
                **order(model, psi),
            )
        )
    return rows, fields


def thermal_sweep(model, initial, *, steps, dt_fs, gamma_0):
    """Common noise seed across T. Average over the final fifth of each run."""
    mu = model.thermodynamic_state(initial)["mu_ev"]
    rows = []
    for temperature in (0.05, 0.5, 1.5, 2.5):
        generator = torch.Generator().manual_seed(SEED)
        psi = initial
        samples = []
        for i in range(1, steps + 1):
            psi = model.step_spgpe(
                psi, dt_fs, temperature, mu, gamma_0=gamma_0, generator=generator
            )
            if i > 0.8 * steps and i % 10 == 0:
                samples.append(
                    dict(
                        particle_number=float(model.dv * psi.abs().square().sum()),
                        **order(model, psi),
                    )
                )
        averages = {key: float(np.mean([s[key] for s in samples])) for key in samples[0]}
        rows.append(dict(temperature_k=temperature, **averages))
        print(
            f"{temperature:4.2f} K  S_max/N {averages['bragg_peak']:.5f}  "
            f"coherence {averages['coherence']:.5f}",
            flush=True,
        )
    return rows


@torch.no_grad()
def generate(folder):
    torch.set_num_threads(1)
    # Six periods in x, three rectangular two-site cells in y, |G| = 2 Å^-1.
    a = 2 * math.pi / math.sqrt(3)
    # Resolve the local current through the narrow channels of the deepest crystal.
    model = SupersolidOTGPE((120, 120), (a / 20, math.sqrt(3) * a / 40), slab_thickness=6.0)
    archive = {}
    rows, fields = sweep(model, archive)
    index = RATIOS.index(1.83)
    ground = fields[index]
    protocols = {
        "stability": dict(steps=2000, dt_fs=1.5, stride=20),
        "quench": dict(steps=4800, dt_fs=1.25, stride=80),
        "thermal": dict(steps=1200, dt_fs=2.5, gamma_0=0.02),
    }
    stability, _ = trajectory(model, ground, **protocols["stability"])
    # Sudden density increase of the uniform branch, no imposed crystalline modes.
    noise = torch.randn(
        model.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(SEED)
    )
    initial = 1 + 1e-3 * noise
    initial = initial * (ground.norm() / initial.norm())
    quench, frames = trajectory(model, initial.to(torch.complex128), **protocols["quench"])
    archive["quench_rho"] = frames.abs().square().numpy() / model.slab_thickness
    archive["quench_time_fs"] = np.array([r["time_fs"] for r in quench])
    thermal = thermal_sweep(model, ground, **protocols["thermal"])

    folder.mkdir(parents=True, exist_ok=True)
    snapshots = folder / "supersolid_he4_snapshots.npz"
    report = dict(
        caveat=CAVEAT,
        model=dict(
            shape=model.shape,
            dx=model.dx,
            slab_thickness=model.slab_thickness,
            rho0=RHO0,
            c4=model.c4,
            c6=model.c6,
            lattice_spacing=a,
            twist_rad=TWIST,
            seed=SEED,
            seed_amplitude=1e-3,
            dtype="float64/complex128",
        ),
        units="Å, fs, eV, bar, K. Bulk densities in Å^-3. c4 in eV Å^9 and c6 in eV Å^15.",
        critical=spinodal(model),
        sweep=rows,
        representative_index=index,
        protocols=protocols,
        stability=stability,
        quench=quench,
        thermal=thermal,
        diagnostics=(
            "Dispersion is the real part in K. S_k is in FFT order. current_x is normalized "
            "as [j(+theta)-j(-theta)] / (2 * rigid uniform current). "
            "Coherence is the zero-mode share |mean psi|² / mean rho_2D, distinct from stiffness. "
            "Quench starts with white amplitude noise at the representative density. Growth "
            "of a single Fourier component alone does not demonstrate a sixfold crystal. "
            "The finite-grid SPGPE bath uses fixed mu from the ground state and extrapolated "
            "T^4 damping above lambda. Thermal entries average every tenth step over the last "
            "20% of one trajectory per T with the same noise seed. The bath exchanges particles. "
            "The response measures finite-time degradation, not a melting point."
        ),
    )
    canonical = json.dumps(report, sort_keys=True, allow_nan=False).encode()
    archive["report_sha256"] = np.frombuffer(hashlib.sha256(canonical).digest(), dtype=np.uint8)
    np.savez_compressed(snapshots, **archive)
    report["snapshots_sha256"] = hashlib.sha256(snapshots.read_bytes()).hexdigest()
    target = folder / "supersolid_he4_benchmark.json"
    target.write_text(
        json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf8"
    )
    print(f"Wrote {target} and {snapshots}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    generate(parser.parse_args().output_dir)
