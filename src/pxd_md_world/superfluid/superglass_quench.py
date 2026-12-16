"""Density quenches, structural arrest and twist stiffness in a periodic helium slab.

This 2D mean-field model probes disorder and stiffness. High local bond
order can also indicate a polycrystal. The coherent crystal here can carry
current. In 3D helium-4, many-body PIMC found an insulating ideal hcp crystal
and a superfluid disordered state under a simulated quench (Boninsegni et
al., Phys. Rev. Lett. 96, 105301, 2006).

Grid axes are x, y. Densities supplied to the oracle are bulk densities
in Å⁻³, |psi|² is areal, time is in fs and reported energies per atom in K.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
from scipy.spatial import Delaunay
from torch import Tensor
from torch.fft import fft2, ifft2

from ..units import KB_EV_PER_K
from ._superglass_cslwm import benchmark_superglass_cslwm
from .he3_gb_blockade import _phase_response
from .oracle_ot_gpe import HBAR_EV_FS, KINETIC_EV_A2, RHO0
from .spgpe_thermostat import SPGPEThermostat
from .supersolid import SupersolidOTGPE

__all__ = [
    "benchmark_superglass_cslwm",
    "bond_orientational_order",
    "detect_droplet_centroids",
    "quench_protocol",
    "simulate_superglass_lifetime",
    "sweep_quench_rates",
]


def _pair(value, ref):
    pair = torch.as_tensor(value, device=ref.device, dtype=torch.float64)
    if pair.ndim == 0:
        pair = pair.repeat(2)
    if pair.shape != (2,) or not (torch.isfinite(pair) & (pair > 0)).all():
        raise ValueError("Expected two positive finite lengths")
    return pair


@torch.no_grad()
def detect_droplet_centroids(rho: Tensor, dx: float | Sequence[float]) -> Tensor:
    """Locate above-mean eight-neighbour maxima, in Å modulo the periodic box.

    Break ties consistently on half-grid peaks. Refine each coordinate
    with a three-point parabola through the peak and its two neighbours.
    """
    rho = torch.as_tensor(rho)
    if rho.ndim != 2 or min(rho.shape) < 3 or rho.is_complex() or not torch.isfinite(rho).all():
        raise ValueError("Expected a finite real 2D density on at least a 3x3 grid")
    rho = rho.double()
    spacing = _pair(dx, rho)
    peaks = rho > rho.mean()
    for delta in ((1, 0), (0, 1), (1, 1), (1, -1)):
        peaks &= rho > rho.roll(delta, (0, 1))
        peaks &= rho >= rho.roll(tuple(-d for d in delta), (0, 1))
    ij = peaks.nonzero()
    height = rho[peaks]
    offsets = []
    for axis in (0, 1):
        left, right = (rho.roll(i, axis)[peaks] for i in (1, -1))
        offsets.append(0.5 * (right - left) / ((height - left) + (height - right)))
    positions = (ij + torch.stack(offsets, dim=1)) * spacing
    lengths = spacing * spacing.new_tensor(rho.shape)
    wrapped = positions.remainder(lengths)
    # A tiny negative offset can round to exactly L in floating point.
    return torch.where(wrapped >= lengths, 0.0, wrapped)


@torch.no_grad()
def bond_orientational_order(centroids: Tensor, box: Sequence[float]) -> dict:
    """Periodic Delaunay coordination, local magnitudes and global |mean ψ₆|.

    Use bonds incident on the central copy of a 3×3 tiling, retaining
    distinct image bonds even in a narrow unit cell. Each site, irrespective
    of its degree, contributes equal weight to the complex global order.
    """
    points = torch.as_tensor(centroids, dtype=torch.float64)
    if points.ndim != 2 or points.size(1) != 2 or not torch.isfinite(points).all():
        raise ValueError("Expected finite (n, 2) centroid coordinates")
    lengths = _pair(box, points)
    n = len(points)
    if not n:
        return dict(
            psi6=0.0, local_psi6=points[:, 0], coordination=points[:, 0].long(), defect_fraction=0.0
        )
    xy = points.remainder(lengths).cpu().numpy()
    if len(np.unique(xy, axis=0)) != n:
        raise ValueError("Coincident periodic centroids")
    shifts = np.indices((3, 3)).reshape(2, -1).T - 1
    tiled = (xy + (shifts * lengths.cpu().numpy())[:, None]).reshape(-1, 2)
    ptr, col = Delaunay(tiled).vertex_neighbor_vertices
    # The block at offset 4 is the unshifted cell.
    ptr = ptr[4 * n : 5 * n + 1]
    z = np.diff(ptr)
    dr = tiled[col[ptr[0] : ptr[-1]]] - xy.repeat(z, axis=0)
    bonds = np.exp(6j * np.arctan2(dr[:, 1], dr[:, 0]))
    local = np.add.reduceat(bonds, ptr[:-1] - ptr[0]) / z
    return dict(
        psi6=float(abs(local.mean())),
        local_psi6=points.new_tensor(np.abs(local)),
        coordination=torch.as_tensor(z, device=points.device, dtype=torch.long),
        defect_fraction=float(np.mean(z != 6)),
    )


class _SlabIntegrator:
    """Single-channel interface between the fine oracle and SPGPEThermostat."""

    def __init__(self, oracle, substeps):
        self.oracle = oracle
        self.substeps = substeps
        self.shape, self.dv = oracle.shape, oracle.dv
        self.k = oracle.k[..., None, :]

    @property
    def hamiltonian(self):
        return self

    def dispersion(self):
        return self.oracle.kinetic[..., None, None] + 0j

    def mu_and_force(self, rho, positions):
        mu = self.oracle.chemical_potential_field(rho[..., 0].sqrt())
        return mu[..., None], None

    def step(self, z, positions, momenta, masses, dt_fs, *, wrap_positions):
        psi = z[..., 0]
        for _ in range(self.substeps):
            psi = self.oracle.step(psi, dt_fs / self.substeps)
        return psi[..., None], positions, momenta


@torch.no_grad()
def quench_protocol(
    oracle: SupersolidOTGPE,
    rho_init: float,
    rho_target: float,
    *,
    quench_time_fs: float,
    total_time_fs: float,
    dt_fs: float = 2.0,
    gamma: float = 0.08,
    seed: int = 0,
    noise_amplitude: float = 0.01,
    triad_amplitude: float = 0.0,
    relax_steps: int = 1200,
    relax_dt_fs: float = 180.0,
    tol: float = 1e-10,
) -> Tensor:
    """Return the fixed-number complex field after compression and relaxation.

    The density increases linearly from rho_init to rho_target. Normalize
    to its midpoint value before each damped split step, then to the exact
    target before descent. total_time_fs includes the ramp and the hold,
    excluding the numerical minimization. The optional weak symmetry-breaking
    triad selects a commensurate orientation near 2.08 Å⁻¹. All rates use
    identical initial perturbations, with no template applied during evolution.
    The damped local exponential freezes the interaction for one substep.
    At nonzero damping this is first-order accurate in dt, since density
    changes during the local evolution.
    """
    if not (
        0 < rho_init <= rho_target < math.inf and 0 <= quench_time_fs <= total_time_fs < math.inf
    ):
        raise ValueError("Expected positive densities and a ramp within the simulation time")
    if not (
        0 < dt_fs < math.inf
        and all(0 <= v < math.inf for v in (gamma, noise_amplitude, triad_amplitude))
    ):
        raise ValueError(
            "Expected positive time step and finite nonnegative damping and amplitudes"
        )
    rng = torch.Generator(device=oracle.k.device).manual_seed(seed)
    noise = torch.randn(oracle.shape, dtype=oracle.k.dtype, device=oracle.k.device, generator=rng)
    psi = 1 + triad_amplitude * _triad(oracle) if triad_amplitude else 1
    psi = psi + noise_amplitude * noise
    tau = -(1j + gamma) / HBAR_EV_FS
    half = torch.exp(0.5 * (tau * dt_fs) * oracle.kinetic)
    # Land on the kink exactly, including ramps shorter than one nominal step.
    for ramp, duration in ((True, quench_time_fs), (False, total_time_fs - quench_time_fs)):
        for i in range(math.ceil(duration / dt_fs)):
            t = i * dt_fs
            dt = min(dt_fs, duration - t)
            prop = half if dt == dt_fs else torch.exp(0.5 * (tau * dt) * oracle.kinetic)
            fraction = (t + dt / 2) / quench_time_fs if ramp else 1.0
            density = rho_init + fraction * (rho_target - rho_init)
            psi = psi * (math.sqrt(density * oracle.volume / oracle.dv) / psi.norm())
            psi = ifft2(prop * fft2(psi))
            psi = psi * torch.exp((tau * dt) * oracle.chemical_potential_field(psi))
            psi = ifft2(prop * fft2(psi))
    return oracle.relax_ground_state(
        rho_target, psi=psi, steps=relax_steps, dt_fs=relax_dt_fs, tol=tol
    )


def _triad(oracle):
    m, n = (
        max(1, round(float(length) * 2.08 * factor / (4 * math.pi)))
        for length, factor in zip(oracle.box, (math.sqrt(3), 1))
    )
    x, y = [
        torch.arange(size, dtype=oracle.k.dtype, device=oracle.k.device) * 2 * math.pi * freq / size
        for size, freq in zip(oracle.shape, (m, n))
    ]
    return 2 * x.cos()[:, None] * y.cos() + (2 * y).cos()


def _structure(oracle, psi):
    points = detect_droplet_centroids(psi.abs().square(), oracle.dx)
    bonds = bond_orientational_order(points, oracle.box)
    z = bonds["coordination"]
    return dict(
        **oracle.crystalline_observables(psi),
        centroids=points,
        coordination=z,
        n_droplets=len(points),
        n5=int((z == 5).sum()),
        n7=int((z == 7).sum()),
        psi6=bonds["psi6"],
        local_psi6=float(bonds["local_psi6"].mean()) if len(points) else 0.0,
        defect_fraction=bonds["defect_fraction"],
    )


def _twist_response(oracle, psi, twist, steps, dt_fs, tol):
    """Symmetric N-constrained energy curvature with both signed fields retained.

    As in SupersolidOTGPE.superfluid_fraction, subtract the rigid-envelope
    energy at each sign to cancel odd Nyquist terms. Evaluate the corresponding
    signed currents on exactly those solutions, in units of the rigid current.
    """
    rho = psi.abs().square()
    density = float(rho.mean()) / oracle.slab_thickness
    fractions, bounds, fields = [], [], []
    current = torch.zeros_like(rho)
    flux = []
    for axis in range(2):
        q = twist / oracle.box[axis]
        lowering = 0.0
        pair = []
        for sign in (-1, 1):
            angles = [0.0, 0.0]
            angles[axis] = sign * twist
            p = oracle.relax_ground_state(
                density, psi=psi, steps=steps, dt_fs=dt_fs, phase_twist=angles, tol=tol
            )
            pair.append(p)
            lowering += oracle.energy(psi, angles) - oracle.energy(p, angles)
            momentum = ifft2((oracle.k[..., axis] + sign * q) * fft2(p))
            contribution = sign * (p.conj() * momentum).real / (2 * q * rho.mean())
            flux.append(float(contribution.mean()))
            if axis == 0:
                current += contribution
        fields.append(torch.stack(pair))
        rigid = KINETIC_EV_A2 * oracle.dv * rho.sum() * q.square()
        fractions.append(float(1 - lowering / (2 * rigid)))
        profile = rho.mean(1 - axis) / rho.mean()
        bounds.append(float(1 / profile.reciprocal().mean()))
    # A descent from an unconverged zero-twist state contributes a spurious
    # energy gain divided by q². Cross-check against the odd current, which
    # measures the twist derivative independently of the reference energy.
    if not all(
        0 <= f <= b + 1e-3 and abs(f - sum(flux[2 * i : 2 * i + 2])) <= 1e-4
        for i, (f, b) in enumerate(zip(fractions, bounds))
    ):
        raise RuntimeError(
            "Twist outside physical bounds. Check relaxation convergence and grid resolution."
        )
    return dict(
        f_s_axes=fractions,
        f_s=sum(fractions) / 2,
        leggett_axes=bounds,
        leggett=sum(bounds) / 2,
        twisted_psi=torch.stack(fields),
        current_x=current,
        current_x_slice_range=float(current.mean(1).max() - current.mean(1).min()),
    )


@torch.no_grad()
def sweep_quench_rates(
    oracle: SupersolidOTGPE,
    rho_target: float,
    quench_times_fs: Sequence[float] = (0.0, 200.0, 800.0, 2400.0),
    *,
    rho_init: float = RHO0,
    hold_time_fs: float = 2800.0,
    twist_rad: float = 0.05,
    twist_steps: int = 400,
    relax_dt_fs: float = 180.0,
    tol: float = 1e-10,
    **quench_options,
) -> list[dict]:
    """Compare ramps with equal post-ramp hold and common initial noise.

    Return one record per requested time, in input order. Excess energies
    use the longest ramp as the reference. Check its structural order before
    interpreting it as a crystal. S_k is unshifted. twisted_psi is indexed
    by axis (x,y), sign (-,+) and grid position.
    """
    if (
        not len(quench_times_fs)
        or hold_time_fs < 0
        or not 0 < twist_rad < math.pi
        or twist_steps < 1
    ):
        raise ValueError("Expected ramp times, nonnegative hold and positive twist and iterations")
    rows = []
    ring = (oracle.k.norm(dim=-1) - 2).abs() <= 0.30
    for time in quench_times_fs:
        psi = quench_protocol(
            oracle,
            rho_init,
            rho_target,
            quench_time_fs=time,
            total_time_fs=time + hold_time_fs,
            relax_dt_fs=relax_dt_fs,
            tol=tol,
            **quench_options,
        )
        state = oracle.thermodynamic_state(psi)
        obs = _structure(oracle, psi)
        weights = obs["S_k"][ring]
        modes = float(weights.sum().square() / weights.square().sum()) if weights.any() else 0.0
        rows.append(
            dict(
                quench_time_fs=time,
                psi=psi,
                ring_modes=modes,
                energy_per_atom_k=state["energy_ev"] / (state["particle_number"] * KB_EV_PER_K),
                **{key: state[key] for key in ("mean_density", "pressure_bar", "particle_number")},
                **{
                    key: v
                    for key, v in obs.items()
                    if key not in ("rho_min_ratio", "rho_max_ratio")
                },
                **_twist_response(oracle, psi, twist_rad, twist_steps, relax_dt_fs, tol),
            )
        )
    reference = max(rows, key=lambda row: row["quench_time_fs"])["energy_per_atom_k"]
    for row in rows:
        row["excess_k"] = row["energy_per_atom_k"] - reference
    return rows


def _lifetime_sample(oracle, psi, reference, time, inherent_steps, phase_steps):
    """Measure a live sample and a separate estimate of its inherent structure."""
    rho = psi.abs().square()
    number = float(rho.sum() * oracle.dv)
    energy = float(oracle.energy(psi)) / (number * KB_EV_PER_K)
    response = _phase_response(oracle, rho, 0.05, phase_steps)
    minimum = oracle.relax_ground_state(
        number / oracle.volume, psi=psi, steps=inherent_steps, dt_fs=180.0
    )
    inherent_energy = float(oracle.energy(minimum)) / (number * KB_EV_PER_K)
    hpsi = (
        ifft2(oracle.kinetic * fft2(minimum)) + oracle.chemical_potential_field(minimum) * minimum
    )
    mu = (minimum.conj() * hpsi).real.sum() / minimum.abs().square().sum()
    row = dict(
        time_fs=time,
        particle_number=number,
        energy_per_atom_k=energy,
        excess_k=energy - reference,
        inherent_excess_k=inherent_energy - reference,
        inherent_residual_ev=float((hpsi - mu * minimum).norm() / minimum.norm()),
        f_s_effective=float(response.mean()),
    )
    for prefix, field in (("", psi), ("inherent_", minimum)):
        obs = _structure(oracle, field)
        for key in ("psi6", "local_psi6", "defect_fraction", "h6"):
            row[prefix + key] = obs[key]
    return row, minimum


def _decay_rate(samples):
    # Log-linear fit through the known initial value. A 1% net-change
    # resolution avoids reporting a lifetime for numerical residuals.
    if any(s["inherent_residual_ev"] > 1e-10 for s in samples):
        return 0.0
    t = np.array([s["time_fs"] for s in samples])
    x = np.array([s["inherent_excess_k"] for s in samples])
    if x.min() <= 0 or x[-1] >= 0.99 * x[0]:
        return 0.0
    return max(0.0, float(-(t @ np.log(x / x[0])) / (t @ t)))


@torch.no_grad()
def simulate_superglass_lifetime(
    oracle: SupersolidOTGPE,
    psi_glass: Tensor,
    e_crystal_per_atom: float,
    *,
    temperatures_k: Sequence[float] = (0.0, 0.05, 0.30, 0.80),
    steps: int = 600,
    dt_fs: float = 6.0,
    substeps: int = 5,
    stride: int = 60,
    seed: int = 17,
    gamma0: float = 8.0,
    cutoff_inv_a: float = 2.5,
    inherent_steps: int = 200,
    phase_steps: int = 250,
) -> list[dict]:
    """Compare Hamiltonian arrest and projected SPGPE at the same filling.

    e_crystal_per_atom is in kelvin. Each outer bath interval contains
    substeps Strang steps of dt_fs each. Only the finite-temperature bath
    is projected back to the original N. The T=0 path uses the unaltered
    symplectic map with no normalization. Each bath sees the same noise seed.

    Return a record per temperature with raw psi, independently cooled
    inherent_psi and corresponding sample diagnostics. The effective x
    stiffness is the phase-only response of each instantaneous density.
    Fit a finite-window exponential to positive *inherent* excess energies
    to separate structural changes from thermal excitation. tau_relax_fs
    is None without a resolved decline (more than 1%) or if any cooling
    residual exceeds 1e-10 eV. This is an extrapolated slope statistic.
    Inspect the trace for discrete jumps before interpreting it.
    """
    if (
        not len(temperatures_k)
        or min(steps, stride, substeps, inherent_steps, phase_steps) < 1
        or not 0 < dt_fs < math.inf
        or not math.isfinite(e_crystal_per_atom)
    ):
        raise ValueError(
            "Expected temperatures, positive steps, stride, dt and finite reference energy"
        )
    if (
        psi_glass.shape != oracle.shape
        or not torch.isfinite(psi_glass).all()
        or not psi_glass.any()
    ):
        raise ValueError("Expected a finite nonempty glass on the oracle grid")
    initial = psi_glass.to(oracle.kinetic + 0j)
    state = oracle.thermodynamic_state(initial)
    norm = initial.norm()
    empty = (oracle.k.new_empty(0, 2), oracle.k.new_empty(0, 2), oracle.k.new_empty(0))
    integrator = _SlabIntegrator(oracle, substeps)
    results = []
    for temp in temperatures_k:
        bath = SPGPEThermostat(
            integrator, temp, gamma0=gamma0, mu_ev=state["mu_ev"], cutoff_inv_a=cutoff_inv_a
        )
        generator = torch.Generator(device=initial.device).manual_seed(seed)
        psi = initial
        path, cooled, samples = [], [], []
        for i in range(steps + 1):
            if i:
                z, _, _ = bath.step(psi[..., None], *empty, dt_fs * substeps, generator=generator)
                psi = z[..., 0]
                if bath.gamma:
                    psi = psi * (norm / psi.norm())
            if i % stride == 0 or i == steps:
                row, minimum = _lifetime_sample(
                    oracle,
                    psi,
                    e_crystal_per_atom,
                    i * dt_fs * substeps,
                    inherent_steps,
                    phase_steps,
                )
                path.append(psi)
                cooled.append(minimum)
                samples.append(row)
        number = np.array([s["particle_number"] for s in samples])
        energy = number * [s["energy_per_atom_k"] for s in samples]
        rate = _decay_rate(samples)
        results.append(
            dict(
                temperature_k=temp,
                samples=samples,
                psi=torch.stack(path),
                inherent_psi=torch.stack(cooled),
                rate_per_fs=rate,
                tau_relax_fs=1 / rate if rate else None,
                max_norm_drift=float(np.abs(number / number[0] - 1).max()),
                max_energy_drift=float(
                    np.max(np.abs(energy - energy[0])) / max(abs(energy[0]), np.finfo(float).tiny)
                ),
            )
        )
    return results
