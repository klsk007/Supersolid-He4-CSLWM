"""Coupled, short-horizon CS-LWM comparison on a fixed bicrystal."""

from __future__ import annotations

import math
import statistics
import time

import torch
from torch import Tensor

from ..units import EV_PER_AMU_A2_TO_A_PER_FS2 as ACCEL
from .autoencoder import RotonAutoencoder
from .hamiltonian import LatentHamiltonian
from .integrator import DissipativeLatentBaseline, UnitarySymplecticIntegrator
from .oracle_ot_gpe import HBAR_EV_FS, KINETIC_EV_A2, impurity_kernel
from .supersolid_cslwm import _drift, _fit_hamiltonian


class _CoupledHamiltonian(LatentHamiltonian):
    """Shared spectral core and channel-density interaction on a rectangular torus."""

    def __init__(self, coupled, ae, density):
        o = coupled.oracle
        # LatentHamiltonian accepts one spacing. Convert its reciprocal axes
        # from the area-equivalent square mesh to the physical rectangle.
        dx = ae.scale * math.sqrt(o.dv)
        super().__init__(
            ae.coarse_shape,
            dx,
            scale=ae.scale,
            slab_thickness=o.slab_thickness,
            g3=0,
            pair_depth=0,
        )
        self.requires_grad_(False)
        self.box.copy_(o.box)
        scale = math.sqrt(o.dv) / o.k.new_tensor(o.dx)
        self.q.mul_(scale)
        self.k.mul_(scale)
        self.kinetic.copy_(KINETIC_EV_A2 * self.k.square().sum(-1))
        self.reference[0] = density
        self.core.copy_(
            impurity_kernel(self.q, dx, coupled.impurity_strength, coupled.impurity_width)
        )
        self._pairs = coupled._pairs

    def potential(self, rho, positions):
        return super().potential(rho, positions) + self._pairs(positions)[0]

    def mu_and_force(self, rho, positions):
        # Closed-form derivatives for the frozen model (no channel corrections).
        modes = torch.fft.fft2(rho.sum(-1) - self.reference.sum())
        spectrum = self.core[..., None] * torch.exp(-1j * (self.q @ positions.T))
        mu = torch.fft.ifft2(self.kernel * modes + spectrum.sum(-1)).real
        weights = -(modes.conj()[..., None] * spectrum).imag
        force = weights.flatten(0, 1).T @ self.q.flatten(0, 1) * (self.dv / modes.numel())
        return mu[..., None].expand_as(rho), force + self._pairs(positions)[1]


def _fit_coupled(h, z, positions, dt):
    """Fit real carrier dispersions and a shared density kernel on coupled movies."""
    # Regress the intrinsic field Hamiltonian after removing the known
    # particle-mesh term iℏ dz/dt = ... + V(R)z. Apply opposite corrections to
    # each pair of endpoints, preserving the midpoint used in the regression.
    midpoint = ((positions[:, :-1] + positions[:, 1:]) / 2).flatten(0, 1)
    v = torch.stack([h.impurity_potential(r) for r in midpoint])
    a, b = z[:, :-1].flatten(0, 1), z[:, 1:].flatten(0, 1)
    correction = (-0.25j * dt / HBAR_EV_FS) * v * (a + b)
    _fit_hamiltonian(h, torch.stack([a + correction, b - correction], 1), dt)


@torch.enable_grad()
def _fit_baseline(model, z, positions, momenta, masses, dt, epochs):
    """Train both CNN outputs on the same pairs, in units of their RMS increment."""
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    dz2 = z.diff(dim=1).abs().square().mean().clamp_min(1e-24)
    dp2 = momenta.diff(dim=1).square().mean().clamp_min(1e-24)
    for _ in range(epochs):
        for fields, path, p in zip(z, positions, momenta):
            loss = 0
            for i in range(len(fields) - 1):
                pred, _, kick = model(fields[i], path[i], p[i], masses, dt)
                loss += (pred - fields[i + 1]).abs().square().mean() / dz2
                loss += (kick - p[i + 1]).square().mean() / dp2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.requires_grad_(False).eval()


@torch.no_grad()
def benchmark_he3_gb_cslwm(
    coupled_oracle,
    psi_bicrystal: Tensor,
    *,
    steps: int = 48,
    epochs: int = 12,
    repeats: int = 3,
    dt_fs: float = 1.5,
    macro_factor: int = 6,
    seed: int = 47,
    evaluation_seed: int = 20261216,
) -> dict:
    """Train and time two latent predictors on the same CPU coupled trajectories.

    Use an exact isometric Fourier fold (all carriers retained) and fit a
    Hamiltonian for this particular crystal. One latent step spans macro_factor
    oracle steps. Timings include encoding and decoding every saved field,
    excluding training. Set one torch thread for small CPU grids.

    Snapshot rows are oracle, CS-LWM, unconstrained CNN and the same oracle
    taking one coarse step per output interval. Particle RMSEs
    are per Cartesian component. Forces are interval means from ΔP/(ACCEL Δt)
    for all methods. Number changes refer to the fine field for the oracle
    and latent fields for learned models, with no rollout renormalization.
    """
    from .he3_gb_blockade import HE3_MASS_AMU

    if min(steps, epochs, repeats, macro_factor) < 1 or not 0 < dt_fs < math.inf:
        raise ValueError("Use positive step, epoch and repeat counts and finite positive dt_fs")
    o = coupled_oracle.oracle
    if o.k.device.type != "cpu" or o.k.dtype != torch.float64:
        raise ValueError("The coupled benchmark requires a float64 CPU oracle")
    if coupled_oracle.impurity_strength == 0:
        raise ValueError("Relative force errors require nonzero impurity coupling")
    if seed == evaluation_seed:
        raise ValueError("Training and evaluation RNG seeds must differ")
    psi = psi_bicrystal.to(torch.complex128)
    dt = dt_fs * macro_factor
    masses = o.k.new_full((2,), HE3_MASS_AMU)
    rng = torch.Generator().manual_seed(seed)

    def initial(generator):
        # Independent draws of positions, velocities and weak field excursions.
        r = torch.rand((2, 2), dtype=o.k.dtype, generator=generator)
        r[:, 0] *= o.box[0]
        r[:, 1] = (r[:, 1] - 0.5) * 2 + o.box[1] * r.new_tensor([0.25, 0.75])
        p = masses[:, None] * 0.0002 * torch.randn(r.shape, dtype=r.dtype, generator=generator)
        noise = torch.randn(psi.shape, generator=generator, dtype=psi.dtype)
        field = psi * (1 + 0.005 * noise)
        return field * (psi.norm() / field.norm()), r, p

    def fine(state, n):
        return coupled_oracle.rollout(
            *state, masses, n * macro_factor, dt_fs, stride=macro_factor, wrap_positions=False
        )

    ae = RotonAutoencoder(o.shape, scale=2, depth=0)
    h = _CoupledHamiltonian(coupled_oracle, ae, psi.abs().square().mean())
    integrator = UnitarySymplecticIntegrator(h)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        baseline = DissipativeLatentBaseline(h, hidden=16)
    training_trajectories, training_steps = 4, 4
    movies = [fine(initial(rng), training_steps) for _ in range(training_trajectories)]
    fields, positions, momenta = (torch.stack(a) for a in zip(*movies))
    training_starts = dict(
        training_fields=fields[:, 0],
        training_positions=positions[:, 0],
        training_momenta=momenta[:, 0],
    )
    z = ae.encode(fields)
    _fit_coupled(h, z, positions, dt)
    _fit_baseline(baseline, z, positions, momenta, masses, dt, epochs)

    def predict(model, state, n):
        field, r, p = state
        path = [(ae.encode(field), r, p)]
        for _ in range(n):
            path.append(model(*path[-1], masses, dt, wrap_positions=False))
        latent, r, p = (torch.stack(a) for a in zip(*path))
        return ae.decode(latent), r, p, latent

    held = initial(torch.Generator().manual_seed(evaluation_seed))
    solvers = {
        "oracle": lambda n: fine(held, n),
        "cslwm": lambda n: predict(integrator, held, n),
        "baseline": lambda n: predict(baseline, held, n),
        "macro_oracle": lambda n: coupled_oracle.rollout(
            *held, masses, n, dt, wrap_positions=False
        ),
    }
    times = {name: [] for name in solvers}
    results = {}
    for solver in solvers.values():
        solver(2)
    names = list(solvers)
    for _ in range(repeats):
        for name in names:
            start = time.perf_counter()
            trajectory = solvers[name](steps)
            times[name].append(1000 * (time.perf_counter() - start))
            results[name] = trajectory
        names = names[1:] + names[:1]

    phase = torch.exp(1.37j * o.k.new_ones(()))
    rotated = predict(integrator, (phase * held[0], *held[1:]), steps)
    error = max(
        (a - (phase * b if b.is_complex() else b)).abs().max()
        for a, b in zip(rotated, results["cslwm"])
    )
    fields, positions, momenta = (torch.stack(a) for a in zip(*results.values()))
    drift = torch.stack(
        [
            _drift(fields[0]),
            _drift(results["cslwm"][3]),
            _drift(results["baseline"][3]),
            _drift(fields[3]),
        ]
    )
    forces = momenta.diff(dim=1) / (dt * ACCEL)
    force_error = (forces - forces[0]).square().mean((-2, -1)).sqrt()
    path_error = (positions - positions[0]).square().mean((-2, -1)).sqrt()
    rho = fields.abs().square()
    peaks = torch.fft.fft2(rho).flatten(2)[:, :, 1:].abs().amax(2)
    bragg = (peaks / rho.sum((-2, -1))).square()
    metrics = dict(
        steps=steps,
        epochs=epochs,
        repeats=repeats,
        dt_fs=dt_fs,
        macro_factor=macro_factor,
        seed=seed,
        evaluation_seed=evaluation_seed,
        device=str(o.k.device),
        field_dtype=str(psi.dtype),
        particle_dtype=str(o.k.dtype),
        scale=ae.scale,
        training_trajectories=training_trajectories,
        training_steps=training_steps,
        equivariance_error=float(error),
        latent_norm_drift=float(drift[1].max()),
        speedup=statistics.median(times["oracle"]) / statistics.median(times["cslwm"]),
    )
    for i, name in enumerate(solvers):
        metrics[name] = dict(
            timings_ms=times[name],
            rollout_ms=statistics.median(times[name]),
            bragg_mae=float((bragg[i] - bragg[0]).abs().mean()),
            norm_drift=float(drift[i].max()),
            position_rmse_a=float(path_error[i].square().mean().sqrt()),
            force_rmse_ev_a=float(force_error[i].square().mean().sqrt()),
            force_relative_rmse=float((forces[i] - forces[0]).norm() / forces[0].norm()),
            field_relative_rmse=float((fields[i] - fields[0]).norm() / fields[0].norm()),
        )
    snapshots = dict(
        **training_starts,
        time_fs=torch.arange(steps + 1, dtype=o.k.dtype) * dt,
        bragg=bragg,
        norm_drift=drift,
        position_rmse_a=path_error,
        force_rmse_ev_a=force_error,
        fields=fields,
        positions=positions,
        momenta=momenta,
    )
    return dict(metrics=metrics, snapshots=snapshots)
