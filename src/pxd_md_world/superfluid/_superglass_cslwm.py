"""Held-out acoustic excitations of a quenched glass, in a folded Fourier basis."""

from __future__ import annotations

import math
import time

import torch
from torch import Tensor

from .autoencoder import RotonAutoencoder
from .hamiltonian import LatentHamiltonian
from .integrator import DissipativeLatentBaseline, UnitarySymplecticIntegrator
from .oracle_ot_gpe import KINETIC_EV_A2
from .supersolid import SupersolidOTGPE
from .supersolid_cslwm import _drift, _fit_hamiltonian, _strang


def _glass_hamiltonian(oracle, ae, density):
    # LatentHamiltonian takes a scalar spacing. Preserve the cell area and
    # restore the two physical reciprocal spacings before fitting any modes.
    dx = math.sqrt(oracle.dv)
    h = LatentHamiltonian(
        ae.coarse_shape,
        dx * ae.scale,
        scale=ae.scale,
        slab_thickness=oracle.slab_thickness,
        g3=0,
    ).requires_grad_(False)
    h.box.copy_(oracle.box)
    scale = dx / oracle.k.new_tensor(oracle.dx)
    h.q.mul_(scale)
    h.k.mul_(scale)
    h.kinetic.copy_(KINETIC_EV_A2 * h.k.square().sum(-1))
    h.reference[0] = density
    return h


def _structure(oracle, density):
    """S(k) in crystalline_observables units and shell averages on the same mesh."""
    number = oracle.dv * density.sum((-1, -2), keepdim=True)
    modes = torch.fft.fft2(density - density.mean((-1, -2), keepdim=True))
    power = (oracle.dv * modes).abs().square() / number
    power[..., 0, 0] = 0
    radius = oracle.k.norm(dim=-1)
    width = 2 * math.pi / oracle.box.min()
    bins = (radius.flatten() / width).round().long()
    counts = bins.bincount()
    k = torch.arange(len(counts), dtype=density.dtype) * width
    radial = power.new_zeros(*power.shape[:2], len(counts))
    radial.index_add_(-1, bins, power.flatten(2))
    radial /= counts.clamp_min(1)
    return k, radial, power[..., (radius - 2).abs() <= 0.30]


@torch.enable_grad()
def _fit_baseline(baseline, movies, empty, dt, epochs):
    """Use the same folded trajectories as the Hamiltonian regression."""
    opt = torch.optim.Adam(baseline.parameters(), lr=0.003)
    for _ in range(epochs):
        for targets in movies:
            loss = baseline.rollout_loss(targets, *empty, dt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    baseline.requires_grad_(False).eval()


def _measure(solvers, steps, repeats):
    """Warm up, interleave repeated timings and retain one movie per method."""
    times = torch.empty(len(solvers), repeats, dtype=torch.float64)
    results = {}
    for solver in solvers.values():
        solver(2)
    methods = list(enumerate(solvers.items()))
    for trial in range(repeats):
        offset = trial % len(methods)
        for i, (name, solver) in methods[offset:] + methods[:offset]:
            start = time.perf_counter()
            movie = solver(steps)
            times[i, trial] = 1000 * (time.perf_counter() - start)
            if trial == repeats - 1:
                results[name] = movie
            del movie
    return times, {name: results[name] for name in solvers}


@torch.no_grad()
def benchmark_superglass_cslwm(
    oracle: SupersolidOTGPE,
    psi_glass: Tensor,
    *,
    steps: int = 128,
    epochs: int = 12,
    repeats: int = 3,
    dt_fs: float = 2.0,
    macro_factor: int = 6,
    seed: int = 47,
) -> dict:
    """Fit two models on the same short movies and test a new phase wave.

    The Hamiltonian is specific to this glass. The isometric encoder retains
    all carriers, including the full roton ring. The speedup comes from larger
    time steps and a cached, diagonal Strang map, without renormalization.
    Use one torch thread for these CPU grids. Median rollout timings include
    encoding and every decoded frame but exclude training and diagnostics.

    Rows of the returned comparison arrays follow oracle, CS-LWM, baseline. Density
    is areal. Norm drift is absolute relative particle-number change, measured
    in latent space for both models. Relative L2 errors cover the entire movie.
    Ring error uses shell averages in 2 ± 0.30 Å⁻¹, angular error compares the
    individual two-dimensional Fourier pixels in the same annulus.
    """
    if min(steps, epochs, repeats, macro_factor) < 1 or not 0 < dt_fs < math.inf:
        raise ValueError("Expected positive step, epoch and repeat counts and finite positive dt")
    if oracle.k.device.type != "cpu" or oracle.k.dtype != torch.float64:
        raise ValueError("Use a float64 CPU oracle")
    if (
        psi_glass.shape != oracle.shape
        or not torch.isfinite(psi_glass).all()
        or not psi_glass.any()
    ):
        raise ValueError("Expected a finite nonempty field on the oracle grid")
    psi = psi_glass.to(dtype=torch.complex128, device="cpu")
    scale = 4 if all(n % 4 == 0 for n in oracle.shape) else 2
    ae = RotonAutoencoder(oracle.shape, scale, depth=0)
    h = _glass_hamiltonian(oracle, ae, psi.abs().square().mean())
    integrator = UnitarySymplecticIntegrator(h)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        baseline = DissipativeLatentBaseline(h, hidden=24)

    rng = torch.Generator().manual_seed(seed)
    dt = macro_factor * dt_fs
    radius = oracle.k.norm(dim=-1)
    acoustic = (radius > 0) & (radius < 0.9)
    if not acoustic.any() or not ((radius - 2).abs() <= 0.30).any():
        raise ValueError("The box must resolve acoustic and roton wavelengths")

    def excite(amplitude):
        noise = torch.randn(psi.shape, dtype=psi.dtype, generator=rng)
        noise = torch.fft.ifft2(torch.fft.fft2(noise) * acoustic)
        noise /= noise.abs().square().mean().sqrt()
        # Random global phases prevent either regressor from exploiting a
        # preferred gauge in its training set.
        phase = 2 * math.pi * torch.rand((), dtype=oracle.k.dtype, generator=rng)
        field = psi * torch.exp(amplitude * noise.real + 1j * (phase + 0.05 * noise.imag))
        return field * (psi.norm() / field.norm())

    def fine(field, n):
        return oracle.rollout(field, n * macro_factor, dt_fs, stride=macro_factor)

    training_trajectories, training_steps = 4, 4
    training = torch.stack(
        [fine(excite(0.01), training_steps) for _ in range(training_trajectories)]
    )
    movies = ae.encode(training)
    _fit_hamiltonian(h, movies, dt)
    empty = (oracle.k.new_empty(0, 2), oracle.k.new_empty(0, 2), oracle.k.new_empty(0))
    _fit_baseline(baseline, movies, empty, dt, epochs)

    def predict(field, n, *, cnn=False):
        z = ae.encode(field)
        if cnn:
            path = [z]
            for _ in range(n):
                path.append(baseline(path[-1], *empty, dt)[0])
            latent = torch.stack(path)
        else:
            latent = _strang(integrator, z, dt, n)
        return ae.decode(latent), latent

    # A separate RNG stream makes the test independent of how many training
    # movies are used. The same glass and initial density are intentional.
    test_seed = (seed + 20261216) % 2**64
    rng.manual_seed(test_seed)
    held = excite(0.0)
    solvers = {
        "oracle": lambda n: (fine(held, n), None),
        "cslwm": lambda n: predict(held, n),
        "baseline": lambda n: predict(held, n, cnn=True),
        "macro_oracle": lambda n: (oracle.rollout(held, n, dt), None),
    }
    times, results = _measure(solvers, steps, repeats)
    median = times.quantile(0.5, dim=1)
    decoded, z = results["cslwm"]
    phase = torch.exp(1.37j * oracle.k.new_ones(()))
    rotated, rotated_z = predict(phase * held, steps)
    equivariance = max((rotated - phase * decoded).abs().max(), (rotated_z - phase * z).abs().max())
    first = integrator(z[0], *empty, dt)[0]
    density = torch.stack([fields.abs().square() for fields, _ in results.values()])
    drift = torch.stack(
        [_drift(fields if latent is None else latent) for fields, latent in results.values()]
    )
    k, radial, angular = _structure(oracle, density)
    ring = radial[..., (k - 2).abs() <= 0.30]
    if not ring[0].any() or not angular[0].any():
        raise ValueError("The oracle must resolve a nonempty roton ring")

    def errors(i):
        def relative_error(values):
            # A frozen density also freezes every structure-factor pixel.
            predicted = values[0, :1] if i is None else values[i]
            return float((predicted - values[0]).norm() / values[0].norm())

        return dict(
            ring_relative_error=relative_error(ring),
            angular_relative_error=relative_error(angular),
            density_relative_error=relative_error(density),
        )

    report = dict(
        steps=steps,
        epochs=epochs,
        repeats=repeats,
        dt_fs=dt_fs,
        macro_factor=macro_factor,
        seed=seed,
        test_seed=test_seed,
        torch_threads=torch.get_num_threads(),
        scale=scale,
        training_steps=training_steps,
        training_trajectories=training_trajectories,
        equivariance_error=float(equivariance),
        latent_norm_drift=float(drift[1].max()),
        step_error=float((first - z[1]).abs().max()),
        fold_error=float((ae.decode(z[0]) - held).abs().max()),
        speedup=float(median[0] / median[1]),
        matched_step_speedup=float(median[3] / median[1]),
        frozen=errors(None),
    )
    for i, name in enumerate(solvers):
        report[name] = dict(
            rollout_ms=float(median[i]),
            norm_drift=float(drift[i].max()),
            **errors(i),
        )
    report["arrays"] = dict(
        time_fs=(torch.arange(steps + 1, dtype=oracle.k.dtype) * dt).numpy(),
        norm_drift=drift[:3].numpy(),
        density=density[:3].numpy(),
        rollout_ms=times[:3].numpy(),
        macro_rollout_ms=times[3].numpy(),
        train_initial=training[:, 0].numpy(),
        test_initial=held.numpy(),
        k=k.numpy(),
        radial_s=radial[:3].numpy(),
    )
    return report
