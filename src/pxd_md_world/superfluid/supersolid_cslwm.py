"""CPU experiment with number-preserving, folded supersolid dynamics.

Each coarse cell keeps every carrier. Compare with both the reference
time step and the latent time step. Both propagators cache the kinetic map.
The learned Hamiltonian is specific to a density and a crystal orientation.
"""

from __future__ import annotations

import math
import statistics
import time

import torch
from torch import Tensor

from .autoencoder import RotonAutoencoder, autoencoder_loss, mass_current
from .hamiltonian import LatentHamiltonian
from .integrator import DissipativeLatentBaseline, UnitarySymplecticIntegrator
from .oracle_ot_gpe import HBAR_EV_FS, KINETIC_EV_A2, RHO0
from .supersolid import SupersolidOTGPE


def _fit_hamiltonian(h: LatentHamiltonian, movies: Tensor, dt: float) -> None:
    """Least squares on iℏ Δz/Δt = D z + (K * δρ) z at pair midpoints.

    D is diagonal and real in the folded basis. The interaction uses the
    total channel density with one smooth long-wavelength kernel. Eliminate
    D analytically before fitting its scalar amplitude (a Schur complement).
    Ridge regularization retains free dispersion in unobserved UV modes.
    """
    z = ((movies[:, 1:] + movies[:, :-1]) * 0.5).flatten(0, 1)
    derivative = (1j * HBAR_EV_FS / dt) * movies.diff(dim=1).flatten(0, 1)
    rho = z.abs().square().sum(-1) - h.reference.sum()
    # Use the acoustic Gaussian width from density_kernel. The roton
    # carriers themselves have independent entries in D.
    kernel = torch.exp(-0.5 * h.q.square().sum(-1) / 0.6**2)
    potential = torch.fft.ifft2(kernel * torch.fft.fft2(rho)).real
    x, v, y = (
        torch.fft.fft2(field, dim=(1, 2), norm="forward")
        for field in (z, potential[..., None] * z, derivative)
    )

    def dot(a, b):
        return (a.conj() * b).real.mean(0)

    ridge = 1e-12 * h.reference.sum()
    xx = dot(x, x) + ridge
    xv = dot(x, v)
    xy = dot(x, y) + ridge * h.kinetic
    vv = (dot(v, v) - xv.square() / xx).sum()
    vy = (dot(v, y) - xv * xy / xx).sum()
    if not vv > 0:
        raise ValueError("Require density fluctuations to identify the interaction")
    strength = vy / vv
    h.kernel.copy_(kernel * strength)
    dispersion = (xy - xv * strength) / xx
    # D = kinetic + A + A†. Only train the diagonal of A.
    h.coupling[..., 0].diagonal(dim1=-2, dim2=-1).copy_(0.5 * (dispersion - h.kinetic))


def _strang(step: UnitarySymplecticIntegrator, z: Tensor, dt: float, steps: int) -> Tensor:
    """Specialization of UnitarySymplecticIntegrator for this constrained H.

    Evaluate ∂U/∂ρ exactly for the shared quadratic kernel. No particles,
    cross-band dispersion, learned density corrections or cubic terms.
    """
    h = step.hamiltonian
    dispersion = h.kinetic + 2 * h.coupling[..., 0].diagonal(dim1=-2, dim2=-1)
    tau = -1j * dt / HBAR_EV_FS
    half = torch.expm1(0.5 * tau * dispersion)
    reference = h.reference.sum()

    def kinetic(field):
        modes = torch.fft.fft2(field, dim=h.dims)
        return field + torch.fft.ifft2(half * modes, dim=h.dims)

    fields = [z]
    for _ in range(steps):
        z = kinetic(z)
        rho = (z.real.square() + z.imag.square()).sum(-1) - reference
        mu = torch.fft.ifft2(h.kernel * torch.fft.fft2(rho)).real
        z = kinetic(z * torch.exp(tau * mu)[..., None])
        fields.append(z)
    return torch.stack(fields)


def _drift(fields: Tensor) -> Tensor:
    norm = fields.abs().square().flatten(1).sum(1)
    return (norm / norm[0] - 1).abs()


def _observables(fields: Tensor, reference: Tensor, dx: float):
    rho = fields.abs().square()
    ref = reference.abs().square()
    modes = torch.fft.fft2(rho)
    bragg = (modes.flatten(1)[:, 1:].abs().amax(1) / rho.sum((1, 2))).square()
    # Squared chordal phase error. Weight by oracle density below to avoid
    # letting ill-defined phases in the interstices dominate the score.
    phase_error = (1 - torch.cos(torch.angle(fields * reference.conj()))) * 2
    # mass_current returns Im(psi* grad psi). Convert to number flux in Å^-1 fs^-1.
    current_mse = (2 * KINETIC_EV_A2 / HBAR_EV_FS) ** 2 * torch.stack(
        [
            (mass_current(p, dx) - mass_current(q, dx)).square().mean()
            for p, q in zip(fields, reference)
        ]
    ).mean()
    drift = _drift(fields)
    return (
        bragg,
        drift,
        dict(
            norm_drift=float(drift.max()),
            density_mse=float((rho - ref).square().mean()),
            phase_error=float(((ref * phase_error).sum() / ref.sum()).sqrt()),
            current_mse=float(current_mse),
        ),
    )


class SupersolidCSLWMTrainer:
    """Learn a short-horizon model from independent weakly excited crystals.

    Length in Å, time in fs, mean density in Å⁻³, 6 Å slab. Use one torch
    thread for timing small CPU FFTs. Initialization preserves the caller's RNG.
    """

    training_trajectories = 4
    training_steps = 4

    def __init__(
        self,
        *,
        size: int = 64,
        scale: int = 4,
        mean_density: float = 2 * RHO0,
        dt_fs: float = 2.0,
        macro_factor: int = 5,
        seed: int = 47,
    ):
        if size < 24 or scale not in (2, 4) or size % scale:
            raise ValueError("Use size >= 24 divisible by scale, either 2 or 4")
        if macro_factor not in (4, 5) or not 0 < dt_fs < math.inf:
            raise ValueError("Use a positive finite time step and macro_factor 4 or 5")
        if not 0 < mean_density < math.inf:
            raise ValueError("Use a positive finite bulk density")
        self.size, self.seed = size, seed
        self.dt_fs, self.macro_factor = dt_fs, macro_factor
        self.dt = dt_fs * macro_factor
        self.mean_density = mean_density
        # Integer triad (±round(√3 n), n), (0, -2n) with |G| ≈ 2 Å⁻¹.
        dx = 2 * math.pi * round(size / 12) / size
        self.oracle = o = SupersolidOTGPE((size, size), dx, slab_thickness=6)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.ae = RotonAutoencoder(o.shape, scale, depth=1)
            h = LatentHamiltonian(
                self.ae.coarse_shape,
                dx * scale,
                scale=scale,
                slab_thickness=o.slab_thickness,
                g3=0.0,
            )
            h.reference[0] = mean_density * o.slab_thickness
            self.integrator = UnitarySymplecticIntegrator(h.requires_grad_(False))
            self.baseline = DissipativeLatentBaseline(h, hidden=24)
        self.empty = (o.k.new_empty(0, 2), o.k.new_empty(0, 2), o.k.new_empty(0))
        self.ground = o.relax_ground_state(mean_density, seed=seed)
        if o.crystalline_observables(self.ground)["bragg_peak"] < 1e-3:
            raise ValueError("No crystal formed. Use a higher density or a commensurate grid")
        self.epochs = 0

    def _initial(self, seed: int) -> Tensor:
        """Translate the crystal and excite random acoustic density and phase waves."""
        rng = torch.Generator().manual_seed(seed)
        shift = torch.randint(0, self.size, (2,), generator=rng).tolist()
        noise = torch.randn(self.oracle.shape, generator=rng, dtype=self.ground.dtype)
        k = self.oracle.k.norm(dim=-1)
        noise = torch.fft.ifft2(torch.fft.fft2(noise) * ((k > 0) & (k < 0.9)))
        noise = noise / noise.abs().square().mean().sqrt()
        psi = self.ground.roll(shift, (0, 1)) * torch.exp(0.025 * noise.real + 0.08j * noise.imag)
        phase = 2 * math.pi * torch.rand((), generator=rng, dtype=torch.float64)
        return psi * (self.ground.norm() / psi.norm()) * torch.exp(1j * phase)

    @torch.enable_grad()
    def fit(self, epochs: int = 32) -> SupersolidCSLWMTrainer:
        """Train and freeze the encoder, then fit both models on identical latent movies."""
        if epochs < 1:
            raise ValueError("Use a positive epoch count")
        o = self.oracle
        movies = torch.stack(
            [
                o.rollout(
                    self._initial(self.seed + i),
                    self.training_steps * self.macro_factor,
                    self.dt_fs,
                    stride=self.macro_factor,
                )
                for i in range(self.training_trajectories)
            ]
        )
        self.ae.requires_grad_(True).train()
        opt = torch.optim.Adam(self.ae.parameters(), lr=0.003)
        for epoch in range(epochs):
            for field in movies[:, epoch % movies.size(1)]:
                z, reconstructed = self.ae(field)
                loss = autoencoder_loss(field, reconstructed, z, o.dx[0]) / field.numel()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        self.ae.requires_grad_(False).eval()
        self.training_initial = movies[:, 0].clone()
        latents, decoded = self.ae(movies)
        samples = zip(movies.flatten(0, 1), decoded.flatten(0, 1), latents.flatten(0, 1))
        losses = [autoencoder_loss(x, y, z, o.dx[0]) for x, y, z in samples]
        self.ae_loss = float(torch.stack(losses).sum() / movies.numel())
        _fit_hamiltonian(self.integrator.hamiltonian, latents, self.dt)
        self.baseline.requires_grad_(True).train()
        opt = torch.optim.Adam(self.baseline.parameters(), lr=0.003)
        for _ in range(epochs):
            for targets in latents:
                loss = self.baseline.rollout_loss(targets, *self.empty, self.dt)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        self.baseline.requires_grad_(False).eval()
        self.epochs = epochs
        return self

    def rollout(self, psi: Tensor, steps: int, *, baseline: bool = False) -> tuple[Tensor, Tensor]:
        """Return decoded and latent trajectories at every macro time, including t = 0."""
        if not self.epochs or steps < 0:
            raise ValueError("Fit the model first and use nonnegative steps")
        z = self.ae.encode(psi)
        if baseline:
            fields = [z]
            for _ in range(steps):
                z, _, _ = self.baseline(z, *self.empty, self.dt)
                fields.append(z)
            latents = torch.stack(fields)
        else:
            latents = _strang(self.integrator, z, self.dt, steps)
        return self.ae.decode(latents), latents

    @torch.no_grad()
    def evaluate(self, *, steps: int = 160, repeats: int = 3, test_index: int = 0) -> dict:
        """Median CPU time after warm-up, including encoding and every decoded frame.

        Score the full trajectory against an unseen oracle movie. Phase error
        is an oracle-density-weighted RMS chord distance on the unit circle.
        """
        if steps < 1 or repeats < 1 or test_index < 0:
            raise ValueError("Use positive steps and repeats and nonnegative test index")
        o = self.oracle
        # seed + 4 was used in exploratory tuning. Reserve a separate stream.
        test_seed = self.seed + 10001 + test_index
        psi = self._initial(test_seed)
        solvers = {
            "oracle": lambda n: (
                o.rollout(psi, n * self.macro_factor, self.dt_fs, stride=self.macro_factor),
                None,
            ),
            "cslwm": lambda n: self.rollout(psi, n),
            "baseline": lambda n: self.rollout(psi, n, baseline=True),
            "macro_oracle": lambda n: (o.rollout(psi, n, self.dt), None),
        }
        times = {name: [] for name in solvers}
        for solver in solvers.values():
            solver(steps)
        fields = {}
        names = list(solvers)
        for trial in range(repeats):
            for name in names:
                solver = solvers[name]
                start = time.perf_counter()
                result, latent = solver(steps)
                times[name].append(1000 * (time.perf_counter() - start))
                if trial == repeats - 1:
                    fields[name] = result
                    if name == "cslwm":
                        z = latent
                del result, latent
            names = names[1:] + names[:1]
        reference = fields["oracle"]
        phase = torch.exp(o.k.new_tensor(1.37) * 1j)
        rotated, rotated_z = self.rollout(phase * psi, steps)
        equivariance = max(
            (rotated_z - phase * z).abs().max(), (rotated - phase * fields["cslwm"]).abs().max()
        )
        first, _, _ = self.integrator(z[0], *self.empty, self.dt)
        drift = _drift(z)
        metrics = dict(
            size=self.size,
            scale=self.ae.scale,
            mean_density=self.mean_density,
            dx=list(o.dx),
            slab_thickness=o.slab_thickness,
            dt_fs=self.dt_fs,
            macro_factor=self.macro_factor,
            seed=self.seed,
            training_seeds=list(range(self.seed, self.seed + self.training_trajectories)),
            test_seed=test_seed,
            device=str(psi.device),
            dtype=str(psi.dtype),
            timing_ms=times,
            speedup_vs_macro=statistics.median(times["macro_oracle"])
            / statistics.median(times["cslwm"]),
            epochs=self.epochs,
            steps=steps,
            training_steps=self.training_steps,
            training_trajectories=self.training_trajectories,
            ae_loss=self.ae_loss,
            equivariance_error=float(equivariance),
            latent_norm_drift=float(drift.max()),
            step_error=float((first - z[1]).abs().max()),
            fold_error=float((self.ae.unfold(self.ae.fold(psi)) - psi).abs().max()),
            coarse_nyquist=math.pi / (o.dx[0] * self.ae.scale),
            k_peak=o.crystalline_observables(psi)["k_peak"],
            speedup=statistics.median(times["oracle"]) / statistics.median(times["cslwm"]),
        )
        peaks, drifts = [], []
        for name in solvers:
            trajectory = fields[name]
            peak, change, errors = _observables(trajectory, reference, o.dx[0])
            if name != "macro_oracle":
                peaks.append(peak)
                drifts.append(change)
            metrics[name] = dict(
                rollout_ms=statistics.median(times[name]),
                bragg_mae=float((peak - peaks[0]).abs().mean()),
                **errors,
            )
        frozen, _, errors = _observables(psi.expand_as(reference), reference, o.dx[0])
        metrics["frozen"] = dict(bragg_mae=float((frozen - peaks[0]).abs().mean()), **errors)
        snapshots = dict(
            training_initial=self.training_initial,
            test_initial=psi,
            time_fs=o.k.new_tensor(range(steps + 1)) * self.dt,
            bragg=torch.stack(peaks),
            norm_drift=torch.stack(drifts),
            density=torch.stack(
                [fields[k][-1].abs().square() for k in ("oracle", "cslwm", "baseline")]
            ),
            latent_norm_drift=drift,
        )
        return {"metrics": metrics, "snapshots": snapshots}


def train_supersolid_cslwm(
    *,
    steps: int = 160,
    epochs: int = 32,
    repeats: int = 3,
    **options,
) -> dict:
    """Train both solvers, evaluate on an independent trajectory and return CPU arrays.

    Additional options are passed to SupersolidCSLWMTrainer. Snapshot rows
    are oracle, CS-LWM and unconstrained baseline, in that order. Density
    is final areal density. Norm drifts are absolute relative changes.
    """
    trainer = SupersolidCSLWMTrainer(**options).fit(epochs=epochs)
    return trainer.evaluate(steps=steps, repeats=repeats)
