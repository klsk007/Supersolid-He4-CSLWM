"""High-pressure mean-field helium slab, in Å, fs, eV and amu.

The linear instability of the uniform branch is a spinodal. A seeded
fixed-density minimization follows a local minimum, so its pressure can
jump at this instability. This model describes a coherent density crystal.
Many-body PIMC finds no evidence of bulk flow in perfect hcp helium-4.
The inherited SVP calibration uses an effective mass of 4.002602 amu
(standard atomic weight of helium, distinct from the isotope mass).

Write x = rho_3D - RHO0 and b = max(0, -min K_3D(k)). By Parseval the
interaction is bounded below by the integral of -b*x²/2 + c4*x⁴/4,
hence E >= -V_3D*b²/(4*c4) even without the nonnegative sixth-order term.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor
from torch.fft import fft2, ifft2

from ..units import KB_EV_PER_K
from .oracle_ot_gpe import HBAR_EV_FS, KINETIC_EV_A2, RHO0, density_kernel
from .spgpe_thermostat import T_LAMBDA_K

EV_PER_A3_TO_BAR = 1.602176634e6


class SupersolidOTGPE(torch.nn.Module):
    """Periodic 2D slab with |psi|² = slab_thickness * rho_3D.

    All input and reported mean densities are three-dimensional (Å⁻³).
    c4 and c6 are bulk coefficients in eV Å⁹ and eV Å¹⁵. The default
    quartic gives a uniform spinodal near 1.1581 RHO0 and permits strong
    localization at higher filling without modifying the SVP dispersion.
    Use float64 to resolve the small energy differences under twist.
    """

    def __init__(
        self,
        shape: Sequence[int],
        dx: float | tuple[float, float],
        *,
        slab_thickness: float = 1.0,
        c4: float = 0.18,
        c6: float = 0.0,
        dtype=torch.float64,
        device=None,
    ):
        super().__init__()
        if len(shape) != 2 or min(shape) < 2 or dtype not in (torch.float32, torch.float64):
            raise ValueError("Expected a 2D grid of at least 2x2 samples and float32 or float64")
        self.shape = tuple(shape)
        self.dx = tuple(dx) if isinstance(dx, Sequence) else (dx, dx)
        if len(self.dx) != 2 or not all(0 < d < math.inf for d in (*self.dx, slab_thickness)):
            raise ValueError("Expected two positive finite spacings and positive slab thickness")
        if not (0 < c4 < math.inf and 0 <= c6 < math.inf):
            raise ValueError("Expected finite c4 > 0 and c6 >= 0")
        self.c4, self.c6 = c4, c6
        self.slab_thickness = slab_thickness
        self.rho0 = RHO0 * slab_thickness
        self.dv = math.prod(self.dx)
        self.volume = math.prod(shape) * self.dv * slab_thickness
        axes = [
            2 * math.pi * torch.fft.fftfreq(n, d=d, dtype=dtype, device=device)
            for n, d in zip(shape, self.dx)
        ]
        k = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
        self.register_buffer("box", k.new_tensor(shape) * k.new_tensor(self.dx))
        self.register_buffer("k", k)
        self.register_buffer("kinetic", KINETIC_EV_A2 * k.square().sum(-1))
        self.register_buffer("kernel", density_kernel(k.norm(dim=-1), RHO0) / slab_thickness)

    def _curvature(self, delta):
        return 3 * self.c4 * delta**2 + 5 * self.c6 * delta**4

    def bogoliubov_squared(self, k: Tensor | float, mean_density: float) -> Tensor:
        """Signed excitation energy squared in eV² for the uniform branch."""
        if not 0 < mean_density < math.inf:
            raise ValueError("Expected positive finite mean_density")
        if not isinstance(k, Tensor):
            k = self.k.new_tensor(k)
        eps = KINETIC_EV_A2 * k.square()
        return eps * (
            eps
            + 2 * mean_density * (density_kernel(k, RHO0) + self._curvature(mean_density - RHO0))
        )

    def bogoliubov_spectrum(self, k: Tensor | float, mean_density: float) -> Tensor:
        """Real part of the uniform excitation energy (eV), zero on unstable modes."""
        return self.bogoliubov_squared(k, mean_density).clamp_min(0).sqrt()

    def roton_gap(self, mean_density: float) -> tuple[float, float, bool]:
        """Return k (Å⁻¹), real gap (K), and instability in the roton band.

        Minimize the signed square to keep tracking the fastest growing mode
        beyond the zero crossing. The search is independent of the box grid.
        """
        q = torch.linspace(1.5, 2.6, 1101, device=self.k.device, dtype=torch.float64)
        e2 = self.bogoliubov_squared(q, mean_density)
        i = int(e2.argmin())
        k = q[i]
        if 0 < i < len(q) - 1:
            for h in (1e-3, 1e-5):
                sample = k + h * q.new_tensor([-1, 0, 1])
                left, mid, right = self.bogoliubov_squared(sample, mean_density)
                k = k + 0.5 * h * (left - right) / (left - 2 * mid + right)
        minimum = float(self.bogoliubov_squared(k, mean_density))
        return float(k), math.sqrt(max(minimum, 0)) / KB_EV_PER_K, minimum < 0

    def _dispersion(self, phase_twist: Sequence[float]) -> Tensor:
        if tuple(phase_twist) == (0.0, 0.0):
            return self.kinetic
        if len(phase_twist) != 2 or not all(map(math.isfinite, phase_twist)):
            raise ValueError("Expected two finite twist angles")
        q = self.k.new_tensor(phase_twist) / self.box
        return KINETIC_EV_A2 * (self.k + q).square().sum(-1)

    def _density(self, psi: Tensor) -> Tensor:
        if psi.shape != self.shape:
            raise ValueError("Expected one field on the slab grid")
        return psi.abs().square()

    def chemical_potential_field(self, psi: Tensor) -> Tensor:
        """Interaction derivative in eV. The kinetic operator acts separately."""
        delta = self._density(psi) - self.rho0
        x = delta / self.slab_thickness
        return ifft2(self.kernel * fft2(delta)).real + self.c4 * x**3 + self.c6 * x**5

    def _energy(self, psi: Tensor, kinetic: Tensor) -> Tensor:
        delta = self._density(psi) - self.rho0
        x = delta / self.slab_thickness
        local = self.c4 * x**4 / 4 + self.c6 * x**6 / 6
        spectral = (
            kinetic * fft2(psi).abs().square() + 0.5 * self.kernel * fft2(delta).abs().square()
        )
        return self.dv * (spectral.mean() + self.slab_thickness * local.sum())

    def energy(self, psi: Tensor, phase_twist: Sequence[float] = (0.0, 0.0)) -> Tensor:
        """Total eV of the periodic envelope with boundary angles in radians."""
        return self._energy(psi, self._dispersion(phase_twist))

    def thermodynamic_state(self, psi: Tensor) -> dict[str, float]:
        """Untwisted E, N, density, projected mu and branch (mu*N-E)/V.

        Only at stationarity is mu the derivative along a relaxed branch.
        In a commensurate cell the pressure proxy does not include a separate
        variation of the lattice spacing or a measurement of boundary stress.
        """
        energy = self.energy(psi)
        rho = psi.abs().square()
        number = rho.sum() * self.dv
        if not number > 0:
            raise ValueError("A thermodynamic state requires nonzero particle number")
        kin = (self.kinetic * fft2(psi).abs().square()).mean()
        mu = self.dv * (kin + (rho * self.chemical_potential_field(psi)).sum()) / number
        return {
            "energy_ev": float(energy),
            "particle_number": float(number),
            "mean_density": float(number / self.volume),
            "mu_ev": float(mu),
            "pressure_bar": float((mu * number - energy) * EV_PER_A3_TO_BAR / self.volume),
        }

    def _seed(self, amplitude: float, seed: int) -> Tensor:
        # Closest reciprocal triad (m, n), (-m, n), (0, -2n) to |G| = 2 Å⁻¹.
        # A seeded translation changes the origin but leaves the triad resonant.
        nx, ny = self.shape
        m = max(1, round(math.sqrt(3) * float(self.box[0]) / (2 * math.pi)))
        n = max(1, round(float(self.box[1]) / (2 * math.pi)))
        generator = torch.Generator(device=self.k.device).manual_seed(seed)
        shifts = torch.randint(0, nx * ny, (2,), device=self.k.device, generator=generator)
        x = torch.arange(nx, device=self.k.device, dtype=self.k.dtype) - shifts[0].remainder(nx)
        y = torch.arange(ny, device=self.k.device, dtype=self.k.dtype) - shifts[1].remainder(ny)
        x, y = x * (2 * math.pi * m / nx), y * (2 * math.pi * n / ny)
        return 1 + amplitude * (2 * x.cos()[:, None] * y.cos() + (2 * y).cos())

    @torch.no_grad()
    def relax_ground_state(
        self,
        mean_density: float,
        *,
        psi: Tensor | None = None,
        steps: int = 600,
        dt_fs: float = 1.5,
        phase_twist: Sequence[float] = (0.0, 0.0),
        seed_amplitude: float = 1e-3,
        seed: int = 0,
        tol: float = 1e-10,
        energy_history: list[float] | None = None,
    ) -> Tensor:
        """Normalized imaginary time with a semi-implicit split and line search.

        The local forward step (V - mu), followed by backward kinetic
        diffusion, gives the increment -tau*(1+tau*T)^-1 (H-mu)psi.
        Project onto the constant-number sphere and accelerate with conjugate
        gradients and a curvature estimate. Backtrack until energy decreases.
        tol is the RMS stationary residual per amplitude in eV. An optional
        list receives the initial and all accepted energies.
        """
        if steps < 0 or not 0 < dt_fs < math.inf or not 0 <= tol < math.inf:
            raise ValueError("Invalid imaginary-time step, iteration count or tolerance")
        if not 0 < mean_density < math.inf or not 0 <= seed_amplitude < math.inf:
            raise ValueError("Invalid density or seed amplitude")
        if psi is None:
            psi = self._seed(seed_amplitude, seed)
        if psi.shape != self.shape or not torch.isfinite(psi).all() or not psi.abs().any():
            raise ValueError("Expected a finite nonzero field on the slab grid")
        psi = psi.to(
            device=self.k.device,
            dtype=torch.complex128 if self.k.dtype == torch.float64 else torch.complex64,
        )
        norm2 = mean_density * self.volume / self.dv

        def normalize(u):
            return u * (norm2 / u.abs().square().sum()).sqrt()

        def dot(u, v):
            return (u.conj() * v).real.sum()

        kinetic = self._dispersion(phase_twist)
        tau = dt_fs / HBAR_EV_FS
        diffusion = tau / (1 + tau * kinetic)
        psi = normalize(psi)
        energy = self._energy(psi, kinetic)
        if energy_history is not None:
            energy_history.append(float(energy))
        previous = None
        for _ in range(steps):
            potential = self.chemical_potential_field(psi)
            hpsi = ifft2(kinetic * fft2(psi)) + potential * psi
            mu = dot(psi, hpsi) / norm2
            residual = hpsi - mu * psi
            if dot(residual, residual) <= norm2 * tol**2:
                break

            increment = -ifft2(diffusion * fft2(residual))
            increment -= psi * (dot(psi, increment) / norm2)
            slope = dot(residual, increment)
            if previous is None:
                direction = increment
            else:
                # Polak-Ribière with restart on loss of descent.
                last_increment, last_slope, last_direction = previous
                beta = (dot(residual, increment - last_increment) / last_slope).clamp_min(0)
                direction = increment + beta * last_direction
                direction -= psi * (dot(psi, direction) / norm2)
                if dot(residual, direction) > 0.1 * slope:
                    direction = increment
            previous = increment, slope, direction

            # Half of the energy's second derivative along the normalized arc.
            drho = 2 * (psi.conj() * direction).real
            x = (self._density(psi) - self.rho0) / self.slab_thickness
            curvature = (kinetic * fft2(direction).abs().square()).mean()
            curvature += ((potential - mu) * direction.abs().square()).sum()
            curvature += 0.5 * (self.kernel * fft2(drho).abs().square()).mean()
            curvature += 0.5 * (self._curvature(x) * drho.square()).sum() / self.slab_thickness
            # Negative curvature at the spinodal permits a finite downhill step.
            scale = 0.25 * (norm2 / dot(direction, direction)).sqrt()
            if curvature > 0:
                scale = torch.minimum(scale, -dot(residual, direction) / curvature)
            for _ in range(32):
                candidate = normalize(psi + scale * direction)
                trial = self._energy(candidate, kinetic)
                if trial <= energy:
                    break
                scale *= 0.5
            else:
                break
            if trial == energy:
                break  # The predicted decrease is below the energy resolution.
            psi, energy = candidate, trial
            if energy_history is not None:
                energy_history.append(float(energy))
        return psi

    def _double_grid(self):
        """Rebuild wavevectors and kernel before taking small energy differences."""
        if self.k.dtype == torch.float64:
            return self
        return SupersolidOTGPE(
            self.shape,
            self.dx,
            slab_thickness=self.slab_thickness,
            c4=self.c4,
            c6=self.c6,
            device=self.k.device,
            dtype=torch.float64,
        )

    def _check_stationary(self, psi, angles=(0.0, 0.0)):
        """Reject gross under-relaxation rather than reporting a spurious curvature."""
        hpsi = (
            ifft2(self._dispersion(angles) * fft2(psi)) + self.chemical_potential_field(psi) * psi
        )
        mu = (psi.conj() * hpsi).real.sum() / psi.abs().square().sum()
        residual = (hpsi - mu * psi).norm() / psi.norm()
        if not residual < 1e-8:
            raise RuntimeError(f"Unrelaxed state (residual {float(residual):.3g} eV)")

    @torch.no_grad()
    def superfluid_fraction(
        self,
        psi_ground: Tensor,
        *,
        twist: float = 0.05,
        relax_steps: int = 400,
        dt_fs: float = 1.5,
        tol: float = 1e-11,
    ) -> dict:
        """Finite-angle, fixed-N stiffness and directional Leggett bounds.

        Relax the untwisted reference at the same accuracy. Subtract the
        rigidly twisted energy at each sign before adding the analytic rigid
        contribution (one). This cancels odd current terms, including those
        due to unpaired Nyquist modes, and does not clip the measured response.
        """
        if not 0 < twist < math.pi or relax_steps < 1:
            raise ValueError("Expected a small positive twist and positive relaxation steps")
        if self.k.dtype != torch.float64:
            return self._double_grid().superfluid_fraction(
                psi_ground.to(torch.complex128),
                twist=twist,
                relax_steps=relax_steps,
                dt_fs=dt_fs,
                tol=tol,
            )
        # Resolve the second difference above the rounding floor even if
        # the energy itself nearly cancels between kinetic and interaction.
        if KINETIC_EV_A2 * (twist / self.box.max()) ** 2 < 1e-14:
            raise ValueError("Twist energy too small to resolve on this grid")
        mean_density = float(psi_ground.abs().square().mean()) / self.slab_thickness
        options = dict(steps=relax_steps, dt_fs=dt_fs, tol=tol)
        base = self.relax_ground_state(mean_density, psi=psi_ground, **options)
        self._check_stationary(base)
        rho = base.abs().square()
        number = self.dv * rho.sum()
        fractions, bounds = [], []
        for axis in range(2):
            lowering = 0.0
            for sign in (-1, 1):
                angles = [0.0, 0.0]
                angles[axis] = sign * twist
                relaxed = self.relax_ground_state(
                    mean_density, psi=base, phase_twist=angles, **options
                )
                self._check_stationary(relaxed, angles)
                lowering += self.energy(base, angles) - self.energy(relaxed, angles)
            rigid = KINETIC_EV_A2 * number * (twist / self.box[axis]) ** 2
            fractions.append(float(1 - lowering / (2 * rigid)))
            # Minimize over trial phases depending on this coordinate only.
            profile = rho.mean(dim=1 - axis)
            # With <u>=1, <1/u> = 1 + <(u-1)^2/u>. This form resolves
            # the small deficit from one without cancellation in a uniform slab.
            u = profile / profile.mean()
            bounds.append(float(1 / (1 + ((u - 1).square() / u).mean())))
        return {
            "f_s_axes": fractions,
            "f_s": sum(fractions) / 2,
            "leggett_axes": bounds,
            "leggett": sum(bounds) / 2,
        }

    def crystalline_observables(self, psi: Tensor) -> dict:
        """Unshifted S(k), intensive peak height and sixfold angular order."""
        rho = self._density(psi)
        mean = rho.mean()
        if not mean > 0:
            raise ValueError("Order parameters require a nonempty field")
        number = self.dv * rho.sum()
        structure = (self.dv * fft2(rho - mean)).abs().square() / number
        structure[0, 0] = 0  # Remove the residual mean from floating-point summation.
        peak = float(structure.max() / number)
        radius = self.k.norm(dim=-1)
        k_peak = h6 = 0.0
        if peak > 1e-18:
            k_peak = float(radius.flatten()[structure.argmax()])
            ring = (radius - k_peak).abs() < 0.1 * k_peak
            weights = structure[ring] / structure[ring].sum()
            kx, ky = self.k[ring].unbind(-1)
            angles = torch.atan2(ky, kx)
            moment = (weights * torch.exp(6j * angles)).sum()
            # A stripe also has |<exp(6i phi)>| = 1. Require comparable
            # weights in all six sectors about the measured orientation.
            sectors = ((angles - moment.angle() / 6) * (3 / math.pi)).round().long() % 6
            totals = weights.new_zeros(6).scatter_add_(0, sectors, weights)
            h6 = float((6 * totals.min() * moment.abs()).clamp(0, 1))
        lo, hi = rho.aminmax()
        return {
            "contrast": float((hi - lo) / (hi + lo)),
            "rho_min_ratio": float(lo / mean),
            "rho_max_ratio": float(hi / mean),
            "S_k": structure,
            "bragg_peak": peak,
            "k_peak": k_peak,
            "h6": h6,
        }

    def step(
        self, psi: Tensor, dt_fs: float, *, phase_twist: Sequence[float] = (0.0, 0.0)
    ) -> Tensor:
        """Unitary kinetic–interaction–kinetic Strang map, including reverse time."""
        if not math.isfinite(dt_fs):
            raise ValueError("Expected finite dt_fs")
        tau = -1j * dt_fs / HBAR_EV_FS
        increment = torch.expm1(0.5 * tau * self._dispersion(phase_twist))
        return self._strang_step(psi, tau, increment)

    def _strang_step(self, psi: Tensor, tau: complex, increment: Tensor) -> Tensor:
        psi = psi + ifft2(increment * fft2(psi))
        psi = psi * torch.exp(tau * self.chemical_potential_field(psi))
        return psi + ifft2(increment * fft2(psi))

    def rollout(
        self,
        psi: Tensor,
        steps: int,
        dt_fs: float,
        *,
        phase_twist: Sequence[float] = (0.0, 0.0),
        stride: int = 1,
    ) -> Tensor:
        """Stack fields at the start, every stride steps, and the final time."""
        if steps < 0 or stride <= 0 or not math.isfinite(dt_fs):
            raise ValueError("Expected nonnegative steps, positive stride and finite dt_fs")
        # Same setup policy as the latent solver, one propagator per rollout.
        tau = -1j * dt_fs / HBAR_EV_FS
        increment = torch.expm1(0.5 * tau * self._dispersion(phase_twist))
        fields = [psi]
        for i in range(1, steps + 1):
            psi = self._strang_step(psi, tau, increment)
            if i % stride == 0 or i == steps:
                fields.append(psi)
        return torch.stack(fields)

    def step_spgpe(
        self,
        psi: Tensor,
        dt_fs: float,
        temperature_k: float,
        mu_target: float,
        *,
        gamma_0: float = 0.02,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Strang evolution plus a grand-canonical projected Langevin step.

        The finite Fourier grid is the projector. Use the repository's T⁴
        damping law, extrapolated above T_lambda for a hot-bath stress test.
        This is a finite-cutoff classical field, not an equilibrium melting
        temperature prediction. mu_target is in eV. For complex unit-variance
        noise the fluctuation-dissipation variance is 2*alpha*kBT / cell area.
        """
        if not (0 < dt_fs < math.inf and 0 <= temperature_k < math.inf):
            raise ValueError("Expected positive dt_fs and nonnegative finite temperature")
        if not (0 <= gamma_0 < math.inf and math.isfinite(mu_target)):
            raise ValueError("Expected finite mu_target and nonnegative finite gamma_0")
        psi = self.step(psi, dt_fs)
        alpha = gamma_0 * (temperature_k / T_LAMBDA_K) ** 4 * dt_fs / HBAR_EV_FS
        if not alpha:
            return psi
        noise = torch.randn(psi.shape, dtype=psi.dtype, device=psi.device, generator=generator)
        noise *= math.sqrt(2 * alpha * KB_EV_PER_K * temperature_k / self.dv)
        # Midpoint kinetic diffusion with a Heun correction for the interaction.
        linear = self.kinetic - mu_target
        rhs = fft2(noise) - alpha * linear * fft2(psi)

        def increment(local):
            return ifft2((rhs - alpha * fft2(local)) / (1 + 0.5 * alpha * linear))

        local = self.chemical_potential_field(psi) * psi
        trial = psi + increment(local)
        updated = self.chemical_potential_field(trial) * trial
        return psi + increment(0.5 * (local + updated))
