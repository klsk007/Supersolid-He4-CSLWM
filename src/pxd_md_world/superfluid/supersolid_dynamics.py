"""Phase coexistence and collective dynamics of the nonlocal helium functional.

Lengths are in Å, time in fs and bulk number densities in Å⁻³. Coexistence
is between the two specified stationary branches in a finite periodic cell.
No conversion to an experimental absolute pressure is implied.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor
from torch.fft import fft2, ifft2

from ..units import KB_EV_PER_K
from .autoencoder import plaquette_winding
from .oracle_ot_gpe import HBAR_EV_FS, KINETIC_EV_A2, RHO0, density_kernel, wavevectors
from .supersolid import EV_PER_A3_TO_BAR, SupersolidOTGPE


@torch.no_grad()
def compute_maxwell_coexistence(
    oracle: SupersolidOTGPE,
    densities: Sequence[float],
    *,
    relax_steps: int = 400,
    tol_bar: float = 1e-7,
) -> dict:
    """Find the common tangent by parametrizing both branches by the SS density.

    Follow the crystal down from the dense end of the supplied bulk densities,
    stopping at loss of order or positive compressibility. At each *measured*
    SS chemical potential invert the monotone uniform equation of state.
    Refine the zero of P_SS - P_SF with fresh fixed-N minimizations. The
    fractional density jump is relative to the coexisting liquid.
    """
    oracle = oracle._double_grid()
    grid = sorted(set(map(float, densities)), reverse=True)
    if len(grid) < 2 or not all(0 < d < math.inf for d in grid) or not tol_bar > 0:
        raise ValueError("Provide a positive density grid bracketing coexistence and tol_bar > 0")
    k0 = float(oracle.kernel[0, 0]) * oracle.slab_thickness

    def sample(density, initial):
        psi = oracle.relax_ground_state(
            density, psi=initial, steps=relax_steps, seed_amplitude=0.32, tol=1e-12
        )
        oracle._check_stationary(psi)
        state = oracle.thermodynamic_state(psi)
        mu = state["mu_ev"]
        # Uniform mu = K(0)*x + c4*x^3 + c6*x^5, x = rho - rho0.
        x = mu / k0
        for _ in range(32):
            error = k0 * x + oracle.c4 * x**3 + oracle.c6 * x**5 - mu
            x -= error / (k0 + 3 * oracle.c4 * x**2 + 5 * oracle.c6 * x**4)
            if abs(error) < 1e-17:
                break
        uniform = torch.full_like(psi, math.sqrt((RHO0 + x) * oracle.slab_thickness))
        sf = oracle.thermodynamic_state(uniform)
        return psi, dict(
            rho_ss=density,
            rho_sf=RHO0 + x,
            mu_ss_k=mu / KB_EV_PER_K,
            mu_sf_k=sf["mu_ev"] / KB_EV_PER_K,
            omega_sf_bar=-sf["pressure_bar"],
            omega_ss_bar=-state["pressure_bar"],
            delta_p_bar=state["pressure_bar"] - sf["pressure_bar"],
        )

    rows = []
    psi = bracket = None
    for density in grid:
        psi, row = sample(density, psi)
        if oracle.crystalline_observables(psi)["h6"] < 0.5:
            break
        if rows and row["mu_ss_k"] >= rows[-1]["mu_ss_k"]:
            break
        if rows and row["delta_p_bar"] <= 0 <= rows[-1]["delta_p_bar"]:
            bracket = row, rows[-1], psi
        rows.append(row)
    if bracket is None:
        raise ValueError("No equal-mu pressure crossing on the ordered, stable branch")
    lo, hi, psi = bracket
    for _ in range(48):
        weight = -lo["delta_p_bar"] / (hi["delta_p_bar"] - lo["delta_p_bar"])
        density = lo["rho_ss"] + weight * (hi["rho_ss"] - lo["rho_ss"])
        psi, root = sample(density, psi)
        if abs(root["delta_p_bar"]) <= tol_bar:
            break
        if root["delta_p_bar"] > 0:
            hi = root
        else:
            lo = root
    else:
        raise RuntimeError("Coexistence pressure did not converge")
    if oracle.crystalline_observables(psi)["h6"] < 0.5:
        raise ValueError("Ordered branch lost during crossing refinement")
    if root["rho_ss"] <= root["rho_sf"] or oracle.roton_gap(root["rho_sf"])[2]:
        raise ValueError("Crossing does not have a stable, lower-density liquid")
    return dict(
        **root,
        p_coex_bar=-root["omega_ss_bar"],
        mu_coex_k=root["mu_ss_k"],
        density_jump_ratio=root["rho_ss"] / root["rho_sf"] - 1,
        curve=list(reversed(rows)),
    )


def _minimum_image(delta, box):
    return delta - box * (delta / box).round()


def _pair_field(oracle, coords, core_radius):
    # A ratio of Jacobi theta_1 functions has one zero and one pole on
    # the torus. The residual quasi-period in y needs a linear phase.
    lx, ly = map(float, oracle.box)
    x, y = torch.meshgrid(
        *[
            torch.arange(n, device=oracle.k.device, dtype=oracle.k.dtype) * d
            for n, d in zip(oracle.shape, oracle.dx)
        ],
        indexing="ij",
    )
    phase = -2 * math.pi * (coords[0, 0] - coords[1, 0]) * y / (lx * ly)
    amplitude = torch.ones_like(x)
    for sign, (cx, cy) in zip((1, -1), coords):
        dx, dy = _minimum_image(x - cx, lx), _minimum_image(y - cy, ly)
        amplitude *= torch.tanh(torch.hypot(dx, dy) / core_radius)
        z = (math.pi / lx) * ((x - cx) + 1j * dy)
        periods = ((y - cy - dy) / ly).round()
        # Divide out the common real prefactor 2*q**(1/4).
        theta = z.sin()
        for n in range(1, 2 + math.ceil(math.sqrt(40 * lx / (math.pi * ly)))):
            qn = math.exp(-math.pi * ly / lx * n * (n + 1))
            theta += (-1) ** n * qn * ((2 * n + 1) * z).sin()
        phase += sign * (theta.angle() + periods * (math.pi - 2 * z.real))
    return amplitude, torch.exp(1j * phase)


@torch.no_grad()
def imprint_supersolid_vortex_pair(
    oracle: SupersolidOTGPE,
    psi_base: Tensor,
    pair_coords: Sequence[Sequence[float]],
    *,
    core_radius: float = 1.0,
    relax_steps: int = 200,
    dt_fs: float = 1.0,
) -> Tensor:
    """Imprint (+1,-1) at physical (x,y) points and minimize with fixed phase.

    Only amplitudes are varied, by normalized projected gradient descent
    with a spectral step estimate and energy backtracking. No constraint
    persists during subsequent real-time evolution.
    """
    coords = torch.as_tensor(pair_coords, dtype=oracle.k.dtype, device=oracle.k.device)
    if coords.shape != (2, 2) or not torch.isfinite(coords).all():
        raise ValueError("Expected two finite (x, y) core positions in Å")
    if not 0 < core_radius < math.inf or not 0 < dt_fs < math.inf or relax_steps < 0:
        raise ValueError("Invalid core radius, relaxation step or count")
    if (
        psi_base.shape != oracle.shape
        or not torch.isfinite(psi_base).all()
        or not psi_base.abs().any()
    ):
        raise ValueError("Expected a finite nonempty base field")
    coords = coords % oracle.box
    coords[1] = coords[0] + _minimum_image(coords[1] - coords[0], oracle.box)
    core, phase = _pair_field(oracle, coords, core_radius)
    phase *= torch.exp(1j * psi_base.angle())
    norm = psi_base.norm()

    def project(a):
        a = a.clamp_min(torch.finfo(a.dtype).eps)
        return a * (norm / a.norm())

    a = project(psi_base.abs() * core)
    energy = oracle.energy(phase * a)
    step = dt_fs / HBAR_EV_FS
    previous = None
    for _ in range(relax_steps):
        psi = phase * a
        kinetic = ifft2(oracle.kinetic * fft2(psi))
        grad = (phase.conj() * kinetic).real + oracle.chemical_potential_field(psi) * a
        grad -= a * ((grad * a).sum() / norm**2)
        if previous is not None:
            delta = a - previous[0]
            curvature = (delta * (grad - previous[1])).sum()
            if curvature > 0:
                step = delta.square().sum() / curvature
        previous = a, grad
        for _ in range(32):
            trial = project(a - step * grad)
            new_energy = oracle.energy(phase * trial)
            if new_energy <= energy:
                break
            step *= 0.5
        if new_energy >= energy:
            break
        a, energy = trial, new_energy
    field = phase * a
    winding = plaquette_winding(field)
    if (winding == 1).sum() != 1 or (winding == -1).sum() != 1 or winding.abs().sum() != 2:
        raise ValueError("Pair is unresolved on this grid")
    return field


def _track_pair(oracle, fields, background):
    """Locate signed zeros by minimizing |bilinear psi|² inside each winding cell."""
    winding = plaquette_winding(fields, axes=(1, 2))
    if not (winding.abs().sum((1, 2)) == 2).all() or winding.sum((1, 2)).any():
        raise ValueError("Expected exactly one vortex and one antivortex at every sample")
    cells = torch.stack([(winding == s).nonzero()[:, 1:] for s in (1, -1)], dim=1)
    x, y = cells.unbind(-1)
    nx, ny = oracle.shape
    t = torch.arange(len(fields), device=x.device)[:, None]

    def corners(values):
        a = values[t, x, y]
        b = values[t, (x + 1) % nx, y] - a
        c = values[t, x, (y + 1) % ny] - a
        d = values[t, (x + 1) % nx, (y + 1) % ny] - a - b - c
        return a, b, c, d

    a, b, c, d = corners(fields)
    u = v = torch.full_like(a.real, 0.5)
    for _ in range(10):
        f = a + b * u + c * v + d * u * v
        fu, fv = b + d * v, c + d * u
        det = (fu.conj() * fv).imag
        u = (u - (f.conj() * fv).imag / det).clamp(0, 1)
        v = (v - (fu.conj() * f).imag / det).clamp(0, 1)
    error = (a + b * u + c * v + d * u * v).abs()
    if not (error <= 100 * torch.finfo(u.dtype).eps * fields.abs().max()).all():
        raise ValueError("Cannot resolve a bilinear zero in every winding cell")
    pos = (cells + torch.stack((u, v), -1)) * oracle.k.new_tensor(oracle.dx)
    displacement = _minimum_image(pos.diff(dim=0), oracle.box).cumsum(dim=0)
    pos = torch.cat((pos[:1], pos[:1] + displacement))
    a, b, c, d = corners(background.expand_as(fields))
    aligned = (a + b * u + c * v + d * u * v) / background.mean()
    return pos, aligned, winding[t, x, y]


@torch.no_grad()
def compare_vortex_pinning(
    oracle: SupersolidOTGPE,
    rho_sf: float,
    rho_ss: float,
    *,
    pair_coords: Sequence[Sequence[float]] | None = None,
    core_radius: float = 1.0,
    relax_steps: int = 200,
    phase_steps: int = 200,
    steps: int = 1200,
    dt_fs: float = 2.0,
    stride: int = 10,
) -> dict:
    """Matched neutral dipoles. Alignment uses the *unimprinted* crystal density.

    After fixed-phase preparation, allow phase backflow at fixed modulus in
    both samples. A bare continuum vortex in a crystal drives a large spurious
    divergence of current at release. Use a box spanning ≥10 lattice periods
    in x to separate pinning from short-range pair annihilation.
    """
    if not 0 < rho_sf < rho_ss or steps < 1 or stride < 1 or phase_steps < 0 or not dt_fs > 0:
        raise ValueError("Invalid densities or rollout parameters")
    sf = oracle.relax_ground_state(rho_sf, seed_amplitude=0)
    ss = oracle.relax_ground_state(rho_ss, seed_amplitude=0.35, tol=1e-11)
    # Put a density maximum at the origin for a reproducible crystal registry.
    peak = int(ss.abs().argmax())
    i, j = divmod(peak, oracle.shape[1])
    ss = ss.roll((-i, -j), (0, 1))
    if pair_coords is None:
        lx, ly = map(float, oracle.box)
        mx = max(1, round(math.sqrt(3) * lx / (2 * math.pi)))
        my = max(1, round(ly / (2 * math.pi)))
        separation = max(1, (mx - 1) // 2)
        x = ((mx - separation) // 2 + 0.5) * lx / mx
        y = (my // 2 + 1 / 6) * ly / my
        pair_coords = ((x, y), (x + separation * lx / mx, y))

    def run(base):
        psi = imprint_supersolid_vortex_pair(
            oracle, base, pair_coords, core_radius=core_radius, relax_steps=relax_steps
        )
        amplitude = psi.abs()
        scale = 1.5 / oracle.kinetic.max()
        for _ in range(phase_steps):
            trial = psi - scale * ifft2(oracle.kinetic * fft2(psi))
            psi = trial * (amplitude / trial.abs())
        # Check the topology even between output frames, in bounded blocks.
        saved = [psi]
        for start in range(0, steps, 64):
            block = oracle.rollout(psi, min(64, steps - start), dt_fs)[1:]
            loops = plaquette_winding(block, axes=(1, 2))
            if (loops.abs().sum((1, 2)) != 2).any() or loops.sum((1, 2)).any():
                raise ValueError("Vortex creation or annihilation during free evolution")
            saved.extend(
                block[i].clone() for i in range(len(block)) if (start + i + 1) % stride == 0
            )
            psi = block[-1]
        if steps % stride:
            saved.append(psi)
        fields = torch.stack(saved)
        background = base.abs().square()
        pos, alignment, charges = _track_pair(oracle, fields, background)
        dy = (pos - pos[:1])[:, :, 1].mean(1)
        norm = fields.abs().square().sum((1, 2))
        energy = torch.stack([oracle.energy(p) for p in fields])
        return dict(
            pressure_bar=oracle.thermodynamic_state(base)["pressure_bar"],
            positions=pos,
            dy=dy,
            charges=charges,
            core_density_ratio=alignment,
            background=background / background.mean(),
            density=fields[0].abs().square() / background.mean(),
            phase=fields[0].angle(),
            final_density=fields[-1].abs().square() / background.mean(),
            final_phase=fields[-1].angle(),
            norm_drift=norm / norm[0] - 1,
            energy_drift=energy / energy[0] - 1,
        )

    times = (
        torch.arange(0, steps + stride, stride, device=ss.device, dtype=ss.real.dtype).clamp_max(
            steps
        )
        * dt_fs
    )
    return dict(time_fs=times, sf=run(sf), ss=run(ss), f_s=oracle.superfluid_fraction(ss)["f_s"])


def _response_peaks(power: Tensor, energy: Tensor, threshold: float) -> tuple[Tensor, Tensor]:
    """Track up to two dominant resonances resolved across all driven k."""
    density, current, phase = power.unbind(-1)
    # A density line must also carry longitudinal current. The geometric
    # mean prevents different physical units from favoring one channel.
    joint = (density * current).sqrt()
    mid = joint[1:-1]
    peaks = (mid > joint[:-2]) & (mid > joint[2:]) & (mid > threshold * joint.amax(0))
    count = min(2, int(peaks.sum(0).min()))
    if not count:
        raise ValueError("No common resonances resolved. Increase the sampling duration.")
    indices = mid.masked_fill(~peaks, 0).topk(count, dim=0).indices.sort(dim=0).values + 1
    # Sub-bin parabolic interpolation of log power at a Hann peak.
    log_power = joint.clamp_min(torch.finfo(joint.dtype).tiny).log()
    left, center, right = [log_power.gather(0, indices + i) for i in (-1, 0, 1)]
    shift = (right - left) / (2 * (2 * center - left - right))
    weights = phase.gather(0, indices) / current.gather(0, indices)
    return (indices + shift) * energy[1], weights


@torch.no_grad()
def compute_dual_goldstone_spectra(
    oracle: SupersolidOTGPE,
    psi_ground: Tensor,
    *,
    steps: int = 8192,
    dt_fs: float = 12.0,
    stride: int = 16,
    modes: int = 4,
    amplitude: float = 1e-3,
    peak_threshold: float = 1e-3,
) -> dict[str, Tensor]:
    """Density and longitudinal-current response to a weak multimode impulse.

    Use a long slab with many cells along x and one full cell along y.
    S and S_j are one-sided Hann periodograms (energy bins by positive kx)
    per particle, in number and number × (Å/fs)² respectively. The impulse
    sets the line intensities, so only the resonant frequencies are intrinsic.
    energy_k and branches_k give ℏω/kB in kelvin. Branches are ordered by
    increasing energy at each k. phase_weight is the power ratio of the
    superfluid velocity j_x/ρ to the total flux divided by mean density,
    evaluated at each peak. It is unity in the linear uniform fluid.
    """
    nx = oracle.shape[0]
    if not 0 < modes < (nx + 1) // 2 or not 0 < amplitude < math.inf:
        raise ValueError("Expected positive amplitude and positive sub-Nyquist x modes")
    if stride < 1 or steps % stride or steps < 8 * stride or not 0 < dt_fs < math.inf:
        raise ValueError("Expected a positive time step and at least eight complete strides")
    if not 0 < peak_threshold < 1:
        raise ValueError("Expected a relative peak threshold between zero and one")
    if psi_ground.shape != oracle.shape or not torch.isfinite(psi_ground).all():
        raise ValueError("Expected a finite ground state on the oracle grid")
    rho_bar = psi_ground.abs().square().mean()
    if not rho_bar > 0:
        raise ValueError("A nonempty field is required")
    kx = oracle.k[1 : modes + 1, 0, 0]
    x = torch.arange(nx, dtype=kx.dtype, device=kx.device) * oracle.dx[0]
    # Cosine log-amplitude and sine phase pulses. Restore particle number.
    pulse = torch.exp(1j * x[:, None] * kx).sum(1, keepdim=True)
    psi = psi_ground * torch.exp(amplitude * pulse)
    psi *= (rho_bar / psi.abs().square().mean()).sqrt()

    wave = oracle.k[..., 0].clone()
    if nx % 2 == 0:
        wave[nx // 2] = 0  # Derivative of the Nyquist cosine at sample points.
    samples = []
    # Project in blocks to avoid storing the entire space-time trajectory.
    for start in range(0, steps, 64 * stride):
        length = min(steps - start, 64 * stride)
        block = oracle.rollout(psi, length, dt_fs, stride=stride)
        psi = block[-1]
        fields = block[1:] if start else block
        rho = fields.abs().square()
        grad = torch.fft.ifft2(1j * wave * torch.fft.fft2(fields))
        current = (2 * KINETIC_EV_A2 / HBAR_EV_FS) * (fields.conj() * grad).imag
        phase_flow = rho_bar * current / rho.clamp_min(torch.finfo(rho.dtype).tiny)
        lines = torch.stack([f.sum(-1) for f in (rho, current, phase_flow)], dim=-1)
        samples.append(torch.fft.fft(lines, dim=1)[:, 1 : modes + 1] * oracle.dv)

    signal = torch.cat(samples)
    n = len(signal)
    window = torch.hann_window(n, periodic=False, dtype=kx.dtype, device=kx.device)
    signal = (signal - signal.mean(0)) * window[:, None, None]
    power = torch.fft.fft(signal, dim=0).abs().square()
    number = rho_bar * math.prod(oracle.shape) * oracle.dv
    power /= number * n * window.square().sum()
    # Fold ±ω at fixed positive kx. Neither DC nor Nyquist is doubled.
    power[1 : (n + 1) // 2] += power[n // 2 + 1 :].flip(0)
    power = power[: n // 2 + 1]
    energy = torch.fft.rfftfreq(n, stride * dt_fs, dtype=kx.dtype, device=kx.device)
    energy *= 2 * math.pi * HBAR_EV_FS / KB_EV_PER_K
    branches, weights = _response_peaks(power, energy, peak_threshold)
    return {
        "kx": kx,
        "energy_k": energy,
        "S": power[..., 0],
        "S_j": power[..., 1],
        "branches_k": branches,
        "phase_weight": weights,
    }


def _parallel_flow(
    oracle: SupersolidOTGPE, psi: Tensor, mean_density: float, twist: float, options: dict
) -> tuple[Tensor, float]:
    """Odd part of the number current in units of the rigid current and NCRI."""
    q = twist / oracle.box[0]
    if KINETIC_EV_A2 * q**2 < 1e-14:
        raise ValueError("Twist energy too small to resolve on this grid")
    oracle._check_stationary(psi)
    current = torch.zeros_like(psi.real)
    lowering = 0.0
    for sign in (-1, 1):
        angles = (sign * twist, 0.0)
        state = oracle.relax_ground_state(mean_density, psi=psi, phase_twist=angles, **options)
        oracle._check_stationary(state, angles)
        p_x = torch.fft.ifft2((oracle.k[..., 0] + sign * q) * torch.fft.fft2(state))
        current += sign * (state.conj() * p_x).real
        lowering += oracle.energy(psi, angles) - oracle.energy(state, angles)
    rigid_energy = KINETIC_EV_A2 * mean_density * oracle.volume * q**2
    return current / (2 * q * mean_density * oracle.slab_thickness), float(
        1 - lowering / (2 * rigid_energy)
    )


@torch.no_grad()
def build_bicrystal_grain_boundary(
    oracle: SupersolidOTGPE,
    mean_density: float,
    *,
    tilt_deg: float = 15.0,
    relax_steps: int = 500,
    twist: float = 0.05,
    core_half_width: float = 0.4,
) -> dict:
    """Compare a relaxed mirror bicrystal and a single grain in the same periodic box.

    Fold y about the two interfaces and shift the lattice by half a primitive
    vector to put the mirror planes between sites. Snap reciprocal indices to
    the torus, closing the third vector exactly. For a strain-free coincidence
    cell choose tilt_deg = degrees(atan(sqrt(3)/7)), Lx = sqrt(13)*2π/sqrt(3),
    Ly = 2*sqrt(3)*Lx or integer multiples. All constraints on the seed are
    removed during relaxation. The reported core current averages over both
    strips of the specified half-width (Å). Bulk samples are at least one
    lattice constant from either interface. The current map is in units of
    the rigid response, so its mean checks the twist-energy curvature.
    """
    oracle = oracle._double_grid()
    a = 2 * math.pi / math.sqrt(3)
    if not (0 < tilt_deg < 30 and 0 < twist < math.pi and 0 < core_half_width < a):
        raise ValueError("Expected a nontrivial hexagonal tilt, small twist and narrow core")
    nx, ny = oracle.shape
    x = torch.arange(nx, dtype=oracle.k.dtype, device=oracle.k.device)[:, None] / nx
    y = torch.arange(ny, dtype=oracle.k.dtype, device=oracle.k.device) / ny
    distance = ((y % 0.5) - 0.25).abs() * oracle.box[1]
    core, bulk = distance <= core_half_width, distance >= a
    if not (core.any() and bulk.any()):
        raise ValueError("Grid must resolve the boundary cores and contain grain interiors")

    angle = math.radians(tilt_deg)
    c, s = math.cos(angle), math.sin(angle)
    g = oracle.k.new_tensor([[math.sqrt(3) * c - s, math.sqrt(3) * s + c], [-2 * s, 2 * c]])
    indices = (g * oracle.box / (2 * math.pi)).round()
    if torch.linalg.det(indices).abs() < 1:
        raise ValueError("Cell too small for two independent crystal wavevectors")

    def relax(y_coordinate: Tensor) -> Tensor:
        phase = (
            2 * math.pi * (indices[:, 0, None, None] * x + indices[:, 1, None, None] * y_coordinate)
        )
        p, q = phase
        seed = 1 + 0.25 * (q.cos() - p.cos() - (p - q).cos())
        return oracle.relax_ground_state(mean_density, psi=seed, **options)

    # dt_fs sets the scale of the implicit kinetic preconditioner; step
    # lengths are selected by the minimizer's energy line search.
    options = dict(steps=relax_steps, dt_fs=120.0, tol=1e-10)
    bi = relax(((y + 0.25) % 1 - 0.5).abs())
    single = relax(y - 0.25)
    current, fraction = _parallel_flow(oracle, bi, mean_density, twist, options)
    _, single_fraction = _parallel_flow(oracle, single, mean_density, twist, options)
    profile = current.mean(dim=0)
    return dict(
        rho=bi.abs().square() / oracle.slab_thickness,
        current_x=current,
        current_profile=profile,
        gb_mask=core,
        bulk_mask=bulk,
        current_ratio=float(profile[core].mean() / profile[bulk].mean()),
        f_s_parallel=fraction,
        f_s_bulk=single_fraction,
        pressure_bar=oracle.thermodynamic_state(bi)["pressure_bar"],
        tilt_deg=tilt_deg,
    )


@torch.no_grad()
def verify_supersolid_3d(
    mean_density: float = 1.83 * RHO0,
    *,
    size: int = 24,
    twist: float = 0.05,
    seed: int = 17,
    relax_steps: int = 800,
    c4: float = 0.18,
    c6: float = 0.0,
) -> dict:
    """Relax a noisy uniform cube and measure finite twists along all three axes.

    This is the 3D extension of the slab's energy, using the same bulk
    density kernel and local terms with a full 3D FFT. Set the box so that
    the (2,2,0) shell has |k| = 2 Å⁻¹. No Fourier peaks or lattice sites are
    seeded. The output structure is S(k)/N in unshifted FFT order.
    """
    if not (0 < mean_density < math.inf and 0 < twist < math.pi and relax_steps > 0):
        raise ValueError("Expected positive mean density, twist below π and relaxation steps")
    if not (size >= 8 and 0 < c4 < math.inf and 0 <= c6 < math.inf):
        raise ValueError("Expected a resolved cube and finite c4 > 0, c6 >= 0")

    length = 2 * math.sqrt(2) * math.pi
    if KINETIC_EV_A2 * (twist / length) ** 2 < 1e-14:
        raise ValueError("Twist energy too small to resolve on this grid")
    dx = length / size
    shape = (size,) * 3
    k = wavevectors(shape, dx)
    kinetic = KINETIC_EV_A2 * k.square().sum(-1)
    kernel = density_kernel(k.norm(dim=-1))
    target = math.sqrt(math.prod(shape) * mean_density)

    def energy(state: Tensor, dispersion: Tensor) -> Tensor:
        # As in the slab, use Parseval for both quadratic forms. Divide
        # energy by dx³ and the kinetic coefficient to scale the optimizer.
        delta = state.abs().square() - RHO0
        spectral = dispersion * torch.fft.fftn(state).abs().square()
        spectral += 0.5 * kernel * torch.fft.fftn(delta).abs().square()
        local = c4 * delta**4 / 4 + c6 * delta**6 / 6
        return (spectral.mean() + local.sum()) / KINETIC_EV_A2

    def normalize(state: Tensor) -> Tensor:
        return state * (target / state.norm())

    # Invertible kinetic preconditioning of the variational coordinates.
    # The line search always evaluates the physical, fixed-number field.
    scale = (1 + kinetic / 0.003).sqrt()

    def transform(field: Tensor, factor: Tensor) -> Tensor:
        out = torch.fft.ifftn(torch.fft.fftn(field) * factor)
        return out if field.is_complex() else out.real

    def relax(initial: Tensor, dispersion: Tensor) -> Tensor:
        trial = transform(normalize(initial), scale).requires_grad_()
        solver = torch.optim.LBFGS(
            [trial],
            history_size=10,
            line_search_fn="strong_wolfe",
            tolerance_grad=1e-8,
            tolerance_change=1e-12,
            max_iter=relax_steps,
        )

        def physical() -> Tensor:
            return normalize(transform(trial, scale.reciprocal()))

        def closure() -> Tensor:
            solver.zero_grad()
            loss = energy(physical(), dispersion)
            loss.backward()
            return loss

        solver.step(closure)
        return physical()

    def structure_factor(rho: Tensor) -> Tensor:
        return torch.fft.fftn(rho - rho.mean()).abs().square() / rho.sum() ** 2

    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn(shape, dtype=k.dtype, generator=generator)
    initial = normalize(1 + 1e-3 * noise)
    ground = relax(initial, kinetic)
    rho = ground.square()
    delta = rho - RHO0
    potential = torch.fft.ifftn(kernel * torch.fft.fftn(delta)).real + c4 * delta**3 + c6 * delta**5
    hpsi = torch.fft.ifftn(kinetic * torch.fft.fftn(ground)).real + potential * ground
    residual = (hpsi - ground * ((hpsi * ground).sum() / target**2)).norm() / target
    if not residual < 1e-8:
        raise RuntimeError(f"Unrelaxed 3D state (residual {float(residual):.3g} eV)")
    structure = structure_factor(rho)
    fractions, bounds = [], []
    q = twist / length
    for axis in range(3):
        lowering = 0.0
        for sign in (-1, 1):
            dispersion = kinetic + KINETIC_EV_A2 * (2 * sign * q * k[..., axis] + q**2)
            state = relax(ground.to(torch.complex128), dispersion)
            lowering += energy(ground, dispersion) - energy(state, dispersion)
        fractions.append(float(1 - lowering / (2 * target**2 * q**2)))
        profile = rho.mean(tuple(i for i in range(3) if i != axis))
        bounds.append(float(1 / (profile.mean() * profile.reciprocal().mean())))

    mu_n = (kinetic * torch.fft.fftn(ground).abs().square()).mean() + (rho * potential).sum()
    pressure = (mu_n - energy(ground, kinetic) * KINETIC_EV_A2) / ground.numel()
    return dict(
        rho=rho,
        structure=structure,
        dx=dx,
        residual_ev=float(residual),
        pressure_bar=float(pressure * EV_PER_A3_TO_BAR),
        initial_bragg_peak=float(structure_factor(initial.square()).max()),
        bragg_peak=float(structure.max()),
        k_peak=float(k.norm(dim=-1).flatten()[structure.argmax()]),
        f_s_axes=fractions,
        f_s=sum(fractions) / 3,
        leggett_axes=bounds,
        leggett=sum(bounds) / 3,
    )
