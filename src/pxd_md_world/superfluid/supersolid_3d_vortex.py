"""Vortex lines, crystalline order and coarse dynamics in periodic helium cells.

This single-order-parameter, nonlocal mean-field model is analogous to
dipolar BEC supersolid experiments and phenomenological high-pressure ⁴He
TD-DFT. It does not establish supersolidity in solid helium. Many-body
PIMC finds f_s = 0 in ideal defect-free hcp ⁴He.

Coordinates are in Å, times in fs, energies in eV, and densities in Å⁻³.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
from torch import Tensor
from torch.fft import fftn, ifftn

from .autoencoder import RotonAutoencoder, plaquette_winding
from .hamiltonian import LatentHamiltonian
from .integrator import DissipativeLatentBaseline, UnitarySymplecticIntegrator
from .oracle_ot_gpe import HBAR_EV_FS, KINETIC_EV_A2, RHO0, density_kernel, wavevectors
from .supersolid import SupersolidOTGPE
from .supersolid_cslwm import _drift
from .supersolid_dynamics import _pair_field


class SupersolidOTGPE3D(torch.nn.Module):
    """Cubic-grid extension of SupersolidOTGPE with the same bulk functional.

    The BCC seed places the first {110} shell near 2 Å⁻¹. For m conventional
    cells use a side length of m π√2 Å. Double precision throughout.
    """

    def __init__(self, shape: Sequence[int], dx: float, *, c4: float = 0.18, c6: float = 0.0):
        super().__init__()
        if len(shape) != 3 or not (0 < c4 < math.inf and 0 <= c6 < math.inf):
            raise ValueError("Expected a 3D grid, finite c4 > 0 and c6 >= 0")
        k = wavevectors(shape, dx)
        self.shape = tuple(shape)
        self.dx = (dx,) * 3
        self.dv = dx**3
        self.volume = self.dv * math.prod(shape)
        self.c4, self.c6 = c4, c6
        self.register_buffer("k", k)
        self.register_buffer("box", k.new_tensor(shape) * dx)
        self.register_buffer("kinetic", KINETIC_EV_A2 * k.square().sum(-1))
        self.register_buffer("kernel", density_kernel(k.norm(dim=-1)))

    def chemical_potential_field(self, psi: Tensor) -> Tensor:
        """Interaction derivative, with a real FFT for the density convolution."""
        if psi.shape != self.shape:
            raise ValueError("Expected one field on the 3D grid")
        x = psi.abs().square() - RHO0
        spectrum = torch.fft.rfftn(x)
        mu = torch.fft.irfftn(self.kernel[..., : spectrum.size(-1)] * spectrum, s=self.shape)
        mu = mu + self.c4 * x**3
        if self.c6:
            mu = mu + self.c6 * x**5
        return mu

    def _dispersion(self, phase_twist):
        if len(phase_twist) != 3 or not all(map(math.isfinite, phase_twist)):
            raise ValueError("Expected three finite twist angles")
        if any(phase_twist):
            q = self.k.new_tensor(phase_twist) / self.box
            return KINETIC_EV_A2 * (self.k + q).square().sum(-1)
        return self.kinetic

    def energy(self, psi: Tensor, phase_twist=(0.0, 0.0, 0.0)) -> Tensor:
        """Total energy at fixed boundary angles, including both local terms."""
        if psi.shape != self.shape:
            raise ValueError("Expected one field on the 3D grid")
        kinetic = self._dispersion(phase_twist)
        x = psi.abs().square() - RHO0
        spectral = kinetic * fftn(psi).abs().square() + 0.5 * self.kernel * fftn(x).abs().square()
        local = self.c4 * x**4 / 4 + self.c6 * x**6 / 6
        return self.dv * (spectral.mean() + local.sum())

    @torch.enable_grad()
    def relax_ground_state(
        self,
        mean_density: float,
        *,
        psi: Tensor | None = None,
        steps: int = 200,
        phase_twist=(0.0, 0.0, 0.0),
        seed_amplitude: float = 0.45,
        origin_shift: float = 0.0,
    ) -> Tensor:
        """Fixed-N minimization on the BCC branch, or from a user-specified seed.

        Use the kinetic preconditioning and variational coordinates of
        verify_supersolid_3d. The origin shift is in grid spacings along
        each axis. No restriction to BCC modes during relaxation.
        """
        if not 0 < mean_density < math.inf or steps < 0:
            raise ValueError("Expected positive density and a nonnegative iteration count")
        if len(phase_twist) != 3 or not all(map(math.isfinite, phase_twist)):
            raise ValueError("Expected three finite twist angles")
        if psi is None:
            if not seed_amplitude:
                return torch.full_like(
                    self.kinetic, math.sqrt(mean_density), dtype=torch.complex128
                )
            cells = (self.box / (math.pi * math.sqrt(2))).round().clamp_min(1)
            x, y, z = torch.meshgrid(
                *[
                    (
                        (torch.arange(n, device=self.k.device, dtype=self.k.dtype) - origin_shift)
                        * (2 * math.pi * m / n)
                    ).cos()
                    for n, m in zip(self.shape, cells)
                ],
                indexing="ij",
            )
            psi = 1 + seed_amplitude * (x * y + y * z + z * x)
        if psi.shape != self.shape or not torch.isfinite(psi).all() or not psi.abs().any():
            raise ValueError("Expected a finite nonempty initial field")
        complex_field = psi.is_complex() or any(phase_twist)
        psi = psi.to(self.k.device, torch.complex128 if complex_field else torch.float64)
        scale = (1 + self.kinetic / 0.003).sqrt()
        target = math.sqrt(mean_density * psi.numel())

        def transform(x, factor):
            field = ifftn(fftn(x) * factor)
            return field if x.is_complex() else field.real

        trial = transform(psi.detach() * (target / psi.norm()), scale).detach().requires_grad_()
        solver = torch.optim.LBFGS(
            [trial],
            history_size=10,
            line_search_fn="strong_wolfe",
            max_iter=steps,
            tolerance_grad=1e-8,
            tolerance_change=1e-12,
        )

        def physical():
            state = transform(trial, scale.reciprocal())
            return state * (target / state.norm())

        def closure():
            solver.zero_grad()
            loss = self.energy(physical(), phase_twist) / (KINETIC_EV_A2 * self.dv)
            loss.backward()
            return loss

        if steps:
            solver.step(closure)
        return physical().detach().to(torch.complex128)

    def _check_stationary(self, psi, angles=(0.0, 0.0, 0.0)):
        """Require a small projected residual in eV before taking second differences."""
        hpsi = (
            ifftn(self._dispersion(angles) * fftn(psi)) + self.chemical_potential_field(psi) * psi
        )
        mu = (psi.conj() * hpsi).real.sum() / psi.abs().square().sum()
        residual = (hpsi - mu * psi).norm() / psi.norm()
        if not residual < 1e-8:
            raise RuntimeError(f"Unrelaxed state (residual {float(residual):.3g} eV)")

    @torch.no_grad()
    def superfluid_fraction(self, ground: Tensor, *, twist: float = 0.05) -> dict:
        """Fixed-N stiffness from the relaxed symmetric twist curvature.

        First re-minimize at zero twist. Otherwise ordinary descent from an
        imperfect seed is counted as a response and amplified by 1/twist².
        The seed selects a local branch. This requires a stationary solution
        on that branch at all three angles.
        """
        if not 0 < twist < math.pi:
            raise ValueError("Expected a positive twist below π")
        if KINETIC_EV_A2 * (twist / self.box.max()) ** 2 < 1e-14:
            raise ValueError("Twist energy too small to resolve on this grid")
        rho = float(ground.abs().double().square().mean())
        ground = self.relax_ground_state(rho, psi=ground)
        self._check_stationary(ground)
        fractions = []
        for axis in range(3):
            lowering = 0.0
            for sign in (-1, 1):
                angles = [0.0] * 3
                angles[axis] = sign * twist
                state = self.relax_ground_state(rho, psi=ground, phase_twist=angles)
                self._check_stationary(state, angles)
                lowering += self.energy(ground, angles) - self.energy(state, angles)
            rigid = KINETIC_EV_A2 * self.volume * rho * (twist / self.box[axis]) ** 2
            fractions.append(float(1 - lowering / (2 * rigid)))
        return dict(f_s_axes=fractions, f_s=sum(fractions) / 3)

    def rollout(self, psi: Tensor, steps: int, dt_fs: float, *, stride: int = 1) -> Tensor:
        """Kinetic–interaction–kinetic Strang steps, saving the last partial stride."""
        if psi.shape != self.shape or steps < 0 or stride <= 0 or not math.isfinite(dt_fs):
            raise ValueError("Invalid field, step count, stride or time step")
        tau = -1j * dt_fs / HBAR_EV_FS
        half = torch.expm1(0.5 * tau * self.kinetic)
        full = torch.expm1(tau * self.kinetic)

        def kick(field, increment):
            return field + ifftn(increment * fftn(field))

        saved = [psi]
        for start in range(0, steps, stride):
            # Fuse adjacent kinetic half steps within each output interval.
            size = min(stride, steps - start)
            psi = kick(psi, half)
            for i in range(size):
                psi = psi * torch.exp(tau * self.chemical_potential_field(psi))
                psi = kick(psi, half if i == size - 1 else full)
            saved.append(psi)
        return torch.stack(saved)

    def step(self, psi: Tensor, dt_fs: float) -> Tensor:
        return self.rollout(psi, 1, dt_fs)[-1]


def plaquette_winding_3d(psi: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Signed integer flux through yz, xz and xy faces with positive normals.

    Use the cyclic order (z,x) on the xz face so that the discrete divergence
    of the resulting dual-lattice current vanishes.
    """
    if psi.ndim != 3 or not psi.is_complex():
        raise ValueError("Expected a complex 3D field")
    return tuple(plaquette_winding(psi, axes) for axes in ((1, 2), (2, 0), (0, 1)))


def _spacing(dx, like):
    spacing = like.real.new_tensor(dx).expand(3)
    if not (spacing.isfinite() & (spacing > 0)).all():
        raise ValueError("Expected finite positive voxel spacings")
    return spacing


def vortex_line_length_3d(psi: Tensor, dx: float | Sequence[float]) -> float:
    """Dual-grid arclength in Å (axis-weighted face count, not a spline length)."""
    counts = torch.stack([w.abs().sum() for w in plaquette_winding_3d(psi)])
    return float((counts * _spacing(dx, psi)).sum())


def extract_vortex_points_3d(psi: Tensor, dx: float | Sequence[float]) -> Tensor:
    """Return an (N, 3) tensor of piercing plaquette centers, in Å."""
    axis, *ijk = torch.stack(plaquette_winding_3d(psi)).nonzero().T
    offset = 0.5 * (1 - torch.nn.functional.one_hot(axis, 3))
    return (torch.stack(ijk, dim=-1) + offset.to(psi.real.dtype)) * _spacing(dx, psi)


@torch.no_grad()
def _relax_pinned(
    oracle, psi_base: Tensor, core: Tensor, phase: Tensor, relax_steps: int, dt_fs: float
) -> Tensor:
    """Minimize over positive amplitudes at fixed norm and phase, in 2D or 3D.

    As in imprint_supersolid_vortex_pair, use a spectral gradient step
    with backtracking. dt_fs sets its initial scale in imaginary time.
    Pass the full unit-modulus phase, including any background flow.
    """
    if relax_steps < 0 or not 0 < dt_fs < math.inf:
        raise ValueError("Expected nonnegative relaxation count and positive finite time step")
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
        kinetic = torch.fft.ifftn(oracle.kinetic * torch.fft.fftn(psi))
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
    return phase * a


@torch.no_grad()
def imprint_3d_orthogonal_vortices(
    oracle_3d: SupersolidOTGPE3D,
    psi_base: Tensor,
    *,
    offset_frac: float = 0.18,
    core_radius: float = 1.0,
    relax_steps: int = 120,
    dt_fs: float = 1.0,
) -> Tensor:
    """Launch two approaching, orthogonal dipoles in adjacent BCC channels.

    A Jacobi theta ratio including its quasi-period correction gives a
    seam-free pair on each torus. The dipoles are separated in y by
    offset_frac times the box width, rounded to whole cells. Place the
    zeros at plaquette centers to avoid sampling a singular phase.
    """
    o = oracle_3d
    if not 0 < offset_frac < 0.5 or not 0 < core_radius < math.inf:
        raise ValueError("Expected a fractional offset in (0, 1/2) and positive core radius")
    if psi_base.shape != o.shape or not psi_base.isfinite().all() or not psi_base.abs().any():
        raise ValueError("Expected a nonempty finite 3D base field")
    nx, ny, nz = o.shape
    gap = round(ny * offset_frac)
    if not 1 < gap < ny / 2:
        raise ValueError("Unresolved vortex separation on the y grid")

    def dipole(a, b, points):
        plane = SimpleNamespace(
            shape=(o.shape[a], o.shape[b]), dx=(o.dx[a], o.dx[b]), box=o.box[[a, b]], k=o.k
        )
        coords = (o.k.new_tensor(points).round() + 0.5) * o.k.new_tensor(plane.dx)
        return _pair_field(plane, coords, core_radius)

    # Along x, vorticity +x at smaller z translates toward -y.
    # Along z, vorticity +z at smaller x translates toward +y.
    y = ny // 2
    ax, az = min(2 * gap, (nx - 1) // 2), min(2 * gap, (nz - 1) // 2)
    cx, cz = nx // 2, nz // 2
    amp_z, phase_z = dipole(0, 1, [(cx - ax, y - gap), (cx, y - gap)])
    # Round the left site once. Rounding both half-integers independently
    # can change odd dipole separations by a full grid spacing.
    z0 = cz - az // 2
    amp_x, phase_x = dipole(1, 2, [(y, z0), (y, z0 + az)])
    core = amp_z[:, :, None] * amp_x
    phase = phase_z[:, :, None] * phase_x * torch.exp(1j * psi_base.angle())
    psi = _relax_pinned(o, psi_base, core, phase, relax_steps, dt_fs)
    counts = [int(w.abs().sum()) for w in plaquette_winding_3d(psi)]
    if counts != [2 * nx, 0, 2 * nz]:
        raise ValueError("Expected four resolved straight lines on the periodic grid")
    return psi


def _crossings(psi, background, axis, cells):
    """Bilinear complex zeros on occupied faces and the *unimprinted* density there."""
    directions = torch.eye(3, dtype=torch.long, device=psi.device)
    e, f = directions[(axis + 1) % 3], directions[(axis + 2) % 3]
    shape = cells.new_tensor(psi.shape)

    def coefficients(field):
        a, b, c, d = [field[tuple(((cells + s) % shape).T)] for s in (0, e, f, e + f)]
        return a, b - a, c - a, d - b - c + a

    # Eliminate v from a + bu + (c + du)v = 0 by taking a 2D cross
    # product with c + du. Check both roots, including near a junction
    # where Newton iteration from the face center can leave the face.
    def cross(x, y):
        return (x.conj() * y).imag

    a, b, c, d = coefficients(psi)
    A, B, C = cross(b, d), cross(a, d) + cross(b, c), cross(a, c)
    root = (B.square() - 4 * A * C).clamp_min(0).sqrt()
    q = -0.5 * (B + torch.copysign(root, B))
    # C/q also gives the linear solution for A=0.
    u = torch.stack([C / q, q / A])
    v = -((a + b * u) / (c + d * u)).real
    u, v = u.clamp(0, 1), v.clamp(0, 1)
    error = (a + u * b + v * c + u * v * d).abs().nan_to_num(nan=math.inf)
    residual, which = error.min(dim=0)
    if not (residual <= 1e-8 * psi.abs().amax()).all():
        raise ValueError("Unresolved vortex zero on a pierced face")
    u, v = [x.gather(0, which[None]).squeeze(0) for x in (u, v)]
    a, b, c, d = coefficients(background)
    density = a + u * b + v * c + u * v * d
    return cells + u[:, None] * e + v[:, None] * f, density


def _filament_stats(psi: Tensor, background: Tensor, dx) -> dict:
    """Connected components of occupied dual edges on the three-torus.

    Each winding face links its two incident cubes. A cube with >2 pierced
    faces is an unresolved junction, never evidence of reconnection by
    itself. Sum oriented steps around each component to distinguish winding
    lines from contractible loops. d_min uses the periodic distances between
    interpolated crossings on *different* components (zero if fewer than two).
    """
    wind = torch.stack(plaquette_winding_3d(psi))
    axis, *indices = wind.nonzero().T
    cells = torch.stack(indices, dim=1)
    incident = {}
    for edge, (a, cell) in enumerate(zip(axis.tolist(), cells.tolist())):
        incident.setdefault(tuple(cell), []).append(edge)
        cell[a] = (cell[a] - 1) % psi.shape[a]
        incident.setdefault(tuple(cell), []).append(edge)
    labels = np.arange(len(axis))
    for group in incident.values():
        if len(group) % 2:
            raise ValueError("Open vortex line")
        for edge in group[1:]:
            labels[labels == labels[edge]] = labels[group[0]]
    components, labels = np.unique(labels, return_inverse=True)
    periods = np.zeros((len(components), 3), dtype=int)
    np.add.at(periods, (labels, axis.numpy()), wind[wind != 0].numpy())
    if (periods % psi.shape).any():
        raise ValueError("Nonintegral period on a vortex component")
    points, density = _crossings(psi, background, axis, cells)
    spacing = _spacing(dx, psi)
    separation = 0.0
    if len(components) > 1:
        diff = points[:, None] - points[None, :]
        box = spacing.new_tensor(psi.shape)
        diff = (diff - (diff / box).round() * box) * spacing
        distinct = torch.from_numpy(labels[:, None] != labels[None, :])
        separation = float(diff.norm(dim=-1)[distinct].min())
    return dict(
        length=float(spacing[axis].sum()),
        separation=separation,
        components=len(components),
        threading=int(np.count_nonzero(periods.any(axis=1))),
        junctions=sum(len(edges) > 2 for edges in incident.values()),
        core_density_ratio=float(density.mean()) if len(axis) else 0.0,
    )


@dataclass(frozen=True)
class Reconnection3DResult:
    """Rows 0 and 1 are the uniform and BCC preparations, respectively.

    All trajectories include t=0. Fields are complex amplitudes, background
    is the vortex-free density divided by its mean. Length and separation
    are in Å. Threading counts components with nonzero torus winding.
    """

    time_fs: np.ndarray
    fields: np.ndarray
    background: np.ndarray
    length: np.ndarray
    separation: np.ndarray
    components: np.ndarray
    threading: np.ndarray
    junctions: np.ndarray
    bragg: np.ndarray
    local_bragg: np.ndarray
    core_density_ratio: np.ndarray
    norm_drift: np.ndarray
    energy_drift: np.ndarray
    f_s_axes: np.ndarray
    f_s: float
    settings: dict

    @property
    def first_loop_fs(self) -> np.ndarray:
        """First fully resolved frame of only contractible loops, NaN if absent."""
        resolved = (self.junctions == 0) & (self.threading == 0) & (self.components > 0)
        return np.where(resolved.any(axis=1), self.time_fs[resolved.argmax(axis=1)], np.nan)


def _bragg_3d(rho):
    modes = fftn(rho, dim=(-3, -2, -1)).flatten(-3)
    return (modes[..., 1:].abs().amax(-1) / modes[..., 0].abs()).square()


def _cell_peaks(rho, oracle):
    """Local Smax/N on nonoverlapping conventional cells (or commensurate blocks)."""
    cells = (oracle.box / (math.sqrt(2) * math.pi)).round().int().tolist()
    blocks = rho
    for i, (n, m) in enumerate(zip(oracle.shape, cells)):
        width = n // math.gcd(n, max(1, m))
        blocks = blocks.unfold(i + 1, width, width)
    return _bragg_3d(blocks)


@torch.no_grad()
def simulate_3d_vortex_reconnection(
    oracle_3d: SupersolidOTGPE3D,
    rho_sf: float,
    rho_ss: float,
    *,
    steps: int = 1360,
    dt_fs: float = 1.5,
    stride: int = 40,
    offset_frac: float = 0.18,
    core_radius: float = 1.0,
    relax_steps: int = 40,
) -> Reconnection3DResult:
    """Compare two free releases after identical fixed-phase preparation.

    Center the BCC seed on the plaquette grid. Use a finite number of
    descent steps for both preparations, since full minimization can
    nucleate density order in the metastable liquid. No pin or constraint
    remains in real time. The peak of a vortex-bearing liquid can include
    scattering by the cores themselves.
    """
    if not 0 < rho_sf < rho_ss < math.inf or steps < 1 or stride < 1 or not 0 < dt_fs < math.inf:
        raise ValueError("Invalid densities or rollout parameters")
    o = oracle_3d
    base = (
        o.relax_ground_state(rho_sf, seed_amplitude=0),
        o.relax_ground_state(rho_ss, origin_shift=0.5),
    )
    response = o.superfluid_fraction(base[1])
    setup = dict(offset_frac=offset_frac, core_radius=core_radius, relax_steps=relax_steps)
    trajectories = []
    for ground in base:
        reference = ground.abs().square()
        background = reference / reference.mean()
        initial = imprint_3d_orthogonal_vortices(o, ground, **setup)
        fields = o.rollout(initial, steps, dt_fs, stride=stride)
        rho = fields.abs().square()
        energy = torch.stack([o.energy(field) for field in fields])
        stats = [_filament_stats(field, background, o.dx) for field in fields]
        trajectories.append(
            dict(
                fields=fields.numpy(),
                background=background.numpy(),
                norm_drift=_drift(fields).numpy(),
                energy_drift=(energy / energy[0] - 1).abs().numpy(),
                bragg=_bragg_3d(rho).numpy(),
                local_bragg=_cell_peaks(rho, o).numpy(),
                **{key: [row[key] for row in stats] for key in stats[0]},
            )
        )
    return Reconnection3DResult(
        time_fs=np.append(np.arange(0, steps, stride), steps) * dt_fs,
        **{key: np.stack([row[key] for row in trajectories]) for key in trajectories[0]},
        f_s=response["f_s"],
        f_s_axes=np.array(response["f_s_axes"]),
        settings=dict(steps=steps, dt_fs=dt_fs, stride=stride, **setup),
    )


@dataclass(frozen=True)
class MeltingSweep:
    """One row per requested pair count, including the measured signed winding.

    Fields have shape (cases, nx, ny). Structure is S(k)/N in FFT order.
    Densities count both signs per Å² and energy differences are eV per atom.
    """

    pair_counts: np.ndarray
    vortex_density: np.ndarray
    bragg_peak: np.ndarray
    contrast: np.ndarray
    h6: np.ndarray
    excess_energy_ev: np.ndarray
    excess_kinetic_ev: np.ndarray
    fields: np.ndarray
    winding: np.ndarray
    structure: np.ndarray
    lattice_a: float
    seed: int
    core_radius: float
    relax_steps: int
    dt_fs: float


def _vortex_sites(oracle: SupersolidOTGPE, count: int, seed: int) -> Tensor:
    """A nested, disordered sequence of well-separated plaquette centers."""
    rng = torch.Generator(device=oracle.k.device).manual_seed(seed)
    candidates = torch.rand(
        (count, 8, 2), dtype=oracle.k.dtype, device=oracle.k.device, generator=rng
    )
    sites = []
    for group in candidates:
        # Best-candidate sampling in the periodic metric, independent of density.
        if sites:
            d = group[:, None] - torch.stack(sites)
            distances = ((d - d.round()) * oracle.box).norm(dim=-1)
            sites.append(group[distances.amin(dim=1).argmax()])
        else:
            sites.append(group[0])
    cells = (torch.stack(sites) * oracle.k.new_tensor(oracle.shape)).floor()
    return (cells + 0.5) * oracle.k.new_tensor(oracle.dx)


@torch.no_grad()
def sweep_vortex_induced_melting(
    oracle_2d: SupersolidOTGPE,
    rho_ss: float,
    pair_counts: Sequence[int] = (0, 1, 2, 4, 6, 8),
    *,
    core_radius: float = 1.0,
    relax_steps: int = 120,
    dt_fs: float = 1.0,
    seed: int = 0,
) -> MeltingSweep:
    """Compare equally relaxed neutral vortex populations in a periodic slab.

    Each case starts from the same triangular crystal. Successive pairs
    share earlier core positions with alternating charges in insertion order.
    Hold the total phase fixed while relaxing the modulus. Subtract the
    vortex-free total and kinetic energies separately, even if zero pairs
    were omitted from the requested output. Smax/N and h6 are measured
    on each field with the oracle's usual crystal diagnostics.

    This probes a finite-cell, fixed-winding disorder crossover. Its onset
    can depend on core placement, crystal stiffness and relaxation duration.
    """
    counts = np.asarray(pair_counts)
    if counts.ndim != 1 or not counts.size or counts.dtype.kind not in "iu" or counts.min() < 0:
        raise ValueError("Expected a nonempty sequence of nonnegative integer pair counts")
    oracle = oracle_2d
    if int(counts.max()) * 2 > math.prod(oracle.shape):
        raise ValueError("More vortices than plaquettes")
    if not 0 < core_radius < math.inf or not 0 < dt_fs < math.inf or relax_steps < 0:
        raise ValueError("Invalid core radius or relaxation parameters")
    counts = counts.astype(np.int64)
    base = oracle.relax_ground_state(rho_ss, seed_amplitude=0.35, dt_fs=150.0)
    # Fix the crystal registry independently of the random vortex positions.
    i, j = divmod(int(base.abs().argmax()), oracle.shape[1])
    base = base.roll((-i, -j), (0, 1))
    k0 = oracle.crystalline_observables(base)["k_peak"]
    if k0 <= 0:
        raise ValueError("Use a commensurate cell with crystalline order")

    samples = {0: base}
    if counts.max():
        core = torch.ones_like(base.real)
        phase = torch.ones_like(base)
        sites = _vortex_sites(oracle, 2 * int(counts.max()), seed)
        for pairs, coords in enumerate(sites.reshape(-1, 2, 2), start=1):
            a, p = _pair_field(oracle, coords, core_radius)
            core = core * a
            phase = phase * p
            # Remove the nearest integer flow winding on each axis. Without
            # this, adding periodic dipoles can also build up a bulk current.
            for axis, n in enumerate(oracle.shape):
                links = torch.angle(phase.conj() * phase.roll(-1, axis))
                turns = int((links.mean() * n / (2 * math.pi)).round())
                if turns:
                    x = torch.arange(n, dtype=base.real.dtype, device=base.device)
                    ramp = torch.exp((-2j * math.pi * turns / n) * x)
                    phase = phase * (ramp[:, None] if axis == 0 else ramp)
            if pairs in counts:
                samples[pairs] = _relax_pinned(oracle, base, core, phase, relax_steps, dt_fs)

    fields = torch.stack([samples[int(n)] for n in counts])
    winding = plaquette_winding(fields, axes=(1, 2))
    target = torch.as_tensor(counts, device=fields.device)
    if winding.abs().max() > 1 or any(
        ((winding == sign).sum((1, 2)) != target).any() for sign in (-1, 1)
    ):
        raise ValueError("The grid does not resolve all requested neutral pairs")
    obs = [oracle.crystalline_observables(field) for field in fields]
    number = oracle.dv * base.abs().square().sum()

    def kinetic(field):
        return oracle.dv * (oracle.kinetic * torch.fft.fft2(field).abs().square()).mean()

    def excess(function):
        energies = torch.stack([function(field) for field in fields])
        return ((energies - function(base)) / number).cpu().numpy()

    structure = torch.stack([o["S_k"] for o in obs]) / number
    return MeltingSweep(
        pair_counts=counts,
        vortex_density=2 * counts / float(oracle.box.prod()),
        bragg_peak=np.array([o["bragg_peak"] for o in obs]),
        contrast=np.array([o["contrast"] for o in obs]),
        h6=np.array([o["h6"] for o in obs]),
        excess_energy_ev=excess(oracle.energy),
        excess_kinetic_ev=excess(kinetic),
        fields=fields.cpu().numpy(),
        winding=winding.cpu().numpy(),
        structure=structure.cpu().numpy(),
        lattice_a=4 * math.pi / (math.sqrt(3) * k0),
        seed=seed,
        core_radius=core_radius,
        relax_steps=relax_steps,
        dt_fs=dt_fs,
    )


@dataclass(frozen=True)
class CSLWM3DResult:
    """Rows are fine oracle, folded CS-LWM and unconstrained CNN, respectively."""

    time_fs: np.ndarray
    initial_field: np.ndarray
    training_initial_fields: np.ndarray
    final_fields: np.ndarray
    bragg: np.ndarray
    norm_drift: np.ndarray
    field_rrmse: np.ndarray
    latent_norm_drift: np.ndarray
    rollout_ms: np.ndarray
    macro_oracle_ms: np.ndarray
    macro_oracle_rrmse: np.ndarray
    equivariance_error: float
    step_error: float
    fold_error: float
    speedup: float
    settings: dict

    @property
    def bragg_mae(self) -> np.ndarray:
        return np.abs(self.bragg - self.bragg[0]).mean(axis=1)

    @property
    def relative_rmse(self) -> np.ndarray:
        return np.sqrt((self.field_rrmse**2).mean(axis=1))


def _fit_3d_hamiltonian(h: LatentHamiltonian, z: Tensor, dt: float) -> None:
    """Midpoint regression of iℏ dz/dt on real dispersion and a shared interaction.

    Fit one real dispersion per (q, carrier) and the strength of an acoustic
    kernel acting on the coarse total density. Eliminate the diagonal terms
    analytically. A kinetic prior regularizes modes with little excitation.
    """
    mid = (0.5 * (z[:, :-1] + z[:, 1:])).flatten(0, 1)
    rate = (1j * HBAR_EV_FS / dt) * z.diff(dim=1).flatten(0, 1)
    rho = mid.abs().square().sum(-1) - h.reference.sum()
    # Use the same acoustic width as the 2D supersolid trainer. Each roton
    # carrier has its own diagonal dispersion, unconstrained by this width.
    h.kernel.copy_(torch.exp(-0.5 * h.q.square().sum(-1) / 0.6**2))
    mu = ifftn(h.kernel * fftn(rho, dim=(1, 2, 3)), dim=(1, 2, 3)).real
    x, v, y = (fftn(t, dim=(1, 2, 3), norm="forward") for t in (mid, mu[..., None] * mid, rate))

    def dot(a, b):
        return (a.conj() * b).real.mean(0)

    ridge = 1e-12 * h.reference.sum()
    xx = dot(x, x) + ridge
    xy = dot(x, y) + ridge * h.kinetic
    xv = dot(x, v)
    vv = (dot(v, v) - xv.square() / xx).sum()
    if not vv > 0:
        raise ValueError("Training requires nonzero density fluctuations")
    strength = (dot(v, y) - xv * xy / xx).sum() / vv
    h.kernel.mul_(strength)
    dispersion = (xy - strength * xv) / xx
    h.coupling[..., 0].diagonal(dim1=-2, dim2=-1).copy_(0.5 * (dispersion - h.kinetic))


def _strang_3d(model: UnitarySymplecticIntegrator, z: Tensor, dt: float, steps: int) -> Tensor:
    """Field-only Strang map specialized to the fitted diagonal Hamiltonian."""
    h = model.hamiltonian
    tau = -1j * dt / HBAR_EV_FS
    dispersion = h.kinetic + 2 * h.coupling[..., 0].diagonal(dim1=-2, dim2=-1)
    half = torch.exp(0.5 * tau * dispersion)
    reference = h.reference.sum()
    # Keep states in the folded Fourier basis. This cancels adjacent FFTs
    # at successive half steps and when decoding with the isometric fold.
    modes = fftn(z, dim=h.dims, norm="forward")
    spectra = [modes]
    for _ in range(steps):
        z = ifftn(half * modes, dim=h.dims, norm="forward")
        rho = (z.real.square() + z.imag.square()).sum(-1) - reference
        mu = ifftn(h.kernel * fftn(rho)).real
        z = z * torch.exp(tau * mu)[..., None]
        modes = half * fftn(z, dim=h.dims, norm="forward")
        spectra.append(modes)
    return torch.stack(spectra)


@torch.no_grad()
def benchmark_3d_supersolid_cslwm(
    oracle_3d: SupersolidOTGPE3D,
    rho_ss: float,
    *,
    dt_fs: float = 2.0,
    macro_factor: int = 4,
    steps: int = 32,
    epochs: int = 12,
    repeats: int = 3,
    seed: int = 47,
) -> CSLWM3DResult:
    """Train a crystal-specific folded Hamiltonian and a matched CNN control.

    The volume-isometric s=2 fold keeps all eight Fourier carriers per coarse
    voxel. The spatial mesh shrinks eightfold, the number of complex values
    does not. Timings include encoding once and decoding every macro frame,
    exclude training and diagnostics, and use medians after warm-up. Set one
    torch CPU thread for small grids. Field errors use the complex wavefunction
    without aligning global phase. No rollout uses norm renormalization.
    Evaluation uses a fresh acoustic perturbation and global phase on the
    same vortex geometry used for training. This tests short-time prediction
    at one density and orientation, not transfer to a new vortex geometry.
    """
    o = oracle_3d
    if min(steps, epochs, repeats, macro_factor) < 1 or not 0 < dt_fs < math.inf:
        raise ValueError("Expected positive counts and a finite positive time step")
    if (
        len(o.shape) != 3
        or len(set(o.dx)) != 1
        or o.k.dtype != torch.float64
        or o.k.device.type != "cpu"
    ):
        raise ValueError("Expected a float64 CPU oracle on an isotropic 3D mesh")
    ae = RotonAutoencoder(o.shape, scale=2, depth=0)
    h = LatentHamiltonian(ae.coarse_shape, ae.scale * o.dx[0], scale=ae.scale, g3=0)
    h.reference[0] = rho_ss
    model = UnitarySymplecticIntegrator(h.requires_grad_(False))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        baseline = DissipativeLatentBaseline(h, hidden=12)
    empty = (o.k.new_empty(0, 3), o.k.new_empty(0, 3), o.k.new_empty(0))
    ground = o.relax_ground_state(rho_ss)
    density = ground.abs().square()
    if fftn(density - density.mean()).abs().max().square() < 1e-3 * density.sum().square():
        raise ValueError("Expected a supersolid ground state on a commensurate mesh")
    vortex = imprint_3d_orthogonal_vortices(o, ground)
    dt = dt_fs * macro_factor

    k = o.k.norm(dim=-1)
    acoustic = (k > 0) & (k <= 1.0)
    if not acoustic.any():
        raise ValueError("The periodic cell is too small to sample acoustic modes")

    def excite(base, rng):
        noise = torch.randn(o.shape, generator=rng, dtype=base.dtype)
        noise = ifftn(fftn(noise) * acoustic)
        noise = noise / noise.abs().square().mean().sqrt()
        psi = base * torch.exp(0.025 * noise.real + 0.08j * noise.imag)
        phase = 2 * math.pi * torch.rand((), generator=rng, dtype=o.k.dtype)
        return psi * (base.norm() / psi.norm()) * torch.exp(1j * phase)

    def fine(psi, n):
        return o.rollout(psi, n * macro_factor, dt_fs, stride=macro_factor)

    # Independent acoustic excitations of both clean and vortex-bearing crystals.
    training_steps = 4
    rng = torch.Generator().manual_seed(seed)
    movies = torch.stack([fine(excite(base, rng), training_steps) for base in (ground, vortex) * 2])
    targets = ae.encode(movies)
    _fit_3d_hamiltonian(h, targets, dt)
    with torch.enable_grad():
        opt = torch.optim.Adam(baseline.parameters(), lr=0.003)
        for _ in range(epochs):
            for movie in targets:
                loss = baseline.rollout_loss(movie, *empty, dt)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
    baseline.requires_grad_(False).eval()

    def predict(field, n, *, control=False):
        z = ae.encode(field)
        if control:
            path = [z]
            for _ in range(n):
                z, _, _ = baseline(z, *empty, dt)
                path.append(z)
            latents = torch.stack(path)
            return ae.decode(latents), latents
        spectra = _strang_3d(model, z, dt, n)
        modes = spectra.flatten(1).index_select(1, ae.inverse_order)
        fields = ifftn(modes.reshape(n + 1, *o.shape), dim=ae.axes, norm="forward")
        return fields, spectra

    # A separate stream keeps the held-out trajectory independent of training
    # set size. All comparison solvers start from this same field.
    evaluation_seed = (seed + 1000) % 2**64
    held = excite(vortex, torch.Generator().manual_seed(evaluation_seed))
    solvers = (
        lambda n: (fine(held, n), None),
        lambda n: predict(held, n),
        lambda n: predict(held, n, control=True),
        lambda n: (o.rollout(held, n, dt), None),
    )
    elapsed = np.empty((len(solvers), repeats))
    for solve in solvers:
        solve(steps)
    for r in range(repeats):
        results = [None] * len(solvers)
        for j in range(len(solvers)):
            i = (r + j) % len(solvers)
            start = time.perf_counter()
            results[i] = solvers[i](steps)
            elapsed[i, r] = 1000 * (time.perf_counter() - start)

    fields = torch.stack([item[0] for item in results[:3]])
    # Parseval gives the same relative norm drift in Fourier coordinates.
    z = results[1][1]
    phase = torch.exp(1.37j * o.k.new_ones(()))
    rotated, rotated_z = predict(phase * held, steps)
    equivariance = max(
        (rotated - phase * fields[1]).abs().max(), (rotated_z - phase * z).abs().max()
    )
    # Check the fused spectral path against the general integrator and decoder.
    first, _, _ = model(ae.encode(held), *empty, dt)
    first = ae.decode(first)
    rho = fields.abs().square()
    peaks = fftn(rho, dim=(-3, -2, -1)).flatten(2)[..., 1:].abs().amax(2)
    bragg = (peaks / rho.flatten(2).sum(-1)).square()
    norms = fields[0].flatten(1).norm(dim=1)
    field_rrmse = (fields - fields[0]).flatten(2).norm(dim=2) / norms
    macro_rrmse = (results[3][0] - fields[0]).flatten(1).norm(dim=1) / norms
    return CSLWM3DResult(
        time_fs=np.arange(steps + 1) * dt,
        initial_field=held.numpy(),
        training_initial_fields=movies[:, 0].contiguous().numpy(),
        final_fields=fields[:, -1].contiguous().numpy(),
        bragg=bragg.numpy(),
        norm_drift=torch.stack([_drift(f) for f in fields]).numpy(),
        field_rrmse=field_rrmse.numpy(),
        latent_norm_drift=_drift(z).numpy(),
        rollout_ms=elapsed[:3],
        macro_oracle_ms=elapsed[3],
        macro_oracle_rrmse=macro_rrmse.numpy(),
        equivariance_error=float(equivariance),
        step_error=float((first - fields[1, 1]).abs().max()),
        fold_error=float((fields[1, 0] - held).abs().max()),
        speedup=float(np.median(elapsed[0]) / np.median(elapsed[1])),
        settings=dict(
            dt_fs=dt_fs,
            macro_factor=macro_factor,
            steps=steps,
            epochs=epochs,
            repeats=repeats,
            seed=seed,
            evaluation_seed=evaluation_seed,
            scale=ae.scale,
            channels=ae.channels,
            training_steps=training_steps,
            training_trajectories=len(movies),
        ),
    )
