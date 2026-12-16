"""Excluded-volume ³He on a periodic mean-field ⁴He bicrystal.

Lengths are Å, time fs, masses amu and energies eV unless suffixed by _k.
The mobile impurities are classical. The coherent slab's nonzero bulk
response and absence of fermion exchange limit comparison with many-body
PIMC of solid helium.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.fft import fft2, ifft2

from ..units import KB_EV_PER_K
from ._he3_cslwm import benchmark_he3_gb_cslwm as benchmark_he3_gb_cslwm
from .oracle_ot_gpe import ACCEL, HBAR_EV_FS, impurity_kernel, pair_energy_forces, particle_velocity
from .spgpe_thermostat import SPGPEThermostat
from .supersolid import SupersolidOTGPE
from .supersolid_dynamics import build_bicrystal_grain_boundary

HE3_MASS_AMU = 3.016029
_TILT_DEG = math.degrees(math.atan(math.sqrt(3) / 7))
_LATTICE_A = 2 * math.pi / math.sqrt(3)


class _LoadedSlab:
    """Supply an external field to the slab's fixed-N variational solver.

    Only the potential derivative and line-search energy change. Keep this
    view local to one relaxation so the clean oracle is never mutated.
    """

    def __init__(self, slab: SupersolidOTGPE, potential: Tensor):
        self.slab = slab
        self.potential = potential

    def __getattr__(self, name):
        return getattr(self.slab, name)

    def _energy(self, psi, kinetic):
        return (
            self.slab._energy(psi, kinetic) + self.dv * (psi.abs().square() * self.potential).sum()
        )

    def chemical_potential_field(self, psi):
        return self.slab.chemical_potential_field(psi) + self.potential

    relax_ground_state = SupersolidOTGPE.relax_ground_state


class _ReferencedSlab(_LoadedSlab):
    """Resolve final fixed-N energy changes below total-energy roundoff.

    Subtract E₀ + μ₀(N−N₀) analytically about a nearly stationary field.
    Expand only polynomial terms, retaining every order of the displacement.
    """

    def __init__(self, slab, potential, reference, angles):
        super().__init__(slab, potential)
        self.ref = reference
        self.local = self.chemical_potential_field(reference)
        hp = ifft2(slab._dispersion(angles) * fft2(reference)) + self.local * reference
        self.mu = (hp * reference.conj()).real.sum() / reference.abs().square().sum()
        self.residual = hp - self.mu * reference

    def _energy(self, psi, kinetic):
        delta = psi - self.ref
        d2 = delta.abs().square()
        drho = 2 * (self.ref.conj() * delta).real + d2
        x = (self.ref.abs().square() - self.rho0) / self.slab_thickness
        dx = drho / self.slab_thickness
        local = 2 * (self.residual.conj() * delta).real + (self.local - self.mu) * d2
        for power, coefficient in ((4, self.c4), (6, self.c6)):
            if coefficient:
                for i in range(2, power + 1):
                    weight = self.slab_thickness * coefficient * math.comb(power, i) / power
                    local += weight * dx**i * x ** (power - i)
        spectral = (
            kinetic * fft2(delta).abs().square() + 0.5 * self.kernel * fft2(drho).abs().square()
        )
        return self.dv * (local.sum() + spectral.mean())


class CoupledSupersolidHe3Oracle(nn.Module):
    """SupersolidOTGPE plus mobile, repulsive, spectrally translated impurities.

    impurity_strength (eV) is the peak of a Gaussian of width impurity_width
    (Å). The shifted double Gaussian has depth parameter pair_depth (eV)
    and vanishes with zero slope at pair_distance (Å).
    """

    def __init__(
        self,
        oracle: SupersolidOTGPE,
        *,
        impurity_strength: float = 0.003,
        impurity_width: float = 0.8,
        pair_depth: float = 0.0001,
        pair_distance: float = 2.1,
    ):
        super().__init__()
        if not (
            0 <= impurity_strength < math.inf
            and 0 <= pair_depth < math.inf
            and 0 < pair_distance < math.inf
        ):
            raise ValueError("Expected finite nonnegative strengths and positive pair distance")
        self.oracle = oracle
        self.impurity_strength, self.impurity_width = impurity_strength, impurity_width
        self.pair_depth, self.pair_distance = pair_depth, pair_distance
        # The 2D transform needs the actual rectangular voxel area.
        core = impurity_kernel(oracle.k, math.sqrt(oracle.dv), impurity_strength, impurity_width)
        self.register_buffer("core", core)

    def _pairs(self, positions: Tensor) -> tuple[Tensor, Tensor]:
        """Truncate the repository pair law at its minimum; remove its attractive tail."""
        if len(positions) < 2 or self.pair_depth == 0:
            return positions.sum() * 0, torch.zeros_like(positions)
        box = self.oracle.box
        i, j = torch.triu_indices(len(positions), len(positions), offset=1, device=positions.device)
        dr = positions[i] - positions[j]
        dr = dr - box * (dr / box).round()
        inside = dr.square().sum(-1) < self.pair_distance**2
        if not inside.any():
            return positions.sum() * 0, torch.zeros_like(positions)
        i, j = i[inside], j[inside]
        pairs = torch.stack((positions[i], positions[j]), dim=1)
        energy, force = torch.vmap(pair_energy_forces, in_dims=(0, None, None, None))(
            pairs, box, self.pair_depth, self.pair_distance
        )
        net = torch.zeros_like(positions).index_add(0, i, force[:, 0]).index_add(0, j, force[:, 1])
        return (energy + self.pair_depth).sum(), net

    def _spectrum(self, positions: Tensor) -> Tensor:
        if positions.ndim != 2 or positions.shape[1] != 2:
            raise ValueError("Expected (particles, 2) positions")
        k = self.oracle.k
        x, y = positions.unbind(1)
        px = torch.exp(-1j * k[:, :1, 0] * x)
        py = torch.exp(-1j * k[0, :, 1, None] * y)
        return self.core[..., None] * px[:, None] * py

    def impurity_potential(self, positions: Tensor) -> Tensor:
        """Bandlimited excluded-volume potential in eV, including the DC mode."""
        return ifft2(self._spectrum(positions).sum(-1)).real

    def _force(self, rho: Tensor, positions: Tensor, spectrum: Tensor) -> Tensor:
        # F = Re sum i k rho_hat* V_hat, with the default FFT normalization.
        weight = -(fft2(rho).conj()[..., None] * spectrum).imag
        field = weight.flatten(0, 1).T @ self.oracle.k.flatten(0, 1)
        return field * (self.oracle.dv / rho.numel()) + self._pairs(positions)[1]

    def forces(self, psi: Tensor, positions: Tensor) -> Tensor:
        """Analytic energy gradients with reversed sign in eV/Å."""
        return self._force(self.oracle._density(psi), positions, self._spectrum(positions))

    def _interaction(self, psi: Tensor, positions: Tensor) -> Tensor:
        coupling = (psi.abs().square() * self.impurity_potential(positions)).sum()
        return self.oracle.dv * coupling + self._pairs(positions)[0]

    def energy(
        self,
        psi: Tensor,
        positions: Tensor,
        momenta: Tensor,
        masses: Tensor,
        phase_twist: Sequence[float] = (0.0, 0.0),
    ) -> Tensor:
        """Hamiltonian of the periodic envelope and classical particles in eV."""
        velocity = particle_velocity(positions, momenta, masses, 2)
        kinetic = (momenta * velocity).sum() / (2 * ACCEL)
        return self.oracle.energy(psi, phase_twist) + self._interaction(psi, positions) + kinetic

    @torch.no_grad()
    def relax_coupled(
        self,
        psi_init: Tensor,
        positions: Tensor,
        *,
        steps: int,
        dt_fs: float,
        phase_twist: Sequence[float] = (0.0, 0.0),
        relax_impurities: bool = False,
        imp_lr: float = 2000.0,
    ) -> tuple[Tensor, Tensor]:
        """Alternate fixed-N field descent with backtracked force steps (imp_lr in Å²/eV).

        Return the relaxed envelope and coordinates. The final block relaxes
        the field at the accepted sites. No pinning or GB attraction is added.
        """
        s = self.oracle
        if steps < 0 or not 0 < dt_fs < math.inf or not 0 < imp_lr < math.inf:
            raise ValueError("Invalid step count, imaginary-time step or impurity learning rate")
        density = float(s._density(psi_init).mean()) / s.slab_thickness
        opts = dict(dt_fs=dt_fs, phase_twist=phase_twist, tol=1e-11)
        if not len(positions):
            return s.relax_ground_state(density, psi=psi_init, steps=steps, **opts), positions
        psi = psi_init
        block = 8 if relax_impurities else max(steps, 1)
        for start in range(0, steps, block):
            if relax_impurities:
                force = self.forces(psi, positions)
                energy = self._interaction(psi, positions)
                rate = imp_lr
                for _ in range(24):
                    trial = (positions + rate * force) % s.box
                    if self._interaction(psi, trial) <= energy:
                        positions = trial
                        break
                    rate *= 0.5
            loaded = _LoadedSlab(s, self.impurity_potential(positions))
            psi = loaded.relax_ground_state(
                density, psi=psi, steps=min(block, steps - start), **opts
            )
        return psi, positions

    def step(
        self,
        psi: Tensor,
        positions: Tensor,
        momenta: Tensor,
        masses: Tensor,
        dt_fs: float,
        *,
        phase_twist: Sequence[float] = (0.0, 0.0),
        wrap_positions: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Reversible kinetic–interaction–kinetic Strang map, with P = M v."""
        if not math.isfinite(dt_fs):
            raise ValueError("Expected finite dt_fs")
        s = self.oracle
        tau = -1j * dt_fs / HBAR_EV_FS
        increment = torch.expm1(0.5 * tau * s._dispersion(phase_twist))
        return self._advance(psi, positions, momenta, masses, dt_fs, increment, wrap_positions)

    def _advance(self, psi, positions, momenta, masses, dt_fs, increment, wrap_positions):
        s = self.oracle
        velocity = particle_velocity(positions, momenta, masses, 2)
        tau = -1j * dt_fs / HBAR_EV_FS
        psi = psi + ifft2(increment * fft2(psi))
        positions = positions + 0.5 * dt_fs * velocity
        mu = s.chemical_potential_field(psi)
        if len(positions):
            # Density and positions are constants of the entire interaction subflow.
            spectrum = self._spectrum(positions)
            mu = mu + ifft2(spectrum.sum(-1)).real
            force = self._force(psi.abs().square(), positions, spectrum)
            momenta = momenta + dt_fs * ACCEL * force
        psi = psi * torch.exp(tau * mu)
        psi = psi + ifft2(increment * fft2(psi))
        positions = positions + 0.5 * dt_fs * momenta / masses[:, None]
        return psi, positions.remainder(s.box) if wrap_positions else positions, momenta

    def rollout(
        self,
        psi: Tensor,
        positions: Tensor,
        momenta: Tensor,
        masses: Tensor,
        steps: int,
        dt_fs: float,
        *,
        phase_twist: Sequence[float] = (0.0, 0.0),
        stride: int = 1,
        wrap_positions: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Stack (field, positions, momenta) at zero, every stride and the endpoint."""
        if steps < 0 or stride < 1 or not math.isfinite(dt_fs):
            raise ValueError("Expected nonnegative steps, positive stride and finite dt_fs")
        dispersion = self.oracle._dispersion(phase_twist)
        increment = torch.expm1((-0.5j * dt_fs / HBAR_EV_FS) * dispersion)
        state = psi, positions, momenta
        states = [state]
        for i in range(1, steps + 1):
            state = self._advance(*state, masses, dt_fs, increment, wrap_positions)
            if i % stride == 0 or i == steps:
                states.append(state)
        return tuple(torch.stack(values) for values in zip(*states))


def _offset(s: SupersolidOTGPE, y: Tensor) -> Tensor:
    """Signed transverse displacement to the nearer periodic mirror plane."""
    return y.remainder(s.box[1] / 2) - s.box[1] / 4


def _masks(s, core_half_width):
    y = torch.arange(s.shape[1], device=s.k.device, dtype=s.k.dtype) * s.dx[1]
    distance = _offset(s, y).abs()
    core, bulk = distance <= core_half_width, distance >= _LATTICE_A
    if not (0 < core_half_width < _LATTICE_A and core.any() and bulk.any()):
        raise ValueError("Expected resolved cores and grain interiors")
    return core, bulk


def _site_x(coupled, psi, plane=0):
    """Along-boundary registry of least frozen-field insertion cost."""
    s = coupled.oracle
    modes = fft2(s._density(psi)) * coupled.core
    # The mirror plane can fall between rows on a grid with ny % 4 != 0.
    y = s.box[1] * (0.25 + 0.5 * plane)
    row = torch.fft.ifft((modes * torch.exp(1j * s.k[..., 1] * y)).sum(1)).real
    return int(row.argmin()) * s.dx[0]


def _local_relax(c, clean, pos, radius, steps):
    """Minimize on the fixed-number sphere inside a periodic disk."""
    s = c.oracle
    axes = [torch.arange(n, device=pos.device, dtype=pos.dtype) * d for n, d in zip(s.shape, s.dx)]
    dr = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1) - pos
    free = (dr - s.box * (dr / s.box).round()).norm(dim=-1) <= radius
    v = c.impurity_potential(pos)
    u = clean[free].clone().requires_grad_()
    norm = u.detach().norm()
    if not norm > 0:
        raise ValueError("No field inside relaxation disk")

    def state():
        psi = clean.clone()
        psi[free] = u * (norm / u.norm())
        return psi

    optimizer = torch.optim.LBFGS(
        [u],
        max_iter=steps,
        history_size=10,
        line_search_fn="strong_wolfe",
        tolerance_change=1e-10,
        tolerance_grad=1e-7,
    )

    @torch.enable_grad()
    def closure():
        optimizer.zero_grad()
        psi = state()
        loss = (s.energy(psi) + s.dv * (v * psi.abs().square()).sum()) / KB_EV_PER_K
        loss.backward()
        return loss

    optimizer.step(closure)
    return state()


@torch.no_grad()
def scan_gb_binding_landscape(
    coupled_oracle: CoupledSupersolidHe3Oracle,
    psi_bicrystal: Tensor,
    *,
    y_samples: int = 25,
    relax_steps: int = 100,
    dt_fs: float = 120.0,
    x_a: float | None = None,
    radius_a: float = 1.5 * _LATTICE_A,
    core_half_width: float = 0.4,
) -> dict:
    """Fixed-registry insertion energy along y, relative to a matched clean slab.

    The scan includes the grain midpoint y=0 and both mirror planes, with
    nearly equal spacing between them. Compare the best core and interior
    sites on this line, allowing either sign. Report the unrestricted line
    minimum separately. By default the line favors insertion at the GB.
    Independently screen core, flank and interior grid sites for the lowest
    frozen insertion cost in each region, then locally relax those three.
    Hold the far field at its clean value so a fixed impurity cannot slide
    the entire crystal or replace a boundary during the scan.
    """
    c, s = coupled_oracle, coupled_oracle.oracle
    if y_samples < 4 or relax_steps < 1 or not 0 < radius_a < math.inf:
        raise ValueError("Expected at least four samples and positive relaxation settings")
    core_rows, bulk_rows = _masks(s, core_half_width)
    y = (
        torch.cat(
            [
                torch.linspace(
                    i / 4,
                    (i + 1) / 4,
                    1 + y_samples // 4 + int(i < y_samples % 4),
                    dtype=s.k.dtype,
                    device=s.k.device,
                )[:-1]
                for i in range(4)
            ]
        )
        * s.box[1]
    )
    opts = dict(steps=relax_steps, dt_fs=dt_fs)
    clean, _ = c.relax_coupled(psi_bicrystal, s.k.new_empty(0, 2), **opts)
    if x_a is None:
        x_a = _site_x(c, clean)
    reference = s.energy(clean)

    def insert(pos):
        state = _local_relax(c, clean, pos, radius_a, relax_steps)
        value = (s.energy(state) + c._interaction(state, pos) - reference) / KB_EV_PER_K
        return value, state

    values, states = zip(*(insert(torch.stack((yi.new_tensor(x_a), yi))[None]) for yi in y))
    energy = torch.stack(values)
    distance = _offset(s, y).abs()
    core, bulk = distance <= core_half_width, distance >= _LATTICE_A
    minimum = int(energy.masked_fill(~core, math.inf).argmin())
    if not bulk.any():
        raise ValueError("Scan must include a grain interior")
    interior = int(energy.masked_fill(~bulk, math.inf).argmin())
    frozen = ifft2(fft2(s._density(clean)) * c.core).real
    controls = []
    for rows in (core_rows, ~(core_rows | bulk_rows), bulk_rows):
        if not rows.any():
            raise ValueError("Screened controls require resolved core, flank and interior rows")
        i = int(frozen.masked_fill(~rows, math.inf).argmin())
        controls.append(s.k.new_tensor(divmod(i, s.shape[1])) * s.k.new_tensor(s.dx))
    sites = torch.stack(controls)
    screened, fields = zip(*(insert(site[None]) for site in sites))
    return dict(
        x_a=x_a,
        y_a=y,
        energy_k=energy,
        psi=torch.stack(states),
        clean_psi=clean,
        y_min_a=float(y[energy.argmin()]),
        y_gb_a=float(y[minimum]),
        y_bulk_a=float(y[interior]),
        delta_bind_k=float(energy[minimum] - energy[interior]),
        screened_positions=sites,
        screened_psi=torch.stack(fields),
        screened_energy_k=[float(value) for value in screened],
    )


def _sites(s, count, origin):
    """Load the two mirror planes in turn, evenly spaced on each."""
    r = s.k.new_empty(count, 2)
    for index in (0, 1):
        row = r[index::2]
        if len(row):
            x = torch.arange(len(row), device=r.device, dtype=r.dtype)
            row[:, 0] = (origin + x * s.box[0] / len(row)) % s.box[0]
            row[:, 1] = s.box[1] * (0.25 + 0.5 * index)
    return r


def _current(s, psi, twist, mean):
    q = twist / s.box[0]
    px = ifft2((s.k[..., 0] + q) * fft2(psi))
    return (psi.conj() * px).real / (q * mean)


def _flow(c, psi, positions, twist, steps, dt_fs, mobile=False):
    mean = psi.abs().square().mean()
    current = 0
    fields, paths = [], []
    for sign in (-1, 1):
        state, sites = c.relax_coupled(
            psi,
            positions,
            steps=steps,
            dt_fs=dt_fs,
            relax_impurities=mobile,
            phase_twist=(sign * twist, 0.0),
        )
        current = current + 0.5 * _current(c.oracle, state, sign * twist, mean)
        fields.append(state)
        paths.append(sites)
    return current, torch.stack(fields), torch.stack(paths)


@torch.no_grad()
def sweep_he3_blockade(
    coupled_oracle: CoupledSupersolidHe3Oracle,
    psi_bicrystal: Tensor,
    counts: Sequence[int] = (0, 2, 4, 6, 8, 12),
    *,
    twist: float = 0.05,
    relax_steps: int = 120,
    dt_fs: float = 120.0,
    core_half_width: float = 0.4,
    f_s_bulk: float | None = None,
    tilt_deg: float = _TILT_DEG,
) -> dict:
    """Odd parallel response in rigid-current units for independently prepared loadings.

    Its spatial mean estimates the parallel fraction only for stationary
    states on the same branch at small twist. A finite relaxation budget
    probes prepared configurations. Blockade is loss of excess over a defect-free
    grain, without clipping when the response crosses below that reference.
    """
    c, s = coupled_oracle, coupled_oracle.oracle
    if not counts or counts[0] != 0 or any(m < 0 for m in counts) or not 0 < twist < math.pi:
        raise ValueError("Start with the clean slab and use a positive twist below π")
    core, bulk = _masks(s, core_half_width)
    if f_s_bulk is None:
        density = float(psi_bicrystal.abs().square().mean()) / s.slab_thickness
        f_s_bulk = build_bicrystal_grain_boundary(s, density, tilt_deg=tilt_deg, twist=twist)[
            "f_s_bulk"
        ]
    maps, fields, paths = [], [], []
    for count in counts:
        positions = _sites(s, count, _site_x(c, psi_bicrystal))
        current, states, sites = _flow(c, psi_bicrystal, positions, twist, relax_steps, dt_fs, True)
        maps.append(current)
        fields.append(states)
        paths.append(sites)
    current = torch.stack(maps)
    profile = current.mean(1)
    gb, interior = profile[:, core].mean(1), profile[:, bulk].mean(1)
    fs = profile.mean(1)
    excess = fs[0] - f_s_bulk
    if not torch.isfinite(excess) or excess.abs() < torch.finfo(fs.dtype).eps:
        raise ValueError("Blockade fraction requires a finite, nonzero clean excess")
    return dict(
        counts=list(counts),
        f_s_bulk=f_s_bulk,
        f_s_parallel=fs.tolist(),
        j_gb=gb.tolist(),
        j_bulk=interior.tolist(),
        current_ratio=(gb / interior).tolist(),
        blockade_fraction=((fs[0] - fs) / excess).tolist(),
        current_x=current,
        current_profile=profile,
        positions=sites[1],
        twisted_fields=torch.stack(fields),
        twisted_positions=torch.cat(paths, dim=1),
    )


@torch.no_grad()
def simulate_realtime_he3_capture(
    coupled_oracle: CoupledSupersolidHe3Oracle,
    psi_bicrystal: Tensor,
    *,
    steps: int = 1200,
    dt_fs: float = 4.0,
    stride: int = 10,
    twist: float = 0.05,
    offset_a: float = 0.85,
    relax_steps: int = 100,
    core_half_width: float = 0.4,
) -> dict:
    """Release a pair at rest on opposite flanks of the two mirror planes.

    Quench on the coupling in clean, counter-twisted stationary fields. Two
    independent Hamiltonian paths separate the odd response from the much
    larger emitted density waves. Save the positive-twist particle path.
    """
    c, s = coupled_oracle, coupled_oracle.oracle
    if not 0 < twist < math.pi or not 0 < dt_fs < math.inf or not 0 < offset_a < s.box[1] / 4:
        raise ValueError("Expected a positive twist, step and offset inside a grain")
    core, _ = _masks(s, core_half_width)
    initial = _sites(s, 2, _site_x(c, psi_bicrystal))
    initial[1, 0] = _site_x(c, psi_bicrystal, 1)
    initial[:, 1] += initial.new_tensor([offset_a, -offset_a])
    masses = initial.new_full((2,), HE3_MASS_AMU)
    mean = psi_bicrystal.abs().square().mean()
    j_gb = 0
    for sign in (-1, 1):
        angles = (sign * twist, 0.0)
        field, _ = c.relax_coupled(
            psi_bicrystal, initial[:0], steps=relax_steps, dt_fs=120, phase_twist=angles
        )
        fields, positions, momenta = c.rollout(
            field,
            initial,
            torch.zeros_like(initial),
            masses,
            steps,
            dt_fs,
            stride=stride,
            phase_twist=angles,
        )
        j_gb = j_gb + 0.5 * _current(s, fields, sign * twist, mean)[..., core].mean((-1, -2))
        if sign == -1:
            minus = fields
    numbers = fields.abs().square().sum((-1, -2))
    energies = torch.stack(
        [c.energy(psi, r, p, masses, angles) for psi, r, p in zip(fields, positions, momenta)]
    )
    nd, ed = numbers / numbers[0] - 1, energies / energies[0] - 1
    time = torch.arange(len(fields), device=s.k.device, dtype=s.k.dtype) * stride
    time[-1] = steps
    return dict(
        time_fs=time * dt_fs,
        psi=fields,
        psi_minus=minus,
        positions=positions,
        momenta=momenta,
        j_gb=j_gb,
        norm_drift=nd,
        energy_drift=ed,
        max_norm_drift=float(nd.abs().max()),
        max_energy_drift=float(ed.abs().max()),
    )


class _ThermalSlab:
    """Present the fine slab as a single-channel SPGPEThermostat integrator."""

    def __init__(self, coupled, substeps):
        self.coupled = coupled
        s = coupled.oracle
        self.shape, self.dv, self.k = s.shape, s.dv, s.k[..., None, :]
        self.substeps = substeps

    @property
    def hamiltonian(self):
        return self

    def dispersion(self):
        return (1 + 0j) * self.coupled.oracle.kinetic[..., None, None]

    def mu_and_force(self, rho, positions):
        # SPGPE's bath only consumes the chemical potential, not the force.
        mu = self.coupled.oracle.chemical_potential_field(rho[..., 0].sqrt())
        return (mu + self.coupled.impurity_potential(positions))[..., None], None

    def step(self, z, positions, momenta, masses, dt_fs, *, wrap_positions):
        psi = z[..., 0]
        for _ in range(self.substeps):
            psi, positions, momenta = self.coupled.step(
                psi,
                positions,
                momenta,
                masses,
                dt_fs / self.substeps,
                wrap_positions=wrap_positions,
            )
        return psi[..., None], positions, momenta


def _phase_response(s, rho, twist, iterations):
    """Leggett response: minimize ∫ρ|∇φ + q|² at fixed sampled density.

    Harmonic face densities put the resistance of adjacent half-cells
    in series. Solve div(j)=0 with Jacobi-preconditioned conjugate gradients
    on the periodic mesh. Only phase differences enter, so the unobservable
    constant phase drops out.
    """
    if iterations < 1 or not torch.isfinite(rho).all() or not (rho > 0).all():
        raise ValueError("Phase solver requires positive iterations and finite positive density")
    density = rho / rho.mean()
    dx, dy = s.dx
    q = twist / s.box[0]
    ax, ay = [2 / (density.reciprocal() + density.roll(-1, i).reciprocal()) for i in (0, 1)]
    diag = (ax + ax.roll(1, 0)) / dx**2 + (ay + ay.roll(1, 1)) / dy**2

    def laplacian(u):
        x = ax * (u - u.roll(-1, 0)) / dx**2
        y = ay * (u - u.roll(-1, 1)) / dy**2
        return x - x.roll(1, 0) + y - y.roll(1, 1)

    phi = torch.zeros_like(rho)
    residual = q * (ax - ax.roll(1, 0)) / dx
    direction = residual / diag
    rr = (direction * residual).sum()
    tol = rr * 1e-16
    for _ in range(iterations):
        if rr <= tol:
            break
        h = laplacian(direction)
        step = rr / (h * direction).sum()
        phi += step * direction
        residual -= step * h
        z = residual / diag
        new = (residual * z).sum()
        direction = z + (new / rr) * direction
        rr = new
    return ax * (1 + (phi.roll(-1, 0) - phi) / (q * dx))


@torch.no_grad()
def sweep_thermal_unbinding(
    coupled_oracle: CoupledSupersolidHe3Oracle,
    psi_bicrystal: Tensor,
    temperatures_k: Sequence[float] = (0.05, 0.25, 0.60, 1.20),
    *,
    count: int = 12,
    steps: int = 200,
    dt_fs: float = 20.0,
    substeps: int = 4,
    sample_count: int = 5,
    seed: int = 17,
    gamma0: float = 0.02,
    drag_per_fs: float = 0.0005,
    occupancy_half_width: float = 0.9,
    core_half_width: float = 0.4,
    relax_steps: int = 80,
    twist: float = 0.05,
    phase_steps: int = 400,
) -> dict:
    """Finite-time thermal escape, crystal order and adiabatic superflow.

    Initialize the same loaded crystal at each T, with paired Maxwell and
    bath draws. Split each bath interval around substeps of the fine Strang
    map. Average over the second half of each run. The current probe is the
    linear phase-only (Leggett) response at the instantaneous density.
    This separates the flow supported by a thermal configuration from the
    instantaneous noisy current. It is an effective stiffness estimate.
    """
    c, s = coupled_oracle, coupled_oracle.oracle
    if (
        not 1 <= sample_count <= steps // 2
        or substeps < 1
        or count < 1
        or not temperatures_k
        or not 0 < occupancy_half_width < s.box[1] / 4
        or not 0 < twist < math.pi
    ):
        raise ValueError("Invalid thermal sampling, impurity count, occupancy width or twist")
    core, _ = _masks(s, core_half_width)
    sites = _sites(s, count, _site_x(c, psi_bicrystal))
    shift = _site_x(c, psi_bicrystal, 1) - sites[0, 0]
    sites[1::2, 0] = (sites[1::2, 0] + shift) % s.box[0]
    loaded, sites = c.relax_coupled(
        psi_bicrystal, sites, steps=relax_steps, dt_fs=120, relax_impurities=True
    )
    masses = sites.new_full((count,), HE3_MASS_AMU)
    mu = s.thermodynamic_state(loaded)["mu_ev"]
    mu += float((loaded.abs().square() * c.impurity_potential(sites)).sum() / loaded.norm() ** 2)
    frames = {steps - i * steps // (2 * sample_count) for i in range(sample_count)}
    paths, peaks, profiles, densities = [], [], [], []
    for temp in temperatures_k:
        bath = SPGPEThermostat(
            _ThermalSlab(c, substeps),
            temp,
            gamma0=gamma0,
            mu_ev=mu,
            impurity_drag_per_fs=drag_per_fs,
        )
        gen = torch.Generator(device=sites.device).manual_seed(seed)
        p = torch.randn(sites.shape, dtype=sites.dtype, device=sites.device, generator=gen)
        p *= math.sqrt(HE3_MASS_AMU * ACCEL * KB_EV_PER_K * temp)
        z, r = loaded[..., None], sites
        path, order, flows, samples = [], [], [], []
        for i in range(1, steps + 1):
            z, r, p = bath.step(z, r, p, masses, dt_fs, generator=gen)
            if i in frames:
                psi = z[..., 0]
                path.append(r)
                order.append(s.crystalline_observables(psi)["bragg_peak"])
                samples.append(psi.abs().square())
                current = _phase_response(s, samples[-1], twist, phase_steps)
                flows.append(current.mean(0))
        paths.append(torch.stack(path))
        densities.append(torch.stack(samples))
        peaks.append(order)
        profiles.append(torch.stack(flows).mean(0))
    positions = torch.stack(paths)
    density_samples = torch.stack(densities)
    bragg, profile = s.k.new_tensor(peaks), torch.stack(profiles)
    occupied = _offset(s, positions[..., 1]).abs() <= occupancy_half_width
    return dict(
        temperatures_k=list(temperatures_k),
        positions=positions,
        bragg_samples=bragg,
        density_samples=density_samples,
        mean_density=(density_samples.mean((1, 2, 3)) / s.slab_thickness).tolist(),
        bragg_peak=bragg.mean(1).tolist(),
        occupancy=occupied.to(s.k).mean((1, 2)).tolist(),
        j_gb=profile[:, core].mean(1).tolist(),
        current_profile=profile,
        f_s_parallel=profile.mean(1).tolist(),
    )
