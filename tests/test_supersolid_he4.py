"""Deterministic CPU checks of the pressure-dependent nonlocal slab."""

import math

import pytest
import torch

from pxd_md_world.superfluid import (
    ANGSTROM_PER_FS_TO_M_S,
    EV_PER_A3_TO_BAR,
    HBAR_EV_FS,
    KINETIC_EV_A2,
    RHO0,
    SupersolidOTGPE,
    bogoliubov_energy,
    density_kernel,
)
from pxd_md_world.units import KB_EV_PER_K as KB


@pytest.fixture(scope="module")
def slab():
    # Two lattice constants along x and one rectangular cell along y.
    a = 2 * math.pi / math.sqrt(3)
    return SupersolidOTGPE((24, 24), (a / 12, math.sqrt(3) * a / 24), slab_thickness=6)


@pytest.fixture(scope="module")
def crystal(slab):
    return slab.relax_ground_state(1.83 * RHO0, seed=19)


def test_svp_and_uniform_spinodal(slab):
    k = torch.tensor([1e-5, 1.1, 1.93, 2.5], dtype=torch.float64)
    energy = slab.bogoliubov_spectrum(k, RHO0)
    torch.testing.assert_close(energy, bogoliubov_energy(k), rtol=1e-13, atol=0)
    speed = ANGSTROM_PER_FS_TO_M_S * energy[0] / (HBAR_EV_FS * k[0])
    assert speed.item() == pytest.approx(238, rel=1e-5)
    assert (energy[1:3] / KB).tolist() == pytest.approx([13.8, 8.65], rel=1e-6)
    k_rot, gap, unstable = slab.roton_gap(RHO0)
    assert (k_rot, gap) == pytest.approx((1.93, 8.65), rel=1e-6)
    assert not unstable
    uniform = slab.relax_ground_state(RHO0, seed_amplitude=0)
    state = slab.thermodynamic_state(uniform)
    assert abs(state["pressure_bar"]) < 1e-11 and abs(state["mu_ev"]) < 1e-15

    ratios = [1, 1.04, 1.08, 1.12, 1.15, 1.158, 1.159]
    results = [slab.roton_gap(r * RHO0) for r in ratios]
    assert all(a[1] > b[1] for a, b in zip(results, results[1:]))
    assert results[-1][1:] == (0, True) and not results[-2][2]
    assert slab.bogoliubov_squared(results[-1][0], ratios[-1] * RHO0) < 0
    onset = slab.relax_ground_state(1.158 * RHO0, seed_amplitude=0)
    assert slab.thermodynamic_state(onset)["pressure_bar"] == pytest.approx(14.02, abs=0.02)


def test_slab_scaling_and_variational_derivative():
    assert EV_PER_A3_TO_BAR == 1.602176634e6
    model = SupersolidOTGPE((14, 12), 0.5, c4=0.3, c6=15)
    thick = SupersolidOTGPE(model.shape, 0.5, slab_thickness=4, c4=0.3, c6=15)
    generator = torch.Generator().manual_seed(27)
    psi = torch.randn(model.shape, generator=generator, dtype=torch.complex128) * 0.2
    psi.requires_grad_()
    angles = (0.05, -0.08)
    gradient = torch.autograd.grad(model.energy(psi, angles), psi)[0]
    q = model.k.new_tensor(angles) / model.box
    kinetic = KINETIC_EV_A2 * (model.k + q).square().sum(-1)
    hpsi = (
        torch.fft.ifft2(kinetic * torch.fft.fft2(psi)) + model.chemical_potential_field(psi) * psi
    )
    torch.testing.assert_close(gradient, 2 * model.dv * hpsi, rtol=1e-12, atol=1e-15)

    psi = psi.detach()
    state = model.thermodynamic_state(psi)
    scaled = thick.thermodynamic_state(2 * psi)
    for key in ("energy_ev", "particle_number"):
        assert scaled[key] == pytest.approx(4 * state[key], rel=1e-12)
    for key in ("mean_density", "mu_ev", "pressure_bar"):
        assert scaled[key] == pytest.approx(state[key], rel=1e-12)
    torch.testing.assert_close(
        model.chemical_potential_field(psi), thick.chemical_potential_field(2 * psi)
    )
    k = model.k.norm(dim=-1)
    rho = 1.1 * RHO0
    d = rho - RHO0
    expected = model.kinetic * (
        model.kinetic + 2 * rho * (density_kernel(k) + 3 * model.c4 * d**2 + 5 * model.c6 * d**4)
    )
    torch.testing.assert_close(thick.bogoliubov_squared(k, rho), expected, rtol=1e-13, atol=0)


def test_energy_floor_and_monotone_relaxation(slab):
    for options in (dict(c4=0), dict(c4=-1), dict(c6=-1), dict(slab_thickness=0)):
        with pytest.raises(ValueError):
            SupersolidOTGPE((8, 8), 0.5, **options)
    history = []
    field = slab.relax_ground_state(1.35 * RHO0, energy_history=history, seed=5)
    assert len(history) > 2 and history[-1] < history[0]
    assert all(b <= a for a, b in zip(history, history[1:]))
    assert history[-1] == pytest.approx(slab.energy(field).item())
    assert slab.thermodynamic_state(field)["mean_density"] == pytest.approx(1.35 * RHO0, rel=1e-13)
    # Parseval plus completion of the square for the worst kernel eigenvalue.
    b = max(0, -float(slab.kernel.min()) * slab.slab_thickness)
    floor = -slab.volume * b**2 / (4 * slab.c4)
    for factor in (0.1, 1, 3, 10):
        psi = factor * field
        x = psi.abs().square() / slab.slab_thickness - RHO0
        square = slab.c4 * (x.square() - b / slab.c4).square() / 4
        assert slab.energy(psi) >= floor + slab.volume * square.mean()


def test_uniform_superfluid(slab):
    psi = slab.relax_ground_state(1.10 * RHO0)
    obs = slab.crystalline_observables(psi)
    assert obs["contrast"] < 1e-4 and obs["bragg_peak"] < 1e-6
    response = slab.superfluid_fraction(psi)
    assert response["f_s_axes"] == pytest.approx([1, 1], abs=1e-4)
    assert response["leggett"] == pytest.approx(1, abs=1e-6)


def test_stripes_are_not_sixfold(slab):
    y = 4 * math.pi * torch.arange(slab.shape[1], dtype=torch.float64) / slab.shape[1]
    rho = (1 + 0.5 * y.cos()).expand(slab.shape)
    obs = slab.crystalline_observables(rho.sqrt())
    assert obs["bragg_peak"] == pytest.approx(0.25**2)
    assert obs["h6"] < 1e-10


def test_six_bragg_peaks_and_twist_response(slab, crystal):
    state = slab.thermodynamic_state(crystal)
    assert state["pressure_bar"] > 14.03
    obs = slab.crystalline_observables(crystal)
    assert obs["contrast"] > 0.25 and obs["bragg_peak"] > 0.01
    assert obs["k_peak"] == pytest.approx(2.0) and obs["h6"] > 0.99
    assert (obs["S_k"] > 0.5 * obs["S_k"].max()).sum() == 6
    assert obs["bragg_peak"] == pytest.approx(float(obs["S_k"].max()) / state["particle_number"])
    flow = slab.superfluid_fraction(crystal)
    assert 0.10 < flow["f_s"] < 0.95
    assert flow["f_s"] <= flow["leggett"] + 1e-4 < 1
    for sf, bound in zip(flow["f_s_axes"], flow["leggett_axes"]):
        assert 0 < sf <= bound < 1
    # Cross-check the curvature directly at half the twist.
    theta = 0.025
    energy = slab.energy(crystal)
    excess = 0
    for sign in (-1, 1):
        angles = (sign * theta, 0.0)
        twisted = slab.relax_ground_state(
            state["mean_density"], psi=crystal, phase_twist=angles, tol=1e-11
        )
        excess += slab.energy(twisted, angles) - energy
    rigid = KINETIC_EV_A2 * (theta / slab.box[0]) ** 2 * state["particle_number"]
    assert float(excess / (2 * rigid)) == pytest.approx(flow["f_s_axes"][0], abs=5e-5)


def test_deep_crystal_suppresses_flow(slab, crystal):
    states = [slab.relax_ground_state(1.2 * RHO0), crystal, slab.relax_ground_state(2.75 * RHO0)]
    low, mid, high = [slab.superfluid_fraction(p)["f_s"] for p in states]
    assert low > 0.15 and low > mid > 0.1 > high > 0
    order = [slab.crystalline_observables(p) for p in states]
    assert order[0]["contrast"] < order[1]["contrast"] < order[2]["contrast"]
    assert order[2]["rho_min_ratio"] < 0.01


def test_symplectic_conservation(slab, crystal):
    trajectory = slab.rollout(crystal, steps=300, dt_fs=1.5, stride=30)
    assert len(trajectory) == 11
    n = trajectory.abs().square().sum(dim=(1, 2))
    e = torch.stack([slab.energy(psi) for psi in trajectory])
    assert (n / n[0] - 1).abs().max() < 1e-11
    assert (e / e[0] - 1).abs().max() < 1e-5
    c = [slab.crystalline_observables(p)["contrast"] for p in trajectory]
    assert max(c) - min(c) < 1e-4
    angles = (0.05, 0.02)
    evolved = slab.step(crystal, 2, phase_twist=angles)
    torch.testing.assert_close(
        slab.step(evolved, -2, phase_twist=angles), crystal, rtol=0, atol=1e-14
    )


def test_quench_amplifies_roton_modes(slab):
    noise = torch.randn(
        slab.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(17)
    )
    psi = (1 + 1e-3 * noise) * math.sqrt(1.83 * slab.rho0)
    initial, final = slab.rollout(psi.to(torch.complex128), steps=1000, dt_fs=3, stride=1000)
    before = slab.crystalline_observables(initial)
    after = slab.crystalline_observables(final)
    assert before["contrast"] < 0.01 and after["contrast"] > 0.25
    assert after["bragg_peak"] > 1e-2 and 1.6 < after["k_peak"] < 2.3


def test_spgpe_temperature_response(slab, crystal):
    mu = slab.thermodynamic_state(crystal)["mu_ev"]
    torch.testing.assert_close(slab.step_spgpe(crystal, 2, 0, mu), slab.step(crystal, 2))
    initial = slab.crystalline_observables(crystal)
    cold, hot = [], []
    for temperature, samples in ((0.05, cold), (2.5, hot)):
        psi = crystal
        generator = torch.Generator().manual_seed(21)
        for i in range(200):
            psi = slab.step_spgpe(psi, 2, temperature, mu, generator=generator)
            if i >= 150 and i % 10 == 0:
                samples.append(slab.crystalline_observables(psi))
    assert all(abs(o["contrast"] - initial["contrast"]) < 0.001 for o in cold)
    assert max(o["bragg_peak"] for o in hot) < 0.8 * min(o["bragg_peak"] for o in cold)


def test_twisted_plane_wave_odd_rectangular_grid():
    """An analytic mode detects a reversed q sign, missing 2π or wrong cell length."""
    model = SupersolidOTGPE((17, 22), (0.37, 0.46), slab_thickness=3.5, c6=7.0)
    rho = 1.27 * RHO0
    d = rho - RHO0
    k0 = float(density_kernel(0.0))
    potential = k0 * d + model.c4 * d**3 + model.c6 * d**5
    energy_density = k0 * d**2 / 2 + model.c4 * d**4 / 4 + model.c6 * d**6 / 6
    x, y = [torch.arange(n, dtype=torch.float64) / n for n in model.shape]
    psi = math.sqrt(rho * 3.5) * torch.exp(2j * math.pi * (2 * x[:, None] - 3 * y))
    twist = (0.19, -0.08)
    t0, tt = [
        KINETIC_EV_A2
        * sum(
            ((2 * math.pi * m + angle) / (n * dx)) ** 2
            for m, angle, n, dx in zip((2, -3), angles, model.shape, model.dx)
        )
        for angles in ((0.0, 0.0), twist)
    ]
    state = model.thermodynamic_state(psi)
    assert state["mu_ev"] == pytest.approx(t0 + potential, rel=1e-13)
    assert state["pressure_bar"] == pytest.approx(
        (rho * potential - energy_density) * 1.602176634e6, rel=1e-13
    )
    assert float(model.energy(psi, twist)) == pytest.approx(
        model.volume * (energy_density + rho * tt), rel=1e-13
    )
    movie = model.rollout(psi, 7, 1.6, stride=3, phase_twist=twist)
    times = model.k.new_tensor([0, 3, 6, 7]) * 1.6
    phases = torch.exp(-1j * (tt + potential) * times / HBAR_EV_FS)
    torch.testing.assert_close(movie, phases[:, None, None] * psi, rtol=0, atol=2e-14)


def test_small_twist_precision_and_unrelaxed_state(slab, crystal):
    single = SupersolidOTGPE(slab.shape, slab.dx, slab_thickness=6, dtype=torch.float32)
    phi = single.relax_ground_state(1.83 * RHO0)
    reference = slab.superfluid_fraction(crystal, twist=0.0125)
    actual = single.superfluid_fraction(phi, twist=0.0125)
    assert actual["f_s_axes"] == pytest.approx(reference["f_s_axes"], abs=2e-5)
    assert single.k.dtype == torch.float32
    with pytest.raises(ValueError, match="too small"):
        slab.superfluid_fraction(crystal, twist=1e-12)
    with pytest.raises(RuntimeError, match="Unrelaxed"):
        slab.superfluid_fraction(crystal.roll(1, 0) + crystal, relax_steps=1)
