"""One-thread CPU regressions for excluded-volume impurities on a tilt boundary."""

import math

import pytest
import torch

from pxd_md_world.superfluid import (
    HE3_MASS_AMU,
    RHO0,
    CoupledSupersolidHe3Oracle,
    SupersolidOTGPE,
    benchmark_he3_gb_cslwm,
    build_bicrystal_grain_boundary,
    scan_gb_binding_landscape,
    simulate_realtime_he3_capture,
    sweep_he3_blockade,
    sweep_thermal_unbinding,
)
from pxd_md_world.superfluid.he3_gb_blockade import _ReferencedSlab, _phase_response, _site_x


@pytest.fixture(scope="module")
def crystal():
    length = 2 * math.pi * math.sqrt(13 / 3)
    slab = SupersolidOTGPE((32, 96), (length / 32, 2 * math.sqrt(3) * length / 96))
    data = build_bicrystal_grain_boundary(
        slab, 2.5 * RHO0, tilt_deg=math.degrees(math.atan(math.sqrt(3) / 7)), relax_steps=400
    )
    return CoupledSupersolidHe3Oracle(slab), data["rho"].sqrt().to(torch.complex128), data


def test_spectral_forces_and_pair_cutoff(crystal):
    model, psi, _ = crystal
    assert HE3_MASS_AMU == 3.016029
    sites = psi.real.new_tensor([[0.137, 3.643], [6.127, 4.298]])
    uniform = torch.full_like(psi, math.sqrt(RHO0))
    assert model.forces(uniform, sites).abs().max() < 1e-13
    integral = model.impurity_potential(sites).sum() * model.oracle.dv
    area = 2 * math.pi * model.impurity_width**2
    assert float(integral) == pytest.approx(len(sites) * area * model.impurity_strength, abs=1e-13)
    torch.testing.assert_close(
        model.impurity_potential(sites), model.impurity_potential(sites + model.oracle.box)
    )
    # Check a field-only configuration and a repelling pair across the periodic cut.
    masses = sites.new_full((2,), HE3_MASS_AMU)
    for gap in (3.5, 1.7):
        sites[1] = sites[0] + sites.new_tensor([-gap, 0.0]) + model.oracle.box
        forces = model.forces(psi, sites)
        pair = model.forces(uniform, sites)
        torch.testing.assert_close(pair[0], -pair[1])
        assert (pair[0, 0] > 1e-6) if gap < model.pair_distance else pair.abs().max() < 1e-13

        def energy(r):
            return model.energy(psi, r, torch.zeros_like(r), masses, phase_twist=(0.05, 0.0))

        h = 1e-5
        directions = torch.eye(4, dtype=sites.dtype).reshape(-1, 2, 2)
        fd = torch.stack(
            [(energy(sites - h * d) - energy(sites + h * d)) / (2 * h) for d in directions]
        )
        assert (fd - forces.flatten()).norm() < 1e-6 * forces.norm()


def test_localized_binding(crystal):
    model, psi, _ = crystal
    scan = scan_gb_binding_landscape(model, psi, y_samples=24, relax_steps=36)
    ly = float(model.oracle.box[1])
    assert scan["delta_bind_k"] < 0
    assert abs(scan["y_gb_a"] % (ly / 2) - ly / 4) <= 0.4
    assert abs(scan["y_bulk_a"] % (ly / 2) - ly / 4) >= 2 * math.pi / math.sqrt(3)
    assert scan["y_gb_a"] == scan["y_a"][scan["energy_k"].argmin()]
    torch.testing.assert_close(
        scan["psi"].abs().square().mean((1, 2)), psi.abs().square().mean().expand(24)
    )
    # The smallest energy on a line need not be a core energy.
    x = float(scan["screened_positions"][1, 0])
    other = scan_gb_binding_landscape(model, psi, y_samples=20, x_a=x, relax_steps=12)
    distance = (other["y_a"] % (ly / 2) - ly / 4).abs()
    cost = other["energy_k"]
    signed_gap = cost[distance <= 0.4].min() - cost[distance >= 2 * math.pi / math.sqrt(3)].min()
    assert other["delta_bind_k"] == pytest.approx(float(signed_gap))
    assert other["y_min_a"] != other["y_gb_a"]


def test_off_grid_registry_and_phase_harmonic_mean():
    slab = SupersolidOTGPE((15, 35), (0.7, 0.6))
    model = CoupledSupersolidHe3Oracle(slab)
    x, y = torch.meshgrid(
        *(torch.arange(n, dtype=slab.k.dtype) * dx for n, dx in zip(slab.shape, slab.dx)),
        indexing="ij",
    )
    phase = 2 * math.pi * (x / slab.box[0] + 3 * y / slab.box[1])
    psi = (1 + 0.4 * phase.cos()).sqrt()
    row = torch.stack((x[:, 0], torch.full_like(x[:, 0], slab.box[1] / 4)), -1)
    energies = torch.stack([model._interaction(psi, site[None]) for site in row])
    assert _site_x(model, psi) == float(row[energies.argmin(), 0])
    rho = 1 + 0.6 * (2 * math.pi * x / slab.box[0]).cos()
    exact = 1 / (rho.mean() * rho.reciprocal().mean())
    current = _phase_response(slab, rho, 0.05, 100)
    torch.testing.assert_close(current, exact.expand_as(current), atol=1e-10, rtol=0)
    torch.testing.assert_close(_phase_response(slab, torch.ones_like(rho), 0.05, 10), rho * 0 + 1)


def test_referenced_energy_exact_difference():
    slab = SupersolidOTGPE((11, 14), (0.4, 0.5), slab_thickness=2.5, c6=2)
    model = CoupledSupersolidHe3Oracle(slab)
    sites = slab.k.new_tensor([[0.4, 1.8], [2.1, 4.7]])
    potential = model.impurity_potential(sites)
    rng = torch.Generator().manual_seed(79)
    ref, trial = 0.3 * torch.randn((2, *slab.shape), dtype=torch.complex128, generator=rng)
    twist = (0.05, -0.02)
    relative = _ReferencedSlab(slab, potential, ref, twist)
    kinetic = slab._dispersion(twist)
    assert relative._energy(ref, kinetic) == 0
    change = slab.energy(trial, twist) - slab.energy(ref, twist)
    drho = trial.abs().square() - ref.abs().square()
    change += slab.dv * (drho * (potential - relative.mu)).sum()
    torch.testing.assert_close(relative._energy(trial, kinetic), change, rtol=1e-12, atol=1e-15)


def test_blockade_under_twist(crystal):
    model, psi, data = crystal
    sweep = sweep_he3_blockade(model, psi, counts=(0, 6), f_s_bulk=data["f_s_bulk"], relax_steps=80)
    clean, loaded = sweep["f_s_parallel"]
    assert clean == pytest.approx(data["f_s_parallel"], abs=5e-5)
    assert loaded < clean and sweep["blockade_fraction"][1] > 0.4
    assert sweep["j_gb"][1] < 0.8 * sweep["j_gb"][0]
    assert sweep["current_ratio"][1] < sweep["current_ratio"][0]
    torch.testing.assert_close(sweep["current_x"].mean(1), sweep["current_profile"])


def test_signed_strang_and_empty_limit(crystal):
    model, psi, _ = crystal
    r = psi.real.new_tensor([[0.0001, 11.1], [1.8, 11.6]])
    p = psi.real.new_tensor([[-0.002, 0.0], [0.0, 0.001]])
    masses = r.new_full((2,), HE3_MASS_AMU)
    twist = (0.05, 0.0)
    moved = model.step(psi, r, p, masses, 3, phase_twist=twist)
    assert moved[1][0, 0] > 0.99 * model.oracle.box[0]
    back = model.step(*moved, masses, -3, phase_twist=twist)
    torch.testing.assert_close(back, (psi, r, p), rtol=0, atol=1e-13)
    free = model.step(psi, r[:0], p[:0], masses[:0], 3, phase_twist=twist)
    torch.testing.assert_close(free[0], model.oracle.step(psi, 3, phase_twist=twist))


def test_capture_and_conservation(crystal):
    model, psi, _ = crystal
    run = simulate_realtime_he3_capture(model, psi, steps=301, dt_fs=4, stride=20)
    assert run["time_fs"][-1] == 1204
    assert run["max_norm_drift"] < 1e-11 and run["max_energy_drift"] < 1e-5
    centers = model.oracle.box[1] * psi.real.new_tensor([0.25, 0.75])
    dy = (run["positions"][..., 1] - centers).abs()
    assert (dy[-1] < dy[0] - 0.1).all()
    assert run["j_gb"][-4:].mean() < run["j_gb"][0]


def test_thermal_escape(crystal):
    model, psi, _ = crystal
    before = torch.random.get_rng_state()
    result = sweep_thermal_unbinding(
        model,
        psi,
        temperatures_k=(0.05, 1.2),
        steps=96,
        relax_steps=32,
        sample_count=4,
        occupancy_half_width=0.6,
        phase_steps=160,
    )
    cold, hot = result["occupancy"]
    assert 0 <= hot < cold <= 1
    assert result["bragg_peak"][1] < result["bragg_peak"][0]
    torch.testing.assert_close(torch.random.get_rng_state(), before)


def test_coupled_surrogate(crystal):
    model, psi, _ = crystal
    before = torch.random.get_rng_state()
    run = benchmark_he3_gb_cslwm(model, psi, steps=10, epochs=1, repeats=3)
    torch.testing.assert_close(torch.random.get_rng_state(), before)
    m = run["metrics"]
    data = run["snapshots"]
    assert m["seed"] != m["evaluation_seed"]
    for name in ("fields", "momenta", "positions"):
        assert all(not torch.equal(start, data[name][0, 0]) for start in data[f"training_{name}"])
    assert m["macro_oracle"]["field_relative_rmse"] > 0
    assert m["macro_oracle"]["rollout_ms"] == sorted(m["macro_oracle"]["timings_ms"])[1]
    with pytest.raises(ValueError, match="seeds"):
        benchmark_he3_gb_cslwm(model, psi, seed=13, evaluation_seed=13)
    assert m["equivariance_error"] < 1e-12
    assert m["latent_norm_drift"] < 1e-11
    # The archive verifies the measured speed target. A short unit run on an
    # arbitrary shared CPU checks timing arithmetic without hard-coding latency.
    assert m["speedup"] == pytest.approx(m["oracle"]["rollout_ms"] / m["cslwm"]["rollout_ms"])
    assert m["cslwm"]["force_relative_rmse"] < 0.2
    assert m["cslwm"]["position_rmse_a"] < 0.001
    assert m["cslwm"]["field_relative_rmse"] < m["baseline"]["field_relative_rmse"]
