"""Single-threaded, seeded checks on a smaller commensurate helium slab."""

import math

import pytest
import torch

from pxd_md_world.superfluid import (
    KINETIC_EV_A2,
    RHO0,
    SupersolidOTGPE,
    benchmark_superglass_cslwm,
    bond_orientational_order,
    detect_droplet_centroids,
    quench_protocol,
    simulate_superglass_lifetime,
    sweep_quench_rates,
)

TARGET = 1.93 * RHO0
TWIST = 0.05


@pytest.fixture(scope="module")
def slab():
    dx = (4 * math.pi / (2.08 * math.sqrt(3)) * 10 / 64, 4 * math.pi / 2.08 * 6 / 64)
    return SupersolidOTGPE((64, 64), dx, slab_thickness=6)


@pytest.fixture(scope="module")
def sweep(slab):
    # Paired white amplitude noise only, no crystalline seed.
    return sweep_quench_rates(
        slab,
        TARGET,
        (0.0, 2400.0),
        seed=4,
        dt_fs=8.0,
        hold_time_fs=2800.0,
        relax_steps=600,
        twist_rad=TWIST,
        twist_steps=170,
    )


@pytest.fixture(scope="module")
def lifetime(slab, sweep):
    return simulate_superglass_lifetime(
        slab,
        sweep[0]["psi"],
        sweep[1]["energy_per_atom_k"],
        temperatures_k=(0.0, 0.8),
        steps=200,
        dt_fs=6,
        substeps=5,
        stride=50,
        seed=17,
        inherent_steps=1200,
        phase_steps=120,
    )


def test_periodic_centroids_and_defects(slab):
    # The two-site cell has maxima at (0,0) and (a/2, sqrt(3)*a/2).
    x = 2 * math.pi * torch.arange(64, dtype=torch.float64) * 10 / 64
    y = 2 * math.pi * torch.arange(64, dtype=torch.float64) * 6 / 64
    rho = 2 + 2 * x.cos()[:, None] * y.cos() + (2 * y).cos()
    points = detect_droplet_centroids(rho, slab.dx)
    assert points.shape == (120, 2)
    assert ((0 <= points) & (points < slab.box)).all()
    order = bond_orientational_order(points, slab.box)
    assert order["psi6"] > 0.95 and order["defect_fraction"] < 0.05
    assert (order["coordination"] == 6).all()
    assert order["local_psi6"].min() > 0.95
    noise = torch.randn(points.shape, generator=torch.Generator().manual_seed(25))
    displaced = points + 0.65 * noise
    disorder = bond_orientational_order(displaced, slab.box)
    moved = bond_orientational_order(displaced + 1.33 * slab.box, slab.box)
    assert disorder["psi6"] < 0.55
    assert moved["psi6"] == pytest.approx(disorder["psi6"], abs=1e-12)
    assert moved["defect_fraction"] > 0
    assert {5, 7}.issubset(moved["coordination"].tolist())
    # Euler characteristic of a torus gives zero total disclination charge.
    assert (6 - moved["coordination"]).sum() == 0


def test_ramp_reproducibility_and_input_checks(slab):
    args = dict(quench_time_fs=7.5, total_time_fs=13.0, seed=8, relax_steps=0)
    rng = torch.random.get_rng_state()
    p = quench_protocol(slab, RHO0, TARGET, **args)
    q = quench_protocol(slab, RHO0, TARGET, **args)
    assert torch.equal(p, q) and torch.equal(rng, torch.random.get_rng_state())
    assert float(p.abs().square().mean()) == pytest.approx(TARGET * slab.slab_thickness)
    # A sub-step ramp must not collapse into an instantaneous quench.
    split = dict(quench_time_fs=3.5, total_time_fs=7, seed=8, relax_steps=0)
    torch.testing.assert_close(
        quench_protocol(slab, RHO0, TARGET, dt_fs=7, **split),
        quench_protocol(slab, RHO0, TARGET, dt_fs=3.5, **split),
        atol=1e-14,
        rtol=0,
    )
    with pytest.raises(ValueError):
        quench_protocol(slab, RHO0, TARGET, quench_time_fs=12, total_time_fs=8)
    with pytest.raises(ValueError):
        bond_orientational_order(torch.zeros(3, 2), slab.box)
    assert not len(detect_droplet_centroids(torch.ones(12, 10), 0.5))


def test_rapid_quench_retains_superflow(slab, sweep):
    glass, crystal = sweep
    assert slab.roton_gap(TARGET)[2]
    assert glass["contrast"] > 0.8
    assert glass["psi6"] < 0.55 < 0.95 < crystal["psi6"]
    assert glass["h6"] < 0.45 < 0.90 < crystal["h6"]
    assert glass["n5"] and glass["n7"]
    assert glass["defect_fraction"] > crystal["defect_fraction"]
    assert glass["ring_modes"] > 2 * crystal["ring_modes"]
    assert glass["excess_k"] > 0 == crystal["excess_k"]
    for row in sweep:
        assert row["mean_density"] == pytest.approx(TARGET, rel=1e-12)
        assert 0.05 < row["f_s"] <= row["leggett"] < 1
        assert row["current_x"].mean().item() == pytest.approx(row["f_s_axes"][0], abs=1e-4)
        cuts = row["current_x"].mean(dim=1)
        assert row["current_x_slice_range"] == pytest.approx(float(cuts.max() - cuts.min()))
        energies = [slab.energy(p, (s * TWIST, 0)) for s, p in zip((-1, 1), row["twisted_psi"][0])]
        rigid = KINETIC_EV_A2 * row["particle_number"] * (TWIST / slab.box[0]) ** 2
        curvature = (sum(energies) - 2 * slab.energy(row["psi"])) / (2 * rigid)
        assert float(curvature) == pytest.approx(row["f_s_axes"][0], abs=1e-7)


def test_hamiltonian_arrest(slab, sweep, lifetime):
    cold = lifetime[0]
    assert cold["max_norm_drift"] < 1e-11
    assert cold["max_energy_drift"] < 1e-5
    assert cold["tau_relax_fs"] is None and cold["rate_per_fs"] == 0
    assert all(s["psi6"] < 0.55 and s["h6"] < 0.45 for s in cold["samples"])
    # Check the live path is the actual oracle trajectory without any projection.
    first = slab.rollout(sweep[0]["psi"], 250, 6, stride=250)[-1]
    torch.testing.assert_close(cold["psi"][1], first, rtol=0, atol=1e-13)


def test_thermal_relaxation(lifetime):
    cold, hot = lifetime
    assert torch.equal(cold["psi"][0], hot["psi"][0])
    start, end = hot["samples"][0], hot["samples"][-1]
    # Noise raises the instantaneous energy. Measure structural relaxation
    # at fixed filling on independently cooled copies of the same snapshots.
    assert end["inherent_excess_k"] < min(
        start["inherent_excess_k"], cold["samples"][-1]["inherent_excess_k"]
    )
    assert end["excess_k"] > end["inherent_excess_k"]
    assert max(s["inherent_residual_ev"] for s in hot["samples"]) <= 1e-10
    assert 0 < hot["tau_relax_fs"] == pytest.approx(1 / hot["rate_per_fs"])
    assert all(0 < s["f_s_effective"] <= 1 for s in hot["samples"])


def test_unconverged_cooling_suppresses_fit():
    from pxd_md_world.superfluid.superglass_quench import _decay_rate

    samples = [
        dict(time_fs=0, inherent_excess_k=1.0, inherent_residual_ev=0.0),
        dict(time_fs=10, inherent_excess_k=0.8, inherent_residual_ev=1e-6),
    ]
    assert _decay_rate(samples) == 0
    samples[-1]["inherent_residual_ev"] = 1e-11
    assert _decay_rate(samples) == pytest.approx(-math.log(0.8) / 10)


def test_superglass_surrogate(slab, sweep):
    result = benchmark_superglass_cslwm(slab, sweep[0]["psi"], steps=32, epochs=4)
    assert result["equivariance_error"] < 1e-12
    assert result["latent_norm_drift"] < 1e-11
    assert result["step_error"] < 1e-12
    assert result["fold_error"] < 1e-12
    assert result["speedup"] > 1
    arrays = result["arrays"]
    assert result["test_seed"] != result["seed"]
    held = torch.from_numpy(arrays["test_initial"])
    torch.testing.assert_close(held.abs(), sweep[0]["psi"].abs())
    for wave in torch.from_numpy(arrays["train_initial"]):
        assert not torch.allclose(wave.abs(), held.abs())
    # The complete test trajectory must originate at that very perturbation.
    ref = slab.rollout(held, 32 * 6, 2.0, stride=6).abs().square()
    torch.testing.assert_close(ref, torch.from_numpy(arrays["density"][0]))
    macro = slab.rollout(held, 32, 12.0).abs().square()

    def error(x):
        return float((x - ref).norm() / ref.norm())

    assert result["frozen"]["density_relative_error"] == pytest.approx(error(ref[:1]))
    assert result["macro_oracle"]["density_relative_error"] == pytest.approx(error(macro))
    assert result["matched_step_speedup"] == pytest.approx(
        result["macro_oracle"]["rollout_ms"] / result["cslwm"]["rollout_ms"]
    )
    for key in ("ring_relative_error", "angular_relative_error"):
        assert result["cslwm"][key] < result["baseline"][key]
    assert result["arrays"]["density"].shape == (3, 33, *slab.shape)
