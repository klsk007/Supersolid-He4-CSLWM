"""Short one-thread checks using independent controls and actual CPU trajectories."""

import math

import pytest
import torch

from pxd_md_world.superfluid import (
    RHO0,
    SupersolidCSLWMTrainer,
    SupersolidOTGPE,
    build_bicrystal_grain_boundary,
    compare_vortex_pinning,
    compute_dual_goldstone_spectra,
    compute_maxwell_coexistence,
    imprint_supersolid_vortex_pair,
    plaquette_winding,
    verify_supersolid_3d,
)
from pxd_md_world.units import KB_EV_PER_K

A = 2 * math.pi / math.sqrt(3)


def test_maxwell_common_tangent():
    model = SupersolidOTGPE((24, 24), (A / 12, math.pi / 12), slab_thickness=6)
    densities = [x * RHO0 for x in (1.2, 1.3, 1.4, 1.5)]
    result = compute_maxwell_coexistence(model, densities)
    rows = result["curve"]
    assert rows[0]["delta_p_bar"] < 0 < rows[-1]["delta_p_bar"]
    assert result["rho_sf"] < RHO0 < result["rho_ss"]
    assert result["density_jump_ratio"] == pytest.approx(result["rho_ss"] / result["rho_sf"] - 1)
    # Reconstruct both phases from independent seeds at the returned endpoints.
    for phase, seed_amplitude in (("sf", 0.0), ("ss", 0.2)):
        field = model.relax_ground_state(
            result["rho_" + phase], seed_amplitude=seed_amplitude, seed=12, tol=1e-12
        )
        state = model.thermodynamic_state(field)
        assert state["mu_ev"] / KB_EV_PER_K == pytest.approx(result["mu_coex_k"], abs=2e-5)
        assert state["pressure_bar"] == pytest.approx(result["p_coex_bar"], abs=1e-4)
    with pytest.raises(ValueError, match="crossing"):
        compute_maxwell_coexistence(model, densities[-2:])


def test_periodic_imprint_across_seam():
    model = SupersolidOTGPE((40, 36), 0.4)
    base = model.relax_ground_state(RHO0, seed_amplitude=0)
    pair = ((14.2, 5.4), (1.8, 8.6))
    raw = imprint_supersolid_vortex_pair(model, base, pair, relax_steps=0)
    field = imprint_supersolid_vortex_pair(model, base, pair, relax_steps=40)
    w = plaquette_winding(field)
    assert w[35, 13] == 1 and w[4, 21] == -1 and w.abs().sum() == 2
    torch.testing.assert_close(field.angle(), raw.angle())
    torch.testing.assert_close(field.norm(), base.norm())
    assert model.energy(field) < model.energy(raw)


def test_dipole_pinning_and_circulation():
    model = SupersolidOTGPE((80, 80), (A / 8, math.pi / 8), c4=0.45)
    out = compare_vortex_pinning(
        model,
        0.8 * RHO0,
        1.65 * RHO0,
        steps=600,
        dt_fs=4.0,
        stride=17,
        relax_steps=100,
        phase_steps=100,
    )
    assert out["time_fs"][-1] == 2400
    assert 0.20 < out["f_s"] < 0.28
    sf, ss = out["sf"], out["ss"]
    assert sf["pressure_bar"] < 14 < ss["pressure_bar"]
    for run in (sf, ss):
        assert (run["charges"] == torch.tensor([1, -1])).all()
        assert run["norm_drift"].abs().max() < 1e-11
        assert run["energy_drift"].abs().max() < 1e-5
        assert run["dy"].shape == out["time_fs"].shape
        for prefix, index in (("", 0), ("final_", -1)):
            loops = plaquette_winding(torch.exp(1j * run[prefix + "phase"]))
            i, j = (run["positions"][index] / model.k.new_tensor(model.dx)).floor().long().T
            torch.testing.assert_close(loops[i, j], run["charges"][index])
    assert ss["core_density_ratio"].max() < 0.1
    assert sf["dy"][-1] > 0.3
    assert ss["dy"].abs().max() < 0.4 * sf["dy"][-1]


def test_longitudinal_acoustic_splitting():
    model = SupersolidOTGPE((72, 16), (A / 12, math.pi / 8))
    options = dict(steps=3072, dt_fs=15.0, modes=2)
    liquid = model.relax_ground_state(1.04 * RHO0, seed_amplitude=0)
    crystal = model.relax_ground_state(1.83 * RHO0, seed_amplitude=0.2)
    sf = compute_dual_goldstone_spectra(model, liquid, **options)
    ss = compute_dual_goldstone_spectra(model, crystal, **options)
    expected = model.bogoliubov_spectrum(sf["kx"], 1.04 * RHO0) / KB_EV_PER_K
    torch.testing.assert_close(sf["branches_k"], expected[None], atol=0.05, rtol=0)
    slow, fast = ss["branches_k"]
    assert (slow < expected).all() and (expected < fast).all()
    assert (ss["phase_weight"][0] > 10).all() and (ss["phase_weight"][1] < 1).all()
    for branch in (slow, fast):
        assert 1.7 < branch[1] / branch[0] < 2.2
        for j, energy in enumerate(branch):
            i = int((ss["energy_k"] - energy).abs().argmin())
            for observable in ("S", "S_j"):
                line = ss[observable][:, j]
                assert line[i] > max(line[i - 1], line[i + 1])


def test_bicrystal_flow():
    length = A * math.sqrt(13)
    model = SupersolidOTGPE((40, 128), (length / 40, 2 * math.sqrt(3) * length / 128))
    out = build_bicrystal_grain_boundary(
        model, 2.5 * RHO0, tilt_deg=math.degrees(math.atan(math.sqrt(3) / 7))
    )
    assert 0 < out["f_s_bulk"] < 0.10 and out["f_s_parallel"] > out["f_s_bulk"]
    assert out["current_ratio"] > 1.25
    assert float(out["current_x"].mean()) == pytest.approx(out["f_s_parallel"], abs=5e-5)
    profile = out["current_x"].mean(0)
    for row in (32, 96):
        assert profile[row] > 1.25 * profile[out["bulk_mask"]].mean()
    with pytest.raises(RuntimeError, match="Unrelaxed"):
        build_bicrystal_grain_boundary(model, 2.5 * RHO0, relax_steps=1)


def test_spontaneous_3d_order():
    out = verify_supersolid_3d(size=20, mean_density=1.83 * RHO0)
    assert out["pressure_bar"] > 0
    assert out["bragg_peak"] > 0.01 > out["initial_bragg_peak"]
    assert 0 < out["f_s"] <= out["leggett"] + 1e-3 < 1
    for fraction, bound in zip(out["f_s_axes"], out["leggett_axes"]):
        assert 0 < fraction <= bound + 1e-3 < 1
    peaks = torch.fft.fftshift(out["structure"]) > 0.5 * out["bragg_peak"]
    assert torch.linalg.matrix_rank(peaks.nonzero().double() - 10) == 3


def test_folded_surrogate_conservation_and_retention():
    before = torch.random.get_rng_state()
    trainer = SupersolidCSLWMTrainer(size=32).fit(epochs=12)
    out = trainer.evaluate(steps=32)
    torch.testing.assert_close(torch.random.get_rng_state(), before)
    m = out["metrics"]
    assert m["coarse_nyquist"] < m["k_peak"] and m["fold_error"] < 1e-12
    assert m["equivariance_error"] < 1e-12 and m["step_error"] < 1e-12
    assert m["latent_norm_drift"] < 1e-11 and m["cslwm"]["norm_drift"] < 1e-11
    assert m["test_seed"] not in (*m["training_seeds"], 51)
    # Score rather than require a particular ranking on new excitations.
    for i, key in enumerate(("cslwm", "baseline"), 1):
        trace = out["snapshots"]["bragg"]
        assert m[key]["bragg_mae"] == pytest.approx(float((trace[i] - trace[0]).abs().mean()))
    assert m["cslwm"]["bragg_mae"] < 1e-3
    assert m["macro_oracle"]["density_mse"] < m["cslwm"]["density_mse"]
    # Throughput depends on the host. Test the arithmetic, including the matched-step control.
    for key, ratio in (("oracle", "speedup"), ("macro_oracle", "speedup_vs_macro")):
        assert m[ratio] == pytest.approx(m[key]["rollout_ms"] / m["cslwm"]["rollout_ms"])
        assert len(m["timing_ms"][key]) == 3 and min(m["timing_ms"][key]) > 0

    # Retain the original seed-51 comparison strictly as a development regression.
    from pxd_md_world.superfluid.supersolid_cslwm import _observables

    psi = trainer._initial(51)
    reference = trainer.oracle.rollout(psi, 160, 2, stride=5)
    peak = _observables(reference, reference, trainer.oracle.dx[0])[0]
    errors = []
    for baseline in (False, True):
        movie, _ = trainer.rollout(psi, 32, baseline=baseline)
        bragg, _, score = _observables(movie, reference, trainer.oracle.dx[0])
        errors.append(dict(bragg_mae=float((bragg - peak).abs().mean()), **score))
    for key in ("bragg_mae", "density_mse", "current_mse", "phase_error"):
        assert errors[0][key] < errors[1][key]


def test_spectral_parseval_with_signed_frequency_folding():
    model = SupersolidOTGPE((72, 16), (A / 12, math.pi / 8))
    initial = model.relax_ground_state(RHO0, seed_amplitude=0)
    # Even and odd numbers of samples include distinct Nyquist endpoint cases.
    for strides in (95, 96):
        result = compute_dual_goldstone_spectra(
            model, initial, steps=16 * strides, dt_fs=12, modes=1
        )
        phase = model.k[1, 0, 0] * model.dx[0] * torch.arange(72, dtype=torch.float64)
        psi = initial * torch.exp(1e-3 * torch.exp(1j * phase[:, None]))
        psi = psi * (initial.norm() / psi.norm())
        movie = model.rollout(psi, 16 * strides, 12, stride=16)
        signal = torch.fft.fft2(movie.abs().square())[:, 1, 0] * model.dv
        w = torch.hann_window(len(movie), periodic=False, dtype=torch.float64)
        expected = ((signal - signal.mean()) * w).abs().square().sum() / (
            w.square().sum() * RHO0 * model.volume
        )
        torch.testing.assert_close(result["S"].sum(), expected, atol=1e-16, rtol=1e-9)


def test_reject_unrelaxed_cube():
    with pytest.raises(RuntimeError, match="Unrelaxed"):
        verify_supersolid_3d(size=12, relax_steps=1)
