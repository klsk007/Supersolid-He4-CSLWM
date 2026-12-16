"""Deterministic small CPU checks of the periodic vortex experiments."""

import math

import numpy as np
import pytest
import torch

from pxd_md_world.superfluid import (
    RHO0,
    SupersolidOTGPE,
    SupersolidOTGPE3D,
    benchmark_3d_supersolid_cslwm,
    extract_vortex_points_3d,
    imprint_3d_orthogonal_vortices,
    plaquette_winding,
    plaquette_winding_3d,
    simulate_3d_vortex_reconnection,
    sweep_vortex_induced_melting,
    vortex_line_length_3d,
)
from pxd_md_world.superfluid.oracle_ot_gpe import HBAR_EV_FS, KINETIC_EV_A2

DX = math.sqrt(2) * math.pi / 8


def test_orthogonal_pairs_are_neutral_on_every_slice():
    o = SupersolidOTGPE3D((16,) * 3, DX)
    base = o.relax_ground_state(RHO0, seed_amplitude=0)
    raw = imprint_3d_orthogonal_vortices(o, base, relax_steps=0)
    psi = imprint_3d_orthogonal_vortices(o, base, relax_steps=12)
    assert o.energy(psi) < o.energy(raw)
    torch.testing.assert_close(psi.angle(), raw.angle())
    torch.testing.assert_close(psi.norm(), base.norm())
    assert extract_vortex_points_3d(base, DX).shape == (0, 3)
    for field in (psi, psi.roll((8, 5, 3), (0, 1, 2))):
        flux = plaquette_winding_3d(field)
        for axis, w in enumerate(flux):
            plane = ((axis + 1) % 3, (axis + 2) % 3)
            assert not w.sum(plane).any()
            assert (w.abs().sum(plane) == (0 if axis == 1 else 2)).all()
            assert w.dtype == torch.long and w.abs().max() <= 1
        assert vortex_line_length_3d(field, DX) == pytest.approx(4 * float(o.box[0]))
        points = extract_vortex_points_3d(field, o.dx)
        assert points.shape == (64, 3) and ((points >= 0) & (points < o.box)).all()
        assert torch.unique(points, dim=0).shape == points.shape
    with pytest.raises(ValueError, match="offset"):
        imprint_3d_orthogonal_vortices(o, base, offset_frac=0)


def test_odd_separation_and_signed_plaquette_centers():
    o = SupersolidOTGPE3D((16,) * 3, DX)
    base = o.relax_ground_state(RHO0, seed_amplitude=0)
    # Four-cell y offset caps the z separation at seven cells.
    field = imprint_3d_orthogonal_vortices(o, base, offset_frac=0.25, relax_steps=0)
    wx, wy, wz = plaquette_winding_3d(field)
    assert (wx[:, 8, 5] == 1).all() and (wx[:, 8, 12] == -1).all()
    assert (wz[1, 4] == 1).all() and (wz[8, 4] == -1).all()
    assert not wy.any()
    lengths = (0.3, 0.4, 0.7)
    assert vortex_line_length_3d(field, lengths) == pytest.approx(2 * 16 * (0.3 + 0.7))
    points = extract_vortex_points_3d(field, lengths)
    expected = points.new_tensor([0.0, 8.5 * 0.4, 5.5 * 0.7])
    assert torch.isclose(points, expected).all(1).any()


def test_twisted_plane_wave_and_bulk_gradient_on_odd_grid():
    o = SupersolidOTGPE3D((8, 10, 9), DX, c6=0.7)
    x = torch.arange(8, dtype=torch.float64)
    field = math.sqrt(RHO0) * torch.exp(2j * math.pi * x[:, None, None] / 8).expand(o.shape)
    number = RHO0 * o.volume
    for twist in (-0.25, 0.25):
        expected = KINETIC_EV_A2 * ((2 * math.pi + twist) / float(o.box[0])) ** 2
        assert float(o.energy(field, (twist, 0, 0))) / number == pytest.approx(expected, rel=1e-13)
    energy = KINETIC_EV_A2 * (2 * math.pi / o.box[0]) ** 2
    torch.testing.assert_close(
        o.step(field, 1.5),
        field * torch.exp(-1.5j * energy / HBAR_EV_FS),
        atol=1e-14,
        rtol=0,
    )
    # Compare the real-FFT potential against autodiff of the full complex FFT energy.
    rng = torch.Generator().manual_seed(42)
    psi = (field + 0.1 * torch.randn(o.shape, generator=rng, dtype=field.dtype)).requires_grad_()
    (grad,) = torch.autograd.grad(o.energy(psi), psi)
    kinetic = torch.fft.ifftn(o.kinetic * torch.fft.fftn(psi))
    target = kinetic + o.chemical_potential_field(psi) * psi
    torch.testing.assert_close(grad / (2 * o.dv), target, atol=1e-15, rtol=0)


def test_stiffness_relaxes_the_untwisted_reference():
    o = SupersolidOTGPE3D((16,) * 3, DX, c4=0.85)
    base = o.relax_ground_state(RHO0, seed_amplitude=0)
    assert o.superfluid_fraction(base)["f_s"] == pytest.approx(1.0, abs=1e-10)
    with pytest.raises(ValueError, match="too small"):
        o.superfluid_fraction(base, twist=1e-9)
    seed = o.relax_ground_state(1.83 * RHO0, steps=0, origin_shift=0.5)
    with pytest.raises(RuntimeError, match="Unrelaxed"):
        o._check_stationary(seed)
    fs = o.superfluid_fraction(seed)["f_s"]
    assert 0.1 < fs < 0.85
    reference = o.relax_ground_state(1.83 * RHO0, origin_shift=0.5)
    assert o.superfluid_fraction(reference, twist=0.025)["f_s"] == pytest.approx(fs, abs=1e-5)


def test_bulk_functional_reduces_to_slab_and_reverses():
    # A field constant along z must reproduce the slab functional per unit depth.
    slab = SupersolidOTGPE((16, 16), DX, c6=0.7)
    cube = SupersolidOTGPE3D((16, 16, 8), DX, c6=0.7)
    psi = slab.relax_ground_state(1.5 * RHO0, steps=0, seed_amplitude=0.3)
    field = psi[..., None].repeat(1, 1, 8)
    torch.testing.assert_close(cube.energy(field), slab.energy(psi) * cube.box[2])
    path = cube.rollout(field, 5, 1.5, stride=3)
    reference = slab.rollout(psi, 5, 1.5, stride=3)
    torch.testing.assert_close(path, reference[..., None].expand_as(path), atol=1e-14, rtol=0)
    reverse = cube.rollout(path[-1], 5, -1.5, stride=5)
    torch.testing.assert_close(reverse[-1], field, atol=1e-14, rtol=0)


def test_free_reconnection_and_interstitial_pinning():
    o = SupersolidOTGPE3D((24,) * 3, DX, c4=0.85)
    r = simulate_3d_vortex_reconnection(o, RHO0, 1.83 * RHO0, steps=1020, stride=30, dt_fs=2)
    assert 0.10 < r.f_s < 0.85
    assert r.norm_drift.max() < 1e-11 and r.energy_drift.max() < 1e-5
    assert r.bragg[1].min() > r.bragg[0].max() > 0
    assert r.bragg[1, -1] < 0.85 * r.bragg[1, 0]
    assert r.local_bragg[1, -1].std() > 0.001
    # Only resolved graphs can establish a change in the periods of the filaments.
    resolved = (r.junctions == 0) & (r.threading == 0) & (r.components >= 2)
    assert resolved.any(axis=1).all()
    sf, ss = resolved.argmax(axis=1)
    assert 0 < sf < ss and (r.threading[1, : sf + 1] == 4).all()
    assert r.core_density_ratio[1, : sf + 1].max() < 0.5
    np.testing.assert_allclose(r.core_density_ratio[0], 1)
    assert r.separation[1, sf] > r.separation[0, sf]
    for field in torch.from_numpy(r.fields[:, -1]):
        w = plaquette_winding_3d(field)
        assert not sum(v.roll(-1, i) - v for i, v in enumerate(w)).any()


def test_melting_is_measured_at_the_requested_winding():
    a = 2 * math.pi / math.sqrt(3)
    o = SupersolidOTGPE((96, 96), (3 * a / 96, 4 * math.pi / 96), c4=1.0)
    s = sweep_vortex_induced_melting(o, 1.3 * RHO0)
    np.testing.assert_array_equal(s.pair_counts, [0, 1, 2, 4, 6, 8])
    w = plaquette_winding(torch.from_numpy(s.fields), (1, 2)).numpy()
    for sign in (-1, 1):
        np.testing.assert_array_equal((w == sign).sum((1, 2)), s.pair_counts)
    for order in (s.bragg_peak, s.h6):
        assert np.all(np.diff(order) < 0) and order[-1] < order[0] / 2
    np.testing.assert_allclose(s.vortex_density * float(o.box.prod()), 2 * s.pair_counts)
    np.testing.assert_allclose(s.bragg_peak, s.structure.max(axis=(1, 2)))
    assert s.lattice_a == pytest.approx(a)
    assert s.excess_energy_ev[-1] > s.excess_energy_ev[0] == 0


def test_three_dimensional_fold_and_cpu_rollout():
    o = SupersolidOTGPE3D((16,) * 3, DX)
    rng = torch.random.get_rng_state()
    r = benchmark_3d_supersolid_cslwm(o, 1.83 * RHO0, steps=20, epochs=3)
    torch.testing.assert_close(torch.random.get_rng_state(), rng)
    assert max(r.fold_error, r.step_error, r.equivariance_error) < 1e-12
    assert max(r.latent_norm_drift.max(), r.norm_drift[1].max()) < 1e-11
    assert r.bragg_mae[1] < r.bragg_mae[2]
    assert r.relative_rmse[1] < r.relative_rmse[2]
    assert r.settings["evaluation_seed"] != r.settings["seed"]
    for training in r.training_initial_fields:
        assert not np.allclose(np.abs(training), np.abs(r.initial_field))
    assert r.macro_oracle_rrmse.shape == r.time_fs.shape
    assert r.macro_oracle_rrmse[0] == 0 and np.all(r.macro_oracle_ms > 0)
    assert np.sqrt(np.mean(r.macro_oracle_rrmse**2)) < r.relative_rmse[1]
    assert r.speedup == pytest.approx(np.median(r.rollout_ms[0]) / np.median(r.rollout_ms[1]))
    # Absolute speed depends on host load. The verifier reports the benchmark target.
    assert np.isfinite(r.rollout_ms).all() and r.rollout_ms.min() > 0
