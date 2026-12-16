"""Check both SHA-256 bindings and reconstruct the superglass observables."""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _superfluid_archive import load_pair  # noqa: E402

sys.path[:0] = [
    str(HERE.parent / p) for p in ("src", "upstream/PxD-World/src", "upstream/PxD-TransJEPA/src")
]

from pxd_md_world.superfluid import (  # noqa: E402
    KINETIC_EV_A2,
    RHO0,
    SupersolidOTGPE,
    bond_orientational_order,
    detect_droplet_centroids,
)
from pxd_md_world.superfluid.he3_gb_blockade import _phase_response  # noqa: E402
from pxd_md_world.units import KB_EV_PER_K  # noqa: E402


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fields(record, names):
    expected = set(names.split())
    require(
        record.keys() == expected, f"Unexpected or missing JSON fields: {expected ^ record.keys()}"
    )


def close(actual, expected, atol=1e-11):
    require(np.shape(actual) == np.shape(expected), "Diagnostic shape mismatch")
    require(np.asarray(actual).dtype.kind in "fiuc", "Expected a numerical diagnostic")
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=atol, equal_nan=False)


def check_structure(row, slab, psi, e_crystal, prefix=""):
    """Diagnostics shared by the quench endpoints and all lifetime samples."""
    rho = psi.abs().square()
    number = float(rho.sum() * slab.dv)
    energy = float(slab.energy(psi))
    close(row["particle_number"], number)
    per_atom = energy / (number * KB_EV_PER_K)
    if not prefix:
        close(row["energy_per_atom_k"], per_atom)
    close(row[prefix + "excess_k"], per_atom - e_crystal)
    order = slab.crystalline_observables(psi)
    close(row[prefix + "h6"], order["h6"])
    points = detect_droplet_centroids(rho, slab.dx)
    bonds = bond_orientational_order(points, slab.box)
    close(row[prefix + "psi6"], bonds["psi6"])
    close(row[prefix + "local_psi6"], float(bonds["local_psi6"].mean()))
    close(row[prefix + "defect_fraction"], bonds["defect_fraction"])
    return points.numpy(), bonds["coordination"].numpy(), order


def stationary_residual(slab, psi, angle=(0.0, 0.0)):
    """RMS Euler–Lagrange residual per amplitude, in eV."""
    k = slab.k + slab.k.new_tensor(angle) / slab.box
    kinetic = KINETIC_EV_A2 * k.square().sum(-1)
    h = torch.fft.ifft2(kinetic * torch.fft.fft2(psi)) + slab.chemical_potential_field(psi) * psi
    mu = (psi.conj() * h).real.sum() / psi.abs().square().sum()
    return float((h - mu * psi).norm() / psi.norm())


def check_twists(slab, row, wave, twisted, twist, current, tol):
    """Reconstruct the symmetric energy curvature and the odd current separately."""
    rho = wave.abs().square().numpy()
    energy = float(slab.energy(wave))
    number = rho.sum() * slab.dv
    fractions, bounds = [], []
    require(stationary_residual(slab, wave) <= tol, "Unconverged reference")
    for axis, states in enumerate(twisted):
        q = twist / float(slab.box[axis])
        energies, flux = [], []
        for sign, field in zip((-1, 1), states):
            close(np.sum(np.abs(field) ** 2) * slab.dv, number)
            angle = [0.0, 0.0]
            angle[axis] = sign * twist
            require(
                stationary_residual(slab, torch.from_numpy(field), angle) <= tol,
                "Unconverged twist",
            )
            energies.append(float(slab.energy(torch.from_numpy(field), phase_twist=angle)))
            momentum = np.fft.ifft2((slab.k[..., axis].numpy() + sign * q) * np.fft.fft2(field))
            flux.append((field.conj() * momentum).real)
        odd = (flux[1] - flux[0]) / (2 * q * rho.mean())
        if axis == 0:
            close(current, odd)
            close(row["current_x_slice_range"], np.ptp(odd.mean(axis=1)))
            require(odd.mean(axis=1).min() > 0, "No through-going x supercurrent")
        fraction = (sum(energies) - 2 * energy) / (2 * KINETIC_EV_A2 * number * q**2)
        # The finite-twist derivative and secant agree up to O(q²).
        close(fraction, odd.mean(), atol=1e-4)
        profile = rho.mean(axis=1 - axis)
        bound = 1 / (profile.mean() * np.mean(1 / profile))
        require(0 < fraction <= bound + 1e-7, "Directional response outside Leggett bound")
        fractions.append(fraction)
        bounds.append(bound)
    close(row["leggett_axes"], bounds)
    close(row["leggett"], np.mean(bounds))
    close(row["f_s_axes"], fractions, atol=1e-7)
    close(row["f_s"], np.mean(fractions), atol=1e-7)
    require(0 < row["f_s"] <= row["leggett"] < 1, "Fraction outside Leggett bound")


def check_sweep(report, slab, read):
    rows = report["sweep"]
    n = len(rows)
    times = [row["quench_time_fs"] for row in rows]
    require(n >= 3 and times[0] == 0 and np.all(np.diff(times) > 0), "Quench rate sweep")
    schedule = report["protocols"]["quench"]
    fields(
        schedule,
        "quench_times_fs hold_time_fs dt_fs gamma noise_amplitude triad_amplitude "
        "relax_steps relax_dt_fs tol twist_steps",
    )
    close(schedule["quench_times_fs"], times)
    for key in ("hold_time_fs", "dt_fs", "gamma", "relax_dt_fs", "tol"):
        require(schedule[key] > 0, f"Invalid quench parameter: {key}")
    for key in ("relax_steps", "twist_steps"):
        require(type(schedule[key]) is int and schedule[key] > 0, f"Invalid {key}")
    require(0 <= schedule["triad_amplitude"] < schedule["noise_amplitude"] < 0.1, "Initial noise")
    grid = report["model"]
    psi = read("psi", n, *slab.shape, dtype=np.complex128)
    twisted = read("twisted_psi", n, 2, 2, *slab.shape, dtype=np.complex128)
    structure = read("S_k", n, *slab.shape)
    current = read("current_x", n, *slab.shape)
    glass, crystal = rows[0], rows[-1]
    for i, (row, wave) in enumerate(zip(rows, torch.from_numpy(psi))):
        fields(
            row,
            "quench_time_fs energy_per_atom_k excess_k mean_density pressure_bar particle_number "
            "psi6 local_psi6 defect_fraction n_droplets n5 n7 contrast h6 k_peak bragg_peak "
            "f_s f_s_axes leggett leggett_axes ring_modes current_x_slice_range",
        )
        points, z, order = check_structure(row, slab, wave, crystal["energy_per_atom_k"])
        close(read(f"centroids_{i}", len(points), 2), points)
        close(read(f"coordination_{i}", len(points), dtype=np.int64), z)
        require(np.all((points >= 0) & (points < slab.box.numpy())), "Centroid outside cell")
        require(row["n_droplets"] == len(points), "Mismatched droplet count")
        for k in (5, 7):
            require(row[f"n{k}"] == np.count_nonzero(z == k), f"Incorrect {k}-fold count")
        close(structure[i], order["S_k"].numpy())
        modes = np.fft.fft2(np.abs(psi[i]) ** 2) * slab.dv
        total = modes[0, 0].real
        modes[0, 0] = 0
        close(structure[i], np.abs(modes) ** 2 / total)
        close(row["bragg_peak"], np.max(np.abs(modes) / total) ** 2)
        for name in ("contrast", "k_peak", "bragg_peak"):
            close(row[name], order[name])
        thermo = slab.thermodynamic_state(wave)
        close(row["mean_density"], thermo["mean_density"])
        close(row["mean_density"], grid["rho_target"])
        close(row["pressure_bar"], thermo["pressure_bar"])
        require(row["pressure_bar"] > 0, "Nonpositive pressure")
        check_twists(slab, row, wave, twisted[i], grid["twist_rad"], current[i], schedule["tol"])

    require(glass["contrast"] > 0.8 and glass["f_s"] > 0.08, "Insufficient contrast or stiffness")
    require(glass["h6"] < 0.45 and glass["psi6"] < 0.55, "Glass too ordered")
    require(crystal["h6"] > 0.9 and crystal["psi6"] > 0.95, "No annealed hexagonal crystal")
    require(glass["n5"] > 0 and glass["n7"] > 0, "Missing 5/7 disclinations")
    require(glass["defect_fraction"] > crystal["defect_fraction"], "No enhanced disorder")
    require(glass["excess_k"] > 0, "Glass energy below annealed crystal")
    # Effective number of Fourier pixels carrying the ring power. Sharp
    # six-spot diffraction has participation six, unlike a diffuse ring.
    annulus = np.abs(slab.k.norm(dim=-1).numpy() - 2) <= 0.30
    ring = structure[:, annulus]
    participation = ring.sum(axis=1) ** 2 / (ring**2).sum(axis=1)
    close([r["ring_modes"] for r in rows], participation)
    require(participation[0] > 2 * participation[-1], "No broadening of roton ring")
    require(glass["bragg_peak"] < crystal["bragg_peak"], "No Bragg suppression")
    return psi[0]


def check_lifetime(report, slab, glass, read):
    rows = report["lifetime"]
    temperatures = [row["temperature_k"] for row in rows]
    require(temperatures == [0, 0.05, 0.30, 0.80], "Incorrect bath temperatures")
    schedule = report["protocols"]["lifetime"]
    fields(
        schedule,
        "temperatures_k steps dt_fs substeps stride seed gamma0 cutoff_inv_a inherent_steps phase_steps",
    )
    close(schedule["temperatures_k"], temperatures)
    for key in ("steps", "substeps", "stride", "inherent_steps", "phase_steps"):
        require(type(schedule[key]) is int and schedule[key] > 0, f"Invalid {key}")
    require(type(schedule["seed"]) is int, "Bath seed")
    for key in ("gamma0", "dt_fs", "cutoff_inv_a"):
        require(schedule[key] > 0, f"Invalid bath parameter: {key}")
    steps = schedule["steps"]
    t = np.append(np.arange(0, steps, schedule["stride"]), steps)
    t = t * schedule["dt_fs"] * schedule["substeps"]
    n = len(t)
    waves = read("lifetime_psi", len(rows), n, *slab.shape, dtype=np.complex128)
    inherent = read("inherent_psi", len(rows), n, *slab.shape, dtype=np.complex128)
    e_crystal = report["sweep"][-1]["energy_per_atom_k"]
    relaxed = False
    for row, path, cooled in zip(rows, torch.from_numpy(waves), torch.from_numpy(inherent)):
        fields(
            row,
            "temperature_k tau_relax_fs rate_per_fs max_norm_drift max_energy_drift samples",
        )
        samples = row["samples"]
        close([s["time_fs"] for s in samples], t)
        close(path[0].numpy(), glass)
        close(cooled[0].numpy(), inherent[0, 0])
        for sample, wave, minimum in zip(samples, path, cooled):
            fields(
                sample,
                "time_fs energy_per_atom_k excess_k particle_number psi6 local_psi6 h6 "
                "defect_fraction f_s_effective inherent_excess_k inherent_psi6 "
                "inherent_local_psi6 inherent_h6 inherent_defect_fraction inherent_residual_ev",
            )
            check_structure(sample, slab, wave, e_crystal)
            check_structure(sample, slab, minimum, e_crystal, "inherent_")
            residual = stationary_residual(slab, minimum)
            close(sample["inherent_residual_ev"], residual, atol=1e-16)
            require(residual <= 1e-10, "Unconverged cooled sample")
            require(
                sample["inherent_excess_k"] <= sample["excess_k"] + 1e-10, "Cooling raised energy"
            )
            current = _phase_response(slab, wave.abs().square(), 0.05, schedule["phase_steps"])
            close(sample["f_s_effective"], float(current.mean()))
            require(0 < sample["f_s_effective"] <= 1, "Effective superfluidity")
        number = np.array([s["particle_number"] for s in samples])
        energy = number * [s["energy_per_atom_k"] for s in samples]
        dn = np.abs(number / number[0] - 1).max()
        de = np.abs(energy / energy[0] - 1).max()
        close(row["max_norm_drift"], dn, atol=1e-15)
        close(row["max_energy_drift"], de, atol=1e-14)
        require(dn < 1e-11, "Fixed-number trajectory lost particles")
        # Fit the energy of the cooled copies, excluding reversible bath
        # heating. Unresolved changes are censored, including at T = 0.
        x = np.array([s["inherent_excess_k"] for s in samples])
        rate = 0.0
        if (x > 0).all() and x[-1] < 0.99 * x[0]:
            rate = max(0.0, -(t @ np.log(x / x[0])) / (t @ t))
        close(row["rate_per_fs"], rate, atol=1e-15)
        if not rate:
            require(row["tau_relax_fs"] is None, "Lifetime with no resolved decay")
        else:
            close(row["tau_relax_fs"], 1 / rate)
        if row["temperature_k"] == 0:
            require(de < 1e-5, "Loss of T=0 energy conservation")
            require(rate == 0, "Spurious T=0 decay")
            require(all(s["psi6"] < 0.55 and s["h6"] < 0.45 for s in samples), "T=0 ordering")
        else:
            relaxed |= (
                rate > 0 and samples[-1]["inherent_local_psi6"] > samples[0]["inherent_local_psi6"]
            )
    require(relaxed, "No finite-temperature structural relaxation")


def check_cslwm(m, slab, glass, read):
    fields(
        m,
        "steps epochs repeats dt_fs macro_factor seed scale training_steps training_trajectories "
        "equivariance_error latent_norm_drift step_error fold_error speedup oracle cslwm baseline "
        "test_seed torch_threads macro_oracle matched_step_speedup frozen",
    )
    for key in (
        "epochs",
        "training_steps",
        "training_trajectories",
        "steps",
        "repeats",
        "macro_factor",
    ):
        require(type(m[key]) is int and m[key] > 0, f"Invalid training or rollout parameter: {key}")
    require(type(m["seed"]) is int and m["dt_fs"] > 0, "Invalid seed or fine time step")
    require(m["test_seed"] == (m["seed"] + 20261216) % 2**64, "Incorrect held-out seed")
    require(m["torch_threads"] == 1, "Expected single-thread timings")
    scale = m["scale"]
    require(scale in (2, 4) and all(n % scale == 0 for n in slab.shape), "Invalid folding scale")
    for key in ("equivariance_error", "step_error", "fold_error"):
        require(0 <= m[key] < 1e-12, f"CS-LWM {key}")

    n = m["steps"] + 1
    close(read("cs_time_fs", n), np.arange(n) * m["dt_fs"] * m["macro_factor"])
    density = read("cs_density", 3, n, *slab.shape)
    training = read(
        "cs_train_initial", m["training_trajectories"], *slab.shape, dtype=np.complex128
    )
    held = read("cs_test_initial", *slab.shape, dtype=np.complex128)
    rng = torch.Generator().manual_seed(m["seed"])
    r = slab.k.norm(dim=-1)
    acoustic = (r > 0) & (r < 0.9)
    for i, field in enumerate([*training, held]):
        testing = i == len(training)
        if testing:
            rng.manual_seed(m["test_seed"])
        noise = torch.randn(slab.shape, dtype=torch.complex128, generator=rng)
        noise = torch.fft.ifft2(torch.fft.fft2(noise) * acoustic)
        noise /= noise.abs().square().mean().sqrt()
        phase = 2 * math.pi * torch.rand((), dtype=torch.float64, generator=rng)
        delta = (0 if testing else 0.01) * noise.real + 1j * (phase + 0.05 * noise.imag)
        expected = glass * np.exp(delta.numpy())
        close(field, expected * (np.linalg.norm(glass) / np.linalg.norm(expected)))
    require(
        all(not np.allclose(np.abs(held), np.abs(wave)) for wave in training),
        "Test is only a phase rotation of a training input",
    )
    factor = m["macro_factor"]
    replay = slab.rollout(torch.from_numpy(held), m["steps"] * factor, m["dt_fs"], stride=factor)
    close(density[0], replay.abs().square().numpy())
    require(density.min() >= 0 and np.any(density[0, -1] != density[0, 0]), "Invalid evolution")
    close(density[:, 0], np.stack([np.abs(glass) ** 2] * 3))
    drift = read("cs_norm_drift", 3, n)
    number = density.sum(axis=(-2, -1)) * slab.dv
    close(drift, np.abs(number / number[:, :1] - 1), atol=1e-14)
    close(m["latent_norm_drift"], drift[1].max(), atol=1e-18)
    require(drift.min() >= 0 and drift[:2].max() < 1e-11, "Particle number loss")
    elapsed = read("cs_rollout_ms", 3, m["repeats"])
    require(elapsed.min() > 0, "Nonpositive timing")
    median = np.median(elapsed, axis=1)
    close(m["speedup"], median[0] / median[1])
    require(m["speedup"] > 1, "No CPU speedup")
    macro_ms = read("cs_macro_rollout_ms", m["repeats"])
    require(macro_ms.min() > 0, "Nonpositive macro timing")
    macro = m["macro_oracle"]
    close(macro["rollout_ms"], np.median(macro_ms))
    close(m["matched_step_speedup"], np.median(macro_ms) / median[1])

    # Compare full Fourier pixels and annular averages independently. An
    # angularly rotated glass could pass a radial fidelity check alone.
    radius = slab.k.norm(dim=-1).numpy()
    width = 2 * math.pi / min(slab.box.tolist())
    bins = np.rint(radius / width).astype(int).ravel()
    count = np.bincount(bins)
    k = read("cs_k", len(count))
    close(k, width * np.arange(len(count)))
    radial = read("cs_radial_s", 3, n, len(count))
    ring = np.abs(k - 2) <= 0.30
    angular = np.abs(radius - 2) <= 0.30

    def error(trace, reference):
        return np.sqrt(np.sum((trace - reference) ** 2) / np.sum(reference**2))

    for i, name in enumerate(("oracle", "cslwm", "baseline")):
        row = m[name]
        fields(
            row,
            "rollout_ms norm_drift ring_relative_error angular_relative_error density_relative_error",
        )
        close(row["rollout_ms"], median[i])
        close(row["norm_drift"], drift[i].max(), atol=1e-18)
        power = np.abs(slab.dv * np.fft.fft2(density[i])) ** 2 / number[i, :, None, None]
        power[:, 0, 0] = 0
        means = np.stack([np.bincount(bins, s.ravel()) for s in power]) / np.maximum(1, count)
        close(radial[i], means)
        if i == 0:
            reference = power[:, angular]
        close(row["angular_relative_error"], error(power[:, angular], reference))
        close(row["ring_relative_error"], error(means[:, ring], radial[0][:, ring]))
        close(row["density_relative_error"], error(density[i], density[0]))
    metrics = "ring_relative_error angular_relative_error density_relative_error"
    fields(m["frozen"], metrics)
    fields(macro, "rollout_ms norm_drift " + metrics)
    coarse = slab.rollout(torch.from_numpy(held), m["steps"], m["dt_fs"] * factor)
    coarse_rho = coarse.abs().square().numpy()
    coarse_n = coarse_rho.sum(axis=(-2, -1)) * slab.dv
    close(macro["norm_drift"], np.abs(coarse_n / coarse_n[0] - 1).max(), atol=1e-14)
    s = np.abs(slab.dv * np.fft.fft2(coarse_rho)) ** 2 / coarse_n[:, None, None]
    shell = np.stack([np.bincount(bins, f.ravel()) for f in s]) / np.maximum(1, count)
    for key, estimate, truth in (
        ("ring_relative_error", shell[:, ring], radial[0][:, ring]),
        ("angular_relative_error", s[:, angular], reference),
        ("density_relative_error", coarse_rho, density[0]),
    ):
        close(macro[key], error(estimate, truth))
        close(m["frozen"][key], error(truth[:1], truth))
    for key in ("ring_relative_error", "angular_relative_error", "density_relative_error"):
        require(0 <= m["cslwm"][key] < m["baseline"][key], f"Surrogate fidelity: {key}")


def verify(directory=HERE):
    """Return the benchmark report and arrays only after all checks succeed."""
    report, arrays = load_pair(directory, "superglass_quench")
    seen = {"report_sha256"}

    def read(key, *shape, dtype=np.float64):
        values = arrays[key]
        require(values.shape == shape and values.dtype == dtype, f"Invalid shape or dtype: {key}")
        require(np.isfinite(values).all(), f"Non-finite snapshot: {key}")
        seen.add(key)
        return values

    fields(report, "caveat diagnostics units model protocols sweep lifetime cslwm sha256")
    for key in ("caveat", "diagnostics", "units"):
        require(isinstance(report[key], str) and report[key].strip(), f"Missing {key}")
    scope = report["caveat"].lower()
    require(all(k in scope for k in ("2d", "mean-field", "3d", "pimc", "hcp")), "Scope of study")
    grid = report["model"]
    fields(grid, "shape dx slab_thickness c4 c6 rho0 rho_target twist_rad seed")
    require(grid["shape"] == list(arrays["psi"].shape[1:]), "Oracle and snapshot grids differ")
    require(len(grid["shape"]) == len(grid["dx"]) == 2, "Expected a 2D slab")
    require(grid["rho0"] == RHO0 < grid["rho_target"], "SVP and target density")
    require(type(grid["seed"]) is int and 0 < grid["twist_rad"] < math.pi, "Twist or seed")
    fields(report["protocols"], "quench lifetime")
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        slab = SupersolidOTGPE(
            **{k: grid[k] for k in ("shape", "dx", "slab_thickness", "c4", "c6")}
        )
        require(slab.roton_gap(grid["rho_target"])[2], "Target below roton instability")
        glass = check_sweep(report, slab, read)
        check_lifetime(report, slab, glass, read)
        check_cslwm(report["cslwm"], slab, glass, read)
    finally:
        torch.set_num_threads(old_threads)
    require(seen == arrays.keys(), f"Unexpected snapshots: {arrays.keys() - seen}")
    return report, arrays


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    summary, snapshots = verify(parser.parse_args().output_dir)
    print(f"Verified all diagnostics and {len(snapshots)} arrays. SHA-256 {summary['sha256']}")
