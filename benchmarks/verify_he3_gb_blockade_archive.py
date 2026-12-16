"""Check the mutually hashed He-3 archive and recompute observables from snapshots."""

import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _superfluid_archive import load_pair  # noqa: E402

LATTICE_A = 2 * math.pi / math.sqrt(3)
sys.path[:0] = [
    str(HERE.parent / p) for p in ("src", "upstream/PxD-World/src", "upstream/PxD-TransJEPA/src")
]

from pxd_md_world.superfluid import (  # noqa: E402
    HE3_MASS_AMU,
    RHO0,
    CoupledSupersolidHe3Oracle,
    SupersolidOTGPE,
)
from pxd_md_world.superfluid.he3_gb_blockade import _phase_response  # noqa: E402
from pxd_md_world.units import EV_PER_AMU_A2_TO_A_PER_FS2 as ACCEL  # noqa: E402
from pxd_md_world.units import KB_EV_PER_K as KB  # noqa: E402


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, atol=1e-11):
    require(np.shape(actual) == np.shape(expected), "Mismatched diagnostic shape")
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=atol, equal_nan=False)


def rms(values, axis=None):
    return np.sqrt(np.mean(np.abs(values) ** 2, axis=axis))


def distance(y, ly):
    """Distance to either mirror plane, including periodic images."""
    return np.abs(y % (ly / 2) - ly / 4)


def bragg_peak(rho):
    modes = np.abs(np.fft.fft2(rho)).reshape(*rho.shape[:-2], -1)
    return (modes[..., 1:].max(axis=-1) / modes[..., 0]) ** 2


def check_crystal(report, slab, clean):
    ref = slab.thermodynamic_state(clean)
    close(report["mean_density"], ref["mean_density"])
    close(report["he4_number"], ref["particle_number"])
    close(report["pressure_bar"], ref["pressure_bar"], atol=1e-4)
    require(ref["mean_density"] > RHO0 and ref["pressure_bar"] > 0, "Low-pressure reference")
    require(report["relax_steps"] > 0 and 0 < report["tilt_deg"] < 30, "Bicrystal preparation")
    # Resolve the reflected (-2 sin θ, 2 cos θ) reciprocal vectors on
    # the two half-cells to distinguish the bicrystal from a single grain.
    theta = math.radians(report["tilt_deg"])
    lx, ly = slab.box.tolist()
    i = round(lx * math.sin(theta) / math.pi)
    j = round(ly * math.cos(theta) / (2 * math.pi))
    rho = np.abs(clean.numpy()) ** 2
    left, right = np.split(np.roll(rho, slab.shape[1] // 4, axis=1), 2, axis=1)
    for sign, domain in ((1, left), (-1, right)):
        peak = np.abs(np.fft.fft2(domain - domain.mean())) ** 2
        require(peak[i, sign * j] > 0.3 * peak.max(), "Missing tilted grain")
        require(peak[i, sign * j] > peak[i, -sign * j], "Wrong grain orientation")
    return ref


def check_binding(report, coupled, read):
    o = coupled.oracle
    b = report["binding"]
    half_width = b["core_half_width"]
    close(half_width, report["blockade"]["core_half_width"])
    lx, ly = o.box.tolist()
    n = b["y_samples"]
    radius = b["radius_a"]
    require(n > 3 and b["relax_steps"] > 0 and b["dt_fs"] > 0, "Binding protocol")
    require(0 <= b["x_a"] < lx and b["reference"], "Insertion reference")
    require(0 < radius < min(lx, ly) / 2, "Invalid relaxation radius")
    y = read("binding_y_a", n)
    energy = read("binding_energy_k", n)
    gaps = np.diff(y, append=y[0] + ly)
    require(0 <= y[0] < y[-1] < ly and 0 < gaps.min() <= gaps.max() <= 2 * ly / n, "Scan")
    interior = distance(y, ly) >= LATTICE_A
    i, j = [np.abs(y - b[key]).argmin() for key in ("y_gb_a", "y_bulk_a")]
    close(b["y_gb_a"], y[i])
    close(b["y_bulk_a"], y[j])
    require(distance(y[i], ly) <= half_width and interior[j], "GB or bulk reference location")
    close(b["y_min_a"], y[energy.argmin()])
    close(energy[i], energy[distance(y, ly) <= half_width].min(), atol=1e-8)
    close(energy[j], energy[interior].min(), atol=1e-8)
    clean = torch.from_numpy(read("binding_clean_psi", *o.shape, dtype=np.complex128))
    fields = read("binding_psi", n, *o.shape, dtype=np.complex128)
    ref = check_crystal(report, o, clean)
    number = (np.abs(fields) ** 2).sum(axis=(-2, -1)) * o.dv
    close(number, np.full(n, ref["particle_number"]))
    mass = o.k.new_tensor([HE3_MASS_AMU])
    xgrid, ygrid = [np.arange(n) * d for n, d in zip(o.shape, o.dx)]
    screened = read("binding_screened_positions", 3, 2)
    states = read("binding_screened_psi", 3, *o.shape, dtype=np.complex128)
    close((np.abs(states) ** 2).sum(axis=(-2, -1)) * o.dv, number[:3])
    rho = np.abs(clean.numpy()) ** 2
    frozen = np.fft.ifft2(np.fft.fft2(rho) * coupled.core.numpy()).real
    d = distance(ygrid, ly)
    core, bulk = d <= half_width, d >= LATTICE_A
    for xy, rows in zip(screened, (core, ~(core | bulk), bulk)):
        ix, iy = np.rint(xy / o.dx).astype(int)
        close(xy, [xgrid[ix], ygrid[iy]])
        require(rows[iy], "Screened control in wrong region")
        close(frozen[ix, iy], frozen[:, rows].min(), atol=1e-15)
    coords = np.column_stack((np.full(n, b["x_a"]), y))
    values = np.concatenate((energy, b["screened_energy_k"]))
    require(values.shape == (n + 3,), "Missing screened energy")
    for (xi, yi), psi, value in zip(
        np.vstack((coords, screened)), torch.from_numpy(np.vstack((fields, states))), values
    ):
        r = o.k.new_tensor([[xi, yi]])
        loaded = coupled.energy(psi, r, torch.zeros_like(r), mass)
        close(value, float((loaded - ref["energy_ev"]) / KB))
        dx = (xgrid - xi + lx / 2) % lx - lx / 2
        dy = (ygrid - yi + ly / 2) % ly - ly / 2
        fixed = np.hypot(dx[:, None], dy) > radius + 1e-10
        close(psi.numpy()[fixed], clean.numpy()[fixed])
        insertion = (clean.abs().square() * coupled.impurity_potential(r)).sum() * o.dv
        require(value <= float(insertion / KB) + 1e-9, "Relaxation increased the energy")
    close(b["delta_bind_k"], energy[i] - energy[j])
    require(-3 <= b["delta_bind_k"] <= -0.3, "Missing kelvin-scale binding")


def check_blockade(b, slab, read, name="blockade"):
    nx, ny = slab.shape
    box = slab.box.numpy()
    counts = b["counts"]
    expected = [0, 2, 4, 6, 8, 12] if name == "blockade" else [0, 12]
    require(counts == expected, "Coverage sweep")
    require(b["relax_steps"] > 0 and b["dt_fs"] > 0 and b["twist"] == 0.05, "Twist protocol")
    require(b["response"], "Missing definition of blockade")
    n = len(counts)
    current = read(f"{name}_current_x", n, nx, ny)
    profile = read(f"{name}_current_profile", n, ny)
    psi = read(f"{name}_twisted_fields", n, 2, nx, ny, dtype=np.complex128)
    coords = read(f"{name}_twisted_positions", 2, sum(counts), 2)
    require(np.all((coords >= 0) & (coords < box)), "Unwrapped coordinates")
    mean = (np.abs(psi) ** 2).mean(axis=(-1, -2), keepdims=True)
    close(mean, np.full_like(mean, mean[0, 0, 0, 0]))
    q = np.array([-1, 1])[None, :, None, None] * b["twist"] / box[0]
    momentum = np.fft.ifft2((slab.k[..., 0].numpy() + q) * np.fft.fft2(psi))
    close(current, ((psi.conj() * momentum).real / (q * mean)).mean(axis=1))
    close(profile, current.mean(axis=1))
    require(0 < b["core_half_width"] < LATTICE_A, "Invalid GB half-width")
    d = distance(np.arange(ny) * slab.dx[1], box[1])
    core, bulk = d <= b["core_half_width"], d >= LATTICE_A
    require(core.any() and bulk.any(), "Unresolved GB or bulk")
    j_gb, j_bulk = profile[:, core].mean(axis=1), profile[:, bulk].mean(axis=1)
    require(j_bulk.min() > 0 and j_gb[0] > j_bulk[0], "No clean GB enhancement")
    close(b["j_gb"], j_gb)
    close(b["j_bulk"], j_bulk)
    close(b["current_ratio"], j_gb / j_bulk)
    fs = np.asarray(b["f_s_parallel"])
    close(fs, profile.mean(axis=1))
    require(0 < b["f_s_bulk"] < fs[0] < 1 and fs.min() > 0, "Superfluid fractions")
    excess = fs - b["f_s_bulk"]
    blockade = 1 - excess / excess[0]
    close(b["blockade_fraction"], blockade)
    if name == "blockade":
        for curve in (fs, j_gb, j_gb / j_bulk):
            require(np.all(np.diff(curve) < 0), "Non-monotone blockade")
        require(blockade[-1] > 0.5, "Less than half of the excess was suppressed")
    r = read(f"{name}_positions", counts[-1], 2)
    close(r, coords[1, -counts[-1] :])
    require(np.all((r >= 0) & (r < box)), "Unwrapped positions")
    dr = r[:, None] - r
    sep = np.linalg.norm(dr - box * np.round(dr / box), axis=-1)
    require(np.min(sep[np.triu_indices(len(r), k=1)]) > 0.1, "Overlapping impurities")
    require(np.all(distance(r[:, 1], box[1]) < LATTICE_A), "Impurities missing from GB")
    return core


def check_stationarity(report, coupled, core, read):
    slab = coupled.oracle
    b, fixed = report["blockade"], report["fixed"]
    twist = b["twist"]
    shape = slab.shape
    count = b["counts"][-1]

    def residual(field, sites, angle):
        rho = np.abs(field) ** 2
        delta = rho - slab.rho0
        x = delta / slab.slab_thickness
        mu = np.fft.ifft2(slab.kernel.numpy() * np.fft.fft2(delta)).real
        mu += slab.c4 * x**3 + slab.c6 * x**5
        mu += coupled.impurity_potential(torch.from_numpy(sites)).numpy()
        kinetic = slab._dispersion((angle, 0.0)).numpy()
        hp = np.fft.ifft2(kinetic * np.fft.fft2(field)) + mu * field
        multiplier = (field.conj() * hp).real.sum() / rho.sum()
        return rms(hp - multiplier * field) / rms(field)

    for name in ("longer", "blockade"):
        runs = report[name]["counts"]
        sites = read(f"{name}_twisted_positions", 2, sum(runs), 2)[:, -count:]
        fields = read(f"{name}_twisted_fields", len(runs), 2, *shape, dtype=np.complex128)[-1]
        values = [residual(f, p, a) for f, p, a in zip(fields, sites, (-twist, twist))]
        close(report[name]["loaded_residual_ev"], values, atol=1e-16)

    prepared = np.abs(fields[1]) ** 2
    coords = read("blockade_positions", count, 2)
    states = read("fixed_fields", 3, *shape, dtype=np.complex128)
    current = read("fixed_current_x", *shape)
    require(fixed["protocol"] and fixed["steps_per_pass"] > 0, "Frozen-site protocol")
    values = [residual(f, coords, a) for f, a in zip(states, (0.0, -twist, twist))]
    close(fixed["residual_ev"], values, atol=1e-16)
    require(max(values) <= fixed["tolerance_ev"] == 1e-11, "Unconverged frozen-site solution")
    rho = np.abs(states) ** 2
    close(rho.mean(axis=(-2, -1)), np.full(3, prepared.mean()))
    close(fixed["relative_density_change"], rms(rho[0] - prepared) / rms(prepared))
    force = coupled.forces(torch.from_numpy(states[0]), torch.from_numpy(coords))
    close(fixed["force_max_ev_a"], float(force.norm(dim=1).max()))
    q = np.array([-1, 1])[:, None, None] * twist / float(slab.box[0])
    px = np.fft.ifft2((slab.k[..., 0].numpy() + q) * np.fft.fft2(states[1:]))
    close(current, ((states[1:].conj() * px).real / (q * rho[0].mean())).mean(axis=0))
    d = distance(np.arange(shape[1]) * slab.dx[1], float(slab.box[1]))
    close(fixed["j_gb"], current[:, core].mean())
    close(fixed["j_bulk"], current[:, d >= LATTICE_A].mean())
    close(fixed["f_s_parallel"], current.mean())


def check_capture(c, coupled, core, read):
    o = coupled.oracle
    steps, dt, stride = c["steps"], c["dt_fs"], c["stride"]
    require(steps > 0 and dt > 0 and 0 < stride <= steps and c["twist"] > 0, "Capture protocol")
    require(c["relax_steps"] > 0 and c["offset_a"] > 0, "Capture initialization")
    times = np.append(np.arange(0, steps, stride), steps) * dt
    n = len(times)
    close(read("capture_time_fs", n), times)
    r = read("capture_positions", n, 2, 2)
    p = read("capture_momenta", n, 2, 2)
    psi = read("capture_psi", n, *o.shape, dtype=np.complex128)
    minus = read("capture_psi_minus", n, *o.shape, dtype=np.complex128)
    current = read("capture_j_gb", n)
    close(p[0], np.zeros_like(p[0]))
    q = c["twist"] / float(o.box[0])

    def flux(state, shift):
        px = np.fft.ifft2((o.k[..., 0].numpy() + shift) * np.fft.fft2(state))
        return (state.conj() * px).real[:, :, core].mean(axis=(1, 2))

    rigid = q * (np.abs(psi[0]) ** 2).mean()
    close(current, (flux(psi, q) - flux(minus, -q)) / (2 * rigid))
    d = distance(r[..., 1], float(o.box[1]))
    close(d[0], np.full(2, c["offset_a"]))
    require(np.all(d[0] > c["core_half_width"]), "Released inside the grain boundary")
    require(np.all(d.min(axis=0) <= c["core_half_width"]), "Missing entry into the GB")
    require(current[n // 2 :].mean() < current[0], "No dynamical current suppression")
    masses = o.k.new_full((2,), HE3_MASS_AMU)
    energy = np.array(
        [
            float(coupled.energy(w, x, p_i, masses, phase_twist=(c["twist"], 0.0)))
            for w, x, p_i in zip(torch.from_numpy(psi), torch.from_numpy(r), torch.from_numpy(p))
        ]
    )
    number = (np.abs(psi) ** 2).sum(axis=(-2, -1)) * o.dv
    for key, trace, limit in (("energy", energy, 1e-5), ("norm", number, 1e-11)):
        drift = read(f"capture_{key}_drift", n)
        close(drift, trace / trace[0] - 1, atol=5e-15)
        maximum = np.abs(drift).max()
        close(c[f"max_{key}_drift"], maximum, atol=1e-18)
        require(drift[0] == 0 and maximum < limit, f"Capture {key} conservation")


def check_thermal(t, slab, core, read):
    require(t["temperatures_k"] == [0.05, 0.25, 0.60, 1.20], "Thermal sweep")
    n, samples, count = len(t["temperatures_k"]), t["sample_count"], t["count"]
    half_width, ly = t["occupancy_half_width"], float(slab.box[1])
    require(
        0 < samples <= t["steps"] // 2 and count > 0 and 0 < half_width < ly / 4,
        "Occupancy protocol",
    )
    require(type(t["seed"]) is int and t["substeps"] >= 1 and t["dt_fs"] > 0, "Bath schedule")
    require(t["gamma0"] > 0 and t["drag_per_fs"] > 0 and t["relax_steps"] > 0, "Bath coupling")
    positions = read("thermal_positions", n, samples, count, 2)
    require(np.all((0 <= positions) & (positions < slab.box.numpy())), "Thermal coordinates")
    d = distance(positions[..., 1], ly)
    occupancy = (d <= half_width).mean(axis=(1, 2))
    rho = read("thermal_density_samples", n, samples, *slab.shape)
    close(t["mean_density"], rho.mean(axis=(1, 2, 3)) / slab.slab_thickness)
    require(rho.min() > 0 and t["phase_steps"] > 0 and t["twist"] > 0, "Thermal response")
    profile = read("thermal_current_profile", n, slab.shape[1])
    for frames, response in zip(torch.from_numpy(rho), profile):
        currents = [_phase_response(slab, r, t["twist"], t["phase_steps"]) for r in frames]
        close(response, torch.stack(currents).mean((0, 1)).numpy())
    current = profile[:, core].mean(axis=1)
    peaks = read("thermal_bragg_samples", n, samples)
    close(peaks, bragg_peak(rho))
    require(0 < peaks.min() <= peaks.max() <= 1, "Invalid Bragg amplitudes")
    bragg = peaks.mean(axis=1)
    close(t["occupancy"], occupancy)
    close(t["j_gb"], current)
    close(t["f_s_parallel"], profile.mean(axis=1))
    close(t["bragg_peak"], bragg)
    require(occupancy[0] > 0.5 and occupancy[-1] < occupancy[0], "Missing thermal escape")
    require(np.any(d[-1] >= LATTICE_A), "No impurity reached the grain interior")
    require(current[1:-1].max() > current[0], "Missing GB recovery")
    require(bragg[-1] < bragg[0], "Missing hot-bath degradation")


def check_surrogate(m, shape, read):
    for key in ("steps", "repeats", "epochs", "training_steps", "training_trajectories"):
        require(type(m[key]) is int and m[key] > 0, f"Training or rollout protocol: {key}")
    require(type(m["seed"]) is int and m["dt_fs"] > 0 and m["macro_factor"] >= 1, "Protocol")
    require(m["evaluation_seed"] != m["seed"], "Training RNG reused for evaluation")
    require(
        (m["device"], m["field_dtype"], m["particle_dtype"])
        == ("cpu", "torch.complex128", "torch.float64"),
        "Device or precision mismatch",
    )
    require(m["scale"] in (2, 4) and all(n % m["scale"] == 0 for n in shape), "Subbands")
    n, dt = m["steps"] + 1, m["dt_fs"] * m["macro_factor"]
    close(read("surrogate_time_fs", n), np.arange(n) * dt)
    methods = ("oracle", "cslwm", "baseline", "macro_oracle")
    k = len(methods)
    positions = read("surrogate_positions", k, n, 2, 2)
    momenta = read("surrogate_momenta", k, n, 2, 2)
    fields = read("surrogate_fields", k, n, *shape, dtype=np.complex128)
    for key, state in zip(("positions", "momenta", "fields"), (positions, momenta, fields)):
        for predicted in state[1:]:
            close(predicted[0], state[0, 0])
        train = read(
            f"surrogate_training_{key}",
            m["training_trajectories"],
            *state.shape[2:],
            dtype=state.dtype,
        )
        starts = np.concatenate((train, state[:1, 0]))
        for i in range(1, len(starts)):
            require(np.all(abs(starts[:i] - starts[i]).max(axis=(1, 2)) > 1e-9), "Repeated start")

    # Momentum increments measure mean force on the same physical time
    # interval, irrespective of each solver's internal substep count.
    force = np.diff(momenta, axis=1) / (dt * ACCEL)
    require(rms(force[0]) > 0 and np.ptp(positions[0, :, 0, 1]) > 0, "Static reference")
    position_error = rms(positions - positions[0], axis=(-2, -1))
    force_error = rms(force - force[0], axis=(-2, -1))
    close(read("surrogate_position_rmse_a", k, n), position_error)
    close(read("surrogate_force_rmse_ev_a", k, n - 1), force_error, atol=1e-15)
    rho = np.abs(fields) ** 2
    number = rho.sum(axis=(-2, -1))
    bragg = bragg_peak(rho)
    close(read("surrogate_bragg", k, n), bragg)
    drift = read("surrogate_norm_drift", k, n)
    close(drift, np.abs(number / number[:, :1] - 1), atol=5e-15)
    for i, name in enumerate(methods):
        row = m[name]
        timings = row["timings_ms"]
        require(len(timings) == m["repeats"] and min(timings) > 0, f"Invalid {name} timing")
        close(row["rollout_ms"], np.median(timings))
        close(row["norm_drift"], drift[i].max(), atol=1e-18)
        close(row["bragg_mae"], np.abs(bragg[i] - bragg[0]).mean())
        close(row["field_relative_rmse"], rms(fields[i] - fields[0]) / rms(fields[0]))
        close(row["position_rmse_a"], rms(position_error[i]))
        close(row["force_rmse_ev_a"], rms(force_error[i]), atol=1e-15)
        close(row["force_relative_rmse"], rms(force_error[i]) / rms(force[0]))
    require(0 <= m["equivariance_error"] < 1e-12, "Broken U(1) symmetry")
    require(0 <= m["latent_norm_drift"] < 1e-11 and drift[:2].max() < 1e-11, "Norm loss")
    close(m["latent_norm_drift"], drift[1].max(), atol=5e-15)
    for key in ("position_rmse_a", "force_relative_rmse", "field_relative_rmse", "bragg_mae"):
        require(0 <= m["cslwm"][key] < m["baseline"][key], f"Surrogate fidelity: {key}")
    require(m["cslwm"]["force_relative_rmse"] < 1, "No improvement on zero force")
    require(rms(position_error[1]) < rms(positions[0] - positions[0, 0]), "No trajectory tracking")
    close(m["speedup"], m["oracle"]["rollout_ms"] / m["cslwm"]["rollout_ms"])
    require(m["speedup"] > 1, "No CPU acceleration")


def verify(directory=HERE):
    """Return the validated report and snapshots, suitable for plotting."""
    report, arrays = load_pair(directory, "he3_gb_blockade")
    checked = {"report_sha256"}

    def read(key, *shape, dtype=np.float64):
        data = arrays[key]
        require(data.shape == shape and data.dtype == dtype, f"Wrong shape or dtype for {key}")
        require(np.isfinite(data).all(), f"Non-finite values in {key}")
        checked.add(key)
        return data

    require(report["schema"] == 2 and report["threads"] == 1, "Schema or CPU thread count")
    scope = report["scope"].lower()
    require(
        all(k in scope for k in ("mean-field", "classical", "pimc", "hcp", "fermi")),
        "Missing mean-field caveat",
    )
    require(report["units"] and report["torch_version"], "Missing units or software metadata")
    require(report["he3_mass_amu"] == HE3_MASS_AMU == 3.016029, "Isotope mass")
    for experiment in ("capture", "thermal", "surrogate"):
        require(report[experiment]["protocol"], f"Missing protocol for {experiment}")
    for experiment in ("capture", "thermal"):
        for parameter in ("twist", "core_half_width"):
            close(report[experiment][parameter], report["blockade"][parameter])
    grid = report["model"]
    require(grid["slab_thickness"] > 0 and grid["c4"] > 0 and grid["c6"] >= 0, "Slab parameters")
    slab = SupersolidOTGPE(**report["model"])
    for parameter in ("impurity_strength", "impurity_width", "pair_depth", "pair_distance"):
        require(report["coupling"][parameter] > 0, f"Invalid {parameter}")
    coupled = CoupledSupersolidHe3Oracle(slab, **report["coupling"])
    check_binding(report, coupled, read)
    core = check_blockade(report["blockade"], slab, read)
    for key in ("twist", "core_half_width", "dt_fs", "f_s_bulk"):
        close(report["longer"][key], report["blockade"][key])
    close(report["longer"]["relax_steps"], 2 * report["blockade"]["relax_steps"])
    check_blockade(report["longer"], slab, read, "longer")
    check_stationarity(report, coupled, core, read)
    check_capture(report["capture"], coupled, core, read)
    check_thermal(report["thermal"], slab, core, read)
    check_surrogate(report["surrogate"], slab.shape, read)
    require(checked == arrays.keys(), f"Unexpected arrays {arrays.keys() - checked}")
    return report, arrays


if __name__ == "__main__":
    torch.set_num_threads(1)
    summary, snapshots = verify()
    print(f"Verified all diagnostics and {len(snapshots)} arrays. SHA-256 {summary['sha256']}")
