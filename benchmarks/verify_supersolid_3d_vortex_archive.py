"""Check both SHA-256 bindings and reconstruct diagnostics from the vortex fields."""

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
    RHO0,
    SupersolidOTGPE,
    SupersolidOTGPE3D,
    benchmark_3d_supersolid_cslwm,
    imprint_3d_orthogonal_vortices,
    plaquette_winding,
    plaquette_winding_3d,
)
from pxd_md_world.superfluid.supersolid_3d_vortex import _filament_stats  # noqa: E402


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, atol=1e-11):
    require(np.shape(actual) == np.shape(expected), "Wrong diagnostic shape")
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=1e-8, equal_nan=False)


def bragg(density):
    modes = np.fft.fftn(density, axes=(-3, -2, -1))
    power = np.abs(modes.reshape(*density.shape[:-3], -1)) ** 2
    return power[..., 1:].max(axis=-1) / power[..., 0]


def cube(record):
    require(record["shape"] == [24] * 3, "Unexpected 3D grid")
    close(record["dx"], [math.pi * math.sqrt(2) / 8] * 3)
    close(record["rho_ss"], 1.83 * RHO0)
    return SupersolidOTGPE3D(record["shape"], record["dx"][0], c4=record["c4"], c6=record["c6"])


def check_reconnection(m, read):
    o = cube(m)
    require(m["rows"] == ["fluid", "supersolid"] and m["rho_sf"] == RHO0, "Unmatched controls")
    opt = m["settings"]
    steps, stride = opt["steps"], opt["stride"]
    times = np.append(np.arange(0, steps, stride), steps) * opt["dt_fs"]
    n = len(times)
    close(read("time_fs", n), times)
    fields = read("fields", 2, n, *o.shape)
    background = read("background", 2, *o.shape)
    close(background[0], np.ones(o.shape))
    require(background.min() >= 0, "Negative density")
    close(background.mean(axis=(1, 2, 3)), np.ones(2))

    # A BCC {110} star has twelve first-shell spots, with two nonzero indices each.
    power = np.abs(np.fft.fftn(background[1] - 1)) ** 2 / math.prod(o.shape) ** 2
    spots = np.argwhere(np.fft.fftshift(power) > 0.5 * power.max()) - np.array(o.shape) // 2
    close(np.sort(np.abs(spots), axis=1), np.tile([0, 3, 3], (12, 1)))
    fs = read("f_s_axes", 3)
    ground = torch.from_numpy(np.sqrt(background[1] * m["rho_ss"])).to(torch.complex128)
    close(fs, o.superfluid_fraction(ground)["f_s_axes"], atol=1e-7)
    close(m["f_s"], fs.mean())
    require(((fs > 0.1) & (fs < 0.85)).all(), "Missing partial superfluidity")
    # A trial phase varying only along the twist axis gives the Leggett
    # upper bound from the transverse plane averages of the density.
    for i, stiffness in enumerate(fs):
        profile = background[1].mean(axis=((i + 1) % 3, (i + 2) % 3))
        bound = 1 / (profile.mean() * np.mean(1 / profile))
        require(stiffness <= bound + 1e-6, "Directional Leggett bound exceeded")
    rho = np.abs(fields) ** 2
    number = rho.sum(axis=(-3, -2, -1))
    close(number[:, 0] / math.prod(o.shape), [m["rho_sf"], m["rho_ss"]])
    peaks = read("bragg", 2, n)
    close(peaks, bragg(rho))
    close(m["initial_bragg"], peaks[:, 0])
    close(m["final_bragg"], peaks[:, -1])
    require(peaks[1, 0] > peaks[1, -1] > peaks[0].max(), "Missing Bragg order or distortion")
    cells = rho.reshape(2, n, 3, 8, 3, 8, 3, 8).transpose(0, 1, 2, 4, 6, 3, 5, 7)
    local = read("local_bragg", 2, n, 3, 3, 3)
    close(local, bragg(cells))
    close(m["ss_final_cell_peak_std"], local[1, -1].std())
    require(local[1, -1].std() > 0.001, "No local peak distortion")

    # Check every face and recover components, periods and sub-grid core environments.
    keys = ("components", "threading", "junctions", "length", "separation", "core_density_ratio")
    traces = {key: read(key, 2, n) for key in keys}
    energy = np.empty((2, n))
    for i, phase in enumerate(("sf", "ss")):
        reference = torch.from_numpy(background[i])
        base = (reference * m["rho_" + phase]).sqrt().to(torch.complex128)
        initial = imprint_3d_orthogonal_vortices(
            o,
            base,
            offset_frac=opt["offset_frac"],
            core_radius=opt["core_radius"],
            relax_steps=opt["relax_steps"],
        )
        close(fields[i, 0], initial.numpy(), atol=2e-7)
        for j, field in enumerate(torch.from_numpy(fields[i])):
            energy[i, j] = float(o.energy(field))
            flux = plaquette_winding_3d(field)
            for axis, w in enumerate(flux):
                plane = ((axis + 1) % 3, (axis + 2) % 3)
                require(w.abs().max() <= 1 and not w.sum(plane).any(), "Non-neutral slice")
            require(not sum(w.roll(-1, i) - w for i, w in enumerate(flux)).any(), "Open line")
            stats = _filament_stats(field, reference, o.dx)
            for key in keys:
                close(traces[key][i, j], stats[key])
    for key, value, bound in [("norm_drift", number, 1e-11), ("energy_drift", energy, 1e-5)]:
        trace = read(key, 2, n)
        close(trace, np.abs(value / value[:, :1] - 1), atol=2e-14)
        close(m["max_" + key], trace.max(axis=1), atol=1e-18)
        require(trace.min() == 0 and trace.max() < bound, key)

    components, periods = traces["components"], traces["threading"]
    close(components[:, 0], [4, 4])
    close(periods[:, 0], [4, 4])
    close(m["final_components"], components[:, -1])
    loops = (components > 0) & (periods == 0) & (traces["junctions"] == 0)
    require(loops[:, -1].all(), "No resolved final loops")
    sf, ss = loops.argmax(axis=1)
    close(m["first_loop_fs"], times[[sf, ss]])
    require(0 < sf < ss and (periods[1, : sf + 1] == 4).all(), "Missing reconnection delay")
    core = traces["core_density_ratio"]
    close(core[0], np.ones(n))
    close(m["ss_core_ratio_until_sf_event"], core[1, : sf + 1].mean())
    require(core[1, : sf + 1].max() < 0.5, "Unexpected background density at crossings")


def check_mesh(m, read, ref):
    require(m["shape"] == [36] * 3, "Unexpected mesh control")
    close(np.multiply(m["shape"], m["dx"]), np.multiply(ref["shape"], ref["dx"]))
    opt = m["settings"]
    close(opt["offset_frac"], round(24 * ref["settings"]["offset_frac"]) / 24)
    require(opt == {**ref["settings"], "offset_frac": 1 / 6}, "Unmatched mesh control")
    times = np.append(np.arange(0, opt["steps"], opt["stride"]), opt["steps"]) * opt["dt_fs"]
    n = len(times)
    components = read("components", 2, n)
    threading = read("threading", 2, n)
    junctions = read("junctions", 2, n)
    close(components[:, 0], [4, 4])
    close(threading[:, 0], [4, 4])
    require(
        np.all((components >= threading) & (threading >= 0) & (junctions >= 0)),
        "Invalid mesh-control graph",
    )
    loops = (components > 0) & (threading == 0) & (junctions == 0)
    require(loops.any(axis=1).all(), "Missing loop event in mesh control")
    close(m["first_loop_fs"], times[loops.argmax(axis=1)])
    close(m["f_s"], read("f_s_axes", 3).mean())
    for key, bound in (("norm_drift", 1e-11), ("energy_drift", 1e-5)):
        drift = read(key, 2, n)
        require(drift.min() == 0 and drift.max() < bound, "Invalid mesh-control " + key)


def check_melting(m, read):
    o = SupersolidOTGPE(
        m["shape"], m["dx"], c4=m["c4"], c6=m["c6"], slab_thickness=m["slab_thickness"]
    )
    require(
        m["seed"] == 0 and min(m["dt_fs"], m["core_radius"], m["relax_steps"]) > 0, "Preparation"
    )
    counts = 2 * read("pair_counts", 6)
    n = len(counts)
    close(counts, [0, 2, 4, 8, 12, 16])
    close(m["vortex_counts"], counts)
    fields = torch.from_numpy(read("fields", n, *o.shape))
    winding = read("winding", n, *o.shape)
    close(winding, plaquette_winding(fields, (1, 2)).numpy())
    for sign in (-1, 1):
        close((winding == sign).sum(axis=(1, 2)), counts // 2)
    number = m["rho_ss"] * o.volume
    close(fields.abs().square().sum((1, 2)).numpy() * o.dv, np.full(n, number))
    obs = [o.crystalline_observables(f) for f in fields]
    close(read("structure", n, *o.shape), np.stack([d["S_k"].numpy() / number for d in obs]))
    rho = fields.abs().square().numpy()
    modes = np.fft.fft2(rho)
    modes[:, 0, 0] = 0
    close(read("structure", n, *o.shape), np.abs(modes * o.dv / number) ** 2)
    close(m["lattice_a"], 4 * math.pi / (math.sqrt(3) * obs[0]["k_peak"]))
    energies = np.array([float(o.energy(f)) for f in fields])
    kinetic = o.dv * (o.kinetic * torch.fft.fft2(fields).abs().square()).mean((1, 2)).numpy()
    for name, key, values in [
        ("densities", "vortex_density", counts / float(o.box.prod())),
        ("energy_per_atom_ev", "excess_energy_ev", (energies - energies[0]) / number),
        ("kinetic_per_atom_ev", "excess_kinetic_ev", (kinetic - kinetic[0]) / number),
        ("bragg", "bragg_peak", [row["bragg_peak"] for row in obs]),
        ("h6_order", "h6", [row["h6"] for row in obs]),
        ("density_contrast", "contrast", [row["contrast"] for row in obs]),
    ]:
        close(m[name], values)
        close(read(key, n), values)
    require(energies[-1] > energies[0] and kinetic[-1] > kinetic[0], "No energy cost")
    for key, metric in (("bragg", "bragg"), ("h6", "h6_order")):
        y = np.array(m[metric])
        require(
            (np.diff(y) < 0).all() and 0 < y[-1] < y[0] / 2, "No monotonic suppression of " + key
        )
        first = np.flatnonzero(y < y[0] / 2)[0]
        close(m[key + "_half_count"], counts[first])
        spacing = m["densities"][first] ** -0.5
        require(0.75 < spacing / m["lattice_a"] < 1.25, "Unexpected crossover scale")
    require(m["placement_seeds"] == list(range(8)), "Placement study")
    other = torch.from_numpy(read("other_fields", 7, n, *o.shape))
    close(other.abs().square().sum((2, 3)).numpy() * o.dv, np.full((7, n), number))
    signed = plaquette_winding(other, (2, 3))
    for sign in (-1, 1):
        close((signed == sign).sum((2, 3)).numpy(), np.tile(counts // 2, (7, 1)))
    observations = [obs] + [[o.crystalline_observables(f) for f in row] for row in other]
    monotone = np.ones(8, dtype=bool)
    for key in ("bragg_peak", "h6"):
        values = read("all_" + key, 8, n)
        close(values, [[d[key] for d in row] for row in observations])
        monotone &= (np.diff(values, axis=1) < 0).all(axis=1)
    close(m["both_monotone"], monotone.sum())


def check_cslwm(m, read):
    o = cube(m)
    s = m["settings"]
    require(m["rows"] == ["oracle", "cslwm", "dissipative"], "Model ordering")
    require(s["scale"] == 2 and s["channels"] == 8 and s["macro_factor"] == 4, "Incorrect fold")
    close(m["coarse_shape"], np.array(o.shape) // 2)
    require(
        min(s["training_steps"], s["epochs"], s["training_trajectories"], s["repeats"]) > 0,
        "Training",
    )
    n = s["steps"] + 1
    close(read("time_fs", n), np.arange(n) * s["dt_fs"] * s["macro_factor"])
    fields = read("final_fields", 3, *o.shape)
    initial = read("initial_field", *o.shape)
    training = read("training_initial_fields", s["training_trajectories"], *o.shape)
    require(initial.dtype == fields.dtype == training.dtype == np.complex128, "Field precision")
    require(s["seed"] == 47 and s["evaluation_seed"] == 1047, "Unexpected data split")
    # Distinct moduli exclude copies related only by a global or local phase.
    distances = np.mean((np.abs(training) - np.abs(initial)) ** 2, axis=(1, 2, 3))
    require(distances.min() > 1e-12 * m["rho_ss"], "Held-out amplitude overlaps training")
    close(np.mean(np.abs(initial) ** 2), m["rho_ss"])
    fine = o.rollout(
        torch.from_numpy(initial), (n - 1) * s["macro_factor"], s["dt_fs"], stride=s["macro_factor"]
    )
    close(fields[0], fine[-1].numpy())
    macro = o.rollout(torch.from_numpy(initial), n - 1, s["dt_fs"] * s["macro_factor"])
    macro_errors = (macro - fine).flatten(1).norm(dim=1) / fine.flatten(1).norm(dim=1)
    close(read("macro_oracle_rrmse", n), macro_errors.numpy())
    close(m["macro_oracle_relative_rmse"], float(macro_errors.square().mean().sqrt()))
    macro_times = read("macro_oracle_ms", s["repeats"])
    require(macro_times.min() > 0, "Macro oracle timing")
    close(m["macro_oracle_median_ms"], np.median(macro_times))
    peaks = read("bragg", 3, n)
    drift = read("norm_drift", 3, n)
    errors = read("field_rrmse", 3, n)
    latent = read("latent_norm_drift", n)
    close(peaks[0], bragg(np.abs(fine.numpy()) ** 2))
    close(peaks[:, 0], np.full(3, bragg(np.abs(initial) ** 2)))
    close(peaks[:, -1], bragg(np.abs(fields) ** 2))
    close(
        errors[:, -1],
        np.linalg.norm((fields - fields[0]).reshape(3, -1), axis=1) / np.linalg.norm(fields[0]),
    )
    close(
        drift[:, -1],
        np.abs(np.sum(np.abs(fields) ** 2, axis=(1, 2, 3)) / np.sum(np.abs(initial) ** 2) - 1),
        atol=1e-14,
    )
    close(m["max_norm_drift"], drift.max(axis=1), atol=1e-18)
    close(m["max_latent_norm_drift"], latent.max(), atol=1e-18)
    require(min(drift.min(), latent.min(), errors.min()) >= 0 and peaks.min() > 0, "Invalid traces")
    require(max(drift[:2].max(), latent.max()) < 1e-11, "Number loss")
    for key in ("fold_error", "step_error", "equivariance_error"):
        require(0 <= m[key] < 1e-12, key)
    for key, values in [
        ("bragg_mae", np.abs(peaks - peaks[0]).mean(axis=1)),
        ("relative_rmse", np.sqrt((errors**2).mean(axis=1))),
    ]:
        close(m[key], values)
        require(values[0] == 0 and values[1] < values[2], key)
    elapsed = read("rollout_ms", 3, s["repeats"])
    require(elapsed.min() > 0, "CPU timing")
    times = np.median(elapsed, axis=1)
    close(m["median_ms"], times)
    close(m["speedup"], times[0] / times[1])

    # Refit from the recorded seeds to check the split and intermediate
    # surrogate traces. Timing itself is hardware- and load-dependent.
    replay = benchmark_3d_supersolid_cslwm(
        o,
        m["rho_ss"],
        seed=s["seed"],
        dt_fs=s["dt_fs"],
        macro_factor=s["macro_factor"],
        steps=s["steps"],
        epochs=s["epochs"],
        repeats=1,
    )
    require(replay.settings == {**s, "repeats": 1}, "Training settings")
    close(initial, replay.initial_field)
    close(training, replay.training_initial_fields)
    close(fields, replay.final_fields)
    close(peaks, replay.bragg)
    close(errors, replay.field_rrmse)
    close(drift, replay.norm_drift)
    close(latent, replay.latent_norm_drift)


def verify(directory=HERE):
    """Bind every JSON field and every NPZ byte, then validate the data."""
    report, arrays = load_pair(directory, "supersolid_3d_vortex")
    seen = {"report_sha256"}

    def read(key, *shape):
        values = arrays[key]
        require(values.shape == shape and np.isfinite(values).all(), "Invalid snapshot " + key)
        seen.add(key)
        return values

    require(report["threads"] == 1 and report["schema"] == 2 and report["rho0"] == RHO0, "Metadata")
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        check_mesh(
            report["mesh_control"],
            lambda key, *shape: read("mesh_control_" + key, *shape),
            report["reconnection"],
        )
        for name, check in (
            ("reconnection", check_reconnection),
            ("melting", check_melting),
            ("cslwm", check_cslwm),
        ):
            check(report[name], lambda key, *shape: read(name + "_" + key, *shape))
    finally:
        torch.set_num_threads(old_threads)
    require(seen == arrays.keys(), f"Unexpected snapshots {arrays.keys() - seen}")
    return report, arrays


if __name__ == "__main__":
    summary, snapshots = verify()
    print(f"Verified all diagnostics and {len(snapshots)} arrays. SHA-256 {summary['sha256']}")
    speedup = summary["cslwm"]["speedup"]
    status = "met" if speedup >= 4 else "missed"
    print(f"Archived single-thread speedup {speedup:.3f}x, {status} the 4x performance target.")
