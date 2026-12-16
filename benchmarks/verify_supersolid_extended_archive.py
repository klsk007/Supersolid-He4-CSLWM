"""Check the mutually bound JSON/NPZ pair and independently recompute diagnostics."""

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
    EV_PER_A3_TO_BAR,
    HBAR_EV_FS,
    KINETIC_EV_A2,
    RHO0,
    SupersolidCSLWMTrainer,
    SupersolidOTGPE,
    density_kernel,
    plaquette_winding,
)
from pxd_md_world.units import KB_EV_PER_K as KB  # noqa: E402


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(value, expected, atol=1e-10):
    require(np.shape(value) == np.shape(expected), "Wrong diagnostic shape")
    np.testing.assert_allclose(value, expected, atol=atol, rtol=1e-8, equal_nan=False)


def model(record):
    g = record["model"].copy()
    return SupersolidOTGPE(g.pop("shape"), **g)


def check_maxwell(m):
    slab = model(m)
    c4, c6 = slab.c4, slab.c6
    k0 = float(density_kernel(0.0))
    curve = m["curve"]
    require(curve[0]["delta_p_bar"] < 0 < curve[-1]["delta_p_bar"], "Missing crossing")
    for key in ("mu_ss_k", "rho_ss", "rho_sf"):
        require((np.diff([r[key] for r in curve]) > 0).all(), "Unstable branch")
    for row in [*curve, m]:
        rho = row["rho_sf"]
        require(0 < rho < row["rho_ss"], "Density jump")
        x = rho - RHO0
        mu = k0 * x + c4 * x**3 + c6 * x**5
        omega = (k0 * x * x / 2 + c4 * x**4 / 4 + c6 * x**6 / 6 - mu * rho) * EV_PER_A3_TO_BAR
        close(row["omega_sf_bar"], omega)
        close(row["mu_ss_k"], mu / KB)
        close(row["mu_sf_k"], mu / KB)
        close(row["delta_p_bar"], omega - row["omega_ss_bar"])
    close(m["mu_coex_k"], m["mu_ss_k"])
    close(m["density_jump_ratio"], m["rho_ss"] / m["rho_sf"] - 1)
    close(m["p_coex_bar"], -m["omega_ss_bar"])
    close(m["delta_p_bar"], 0.0, atol=1e-7)
    # Independent ordered endpoint, not just its equality to the liquid in JSON.
    psi = slab.relax_ground_state(m["rho_ss"], seed=12, seed_amplitude=0.2, tol=1e-12)
    slab._check_stationary(psi)
    state = slab.thermodynamic_state(psi)
    require(slab.crystalline_observables(psi)["h6"] > 0.8, "Lost ordered branch")
    close(state["pressure_bar"], m["p_coex_bar"], atol=1e-4)
    close(state["mu_ev"] / KB, m["mu_coex_k"], atol=2e-5)


def check_vortex(v, read):
    slab = model(v)
    check_maxwell(v["coexistence"])
    close(slab.c4, v["coexistence"]["model"]["c4"])
    require(0.20 < v["f_s"] < 0.28, "Supersolid response")
    require(
        v["sf"]["pressure_bar"] < v["coexistence"]["p_coex_bar"] < 14 < v["ss"]["pressure_bar"],
        "Vortex controls must straddle coexistence",
    )
    times = np.append(np.arange(0, v["steps"], v["stride"]), v["steps"]) * v["dt_fs"]
    n = len(times)
    close(read("vortex_time_fs", n), times)
    for phase in ("sf", "ss"):
        data = v[phase]
        prefix = "vortex_" + phase + "_"
        bg = read(prefix + "background", *slab.shape)
        require(bg.min() >= 0, "Negative background density")
        close(bg.mean(), 1.0)
        xyz = read(prefix + "positions", n, 2, 2)
        dy = read(prefix + "dy", n)
        close(dy, (xyz[:, :, 1] - xyz[0, :, 1]).mean(1))
        close(data["final_dy"], dy[-1])
        close(read(prefix + "charges", n, 2), np.tile([1, -1], (n, 1)))
        require(data["winding_checked_steps"] == v["steps"] + 1, "Incomplete winding check")
        cells = xyz / np.array(slab.dx)
        i, j = (np.floor(cells).astype(int) % slab.shape).transpose(2, 0, 1)
        energies = []
        for frame, index in (("", 0), ("final_", -1)):
            rho, angle = [read(prefix + frame + k, *slab.shape) for k in ("density", "phase")]
            require(rho.min() >= 0 and np.abs(angle).max() <= np.pi, "Field range")
            close(rho.mean(), 1.0)
            psi = torch.from_numpy(
                np.sqrt(rho * v["rho_" + phase] * slab.slab_thickness) * np.exp(1j * angle)
            )
            energies.append(float(slab.energy(psi)))
            loops = plaquette_winding(psi).numpy()
            require(np.abs(loops).sum() == 2, "Extra defects")
            close(loops[i[index], j[index]], [1, -1])
        close(energies[1] / energies[0] - 1, read(prefix + "energy_drift", n)[-1])
        u, w = (cells % 1).transpose(2, 0, 1)
        ii, jj = (i + 1) % slab.shape[0], (j + 1) % slab.shape[1]
        aligned = (1 - u) * ((1 - w) * bg[i, j] + w * bg[i, jj]) + u * (
            (1 - w) * bg[ii, j] + w * bg[ii, jj]
        )
        close(read(prefix + "core_density_ratio", n, 2), aligned)
        close(data["max_core_density_ratio"], aligned.max())
        for key, limit in (("energy_drift", 1e-5), ("norm_drift", 1e-11)):
            trace = read(prefix + key, n)
            close(data["max_" + key], np.abs(trace).max(), atol=1e-18)
            require(trace[0] == 0 and np.abs(trace).max() < limit, key)
    close(v["drift_ratio"], abs(v["ss"]["final_dy"] / v["sf"]["final_dy"]))
    require(v["sf"]["final_dy"] > 0.3 and v["drift_ratio"] < 0.5, "Dipole drift")
    require(v["ss"]["max_core_density_ratio"] < 0.1, "Missing interstitial pinning")


def check_spectra(s, read):
    slab = model(s)
    modes = s["modes"]
    samples = s["steps"] // s["stride"] + 1
    ne = samples // 2 + 1
    for tag, count in (("sf", 1), ("ss", 2)):
        phase = s[tag]
        prefix = "spectra_" + tag + "_"
        k = read(prefix + "kx", modes)
        close(k, slab.k[1 : modes + 1, 0, 0].numpy())
        e = read(prefix + "energy_k", ne)
        close(
            e, np.fft.rfftfreq(samples, s["stride"] * s["dt_fs"]) * (2 * math.pi * HBAR_EV_FS / KB)
        )
        close(phase["resolution_k"], e[1])
        b = read(prefix + "branches_k", count, modes)
        close(phase["branches_k"], b)
        close(phase["speeds_m_s"], (b[:, :3] @ k[:3]) / (k[:3] @ k[:3]) * (1e5 * KB / HBAR_EV_FS))
        require((np.diff(b, axis=1) > 0).all() and (b > 0).all(), "Non-acoustic branches")
        require((np.ptp(b[:, :3] / k[:3], axis=1) < 0.15 * b[:, 0] / k[0]).all(), "Low-k linearity")
        power = read(prefix + "S", ne, modes)
        current = read(prefix + "S_j", ne, modes)
        require(min(power.min(), current.min()) >= 0, "Negative spectral power")
        joint = np.sqrt(power * current)
        for j, line in enumerate(joint.T):
            peaks = (
                np.flatnonzero(
                    (line[1:-1] > line[:-2])
                    & (line[1:-1] > line[2:])
                    & (line[1:-1] > line.max() * 1e-3)
                )
                + 1
            )
            require(len(peaks) >= count, "Missing response peaks")
            strongest = np.sort(peaks[np.argsort(line[peaks])[-count:]])
            close(b[:, j], e[strongest], atol=e[1] * 0.51)
        weight = read(prefix + "phase_weight", count, modes)
        if tag == "sf":
            predicted = slab.bogoliubov_spectrum(torch.from_numpy(k), phase["mean_density"]) / KB
            close(b[0], predicted.numpy(), atol=e[1])
            close(weight[0], np.ones_like(k), atol=0.02)
        else:
            require((weight[0] > 10).all() and (weight[1] < 1).all(), "Mode character")
            require((b[1] - b[0] > 3 * e[1]).all(), "Unresolved splitting")


def check_grain(g, read):
    slab = model(g)
    nx, ny = slab.shape
    rho = read("grain_rho", nx, ny)
    close(rho.mean(), g["mean_density"])
    require(rho.min() >= 0 and g["pressure_bar"] > 0, "Bicrystal state")
    # Opposite reciprocal tilts in the two halves of the periodic cell.
    for sign, domain in [
        (1, np.roll(rho, ny // 4, axis=1)[:, : ny // 2]),
        (-1, rho[:, ny // 4 : 3 * ny // 4]),
    ]:
        pattern = np.abs(np.fft.fft2(domain - domain.mean())) ** 2
        require(pattern[2, sign * 7] > 0.3 * pattern.max(), "Missing tilted grain")
    profile = read("grain_current_profile", ny)
    close(profile, read("grain_current_x", nx, ny).mean(0))
    distance = np.abs((np.arange(ny) / ny) % 0.5 - 0.25) * float(slab.box[1])
    core, bulk = read("grain_gb_mask", ny), read("grain_bulk_mask", ny)
    close(core, distance <= g["core_half_width"])
    close(bulk, distance >= 2 * math.pi / math.sqrt(3))
    close(g["current_ratio"], profile[core].mean() / profile[bulk].mean())
    for w in ("0.4", "0.8", "1.0", "1.8"):
        close(
            g["ratio_by_half_width_a"][w],
            profile[distance <= float(w)].mean() / profile[bulk].mean(),
        )
    close(profile.mean(), g["f_s_parallel"], atol=1e-5)
    require(
        g["current_ratio"] > 1.5
        and 0 < g["f_s_bulk"] < 0.1
        and g["f_s_bulk"] < g["f_s_parallel"] < 1,
        "Boundary enhancement",
    )


def check_cube(c, read):
    n = c["size"]
    rho = read("solid3d_rho", n, n, n)
    close(rho.mean(), c["mean_density"])
    require(rho.min() >= 0 and c["pressure_bar"] > 0, "Cube state")
    sk = read("solid3d_structure", n, n, n)
    close(sk, np.abs(np.fft.fftn(rho - rho.mean()) / rho.sum()) ** 2)
    close(c["bragg_peak"], sk.max())
    peaks = np.argwhere(np.fft.fftshift(sk) > 0.5 * sk.max()) - n // 2
    require(
        np.linalg.matrix_rank(peaks) == 3 and sk.max() > 0.01 > c["initial_bragg_peak"], "3D order"
    )
    q = 2 * math.pi * np.fft.fftfreq(n, c["dx"])
    close(c["dx"] * n, 2 * math.sqrt(2) * math.pi)
    k2 = sum(v**2 for v in np.meshgrid(q, q, q, indexing="ij"))
    psi = np.sqrt(rho)
    d = rho - RHO0
    conv = np.fft.ifftn(density_kernel(np.sqrt(k2)).numpy() * np.fft.fftn(d)).real
    tpsi = np.fft.ifftn(KINETIC_EV_A2 * k2 * np.fft.fftn(psi)).real
    hpsi = tpsi + (conv + 0.18 * d**3) * psi
    mu = (hpsi * psi).sum() / rho.sum()
    residual = np.linalg.norm(hpsi - mu * psi) / np.linalg.norm(psi)
    close(c["residual_ev"], residual, atol=1e-14)
    require(residual < 1e-8, "Unrelaxed cube")
    energy_density = np.mean(psi * tpsi + d * conv / 2 + 0.18 * d**4 / 4)
    close(c["pressure_bar"], (mu * rho.mean() - energy_density) * EV_PER_A3_TO_BAR)
    close(c["k_peak"], np.linalg.norm(q[list(np.unravel_index(sk.argmax(), sk.shape))]))
    require(len(c["f_s_axes"]) == len(c["leggett_axes"]) == 3, "Missing axes")
    for axis, (fs, bound) in enumerate(zip(c["f_s_axes"], c["leggett_axes"])):
        profile = rho.mean(axis=tuple(i for i in range(3) if i != axis))
        close(bound, 1 / (rho.mean() * (1 / profile).mean()))
        require(0 < fs <= bound + 1e-3 < 1, "3D twist/Leggett bound")
    for key in ("f_s", "leggett"):
        close(c[key], np.mean(c[key + "_axes"]))


def check_surrogate(m, read, prefix, index):
    n, t = m["size"], m["steps"] + 1
    require(m["device"] == "cpu" and m["dtype"] == "torch.complex128", "Timing precision")
    require(
        m["training_seeds"] == [47, 48, 49, 50] and m["test_seed"] == 10048 + index, "Split seeds"
    )
    train = read(prefix + "_training_initial", m["training_trajectories"], n, n)
    test = read(prefix + "_test_initial", n, n)
    trainer = SupersolidCSLWMTrainer(
        size=n,
        seed=m["seed"],
        scale=m["scale"],
        mean_density=m["mean_density"],
        dt_fs=m["dt_fs"],
        macro_factor=m["macro_factor"],
    )
    close(trainer.oracle.dx, m["dx"])
    close(trainer.oracle.slab_thickness, m["slab_thickness"])
    close(train, torch.stack([trainer._initial(seed) for seed in m["training_seeds"]]).numpy())
    close(test, trainer._initial(m["test_seed"]).numpy())
    # A phase or a lattice translation alone would not constitute a new perturbation.
    magnitude = np.abs(np.fft.fft2(np.abs(np.concatenate([train, test[None]])) ** 2))
    for i, a in enumerate(magnitude):
        for b in magnitude[:i]:
            require(not np.allclose(a, b), "Duplicate excitation up to translation/phase")
    for key in ("oracle", "macro_oracle", "baseline", "cslwm"):
        times = np.array(m["timing_ms"][key])
        require(times.shape == (8,) and (times > 0).all(), "Raw timings")
        close(m[key]["rollout_ms"], np.median(times))
    close(m["speedup_vs_macro"], m["macro_oracle"]["rollout_ms"] / m["cslwm"]["rollout_ms"])
    require(
        m["macro_factor"] in (4, 5) and m["scale"] in (2, 4) and n % m["scale"] == 0, "Subbands"
    )
    require(
        min(m["training_steps"], m["training_trajectories"], m["epochs"]) > 0 and m["ae_loss"] >= 0,
        "Missing training",
    )
    close(m["coarse_nyquist"], math.pi / (m["dx"][0] * m["scale"]))
    require(m["coarse_nyquist"] < m["k_peak"] and abs(m["k_peak"] - 2) < 0.2, "Bragg folding")
    for k in ("equivariance_error", "step_error", "fold_error"):
        require(0 <= m[k] < 1e-12, k)
    close(read(prefix + "_time_fs", t), np.arange(t) * m["macro_factor"] * m["dt_fs"])
    close(m["latent_norm_drift"], read(prefix + "_latent_norm_drift", t).max(), atol=1e-18)
    bragg = read(prefix + "_bragg", 3, t)
    drift = read(prefix + "_norm_drift", 3, t)
    rho = read(prefix + "_density", 3, n, n)
    close(
        bragg[0, 0],
        (np.abs(np.fft.fft2(np.abs(test) ** 2)).flat[1:].max() / np.sum(abs(test) ** 2)) ** 2,
    )
    close(m["frozen"]["bragg_mae"], abs(bragg[0, 0] - bragg[0]).mean())
    # Independently replay both direct time steps from the archived start.
    reference = trainer.oracle.rollout(
        torch.from_numpy(test), (t - 1) * m["macro_factor"], m["dt_fs"], stride=m["macro_factor"]
    ).numpy()
    direct = trainer.oracle.rollout(
        torch.from_numpy(test), t - 1, m["dt_fs"] * m["macro_factor"]
    ).numpy()

    def peaks(movie):
        density = abs(movie) ** 2
        return (
            np.abs(np.fft.fft2(density)).reshape(t, -1)[:, 1:].max(1) / density.sum((1, 2))
        ) ** 2

    close(abs(reference[-1]) ** 2, rho[0])
    close(peaks(reference), bragg[0])
    close(np.abs(peaks(direct) - bragg[0]).mean(), m["macro_oracle"]["bragg_mae"])
    for key, movie in (("macro_oracle", direct), ("frozen", test)):
        close(
            np.mean((abs(movie) ** 2 - abs(reference) ** 2) ** 2), m[key]["density_mse"], atol=1e-14
        )
    require(rho.min() >= 0 and drift.min() == 0 and bragg.min() > 0, "Invalid rollout")
    close(rho[0].mean(), m["mean_density"] * m["slab_thickness"])
    for i, key in enumerate(("oracle", "cslwm", "baseline")):
        run = m[key]
        close(run["norm_drift"], drift[i].max(), atol=1e-18)
        close(run["bragg_mae"], np.abs(bragg[i] - bragg[0]).mean())
        close(bragg[i, -1], (np.abs(np.fft.fft2(rho[i])).flat[1:].max() / rho[i].sum()) ** 2)
        require(run["rollout_ms"] > 0, "Timing")
    require(max(m["latent_norm_drift"], drift[:2].max()) < 1e-11, "Norm loss")
    for key in ("bragg_mae", "density_mse", "phase_error", "current_mse"):
        require(m["oracle"][key] == 0, key)
        for method in ("cslwm", "baseline", "macro_oracle", "frozen"):
            require(0 <= m[method][key] < np.inf, key)
    close(m["speedup"], m["oracle"]["rollout_ms"] / m["cslwm"]["rollout_ms"])
    return magnitude[-1]


def verify(directory=HERE):
    report, arrays = load_pair(directory, "supersolid_extended")
    checked = {"report_sha256"}

    def read(key, *shape):
        data = arrays[key]
        require(data.shape == shape and np.isfinite(data).all(), f"Invalid snapshot {key}")
        checked.add(key)
        return data

    require(report["schema"] == 2 and report["threads"] == 1 and report["rho0"] == RHO0, "Metadata")
    require("PIMC" in report["scope"] and "seed 51" in report["evaluation"], "Scientific scope")
    check_maxwell(report["maxwell"])
    check_vortex(report["vortex"], read)
    check_spectra(report["spectra"], read)
    check_grain(report["grain"], read)
    check_cube(report["solid3d"], read)
    seen = []
    for i, key in enumerate(("surrogate", "surrogate_extra_1", "surrogate_extra_2")):
        spectrum = check_surrogate(report[key], read, key, i)
        require(all(not np.allclose(spectrum, old) for old in seen), "Repeated test perturbation")
        seen.append(spectrum)
    for comparator in ("macro_oracle", "frozen", "baseline"):
        for metric in ("bragg_mae", "density_mse", "current_mse", "phase_error"):
            wins = sum(
                report[name]["cslwm"][metric] < report[name][comparator][metric]
                for name in ("surrogate", "surrogate_extra_1", "surrogate_extra_2")
            )
            close(report["cslwm_lower_error_counts_out_of_three"][comparator][metric], wins)
    require(checked == arrays.keys(), f"Unexpected arrays {arrays.keys() - checked}")
    return report, arrays


if __name__ == "__main__":
    torch.set_num_threads(1)
    summary, arrays = verify()
    print(f"Verified all diagnostics and {len(arrays)} arrays. SHA-256 {summary['sha256']}")
