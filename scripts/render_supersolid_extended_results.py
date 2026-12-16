"""Render verified, double-column 600 dpi figures and their source-data captions."""

import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from verify_supersolid_extended_archive import verify  # noqa: E402

OUTPUT = ROOT / "outputs" / "supersolid_he4"
NAVY, RED, TEAL = "#244c77", "#c64e32", "#007973"


def panel(fig, box, label):
    ax = fig.add_axes(box)
    ax.set_title(label, loc="left", weight="bold", pad=7)
    return ax


def vortex_figure(summary, arrays):
    """Show the same real-space crop, then resolve displacements below one Å."""
    v = summary["vortex"]
    fig = plt.figure(figsize=(7, 8.3))
    dx, dy = v["model"]["dx"]
    lx, ly = np.multiply(v["model"]["shape"], (dx, dy))
    extent = (-dx / 2, lx - dx / 2, -dy / 2, ly - dy / 2)
    time = arrays["vortex_time_fs"] / 1e3
    for col, (phase, name) in enumerate([("sf", "Uniform fluid"), ("ss", "Supersolid")]):
        left = 0.085 + 0.475 * col
        prefix = "vortex_" + phase + "_"
        pos = arrays[prefix + "positions"]
        for row, (key, height, title) in enumerate(
            [("density", 0.765, r"$\rho/\bar\rho$"), ("phase", 0.50, r"$\arg\psi$")]
        ):
            label = "abcd"[row * 2 + col]
            ax = panel(fig, [left, height, 0.365, 0.188], f"({label}) {name}  ·  {title}")
            limits = (
                dict(cmap="twilight_shifted", vmin=-np.pi, vmax=np.pi)
                if row
                else dict(cmap="magma", vmin=0, vmax=6 if col else 1.2)
            )
            image = ax.imshow(
                arrays[prefix + key].T,
                origin="lower",
                extent=extent,
                interpolation="bilinear",
                # Interpolate cyclic phase colors across the ±π branch cut.
                interpolation_stage="rgba" if row else "data",
                **limits,
            )
            for j, marker in enumerate(("+", "_")):
                x, y = pos[0, j]
                ax.plot(x, y, "o", ms=10, mec="white", mfc="#152838", mew=0.75)
                ax.plot(x, y, marker, ms=6, mew=1.25, color="white")
            ax.set(
                xlim=(lx / 2 - 14, lx / 2 + 14),
                ylim=(11.5, 28.5),
                xticks=[10, 15, 20, 25, 30, 35],
                yticks=[15, 20, 25],
            )
            if not col:
                ax.set_ylabel("y (Å)")
            if row:
                ax.set_xlabel("x (Å)")
            else:
                ax.tick_params(labelbottom=False)
            cb = fig.colorbar(image, cax=fig.add_axes([left + 0.373, height, 0.014, 0.188]))
            if row:
                cb.set_ticks([-np.pi, 0, np.pi], labels=["−π", "0", "π"])
            else:
                cb.set_ticks([0, 2, 4, 6] if col else [0, 0.4, 0.8, 1.2])
            cb.outline.set_visible(False)

    paths = panel(fig, [0.102, 0.255, 0.355, 0.141], "(e) Vortex trajectories")
    drift = panel(fig, [0.588, 0.255, 0.365, 0.141], "(f) Dipole displacement")
    for phase, color, name in [("sf", NAVY, "Uniform"), ("ss", RED, "Supersolid")]:
        pos = arrays["vortex_" + phase + "_positions"]
        for j, marker in enumerate(("+", "_")):
            x, y = (pos[:, j] - pos[0, j]).T
            paths.plot(x, y, color=color, lw=1.4)
            paths.plot(x[-1], y[-1], "o", ms=8, mfc=color, mec=color)
            paths.plot(x[-1], y[-1], marker, ms=5, mew=1.1, color="white")
        drift.plot(time, arrays["vortex_" + phase + "_dy"], color=color, label=name, lw=1.5)
    paths.set(
        xlim=(-0.33, 0.33),
        xticks=[-0.2, 0, 0.2],
        xlabel=r"$\Delta x$ (Å)",
        ylabel=r"$\Delta y$ (Å)",
    )
    drift.legend(frameon=False, loc="upper left", handlelength=1.1, borderpad=0.1)
    drift.set(xlim=(0, time[-1]), xlabel="Time (ps)", ylabel=r"$\Delta y$ (Å)")
    for ax in (paths, drift):
        ax.set(ylim=(-0.05, 0.65), yticks=[0, 0.2, 0.4, 0.6])
        ax.grid(axis="y", lw=0.5, color="#dbe0e4")
    core = panel(fig, [0.117, 0.066, 0.836, 0.09], "(g) Background density at the supersolid cores")
    alignment = arrays["vortex_ss_core_density_ratio"]
    core.plot(time, alignment.mean(axis=1), color=RED, lw=1.45)
    core.axhline(arrays["vortex_ss_background"].min(), ls="--", lw=1.1, color=NAVY)
    core.text(0.98, 0.24, "Crystal minimum", ha="right", color=NAVY, transform=core.transAxes)
    core.set(
        xlim=(0, time[-1]),
        ylim=(0.031, 0.050),
        yticks=[0.035, 0.040, 0.045, 0.050],
        xlabel="Time (ps)",
        ylabel=r"$\rho/\bar\rho$",
    )
    return fig


def acceleration_figure(summary, arrays):
    """Use a common density scale and compare runs at identical physical times."""
    m = summary["surrogate"]
    fig = plt.figure(figsize=(7, 7.1))
    keys = ("oracle", "cslwm", "baseline")
    names = ("Oracle", "CS-LWM", "Baseline")
    colors = (NAVY, RED, TEAL)
    rho = arrays["surrogate_density"] / (m["mean_density"] * m["slab_thickness"])
    dx = m["dx"][0]
    ex = (-dx / 2, (m["size"] - 0.5) * dx)
    for i, name in enumerate(names):
        ax = panel(fig, [0.08 + 0.284 * i, 0.696, 0.252, 0.248], f"({'abc'[i]}) {name}")
        im = ax.imshow(
            rho[i].T,
            origin="lower",
            extent=(*ex, *ex),
            vmin=0,
            vmax=rho.max(),
            cmap="magma",
            interpolation="bilinear",
        )
        ax.set(xticks=[0, 10, 20, 30], yticks=[0, 10, 20, 30], xlabel="x (Å)")
        if i == 0:
            ax.set_ylabel("y (Å)")
        else:
            ax.tick_params(labelleft=False)
    cb = fig.colorbar(im, cax=fig.add_axes([0.913, 0.696, 0.014, 0.248]))
    cb.ax.set_title(r"$\rho/\bar\rho$", pad=9)
    cb.outline.set_visible(False)

    time = arrays["surrogate_time_fs"] / 1e3
    bragg = panel(fig, [0.11, 0.372, 0.365, 0.204], r"(d) Bragg intensity")
    norm = panel(fig, [0.603, 0.372, 0.367, 0.204], "(e) Particle number drift")
    for i, (name, color, ls) in enumerate(zip(names, colors, ("-", "--", "-."))):
        bragg.plot(time, arrays["surrogate_bragg"][i], ls, color=color, lw=1.6, label=name)
        peak = np.maximum.accumulate(arrays["surrogate_norm_drift"][i])
        norm.plot(time, peak, ls, color=color, lw=1.6)
    bragg.set(ylabel=r"$S_{\max}/N$")
    bragg.margins(y=0.15)
    fig.legend(
        *bragg.get_legend_handles_labels(),
        loc="center",
        bbox_to_anchor=(0.5, 0.625),
        ncol=3,
        frameon=False,
    )
    norm.set_yscale("symlog", linthresh=1e-16)
    norm.set(ylabel=r"Peak $|\Delta N|/N_0$", ylim=(0, 2), yticks=[1e-15, 1e-10, 1e-5, 1])
    for ax in (bragg, norm):
        ax.set(xlim=(0, time[-1]), xticks=np.arange(0, 1.61, 0.4), xlabel="Time (ps)")
        ax.grid(axis="y", lw=0.5, color="#dbe0e4")

    keys = ("oracle", "macro_oracle", "cslwm", "baseline")
    names = ("Direct 2 fs", "Direct 10 fs", "CS-LWM", "Baseline")
    colors = (NAVY, "#7295be", RED, TEAL)
    timing = panel(fig, [0.179, 0.088, 0.30, 0.165], "(f) CPU rollout")
    durations = [m[key]["rollout_ms"] for key in keys]
    bars = timing.barh(names, durations, color=colors, height=0.54)
    timing.set(xlim=(0, max(durations) * 1.43), xlabel="Wall time (ms)")
    timing.invert_yaxis()
    timing.bar_label(bars, fmt="%.0f", padding=3)
    error = panel(fig, [0.677, 0.088, 0.293, 0.165], "(g) Density error")
    for i, (key, name, color) in enumerate(
        zip((*keys[1:], "frozen"), (*names[1:], "Frozen"), (*colors[1:], "#53575f"))
    ):
        values = [
            summary[k][key]["density_mse"]
            for k in ("surrogate", "surrogate_extra_1", "surrogate_extra_2")
        ]
        error.scatter(values, [i, i - 0.14, i + 0.14], color=color, s=[25, 12, 12])
    error.set_xscale("log")
    error.set(yticks=range(4), yticklabels=(*names[1:], "Frozen"), xlabel="Density MSE (Å⁻⁴)")
    error.grid(axis="x", color="#dbe0e4", lw=0.5)
    error.set_axisbelow(True)
    error.invert_yaxis()
    for ax in (timing, error):
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    return fig


def goldstone(summary, arrays):
    """Plot measured response bins and phase character alongside the Maxwell crossing."""
    navy, vermilion, teal = "#244c77", "#c64e32", "#007973"
    fig = plt.figure(figsize=(7, 7.1))
    k_label = r"$k_x$ (Å⁻¹)"
    k_ticks = np.arange(1, 7) / 10
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "response", ["#f1f6fa", "#9ad6da", "#3c9fb7", navy, "#161438"]
    )
    # Each image pixel spans one measured k and one temporal FFT bin.
    for row, (tag, phase, height, base, top) in enumerate(
        [("sf", "uniform fluid", 0.19, 0.757, 12), ("ss", "supersolid", 0.262, 0.406, 25)]
    ):
        prefix = f"spectra_{tag}_"
        k = arrays[prefix + "kx"]
        energy = arrays[prefix + "energy_k"]
        for col, (channel, observable) in enumerate([("S", "Density"), ("S_j", "Current")]):
            ax = fig.add_axes([0.105 + col * 0.397, base, 0.356, height])
            response = arrays[prefix + channel]
            scaled = response / response.max(axis=0)
            image = ax.pcolormesh(
                k,
                energy,
                np.log10(scaled.clip(min=1e-5)),
                shading="nearest",
                cmap=cmap,
                vmin=-5,
                vmax=0,
            )
            markers = ("o", "s") if row else ("^",)
            for branch, marker in zip(arrays[prefix + "branches_k"], markers):
                ax.plot(
                    k,
                    branch,
                    "--",
                    lw=1,
                    color=vermilion,
                    marker=marker,
                    ms=4,
                    mfc="none",
                    mec=vermilion,
                )
            letter = "abcd"[2 * row + col]
            ax.set_title(
                f"({letter})  {observable} in the {phase}",
                loc="left",
                weight="bold",
            )
            ax.set(ylim=(0, top), xticks=k_ticks, yticks=np.arange(0, top + 1, 3 if not row else 5))
            if row:
                ax.set_xlabel(k_label)
            else:
                ax.tick_params(labelbottom=False)
            if not col:
                ax.set_ylabel(r"$\hbar\omega/k_\mathrm{B}$ (K)")
            else:
                ax.tick_params(labelleft=False)
    color = fig.colorbar(image, cax=fig.add_axes([0.886, 0.406, 0.018, 0.541]))
    color.set_label(r"$\log_{10}$ relative power at fixed $k_x$")
    color.outline.set_visible(False)

    ax = fig.add_axes([0.125, 0.092, 0.355, 0.197])
    ax.set_title("(e)  Superfluid velocity", loc="left", weight="bold")
    for tag, branch, color, marker, label, y in (
        ("ss", 0, vermilion, "o", "Slow", 12),
        ("sf", 0, navy, "^", "Uniform", 0.14),
        ("ss", 1, teal, "s", "Fast", 0.005),
    ):
        weights = arrays[f"spectra_{tag}_phase_weight"][branch]
        ax.semilogy(arrays[f"spectra_{tag}_kx"], weights, marker=marker, color=color, ms=4, lw=1.3)
        ax.text(0.1, y, label, color=color, va="center")
    ax.set(
        xlim=(0.04, 0.65),
        ylim=(2e-4, 500),
        xticks=k_ticks,
        xlabel=k_label,
        yticks=[0.01, 1, 100],
        ylabel="Velocity power ratio",
    )

    ax = fig.add_axes([0.61, 0.092, 0.36, 0.197])
    ax.set_title("(f)  Maxwell crossing", loc="left", weight="bold")
    maxwell = summary["maxwell"]
    mu, omega = maxwell["mu_coex_k"], -maxwell["p_coex_bar"]
    rows = maxwell["curve"]
    x = np.array([r["mu_ss_k"] for r in rows])
    for phase, color, label in (("sf", navy, "Uniform"), ("ss", vermilion, "Supersolid")):
        ax.plot(x, [r[f"omega_{phase}_bar"] for r in rows], color=color, label=label, lw=1.6)
    ax.plot(mu, omega, "o", color="#202835", ms=5, mec="white", mew=0.7)
    ax.text(
        0.98,
        0.95,
        rf"$P_\mathrm{{coex}}={-omega:.2f}$ bar",
        transform=ax.transAxes,
        ha="right",
        va="top",
    )
    ax.legend(loc="lower left", frameon=False, handlelength=1.1, borderaxespad=0.1)
    ax.set(
        xlim=(mu - 1.3, mu + 1.3),
        ylim=(omega - 6, omega + 6),
        xlabel=r"$\mu/k_\mathrm{B}$ (K)",
        ylabel=r"$(E-\mu N)/V$ (bar)",
    )
    return fig


def grain_figure(summary, arrays):
    """Compare both grain interfaces and plot the independent 3D response."""
    grain, cube = summary["grain"], summary["solid3d"]
    lx, ly = np.multiply(grain["model"]["shape"], grain["model"]["dx"])
    navy, red = "#244c77", "#c64e32"
    fig = plt.figure(figsize=(7, 8.1))

    def axes(x, y, width, height, title=None):
        ax = fig.add_axes([x / 7, y / 8.1, width / 7, height / 8.1])
        if title:
            ax.set_title(title, loc="left", weight="bold", fontsize=10, pad=7)
        return ax

    def field(ax, data, dx, cmap):
        nx, ny = data.shape
        ex = (-dx[0] / 2, (nx - 0.5) * dx[0], -dx[1] / 2, (ny - 0.5) * dx[1])
        img = ax.imshow(
            data.T, origin="lower", extent=ex, cmap=cmap, vmin=0, interpolation="bilinear"
        )
        ax.set_xlabel("x (Å)")
        return img

    a, b, c = [
        axes(x, 4.58, 1.80, 1.80 * ly / lx, title)
        for x, title in zip(
            (0.58, 2.79, 5.00), ("(a) Tilted grains", "(b) Parallel current", "(c) Channel profile")
        )
    ]
    a.set_ylabel("y (Å)")
    density = field(a, arrays["grain_rho"] / grain["mean_density"], grain["model"]["dx"], "magma")
    current = field(b, arrays["grain_current_x"], grain["model"]["dx"], "viridis")
    profile = arrays["grain_current_profile"]
    y = np.arange(profile.size) * grain["model"]["dx"][1]
    c.plot(profile, y, color=navy, lw=1.5)
    c.set_ylim(a.get_ylim())
    for ax in (a, b, c):
        ax.set_yticks(np.arange(0, ly, 10))
        ax.tick_params(labelleft=ax is a)
        for y0 in (ly / 4, 3 * ly / 4):
            ax.axhline(y0, color=red if ax is c else "white", ls=(0, (3, 2)), lw=1.0)
    c.set_xticks([0.08, 0.10, 0.12, 0.14])
    c.set_xlim(0.064, 0.145)
    c.set_xlabel(r"$\langle j_x^{\mathrm{odd}}\rangle_x/j_0$")
    c.text(
        0.81,
        0.5,
        r"$j_{\rm GB}/j_{\rm bulk}$" + f"\n{grain['current_ratio']:.2f}",
        transform=c.transAxes,
        ha="center",
        va="center",
        color=red,
    )
    for x, img, label, ticks in [
        (0.58, density, r"$\rho/\bar\rho$", [0, 2, 4, 6]),
        (2.79, current, r"$j_x^{\mathrm{odd}}/j_0$", [0, 0.1, 0.2]),
    ]:
        cb = fig.colorbar(img, cax=axes(x, 3.85, 1.8, 0.11), orientation="horizontal", ticks=ticks)
        cb.set_label(label, labelpad=1)
    fig.text(
        5.90 / 7,
        3.69 / 8.1,
        rf"$f_s^{{\parallel}}$  {grain['f_s_parallel']:.3f}  (grains)"
        + "\n"
        + rf"$f_s^{{\parallel}}$  {grain['f_s_bulk']:.3f}  (bulk)",
        ha="center",
        va="center",
        linespacing=1.4,
    )

    d = axes(0.58, 0.57, 2.34, 2.34, r"(d) 3D slice  ·  $\rho/\bar\rho$")
    rho = arrays["solid3d_rho"] / cube["mean_density"]
    z = np.unravel_index(rho.argmax(), rho.shape)[2]
    section = field(d, rho[:, :, z], (cube["dx"],) * 2, "magma")
    d.set_ylabel("y (Å)")
    d.set_xticks([0, 2, 4, 6, 8])
    d.set_yticks([0, 2, 4, 6, 8])
    fig.colorbar(section, cax=axes(3.03, 0.57, 0.11, 2.34))

    e = axes(4.06, 0.57, 2.34, 2.34, r"(e) Bragg peaks  ·  $k_z$ (Å$^{-1}$)")
    power = arrays["solid3d_structure"]
    mask = power > 0.5 * power.max()
    k = np.fft.fftfreq(cube["size"], cube["dx"]) * 2 * np.pi
    kx, ky, kz = k[np.argwhere(mask)].T
    bound = np.ceil(np.max(np.abs(kz)) * 2) / 2
    peaks = e.scatter(
        kx,
        ky,
        c=kz,
        s=210 * power[mask] / power.max(),
        cmap="coolwarm",
        edgecolors="#363e4b",
        linewidths=0.6,
        vmin=-bound,
        vmax=bound,
    )
    e.set(
        xlim=(-2.75, 2.75),
        ylim=(-2.75, 2.75),
        xticks=[-2, -1, 0, 1, 2],
        yticks=[-2, -1, 0, 1, 2],
        xlabel=r"$k_x$ (Å$^{-1}$)",
        ylabel=r"$k_y$ (Å$^{-1}$)",
    )
    e.text(
        0.5,
        0.89,
        rf"$S_{{\max}}/N = {cube['bragg_peak']:.3f}$",
        ha="center",
        va="center",
        transform=e.transAxes,
        color=navy,
    )
    e.text(
        0.5,
        0.10,
        rf"$f_s^{{\rm 3D}} = {cube['f_s']:.3f}$",
        ha="center",
        va="center",
        transform=e.transAxes,
        color=navy,
    )
    fig.colorbar(peaks, cax=axes(6.51, 0.57, 0.11, 2.34))
    return fig


CAPTIONS = """# Extended supersolid figures

These finite-grid mean-field results use the nonlocal helium functional.
Many-body PIMC does not support bulk flow in perfect hcp ⁴He. Stiffness
here is the finite-cell response of a single complex field.
The reference pressure is zero for the uniform fluid at 0.021836 Å⁻³.
All panels use the verified [JSON report](../../benchmarks/supersolid_extended_benchmark.json)
and [snapshot archive](../../benchmarks/supersolid_extended_snapshots.npz).
Run `python scripts/render_supersolid_extended_results.py` from the repository root.
Each PNG is 17.78 cm wide at 600 dpi.

## Vortex pinning

The pair has less net vertical drift in the crystal over 4 ps. The chosen
cores start in interstices. At 0.8 versus 1.65 times the reference density,
the comparison cannot isolate a pinning barrier or establish arrest. Both samples use
c₄ = 0.45 eV Å⁹ so the ordered sample reaches the target stiffness above 14 bar.
(a,b) Initial density relative to the mean of each sample, with separate color scales.
(c,d) Phase in radians in the same crop. Plus and minus mark circulation in units of 2π.
(e) Displacement of each freely evolving core from its initial position, with signed
endpoints. (f) Mean vertical displacement of the pair. Blue denotes the uniform fluid,
red the supersolid. (g) Mean density of the undisturbed crystal at the moving core
positions, relative to the spatial mean. The dashed line marks the global minimum.

## Longitudinal modes and coexistence

A weak density and phase impulse resolves two acoustic-like peaks in the supersolid.
The short transverse dimension, finite k range and frequency resolution limit the
inference. These driven spectra cannot establish gaplessness in the thermodynamic limit.
(a,b) Uniform density and longitudinal current spectra. (c,d) Corresponding crystal
spectra. Each column shows Hann-windowed power relative to its maximum on a log₁₀
scale with a floor of −5. Red dashed guides join peak estimates. Triangles mark
uniform sound, circles the slow phase-rich branch and squares the fast branch.
(e) Peak power in jₓ/ρ divided by that in jₓ/ρ̄. Slow, uniform and fast modes appear
in red, blue and teal. (f) The dark point marks the common grand potential density
of the uniform (blue) and ordered (red) branches at equal chemical potential.
The model uses c₄ = 0.18 eV Å⁹. The crossing gives a negative pressure
relative to the uniform reference, for two specified branches in a commensurate
cell. The positive uniform spinodal measures a different instability.

## Grain boundaries and three-dimensional order

Parallel flow concentrates at the two mirror tilt boundaries. (a) Bicrystal density
relative to its mean. (b) Odd current under ±0.05 rad twists divided by the rigid
current at the mean density. (c) Transverse profile averaged along x. Dashed lines
mark the interfaces in (a–c). The reported ratio compares strips within 0.4 Å of
the boundaries with interiors at least one lattice spacing away. Wider strips
reduce the ratio from 1.63 to 1.18 at 1.8 Å half-width. (d) A separate
24³ calculation, with the xy slice through the density maximum. (e) Projection of
Bragg peaks above half maximum, with area proportional to S/N and color encoding k_z.
The reported stiffness averages three directional twists in one noisy-seed
relaxation. Other grids and seeds can select different ordered configurations.

## Latent rollout accuracy and CPU time

All examples perturb one crystal, density and orientation. Training uses seeds
47–50 out to 40 fs. The earlier development trajectory (51) is excluded.
Seeds 10048–10050 use new translations and waves with overlapping early times.
Panels (a–f) show the first test, selected in advance. (a–c) Final
density after 1.6 ps divided by the initial mean. All maps use the same scale.
(d) Largest nonzero Bragg intensity divided by particle number. (e) Running maximum
of absolute relative particle-number drift, with a linear scale below 10⁻¹⁶.
Blue solid, red dashed and teal dash-dotted lines identify the oracle, CS-LWM and
unconstrained baseline. (f) Median one-thread CPU time over eight rotated trials
after warm-up, including encoding and all decoding, excluding training and
diagnostics. Both direct solvers cache their propagators. All paths use complex128
and output every 10 fs. The reference takes 800 steps at 2 fs. The other methods
take 160 steps at 10 fs. Folding retains every carrier. (g) Mean squared areal
density error against the 2 fs reference. The larger point marks the first test.
Frozen repeats the initial field. Speed comparisons do not match prediction error.
Across these three tests the direct 10 fs solver has lower error on all four
metrics. Even the frozen control has lower density and Bragg errors than CS-LWM.
"""


def main():
    summary, arrays = verify()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    figures = {
        "vortex_pinning": vortex_figure,
        "dual_goldstone": goldstone,
        "grain_boundary_3d": grain_figure,
        "cslwm_acceleration": acceleration_figure,
    }
    style = {
        "font.size": 10,
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "axes.linewidth": 0.8,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "text.color": "#152838",
        "axes.edgecolor": "#455364",
        "axes.labelcolor": "#152838",
    }
    with mpl.rc_context(style):
        for name, draw in figures.items():
            fig = draw(summary, arrays)
            path = OUTPUT / f"supersolid_{name}.png"
            fig.savefig(
                path,
                dpi=600,
                facecolor="white",
                metadata={
                    "Source": summary["sha256"],
                    "Description": summary["scope"]
                    + " "
                    + CAPTIONS.split("## ")[list(figures).index(name) + 1],
                },
            )
            plt.close(fig)
            print(path, flush=True)
    (OUTPUT / "supersolid_extended_captions.md").write_text(CAPTIONS, encoding="utf-8")


if __name__ == "__main__":
    main()
