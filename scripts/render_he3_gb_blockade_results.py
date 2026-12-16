"""Render the verified ³He bicrystal archive at 17.78 cm, 600 dpi and 10 pt."""

import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np
import torch

mpl.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from verify_he3_gb_blockade_archive import verify  # noqa: E402

OUTPUT = ROOT / "outputs" / "he3_gb_blockade"
WIDTH = 17.78 / 2.54
INK, GRAY, GRID = "#182C42", "#4D6071", "#DCE5EC"
BLUE, RUST, TEAL, GOLD = "#155FA3", "#BE471E", "#007B74", "#926600"
STYLE = {
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": 10,
    "axes.titlesize": 10,
    "axes.labelsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": "#889AA9",
    "xtick.color": GRAY,
    "ytick.color": GRAY,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "axes.axisbelow": True,
    "axes.formatter.useoffset": False,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "legend.frameon": False,
    "legend.handlelength": 1.8,
    "legend.handletextpad": 0.45,
    "lines.linewidth": 1.55,
    "lines.markersize": 5.5,
}

CAVEAT = (
    "This finite mean-field ⁴He slab supports a bulk response. Many-body PIMC finds "
    "insulating defect-free hcp ⁴He (Phys. Rev. Lett. 96, 105301). Mobile ³He impurities "
    "are classical with excluded volume and no fermionic exchange."
)


def panel(fig, x, y, width, height, title="", *, grid=True):
    """Lay out panels in inches so the gutters stay fixed at print size."""
    w, h = fig.get_size_inches()
    ax = fig.add_axes([x / w, y / h, width / w, height / h])
    if title:
        ax.set_title(title, loc="left", pad=8, weight="bold")
    if grid:
        ax.grid(axis="y", color=GRID, linewidth=0.6)
    return ax


def curve(ax, x, y, color, marker="o", ms=5.5):
    ax.plot(x, y, marker=marker, color=color, ms=ms, mec="white", mew=0.8)
    ax.set_xticks(x)
    ax.margins(x=0.05, y=0.12)
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))


def binding_and_blockade(report, data):
    fig = plt.figure(figsize=(WIDTH, 8.95))
    scan, sweep = report["binding"], report["blockade"]
    dx, dy = report["model"]["dx"]
    lx, ly = np.multiply(report["model"]["shape"], (dx, dy))
    cores = (ly / 4, 3 * ly / 4)
    ax = panel(fig, 0.76, 7.23, 6.00, 1.34, "(a)  Fixed-x insertion")
    y, energy = data["binding_y_a"], data["binding_energy_k"]
    for center in cores:
        ax.axvline(center, color=TEAL, ls="--", lw=1.0)
    ax.plot(y, energy, color=BLUE, lw=1.25, marker=".", ms=3)
    for key, marker, color in (("y_gb_a", "o", RUST), ("y_bulk_a", "D", INK)):
        index = np.argmin(abs(y - scan[key]))
        ax.plot(y[index], energy[index], marker, color=color, ms=6, mec="white", mew=0.7)
    ax.set(xlim=(-0.015 * ly, ly), xlabel=r"$y$ (Å)", ylabel=r"$E_{\rm imp}/k_{\rm B}$ (K)")
    ax.margins(y=0.10)
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    ax.set_title(
        rf"$\Delta E_{{\rm line}}/k_{{\rm B}} = {scan['delta_bind_k']:.2f}$ K",
        color=RUST,
        loc="right",
        pad=8,
    )

    fraction = panel(fig, 0.76, 5.09, 2.56, 1.28, "(b)  Twist response")
    ratio = panel(fig, 4.20, 5.09, 2.56, 1.28, "Current enhancement")
    fraction.axhline(100 * sweep["f_s_bulk"], color=GRAY, ls="--", lw=1.0)
    ratio.axhline(1, color=GRAY, ls="--", lw=1.0)
    curve(fraction, sweep["counts"], 100 * np.array(sweep["f_s_parallel"]), BLUE)
    curve(ratio, sweep["counts"], sweep["current_ratio"], RUST, "s")
    longer = report["longer"]
    fraction.plot(12, 100 * longer["f_s_parallel"][-1], "x", color=TEAL)
    ratio.plot(12, longer["current_ratio"][-1], "x", color=TEAL)
    fixed = report["fixed"]
    ratio.plot(12, fixed["j_gb"] / fixed["j_bulk"], "D", color=GOLD, ms=4.5)
    fraction.set(xlabel=r"Impurity count $M$", ylabel=r"$f_s^{\parallel}$ (%)")
    ratio.set(xlabel=r"Impurity count $M$", ylabel=r"$j_{\rm GB}/j_{\rm bulk}$")

    # Move the periodic cut between impurities to avoid splitting markers.
    maps = data["blockade_current_x"][[0, -1]]
    x, y = data["blockade_positions"].T
    starts = np.arange(-maps.shape[1] // 10, 1)
    edges = dx * (starts - 0.5)
    gaps = abs((edges[:, None] - x + lx / 2) % lx - lx / 2).min(axis=1)
    first = np.argmax(gaps)
    maps = np.roll(maps, -starts[first], axis=1)
    xmin = edges[first]
    extent = (xmin, xmin + lx, -dy / 2, ly - dy / 2)
    width = 1.74
    height = width * ly / lx
    bottom = 1.25
    for i, label in enumerate((r"(c)  Clean, $M=0$", r"Loaded, $M=12$")):
        ax = panel(fig, 0.76 + 2.01 * i, bottom, width, height, label, grid=False)
        image = ax.imshow(
            maps[i].T,
            extent=extent,
            origin="lower",
            interpolation="bilinear",
            cmap="viridis",
            vmin=min(0, maps.min()),
            vmax=maps.max(),
        )
        ax.set(xlabel=r"$x$ (Å)", xticks=[0, 10, 20])
        ax.set_yticks(np.arange(0, ly, 10))
        ax.tick_params(labelleft=i == 0)
        if i == 0:
            ax.set_ylabel(r"$y$ (Å)")
        for center in cores:
            ax.axhline(center, ls=(0, (3, 2)), color="white", lw=0.85)
        if i == 1:
            ax.plot((x - xmin) % lx + xmin, y, "o", ms=4.5, color="#EF5A29", mec="white", mew=0.65)
        ax.set(xlim=extent[:2], ylim=extent[2:])
    bar = fig.colorbar(
        image, cax=panel(fig, 0.76, 0.56, 3.75, 0.115, grid=False), orientation="horizontal"
    )
    bar.set_label(r"$j_x^{\rm odd}/j_0$", labelpad=1)
    bar.outline.set_visible(False)
    bar.locator = mpl.ticker.MaxNLocator(4)
    bar.update_ticks()

    profile = panel(fig, 4.83, bottom, 1.93, height, "(d)  Current profile")
    for center in cores:
        profile.axhline(center, ls=(0, (3, 2)), color=GRAY, lw=0.85)
    for values, color, style, name in zip(maps, [BLUE, RUST], ["-", "--"], [r"$M=0$", r"$M=12$"]):
        profile.plot(
            values.mean(axis=0),
            np.arange(values.shape[1]) * dy,
            style,
            color=color,
            label=name,
            lw=1.25,
        )
    profile.set(
        ylim=extent[2:], yticks=np.arange(0, ly, 10), xlabel=r"$\langle j_x^{\rm odd}\rangle_x/j_0$"
    )
    profile.tick_params(labelleft=False)
    profile.xaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
    profile.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.155),
        ncol=2,
        handlelength=1.2,
        columnspacing=0.8,
    )

    caption = (
        "Fixed-registry insertion and coverage dependence of the grain-boundary current. "
        "(a) Blue points show the relaxed excess energy of one ³He impurity at x = "
        f"{scan['x_a']:.2f} Å relative to the clean bicrystal. This line favors the first "
        "mirror plane by minimizing frozen insertion cost there. The density relaxes within "
        f"{scan['radius_a']:.2f} Å of the impurity while the field outside that disk stays "
        "fixed. Dashed teal lines mark the two mirror interfaces. The orange "
        "circle marks the scan minimum. The dark diamond marks the lowest sampled bulk "
        "energy at least one lattice spacing from both interfaces. Their difference is "
        "specific to this line. Separately screening the best frozen grid site per region "
        "and relaxing each locally gives core, flank and interior costs of "
        + ", ".join(f"{value:.2f}" for value in scan["screened_energy_k"])
        + " K. The flank costs less than the core. Equilibrium binding remains undetermined. "
        "(b) Blue circles give the mean twist response in percent after 160 descent "
        "iterations, with a dashed line at the single-grain value. "
        f"Orange squares compare currents within {sweep['core_half_width']:g} Å of either "
        "interface to grain-interior currents at least one lattice spacing away. A dashed "
        "line marks equal currents. Solid lines connect sampled values. Teal crosses show "
        "the loaded response at 320 iterations. Neither mobile solve at M=12 reached the "
        "field residual target of 10⁻¹¹ eV. The gold diamond shows the current ratio "
        "after freezing the 160-step positive-twist sites, relaxing at zero twist, then "
        "solving both twists to target. The core currents for 160 steps, 320 steps "
        f"and fixed sites are {sweep['j_gb'][-1]:.4f}, {longer['j_gb'][-1]:.4f} and "
        f"{fixed['j_gb']:.4f}. The fixed-site density changes by "
        f"{100 * fixed['relative_density_change']:.1f}% in relative L² norm. The masks "
        "stay at the original interfaces. Residual impurity forces preclude a claim of "
        "mobile equilibrium. "
        f"The slab contains {report['he4_number']:.1f} model ⁴He atoms, so these are high loadings. "
        "(c) Odd current under ±0.05 rad twists in units of the rigid current at mean "
        "density. Clean and loaded cells share one linear color scale with bilinear display "
        f"interpolation. The periodic window starts at x = {xmin:.2f} Å. White dashes mark "
        "the grain boundaries and orange dots locate ³He under positive twist. "
        "(d) Current averaged over x "
        "in the clean (blue solid) and loaded (orange dashed) samples. Gray dashes mark "
        "the same interfaces."
    )
    return fig, caption


def peak_drift(ax, time, trace, color, style="-", label=None):
    peak = np.maximum.accumulate(abs(trace))
    ax.semilogy(time, np.where(peak > 0, peak, np.nan), style, color=color, label=label)
    ax.yaxis.set_major_locator(mpl.ticker.LogLocator(numticks=5))
    ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())


def capture_and_unbinding(report, data):
    fig = plt.figure(figsize=(WIDTH, 5.9))
    time = data["capture_time_fs"] / 1e3
    y = data["capture_positions"][..., 1]
    ly = report["model"]["shape"][1] * report["model"]["dx"][1]
    offset = y % (ly / 2) - ly / 4
    path = panel(fig, 0.85, 4.00, 3.53, 1.51, "(a)  Approach to the interfaces")
    path.axhline(0, color=GRAY, lw=1, ls=":")
    path.plot(time, offset[:, 0], color=BLUE)
    path.plot(time, offset[:, 1], color=RUST, ls="--")
    path.set(ylabel=r"$y_I-y_{\rm GB}$ (Å)", xlim=(0, time[-1]))
    path.tick_params(labelbottom=False)
    current = panel(fig, 0.85, 2.86, 3.53, 0.90)
    current.plot(time, data["capture_j_gb"], color=TEAL)
    current.set(xlabel="Time (ps)", ylabel=r"$j_{\rm GB}/j_0$", xlim=(0, time[-1]))
    current.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3))

    drift = path.inset_axes([1.23, -0.75, 0.47, 1.58])
    drift.set_title("Peak drift", loc="left", pad=8)
    drift.grid(axis="y", color=GRID, linewidth=0.6)
    peak_drift(drift, time, data["capture_energy_drift"], RUST, label=r"$|\Delta E|/|E_0|$")
    peak_drift(drift, time, data["capture_norm_drift"], BLUE, "--", r"$|\Delta N|/N_0$")
    drift.legend(loc="center", borderaxespad=0, handlelength=1.1, frameon=True, edgecolor="none")
    drift.set(xlabel="Time (ps)", xlim=(0, time[-1]))
    drift.xaxis.set_major_locator(mpl.ticker.MaxNLocator(3))

    bath = report["thermal"]
    t = bath["temperatures_k"]
    occ = panel(fig, 0.85, 0.57, 2.53, 1.28, "(b)  Bath response")
    flow = panel(fig, 4.30, 0.57, 2.53, 1.28)
    curve(occ, t, bath["occupancy"], BLUE, ms=8)
    order = np.array(bath["bragg_peak"]) / bath["bragg_peak"][0]
    occ.plot(t, order, "--D", color=RUST, ms=4, mec="white", mew=0.45)
    occ.set(ylim=(0, max(1, order.max()) * 1.09), ylabel="Fraction")
    occ.set_yticks([0, 0.25, 0.5, 0.75, 1])
    # The hottest bath also raises the interior response. Compare channels
    # within each thermal sample ensemble to isolate the boundary enhancement.
    yy = np.arange(report["model"]["shape"][1]) * report["model"]["dx"][1]
    interior = abs(yy % (ly / 2) - ly / 4) >= 2 * np.pi / np.sqrt(3)
    bulk = data["thermal_current_profile"][:, interior].mean(axis=1)
    curve(flow, t, np.asarray(bath["j_gb"]) / bulk, TEAL, "s")
    flow.set_ylabel(r"$j_{\rm GB}^{\rm eff}/j_{\rm bulk}^{\rm eff}$")
    fig.legend(
        [*occ.lines, *flow.lines],
        ["Occupancy", "Bragg", "Current ratio"],
        loc="center right",
        bbox_to_anchor=(0.985, 2.01 / 5.9),
        handlelength=1.3,
        ncol=3,
        columnspacing=0.95,
    )
    for ax in (occ, flow):
        ax.set_xlabel("Bath temperature (K)")

    caption = (
        "Short-time motion and bath response of mobile ³He. "
        "(a) The solid blue and dashed orange curves track the two impurities relative "
        "to their nearest boundary after release from rest. The dotted line is the interface "
        "plane. The lower teal trace measures the odd boundary current in units of the "
        "rigid response, obtained by evolving opposite twists independently. "
        "The paths and running maxima of sampled absolute relative energy drift (orange) "
        "and particle-number drift (blue) use positive twist. Exact zeros are omitted "
        "on the logarithmic axis. (b) The Langevin and SPGPE sweep compares grain-boundary "
        "occupancy (blue circles), Bragg intensity relative to the coldest bath (orange "
        "diamonds), and the ratio of effective boundary to interior current (teal squares). "
        f"Occupancy counts the fraction of {bath['count']} atoms within "
        f"{bath['occupancy_half_width']:g} Å of either interface. Points average "
        f"{bath['sample_count']} correlated snapshots from the second half of a single "
        "6.4 ps run per temperature with paired noise. The phase-only lattice estimate "
        "holds each snapshot’s density fixed and minimizes the flow energy "
        "under a parallel phase twist. The ratio compares mean currents within "
        f"{bath['core_half_width']:g} Å of a boundary and at least one lattice spacing away. "
        "The boundary response in rigid-current units is "
        + ", ".join(f"{value:.3f}" for value in bath["j_gb"])
        + " in order of increasing temperature. The grand-canonical field also gains particles. "
        f"Mean density rises from {bath['mean_density'][0]:.4f} to {bath['mean_density'][-1]:.4f} "
        "Å⁻³. Changes in density and order confound any inference of superfluid recovery. "
        "Lines guide the eye. Equilibrium unbinding and melting remain untested."
    )
    return fig, caption


def cslwm_surrogate(report, data):
    fig = plt.figure(figsize=(WIDTH, 7.05))
    model = report["surrogate"]
    time = data["surrogate_time_fs"]
    methods = ("oracle", "cslwm", "baseline", "macro_oracle")
    colors = (INK, BLUE, RUST, GOLD)
    names = ("Fine oracle", "CS-LWM", "CNN", "9 fs oracle")
    styles = ("-", "--", "-.", ":")
    pos = panel(fig, 0.83, 4.93, 2.53, 1.40, "(a)  Impurity trajectories")
    force = panel(fig, 4.31, 4.93, 2.53, 1.40, "(b)  Impurity forces")
    bragg = panel(fig, 0.83, 2.69, 2.53, 1.40, "(c)  Bragg intensity")
    drift = panel(fig, 4.31, 2.69, 2.53, 1.40, "(d)  Particle conservation")
    for i, (color, style, name) in enumerate(zip(colors, styles, names)):
        if i:
            pos.semilogy(
                time[1:], data["surrogate_position_rmse_a"][i, 1:] * 100, style, color=color
            )
            midpoint = (time[:-1] + time[1:]) * 0.5
            force.semilogy(midpoint, data["surrogate_force_rmse_ev_a"][i] * 1e6, style, color=color)
        bragg.plot(time, data["surrogate_bragg"][i], style, color=color, label=name)
        peak_drift(drift, time, data["surrogate_norm_drift"][i], color, style)
    for ax in (pos, force, bragg, drift):
        ax.set(xlim=(0, time[-1]), xlabel="Time (fs)")
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
        if ax is bragg:
            ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
        if ax in (pos, force):
            ax.yaxis.set_major_locator(mpl.ticker.LogLocator(numticks=5))
            ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    pos.set_ylabel("RMSE (pm)")
    force.set_ylabel("RMSE (μeV/Å)")
    bragg.set_ylabel(r"$S_{\max}/N$")
    drift.set_ylabel(r"Peak $|\Delta N|/N_0$")
    drift.set_yticks([1e-15, 1e-10, 1e-5, 1])
    fig.legend(
        *bragg.get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(0.53, 1)
    )

    field = panel(fig, 1.32, 0.55, 2.04, 1.31, "(e)  Field error", grid=False)
    cpu = panel(fig, 4.31, 0.55, 2.53, 1.31, "(f)  CPU rollout", grid=False)
    errors = [100 * model[key]["field_relative_rmse"] for key in methods]
    speedups = [model["oracle"]["rollout_ms"] / model[key]["rollout_ms"] for key in methods]
    for ax, values, fmt in ((field, errors, "%.2g"), (cpu, speedups, "%.2f×")):
        bars = ax.barh(names, values, height=0.53, color=colors)
        ax.bar_label(bars, fmt=fmt, padding=3)
        ax.set(xlim=(0, max(values) * 1.43))
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
        ax.tick_params(axis="y", length=0, labelleft=ax is field)
        ax.invert_yaxis()
    field.set_xlabel("Relative RMS error (%)")
    cpu.set_xlabel("Speedup over fine oracle")

    caption = (
        "One held-out coupled trajectory compares the fine oracle (dark solid), CS-LWM "
        "(blue dashed), unconstrained CNN (orange dash-dot) and a larger-step oracle "
        "(gold dotted). Independent positions, momenta and field noise vary around the "
        "same crystal. The first 36 fs overlap the training time range. "
        "(a) Position error relative to the oracle in pm, omitting the zero initial error. "
        "(b) Force error in μeV/Å from "
        "momentum increments over matching intervals, plotted at interval midpoints. Both "
        "panels show root mean square errors over particles and components on logarithmic axes. "
        f"Across the trajectory CS-LWM gives {100 * model['cslwm']['position_rmse_a']:.3g} pm "
        f"position error and {100 * model['cslwm']['force_relative_rmse']:.3g}% relative "
        "force error. "
        "(c) Largest nonzero squared density Fourier amplitude divided by the squared "
        "zero mode. (d) Running peak absolute "
        "relative particle-number drift in the fine field or latent state. The CS-LWM "
        f"latent drift peaks at {model['latent_norm_drift']:.3g}. The logarithmic "
        "axis omits zeros. (e) Relative complex-field RMS error over all voxels and frames. "
        f"(f) One-thread speedup from median wall times over {model['repeats']} runs, "
        "including encoding and decoding and excluding training. "
        f"The fine step is {model['dt_fs']:g} fs and the learned solvers advance "
        f"{model['macro_factor'] * model['dt_fs']:g} fs per step. All carriers are retained. "
        "The larger-step oracle tests the benefit of changing the time step alone. "
        "The grid oracle caches its kinetic step per rollout. The general latent integrator "
        "rebuilds its small matrix propagators each step. Speeds compare these CPU "
        "implementations at different accuracies."
    )
    return fig, caption


def main():
    torch.set_num_threads(1)
    report, data = verify()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    source = f"he3_gb_blockade_snapshots.npz (SHA-256 {report['sha256']})"
    captions = [
        "# Grain-boundary superflow in the ³He–⁴He model",
        "All panels use the verified [report](../../benchmarks/he3_gb_blockade_benchmark.json) "
        "and [snapshot archive](../../benchmarks/he3_gb_blockade_snapshots.npz). "
        "Run `python scripts/render_he3_gb_blockade_results.py` in the repository root. "
        "Each image is 17.78 cm wide at 600 dpi with 10 pt text.",
        source,
    ]
    figures = {
        "Insertion energy and twist response": binding_and_blockade,
        "Motion and thermal response": capture_and_unbinding,
        "Coupled CS-LWM rollout": cslwm_surrogate,
    }
    with mpl.rc_context(STYLE):
        for title, draw in figures.items():
            fig, caption = draw(report, data)
            path = OUTPUT / f"he3_gb_{draw.__name__}.png"
            caption += " " + CAVEAT
            captions.extend((f"## [{title}]({path.name})", caption))
            fig.savefig(path, dpi=600, metadata={"Description": caption, "Source": source})
            plt.close(fig)
            print(path, flush=True)
    (OUTPUT / "he3_gb_blockade_captions.md").write_text(
        "\n\n".join(captions) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
