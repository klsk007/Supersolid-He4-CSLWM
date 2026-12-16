"""Render the verified superglass archive at 17.78 cm width, 10 pt and 600 dpi."""

import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.ticker import LogLocator, MaxNLocator, NullLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "superglass_quench"
WIDTH = 17.78 / 2.54
INK, GRAY, GRID = "#182F45", "#435B70", "#D7E1E8"
BLUE, TEAL, RUST, PURPLE = "#1474B9", "#007970", "#C04818", "#7646A7"
METHODS = ("oracle", "cslwm", "baseline")
NAMES = ("Fine oracle", "CS-LWM", "Dissipative")
COLORS = (INK, BLUE, RUST)
LINES = ("-", (0, (4, 2)), (0, (4, 2, 1, 2)), (0, (1, 1.4)))
STYLE = {
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "axes.linewidth": 0.8,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": "#889BAB",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.formatter.useoffset": False,
    "xtick.color": GRAY,
    "ytick.color": GRAY,
    "axes.axisbelow": True,
    "lines.linewidth": 1.5,
    "legend.frameon": False,
    "legend.handletextpad": 0.45,
    "legend.columnspacing": 1.25,
}


def panel(fig, x, y, w, h, title="", *, grid=True):
    """Place axes in print inches with fixed gutters, including on non-square boxes."""
    width, height = fig.get_size_inches()
    ax = fig.add_axes([x / width, y / height, w / width, h / height])
    if title:
        ax.set_title(title, loc="left", weight="bold", pad=7)
    if grid:
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.xaxis.set_major_locator(MaxNLocator(4))
    return ax


def colorbar(fig, im, y, h, label):
    bar = fig.colorbar(im, cax=panel(fig, 6.06, y, 0.115, h, grid=False))
    bar.set_label(label, labelpad=4)
    bar.locator = MaxNLocator(5, steps=[1, 2, 3, 4, 5, 6, 8, 10])
    bar.update_ticks()
    bar.outline.set_visible(False)


def field_map(ax, values, dx, vmin, vmax, cmap, *, left, interpolation="hanning"):
    # Both spatial and reciprocal archives index x before y. A grid point is
    # the center of a pixel, including at the periodic origin.
    lx, ly = np.multiply(dx, values.shape)
    hx, hy = np.divide(dx, 2)
    im = ax.imshow(
        values.T,
        extent=(-hx, lx - hx, -hy, ly - hy),
        origin="lower",
        interpolation=interpolation,
        interpolation_stage="data",
        vmin=vmin,
        vmax=vmax,
        cmap=cmap,
    )
    ax.set_xlabel(r"$x$ (Å)")
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.tick_params(labelleft=left)
    if left:
        ax.set_ylabel(r"$y$ (Å)")
    return im


def defect_origin(points, shape, dx):
    """Choose a periodic cut away from the marked cores in both columns."""
    shift = []
    for coords, n, step in zip(points.T, shape, dx):
        if not len(coords):
            return (0, 0)
        edges = np.arange(n) - 0.5
        offset = edges[:, None] - coords / step
        clearance = abs((offset + n / 2) % n - n / 2).min(axis=1)
        shift.append(int(clearance.argmax()))
    return tuple(shift)


def comparison(report, data):
    model, rows = report["model"], report["sweep"]
    indices = [len(rows) - 1, 0]
    dx = np.array(model["dx"])
    shape = model["shape"]
    box = np.multiply(shape, dx)
    rho = abs(data["psi"][indices]) ** 2
    rho /= rho.mean(axis=(1, 2), keepdims=True)
    current = data["current_x"][indices]
    # Keep the grid-scale oscillations visible. These spectral samples are
    # not divergence-free face currents on a finite-volume grid.
    jmax = np.abs(current).max()
    coords = [data[f"centroids_{i}"] for i in indices]
    z = [data[f"coordination_{i}"] for i in indices]
    marked = np.concatenate([p[np.isin(n, (5, 7))] for p, n in zip(coords, z)])
    origin = defect_origin(marked, shape, dx)
    kx, ky = [np.fft.fftshift(np.fft.fftfreq(n, d)) * 2 * np.pi for n, d in zip(shape, dx)]
    hx, hy = np.pi / box
    extent = (kx[0] - hx, kx[-1] + hx, ky[0] - hy, ky[-1] + hy)
    log_s = np.log10(np.maximum(np.fft.fftshift(data["S_k"][indices], axes=(1, 2)), 1e-4))

    w = 2.43
    h = w * box[1] / box[0]
    bottom = 0.58
    middle = bottom + w + 0.92
    top = middle + h + 0.92
    fig = plt.figure(figsize=(WIDTH, top + h + 0.75))
    for col, i in enumerate(indices):
        x = 0.74 + col * 2.68
        row = rows[i]
        title = ("(a)  Annealed crystal", "(b)  Quenched slab")[col]
        ax = panel(fig, x, top, w, h, title, grid=False)
        density_map = field_map(
            ax,
            np.roll(rho[col], np.negative(origin), (0, 1)),
            dx,
            0,
            rho.max(),
            "viridis",
            left=not col,
        )
        points = (coords[col] - dx * origin + dx / 2) % box - dx / 2
        for count, marker, color in ((5, "^", "#E63628"), (7, "v", "#1256AE")):
            ax.plot(
                *points[z[col] == count].T,
                marker,
                ms=5,
                color=color,
                mec="white",
                mew=0.65,
                label=f"{count}-fold" if col else None,
            )
        title = rf"({'cd'[col]})  Current,  $f_{{s,x}} = {row['f_s_axes'][0]:.3f}$"
        ax = panel(fig, x, middle, w, h, title, grid=False)
        flow_map = field_map(
            ax,
            np.roll(current[col], np.negative(origin), (0, 1)),
            dx,
            -jmax,
            jmax,
            "RdBu_r",
            left=not col,
            interpolation="nearest",
        )
        title = rf"({'ef'[col]})  Scattering,  $h_6 = {row['h6']:.3f}$"
        ax = panel(fig, x, bottom, w, w, title, grid=False)
        spectrum = ax.imshow(
            log_s[col].T,
            origin="lower",
            extent=extent,
            interpolation="nearest",
            cmap="inferno",
            vmin=-4,
            vmax=np.ceil(log_s.max()),
        )
        ax.set(
            xlim=(-2.75, 2.75),
            ylim=(-2.75, 2.75),
            xticks=range(-2, 3),
            yticks=range(-2, 3),
            xlabel=r"$k_x$ (Å⁻¹)",
        )
        ax.tick_params(labelleft=not col)
        if not col:
            ax.set_ylabel(r"$k_y$ (Å⁻¹)")
    colorbar(fig, density_map, top, h, r"$\rho/\bar{\rho}$")
    colorbar(fig, flow_map, middle, h, r"$j_x^{\rm odd}/j_0$")
    colorbar(fig, spectrum, bottom, w, r"$\log_{10} S(\mathbf{k})$")
    y = 1 - 0.2 / fig.get_figheight()
    fig.text(0.74 / WIDTH, y, rf"$\bar{{\rho}}={model['rho_target']:.5f}$ Å⁻³", va="center")
    fig.legend(
        loc="center right",
        bbox_to_anchor=(5.95 / WIDTH, y),
        ncols=2,
        handlelength=1.0,
        markerscale=1.5,
    )

    caption = (
        "Structural order and superflow at the same mean density of "
        f"{model['rho_target']:.6g} Å⁻³. The left column uses a "
        f"{rows[-1]['quench_time_fs']:g} fs ramp and the right an instantaneous quench. "
        "(a) Annealed crystal and (b) quenched slab densities relative to the spatial mean. "
        "Red upright and blue inverted triangles locate fivefold and sevenfold sites, "
        "respectively. (c) Crystal and (d) quenched slab currents odd under opposite x twists of "
        f"±{model['twist_rad']:g} rad, divided by the rigid current at the mean density. "
        "The mean spectral current checks the directional twist stiffness. In (d) the "
        f"y-averaged current varies by {rows[0]['current_x_slice_range']:.3f} across x "
        f"against a mean of {current[1].mean():.3f}. This grid artifact precludes "
        "inferring local flow paths. Raw signed pixels retain grid-scale reversals. "
        f"Panels (a)–(d) use a common periodic origin at grid index {origin} to avoid "
        "cutting markers. Density uses Hann interpolation for display. "
        "(e) Crystal and (f) quenched slab density spectra on a common logarithmic scale. "
        "Each pixel represents one Fourier mode. The mean is removed and intensities "
        "below 10⁻⁴ take the lowest color. The sixfold anisotropy h₆ is evaluated "
        "within 10% of the peak radius and weighted by six times the smallest sector "
        "fraction. The effective number of modes (ΣS)²/ΣS² in the "
        f"1.7–2.3 Å⁻¹ annulus is {rows[-1]['ring_modes']:.1f} for the crystal and "
        f"{rows[0]['ring_modes']:.1f} for the quenched slab. The latter still has "
        f"mean local bond order {rows[0]['local_psi6']:.3f}."
    )
    return fig, caption


def peak_drift(ax, time, drift, color, style, label):
    peak = np.maximum.accumulate(abs(drift))
    ax.semilogy(time, np.where(peak > 0, peak, np.nan), color=color, ls=style, label=label)
    ax.yaxis.set_major_locator(LogLocator(numticks=5))
    ax.yaxis.set_minor_locator(NullLocator())


def column(rows, key):
    return np.array([row[key] for row in rows])


def quench_and_lifetime(report, data):
    sweep, lifetime = report["sweep"], report["lifetime"]
    fig = plt.figure(figsize=(WIDTH, 7.92))
    rate = panel(fig, 0.83, 5.62, 2.49, 1.57)
    rate.set_title("(a)  Quench sweep", weight="bold", loc="left", pad=28)
    t = column(sweep, "quench_time_fs")
    # Extend the square-root transform to the small margin left of the origin.
    rate.set_xscale(
        "function", functions=(lambda x: np.sign(x) * np.sqrt(abs(x)), lambda x: x * abs(x))
    )
    for i, (key, label, color, marker) in enumerate(
        (
            ("psi6", r"$|\Psi_6|$", BLUE, "o"),
            ("h6", r"$h_6$", PURPLE, "s"),
            ("defect_fraction", r"$z\ne 6$", RUST, "^"),
            ("f_s", r"$f_s$", TEAL, "D"),
        )
    ):
        rate.plot(
            t,
            column(sweep, key),
            marker=marker,
            ls=LINES[i],
            color=color,
            label=label,
            ms=6.8 if not i else 4.5,
            mfc="white" if not i else color,
            mec=color if not i else "white",
            mew=1 if not i else 0.5,
        )
    rate.set(
        xticks=t,
        xticklabels=[f"{x:g}" for x in t],
        yticks=np.linspace(0, 1, 5),
        ylim=(-0.04, 1.06),
        ylabel="Order or fraction",
        xlabel=r"Ramp time $\tau_Q$ (fs)",
    )
    rate.margins(x=0.06)
    rate.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1),
        ncols=4,
        handlelength=1,
        columnspacing=0.75,
        handletextpad=0.27,
        borderaxespad=0.15,
    )

    drift = panel(fig, 4.35, 5.62, 2.43, 1.57)
    drift.set_title("(b)  Conservation at 0 K", weight="bold", loc="left", pad=28)
    zero = lifetime[0]["samples"]
    time = column(zero, "time_fs") / 1000
    number = column(zero, "particle_number")
    energy = column(zero, "energy_per_atom_k") * number
    peak_drift(drift, time, energy / energy[0] - 1, RUST, "-", r"$|\Delta E/E_0|$")
    peak_drift(drift, time, number / number[0] - 1, BLUE, "--", r"$|\Delta N/N_0|$")
    drift.set_yticks([1e-16, 1e-14, 1e-12, 1e-10, 1e-8, 1e-6])
    drift.set_ylim(6e-17, 3e-6)
    drift.set(xlim=(0, time[-1]), xlabel="Time (ps)", ylabel="Peak relative drift")
    drift.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2, borderaxespad=0.15)

    metrics = (
        ("excess_k", "(c)  Excess energy", r"$\Delta E/N$ (K)"),
        ("psi6", "(d)  Global bond order", r"$|\Psi_6|$"),
        ("inherent_excess_k", "(e)  Energy after cooling", r"$\Delta E_{\rm min}/N$ (K)"),
        ("inherent_local_psi6", "(f)  Local order after cooling", r"$\langle|\psi_{6,j}|\rangle$"),
    )
    for j, (key, title, label) in enumerate(metrics):
        x, y = (0.83, 4.35)[j % 2], (2.80, 0.58)[j // 2]
        ax = panel(fig, x, y, (2.49, 2.43)[j % 2], 1.60, title)
        for i, (bath, color) in enumerate(zip(lifetime, (INK, BLUE, TEAL, RUST))):
            tau = bath["tau_relax_fs"]
            temp = bath["temperature_k"]
            name = f"{temp:g} K"
            if tau is not None:
                name += "\n" + rf"$\tau_{{\rm fit}}$ = {tau / 1000:.3g} ps"
            values = column(bath["samples"], key)
            ax.plot(time, values, color=color, ls=LINES[i], label=name)
        ax.set(xlim=(0, time[-1]), ylabel=label)
        ax.margins(y=0.12)
        if j < 2:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("Time (ps)")
    fig.legend(
        *ax.get_legend_handles_labels(),
        ncols=4,
        loc="center",
        bbox_to_anchor=(0.53, 4.92 / fig.get_figheight()),
        columnspacing=1.3,
    )

    caption = (
        "Density-ramp dependence and finite-time relaxation of the instantaneously quenched slab. "
        "(a) Global sixfold bond order (open blue circles), angular Bragg anisotropy "
        "(purple squares), fraction of droplets with coordination other than six "
        "(orange triangles) and twist superfluid fraction (teal diamonds). Lines join "
        "sampled ramp durations on a square-root time axis. Every ramp uses identical "
        "noise and a weak hexagonal seed. The trend is nonmonotonic. (b) Running maxima of "
        "absolute relative drifts in total energy (orange solid) and particle number "
        "(blue dashed) at 0 K. Exact zeros are omitted from the log scale. "
        "(c) Excess energy per atom above the annealed crystal in temperature units "
        "and (d) global bond order of the evolving fields. (e) Excess energy and "
        "(f) local bond order after fixed-number conjugate-gradient minimization of "
        "each snapshot. These cooled copies measure structural changes separately "
        "from thermal excitation and never feed back into the trajectory. A hot bath can "
        "raise the instantaneous energy in (c) while the cooled energy in (e) falls. "
        "The extrapolated time τ_fit is the inverse slope magnitude from a log-linear fit "
        "of (e) relative to its initial value, constrained through the origin. It is "
        "shown only for positive excess energies with a positive fitted rate and "
        "more than 1% net decay. The changes occur in a few discrete steps. The "
        "12 ps observation cannot establish a lifetime or exponential relaxation. "
        "In (c)–(f), dark solid lines denote free symplectic evolution. Dashed blue, "
        "dash-dotted teal and dotted orange lines denote successively warmer SPGPE baths."
    )
    return fig, caption


def surrogate(report, data):
    model, cs = report["model"], report["cslwm"]
    dx = model["dx"]
    box = np.multiply(model["shape"], dx)
    w = 1.60
    h = w * box[1] / box[0]
    fig = plt.figure(figsize=(WIDTH, 6.02 + h))
    t = data["cs_time_fs"] / 1000
    rho = data["cs_density"][:, -1] / data["cs_density"][0, 0].mean()
    for i, name in enumerate(NAMES):
        ax = panel(fig, 0.74 + i * 1.78, 5.66, w, h, f"({'abc'[i]})  {name}", grid=False)
        image = field_map(ax, rho[i], dx, 0, rho.max(), "viridis", left=not i)
        ax.xaxis.set_major_locator(MaxNLocator(3))
    colorbar(fig, image, 5.66, h, r"$\rho/\bar{\rho}_0$")

    radial = panel(fig, 0.75, 2.96, 2.56, 1.58, "(d)  Final roton spectrum")
    drift = panel(fig, 4.35, 2.96, 2.43, 1.58, "(e)  Particle conservation")
    radial.axvspan(1.7, 2.3, color="#E9F0F5", lw=0, zorder=-1)
    for i, (name, color) in enumerate(zip(NAMES, COLORS)):
        radial.plot(
            data["cs_k"],
            data["cs_radial_s"][i, -1],
            ls=LINES[i],
            lw=1.5,
            marker="o" if not i else None,
            mfc="none",
            ms=5,
            color=color,
            label=name,
        )
        peak_drift(drift, t, data["cs_norm_drift"][i], color, LINES[i], name)
    radial.set(xlabel=r"Wave number $k$ (Å⁻¹)", ylabel=r"$S(k)$", xlim=(1.15, 2.85))
    radial.set_ylim(bottom=-0.04 * radial.get_ylim()[1])
    drift.set(xlim=(0, t[-1]), xlabel="Time (ps)", ylabel=r"Peak $|\Delta N/N_0|$")
    drift.set_yticks([1e-16, 1e-12, 1e-8, 1e-4, 1])
    drift.set_ylim(2e-17, 2)
    fig.legend(
        *radial.get_legend_handles_labels(),
        ncols=3,
        loc="center",
        bbox_to_anchor=(0.52, 4.95 / fig.get_figheight()),
    )

    errors = panel(fig, 0.75, 0.65, 2.56, 1.29, "(f)  Rollout error")
    metrics = ("ring_relative_error", "angular_relative_error", "density_relative_error")
    for i, (method, label, marker, color) in enumerate(
        (
            ("cslwm", NAMES[1], "o", BLUE),
            ("baseline", NAMES[2], "^", RUST),
            ("frozen", "Frozen", "s", TEAL),
            ("macro_oracle", "Macro oracle", "D", PURPLE),
        )
    ):
        values = [cs[method][key] * 100 for key in metrics]
        errors.semilogy(
            np.arange(3) + (i - 1.5) * 0.15, values, marker, color=color, label=label, ms=5
        )
    fig.legend(
        *errors.get_legend_handles_labels(),
        loc="center",
        ncols=4,
        handlelength=1,
        bbox_to_anchor=(0.53, 2.31 / fig.get_figheight()),
    )
    errors.yaxis.set_major_locator(LogLocator(numticks=5))
    errors.yaxis.set_minor_locator(NullLocator())
    errors.set_xticks(range(3), ("Radial", "2D ring", "Density"))
    errors.set_ylabel("Relative error (%)")
    cpu = panel(fig, 4.35, 0.65, 2.43, 1.29, "(g)  CPU speedup")
    times = np.array([cs[name]["rollout_ms"] for name in (*METHODS, "macro_oracle")])
    speedup = times[0] / times
    bars = cpu.bar(range(4), speedup, color=(*COLORS, PURPLE), width=0.61)
    cpu.bar_label(bars, labels=[f"{v:.2f}×" for v in speedup], padding=2)
    labels = [f"{s}\n{v:.0f}" for s, v in zip(("Fine", "CS", "CNN", "Macro"), times)]
    cpu.set_xticks(range(4), labels)
    cpu.set_xlabel("Rollout time (ms)")
    cpu.set(ylabel="Speedup", ylim=(0, 1.25 * speedup.max()))
    for ax in (errors, cpu):
        ax.tick_params(axis="x", length=0, pad=6)

    caption = (
        "Prediction of a fresh acoustic phase perturbation of the same quenched state "
        f"(seed {cs['test_seed']}). Four amplitude-and-phase training movies share "
        "the first 48 fs of sample times. The test extends to 1536 fs. "
        f"Final densities at {t[-1]:g} ps from (a) the fine oracle, (b) CS-LWM and "
        "(c) the dissipative baseline share the initial mean density, color limits and "
        "Hann interpolation for display. Dark solid, dashed blue and dash-dotted orange "
        "curves respectively denote these methods. (d) Shell-averaged structure factor "
        "at the final time. Open circles mark the fine-oracle bins. Shading marks the "
        "roton band from 1.7 to 2.3 Å⁻¹. "
        "(e) Running maxima of absolute relative particle-number drift, evaluated "
        "in latent space for the two models. Logarithmic axes omit zero values. "
        "(f) Relative L² errors over the trajectory for the shell averages in the "
        "band, individual Fourier intensities in the same annulus and the full density. "
        "Controls include frozen initial density and a macro-step oracle. "
        f"Density errors are {100 * cs['cslwm']['density_relative_error']:.2g}% for CS-LWM, "
        f"{100 * cs['frozen']['density_relative_error']:.2g}% for frozen density and "
        f"{100 * cs['macro_oracle']['density_relative_error']:.2g}% for the macro oracle. "
        f"(g) Speedup over the fine oracle from medians of {cs['repeats']} single-thread "
        "complex128 CPU rollouts after warm-up including encoding and decoding, "
        "excluding training and diagnostics. CS denotes CS-LWM and CNN denotes the "
        f"dissipative baseline. The fine oracle uses {cs['dt_fs']:g} fs steps. "
        f"All other timed methods use {cs['dt_fs'] * cs['macro_factor']:g} fs steps. "
        f"At matched steps the macro oracle time divided by CS-LWM time is "
        f"{cs['matched_step_speedup']:.2f}×. All folded carriers are retained."
    )
    return fig, caption


def main():
    import torch

    sys.path.insert(0, str(ROOT / "benchmarks"))
    from verify_superglass_archive import verify

    torch.set_num_threads(1)
    report, arrays = verify(ROOT / "benchmarks")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    source = (
        "superglass_quench_benchmark.json, "
        f"superglass_quench_snapshots.npz (SHA-256 {report['sha256']})"
    )
    notes = [
        "# Structural disorder and relaxation in a 2D mean-field helium slab",
        "These figures use the verified [benchmark](../../benchmarks/superglass_quench_benchmark.json) "
        "and [snapshots](../../benchmarks/superglass_quench_snapshots.npz). "
        "Run python scripts/render_superglass_quench_results.py from the repository root "
        "to reproduce the 17.78 cm wide, 600 dpi figures with 10 pt text.",
        source,
        report["caveat"],
    ]
    figures = (
        ("vs_crystal", "Crystal and quenched slab", comparison),
        ("quench_and_lifetime", "Quench and relaxation", quench_and_lifetime),
        ("cslwm_surrogate", "CS-LWM superglass rollout", surrogate),
    )
    with mpl.rc_context(STYLE):
        for stem, title, draw in figures:
            fig, caption = draw(report, arrays)
            path = OUTPUT / f"superglass_{stem}.png"
            metadata = {"Source": source, "Description": caption + " " + report["caveat"]}
            fig.savefig(path, dpi=600, metadata=metadata)
            plt.close(fig)
            notes.extend((f"## [{title}]({path.name})", caption))
            print(path, flush=True)
    (OUTPUT / "superglass_quench_captions.md").write_text(
        "\n\n".join(notes) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
