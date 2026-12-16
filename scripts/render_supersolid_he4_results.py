"""Verify the saved pressure sweep and render the figures without rerunning the solver.

Run python scripts/render_supersolid_he4_results.py from the repository root.
The PNG Description fields contain full captions and Source identifies both input files.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from verify_supersolid_archive import verify  # noqa: E402

REPORT = "supersolid_he4_benchmark.json"
SNAPS = "supersolid_he4_snapshots.npz"
INK, GRAY, GRID = "#142D43", "#475F72", "#D5E0E7"
TEAL, RUST, BLUE, PURPLE = "#007771", "#BB461D", "#2358A7", "#7247A5"
STYLE = {
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": 10,
    "axes.titlesize": 10,
    "axes.labelsize": 10,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": GRAY,
    "ytick.color": GRAY,
    "axes.edgecolor": "#99AEBE",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.linewidth": 0.8,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "legend.frameon": False,
    "legend.columnspacing": 1.2,
    "legend.handletextpad": 0.45,
    "legend.handlelength": 1.8,
}


def column(rows, key):
    return np.array([row[key] for row in rows])


def heading(fig, y, title, note=""):
    fig.text(0.025, y, title, weight="bold", va="center")
    fig.text(0.975, y, note, ha="right", va="center", color=GRAY)


def panel(fig, y, height):
    ax = fig.add_axes([0.12, y, 0.845, height])
    ax.grid(axis="y", color=GRID, lw=0.55)
    return ax


def save(fig, out, name, report, caption):
    fig.add_artist(
        mpl.lines.Line2D([0.025, 0.975], [0.079, 0.079], transform=fig.transFigure, color=GRID)
    )
    fig.text(
        0.025,
        0.041,
        "Finite periodic mean-field slab. PIMC finds no bulk flow in perfect hcp ⁴He.\n"
        "Pressures are relative to the uniform model fluid at the reference density.",
        va="center",
        color=GRAY,
        linespacing=1.4,
    )
    fig.savefig(
        out / f"supersolid_{name}.png",
        dpi=600,
        metadata={
            "Description": caption + " " + report["caveat"],
            "Source": REPORT + ", " + SNAPS + " SHA-256 " + report["snapshots_sha256"],
        },
    )
    plt.close(fig)


def phase_diagram(report, data, out):
    rows = report["sweep"]
    pu = column(rows, "uniform_pressure_bar")
    pc = report["critical"]["pressure_bar"]
    fig = plt.figure(figsize=(17.78 / 2.54, 8.45))
    heading(fig, 0.973, "(a)  Uniform liquid spectrum", rf"Uniform spinodal $P_c$ = {pc:.2f} bar")
    a = panel(fig, 0.675, 0.22)
    k = data["k"]
    # Show only real branches up to the spinodal. The gap markers use the refined minima.
    stable = np.flatnonzero(~column(rows, "unstable"))
    for i, color, style in zip(
        stable[np.linspace(0, len(stable) - 1, 4).round().astype(int)],
        (INK, BLUE, TEAL, RUST),
        ("-", "--", "-.", "-"),
    ):
        a.plot(k, data["dispersion_k"][i], style, color=color, lw=1.65, label=f"{pu[i]:.1f} bar")
        a.plot(rows[i]["k_rot"], rows[i]["roton_gap_k"], "o", color=color, ms=4.5)
    a.set(
        xlim=(0, 2.32),
        ylim=(0, 17),
        xlabel=r"Wave number $k$ (Å⁻¹)",
        ylabel=r"$E_{\rm Bog}/k_{\rm B}$ (K)",
    )
    a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4)

    heading(fig, 0.572, "(b)  Relaxation at fixed density", "Deep solid below $f_s=0.10$")
    b = panel(fig, 0.329, 0.164)
    p = panel(fig, 0.16, 0.14)
    deep = next(i for i, row in enumerate(rows) if row["phase"] == "deep_solid")
    boundary = (pu[deep - 1] + pu[deep]) / 2
    right = pu[-1] * 1.04
    ticks = [x for x in (0, 5, pc, 30, 60, 100, 150, 200, 270, 350, 450) if x < right]
    # The uniform pressure indexes a fixed-density sweep uniquely. Relaxation can lower
    # the pressure discontinuously, so show that pressure on a separate, aligned axis.
    for ax in (b, p):
        ax.set_xscale("function", functions=(np.sqrt, np.square))
        ax.set_xticks(ticks, [r"$P_c$" if x == pc else str(x) for x in ticks])
        ax.set_xlim(0, right)
        for start, end, color in (
            (0, pc, "#E6F0FA"),
            (pc, boundary, "#DEF3EB"),
            (boundary, right, "#FAEBDF"),
        ):
            ax.axvspan(start, end, color=color, lw=0, zorder=-2)
        ax.axvline(pc, color=GRAY, ls=":", lw=1)
    b.tick_params(axis="x", labelbottom=False)
    for key, label, color, marker, style in (
        ("leggett", "Leggett bound", PURPLE, "s", "--"),
        ("f_s", r"$f_s$", TEAL, "o", "-"),
        ("contrast", r"Contrast $\mathcal{C}$", RUST, "^", "-."),
        ("bragg_peak", r"$S_{\rm max}/N$", BLUE, "D", "-"),
    ):
        b.plot(
            pu,
            column(rows, key),
            ls=style,
            marker=marker,
            color=color,
            label=label,
            ms=4,
            lw=1.45,
            mfc="white",
            clip_on=False,
        )
    b.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=4)
    b.set(ylim=(-0.06, 1.1), ylabel="Fraction or intensity")
    for left, end, label in (
        (0, pc, "Uniform SF"),
        (pc, boundary, "Supersolid"),
        (boundary, right, "Deep solid"),
    ):
        mid = ((left**0.5 + end**0.5) / 2) ** 2
        b.text(mid, 0.78, label, ha="center", va="center", weight="bold")
    pr = column(rows, "pressure_bar")
    p.axhline(0, color=GRAY, lw=0.7)
    p.plot(pu, pr, "o-", ms=3.6, lw=1.4, color=INK, clip_on=False)
    p.set(
        xlabel=r"Uniform pressure $P_{\rm u}$ (bar, square-root scale)",
        ylabel=r"$P_{\rm relaxed}$ (bar)",
        ylim=(pr.min() - 10, pr.max() * 1.08),
    )
    p.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    low = pr.argmin()
    p.annotate(
        f"Minimum {pr[low]:.1f} bar".replace("-", "−"),
        (pu[low], pr[low]),
        xytext=(0.28, 0.55),
        textcoords="axes fraction",
        arrowprops={"arrowstyle": "->", "color": GRAY, "shrinkB": 4},
        color=GRAY,
    )
    save(
        fig,
        out,
        "phase_diagram",
        report,
        "Pressure-driven roton softening in the mean-field density functional. "
        "(a) Excitation energies above the uniform state. Dots mark the roton minima "
        "at the indicated pressures. Pc marks the uniform instability. "
        "(b) Purple squares show the Leggett bound, teal circles the twist "
        "response, orange triangles the density contrast and blue diamonds the normalized "
        "Bragg intensity. Navy circles give the pressure after relaxation at fixed density. "
        "The horizontal coordinate is the initial uniform pressure on a square-root scale. "
        "Blue, green and orange shading separate the uniform, supersolid and deep crystal "
        "branches at Pc and at the midpoint between samples straddling fs = 0.10. "
        "Lines between sampled states guide the eye.",
    )


def gallery(report, data, out):
    rows = report["sweep"]
    first = next(i for i, row in enumerate(rows) if row["phase"] == "supersolid")
    indices = [0, first, len(rows) - 1]
    rho = data["rho"][indices]
    density = rho / rho.mean(axis=(1, 2), keepdims=True)
    current = data["current_x"][indices]
    log_s = np.log10(np.maximum(np.fft.fftshift(data["S_k"][indices], axes=(1, 2)), 1e-6))
    dx, dy = report["model"]["dx"]
    nx, ny = report["model"]["shape"]
    lx, ly = nx * dx, ny * dy
    # Center each FFT bin on its physical wavevector, including on even grids.
    kx = np.fft.fftshift(np.fft.fftfreq(nx, dx)) * 2 * np.pi
    ky = np.fft.fftshift(np.fft.fftfreq(ny, dy)) * 2 * np.pi
    reciprocal = (kx[0] - np.pi / lx, kx[-1] + np.pi / lx, ky[0] - np.pi / ly, ky[-1] + np.pi / ly)
    space = (-dx / 2, lx - dx / 2, -dy / 2, ly - dy / 2)
    fig = plt.figure(figsize=(17.78 / 2.54, 8.75))
    columns = (
        (density, r"Density $\rho/\bar{\rho}$", "viridis", 0, np.ceil(density.max())),
        (current, r"Current $j_x^{\rm odd}/j_0$", "magma", min(current.min(), 0), current.max()),
        (log_s, r"Bragg peaks $\log_{10} S$", "inferno", -6, np.ceil(log_s.max())),
    )
    for j, (index, title, y) in enumerate(
        zip(
            indices,
            ("(a)  Uniform superfluid", "(b)  Supersolid", "(c)  Deep solid"),
            (0.654, 0.419, 0.184),
        )
    ):
        item = rows[index]
        pr = round(item["pressure_bar"], 1) or 0.0
        heading(
            fig,
            y + 0.205,
            title,
            rf"$P_{{\rm u}}$ = {item['uniform_pressure_bar']:.1f} bar"
            rf"     $P_{{\rm relaxed}} = {pr:.1f}$ bar"
            rf"     $f_s$ = {item['f_s']:.3f}",
        )
        for i, (field, label, cmap, low, high) in enumerate(columns):
            x = (0.098, 0.393, 0.728)[i]
            ax = fig.add_axes([x, y, 0.255, 0.177])
            spectral = i == 2
            im = ax.imshow(
                field[j].T,
                origin="lower",
                cmap=cmap,
                vmin=low,
                vmax=high,
                extent=reciprocal if spectral else space,
                interpolation="nearest" if spectral else "hanning",
                interpolation_stage="data",
            )
            if spectral:
                ax.set(xlim=(-2.7, 2.7), ylim=(-2.7, 2.7), ylabel=r"$k_y$ (Å⁻¹)")
                if j:
                    ax.add_patch(
                        plt.Circle(
                            (0, 0),
                            item["k_peak"],
                            fill=False,
                            color="white",
                            lw=0.7,
                            ls=(0, (2, 4)),
                            alpha=0.65,
                        )
                    )
            if i == 0:
                ax.set_ylabel(r"$y$ (Å)")
            if j == 2:
                ax.set_xlabel(r"$k_x$ (Å⁻¹)" if spectral else r"$x$ (Å)")
            ax.tick_params(bottom=j == 2, labelbottom=j == 2, left=i != 1, labelleft=i != 1)
            if j == 0:
                bar = fig.colorbar(
                    im, cax=fig.add_axes([x, 0.922, 0.255, 0.016]), orientation="horizontal"
                )
                bar.ax.set_title(label, pad=8)
                bar.outline.set_visible(False)
                bar.locator = mpl.ticker.MaxNLocator(4)
                bar.update_ticks()
    fig.text(
        0.5,
        0.102,
        r"$j_x^{\rm odd} = [j_x(+\theta)-j_x(-\theta)]/2$"
        rf"      $\theta = {report['model']['twist_rad']:g}$ rad"
        r"      $j_0=\bar{\rho}\,\hbar\theta/(m_4L_x)$",
        ha="center",
        color=GRAY,
    )
    save(
        fig,
        out,
        "states_gallery",
        report,
        "Density, transport and crystalline order in three periodic states. "
        "(a) Uniform superfluid at saturation. (b) First supersolid sample. "
        "(c) Highest-density crystal. Pu and Prelaxed denote pressures before and after "
        "relaxation at the same density. Each color scale is shared by the three rows. "
        "Left and middle show the relative density and odd current response "
        "[jx(+θ) − jx(−θ)] / (2 j0) with Hanning interpolation for display. Right shows "
        "the discrete structure factor in reciprocal space on a log10 scale floored at −6. "
        "Dotted circles mark the measured peak radius.",
    )


def dynamics(report, out):
    fig = plt.figure(figsize=(17.78 / 2.54, 8.8))
    stability, quench, thermal = (report[key] for key in ("stability", "quench", "thermal"))
    ref = report["sweep"][report["representative_index"]]
    heading(
        fig,
        0.974,
        "(a)  Supersolid stability",
        rf"$P_{{\rm relaxed}}$ = {ref['pressure_bar']:.1f} bar"
        rf"      $\mathcal{{C}}_0$ = {stability[0]['contrast']:.5f}",
    )
    a = panel(fig, 0.75, 0.16)
    time = column(stability, "time_fs") / 1000
    for key, label, color in (
        ("particle_number", "Particle number", BLUE),
        ("energy_ev", "Energy", TEAL),
        ("contrast", "Contrast", RUST),
    ):
        value = column(stability, key)
        drift = abs((value - value[0]) / value[0])
        a.semilogy(
            time, np.where(drift > 0, drift, np.nan), ".-", lw=1.2, ms=3, color=color, label=label
        )
    a.set(xlim=(0, time[-1]), xlabel="Time (ps)", ylabel="Relative drift")
    a.yaxis.set_major_locator(mpl.ticker.LogLocator(numticks=5))
    a.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    heading(
        fig,
        0.667,
        "(b)  Density quench",
        rf"Uniform state at $P_{{\rm u}}$ = {ref['uniform_pressure_bar']:.1f} bar",
    )
    b = panel(fig, 0.443, 0.16)
    time = column(quench, "time_fs") / 1000
    b.semilogy(time, column(quench, "contrast"), color=RUST, label=r"Contrast $\mathcal{C}$")
    b.semilogy(time, column(quench, "bragg_peak"), color=BLUE, label=r"Bragg peak $S_{\rm max}/N$")
    b.semilogy(time, column(quench, "h6"), color=PURPLE, lw=1.0, label=r"Sixfold $h_6$")
    b.set(xlim=(0, time[-1]), xlabel="Time (ps)", ylabel="Order parameters")
    b.yaxis.set_major_locator(mpl.ticker.LogLocator(numticks=5))
    b.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    run = report["protocols"]["thermal"]
    duration = run["steps"] * run["dt_fs"] / 1000
    heading(
        fig,
        0.36,
        "(c)  SPGPE thermal disorder",
        f"Mean over the final 20% of each {duration:g} ps run",
    )
    c = panel(fig, 0.157, 0.14)
    temperature = column(thermal, "temperature_k")
    c.plot(temperature, column(thermal, "coherence"), "o-", color=TEAL, label="Zero-mode share")
    c.plot(
        temperature,
        column(thermal, "particle_number") / ref["particle_number"],
        "^:",
        color=PURPLE,
        label=r"$N/N_0$",
    )
    c.plot(
        temperature,
        column(thermal, "bragg_peak"),
        "D--",
        color=BLUE,
        label=r"Bragg peak $S_{\rm max}/N$",
    )
    c.set(
        xticks=temperature, xlabel="Bath temperature (K)", ylabel="Order parameters", ylim=(0, None)
    )
    for ax in (a, b, c):
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=3)
    save(
        fig,
        out,
        "dynamics_and_melting",
        report,
        "Supersolid stability, quench and thermal response. (a) Absolute relative changes "
        "from the initial number (blue), energy (teal) and contrast (orange) under "
        "Strang evolution. Logarithmic axis omits exact zeros. (b) Density contrast "
        "(orange), normalized Bragg peak (blue) and sixfold score (purple) after a density "
        "quench. Strong modulation coexists with weak final sixfold order. (c) Thermal "
        "degradation of the zero-mode occupation fraction |mean ψ|² / mean |ψ|² "
        "(teal circles) and normalized Bragg peak (blue diamonds). Purple triangles show "
        "particle exchange with the bath. Each temperature uses one noise history. Lines between bath "
        "temperatures guide the eye. The SPGPE response uses the final fifth of each run "
        "and extrapolates the damping law above the lambda temperature.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "benchmarks")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "supersolid_he4")
    args = parser.parse_args()
    report = verify(args.input_dir)
    snapshots = args.input_dir / SNAPS
    args.output_dir.mkdir(exist_ok=True, parents=True)
    with np.load(snapshots, allow_pickle=False) as data, mpl.rc_context(STYLE):
        phase_diagram(report, data, args.output_dir)
        gallery(report, data, args.output_dir)
        dynamics(report, args.output_dir)


if __name__ == "__main__":
    main()
