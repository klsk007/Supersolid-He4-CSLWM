"""Render the three double-column figures from the verified vortex archive."""

import sys
from itertools import product
from pathlib import Path

import matplotlib as mpl
import numpy as np
import torch

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "supersolid_3d_vortex"
INK, NAVY, RED, TEAL = "#182f44", "#24598b", "#c24926", "#007970"
COLORS = (NAVY, RED, TEAL)
# Periodic cuts through empty faces in the last frame, in grid spacings.
FINAL_ORIGINS = ((4, 0, 8), (5, 0, 9))
LINES = ("-", (0, (4, 2)), (0, (4, 1.5, 1, 1.5)))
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
    "axes.edgecolor": "#485b6a",
    "xtick.color": INK,
    "ytick.color": INK,
    "legend.frameon": False,
    "axes.axisbelow": True,
}


def panel(fig, x, y, w, h, title=None):
    """Position panels in print inches, keeping the same margins in each figure."""
    width, height = fig.get_size_inches()
    ax = fig.add_axes([x / width, y / height, w / width, h / height])
    if title:
        ax.set_title(title, loc="left", weight="bold", pad=6)
    return ax


def curves(ax, time, values, ylabel, first=0):
    for i in range(first, len(values)):
        ax.plot(time, values[i], ls=LINES[i], lw=1.5, color=COLORS[i])
    ax.set(xlim=(0, time[-1]), ylabel=ylabel)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", lw=0.55, color="#d7e1e8")


def legend(fig, lines, labels, y):
    fig.legend(
        lines,
        labels,
        ncols=len(labels),
        loc="center",
        bbox_to_anchor=(0.5, y / fig.get_figheight()),
        handlelength=2.5,
        handletextpad=0.6,
        columnspacing=1.9,
    )


def dual_edges(psi, dx):
    """Draw each charged face as a dual edge, splitting it at a periodic seam."""
    from pxd_md_world.superfluid import plaquette_winding_3d

    segments = []
    for axis, winding in enumerate(plaquette_winding_3d(torch.from_numpy(psi))):
        index = np.argwhere(winding.numpy() != 0)
        end = index + 0.5
        start = end - np.eye(3)[axis]
        seam = index[:, axis] == 0
        start[seam, axis] = 0
        segments.append(np.stack((start, end), axis=1))
        tail = start[seam].copy()
        tail[:, axis] = psi.shape[axis]
        segments.append(np.stack((tail - np.eye(3)[axis] / 2, tail), axis=1))
    return np.concatenate(segments) * dx


def filaments(ax, psi, dx, background, color):
    """Orthographically project the same physical box in all four panels."""
    phi, theta = np.deg2rad([23, 17])
    horizontal = np.array([np.cos(phi), -np.sin(phi), 0])
    vertical = np.array([-np.sin(phi) * np.sin(theta), -np.cos(phi) * np.sin(theta), np.cos(theta)])
    projection = np.column_stack((horizontal, vertical))
    camera = np.cross(horizontal, vertical)
    size = np.multiply(psi.shape, dx)
    for corner in product((0, 1), repeat=3):
        for axis, bit in enumerate(corner):
            if bit:
                continue
            edge = np.array([corner, corner + np.eye(3)[axis]]) * size
            ax.plot(
                *(edge @ projection).T,
                color="#a1b1bf",
                ls="--" if not any(corner) else "-",
                lw=0.7,
                zorder=0,
            )
    if background is not None:
        # The BCC origin lies at half-grid coordinates. Compare voxel
        # averages so each plateau of eight near-equal samples gives one site.
        centered = (
            sum(np.roll(background, shift, axis=(0, 1, 2)) for shift in product((0, -1), repeat=3))
            / 8
        )
        maxima = centered > 1
        for axis in range(3):
            for shift in (-1, 1):
                maxima &= centered > np.roll(centered, shift, axis=axis)
        peaks = (np.argwhere(maxima) + 0.5) * dx
        ax.scatter(*(peaks @ projection).T, s=41, color="#cbd4dd", zorder=1)

    segments = dual_edges(psi, dx)
    # Depth shading makes projected crossings distinguishable. The data
    # retain all the bends in the measured grid paths without smoothing.
    depth = segments.mean(axis=1) @ camera / (size @ camera)
    layers = min(psi.shape)
    for layer in range(layers):
        mask = (depth * layers).astype(int) == layer
        projected = segments[mask] @ projection
        shade = np.array(mpl.colors.to_rgb(color))
        shade += (1 - shade) * 0.4 * (1 - layer / layers)
        # Place the halo behind adjacent layers to keep each line continuous.
        for stroke, width, order in (("white", 4.2, layer + 2), (shade, 2.6, layer + 3.5)):
            ax.add_collection(
                LineCollection(
                    projected, colors=[stroke], linewidths=width, capstyle="round", zorder=order
                )
            )
    for label, point, offset in zip(
        "xyz", size[:, None] * projection, [(10, 0), (-10, -3), (0, 9)]
    ):
        ax.annotate(
            label, point, xytext=offset, textcoords="offset points", ha="center", va="center"
        )
    ax.set_aspect("equal")
    ax.margins(x=0.09, y=0.08)
    ax.set_axis_off()


def reconnection(summary, arrays):
    fig = plt.figure(figsize=(7, 10.2))
    model = summary["reconnection"]
    t = arrays["reconnection_time_fs"] / 1000
    for row, phase in enumerate(("Uniform fluid", "Supersolid")):
        for col, index in enumerate((0, -1)):
            ax = panel(fig, 0.21 + 3.39 * col, 7.65 - 2.33 * row, 3.2, 2.08)
            letter = "abcd"[row * 2 + col]
            title = f"({letter}) {phase}  ·  {t[index]:g} ps"
            field = arrays["reconnection_fields"][row, index]
            background = arrays["reconnection_background"][row]
            if col:
                title += f"  ·  {model['final_components'][row]} loops"
                shift = -np.array(FINAL_ORIGINS[row])
                field = np.roll(field, shift, axis=(0, 1, 2))
                background = np.roll(background, shift, axis=(0, 1, 2))
            ax.set_title(title, weight="bold", pad=8)
            filaments(
                ax,
                field,
                model["dx"],
                background if row else None,
                COLORS[row],
            )

    metrics = [
        ("length", "(e) Vortex length", r"$L_\mathrm{v}$ (Å)"),
        ("separation", "(f) Filament separation", r"$d_{\min}$ (Å)"),
        ("bragg", "(g) Bragg intensity", r"$S_{\max}/N$"),
        ("core_density_ratio", "(h) Core environment", r"$\rho_{\rm bg}/\bar\rho$"),
        ("norm_drift", "(i) Number drift", r"$|\Delta N|/N_0$"),
        ("energy_drift", "(j) Energy drift", r"$|\Delta E|/|E_0|$"),
    ]
    for i, (key, title, ylabel) in enumerate(metrics):
        data = arrays[f"reconnection_{key}"]
        if key == "separation":
            # The numerical sentinel for fewer than two components is not
            # evidence of two distinct filaments touching at exactly d=0.
            resolved = (arrays["reconnection_components"] >= 2) & (
                arrays["reconnection_junctions"] == 0
            )
            data = np.where(resolved, data, np.nan)
        if key.endswith("_drift"):
            data = np.maximum.accumulate(np.abs(data), axis=1)
            exponent = int(np.floor(np.log10(data.max()))) if data.max() else 0
            data = data / 10**exponent
            title += rf"  ($\times 10^{{{exponent}}}$)"
        row, col = divmod(i, 2)
        ax = panel(fig, 0.76 + col * 3.48, 3.68 - 1.55 * row, 2.54, 0.99, title)
        curves(ax, t, data, ylabel)
        if key in ("separation", "length"):
            for event, color in zip(model["first_loop_fs"], COLORS):
                ax.axvline(event / 1000, color=color, lw=1, ls=":", zorder=1)
        if row == 2:
            ax.set_xlabel("Time (ps)")
        else:
            ax.tick_params(labelbottom=False)
        if not i:
            legend(fig, ax.lines[:2], ["Uniform fluid", "Supersolid"], 5.13)
    return fig


def extent(shape, dx):
    return [edge * d for n, d in zip(shape, dx) for edge in (-0.5, n - 0.5)]


def colorbar(fig, image, y, height, label):
    cb = fig.colorbar(image, cax=panel(fig, 6.36, y, 0.105, height))
    cb.ax.set_title(label, pad=7)
    cb.outline.set_visible(False)
    cb.ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))


def density_origin(winding):
    """Put each periodic cut in the largest gap between projected cores."""
    sites = np.argwhere(winding.any(axis=0)) + 0.5
    origin = []
    for n, positions in zip(winding.shape[1:], sites.T):
        x = np.sort(positions)
        gaps = np.diff(x, append=x[0] + n)
        j = gaps.argmax()
        origin.append(round(x[j] + gaps[j] / 2) % n)
    return np.array(origin)


def melting(summary, arrays):
    model = summary["melting"]
    shape, dx = model["shape"], model["dx"]
    lx, ly = np.multiply(shape, dx)
    counts = 2 * arrays["melting_pair_counts"]
    density = arrays["melting_vortex_density"]
    indices = [np.flatnonzero(counts == n)[0] for n in (0, 4, 16)]
    origin = density_origin(arrays["melting_winding"])
    winding = np.roll(arrays["melting_winding"], -origin, axis=(1, 2))
    fields = np.roll(arrays["melting_fields"][indices], -origin, axis=(1, 2))
    ratio = np.abs(fields) ** 2
    ratio /= ratio.mean(axis=(1, 2), keepdims=True)
    width = 1.7
    height = width * ly / lx
    fig = plt.figure(figsize=(7, 6.13 + height))
    order = panel(fig, 0.77, 3.79 + height, 5.86, 1.92, "(a) Placement sensitivity")
    for key, color, marker, label in [
        ("bragg_peak", NAVY, "o", r"$S_{\max}/N$"),
        ("h6", RED, "s", r"$h_6$"),
    ]:
        placements = arrays[f"melting_all_{key}"]
        order.fill_between(
            density, placements.min(0), placements.max(0), color=color, alpha=0.14, lw=0
        )
        order.plot(
            density,
            np.median(placements, axis=0),
            marker=marker,
            color=color,
            lw=1.5,
            ms=5,
            mec="white",
            mew=0.6,
            label=label,
        )
    order.axvline(1 / model["lattice_a"] ** 2, lw=1, ls="--", color=INK, label=r"$n_v=a^{-2}$")
    order.legend(ncols=3, loc="lower right", bbox_to_anchor=(1.03, 0.975), handlelength=1.65)
    order.set(
        ylim=(-0.025, 1.055),
        ylabel="Order parameter",
        xlabel=r"Vortex density $n_\mathrm{v}$ (Å$^{-2}$)",
    )
    order.spines[["right", "top"]].set_visible(False)
    order.grid(axis="y", lw=0.55, color="#d7e1e8")

    # Preserve the discrete Fourier pixels, with zero frequency centered.
    dk = 2 * np.pi / np.array([lx, ly])
    k_extent = [(edge - 0.5) * d for n, d in zip(shape, dk) for edge in (-(n // 2), (n + 1) // 2)]
    for i, case in enumerate(indices):
        x = 0.70 + 1.92 * i
        title = rf"$N_\mathrm{{v}} = {counts[case]}$"
        real = panel(fig, x, 2.98, width, height, f"({'bcd'[i]}) {title}")
        image = real.imshow(
            ratio[i].T,
            origin="lower",
            extent=extent(shape, dx),
            cmap="magma",
            vmin=0,
            vmax=ratio.max(),
            interpolation="bilinear",
        )
        for sign, marker in [(1, "+"), (-1, "_")]:
            coords = (np.argwhere(winding[case] == sign) + 0.5) * dx
            real.plot(*coords.T, "o", ms=8.5, mec="white", mew=0.65, mfc=INK)
            real.plot(*coords.T, marker, ms=5.2, mew=1.1, color="white")
        real.set_xlabel("x (Å)")
        real.xaxis.set_major_locator(MaxNLocator(nbins=3))
        real.yaxis.set_major_locator(MaxNLocator(nbins=3))
        spectral = panel(fig, x, 0.57, width, width, f"({'efg'[i]}) {title}")
        power = np.fft.fftshift(arrays["melting_structure"][case])
        structure = spectral.imshow(
            np.log10(power.T.clip(min=1e-5)),
            origin="lower",
            extent=k_extent,
            interpolation="nearest",
            cmap="viridis",
            vmin=-5,
            vmax=0,
        )
        ticks = [-4, -2, 0, 2, 4]
        spectral.set(
            xlim=(-4.5, 4.5),
            ylim=(-4.5, 4.5),
            xticks=ticks,
            yticks=ticks,
            xlabel=r"$k_x$ (Å$^{-1}$)",
        )
        if i:
            real.tick_params(labelleft=False)
            spectral.tick_params(labelleft=False)
        else:
            real.set_ylabel("y (Å)")
            spectral.set_ylabel(r"$k_y$ (Å$^{-1}$)")
    colorbar(fig, image, 2.98, height, r"$\rho/\bar\rho$")
    colorbar(fig, structure, 0.57, width, r"$\log_{10}(S/N)$")
    return fig


def acceleration(summary, arrays):
    fig = plt.figure(figsize=(7, 7.48))
    model = summary["cslwm"]
    names = ["Fine oracle", "CS-LWM", "Dissipative"]
    rho = np.abs(arrays["cslwm_final_fields"]) ** 2 / model["rho_ss"]
    z = np.unravel_index(rho[0].argmax(), rho[0].shape)[2]
    for i, name in enumerate(names):
        ax = panel(fig, 0.66 + 1.93 * i, 5.32, 1.71, 1.71, f"({'abc'[i]}) {name}")
        image = ax.imshow(
            rho[i, :, :, z].T,
            origin="lower",
            extent=extent(model["shape"][:2], model["dx"][:2]),
            cmap="magma",
            interpolation="bilinear",
            vmin=0,
            vmax=rho[:, :, :, z].max(),
        )
        ax.set_xlabel("x (Å)")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        if not i:
            ax.set_ylabel("y (Å)")
        else:
            ax.tick_params(labelleft=False)
    colorbar(fig, image, 5.32, 1.71, r"$\rho/\bar\rho$")

    t = arrays["cslwm_time_fs"] / 1000
    bragg = panel(fig, 0.78, 2.79, 2.49, 1.47, "(d) Bragg intensity")
    curves(bragg, t, arrays["cslwm_bragg"], r"$S_{\max}/N$")
    legend(fig, bragg.lines, names, 4.64)
    drift = panel(fig, 4.27, 2.79, 2.49, 1.47, "(e) Particle-number drift")
    peak = np.maximum.accumulate(np.abs(arrays["cslwm_norm_drift"]), axis=1)
    curves(drift, t, peak, r"Peak $|\Delta N|/N_0$")
    drift.set_yscale("symlog", linthresh=1e-16)
    drift.set(ylim=(0, max(1, peak.max() * 1.5)), yticks=[1e-15, 1e-10, 1e-5, 1])
    field = panel(fig, 0.78, 0.61, 2.49, 1.40, "(f) Field error")
    curves(field, t, arrays["cslwm_field_rrmse"], "Relative RMSE", first=1)
    for ax in (bragg, drift, field):
        ax.set_xlabel("Time (ps)")

    ax = panel(fig, 4.27, 0.61, 2.49, 1.40, "(g) CPU rollout")
    times = np.insert(
        np.median(arrays["cslwm_rollout_ms"], axis=1),
        1,
        np.median(arrays["cslwm_macro_oracle_ms"]),
    )
    speeds = times[0] / times
    bars = ax.bar(np.arange(4), speeds, color=[NAVY, "#738695", RED, TEAL], width=0.65)
    ax.bar_label(bars, labels=[f"{v:.2f}×" for v in speeds], padding=3, weight="bold", fontsize=9)
    labels = [f"{name}\n{ms:.3g}" for name, ms in zip(("2 fs", "8 fs", "CS-LWM", "CNN"), times)]
    ax.set_xticks(np.arange(4), labels, fontsize=9)
    ax.set(ylim=(0, speeds.max() * 1.27), ylabel="Speedup")
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(axis="x", length=0, pad=5)
    ax.grid(axis="y", lw=0.55, color="#d7e1e8")
    return fig


def captions(summary, arrays):
    rec = summary["reconnection"]
    sf, ss = np.array(rec["first_loop_fs"]) / 1000
    ref_sf, ref_ss = np.array(summary["mesh_control"]["first_loop_fs"]) / 1000
    box = rec["shape"][0] * rec["dx"][0]
    slab = summary["melting"]
    x, y = density_origin(arrays["melting_winding"]) * slab["dx"]
    time = arrays["cslwm_time_fs"][-1] / 1000
    oracle = abs(arrays["cslwm_final_fields"][0]) ** 2
    z = np.unravel_index(oracle.argmax(), oracle.shape)[2] * summary["cslwm"]["dx"][2]
    repeats = arrays["cslwm_rollout_ms"].shape[1]
    model = summary["cslwm"]
    ratio = model["macro_oracle_median_ms"] / model["median_ms"][1]
    fine_ms, cs_ms = arrays["cslwm_rollout_ms"][:2]
    return f"""# Supersolid vortex figures

These finite periodic cells use a single-order-parameter, nonlocal mean-field
model of ⁴He. The seeded coherent BCC crystal is a local solution.
[Many-body path-integral Monte Carlo](https://doi.org/10.1103/PhysRevLett.96.105301)
finds an insulating ideal hcp ⁴He crystal. All peaks here refer to the largest
nonzero coherent density power |FFT(ρ)ₖ/FFT(ρ)₀|². Core scattering contributes
even in the fluid. The calculations use different bulk quartic coefficients
for release, crowding and prediction (0.85, 1.0 and 0.18 eV Å⁹, respectively).

All figures use the verified [benchmark report](../../benchmarks/supersolid_3d_vortex_benchmark.json)
and [snapshot archive](../../benchmarks/supersolid_3d_vortex_snapshots.npz).
Run python scripts/render_supersolid_3d_vortex_results.py from the repository
root to reproduce the 17.78 cm wide, 600 dpi PNG files. Each PNG records
the archive SHA-256 digest in its Source metadata.

## [Vortex dynamics in a fluid and a crystal](supersolid_3d_vortex_reconnection.png)

Two orthogonal, neutral vortex pairs evolve freely in a {box:.3f} Å periodic cube.
(a,b) Initial and final filaments in the uniform fluid. (c,d) Corresponding
supersolid filaments. To keep each closed loop in one piece, panels (b,d)
shift the periodic origin to grid indices {FINAL_ORIGINS[0]} and
{FINAL_ORIGINS[1]}, respectively. Gray points mark maxima of the vortex-free density
averaged at voxel centers. Each segment connects the centers of the
two voxels sharing a face with unit phase winding. Nearer segments appear
darker. A crossing in projection alone cannot establish reconnection.
(e) Total length along these grid edges. (f) Minimum periodic distance between
interpolated crossings on distinct connected filaments. A gap marks unresolved
junctions or fewer than two components. Dotted lines in (e,f) mark the first sample
with only closed loops of zero net winding and no unresolved junctions,
at {sf:g} ps in the fluid and {ss:g} ps in the crystal. The sampling interval
is {arrays["reconnection_time_fs"][1]:g} fs. (g) Largest nonzero structure-factor peak per
particle. (h) Vortex-free background density sampled at the core positions,
averaged over crossings and divided by the spatial mean. (i,j) Running maxima
of absolute relative changes in particle number and energy from release.
Blue solid curves denote the uniform fluid and red dashed curves the supersolid.
At fixed box size and matched offset the same criterion on a 36³ grid gives
{ref_sf:g} and {ref_ss:g} ps, respectively, compared with the plotted 24³ grid.
Both the graph resolution and the fixed-iteration preparation depend on the mesh.
The mean densities differ by a factor of 1.83. The delay and low background
density alone do not establish a pinning mechanism or a continuum event time.

## [Vortex crowding in a crystalline slab](supersolid_vortex_induced_melting.png)

Fixed-phase relaxation measures the loss of order as neutral pairs are added.
(a) Blue circles show the largest nonzero structure-factor peak per particle.
Red squares show the magnitude of the sixth angular moment on the dominant
reciprocal shell weighted by six times the weakest sector's intensity fraction.
Lines connect medians over eight nested placement sequences. Shading spans
the minimum to maximum at each count. Both metrics decrease strictly for
{slab["both_monotone"]} of the eight sequences. The dashed guide marks the density at which
the nominal vortex spacing equals the lattice constant of {slab["lattice_a"]:.3f} Å.
The finite-cell crossover does not locate a thermodynamic phase boundary.
(b–d) Seed 0 density divided by its mean with 0, 4 and 16 vortices. Plus and minus
signs mark plaquettes of winding +1 and −1. All three maps use a common
periodic origin ({x:.3f}, {y:.3f}) Å in the archived coordinates to keep markers
away from the edges. (e–g) Corresponding Fourier intensities per particle
on a common log₁₀ scale, with the zero mode removed and values below 10⁻⁵
shown at the color minimum. Real-space density images use bilinear interpolation.

## [Accuracy and CPU speed of 3D rollouts](supersolid_3d_cslwm_acceleration.png)

One fresh acoustic perturbation and phase (seed {model["settings"]["evaluation_seed"]})
test short-time prediction on the training vortex geometry. Four training
trajectories each span 32 fs. Neither the density nor the geometry is held out.
(a–c) Fine oracle, CS-LWM and dissipative baseline densities at {time:g} ps
relative to the initial mean. All maps use the same bilinear interpolation,
color scale and xy plane through the final oracle maximum at z = {z:.3f} Å.
(d) Largest nonzero structure-factor peak per particle. (e) Running maximum
of absolute relative particle-number drift in the full fields, with a linear
scale below 10⁻¹⁶. (f) Complex-field RMS error divided by the oracle RMS
amplitude at each time, without fitting a phase shift. Blue solid, red dashed
and teal dash-dotted curves denote the oracle, CS-LWM and dissipative baseline.
(g) Median fine-oracle time divided by each median rollout time. The first
two bars use direct oracle steps of 2 and 8 fs. CS-LWM and the unconstrained
CNN both use 8 fs. Numbers beneath the labels are milliseconds, medians of
{repeats} rotating-order, single-thread CPU runs in double precision after warm-up.
The 2 fs solver spans {fine_ms.min():.3g}–{fine_ms.max():.3g} ms and CS-LWM
spans {cs_ms.min():.3g}–{cs_ms.max():.3g} ms on this shared host.
All methods return every 8 fs frame. Timings include encoding and decoding
and exclude training and diagnostics. The fold keeps eight complex channels
per coarse voxel, preserving the total number of complex values.
CS-LWM runs {model["speedup"]:.2f}× faster than the fine solver and {ratio:.2f}×
faster than the 8 fs oracle. The latter reaches relative RMS error
{model["macro_oracle_relative_rmse"]:.3g} versus {model["relative_rmse"][1]:.3g}
for CS-LWM across all frames. These speedups compare equal physical durations
at different accuracies.
"""


def main():
    sys.path.insert(0, str(ROOT / "benchmarks"))
    from verify_supersolid_3d_vortex_archive import verify

    summary, arrays = verify()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    figures = {
        "3d_vortex_reconnection": reconnection,
        "vortex_induced_melting": melting,
        "3d_cslwm_acceleration": acceleration,
    }
    description = captions(summary, arrays)
    intro, *sections = description.split("\n## ")
    with mpl.rc_context(STYLE):
        for (name, draw), section in zip(figures.items(), sections, strict=True):
            fig = draw(summary, arrays)
            path = OUTPUT / f"supersolid_{name}.png"
            fig.savefig(
                path,
                dpi=600,
                facecolor="white",
                metadata={"Source": summary["sha256"], "Description": intro + "\n## " + section},
            )
            plt.close(fig)
            print(path, flush=True)
    path = OUTPUT / "supersolid_3d_vortex_captions.md"
    path.write_text(description, encoding="utf-8")


if __name__ == "__main__":
    main()
