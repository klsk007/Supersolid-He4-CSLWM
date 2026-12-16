# Supersolid vortex figures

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

Two orthogonal, neutral vortex pairs evolve freely in a 13.329 Å periodic cube.
(a,b) Initial and final filaments in the uniform fluid. (c,d) Corresponding
supersolid filaments. To keep each closed loop in one piece, panels (b,d)
shift the periodic origin to grid indices (4, 0, 8) and
(5, 0, 9), respectively. Gray points mark maxima of the vortex-free density
averaged at voxel centers. Each segment connects the centers of the
two voxels sharing a face with unit phase winding. Nearer segments appear
darker. A crossing in projection alone cannot establish reconnection.
(e) Total length along these grid edges. (f) Minimum periodic distance between
interpolated crossings on distinct connected filaments. A gap marks unresolved
junctions or fewer than two components. Dotted lines in (e,f) mark the first sample
with only closed loops of zero net winding and no unresolved junctions,
at 1.59 ps in the fluid and 1.92 ps in the crystal. The sampling interval
is 30 fs. (g) Largest nonzero structure-factor peak per
particle. (h) Vortex-free background density sampled at the core positions,
averaged over crossings and divided by the spatial mean. (i,j) Running maxima
of absolute relative changes in particle number and energy from release.
Blue solid curves denote the uniform fluid and red dashed curves the supersolid.
At fixed box size and matched offset the same criterion on a 36³ grid gives
1.77 and 1.95 ps, respectively, compared with the plotted 24³ grid.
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
2 of the eight sequences. The dashed guide marks the density at which
the nominal vortex spacing equals the lattice constant of 3.628 Å.
The finite-cell crossover does not locate a thermodynamic phase boundary.
(b–d) Seed 0 density divided by its mean with 0, 4 and 16 vortices. Plus and minus
signs mark plaquettes of winding +1 and −1. All three maps use a common
periodic origin (3.401, 10.865) Å in the archived coordinates to keep markers
away from the edges. (e–g) Corresponding Fourier intensities per particle
on a common log₁₀ scale, with the zero mode removed and values below 10⁻⁵
shown at the color minimum. Real-space density images use bilinear interpolation.

## [Accuracy and CPU speed of 3D rollouts](supersolid_3d_cslwm_acceleration.png)

One fresh acoustic perturbation and phase (seed 1047)
test short-time prediction on the training vortex geometry. Four training
trajectories each span 32 fs. Neither the density nor the geometry is held out.
(a–c) Fine oracle, CS-LWM and dissipative baseline densities at 0.256 ps
relative to the initial mean. All maps use the same bilinear interpolation,
color scale and xy plane through the final oracle maximum at z = 6.664 Å.
(d) Largest nonzero structure-factor peak per particle. (e) Running maximum
of absolute relative particle-number drift in the full fields, with a linear
scale below 10⁻¹⁶. (f) Complex-field RMS error divided by the oracle RMS
amplitude at each time, without fitting a phase shift. Blue solid, red dashed
and teal dash-dotted curves denote the oracle, CS-LWM and dissipative baseline.
(g) Median fine-oracle time divided by each median rollout time. The first
two bars use direct oracle steps of 2 and 8 fs. CS-LWM and the unconstrained
CNN both use 8 fs. Numbers beneath the labels are milliseconds, medians of
8 rotating-order, single-thread CPU runs in double precision after warm-up.
The 2 fs solver spans 204–280 ms and CS-LWM
spans 29.8–37.7 ms on this shared host.
All methods return every 8 fs frame. Timings include encoding and decoding
and exclude training and diagnostics. The fold keeps eight complex channels
per coarse voxel, preserving the total number of complex values.
CS-LWM runs 7.07× faster than the fine solver and 2.05×
faster than the 8 fs oracle. The latter reaches relative RMS error
0.000244 versus 0.0661
for CS-LWM across all frames. These speedups compare equal physical durations
at different accuracies.
