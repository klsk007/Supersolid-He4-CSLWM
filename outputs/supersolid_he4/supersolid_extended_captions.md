# Extended supersolid figures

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
