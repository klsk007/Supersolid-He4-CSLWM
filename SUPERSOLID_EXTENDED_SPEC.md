# SUPERSOLID_EXTENDED_SPEC.md · Supersolid Quantum Vortices, Dual Goldstone Modes, Grain-Boundary Superflow & `CS-LWM` Acceleration

## Status after numerical audit

The objectives below are hypotheses and design targets. The [archived study](benchmarks/supersolid_extended_benchmark.json)
finds a negative two-branch crossing relative to the uniform reference, two finite-k
responses and registry-dependent drift. They cannot establish absolute pressure,
gaplessness or a microscopic pinning mechanism. The 2D surrogate beats the learned
baseline on three new perturbations, but the direct 10 fs solver has lower errors.
See the [audit](SUPERSOLID_AUDIT.md) for the controls and numerical limitations.

## 1. Mission & Scientific Objective

Build directly on the completed `SupersolidOTGPE` module (`src/pxd_md_world/superfluid/supersolid.py`) and existing `CS-LWM` components (`autoencoder.py`, `hamiltonian.py`, `integrator.py`) to deliver two major scientific extensions, keeping all existing modules, tests, and `upstream/` 100% intact:

1. **Extension A — Supersolid Quantum Vortices, Dual Goldstone Modes & Maxwell Coexistence (`supersolid_dynamics.py`)**:
   - **Thermodynamic Maxwell / Equal-$\mu$ Coexistence**: Resolve the constant-pressure first-order liquid–supersolid coexistence by matching grand potential density $\omega(\mu) = (E - \mu N)/V = -P(\mu)$ between the uniform superfluid branch and the relaxed hexagonal supersolid branch, reporting the exact coexistence pressure $P_{\mathrm{coex}}$, chemical potential $\mu_{\mathrm{coex}}$, and density jump $(\rho_{\mathrm{SF}}^*, \rho_{\mathrm{SS}}^*)$.
   - **Quantized Vortex Pinning by the Supersolid Lattice**: Imprint a neutral quantized vortex–antivortex pair $(+1, -1)$ into both a **Uniform Superfluid** ($P < P_c$) and a **Supersolid** ($P > P_c$, $f_s \approx 0.20\text{–}0.28$), relax the core amplitudes while preserving the $2\pi$ phase windings, and evolve both in real time via symplectic Strang splitting. Quantitatively prove:
     - Quantized circulation (`plaquette_winding`) is strictly preserved in the supersolid ($\pm 1$ topological charge);
     - Vortex cores sit preferentially in **interstitial density minima** between crystal peaks;
     - Compared to free Helmholtz–Kirchhoff dipole translation in the uniform superfluid, the supersolid crystal exerts **Peierls–Nabarro lattice pinning** that strongly suppresses or arrests dipole drift while maintaining norm/energy conservation.
   - **Dual Goldstone Collective Modes ($S(k, \omega)$)**: Apply weak real-time density + phase perturbations to the relaxed supersolid ground state, evolve symplectically, and extract the dynamic structure factor $S(k, \omega)$ and phase-current spectrum $S_j(k, \omega)$ at low $k$ along a crystal symmetry axis, demonstrating the coexistence of **two distinct gapless acoustic modes** (crystal lattice phonon + superfluid phase / second-sound mode) vs. the single Bogoliubov sound branch in the uniform superfluid.

2. **Extension B — Defect-Channel (Grain-Boundary) Superflow, 3D Supersolid & `CS-LWM` Surrogate Acceleration (`supersolid_cslwm.py`)**:
   - **Polycrystalline Grain-Boundary Superflow (Bridging to Real Solid $^4\mathrm{He}$)**: Construct a periodic **bicrystal** (two misoriented hexagonal crystal domains meeting at two parallel tilt grain boundaries in a periodic box) at high pressure in the **deep-solid regime** ($f_s^{\mathrm{bulk}} < 0.10$). Relax the bicrystal and apply a phase twist parallel to the grain boundaries. Quantitatively prove:
     - Local superflow current density along the grain-boundary cores significantly exceeds the bulk crystal interior ($j_{\mathrm{GB}} / j_{\mathrm{bulk}} > 1.5$);
     - Parallel superfluid fraction $f_s^{\parallel, \mathrm{GB}}$ is measurably enhanced over the defect-free single-crystal deep solid at the same mean density, directly illustrating the mesoscopic mechanism of **defect-induced superflow in solid $^4\mathrm{He}$**.
   - **3D High-Pressure Supersolid Verification**: Demonstrate on a compact 3D periodic grid (e.g. $24^3$ or $32^3$, CPU-fast) that `SupersolidOTGPE` spontaneously breaks 3D translational symmetry into a 3D crystal above $\bar{\rho}_c$ with sharp 3D Bragg peaks $S_{\max}^{\mathrm{3D}}/N > 0$ AND nonzero 3D twisted-boundary superfluid fraction $0 < f_s^{\mathrm{3D}} \le f_s^{\mathrm{Leggett, 3D}} < 1$.
   - **`CS-LWM` Unitary–Symplectic Surrogate for Supersolid Dynamics**: Adapt/wrap `RotonAutoencoder` (sub-band folding preserving $k_{\mathrm{roton}} \approx 2.0\ \mathrm{\AA}^{-1}$ Bragg peaks on a coarse latent grid!), `LatentHamiltonian`, and `UnitarySymplecticIntegrator` for supersolid trajectories (without impurities, `M = 0`, at macro-timestep $\Delta\tau > \Delta t_{\mathrm{oracle}}$), and benchmark against:
     - Fine-grid `SupersolidOTGPE` oracle, and
     - Unconstrained `DissipativeLatentBaseline`.
     Prove quantitatively:
     1. Exact $U(1)$ phase equivariance ($< 10^{-12}$) and machine-precision latent norm conservation ($|\Delta \|\mathbf{z}\|^2 / \|\mathbf{z}\|^2| < 10^{-11}$);
     2. Superior preservation of supersolid Bragg peak intensity $S_{\max}/N$ and phase coherence over multi-step rollout compared to the dissipative baseline (which artificially damps/melts the crystal or breaks norm);
     3. Measured wall-clock rollout speedup on CPU over the fine-grid oracle.

### Strict Non-Modification & Compatibility Boundaries
- **DO NOT** modify any file inside `upstream/`.
- Keep all existing `pxd_md_world` modules, public exports, `tests/test_supersolid_he4.py`, and existing 175 tests 100% intact and passing.
- Ensure all benchmarks and tests are fast and deterministic on CPU (`torch 2.12.1+cpu`).

---

## 2. Module & API Design

### 2.1 `src/pxd_md_world/superfluid/supersolid_dynamics.py`
Cleanly modular functions/dataclasses building on `SupersolidOTGPE`:
1. `compute_maxwell_coexistence(oracle, densities, *, ...)` -> dict with `p_coex_bar`, `mu_coex_k`, `rho_sf`, `rho_ss`, `density_jump_ratio`, plus grand-potential curve $\omega(\mu)$ for both SF and SS branches.
2. `imprint_supersolid_vortex_pair(oracle, psi_base, pair_coords, *, core_radius=1.0, relax_steps=200, dt_fs=1.0)`:
   - Imprints a neutral $(+1, -1)$ periodic vortex pair onto either a uniform SF or relaxed supersolid state, relaxes amplitude with pinned phase (preserving exact quantized winding), and tracks sub-voxel vortex core coordinates over real-time `oracle.rollout(...)` via plaquette winding + local minimum refinement.
3. `compare_vortex_pinning(oracle, rho_sf, rho_ss, *, ...)`:
   - Runs matched vortex-dipole real-time trajectories in uniform SF vs. supersolid, returning trajectories of vortex positions, dipole displacement $\Delta y(t)$, interstitial density alignment, winding conservation, and energy/norm drift.
4. `compute_dual_goldstone_spectra(oracle, psi_ground, *, ...)`:
   - Runs symplectic real-time evolution after a gentle broadband low-$k$ density+phase perturbation along the $x$ axis, computes $S(k_x, \omega)$ and phase-current $S_j(k_x, \omega)$ via Hann-windowed temporal FFT, and extracts peak dispersion branches (demonstrating 2 distinct gapless branches in the supersolid vs. 1 branch in the uniform SF).
5. `build_bicrystal_grain_boundary(oracle, mean_density, *, tilt_deg=15.0, relax_steps=500, ...)`:
   - Initializes two symmetrically tilted hexagonal crystal domains (angles $+\alpha, -\alpha$) separated by two periodic tilt grain boundaries parallel to $x$ (at $y = L_y/4$ and $y = 3 L_y/4$), relaxes to a stable bicrystal ground state, and computes twisted-boundary superflow $j_x^{\mathrm{odd}}(x, y)$, grain-boundary vs. bulk current ratio $j_{\mathrm{GB}} / j_{\mathrm{bulk}}$, and $f_s^{\parallel, \mathrm{GB}}$ vs. single-crystal $f_s^{\mathrm{bulk}}$.

### 2.2 `src/pxd_md_world/superfluid/supersolid_cslwm.py`
Cleanly connects `SupersolidOTGPE` to the existing `RotonAutoencoder`, `LatentHamiltonian`, `UnitarySymplecticIntegrator`, and `DissipativeLatentBaseline`:
1. `SupersolidCSLWMTrainer` / `train_supersolid_cslwm(...)`:
   - Generates a compact deterministic training/validation dataset of 2D supersolid real-time trajectories (e.g. $64 \times 64$ commensurate hexagonal grid, compression $s=2$ or $s=4$ with roton sub-band folding so $k_{\mathrm{roton}} = 2.0\ \mathrm{\AA}^{-1}$ is fully represented in the latent channels, zero aliasing).
   - Trains `RotonAutoencoder` (using `autoencoder_loss` preserving $\psi$, $\rho$, $\mathbf{j}$, $\boldsymbol{\omega}_{\mathrm{pseudo}}$, and isometric norm) + `LatentHamiltonian` (`UnitarySymplecticIntegrator` at macro-step $\Delta\tau = 4\Delta t_{\mathrm{oracle}}$ or $5\Delta t_{\mathrm{oracle}}$) + matched `DissipativeLatentBaseline`.
   - Evaluates rollout accuracy (`Bragg peak S_max/N error`, density MSE, phase/current error, particle-number drift, wall-clock speedup factor).

Export the key public symbols cleanly from `src/pxd_md_world/superfluid/__init__.py`.

---

## 3. Verification Suite (`tests/test_supersolid_extended.py`)

Fast, deterministic CPU unit tests (`pytest -q tests/test_supersolid_extended.py` runs in $< 30\ \mathrm{s}$) verifying:
1. **Maxwell Coexistence**: Finds a valid coexistence pressure $P_{\mathrm{coex}} > 0$ (or grand-potential crossing) with $\rho_{\mathrm{SS}}^* > \rho_{\mathrm{SF}}^*$ and equal chemical potentials $\mu_{\mathrm{SF}} = \mu_{\mathrm{SS}}$ within tolerance.
2. **Vortex Topological Charge & Lattice Pinning**: Neutral $(+1, -1)$ pair imprinted in a supersolid preserves exact $\pm 1$ plaquette winding during real-time evolution, conserves norm ($< 10^{-11}$), and exhibits significantly suppressed dipole drift compared to the uniform superfluid.
3. **Dual Goldstone Mode Spectrum**: Supersolid $S(k, \omega)$ / $S_j(k, \omega)$ shows two distinct spectral peaks at low $k_x$ (or clear branch splitting compared to the single Bogoliubov peak in uniform SF).
4. **Grain-Boundary Superflow Enhancement**: Relaxed high-pressure bicrystal has $j_{\mathrm{GB}} / j_{\mathrm{bulk}} > 1.25$ and $f_s^{\parallel, \mathrm{GB}} > f_s^{\mathrm{bulk}}$.
5. **3D Supersolid Verification**: Compact 3D grid ($20^3$ or $24^3$) spontaneously crystallizes above $\bar{\rho}_c$ with 3D Bragg peaks and $0 < f_s^{\mathrm{3D}} \le f_s^{\mathrm{Leggett, 3D}} + 10^{-3} < 1$.
6. **`CS-LWM` Supersolid Surrogate**: Exact $U(1)$ equivariance ($< 10^{-12}$), machine-precision latent norm conservation ($< 10^{-11}$), Bragg peak retention superior to `DissipativeLatentBaseline`, and positive rollout speedup.

---

## 4. Benchmarks, Archive Verification & Publication Figures

1. **`benchmarks/run_supersolid_extended_bench.py`**:
   - Runs all five scientific experiments (Maxwell coexistence, Vortex pinning SF vs SS, Dual Goldstone $S(k,\omega)$, Bicrystal grain-boundary superflow + 3D supersolid, and `CS-LWM` supersolid surrogate vs oracle & dissipative baseline).
   - Saves `benchmarks/supersolid_extended_benchmark.json` and `benchmarks/supersolid_extended_snapshots.npz`.
2. **`benchmarks/verify_supersolid_extended_archive.py`**:
   - Verifies SHA-256, all JSON fields, physical inequalities, and snapshot shapes/finiteness.
3. **`scripts/render_supersolid_extended_results.py`**:
   - Renders 4 clean 600 dpi publication-grade figures in `outputs/supersolid_he4/`:
     - `supersolid_vortex_pinning.png`: Uniform SF vs Supersolid vortex–antivortex real-time trajectories (density + phase/winding markers + dipole drift curve $\Delta y(t)$ + interstitial pinning proof).
     - `supersolid_dual_goldstone.png`: Side-by-side dynamic structure factor $S(k_x, \omega)$ and phase-current spectrum $S_j(k_x, \omega)$ for Uniform SF (1 acoustic branch) vs Supersolid (2 gapless Goldstone branches: crystal phonon + superfluid phase mode), plus Maxwell grand-potential crossing inset/panel.
     - `supersolid_grain_boundary_3d.png`: Bicrystal deep-solid density $\rho(x,y)/\bar{\rho}$, grain-boundary superflow channel $j_x^{\mathrm{odd}}(x,y)/j_0$, transverse profile $\langle j_x^{\mathrm{odd}}\rangle_x(y)$ showing sharp superflow peaks at the grain boundaries, plus 3D supersolid slice & 3D Bragg peaks.
     - `supersolid_cslwm_acceleration.png`: `CS-LWM` vs Fine-Grid Oracle vs `DissipativeLatentBaseline` — rollout Bragg peak retention $S_{\max}(t)/N$, norm conservation drift, reconstructed density field comparison, and wall-clock speedup bar chart.
