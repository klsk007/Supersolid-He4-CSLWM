# SUPERSOLID_3D_VORTEX_SPEC.md · 3D Supersolid Multi-Vortex Dynamics, Reconnection, Vortex-Induced Melting & 3D `CS-LWM` Acceleration

## Audit of the proposed objectives

The objectives below are the original targets. For the measured results see the
[benchmark](benchmarks/supersolid_3d_vortex_benchmark.json) and
[figure captions](outputs/supersolid_3d_vortex/supersolid_3d_vortex_captions.md).

- Loop-only topology appears later in the denser preparation. The sampled delay
  shrinks from 330 fs on 24³ to 180 fs on 36³ at the same physical size. The
  preparations differ in density, and both the initial amplitudes and the
  resolved topology depend on the mesh. This comparison cannot isolate pinning.
- Just two of eight nested placements show strictly decreasing values of both
  order metrics. A single monotonic sequence cannot locate a melting transition.
- The fold uses eight complex carriers per voxel, retaining all complex values.
  Only one new acoustic perturbation and phase on a familiar geometry are tested.
  The oracle at the same macro step is much more accurate on this trajectory.
  Timing ratios are machine-dependent and do not compare equal error.
- These calculations concern a coherent mean-field BCC branch. For ideal hcp
  ⁴He see [Boninsegni et al., Phys. Rev. Lett. 96, 105301](https://doi.org/10.1103/PhysRevLett.96.105301).

## 1. Mission & Scientific Objective

Extend `pxd_md_world.superfluid` (`G:\antigravity\MD World Model`) with a clean, self-contained module **`src/pxd_md_world/superfluid/supersolid_3d_vortex.py`** addressing the 2024 *Nature* supersolid-vortex frontier: **3D quantized vortex-line reconnection inside a 3D supersolid crystal, vortex-crowding-induced crystalline melting, and 3D $U(1)$-equivariant unitary–symplectic `CS-LWM` acceleration** (where 3D spatial compression $s=2$ yields $8\times$ voxel reduction on CPU!).

Build cleanly on `SupersolidOTGPE`, `RotonAutoencoder`, `LatentHamiltonian`, `UnitarySymplecticIntegrator`, `DissipativeLatentBaseline`, and `plaquette_winding`—without modifying `upstream/` or breaking any existing API or the 200 passing tests.

The implementation must quantitatively demonstrate and verify three physical/methodological results:
1. **3D Supersolid Vortex-Line Reconnection vs. Uniform 3D Superfluid**:
   - On a 3D periodic grid (e.g. $24^3$ or $32^3$, commensurate with the 3D supersolid BCC crystal at $\bar{\rho} > \bar{\rho}_c$ where $S_{\max}^{\mathrm{3D}}/N > 0$ and $0.10 < f_s^{\mathrm{3D}} < 0.85$), imprint a **3D orthogonal/skew vortex-line configuration** (e.g. two pairs of perpendicular neutral vortex lines—one pair parallel to $z$ and one pair parallel to $x$, or tilted antiparallel vortex lines approaching each other—with exact periodic topology so total winding on every periodic face is zero!).
   - Relax core amplitudes at pinned phase, then evolve in real time via 3D symplectic Strang splitting for both (i) **3D Uniform Superfluid** ($\bar{\rho} = \rho_{\mathrm{SVP}}$) and (ii) **3D Supersolid** ($\bar{\rho} > \bar{\rho}_c$).
   - Track 3D quantized vortex filaments (all plaquettes with $|w| = 1$ across $xy$, $yz$, $xz$ planes -> total 3D vortex line length $L_v(t)$, minimum inter-filament distance $d_{\min}(t)$, and 3D Bragg peak intensity $S_{\max}^{\mathrm{3D}}(t)/N$).
   - Quantitatively prove:
     - Exact 3D norm conservation ($|\Delta N / N| < 10^{-11}$) and tight 3D energy conservation ($|\Delta E / E| < 10^{-5}$);
     - In the 3D supersolid, vortex filaments thread through **interstitial low-density channels** of the 3D crystal and experience strong **3D crystalline pinning / slowed reconnection** compared to the uniform 3D superfluid, while simultaneously distorting the local 3D Bragg peaks!
2. **Vortex-Induced Melting (Vortex Density / Circulation Sweep)**:
   - On a 2D commensurate supersolid grid (e.g. $96 \times 96$, fast and clean to sweep many vortex counts $N_{\mathrm{pairs}} \in \{0, 1, 2, 4, 6, 8\}$, i.e. $N_v \in \{0, 2, 4, 8, 12, 16\}$ neutral vortex–antivortex pairs distributed cleanly in the periodic box), relax each vortex-laden supersolid state (pinned-phase core relaxation followed by brief real-time equilibration or fixed-winding relaxation).
   - Measure crystalline Bragg peak $S_{\max}(N_v)/N$, density contrast $\mathcal{C}(N_v)$, 6-fold orientational order $h_6(N_v)$, and excess kinetic/vortex energy per atom vs vortex density $n_v = N_v / (L_x L_y)$.
   - Prove quantitatively that **vortex-core crowding monotonically suppresses Bragg order $S_{\max}(N_v)/N$ and 6-fold crystalline order $h_6(N_v)$**, crossing a clear **vortex-induced disordering / melting threshold** as inter-vortex spacing approaches the supersolid lattice constant $a \approx 3.6\ \mathrm{\AA}$!
3. **3D `CS-LWM` Unitary–Symplectic Surrogate for 3D Supersolid Dynamics**:
   - Train a 3D $U(1)$-equivariant, roton-subband-folded `CS-LWM` (`RotonAutoencoder` + `LatentHamiltonian` + `UnitarySymplecticIntegrator` in 3D, compression $s=2$, e.g. $24^3 \to 12^3$ or $32^3 \to 16^3$ with macro-step $\Delta\tau = 4\Delta t_{\mathrm{oracle}}$) on 3D supersolid dynamical trajectories (lattice oscillations + vortex-perturbed 3D supersolid) and compare against:
     - Fine 3D `SupersolidOTGPE` oracle, and
     - 3D `DissipativeLatentBaseline`.
   - Prove quantitatively:
     1. Exact 3D $U(1)$ phase equivariance ($< 10^{-12}$) and machine-precision 3D latent norm conservation ($< 10^{-11}$);
     2. Dramatically superior preservation of 3D Bragg peak intensity $S_{\max}^{\mathrm{3D}}(t)/N$ and 3D field fidelity compared to the 3D dissipative baseline;
     3. Strong measured **3D CPU wall-clock rollout speedup** over the fine 3D oracle (expected $\ge 4\times\text{–}10\times$ thanks to $8\times$ 3D voxel compression + macro-timestep!).

### Scientific Caveat to Document Explicitly
Document clearly that this is a single-order-parameter mean-field 3D nonlocal $^4\mathrm{He}$ supersolid model (directly analogous to dipolar BEC supersolid vortex experiments and phenomenological high-pressure $^4\mathrm{He}$ TD-DFT, whereas ideal defect-free hcp $^4\mathrm{He}$ has $f_s = 0$ in exact many-body PIMC).

### Strict Non-Modification & Compatibility Boundaries
- **DO NOT** modify any file inside `upstream/`.
- Keep all existing `pxd_md_world` modules, public exports, and all 200 existing tests 100% intact and passing.
- All tests and benchmarks must run fast and deterministically on CPU (`torch 2.12.1+cpu`).

---

## 2. Module & API Design (`src/pxd_md_world/superfluid/supersolid_3d_vortex.py`)

Implement cleanly:
1. `plaquette_winding_3d(psi)` -> `(wx, wy, wz)` integer winding arrays on the $yz$, $xz$, $xy$ faces of every 3D voxel, plus `vortex_line_length_3d(psi, dx)` in $\mathrm{\AA}$ and `extract_vortex_points_3d(psi, dx)` returning 3D filament coordinates.
2. `imprint_3d_orthogonal_vortices(oracle_3d, psi_base, *, offset_frac=0.18, core_radius=1.0, relax_steps=120, dt_fs=1.0)`:
   - Constructs a topologically neutral periodic 3D vortex-line configuration (two perpendicular neutral vortex–antivortex pairs along $z$ and $x$ axes so all periodic faces have zero net circulation, zero boundary seam!).
3. `simulate_3d_vortex_reconnection(oracle_3d, rho_sf, rho_ss, *, ...)`:
   - Runs matched 3D symplectic real-time trajectories in 3D Uniform SF vs. 3D Supersolid, recording vortex line length $L_v(t)$, minimum filament separation $d_{\min}(t)$, 3D Bragg peak $S_{\max}^{\mathrm{3D}}(t)/N$, interstitial core density, and norm/energy drift.
4. `sweep_vortex_induced_melting(oracle_2d, rho_ss, pair_counts=(0, 1, 2, 4, 6, 8), *, ...)`:
   - Measures $S_{\max}(N_v)/N$, contrast $\mathcal{C}(N_v)$, 6-fold order $h_6(N_v)$, and excess energy per atom vs vortex density $n_v$.
5. `benchmark_3d_supersolid_cslwm(oracle_3d, rho_ss, *, ...)`:
   - Trains and benchmarks 3D `CS-LWM` vs fine 3D oracle & 3D `DissipativeLatentBaseline`, measuring 3D CPU speedup, $U(1)$ equivariance, latent norm drift, 3D Bragg peak retention, and relative 3D field RMSE.

Export key public symbols in `src/pxd_md_world/superfluid/__init__.py`.

---

## 3. Verification Suite (`tests/test_supersolid_3d_vortex.py`)

Fast deterministic CPU unit tests (`pytest -q tests/test_supersolid_3d_vortex.py` runs in $< 35\ \mathrm{s}$) verifying:
1. **3D Periodic Vortex Topology**: `imprint_3d_orthogonal_vortices` yields exact zero net winding on every periodic slice (`wx.sum() == wy.sum() == wz.sum() == 0`) with nonzero quantized vortex line length $L_v > 0$.
2. **3D Symplectic Conservation & Supersolid Pinning**: 3D supersolid real-time evolution with vortices conserves norm ($|\Delta N/N| < 10^{-11}$) and energy ($|\Delta E/E| < 10^{-5}$), preserves nonzero 3D Bragg peaks, and exhibits distinct filament dynamics/pinning vs 3D uniform SF.
3. **Vortex-Induced Melting**: Increasing vortex pair count monotonically (or substantially) suppresses $S_{\max}(N_v)/N$ and $h_6(N_v)$ relative to the vortex-free supersolid.
4. **3D `CS-LWM` Surrogate**: Exact 3D $U(1)$ equivariance ($< 10^{-12}$), machine-precision 3D latent norm conservation ($< 10^{-11}$), 3D Bragg error strictly smaller than 3D `DissipativeLatentBaseline`, and strong positive 3D CPU speedup ($> 2\times$).

---

## 4. Benchmark, Archive Verification & Publication Figures

1. **`benchmarks/run_supersolid_3d_vortex_bench.py`** -> `benchmarks/supersolid_3d_vortex_benchmark.json` + `benchmarks/supersolid_3d_vortex_snapshots.npz`.
2. **`benchmarks/verify_supersolid_3d_vortex_archive.py`** -> verifies SHA-256, all JSON fields, physical inequalities, and snapshot integrity.
3. **`scripts/render_supersolid_3d_vortex_results.py`** -> generates 3 clean 600 dpi publication figures in `outputs/supersolid_3d_vortex/`:
   - `supersolid_3d_vortex_reconnection.png`: 3D filament visualizations (initial vs evolved) for 3D Uniform SF vs 3D Supersolid, plus vortex line length $L_v(t)$, minimum filament separation $d_{\min}(t)$, 3D Bragg peak $S_{\max}^{\mathrm{3D}}(t)/N$, and norm/energy drift.
   - `supersolid_vortex_induced_melting.png`: (a) Bragg peak $S_{\max}/N$ and 6-fold order $h_6$ vs vortex density $n_v$; (b) Gallery of density $\rho(x,y)/\bar{\rho}$ (with $\pm 1$ vortex markers) and 2D structure factor $S(k_x, k_y)$ across $N_v = 0, 4, 16$ showing crystal breakup/melting!
   - `supersolid_3d_cslwm_acceleration.png`: 3D `CS-LWM` vs Fine 3D Oracle vs 3D Dissipative Baseline (3D slice comparison, 3D Bragg intensity $S_{\max}^{\mathrm{3D}}(t)/N$, particle-number drift, 3D CPU wall-clock speedup bar chart).
