# SUPERGLASS_QUENCH_SPEC.md · High-Pressure Rapid-Quench Superglass Formation, Amorphous Superfluidity & Relaxation Lifetime

## Interpretation of the archived experiment

The mission below records the original hypotheses and design targets. The [verified results](outputs/superglass_quench/superglass_quench_captions.md) support a narrower conclusion.

- One finite periodic slab undergoes a **density** ramp. The pressure estimate $(\mu N-E)/V$ describes each relaxed branch. There is no imposed pressure trajectory or coexistence construction.
- The instantaneously compressed state has lower global sixfold order than the longest ramp, but strong local order. A multidomain crystal remains plausible. One seed with a weak hexagonal bias and a nonmonotonic sweep cannot establish a general quench-rate law.
- Symmetric finite twists estimate directional stiffness within a coherent mean-field model. Grid-scale reversals and variation of the current across sections preclude a claim about microscopic percolating paths. The [3D PIMC study](https://doi.org/10.1103/PhysRevLett.96.105301) addresses a different Hamiltonian and protocol.
- The 12 ps evolution starts near a stationary solution. A few discrete changes of independently minimized snapshots at 0.8 K provide insufficient evidence for a lifetime or exponential relaxation. The fitted time is an extrapolation.
- CS-LWM predicts a fresh phase perturbation of the same quenched state. Compare errors with frozen density and the same-step oracle, in addition to the CNN. Report timing and errors together.

## 1. Mission & Scientific Objective

Extend `pxd_md_world.superfluid` (`G:\antigravity\MD World Model`) with a clean, self-contained module **`src/pxd_md_world/superfluid/superglass_quench.py`** that investigates one of the most intriguing dynamical puzzles of high-pressure quantum matter: **when a uniform superfluid $^4\mathrm{He}$ is rapidly quenched across the roton crystallization threshold ($P \gg P_c$), does it freeze into a disordered amorphous solid that STILL retains global superfluidity ("Superglass"), how does its structure and superfluid fraction compare with the slowly annealed hexagonal crystal, and what governs its relaxation lifetime toward crystalline order?**

Build directly on `SupersolidOTGPE`, `SPGPEThermostat`, `RotonAutoencoder`, `LatentHamiltonian`, and `UnitarySymplecticIntegrator`—without modifying `upstream/` or breaking any existing API or the 205 passing tests.

The implementation must quantitatively demonstrate and verify four physical phenomena:
1. **Quench-Rate Protocol Comparison (Slow Annealing vs. Rapid Pressure Quench)**:
   - Starting from a weakly perturbed uniform superfluid ($\bar{\rho}_{\mathrm{init}} = \rho_{\mathrm{SVP}}$) on a large 2D periodic grid (e.g. $96 \times 96$ or $120 \times 120$ commensurate hexagonal box so multiple domains/glassy disorder fit cleanly without single-cell finite-size locking), ramp the target density/pressure across the roton instability ($\bar{\rho}_{\mathrm{SVP}} \to \bar{\rho}_{\mathrm{target}} > \bar{\rho}_c$) at different **quench rates** (e.g. instantaneous/ultra-fast quench $\tau_Q = 0$ vs. intermediate ramp vs. slow adiabatic/annealed ramp $\tau_Q^{\mathrm{slow}}$) using damped real-time / SPGPE-assisted quench dynamics followed by gentle energy relaxation into a metastable local minimum!
   - Measure structural order parameters on the resulting solid states:
     - **Global 6-fold bond-orientational order** $|\Psi_6|$ (computed from detected droplet peak centroids via Voronoi / nearest-neighbor bond angles $\frac{1}{N_{\mathrm{drop}}} |\sum_j \frac{1}{n_j}\sum_{k\in\mathcal{N}(j)} e^{6 i \theta_{jk}}|$) AND azimuthal Bragg anisotropy $h_6$ on the roton ring $|\mathbf{k}| \approx k_{\mathrm{rot}}$;
     - **Radial / azimuthal structure factor $S(\mathbf{k})$**: sharp 6-fold spots in the annealed crystal vs. an **isotropic/broadened amorphous ring** in the rapidly quenched superglass;
     - **Defect fraction** (fraction of droplets with coordination number $z \ne 6$, i.e. 5-fold / 7-fold disclinations).
   - Prove quantitatively that **faster quenches produce strongly disordered amorphous solids** ($|\Psi_6|^{\mathrm{glass}} \ll |\Psi_6|^{\mathrm{crystal}}$, $h_6^{\mathrm{glass}} \ll h_6^{\mathrm{crystal}}$, high 5/7-fold defect fraction, isotropic amorphous ring in $S(\mathbf{k})$).
2. **True Amorphous Superfluidity (Superglass Proof: $f_s^{\mathrm{glass}} > 0$ AND $f_s^{\mathrm{glass}} > f_s^{\mathrm{crystal}}$ or Comparable Nonzero $f_s$)**:
   - Compute the **exact twisted-boundary superfluid fraction $f_s$** (and Leggett upper bound $f_s^{\mathrm{Leggett}}$) on BOTH the slowly annealed crystal AND the rapidly quenched amorphous glass at the **exact same mean density $\bar{\rho}_{\mathrm{target}}$**!
   - Quantitatively prove that the disordered amorphous solid is a **bona fide Superglass**: it has high density contrast ($\mathcal{C} > 0.8$), amorphous ring structure ($h_6 < 0.45$, $|\Psi_6| < 0.55$), **AND** strictly positive global phase-coherent superfluid fraction $f_s^{\mathrm{glass}} > 0.08$ (with percolating superflow channels $j_x^{\mathrm{odd}}(x,y)$ threading through the disordered interstitial network, strictly obeying $0 < f_s^{\mathrm{glass}} \le f_s^{\mathrm{Leggett}} < 1$)!
   - Even better: compare $f_s^{\mathrm{glass}}$ vs $f_s^{\mathrm{crystal}}$ at the same density—disordered packing typically creates frustrated low-density pathways that **enhance** $f_s^{\mathrm{glass}}$ relative to the ordered crystal!
3. **Metastability & Thermal Devitrification / Relaxation Lifetime**:
   - Evolve the rapidly quenched Superglass in **pure real-time symplectic dynamics ($T = 0$)** and under **ultra-low vs. moderate finite-temperature SPGPE baths** ($T \in \{0.0, 0.05, 0.30, 0.80\}\ \mathrm{K}$).
   - Track $|\Psi_6|(t)$, $h_6(t)$, excess energy above the annealed crystal $\Delta E_{\mathrm{glass}}(t) = (E(t) - E_{\mathrm{crystal}})/N$ (in K/atom), and effective superfluidity over time!
   - Prove quantitatively:
     - At $T = 0$ (pure symplectic Strang evolution), the Superglass is **kinetically arrested / long-lived** (particle number conserved to $< 10^{-11}$, energy conserved to $< 10^{-5}$, amorphous $|\Psi_6|$ stays trapped in the glassy basin);
     - Under gentle thermal fluctuations (weak finite-$T$ SPGPE annealing), the glass exhibits measurable **structural relaxation / partial devitrification** (energy relaxes downward toward $E_{\mathrm{crystal}}$ and local orientational order grows with an extractable relaxation timescale $\tau_{\mathrm{relax}}(T)$).
4. **`CS-LWM` Surrogate for Long-Horizon Superglass Evolution**:
   - Train/evaluate `CS-LWM` (`RotonAutoencoder` + `LatentHamiltonian` + `UnitarySymplecticIntegrator`) on real-time Superglass dynamics (where the amorphous roton ring spans ALL azimuthal angles at $|\mathbf{k}| \approx 2.0\ \mathrm{\AA}^{-1}$ — a stringent test of roton sub-band folding!), proving exact $U(1)$ equivariance ($< 10^{-12}$), machine-precision latent norm conservation ($< 10^{-11}$), faithful retention of the amorphous roton ring $S(k)$ vs `DissipativeLatentBaseline`, and strong CPU rollout speedup.

### Scientific Caveat to Document Explicitly
Document clearly that this is a 2D mean-field nonlocal $^4\mathrm{He}$ density functional study of dynamical superglass formation and metastability; real 3D $^4\mathrm{He}$ superglass physics (Boninsegni et al., PRL 2006) involves many-body hard-core bosonic exchange in 3D, where exact PIMC predicts zero $f_s$ in the equilibrium hcp crystal and nonzero $f_s$ in the quenched amorphous glass.

### Strict Non-Modification & Compatibility Boundaries
- **DO NOT** modify any file inside `upstream/`.
- Keep all existing `pxd_md_world` modules, public exports, and all 205 existing tests 100% intact and passing.
- All tests and benchmarks must run fast and deterministically on CPU (`torch 2.12.1+cpu`).

---

## 2. Module & API Design (`src/pxd_md_world/superfluid/superglass_quench.py`)

Implement cleanly:
1. `detect_droplet_centroids(rho, dx)` & `bond_orientational_order(centroids, box)`:
   - Finds local density maxima (droplet centers) on the periodic 2D grid, computes periodic Delaunay/nearest-neighbor graph, global $|\Psi_6|$, per-droplet $|\psi_{6,j}|$, coordination numbers $z_j$, and defect fraction ($z_j \ne 6$).
2. `quench_protocol(oracle, rho_init, rho_target, *, quench_time_fs, total_time_fs, dt_fs=2.0, gamma=0.08, seed=0, ...)`:
   - Evolves the field under damped GPE / pressure ramp $\bar{\rho}(t)$ from $\rho_{\mathrm{init}}$ to $\rho_{\mathrm{target}}$ over `quench_time_fs` (with `quench_time_fs=0` being instantaneous quench), followed by short energy relaxation to a stationary/metastable solid state.
3. `sweep_quench_rates(oracle, rho_target, quench_times_fs=(0.0, 200.0, 800.0, 2400.0), *, ...)`:
   - Compares instantaneous quench through slow annealing, returning $|\Psi_6|$, $h_6$, defect fraction, $\Delta E_{\mathrm{glass}}/N$, exact twisted-boundary $f_s$, $f_s^{\mathrm{Leggett}}$, and full fields for the glassy vs. crystalline endpoints.
4. `simulate_superglass_lifetime(oracle, psi_glass, e_crystal_per_atom, *, temperatures_k=(0.0, 0.05, 0.30, 0.80), ...)`:
   - Runs $T=0$ symplectic arrest check + finite-$T$ SPGPE relaxation trajectories, tracking $\Delta E_{\mathrm{glass}}(t)/N$, $|\Psi_6|(t)$, $h_6(t)$, and estimating relaxation rate/lifetime.
5. `benchmark_superglass_cslwm(oracle, psi_glass, *, ...)`:
   - Trains & evaluates `CS-LWM` vs fine oracle & dissipative baseline on amorphous Superglass trajectories, measuring CPU speedup, $U(1)$ equivariance, latent norm drift, and radial roton-ring $S(k)$ fidelity.

Export key public symbols in `src/pxd_md_world/superfluid/__init__.py`.

---

## 3. Verification Suite (`tests/test_superglass_quench.py`)

Fast deterministic CPU unit tests (`pytest -q tests/test_superglass_quench.py` runs in $< 30\ \mathrm{s}$) verifying:
1. **Bond-Orientational Order Diagnostic**: Perfect hexagonal supersolid has $|\Psi_6| > 0.95$ and defect fraction $< 0.05$; randomly perturbed / rapidly quenched glass has significantly lower $|\Psi_6|$ and nonzero 5/7-fold defects.
2. **Rapid Quench Produces True Superglass**: Instantaneous/fast quench yields disordered amorphous solid ($h_6^{\mathrm{glass}} < h_6^{\mathrm{crystal}}$ and $|\Psi_6|^{\mathrm{glass}} < |\Psi_6|^{\mathrm{crystal}}$) with high density contrast ($\mathcal{C} > 0.7$) AND strictly positive twisted-boundary superfluid fraction $0.05 < f_s^{\mathrm{glass}} \le f_s^{\mathrm{Leggett}} + 10^{-3} < 1$.
3. **$T = 0$ Kinetic Arrest & Symplectic Conservation**: Pure real-time evolution of the Superglass conserves norm ($|\Delta N/N| < 10^{-11}$) and energy ($|\Delta E/E| < 10^{-5}$) while remaining amorphous.
4. **Thermal Relaxation Trend**: Gentle finite-$T$ SPGPE annealing lowers the excess glass energy $\Delta E_{\mathrm{glass}}$ relative to the initial quenched state (or increases local ordering) compared to $T = 0$ kinetic arrest.
5. **Superglass `CS-LWM` Surrogate**: Exact $U(1)$ equivariance ($< 10^{-12}$), machine-precision latent norm conservation ($< 10^{-11}$), roton-ring fidelity superior to `DissipativeLatentBaseline`, and positive CPU speedup.

---

## 4. Benchmark, Archive Verification & Publication Figures

1. **`benchmarks/run_superglass_quench_bench.py`** -> `benchmarks/superglass_quench_benchmark.json` + `benchmarks/superglass_quench_snapshots.npz`.
2. **`benchmarks/verify_superglass_archive.py`** -> verifies SHA-256, all JSON fields, physical inequalities, and snapshot arrays.
3. **`scripts/render_superglass_quench_results.py`** -> generates 3 clean 600 dpi publication figures in `outputs/superglass_quench/`:
   - `superglass_vs_crystal.png`: Side-by-side comparison of Slowly Annealed Crystal vs Rapidly Quenched Superglass at identical density — (a-b) real-space density $\rho/\bar{\rho}$ overlaid with 5/7-fold disclination defect markers; (c-d) twisted-boundary superflow current maps $j_x^{\mathrm{odd}}/j_0$ showing percolating amorphous superflow channels; (e-f) 2D structure factor $\log_{10} S(k_x, k_y)$ showing sharp 6-fold Bragg spots vs isotropic amorphous roton ring!
   - `superglass_quench_and_lifetime.png`: (a) Quench-rate sweep ($|\Psi_6|$, $h_6$, defect fraction, and $f_s$ vs quench time $\tau_Q$); (b) $T=0$ kinetic arrest (norm/energy conservation + $|\Psi_6|(t)$) vs finite-$T$ SPGPE relaxation of excess energy $\Delta E_{\mathrm{glass}}(t)/N$ and ordering.
   - `superglass_cslwm_surrogate.png`: `CS-LWM` vs Fine Oracle vs Dissipative Baseline on amorphous Superglass rollout (radial structure factor $S(k)$ ring retention, particle-number drift, density field comparison, CPU speedup).
