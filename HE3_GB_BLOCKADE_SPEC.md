# HE3_GB_BLOCKADE_SPEC.md · $^3\mathrm{He}$ Impurity Segregation & Grain-Boundary Superflow Blockade in High-Pressure Solid $^4\mathrm{He}$

> **Scope after numerical audit.** The objectives below record the original hypotheses
> and target thresholds. The [revised benchmark](benchmarks/he3_gb_blockade_benchmark.json)
> tests a finite coherent slab with classical impurities. At fixed registry the core
> can beat the interior, yet the screened flank costs less than either. The twist
> response depends on relaxation budget. The grand-canonical bath alters the density
> and the phase-only response. These runs cannot establish equilibrium binding,
> unbinding, melting, or restoration of superflow. For many-body context see
> [Boninsegni et al., Phys. Rev. Lett. 96, 105301](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.96.105301).
> Timing is hardware dependent. Compare both the fine reference and the same oracle
> at the learned model's larger time step, together with the corresponding errors.

## 1. Mission & Scientific Objective

Extend `pxd_md_world.superfluid` (`G:\antigravity\MD World Model`) with a clean, self-contained module **`src/pxd_md_world/superfluid/he3_gb_blockade.py`** that models one of the most famous open puzzles in solid $^4\mathrm{He}$ physics: **how minute concentrations of mobile $^3\mathrm{He}$ impurities bind to crystalline defect cores (grain boundaries / dislocations) at ultra-low temperatures, pinch off defect-channel superflow, and thermally unbind as temperature increases**.

Build directly on the existing `SupersolidOTGPE`, `build_bicrystal_grain_boundary`, spectral impurity coupling (`impurity_kernel`, `pair_energy_forces`), `SPGPEThermostat`, and `CS-LWM` infrastructure—without modifying `upstream/` or breaking any existing API or test.

The implementation must quantitatively demonstrate and verify four physical phenomena:
1. **Thermodynamic Binding of $^3\mathrm{He}$ to Tilt Grain Boundaries ($\Delta E_{\mathrm{bind}} < 0$)**:
   - Model mobile $^3\mathrm{He}$ atoms (exact mass `HE3_MASS_AMU = 3.016029`) coupled to the $^4\mathrm{He}$ field via the bandlimited zero-egg-box spectral excluded-volume repulsive potential (`impurity_kernel` — physically reflecting $^3\mathrm{He}$'s larger zero-point molar volume in solid $^4\mathrm{He}$) plus short-range $^3\mathrm{He}$–$^3\mathrm{He}$ pair repulsion.
   - Scan a single $^3\mathrm{He}$ impurity across the transverse coordinate $y \in [0, L_y)$ of the relaxed high-pressure bicrystal (`build_bicrystal_grain_boundary`), computing the relaxed excess energy landscape $E_{\mathrm{imp}}(y)$!
   - Prove quantitatively that the energy minimum sits **at the tilt grain-boundary core** with a clear negative binding energy $\Delta E_{\mathrm{bind}} = E_{\mathrm{imp}}(y_{\mathrm{GB}}) - E_{\mathrm{imp}}(y_{\mathrm{bulk}}) < 0$ (on the physical sub-Kelvin to few-Kelvin scale, e.g. $|\Delta E_{\mathrm{bind}}|/k_B \sim 0.3\text{–}3.0\ \mathrm{K}$).
2. **Concentration-Dependent Grain-Boundary Superflow Blockade**:
   - Place $M \in \{0, 2, 4, 6, 8, 12\}$ mobile $^3\mathrm{He}$ impurities along the bicrystal grain boundaries (relaxed simultaneously with the $^4\mathrm{He}$ field under a parallel phase twist $\theta = 0.05\ \mathrm{rad}$).
   - Measure the grain-boundary superflow current $j_{\mathrm{GB}}(M)$, bulk current $j_{\mathrm{bulk}}(M)$, current enhancement ratio $j_{\mathrm{GB}}(M)/j_{\mathrm{bulk}}(M)$, and parallel superfluid fraction $f_s^{\parallel}(M)$.
   - Prove quantitatively that increasing $^3\mathrm{He}$ coverage monotonically **chokes/pinches off the grain-boundary superflow channel**, reducing the excess grain-boundary superfluidity $\Delta f_s^{\mathrm{GB}}(M) = f_s^{\parallel}(M) - f_s^{\mathrm{bulk}}$ sharply (e.g. by $> 50\%$ or even driving $f_s^{\parallel}(M) < f_s^{\mathrm{bulk}}$ at full blockade!).
3. **Real-Time Symplectic Capture & Channel Clogging**:
   - Release mobile $^3\mathrm{He}$ impurities near the grain boundary with zero/small initial velocity and evolve the coupled $(\psi, \mathbf{R}, \mathbf{P})$ system in real time with exact Strang symplectic splitting (`step_with_impurities`).
   - Verify machine-precision norm conservation ($|\Delta N / N| < 10^{-11}$) and tight total Hamiltonian energy conservation ($|\Delta E / E| < 10^{-5}$), while showing spontaneous migration/oscillation into the grain-boundary potential well and real-time local suppression of the superflow channel.
4. **Finite-Temperature Thermal Unbinding ($T$-Sweep) & `CS-LWM` Coupled Surrogate**:
   - Perform a finite-temperature Langevin/SPGPE sweep ($T \in [0.05, 0.25, 0.60, 1.20]\ \mathrm{K}$, with thermal kicks on mobile $^3\mathrm{He}$ + weak thermal damping on the field) showing that at ultra-low $T \ll |\Delta E_{\mathrm{bind}}|/k_B$, $^3\mathrm{He}$ impurities remain trapped on the grain boundary (high GB occupancy, blocked superflow), whereas raising $T$ toward $|\Delta E_{\mathrm{bind}}|/k_B$ thermally unbinds $^3\mathrm{He}$ into the bulk, **partially recovering grain-boundary superflow** before higher $T$ thermally degrades the crystal!
   - Train/evaluate a coupled `CS-LWM` surrogate (using `RotonAutoencoder` + `LatentHamiltonian` with spectral particle-mesh impurity coupling + `UnitarySymplecticIntegrator`) on coupled bicrystal + mobile $^3\mathrm{He}$ trajectories, proving exact $U(1)$ equivariance, machine-precision latent norm conservation, accurate impurity force/trajectory tracking, and CPU rollout speedup over the fine-grid coupled oracle.

### Scientific Caveat to Document Explicitly
Note clearly in captions and JSON metadata that this is a mesoscopic mean-field $^4\mathrm{He}$ functional coupled to classical/semiclassical mobile $^3\mathrm{He}$ excluded-volume impurities (whereas exact many-body PIMC predicts zero bulk $f_s$ in defect-free hcp $^4\mathrm{He}$ and quantum-exchange Fermi statistics for $^3\mathrm{He}$).

### Strict Non-Modification & Compatibility Boundaries
- **DO NOT** modify any file inside `upstream/`.
- Keep all existing `pxd_md_world` modules, public exports, and all 182 existing tests 100% intact and passing.
- All tests and benchmarks must run fast and deterministically on CPU (`torch 2.12.1+cpu`).

---

## 2. Module & API Design (`src/pxd_md_world/superfluid/he3_gb_blockade.py`)

Implement cleanly reusing `SupersolidOTGPE`, `impurity_kernel`, `pair_energy_forces`, `particle_velocity`, `ACCEL`, `HBAR_EV_FS`, `KB_EV_PER_K`:
- Constant: `HE3_MASS_AMU = 3.016029`.
- Class **`CoupledSupersolidHe3Oracle(torch.nn.Module)`** wrapping a `SupersolidOTGPE` instance plus spectral $^3\mathrm{He}$ impurity coupling (`impurity_strength`, `impurity_width`, `pair_depth`, `pair_distance` — use purely repulsive or short-range repulsive $^3\mathrm{He}$–$^3\mathrm{He}$ pair potential so $^3\mathrm{He}$ atoms don't artificially collapse onto the exact same coordinate!):
  - `impurity_potential(positions)`, `forces(psi, positions)`, `energy(psi, positions, momenta, masses, phase_twist=(0.0, 0.0))`
  - `relax_coupled(psi_init, positions, *, steps, dt_fs, phase_twist=(0.0, 0.0), relax_impurities=False, imp_lr=...)`
  - `step(psi, positions, momenta, masses, dt_fs, *, phase_twist=(0.0, 0.0), wrap_positions=True)` — exact symmetric Strang split-step symplectic integrator on $(\psi, \mathbf{R}, \mathbf{P})$!
  - `rollout(...)`
- Experiment functions:
  1. `scan_gb_binding_landscape(coupled_oracle, psi_bicrystal, *, y_samples=25, ...)`: scans $^3\mathrm{He}$ transverse position across the bicrystal, returning $E_{\mathrm{imp}}(y)$ in K, $y_{\mathrm{GB}}$, $y_{\mathrm{bulk}}$, and $\Delta E_{\mathrm{bind}}/k_B$ (K).
  2. `sweep_he3_blockade(coupled_oracle, psi_bicrystal, counts=(0, 2, 4, 6, 8, 12), *, twist=0.05, ...)`: measures $f_s^{\parallel}(M)$, $j_{\mathrm{GB}}(M)/j_{\mathrm{bulk}}(M)$, channel current profiles, and blockade fraction vs $^3\mathrm{He}$ count $M$.
  3. `simulate_realtime_he3_capture(coupled_oracle, psi_bicrystal, ...)`: real-time symplectic capture trajectory verifying norm/energy conservation and impurity migration into the grain boundary.
  4. `sweep_thermal_unbinding(coupled_oracle, psi_bicrystal, temperatures_k=(0.05, 0.25, 0.60, 1.20), ...)`: finite-$T$ Langevin/SPGPE sweep measuring GB occupancy fraction and effective parallel superflow vs $T$.
  5. `benchmark_he3_gb_cslwm(coupled_oracle, psi_bicrystal, ...)`: trains & evaluates `CS-LWM` (with spectral particle-mesh impurity coupling) vs fine oracle & dissipative baseline on coupled bicrystal + $^3\mathrm{He}$ trajectories.

Export key public symbols in `src/pxd_md_world/superfluid/__init__.py`.

---

## 3. Verification Suite (`tests/test_he3_gb_blockade.py`)

Fast deterministic CPU unit tests (`pytest -q tests/test_he3_gb_blockade.py` runs in $< 30\ \mathrm{s}$) verifying:
1. **Zero-Egg-Box Spectral Force Exactness**: On a uniform field, analytic $^3\mathrm{He}$ force is zero to machine precision ($< 10^{-13}$); on a modulated bicrystal field, analytic force matches finite-difference $-\nabla_{\mathbf{R}} E$ to $< 10^{-6}$ relative error.
2. **Grain-Boundary Binding Energy**: $\Delta E_{\mathrm{bind}} = E_{\mathrm{imp}}(y_{\mathrm{GB}}) - E_{\mathrm{imp}}(y_{\mathrm{bulk}}) < 0$ with minimum localized at the grain boundary.
3. **Superflow Blockade by $^3\mathrm{He}$**: Placing $^3\mathrm{He}$ impurities along the grain boundaries significantly reduces $j_{\mathrm{GB}}$ and $f_s^{\parallel}$ compared to the clean bicrystal ($M = 0$).
4. **Real-Time Symplectic Conservation**: Coupled $(\psi, \mathbf{R}, \mathbf{P})$ Strang rollout conserves particle number ($|\Delta N/N| < 10^{-11}$) and total energy ($|\Delta E/E| < 10^{-5}$).
5. **Thermal Unbinding Trend**: Elevated temperature reduces $^3\mathrm{He}$ grain-boundary occupancy compared to ultra-low $T$.
6. **Coupled `CS-LWM` Surrogate**: Exact $U(1)$ equivariance ($< 10^{-12}$), machine-precision latent norm conservation ($< 10^{-11}$), and positive speedup over the fine coupled oracle.

---

## 4. Benchmark, Archive Verification & Publication Figures

1. **`benchmarks/run_he3_gb_blockade_bench.py`** -> `benchmarks/he3_gb_blockade_benchmark.json` + `benchmarks/he3_gb_blockade_snapshots.npz`.
2. **`benchmarks/verify_he3_gb_blockade_archive.py`** -> verifies SHA-256, all JSON fields, physical inequalities, and snapshot arrays.
3. **`scripts/render_he3_gb_blockade_results.py`** -> generates 3 clean 600 dpi publication figures in `outputs/he3_gb_blockade/`:
   - `he3_gb_binding_and_blockade.png`: (a) Transverse $^3\mathrm{He}$ binding energy landscape $E_{\mathrm{imp}}(y)/k_B$ overlaid with GB locations; (b) Superflow blockade curves $f_s^{\parallel}(M)$ and $j_{\mathrm{GB}}(M)/j_{\mathrm{bulk}}$ vs $^3\mathrm{He}$ count $M$; (c) Side-by-side superflow current maps $j_x^{\mathrm{odd}}(x,y)/j_0$ for clean bicrystal ($M=0$) vs $^3\mathrm{He}$-clogged bicrystal ($M=12$, with $^3\mathrm{He}$ markers).
   - `he3_gb_capture_and_unbinding.png`: (a) Real-time symplectic $^3\mathrm{He}$ capture trajectories $y_I(t)$ into the GB well + norm/energy conservation inset; (b) Thermal unbinding sweep vs $T$ (K) showing GB occupancy fraction dropping and superflow partially recovering before high-$T$ melting.
   - `he3_gb_cslwm_surrogate.png`: Coupled `CS-LWM` vs Fine Oracle vs Dissipative Baseline (impurity trajectory RMSE, Bragg/field fidelity, latent norm conservation, CPU speedup).
