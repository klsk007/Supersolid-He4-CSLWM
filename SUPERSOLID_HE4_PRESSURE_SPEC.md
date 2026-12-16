# SUPERSOLID_HE4_PRESSURE_SPEC.md · High-Pressure Ultra-Low-Temperature Supersolid $^4\mathrm{He}$ Simulation

## Status after numerical audit

The original target statements below describe proposed tests. The [archived sweep](benchmarks/supersolid_he4_benchmark.json)
uses fixed densities and seeded local minima in a finite coherent slab. The fitted
SVP dispersion, uniform spinodal, branch pressure and finite-angle twist response
belong to this model. The density quench shows modulation with low final sixfold
order. The particle-exchanging bath measures a finite-time response. See the
[audit](SUPERSOLID_AUDIT.md) for the separate equal-chemical-potential construction
and the limits on interpretation as solid helium.

## 1. Mission & Scientific Objective

Extend `pxd_md_world.superfluid` (`G:\antigravity\MD World Model`) with a clean, self-contained module **`src/pxd_md_world/superfluid/supersolid.py`** that simulates the **ultra-low-temperature, high-pressure superfluid-to-supersolid quantum phase transition** via **roton softening** in a bounded-below nonlocal $^4\mathrm{He}$ density functional (extended Orsay–Trento / soft-core nonlocal TD-DFT).

The implementation must rigorously demonstrate and quantitatively verify:
1. **Pressure-Driven Roton Softening**:
   - At saturated vapor pressure ($\bar{\rho} = \rho_{\mathrm{SVP}} = 0.021836\ \mathrm{\AA}^{-3}$), the Bogoliubov excitation spectrum reproduces the exact $^4\mathrm{He}$ phonon–maxon–roton dispersion already calibrated in `oracle_ot_gpe.py` ($c_s = 238.0\ \mathrm{m/s}$, maxon near $k \approx 1.10\ \mathrm{\AA}^{-1}$ at $13.8\ \mathrm{K}$, roton minimum at $k_{\mathrm{rot}} = 1.93\ \mathrm{\AA}^{-1}$ with $\Delta_{\mathrm{rot}}/k_B = 8.65\ \mathrm{K}$).
   - As pressure $P$ (mean density $\bar{\rho}$) increases, the roton gap $\Delta_{\mathrm{rot}}(\bar{\rho})$ softens smoothly toward zero, crossing the roton instability threshold $\bar{\rho}_c$ (critical pressure $P_c$ in bar).
2. **Simultaneous Crystalline Order and Superfluidity (True Mean-Field Supersolid Window)**:
   - Above the crystallization threshold, imaginary-time ground-state relaxation on a commensurate 2D periodic box ($L_y / L_x \approx \sqrt{3}/2$) spontaneously breaks continuous translational symmetry into a **6-fold triangular (hexagonal) density crystal** with sharp Bragg peaks in $S(\mathbf{k})$ at $|\mathbf{G}| \approx k_{\mathrm{rot}} \approx 1.9\text{–}2.1\ \mathrm{\AA}^{-1}$ (lattice spacing $a \approx 3.5\text{–}3.8\ \mathrm{\AA}$).
   - Simultaneously, computing the **exact non-classical rotational inertia (NCRI) superfluid fraction $f_s$ via twisted boundary conditions** proves a clear **Supersolid (SS) phase window** with **both**:
     - strong crystalline order ($\mathcal{C} = (\rho_{\max} - \rho_{\min}) / (\rho_{\max} + \rho_{\min}) > 0.25$ and pronounced 6-fold Bragg peaks $S(\mathbf{G})/N \gg 0$), AND
     - substantial global phase-coherent superfluidity ($0.10 < f_s < 0.95$, strictly obeying Leggett's upper bound $0 \le f_s \le f_s^{\mathrm{Leggett}} \le 1$).
   - At even higher pressure, density contrast approaches unity ($\rho_{\min} \to 0$) and $f_s$ drops sharply toward a deeply modulated / insulating-like crystal ($f_s \ll 0.1$).
3. **Real-Time Symplectic Supersolid Dynamics & Finite-Temperature Thermal Effect**:
   - Symplectic Strang split-step real-time evolution of the relaxed supersolid ground state preserves particle number to machine precision ($|\Delta N / N| < 10^{-11}$) and total energy tightly while maintaining stable Bragg peaks and phase coherence.
   - Real-time pressure-quench dynamics (uniform superfluid with tiny seed noise quenched above $P_c$) spontaneously develops roton-wavelength density modulations and crystallizes dynamically.
   - Finite-temperature stochastic projected GPE (`SPGPE`) thermal bath at ultra-low $T$ preserves supersolid order, whereas elevated $T$ thermally degrades/melts crystalline and phase order.

### Scientific Caveat to Document Explicitly
In benchmark reports and figure captions, note the established condensed-matter distinction: ideal defect-free hcp solid $^4\mathrm{He}$ has $f_s = 0$ in exact many-body PIMC (superflow in solid $^4\mathrm{He}$ occurs along dislocations/grain boundaries), whereas this single-order-parameter nonlocal TD-DFT captures **roton-softening mean-field supersolidity** (directly applicable to soft-core/dipolar quantum fluids and phenomenological high-pressure $^4\mathrm{He}$ density functionals).

### Strict Non-Modification & Compatibility Boundaries
- **DO NOT** modify any file inside `upstream/`.
- Keep all existing `pxd_md_world` modules, public exports, and existing `tests/` 100% intact and passing.

---

## 2. Physical Functional & Exact Units (`src/pxd_md_world/superfluid/supersolid.py`)

Reuse exact constants from `oracle_ot_gpe.py` and `units.py`:
- Length: $\mathrm{\AA}$, Time: $\mathrm{fs}$, Energy: $\mathrm{eV}$, Mass: $\mathrm{amu}$, Temperature: $\mathrm{K}$.
- Pressure conversion: `EV_PER_A3_TO_BAR = 1.602176634e6` ($1\ \mathrm{eV/\AA^3} = 1.602176634 \times 10^6\ \mathrm{bar}$).
- Base SVP density: $\rho_{\mathrm{SVP}} = \text{RHO0} = 0.021836\ \mathrm{\AA}^{-3}$.
- Fixed two-body nonlocal kernel at SVP: $\tilde{\mathcal{K}}_{\mathrm{SVP}}(k) = \text{density\_kernel}(k, \text{RHO0})$ in $\mathrm{eV\cdot\AA^3}$ (for 2D slab of thickness $L_z$, $\rho_{2\mathrm{D}} = L_z \rho_{3\mathrm{D}}$ and $\tilde{\mathcal{K}}_{2\mathrm{D}} = \tilde{\mathcal{K}}_{\mathrm{SVP}} / L_z$ so all intensive quantities—$\mu$, $E_{\mathrm{Bog}}(k)$, $P$ in bar—are strictly invariant to $L_z$).

### 2.1 Bounded-Below High-Pressure Energy Functional
For a complex order parameter $\psi(\mathbf{r})$ with density $\rho(\mathbf{r}) = |\psi(\mathbf{r})|^2$ and mean density $\bar{\rho} = \frac{1}{V}\int \rho(\mathbf{r})\,d^d r$:
$$\mathcal{E}[\psi] = \int \left[ \frac{\hbar^2}{2 m_4} |\nabla \psi|^2 + \frac{1}{2} (\rho - \rho_{\mathrm{SVP}})\,\big(\mathcal{K}_{\mathrm{SVP}} * (\rho - \rho_{\mathrm{SVP}})\big) + U_{\mathrm{loc}}(\rho) \right] d^d r$$
where the local high-density stabilization potential is strictly bounded below and vanishes to 2nd order at $\rho_{\mathrm{SVP}}$:
$$U_{\mathrm{loc}}(\rho) = \frac{c_4}{4} (\rho - \rho_{\mathrm{SVP}})^4 + \frac{c_6}{6} (\rho - \rho_{\mathrm{SVP}})^6, \qquad c_4 > 0,\ c_6 \ge 0.$$
*(Note: Because $U_{\mathrm{loc}}(\rho_{\mathrm{SVP}}) = U'_{\mathrm{loc}}(\rho_{\mathrm{SVP}}) = U''_{\mathrm{loc}}(\rho_{\mathrm{SVP}}) = 0$, the uniform SVP state $\bar{\rho} = \rho_{\mathrm{SVP}}$ has **exact** zero chemical potential offset $\mu(\rho_{\mathrm{SVP}}) = 0$, **exact** $P(\rho_{\mathrm{SVP}}) = 0$, and **exact** SVP Bogoliubov phonon–maxon–roton dispersion!)*

Let's verify the uniform-state Bogoliubov dispersion at arbitrary mean density $\bar{\rho}$:
- Effective local second derivative: $U''_{\mathrm{loc}}(\bar{\rho}) = 3 c_4 (\bar{\rho} - \rho_{\mathrm{SVP}})^2 + 5 c_6 (\bar{\rho} - \rho_{\mathrm{SVP}})^4$.
- Uniform-state Bogoliubov squared energy:
  $$E_{\mathrm{Bog}}^2(k; \bar{\rho}) = \varepsilon_0(k)\left[\varepsilon_0(k) + 2\bar{\rho}\left(\tilde{\mathcal{K}}_{\mathrm{SVP}}(k) + U''_{\mathrm{loc}}(\bar{\rho})\right)\right].$$
- **Parameter Calibration of $(c_4, c_6)$**:
  Choose default $(c_4, c_6)$ cleanly (and expose them as constructor arguments) such that:
  1. At $\bar{\rho} = \rho_{\mathrm{SVP}}$, $\Delta_{\mathrm{rot}}/k_B = 8.65\ \mathrm{K}$ (exact).
  2. As $\bar{\rho}$ increases past $\bar{\rho}_c \approx 1.15\text{–}1.30\,\rho_{\mathrm{SVP}}$, the roton gap $\Delta_{\mathrm{rot}}(\bar{\rho})$ softens to zero (i.e. $\min_{k>0} [\varepsilon_0(k) + 2\bar{\rho}(\tilde{\mathcal{K}}_{\mathrm{SVP}}(k) + U''_{\mathrm{loc}}(\bar{\rho}))] < 0$ for $\bar{\rho} > \bar{\rho}_c$, with $P_c$ on the physical tens-of-bar scale, e.g. $10\text{–}35\ \mathrm{bar}$).
  3. Above $\bar{\rho}_c$, the fourth/sixth-order repulsion saturates the roton instability into a smooth, well-resolved **triangular supersolid** with $0.15 \lesssim f_s \lesssim 0.85$ across a broad density/pressure window, and at still higher density transitions toward a deeply modulated solid with $f_s < 0.10$.
  4. Verify mathematically and in unit tests that $\mathcal{E}[\psi]$ is bounded below and that imaginary-time relaxation converges monotonically ($E_{t+1} \le E_t$ with adaptive or sufficiently small $\Delta\tau$).

### 2.2 Class `SupersolidOTGPE(torch.nn.Module)`
Implement in `src/pxd_md_world/superfluid/supersolid.py`:
- Supports 2D (and optionally 3D) periodic grids `(Nx, Ny)` with grid spacing `dx` (or anisotropic `(dx, dy)` so a commensurate hexagonal box $L_y / L_x = \sqrt{3}/2$ can be represented **exactly**!).
  - **Recommended**: Support `dx: float | tuple[float, ...]` cleanly! For example, $N_x = 64, N_y = 64$ with $L_x = 8 a$ and $L_y = 4\sqrt{3} a$ (or $N_x = 64, N_y = 56$ with isotropic `dx = 0.45` $\mathrm{\AA}$, giving $L_y/L_x = 56/64 = 0.875 \approx \sqrt{3}/2 = 0.8660$). Supporting isotropic `dx` AND optional tuple `(dx, dy)` makes hexagonal commensurability exact and effortless.
- **Methods**:
  1. `bogoliubov_spectrum(k, mean_density)` & `roton_gap(mean_density)` returning $(k_{\mathrm{rot}}, \Delta_{\mathrm{rot}}/k_B, \text{is\_unstable})$.
  2. `chemical_potential_field(psi)` & `energy(psi, phase_twist=(0.0, 0.0))`:
     - Under a phase twist $\boldsymbol{\theta} = (\theta_x, \theta_y)$ across the box $(L_x, L_y)$, the shifted wavevector is $\mathbf{k} + \mathbf{q}_\theta$ with $q_{\theta, \alpha} = \theta_\alpha / L_\alpha$, so kinetic energy is $\varepsilon_\theta(\mathbf{k}) = \frac{\hbar^2}{2 m_4} |\mathbf{k} + \mathbf{q}_\theta|^2$.
  3. `thermodynamic_state(psi)`:
     - Computes total energy $E$ (eV), particle number $N = \int |\psi|^2 d^d r$, mean density $\bar{\rho}$, chemical potential $\mu = \frac{1}{N}\mathrm{Re}\int \psi^* \hat{H}_{\mathrm{eff}} \psi\, d^d r$ (eV), and pressure $P = (\mu N - E) / V_{\mathrm{3D}}$ in **bar** (using `slab_thickness` for 2D slabs).
  4. `relax_ground_state(mean_density, *, psi=None, steps=600, dt_fs=1.5, phase_twist=(0.0, 0.0), seed_amplitude=1e-3, seed=0, tol=1e-10)`:
     - Normalized imaginary-time split-step evolution (with optional hexagonal-symmetry or random small seed when starting from uniform density so symmetry breaking is clean and reproducible).
     - Supports `phase_twist` directly so twisted ground states $E(\boldsymbol{\theta})$ are relaxed to tight convergence!
  5. `superfluid_fraction(psi_ground, *, twist=0.05, relax_steps=400, dt_fs=1.5, tol=1e-11)`:
     - Computes exact NCRI superfluid fraction along each axis:
       $$f_s^{(\alpha)} = \frac{2 m_4 L_\alpha^2}{\hbar^2 N} \frac{E(\theta_\alpha) - E(0)}{\theta_\alpha^2}$$
       (using symmetric $\pm \theta$ or verified small $\theta$ so linear-in-$\theta$ drift is zero even if the ground state had tiny residual current), plus `f_s = mean(f_s_axes)` and **Leggett upper bound** $f_s^{\mathrm{Leggett}, \alpha}$ and $f_s^{\mathrm{Leggett}}$.
  6. `crystalline_observables(psi)`:
     - Computes density contrast $\mathcal{C} = (\rho_{\max} - \rho_{\min})/(\rho_{\max} + \rho_{\min})$, minimum/maximum density ratio $\rho_{\min}/\bar{\rho}$, $\rho_{\max}/\bar{\rho}$, 2D static structure factor $S(\mathbf{k}) = \frac{1}{N} |\mathcal{F}[\rho - \bar{\rho}]|^2 \Delta V^2$ (properly normalized so $S(\mathbf{G}) / N$ is intensive!), peak Bragg intensity $S_{\max}/N$, peak wavevector $k_{\mathrm{peak}}$, and 6-fold rotational symmetry score $h_6 \in [0, 1]$ around the Bragg ring $|\mathbf{k}| \approx k_{\mathrm{peak}}$.
  7. `step(psi, dt_fs, *, phase_twist=(0.0, 0.0))` & `rollout(psi, steps, dt_fs, ...)`:
     - Exact symmetric Strang split-step real-time symplectic integrator (strictly unitary, machine-precision norm conservation).
  8. `step_spgpe(psi, dt_fs, temperature_k, mu_target, *, gamma_0=0.02, generator=None)`:
     - Finite-temperature stochastic projected GPE step (reusing `T_LAMBDA_K` and `KB_EV_PER_K`) for ultra-low-$T$ stability vs. high-$T$ thermal melting demonstrations.

---

## 3. Verification Suite (`tests/test_supersolid_he4.py`)

Write fast, deterministic CPU unit tests (`pytest -q tests/test_supersolid_he4.py` runs in $< 20\ \mathrm{s}$) verifying:
1. **SVP Exact Reduction**: At $\bar{\rho} = \rho_{\mathrm{SVP}}$, `SupersolidOTGPE` reproduces $c_s = 238.0\ \mathrm{m/s}$ and roton minimum $(k_{\mathrm{rot}} = 1.93\ \mathrm{\AA}^{-1}, \Delta_{\mathrm{rot}}/k_B = 8.65\ \mathrm{K})$ to $< 10^{-3}$ relative error, with $P(\rho_{\mathrm{SVP}}) = 0$.
2. **Pressure-Driven Roton Softening**: Increasing $\bar{\rho}$ monotonically decreases $\Delta_{\mathrm{rot}}(\bar{\rho})$ until crossing zero at $\bar{\rho}_c$.
3. **Uniform Superfluid Phase ($P < P_c$)**: Ground state stays uniform ($\mathcal{C} < 10^{-4}$, $S_{\max}/N < 10^{-6}$) and twisted-boundary superfluid fraction satisfies $|f_s - 1.0| < 10^{-4}$.
4. **Supersolid Phase ($P > P_c$)**: Ground state spontaneously forms a modulated crystal ($\mathcal{C} > 0.25$, $S_{\max}/N > 10^{-2}$ at $k_{\mathrm{peak}} \in [1.6, 2.3]\ \mathrm{\AA}^{-1}$), AND simultaneously maintains substantial superfluidity ($0.10 < f_s < 0.95$) strictly satisfying Leggett's bound $0 < f_s \le f_s^{\mathrm{Leggett}} + 10^{-4} < 1$.
5. **High-Pressure Deep Crystal / Superfluid Suppression**: Further increasing density drives $f_s$ significantly lower than in the supersolid peak window (monotonic drop of $f_s$ with increasing density modulation).
6. **Real-Time Symplectic Conservation**: Real-time Strang rollout of the supersolid state conserves particle number ($|\Delta N / N| < 10^{-11}$) and energy ($|\Delta E / E| < 10^{-5}$) while preserving crystalline contrast.
7. **Finite-Temperature Thermal Effect**: Ultra-low $T$ ($T = 0.05\ \mathrm{K}$) preserves supersolid contrast, whereas elevated $T$ strongly increases fluctuations / degrades crystalline order.

---

## 4. Benchmark, Archive Verification & Visualization

1. **`benchmarks/run_supersolid_he4_bench.py`**:
   - Sweeps density $\bar{\rho}/\rho_{\mathrm{SVP}}$ across the full phase diagram (e.g. 14–18 points covering Uniform SF → Roton Softening → Supersolid Window → Deeply Modulated Solid) on a commensurate 2D grid (e.g. $64 \times 56$ or $64 \times 64$ with hexagonal aspect ratio, $\Delta x \approx 0.45\ \mathrm{\AA}$).
   - Records for each point: $\bar{\rho}$, $P$ (bar), $\mu$ (K), $\Delta_{\mathrm{rot}}/k_B$ (K), $\mathcal{C}$, $\rho_{\min}/\bar{\rho}$, $\rho_{\max}/\bar{\rho}$, $S_{\max}/N$, $k_{\mathrm{peak}}$, $h_6$, $f_s^{(x)}$, $f_s^{(y)}$, $f_s$, $f_s^{\mathrm{Leggett}}$, and phase classification (`superfluid`, `supersolid`, `deep_solid`).
   - Runs a real-time symplectic stability trajectory of a representative supersolid state AND a real-time pressure-quench crystallization trajectory AND a finite-$T$ SPGPE temperature sweep ($T = 0.05\ \mathrm{K}, 0.5\ \mathrm{K}, 1.5\ \mathrm{K}, 2.5\ \mathrm{K}$).
   - Saves structured JSON to `benchmarks/supersolid_he4_benchmark.json` and field snapshots (`rho`, `phase`, `S_k`, quench frames) to `benchmarks/supersolid_he4_snapshots.npz`.
2. **`benchmarks/verify_supersolid_archive.py`**:
   - Validates all required JSON keys, physical inequalities ($0 \le f_s \le f_s^{\mathrm{Leggett}} \le 1$, SF $f_s \approx 1$, SS window existence, conservation tolerances), and `.npz` snapshot integrity.
3. **`scripts/render_supersolid_he4_results.py`**:
   - Generates clean, publication-grade PNG figures in `outputs/supersolid_he4/`:
     - `supersolid_phase_diagram.png`: (a) Bogoliubov dispersion softening $E_{\mathrm{Bog}}(k; P)$ vs $k$ at multiple pressures; (b) Phase diagram vs Pressure $P$ (bar) showing $f_s$, $f_s^{\mathrm{Leggett}}$, density contrast $\mathcal{C}$, and Bragg peak $S_{\max}/N$ with shaded SF / Supersolid / Deep Solid regimes.
     - `supersolid_states_gallery.png`: 3×3 gallery comparing Uniform SF, Supersolid, and Deep Solid — columns: real-space density $\rho(x,y)/\bar{\rho}$, phase $\arg\psi(x,y)$ (or superflow current under twist), and 2D structure factor $\log_{10} S(k_x, k_y)$ showing the 6-fold hexagonal Bragg ring.
     - `supersolid_dynamics_and_melting.png`: (a) Real-time symplectic energy/norm conservation & contrast stability; (b) Real-time pressure-quench crystallization $S_{\max}(t)/N$ and contrast $\mathcal{C}(t)$; (c) Finite-temperature SPGPE melting curve vs $T$ (K).
