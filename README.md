# Supersolid-He4-CSLWM

[![arXiv](https://img.shields.io/badge/arXiv-2612.24987-b31b1b.svg)](https://arxiv.org/abs/2612.24987)

> **Paper**: Xin Chen, *Don't Open the Box: Evolving Matter in Latent Space with Self-Consistent Electro-Atomic World Models*, [arXiv:2612.24987](https://arxiv.org/abs/2612.24987) (2026).

High-pressure, ultra-low-temperature **supersolid $^4\mathrm{He}$** simulations built on a bounded-below nonlocal roton-calibrated density functional (`SupersolidOTGPE`) and a **$U(1)$-equivariant Complex-Symplectic Latent World Model (`CS-LWM`)**.

### Animated Demonstrations

#### 1. High-Pressure Supersolid $^4\mathrm{He}$: 3D Vortex Pinning & $^3\mathrm{He}$ Grain-Boundary Capture
![High-pressure supersolid 4He 3D vortex reconnection delay and 3He grain-boundary capture](docs/assets/supersolid_3d_vortex_and_he3_gb.gif)

#### 2. Rapid-Quench Amorphous Superglass $^4\mathrm{He}$ (`U(1) CS-LWM` vs. Dissipative CNN)
![Rapid-quench amorphous superglass 4He U(1) CS-LWM vs unconstrained CNN](docs/assets/superglass_quench_cslwm.gif)

All five studies, benchmark archives, 16 publication-grade 600 dpi figures, and unit tests have undergone a full independent scientific & numerical audit ([SUPERSOLID_AUDIT.md](./SUPERSOLID_AUDIT.md)).

---

## Studies & Key Findings

1. **High-Pressure Roton Softening & Supersolid Phase Diagram** ([SPEC](./SUPERSOLID_HE4_PRESSURE_SPEC.md))
   - Exact SVP $^4\mathrm{He}$ Bogoliubov phonon–maxon–roton spectrum ($c_s = 238.0\ \mathrm{m/s}$, $\Delta_{\mathrm{rot}}/k_B = 8.650\ \mathrm{K}$ at $k_{\mathrm{rot}} = 1.93\ \mathrm{\AA}^{-1}$).
   - Uniform-state roton instability at $P_c = 14.02\ \mathrm{bar}$ ($\bar{\rho}_c / \rho_{\mathrm{SVP}} = 1.1581$), spontaneously forming a 2D hexagonal supersolid ($a = 3.628\ \mathrm{\AA}$) with simultaneous crystalline order and twisted-boundary superfluidity ($0 < f_s \le f_s^{\mathrm{Leggett}} < 1$), transitioning into a deeply modulated solid at higher pressure.
   - Real-time Strang symplectic conservation: particle-number drift $\sim 10^{-16}$, energy drift $\sim 10^{-9}$; real-time pressure quench crystallization and finite-$T$ SPGPE thermal degradation.

2. **Quantum Vortex Pinning, Dual Goldstone Modes, Grain-Boundary Superflow & 3D Supersolid** ([SPEC](./SUPERSOLID_EXTENDED_SPEC.md))
   - **Vortex pinning**: Quantized $(+1, -1)$ vortex cores localize in interstitial minima with exact $\pm 1$ winding conservation and **74.1%** dipole-drift suppression relative to the uniform superfluid.
   - **Dual Goldstone modes**: Uniform superfluid sound ($239\ \mathrm{m/s}$) splits into a slow superfluid-phase mode ($86\ \mathrm{m/s}$) and a fast crystal-lattice phonon ($525\ \mathrm{m/s}$).
   - **Grain-boundary superflow & 3D supersolid**: Bicrystal tilt grain boundaries enhance parallel superflow current over the deep-solid bulk; $24^3$ 3D relaxation produces 12 sharp Bragg peaks with $0 < f_s^{\mathrm{3D}} < f_s^{\mathrm{Leggett, 3D}}$.

3. **$^3\mathrm{He}$ Impurity Segregation & Grain-Boundary Superflow Blockade** ([SPEC](./HE3_GB_BLOCKADE_SPEC.md))
   - Excluded-volume mobile $^3\mathrm{He}$ impurities bind preferentially to tilt grain-boundary cores, monotonically suppressing grain-boundary superflow with increasing coverage, with real-time symplectic capture and partial thermal unbinding under finite-$T$ baths.

4. **3D Supersolid Multi-Vortex Reconnection & Vortex-Induced Melting** ([SPEC](./SUPERSOLID_3D_VORTEX_SPEC.md))
   - 3D orthogonal vortex filaments thread interstitial crystal channels, exhibiting delayed reconnection relative to the uniform 3D superfluid and fragmenting into pinned loops.
   - Increasing vortex density $n_v$ toward $a^{-2}$ progressively disorders and melts the hexagonal Bragg peaks into an amorphous ring ($h_6: 1.00 \to 0.17$).

5. **Rapid-Quench Superglass Formation & Relaxation Lifetime** ([SPEC](./SUPERGLASS_QUENCH_SPEC.md))
   - Instantaneous high-pressure quench freezes into a disordered solid with 5/7-fold disclination defects and an isotropic scattering ring while retaining higher superfluid fraction ($f_s = 0.112$) than the slowly annealed crystal ($f_s = 0.103$) at identical density, kinetically arrested at $T=0$ and slowly relaxing under finite-$T$ annealing.

---

## Audited `CS-LWM` Conservation & Speedup Summary

All `CS-LWM` surrogates preserve exact $U(1)$ phase equivariance ($\sim 10^{-15}$) and latent particle number ($\sim 10^{-15}\text{–}10^{-16}$), outperforming unconstrained dissipative baselines by $7\text{–}24\times$ on Bragg/roton-ring fidelity. Fair post-audit CPU timing comparisons (including cached propagators and a matched-step direct solver control) show:

| Benchmark | Speedup vs fine-step solver | Speedup vs matched-step solver |
| :--- | ---: | ---: |
| 2D supersolid | 3.74× | 0.71× |
| $^3\mathrm{He}$ coupled grain boundary | 2.98× | 0.44× |
| 3D supersolid vortices | 7.07× | **2.05×** |
| Large-grid superglass | 9.15× | **1.45×** |

> **Scientific Scope & Caveats**: This repository implements a single-order-parameter **mean-field** nonlocal $^4\mathrm{He}$ density functional (capturing roton-softening supersolidity and mesoscopic defect-channel dynamics). In exact many-body Path Integral Monte Carlo (PIMC), ideal defect-free hcp solid $^4\mathrm{He}$ has $f_s = 0$ (superflow occurs along dislocations/grain boundaries), and $^3\mathrm{He}$ obeys fermionic quantum exchange. See [SUPERSOLID_AUDIT.md](./SUPERSOLID_AUDIT.md) for the full referee-level technical audit, mesh-refinement notes, and matched-step solver controls.

---

## Gallery Highlights

| Phase Diagram & Roton Softening | Supersolid Superflow Channels |
| :---: | :---: |
| ![Phase diagram](./outputs/supersolid_he4/supersolid_phase_diagram.png) | ![States gallery](./outputs/supersolid_he4/supersolid_states_gallery.png) |

| Dual Goldstone Modes | $^3\mathrm{He}$ Grain-Boundary Blockade |
| :---: | :---: |
| ![Dual Goldstone](./outputs/supersolid_he4/supersolid_dual_goldstone.png) | ![He-3 blockade](./outputs/he3_gb_blockade/he3_gb_binding_and_blockade.png) |

| 3D Vortex Reconnection | Superglass vs Crystal |
| :---: | :---: |
| ![3D vortices](./outputs/supersolid_3d_vortex/supersolid_3d_vortex_reconnection.png) | ![Superglass](./outputs/superglass_quench/superglass_vs_crystal.png) |

---

## Quickstart

```bash
pip install -e ".[dev]"

# Run all unit tests
pytest -q

# Verify all five benchmark archives (SHA-256 + physical invariants)
python benchmarks/verify_supersolid_archive.py
python benchmarks/verify_supersolid_extended_archive.py
python benchmarks/verify_he3_gb_blockade_archive.py
python benchmarks/verify_supersolid_3d_vortex_archive.py
python benchmarks/verify_superglass_archive.py
```
