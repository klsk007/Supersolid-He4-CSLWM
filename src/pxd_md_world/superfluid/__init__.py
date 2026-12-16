"""Superfluid helium-4 in Å, fs, eV and amu.

The fine field has one complex amplitude per voxel. Latent fields add
a final sub-band axis. In both solvers a state is (field, positions,
momenta), with momenta = masses[:, None] * velocities in amu Å/fs.
"""

from .autoencoder import (
    RotonAutoencoder,
    UVComplexAutoencoder,
    autoencoder_loss,
    mass_current,
    plaquette_winding,
    pseudo_vorticity,
    subband_wavevectors,
)
from .hamiltonian import LatentHamiltonian
from .he3_gb_blockade import (
    HE3_MASS_AMU,
    CoupledSupersolidHe3Oracle,
    benchmark_he3_gb_cslwm,
    scan_gb_binding_landscape,
    simulate_realtime_he3_capture,
    sweep_he3_blockade,
    sweep_thermal_unbinding,
)
from .integrator import DissipativeLatentBaseline, LatentTrajectory, UnitarySymplecticIntegrator
from .oracle_ot_gpe import (
    ANGSTROM_PER_FS_TO_M_S,
    HBAR_EV_FS,
    HE4_MASS_AMU,
    KINETIC_EV_A2,
    RHO0,
    OTGPEOracle,
    bogoliubov_energy,
    density_kernel,
)
from .spgpe_thermostat import T_LAMBDA_K, SPGPEThermostat
from .superglass_quench import (
    benchmark_superglass_cslwm,
    bond_orientational_order,
    detect_droplet_centroids,
    quench_protocol,
    simulate_superglass_lifetime,
    sweep_quench_rates,
)
from .supersolid import EV_PER_A3_TO_BAR, SupersolidOTGPE
from .supersolid_3d_vortex import (
    CSLWM3DResult,
    MeltingSweep,
    Reconnection3DResult,
    SupersolidOTGPE3D,
    benchmark_3d_supersolid_cslwm,
    extract_vortex_points_3d,
    imprint_3d_orthogonal_vortices,
    plaquette_winding_3d,
    simulate_3d_vortex_reconnection,
    sweep_vortex_induced_melting,
    vortex_line_length_3d,
)
from .supersolid_cslwm import SupersolidCSLWMTrainer, train_supersolid_cslwm
from .supersolid_dynamics import (
    build_bicrystal_grain_boundary,
    compare_vortex_pinning,
    compute_dual_goldstone_spectra,
    compute_maxwell_coexistence,
    imprint_supersolid_vortex_pair,
    verify_supersolid_3d,
)

__all__ = [
    "ANGSTROM_PER_FS_TO_M_S",
    "EV_PER_A3_TO_BAR",
    "HBAR_EV_FS",
    "HE3_MASS_AMU",
    "HE4_MASS_AMU",
    "KINETIC_EV_A2",
    "RHO0",
    "T_LAMBDA_K",
    "CSLWM3DResult",
    "CoupledSupersolidHe3Oracle",
    "DissipativeLatentBaseline",
    "LatentHamiltonian",
    "LatentTrajectory",
    "MeltingSweep",
    "OTGPEOracle",
    "Reconnection3DResult",
    "RotonAutoencoder",
    "SPGPEThermostat",
    "SupersolidCSLWMTrainer",
    "SupersolidOTGPE",
    "SupersolidOTGPE3D",
    "UVComplexAutoencoder",
    "UnitarySymplecticIntegrator",
    "autoencoder_loss",
    "benchmark_3d_supersolid_cslwm",
    "benchmark_he3_gb_cslwm",
    "benchmark_superglass_cslwm",
    "bogoliubov_energy",
    "bond_orientational_order",
    "build_bicrystal_grain_boundary",
    "compare_vortex_pinning",
    "compute_dual_goldstone_spectra",
    "compute_maxwell_coexistence",
    "density_kernel",
    "detect_droplet_centroids",
    "extract_vortex_points_3d",
    "imprint_3d_orthogonal_vortices",
    "imprint_supersolid_vortex_pair",
    "mass_current",
    "plaquette_winding",
    "plaquette_winding_3d",
    "pseudo_vorticity",
    "quench_protocol",
    "scan_gb_binding_landscape",
    "simulate_3d_vortex_reconnection",
    "simulate_realtime_he3_capture",
    "simulate_superglass_lifetime",
    "subband_wavevectors",
    "sweep_he3_blockade",
    "sweep_quench_rates",
    "sweep_thermal_unbinding",
    "sweep_vortex_induced_melting",
    "train_supersolid_cslwm",
    "verify_supersolid_3d",
    "vortex_line_length_3d",
]
