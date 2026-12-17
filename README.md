# CVNO

PyTorch implementation and benchmark scripts for **Continuous-Time Equivariant Velocity Neural Operators for Condensed-Matter Molecular Dynamics**.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg)](requirements.txt)

## Overview

CVNO formulates force-free molecular dynamics propagation as a local continuous-time trajectory operator rather than a fixed-stride discrete map. Given an atomic state $(\mathbf{r}_0, \mathbf{v}_0)$, an $O(3)$-equivariant message-passing encoder with traceless $l=2$ quadrupole couplings outputs weights over $K=128$ zero-anchored Gaussian velocity modes and their analytical error-function integrals, algebraically guaranteeing:

- initial-value continuity ($\Delta\hat{\mathbf{r}}_i(0)=\mathbf{0}$, $\hat{\mathbf{v}}_i(0)=\mathbf{v}_{0,i}$);
- exact kinematic consistency ($\mathrm{d}\Delta\hat{\mathbf{r}}_i/\mathrm{d}t=\hat{\mathbf{v}}_i(t)$);
- exact center-of-mass momentum conservation ($\sum_i m_i\hat{\mathbf{v}}_i(t)=\sum_i m_i\mathbf{v}_{0,i}$);
- $O(3)$ rotation and parity-inversion equivariance.

Analytical initial curvature $\hat{\mathbf{a}}_0 = \partial_t\hat{\mathbf{v}}|_{t=0}$ drives adaptive time stepping coupled to a canonical CSVR thermostat, while $1\ \mathrm{fs}$ sub-step velocities can be queried directly from the temporal basis to reconstruct VDOS and VACF spectra without coarse-grid Nyquist truncation.

## Repository Layout

```text
CVNO/
├── operator_model.py        # MassWeightedVelocityOperator, O(3) quadrupole MPNN, Gaussian/erf basis
├── cell_list_3d.py          # GPU O(N) 3D periodic voxel neighbor list and CSVR step
├── losses.py                # Multi-lag trajectory, species log-KE, a0 tangent, and semigroup losses
├── rollout.py               # Arbitrary-stride, 1 fs sub-step, and curvature-adaptive NVT rollouts
├── thermostat.py            # Bussi-Donadio-Parrinello CSVR thermostat (N_f = 3N - 3)
├── observables.py           # VDOS, periodic RDF, histogram overlap, Einstein MSD, Green-Kubo VACF
├── train.py                 # Standalone NVE trajectory training entry point
├── test_operator.py         # Unit tests for conservation laws, O(3) parity, and GPU cell-list
├── data/mp_structures/      # Official Materials Project structures for the 12 MACE-MP-0 benchmarks
└── scripts/                 # Benchmark training and evaluation scripts
    ├── generate_3d_foundation_data.py
    ├── bto_benchmark.py
    ├── diffusion_benchmark.py
    └── quartz_scaling_3d.py
```

## Installation & Verification

```bash
git clone https://github.com/SuthPhy2Ai/CVNO.git
cd CVNO
pip install -r requirements.txt
python test_operator.py
```

Core training, rollout, and unit tests (`test_operator.py`, Tests A–H) require only `torch` and `numpy`. Reference MD generation and Materials Project structure loading additionally use `ase`, `pymatgen`, and `mace-torch`.

## Running Benchmarks

```bash
# 1. Generate MACE-MP-0 NVE reference data from Materials Project structures & train
python scripts/generate_3d_foundation_data.py --out-dir data/mp_crystals --model-path medium --device cuda
python train.py --data data/mp_crystals/pv_BaTiO3.npz --out runs/pv_BaTiO3 --device cuda

# 2. 320-atom BaTiO3 benchmark (uses the public qNEP/DFT BaTiO3 trajectory from TrajCast)
python scripts/bto_benchmark.py --data-dir /path/to/bto320 --out-dir runs/bto320 --device cuda

# 3. Superionic Li2S and molten LiCl diffusive transport
python scripts/diffusion_benchmark.py --system superionic_Li2S --out-dir runs/diffusion --device cuda
python scripts/diffusion_benchmark.py --system molten_LiCl --out-dir runs/diffusion --device cuda

# 4. Orthorhombic alpha-SiO2 O(N) GPU scaling (144 to 21,600 atoms)
python scripts/quartz_scaling_3d.py --out-dir runs/quartz_scaling --device cuda
```

## License

Released under the [MIT License](LICENSE).
