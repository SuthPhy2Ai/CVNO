"""Bussi-Donadio-Parrinello CSVR canonical thermostat and exact (3N-3) temperature helper."""
from __future__ import annotations

import math
import numpy as np

# Exact CODATA / ASE physical constants (eV, Angstrom, fs, amu, K) so module works with or without ASE
KB_EV_PER_K = 8.617333262145e-5
ASE_FS_UNIT = 0.09822694788464063  # 1 fs in ASE internal time units: sqrt(eV / amu) / A


def temperature_K(v_A_fs: np.ndarray, masses_amu: np.ndarray, periodic: bool = True) -> np.ndarray | float:
    """Instantaneous kinetic temperature in K with exact DOF (3N-3 periodic, 3N-6 isolated)."""
    v = np.asarray(v_A_fs, dtype=np.float64)
    m = np.asarray(masses_amu, dtype=np.float64)
    single = v.ndim == 2
    if single:
        v = v[None]
    com = (v * m[None, :, None]).sum(axis=1, keepdims=True) / m.sum()
    u = v - com
    ke_eV = 0.5 * (m[None, :, None] * np.square(u / ASE_FS_UNIT)).sum(axis=(1, 2))
    dof = 3 * len(m) - (3 if periodic else 6)
    temp = 2.0 * ke_eV / (dof * KB_EV_PER_K)
    return float(temp[0]) if single else temp


def rescale_velocities(velocities, masses, *, temperature_K: float, dt_fs: float, tau_fs: float, rng, periodic: bool = True):
    """Apply one signed CSVR velocity update at fixed positions and COM velocity."""
    v = np.asarray(velocities, dtype=np.float64)
    m = np.asarray(masses, dtype=np.float64)
    dof = 3 * len(m) - (3 if periodic else 6)

    com = (m[:, None] * v).sum(axis=0) / m.sum()
    pec = v - com
    weighted = (pec / ASE_FS_UNIT) * np.sqrt(0.5 * m)[:, None]
    root_k = float(np.hypot.reduce(weighted.ravel()))
    k_before = root_k * root_k
    thermal = 0.5 * KB_EV_PER_K * float(temperature_K)
    ratio = float(dt_fs) / float(tau_fs)

    if ratio <= 0.0:
        alpha, result, root_after = 1.0, v.copy(), root_k
    elif temperature_K <= 0.0:
        alpha = math.exp(-0.5 * ratio)
        result, root_after = com + alpha * pec, alpha * root_k
    else:
        noise = math.sqrt(-math.expm1(-ratio)) * math.sqrt(thermal)
        g = float(rng.standard_normal())
        c = float(rng.chisquare(dof - 1))
        parallel = math.exp(-0.5 * ratio) * root_k + noise * g
        root_after = math.hypot(parallel, noise * math.sqrt(c))
        alpha = math.copysign(root_after / max(root_k, 1e-30), parallel)
        result = com + alpha * pec

    k_after = root_after * root_after
    return result, {
        "alpha": alpha,
        "dof": dof,
        "kinetic_before_eV": k_before,
        "kinetic_after_eV": k_after,
        "heat_eV": k_after - k_before,
    }
