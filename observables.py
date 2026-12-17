"""Ensemble observables for 3D condensed-matter MD: VDOS, RDF, MSD, Einstein & Green-Kubo diffusion."""
from __future__ import annotations

import math
import numpy as np

from thermostat import ASE_FS_UNIT, KB_EV_PER_K, temperature_K

FS_INV_TO_CM_INV = 33356.4095198152
# Unit conversions:
#   MSD slope in A^2/ps -> D = (slope / 6) A^2/ps = (slope / 6) * 10.0 [10^-9 m^2/s]
#   VACF integral int <v(0).v(t)> dt_fs in A^2/fs -> D = (1/3) * int * 1000 A^2/ps = (10000/3) * int [10^-9 m^2/s]
A2_PS_TO_1E9_M2S = 10.0
A2_FS_TO_1E9_M2S = 10000.0


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(fn(y, x))


def species_equipartition(v_A_fs: np.ndarray, numbers: np.ndarray, masses_amu: np.ndarray, periodic: bool = True) -> dict:
    """Per-element mean kinetic energy (meV/atom) and temperature ratio T_species / T_total."""
    v = np.asarray(v_A_fs, dtype=np.float64)
    z = np.asarray(numbers, dtype=np.int64)
    m = np.asarray(masses_amu, dtype=np.float64)
    com = (v * m[None, :, None]).sum(axis=1, keepdims=True) / m.sum()
    u = v - com
    ke_per_atom_meV = 0.5 * m[None, :] * np.square(u / ASE_FS_UNIT).sum(axis=-1) * 1000.0
    T_total = float(np.mean(temperature_K(v, m, periodic=periodic)))

    by_z = {}
    for elem in sorted(set(z.tolist())):
        mask = z == elem
        mean_k_meV = float(ke_per_atom_meV[:, mask].mean())
        T_elem = 2.0 * (mean_k_meV / 1000.0) / (3.0 * KB_EV_PER_K)
        by_z[int(elem)] = {
            "count": int(mask.sum()),
            "K_meV_atom": mean_k_meV,
            "T_eff_K": float(T_elem),
            "equipartition_ratio": float(T_elem / T_total) if T_total > 0 else float("nan"),
        }
    return {"T_total_K": T_total, "species": by_z}


def compute_vdos(v_A_fs: np.ndarray, dt_fs: float, numbers: np.ndarray | None = None, window_fs: float = 1000.0) -> dict:
    """Species-resolved Vibrational Density of States (VDOS) via Welch-averaged Hanning FFT."""
    v = np.asarray(v_A_fs, dtype=np.float64)
    v_zero = v - v.mean(axis=0, keepdims=True)
    n_steps = v_zero.shape[0]
    win_len = max(32, int(round(window_fs / dt_fs)))

    if n_steps <= int(1.5 * win_len):
        window = np.hanning(n_steps)[:, None, None]
        power = np.abs(np.fft.rfft(v_zero * window, axis=0)) ** 2
        freqs_cm1 = np.fft.rfftfreq(n_steps, d=dt_fs) * FS_INV_TO_CM_INV
    else:
        hop = max(1, win_len // 2)
        window = np.hanning(win_len)[:, None, None]
        starts = list(range(0, n_steps - win_len + 1, hop))
        acc = None
        for s in starts:
            seg = v_zero[s : s + win_len]
            seg = (seg - seg.mean(axis=0, keepdims=True)) * window
            pw = np.abs(np.fft.rfft(seg, axis=0)) ** 2
            acc = pw if acc is None else (acc + pw)
        power = acc / float(len(starts))
        freqs_cm1 = np.fft.rfftfreq(win_len, d=dt_fs) * FS_INV_TO_CM_INV

    df = float(freqs_cm1[1] - freqs_cm1[0]) if len(freqs_cm1) > 1 else 1.0

    def _norm(spec):
        area = _trapz(spec, freqs_cm1) if len(freqs_cm1) > 1 else float(spec.sum() * df)
        return spec / area if area > 0 else spec

    out = {"freqs_cm1": freqs_cm1, "total": _norm(power.sum(axis=(1, 2))), "species": {}}
    if numbers is not None:
        z = np.asarray(numbers, dtype=np.int64)
        for elem in sorted(set(z.tolist())):
            mask = z == elem
            out["species"][int(elem)] = _norm(power[:, mask, :].sum(axis=(1, 2)))
    return out


def vdos_overlap(spec_pred: np.ndarray, spec_ref: np.ndarray, freqs_cm1: np.ndarray, max_freq_cm1: float | None = None) -> float:
    """Normalized spectral overlap score (1 - 0.5 * L1 distance) in [0, 1]."""
    p_raw = np.asarray(spec_pred, dtype=np.float64)
    r_raw = np.asarray(spec_ref, dtype=np.float64)
    if len(r_raw) != len(p_raw):
        f_ref = np.linspace(float(freqs_cm1[0]), float(freqs_cm1[-1]), len(r_raw))
        r_raw = np.interp(freqs_cm1, f_ref, r_raw)

    mask = np.ones_like(freqs_cm1, dtype=bool) if max_freq_cm1 is None else (freqs_cm1 <= max_freq_cm1)
    f = freqs_cm1[mask]
    p = p_raw[mask]
    r = r_raw[mask]
    ap, ar = _trapz(p, f), _trapz(r, f)
    if ap <= 0 or ar <= 0:
        return 0.0
    p, r = p / ap, r / ar
    return float(1.0 - 0.5 * _trapz(np.abs(p - r), f))


def rdf_overlap(r_A: np.ndarray, g_pred: np.ndarray, g_ref: np.ndarray) -> float:
    """Normalized radial distribution overlap score in [0, 1]."""
    r = np.asarray(r_A, dtype=np.float64)
    gp = np.asarray(g_pred, dtype=np.float64)
    gr = np.asarray(g_ref, dtype=np.float64)
    ap, ar = _trapz(gp, r), _trapz(gr, r)
    if ap <= 0 or ar <= 0:
        return 0.0
    return float(1.0 - 0.5 * _trapz(np.abs(gp / ap - gr / ar), r))


def compute_msd(positions_A: np.ndarray, numbers: np.ndarray | None = None) -> dict:
    """Mean squared displacement relative to initial unwrapped positions in A^2."""
    pos = np.asarray(positions_A, dtype=np.float64)
    disp2 = np.square(pos - pos[0:1]).sum(axis=-1)
    out = {"total": disp2.mean(axis=1), "species": {}}
    if numbers is not None:
        z = np.asarray(numbers, dtype=np.int64)
        for elem in sorted(set(z.tolist())):
            out["species"][int(elem)] = disp2[:, z == elem].mean(axis=1)
    return out


def compute_einstein_diffusion(
    positions_A: np.ndarray,
    dt_fs: float,
    numbers: np.ndarray | None = None,
    masses_amu: np.ndarray | None = None,
    *,
    max_lag_ps: float = 10.0,
    fit_start_ps: float = 2.0,
    fit_end_ps: float | None = None,
    origin_stride: int = 5,
) -> dict:
    """Windowed multi-origin Einstein MSD & self-diffusion coefficient D (in 10^-9 m^2/s).

    Subtracts center-of-mass drift before computing unwrapped displacements so finite-size
    COM random walk never contaminates species self-diffusion.
    """
    pos = np.asarray(positions_A, dtype=np.float64)
    if masses_amu is not None:
        m = np.asarray(masses_amu, dtype=np.float64)
        com = (pos * m[None, :, None]).sum(axis=1, keepdims=True) / m.sum()
    else:
        com = pos.mean(axis=1, keepdims=True)
    p = pos - com

    n_frames = len(p)
    max_lag = min(n_frames // 2, max(2, int(round(max_lag_ps * 1000.0 / dt_fs))))
    step_lag = max(1, max_lag // 200)
    lags = np.arange(1, max_lag + 1, step_lag, dtype=np.int64)
    t_ps = lags * float(dt_fs) / 1000.0

    t_hi = float(t_ps[-1]) if fit_end_ps is None else min(float(fit_end_ps), float(t_ps[-1]))
    t_lo = min(float(fit_start_ps), 0.35 * t_hi)
    fit_mask = (t_ps >= t_lo) & (t_ps <= t_hi)
    if int(fit_mask.sum()) < 3:
        fit_mask = np.ones_like(t_ps, dtype=bool)

    def _fit_curve(sub_p: np.ndarray) -> dict:
        msd = np.empty(len(lags), dtype=np.float64)
        for idx, l in enumerate(lags):
            diff = sub_p[l::origin_stride] - sub_p[:-l:origin_stride]
            msd[idx] = float(np.mean(np.sum(diff * diff, axis=-1)))
        x, y = t_ps[fit_mask], msd[fit_mask]
        slope, intercept = np.polyfit(x, y, 1)
        y_hat = slope * x + intercept
        ss_res = float(np.sum((y - y_hat) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
        d_a2_ps = float(slope) / 6.0
        return {
            "msd_A2": msd,
            "D_A2_ps": d_a2_ps,
            "D_1e9_m2s": d_a2_ps * A2_PS_TO_1E9_M2S,
            "intercept_A2": float(intercept),
            "fit_R2": float(r2),
        }

    out = {"t_ps": t_ps, "total": _fit_curve(p), "species": {}}
    if numbers is not None:
        z = np.asarray(numbers, dtype=np.int64)
        for elem in sorted(set(z.tolist())):
            out["species"][int(elem)] = _fit_curve(p[:, z == elem, :])
    return out


def compute_vacf_and_green_kubo(
    v_A_fs: np.ndarray,
    dt_fs: float,
    numbers: np.ndarray | None = None,
    masses_amu: np.ndarray | None = None,
    *,
    max_lag_fs: float = 1500.0,
) -> dict:
    """FFT-accelerated Velocity Autocorrelation Function C_vv(t) & Green-Kubo diffusion D_GK(t)."""
    v = np.asarray(v_A_fs, dtype=np.float64)
    if masses_amu is not None:
        m = np.asarray(masses_amu, dtype=np.float64)
        com = (v * m[None, :, None]).sum(axis=1, keepdims=True) / m.sum()
    else:
        com = v.mean(axis=1, keepdims=True)
    u = v - com

    n_frames = len(u)
    max_lag = min(n_frames // 2, max(2, int(round(max_lag_fs / dt_fs))))
    n_fft = 1 << int(math.ceil(math.log2(2 * n_frames - 1)))
    norm_counts = np.arange(n_frames, n_frames - max_lag - 1, -1, dtype=np.float64)
    t_fs = np.arange(max_lag + 1, dtype=np.float64) * float(dt_fs)

    # Finite-size COM DOF correction: N / (N - 1) when COM is subtracted
    n_tot = u.shape[1]
    dof_corr = float(n_tot) / max(float(n_tot - 1), 1.0)

    def _vacf_sub(sub_u: np.ndarray) -> dict:
        f = np.fft.rfft(sub_u, n=n_fft, axis=0)
        ac_full = np.fft.irfft(np.abs(f) ** 2, n=n_fft, axis=0)[: max_lag + 1]
        # Sum over Cartesian components, average over atoms and time origins
        c_vv = (ac_full.sum(axis=-1).mean(axis=-1) / norm_counts) * dof_corr
        c0 = float(c_vv[0]) if abs(c_vv[0]) > 1e-30 else 1.0
        c_norm = c_vv / c0
        # Cumulative trapezoid rule for D_GK(t) = (1/3) * int_0^t C_vv(tau) dtau
        cum_int = np.zeros_like(c_vv)
        cum_int[1:] = np.cumsum(0.5 * (c_vv[:-1] + c_vv[1:]) * float(dt_fs))
        d_gk_curve = (cum_int / 3.0) * A2_FS_TO_1E9_M2S
        # Plateau average over the last 30% of [0, max_lag_fs]
        tail_start = max(1, int(0.7 * len(d_gk_curve)))
        d_gk_plateau = float(np.mean(d_gk_curve[tail_start:]))
        min_idx = int(np.argmin(c_norm))
        return {
            "vacf_A2_fs2": c_vv,
            "vacf_norm": c_norm,
            "D_GK_curve_1e9_m2s": d_gk_curve,
            "D_GK_1e9_m2s": d_gk_plateau,
            "cage_dip_min": float(c_norm[min_idx]),
            "cage_dip_t_fs": float(t_fs[min_idx]),
        }

    out = {"t_fs": t_fs, "total": _vacf_sub(u), "species": {}}
    if numbers is not None:
        z = np.asarray(numbers, dtype=np.int64)
        for elem in sorted(set(z.tolist())):
            out["species"][int(elem)] = _vacf_sub(u[:, z == elem, :])
    return out


def fit_arrhenius(temps_K: list[float] | np.ndarray, D_1e9_m2s: list[float] | np.ndarray) -> dict:
    """Fit Arrhenius relation D(T) = D0 * exp(-Ea / (kB * T)) -> activation barrier Ea in eV."""
    T = np.asarray(temps_K, dtype=np.float64)
    D = np.asarray(D_1e9_m2s, dtype=np.float64)
    valid = (T > 0) & (D > 1e-12) & np.isfinite(D)
    if int(valid.sum()) < 2:
        return {"Ea_eV": float("nan"), "D0_1e9_m2s": float("nan"), "R2": 0.0}
    inv_kT = 1.0 / (KB_EV_PER_K * T[valid])
    ln_D = np.log(D[valid])
    slope, intercept = np.polyfit(inv_kT, ln_D, 1)
    pred = slope * inv_kT + intercept
    ss_res = float(np.sum((ln_D - pred) ** 2))
    ss_tot = float(np.sum((ln_D - np.mean(ln_D)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0
    return {
        "Ea_eV": float(-slope),
        "D0_1e9_m2s": float(math.exp(intercept)),
        "R2": float(r2),
    }


def compute_rdf(
    positions_A: np.ndarray,
    cell_A: np.ndarray,
    *,
    r_max: float = 6.0,
    n_bins: int = 120,
    numbers: np.ndarray | None = None,
    pair: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Radial distribution function g(r) under minimum-image periodic boundary conditions."""
    pos = np.asarray(positions_A, dtype=np.float64)
    cell = np.asarray(cell_A, dtype=np.float64)
    inv_cell = np.linalg.inv(cell)
    vol = abs(float(np.linalg.det(cell)))
    n_frames, n_atoms, _ = pos.shape

    edges = np.linspace(0.0, r_max, n_bins + 1)
    r_mid = 0.5 * (edges[:-1] + edges[1:])
    hist = np.zeros(n_bins, dtype=np.float64)

    if pair is not None and numbers is not None:
        z = np.asarray(numbers, dtype=np.int64)
        idx_a = np.where(z == pair[0])[0]
        idx_b = np.where(z == pair[1])[0]
        same = pair[0] == pair[1]
    else:
        idx_a = idx_b = np.arange(n_atoms)
        same = True

    h0 = vol / max(np.linalg.norm(np.cross(cell[1], cell[2])), 1e-8)
    h1 = vol / max(np.linalg.norm(np.cross(cell[2], cell[0])), 1e-8)
    h2 = vol / max(np.linalg.norm(np.cross(cell[0], cell[1])), 1e-8)
    need_super = r_max > 0.49 * min(h0, h1, h2)

    if not need_super:
        for frame in pos:
            diff = frame[idx_a, None, :] - frame[None, idx_b, :]
            frac = diff @ inv_cell
            frac -= np.round(frac)
            cart = frac @ cell
            dist = np.linalg.norm(cart, axis=-1)
            if same:
                dist = dist[np.triu_indices(len(idx_a), k=1)]
                counts, _ = np.histogram(dist, bins=edges)
                hist += 2.0 * counts
            else:
                counts, _ = np.histogram(dist.ravel(), bins=edges)
                hist += counts
    else:
        shifts_frac = np.array(
            [[ix, iy, iz] for ix in (-1, 0, 1) for iy in (-1, 0, 1) for iz in (-1, 0, 1)],
            dtype=np.float64,
        )
        shifts_cart = shifts_frac @ cell  # (27, 3)
        zero_idx = 13  # (0, 0, 0) in lexicographic (-1, 0, 1)^3
        for frame in pos:
            # Wrap into primary cell first so [-1, 0, 1]^3 covers >= 1.5 * box_thickness
            f_wrap = (frame @ inv_cell) % 1.0
            p_wrap = f_wrap @ cell
            pa = p_wrap[idx_a]  # (Na, 3)
            pb = p_wrap[idx_b]  # (Nb, 3)
            pb_all = (pb[None, :, :] + shifts_cart[:, None, :]).reshape(-1, 3)  # (27*Nb, 3)
            diff = pa[:, None, :] - pb_all[None, :, :]
            dist = np.linalg.norm(diff, axis=-1)  # (Na, 27*Nb)
            if same:
                nb = len(idx_b)
                for ia in range(nb):
                    dist[ia, zero_idx * nb + ia] = r_max + 10.0
            counts, _ = np.histogram(dist.ravel(), bins=edges)
            hist += counts

    shell_vol = (4.0 / 3.0) * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    n_pairs = len(idx_a) * (len(idx_b) - (1 if same else 0))
    norm = n_frames * n_pairs * (shell_vol / vol)
    g_r = np.where(norm > 0, hist / norm, 0.0)
    return r_mid, g_r
