"""Three continuous-time rollout modes unlocked by CVNO:
  1. rollout_arbitrary_stride: Query any continuous step dt in (0, H] without retraining
  2. rollout_super_resolution_1fs: Propagate with coarse step dt while analytically decoding 1 fs sub-steps
  3. rollout_adaptive_cfl: Force-free variable time-stepping dt(t) driven by analytic curvature a0
"""
from __future__ import annotations

import math
import time
import numpy as np
import torch

from operator_model import FastPeriodicEdges, MassWeightedVelocityOperator, MaterialGeometry
from thermostat import ASE_FS_UNIT, KB_EV_PER_K, rescale_velocities


@torch.inference_mode()
def rollout_arbitrary_stride(
    model: MassWeightedVelocityOperator,
    r0: torch.Tensor,
    v0: torch.Tensor,
    geom: MaterialGeometry,
    *,
    stride_fs: float = 10.0,
    duration_fs: float = 1000.0,
    target_T_K: float | None = 500.0,
    tau_fs: float = 100.0,
    edges_fn: FastPeriodicEdges | None = None,
    seed: int = 42,
) -> dict:
    """Autoregressive trajectory propagation at any continuous stride_fs."""
    model.eval()
    rng = np.random.default_rng(seed)
    m_np = geom.masses.detach().cpu().numpy()
    n_steps = int(round(duration_fs / stride_fs))
    t_query = torch.tensor([float(stride_fs)], dtype=r0.dtype, device=r0.device)

    r_cur, v_cur = r0.clone(), v0.clone()
    r_hist = [r_cur[0].cpu().numpy()]
    v_hist = [v_cur[0].cpu().numpy()]
    heat_eV = 0.0

    t0 = time.perf_counter()
    for _ in range(n_steps):
        e = edges_fn(r_cur) if edges_fn is not None else None
        dr, vp = model(r_cur, v_cur, t_query, geom, edges=e)
        r_cur = r_cur + dr[:, 0]
        v_cur = vp[:, 0]
        v_np = v_cur[0].cpu().numpy()
        if target_T_K is not None:
            v_np, info = rescale_velocities(
                v_np, m_np, temperature_K=target_T_K, dt_fs=stride_fs, tau_fs=tau_fs, rng=rng, periodic=geom.periodic
            )
            heat_eV += info["heat_eV"]
            v_cur = torch.from_numpy(v_np.astype(np.float32)).to(r0.device)[None]
        r_hist.append(r_cur[0].cpu().numpy())
        v_hist.append(v_np)
    wall_s = time.perf_counter() - t0

    return {
        "r_A": np.asarray(r_hist),
        "v_A_fs": np.asarray(v_hist),
        "dt_fs": float(stride_fs),
        "wall_s": wall_s,
        "bath_heat_meV_atom": heat_eV * 1000.0 / len(m_np),
    }


@torch.inference_mode()
def rollout_super_resolution_1fs(
    model: MassWeightedVelocityOperator,
    r0: torch.Tensor,
    v0: torch.Tensor,
    geom: MaterialGeometry,
    *,
    coarse_stride_fs: int = 15,
    duration_fs: int = 1000,
    target_T_K: float | None = 500.0,
    tau_fs: float = 100.0,
    edges_fn: FastPeriodicEdges | None = None,
    seed: int = 42,
) -> dict:
    """Coarse-stride propagation with simultaneous 1 fs analytic sub-step trajectory decoding."""
    model.eval()
    rng = np.random.default_rng(seed)
    m_np = geom.masses.detach().cpu().numpy()
    n_steps = duration_fs // coarse_stride_fs
    t_sub = torch.arange(1, coarse_stride_fs + 1, dtype=r0.dtype, device=r0.device)

    r_cur, v_cur = r0.clone(), v0.clone()
    r_dense = [r_cur[0].cpu().numpy()]
    v_dense = [v_cur[0].cpu().numpy()]
    heat_eV = 0.0

    t0 = time.perf_counter()
    for _ in range(n_steps):
        e = edges_fn(r_cur) if edges_fn is not None else None
        state = model.encode(r_cur, v_cur, geom, edges=e)
        dr_sub, vp_sub = model.decode(v_cur, state, t_sub, geom)

        r_block = (r_cur[:, None] + dr_sub)[0].cpu().numpy()
        v_block = vp_sub[0].cpu().numpy()

        r_cur = r_cur + dr_sub[:, -1]
        v_end = v_block[-1]
        if target_T_K is not None:
            v_end, info = rescale_velocities(
                v_end, m_np, temperature_K=target_T_K, dt_fs=float(coarse_stride_fs), tau_fs=tau_fs, rng=rng, periodic=geom.periodic
            )
            heat_eV += info["heat_eV"]
            alpha = float(info["alpha"])
            if alpha > 0.0:
                fracs = (np.arange(1, coarse_stride_fs + 1, dtype=np.float64) / float(coarse_stride_fs))[:, None, None]
                com_blk = (v_block * m_np[None, :, None]).sum(axis=1, keepdims=True) / m_np.sum()
                v_block = com_blk + (alpha ** fracs) * (v_block - com_blk)
            else:
                v_block[-1] = v_end
        v_cur = torch.from_numpy(v_end.astype(np.float32)).to(r0.device)[None]

        r_dense.extend(list(r_block))
        v_dense.extend(list(v_block))
    wall_s = time.perf_counter() - t0

    return {
        "r_1fs_A": np.asarray(r_dense),
        "v_1fs_A_fs": np.asarray(v_dense),
        "coarse_stride_fs": coarse_stride_fs,
        "n_encodes": n_steps,
        "wall_s": wall_s,
        "bath_heat_meV_atom": heat_eV * 1000.0 / len(m_np),
    }


@torch.inference_mode()
def rollout_adaptive_cfl(
    model: MassWeightedVelocityOperator,
    r0: torch.Tensor,
    v0: torch.Tensor,
    geom: MaterialGeometry,
    *,
    eta: float = 0.45,
    dt_min: float = 3.0,
    dt_max: float = 16.0,
    duration_fs: float = 1000.0,
    target_T_K: float | None = 500.0,
    tau_fs: float = 100.0,
    edges_fn: FastPeriodicEdges | None = None,
    seed: int = 42,
) -> dict:
    """Force-free physics-adaptive variable stepping driven by analytic t=0 curvature a0."""
    model.eval()
    rng = np.random.default_rng(seed)
    m_np = geom.masses.detach().cpu().numpy()
    sm = geom.sqrt_mass[None, :, None]

    r_cur, v_cur = r0.clone(), v0.clone()
    t_cur = 0.0
    dt_history: list[float] = []
    r_1fs = [r_cur[0].cpu().numpy()]
    v_1fs = [v_cur[0].cpu().numpy()]
    r_coarse = [r_cur[0].cpu().numpy()]
    v_coarse = [v_cur[0].cpu().numpy()]
    next_grid_fs = 1.0
    heat_eV = 0.0

    t0 = time.perf_counter()
    while t_cur < duration_fs - 1e-6:
        e = edges_fn(r_cur) if edges_fn is not None else None
        state = model.encode(r_cur, v_cur, geom, edges=e)
        a0 = model.initial_acceleration(state, geom)

        v_com = (v_cur * geom.mass_fraction[None, :, None]).sum(dim=1, keepdim=True)
        if target_T_K is not None and target_T_K > 0.0:
            mv_scale = float(np.sqrt(KB_EV_PER_K * float(target_T_K)) * ASE_FS_UNIT)
        else:
            mv_scale = float(((v_cur - v_com) * sm).square().mean().sqrt().item())
        ma_rms_inst = max(float((a0 * sm).square().mean().sqrt().item()), 1e-8)
        tau_vib = mv_scale / ma_rms_inst

        # Sublinear CFL scaling preserves full instantaneous curvature breathing across 8x stiffness range
        raw_dt = (2.05 * eta) * (tau_vib ** 0.72)
        dt = float(np.clip(raw_dt, dt_min, dt_max))
        if t_cur + dt > duration_fs:
            dt = duration_fs - t_cur
        dt_history.append(dt)

        sub_grids = []
        while next_grid_fs <= t_cur + dt + 1e-9 and next_grid_fs <= duration_fs + 1e-9:
            sub_grids.append(next_grid_fs - t_cur)
            next_grid_fs += 1.0

        queries = sub_grids + [dt]
        t_q = torch.tensor(queries, dtype=r0.dtype, device=r0.device)
        dr_q, vp_q = model.decode(v_cur, state, t_q, geom)

        r_cur_np = r_cur[0].cpu().numpy()
        dr_q_np = dr_q[0].cpu().numpy()
        vp_q_np = vp_q[0].cpu().numpy()

        r_cur = r_cur + dr_q[:, -1]
        v_end = vp_q_np[-1]
        alpha = 1.0
        if target_T_K is not None:
            v_end, info = rescale_velocities(
                v_end, m_np, temperature_K=target_T_K, dt_fs=dt, tau_fs=tau_fs, rng=rng, periodic=geom.periodic
            )
            heat_eV += info["heat_eV"]
            alpha = float(info["alpha"])

        for idx, tau_s in enumerate(sub_grids):
            r_1fs.append(r_cur_np + dr_q_np[idx])
            v_raw = vp_q_np[idx]
            if target_T_K is not None and alpha > 0.0 and dt > 1e-9:
                v_c = (v_raw * m_np[:, None]).sum(axis=0) / m_np.sum()
                v_raw = v_c + (alpha ** (tau_s / dt)) * (v_raw - v_c)
            v_1fs.append(v_raw)

        r_coarse.append(r_cur[0].cpu().numpy())
        v_coarse.append(v_end.copy())
        v_cur = torch.from_numpy(v_end.astype(np.float32)).to(r0.device)[None]
        t_cur += dt

    wall_s = time.perf_counter() - t0
    return {
        "r_1fs_A": np.asarray(r_1fs),
        "v_1fs_A_fs": np.asarray(v_1fs),
        "r_coarse_A": np.asarray(r_coarse),
        "v_coarse_A_fs": np.asarray(v_coarse),
        "dt_history_fs": dt_history,
        "dt_mean_fs": float(np.mean(dt_history)),
        "dt_min_fs": float(np.min(dt_history)),
        "dt_max_fs": float(np.max(dt_history)),
        "n_operator_calls": len(dt_history),
        "wall_s": wall_s,
        "bath_heat_meV_atom": heat_eV * 1000.0 / len(m_np),
    }
