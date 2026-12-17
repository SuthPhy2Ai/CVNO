"""Physics-informed loss functions for continuous-time velocity operator training."""
from __future__ import annotations

import torch


def mass_weighted_lag_loss(
    pred_dr: torch.Tensor,
    pred_v: torch.Tensor,
    target_dr: torch.Tensor,
    target_v: torch.Tensor,
    geom,
    *,
    mr_scale: torch.Tensor,
    mdv_scale: torch.Tensor,
    pred_acc0: torch.Tensor | None = None,
    target_acc0: torch.Tensor | None = None,
    ma0_scale: float = 1.0,
    w_r: float = 0.45,
    w_v: float = 0.45,
    w_ke: float = 0.08,
    w_acc0: float = 0.15,
    species_ke: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Per-lag normalized mass-weighted MSE + dimensionless log-KE ratio + t=0 force tangent loss."""
    sm = geom.sqrt_mass[None, None, :, None]
    s_r = mr_scale[:, :, None, None] if mr_scale.ndim == 2 else mr_scale[None, :, None, None]
    s_v = mdv_scale[:, :, None, None] if mdv_scale.ndim == 2 else mdv_scale[None, :, None, None]

    err_r = (sm * (pred_dr - target_dr)) / s_r.clamp_min(1e-6)
    err_v = (sm * (pred_v - target_v)) / s_v.clamp_min(1e-6)
    loss_r = err_r.square().mean()
    loss_v = err_v.square().mean()

    v_com_p = (pred_v * geom.mass_fraction[None, None, :, None]).sum(dim=2, keepdim=True)
    v_com_t = (target_v * geom.mass_fraction[None, None, :, None]).sum(dim=2, keepdim=True)
    ke_atom_p = ((pred_v - v_com_p) * sm).square().sum(dim=-1)
    ke_atom_t = ((target_v - v_com_t) * sm).square().sum(dim=-1)

    ke_sys_p = ke_atom_p.mean(dim=-1, keepdim=True)
    ke_sys_t = ke_atom_t.mean(dim=-1, keepdim=True)
    eps_sys = (0.01 * ke_sys_t.detach()).clamp_min(1e-10)
    eps_atom = (0.05 * ke_sys_t.detach()).clamp_min(1e-10)

    log_ratio_sys = torch.log((ke_sys_p + eps_sys) / (ke_sys_t + eps_sys))
    log_ratio_atom = torch.log((ke_atom_p + eps_atom) / (ke_atom_t + eps_atom))

    if species_ke:
        unique_z = torch.unique(geom.atomic_numbers)
        if len(unique_z) > 1:
            sp_terms = []
            drift_terms = []
            sp_r_terms = []
            sp_v_terms = []
            for z_val in unique_z:
                mask = geom.atomic_numbers == z_val
                # Per-species trajectory balancing so minority heavy species (e.g. Ba, Ti, Pb) get equal 1/S weight
                sr_z = (sm[:, :, mask] * target_dr[:, :, mask]).square().mean(dim=(0, 2, 3), keepdim=True).sqrt().clamp_min(s_r * 0.25)
                sp_r_terms.append(((sm[:, :, mask] * (pred_dr[:, :, mask] - target_dr[:, :, mask])) / sr_z.detach()).square().mean())
                sp_v_terms.append(((sm[:, :, mask] * (pred_v[:, :, mask] - target_v[:, :, mask])) / s_v.clamp_min(1e-6)).square().mean())

                ke_sp_p = ke_atom_p[:, :, mask].mean(dim=-1)
                ke_sp_t = ke_atom_t[:, :, mask].mean(dim=-1)
                eps_sp = (0.02 * ke_sp_t.detach()).clamp_min(1e-10)
                lr_sp = torch.log((ke_sp_p + eps_sp) / (ke_sp_t + eps_sp))
                sp_terms.append(lr_sp.square().mean())
                drift_terms.append(lr_sp.mean(dim=0).square().mean())
            loss_r = 0.55 * loss_r + 0.45 * torch.stack(sp_r_terms).mean()
            loss_v = 0.55 * loss_v + 0.45 * torch.stack(sp_v_terms).mean()
            loss_ke_sp = torch.stack(sp_terms).mean()
            loss_drift = torch.stack(drift_terms).mean()
            loss_ke = (
                0.35 * log_ratio_sys.square().mean()
                + 0.45 * loss_ke_sp
                + 0.20 * log_ratio_atom.square().mean()
                + 0.30 * loss_drift
            )
        else:
            loss_drift = log_ratio_sys.mean(dim=0).square().mean()
            loss_ke = 0.50 * log_ratio_sys.square().mean() + 0.50 * log_ratio_atom.square().mean() + 0.30 * loss_drift
    else:
        loss_ke = 0.5 * (log_ratio_sys.square().mean() + log_ratio_atom.square().mean())

    total = w_r * loss_r + w_v * loss_v + w_ke * loss_ke

    loss_acc0_val = 0.0
    if pred_acc0 is not None and target_acc0 is not None and w_acc0 > 0.0:
        sm0 = geom.sqrt_mass[None, :, None]
        err_a0 = (sm0 * (pred_acc0 - target_acc0)) / max(ma0_scale, 1e-6)
        loss_a0 = err_a0.square().mean()
        total = total + w_acc0 * loss_a0
        loss_acc0_val = float(loss_a0.detach())

    return total, {
        "loss_r": float(loss_r.detach()),
        "loss_v": float(loss_v.detach()),
        "loss_ke": float(loss_ke.detach()),
        "loss_a0": loss_acc0_val,
    }


def semigroup_consistency_loss(
    model,
    r0: torch.Tensor,
    v0: torch.Tensor,
    dt1_fs: float,
    dt2_fs: float,
    geom,
    *,
    mv_rms: float,
    edges_fn=None,
) -> torch.Tensor:
    """Enforce operator composition consistency G_{dt2}(G_{dt1}(X0)) == G_{dt1+dt2}(X0)."""
    t_query = torch.tensor([dt1_fs, dt1_fs + dt2_fs], dtype=r0.dtype, device=r0.device)
    e0 = edges_fn(r0) if edges_fn is not None else None
    dr_direct, v_direct = model(r0, v0, t_query, geom, edges=e0)

    r1 = r0 + dr_direct[:, 0]
    v1 = v_direct[:, 0]
    e1 = edges_fn(r1) if edges_fn is not None else None
    dr_step2, v_step2 = model(r1, v1, torch.tensor([dt2_fs], dtype=r0.dtype, device=r0.device), geom, edges=e1)

    dr_composed = dr_direct[:, 0] + dr_step2[:, 0]
    v_composed = v_step2[:, 0]

    sm = geom.sqrt_mass[None, :, None]
    dt_tot = dt1_fs + dt2_fs
    err_r = ((sm * (dr_composed - dr_direct[:, 1].detach())) / (mv_rms * dt_tot)).square().mean()
    err_v = ((sm * (v_composed - v_direct[:, 1].detach())) / mv_rms).square().mean()
    return 0.5 * (err_r + err_v)


def pushforward_2step_loss(
    model,
    r_traj: torch.Tensor,
    v_traj: torch.Tensor,
    starts,
    dt_fs: int,
    geom,
    *,
    mv_rms: float,
    edges_fn=None,
) -> torch.Tensor:
    """2-step autoregressive pushforward supervision to suppress multi-step error accumulation."""
    r0 = r_traj[starts]
    v0 = v_traj[starts]
    t_step = torch.tensor([float(dt_fs)], dtype=r0.dtype, device=r0.device)

    with torch.no_grad():
        e0 = edges_fn(r0) if edges_fn is not None else None
        dr1, v1 = model(r0, v0, t_step, geom, edges=e0)
        r1 = r0 + dr1[:, 0]
        v1 = v1[:, 0]

    e1 = edges_fn(r1) if edges_fn is not None else None
    dr2, v2 = model(r1, v1, t_step, geom, edges=e1)
    r2_pred = r1 + dr2[:, 0]
    v2_pred = v2[:, 0]

    r2_true = r_traj[starts + 2 * dt_fs]
    v2_true = v_traj[starts + 2 * dt_fs]
    sm = geom.sqrt_mass[None, :, None]
    err_r = ((sm * (r2_pred - r2_true)) / (mv_rms * (2.0 * dt_fs))).square().mean()
    err_v = ((sm * (v2_pred - v2_true)) / mv_rms).square().mean()

    v_com_p = (v2_pred * geom.mass_fraction[None, :, None]).sum(dim=1, keepdim=True)
    v_com_t = (v2_true * geom.mass_fraction[None, :, None]).sum(dim=1, keepdim=True)
    ke_atom_p = ((v2_pred - v_com_p) * sm).square().sum(dim=-1)
    ke_atom_t = ((v2_true - v_com_t) * sm).square().sum(dim=-1)
    ke_p = ke_atom_p.mean(dim=-1)
    ke_t = ke_atom_t.mean(dim=-1)
    eps = (0.01 * ke_t.detach()).clamp_min(1e-10)
    loss_ke = torch.log((ke_p + eps) / (ke_t + eps)).square().mean()

    unique_z = torch.unique(geom.atomic_numbers)
    if len(unique_z) > 1:
        sp_terms = []
        for z_val in unique_z:
            mask = geom.atomic_numbers == z_val
            kp = ke_atom_p[:, mask].mean(dim=-1)
            kt = ke_atom_t[:, mask].mean(dim=-1)
            eps_sp = (0.02 * kt.detach()).clamp_min(1e-10)
            sp_terms.append(torch.log((kp + eps_sp) / (kt + eps_sp)).square().mean())
        loss_ke = 0.5 * loss_ke + 0.5 * torch.stack(sp_terms).mean()

    return 0.45 * err_r + 0.45 * err_v + 0.10 * loss_ke


def pushforward_3step_loss(
    model,
    r_traj: torch.Tensor,
    v_traj: torch.Tensor,
    starts,
    dt_fs: int,
    geom,
    *,
    mv_rms: float,
    edges_fn=None,
) -> torch.Tensor:
    """3-step autoregressive pushforward stabilization (damps multi-step Jacobian spectral radius)."""
    r0 = r_traj[starts]
    v0 = v_traj[starts]
    t_step = torch.tensor([float(dt_fs)], dtype=r0.dtype, device=r0.device)
    sm = geom.sqrt_mass[None, :, None]
    unique_z = torch.unique(geom.atomic_numbers)

    def _step_loss(r_p: torch.Tensor, v_p: torch.Tensor, step_k: int) -> torch.Tensor:
        r_t = r_traj[starts + step_k * dt_fs]
        v_t = v_traj[starts + step_k * dt_fs]
        err_r = ((sm * (r_p - r_t)) / (mv_rms * (step_k * dt_fs))).square().mean()
        err_v = ((sm * (v_p - v_t)) / mv_rms).square().mean()

        v_com_p = (v_p * geom.mass_fraction[None, :, None]).sum(dim=1, keepdim=True)
        v_com_t = (v_t * geom.mass_fraction[None, :, None]).sum(dim=1, keepdim=True)
        ke_atom_p = ((v_p - v_com_p) * sm).square().sum(dim=-1)
        ke_atom_t = ((v_t - v_com_t) * sm).square().sum(dim=-1)
        ke_p = ke_atom_p.mean(dim=-1)
        ke_t = ke_atom_t.mean(dim=-1)
        eps = (0.01 * ke_t.detach()).clamp_min(1e-10)
        lr_tot = torch.log((ke_p + eps) / (ke_t + eps))
        l_ke = lr_tot.square().mean() + 0.40 * lr_tot.mean().square()
        if len(unique_z) > 1:
            sp_terms = []
            for z_val in unique_z:
                mask = geom.atomic_numbers == z_val
                kp = ke_atom_p[:, mask].mean(dim=-1)
                kt = ke_atom_t[:, mask].mean(dim=-1)
                eps_sp = (0.02 * kt.detach()).clamp_min(1e-10)
                lr_sp = torch.log((kp + eps_sp) / (kt + eps_sp))
                sp_terms.append(lr_sp.square().mean() + 0.40 * lr_sp.mean().square())
            l_ke = 0.40 * l_ke + 0.60 * torch.stack(sp_terms).mean()
        return 0.40 * err_r + 0.40 * err_v + 0.20 * l_ke

    with torch.no_grad():
        e0 = edges_fn(r0) if edges_fn is not None else None
        dr1, v1 = model(r0, v0, t_step, geom, edges=e0)
        r1 = r0 + dr1[:, 0]
        v1 = v1[:, 0]

    e1 = edges_fn(r1) if edges_fn is not None else None
    dr2, v2 = model(r1, v1, t_step, geom, edges=e1)
    r2 = r1 + dr2[:, 0]
    v2 = v2[:, 0]
    l2 = _step_loss(r2, v2, 2)

    e2 = edges_fn(r2.detach()) if edges_fn is not None else None
    dr3, v3 = model(r2, v2, t_step, geom, edges=e2)
    r3 = r2 + dr3[:, 0]
    v3 = v3[:, 0]
    l3 = _step_loss(r3, v3, 3)

    if int(starts.max()) + 4 * dt_fs < len(r_traj):
        e3 = edges_fn(r3.detach()) if edges_fn is not None else None
        dr4, v4 = model(r3, v3, t_step, geom, edges=e3)
        r4 = r3 + dr4[:, 0]
        v4 = v4[:, 0]
        l4 = _step_loss(r4, v4, 4)
        return 0.25 * l2 + 0.35 * l3 + 0.40 * l4

    return 0.45 * l2 + 0.55 * l3


def compute_stiff_operator_loss(
    pred_dr: torch.Tensor,
    pred_v: torch.Tensor,
    target_dr: torch.Tensor,
    target_v: torch.Tensor,
    pred_a0: torch.Tensor,
    target_a0: torch.Tensor,
    geom,
    *,
    mr_scale: torch.Tensor,
    mdv_scale: torch.Tensor,
    ddv_adj_scale: torch.Tensor,
    ddr_adj_scale: torch.Tensor,
    ma0_scale: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Composite loss with adjacent-lag finite-difference spectral velocity/displacement supervision."""
    sm = geom.sqrt_mass[None, None, :, None]
    s_r = mr_scale[None, :, None, None].clamp_min(1e-6)
    s_v = mdv_scale[None, :, None, None].clamp_min(1e-6)

    err_r = (sm * (pred_dr - target_dr)) / s_r
    err_v = (sm * (pred_v - target_v)) / s_v
    loss_r = err_r.square().mean()
    loss_v = err_v.square().mean()

    dv_pred_adj = pred_v[:, 1:] - pred_v[:, :-1]
    dv_true_adj = target_v[:, 1:] - target_v[:, :-1]
    dr_pred_adj = pred_dr[:, 1:] - pred_dr[:, :-1]
    dr_true_adj = target_dr[:, 1:] - target_dr[:, :-1]
    s_ddv = ddv_adj_scale[None, :, None, None].clamp_min(1e-6)
    s_ddr = ddr_adj_scale[None, :, None, None].clamp_min(1e-6)
    loss_spec = (
        0.65 * ((sm * (dv_pred_adj - dv_true_adj)) / s_ddv).square().mean()
        + 0.35 * ((sm * (dr_pred_adj - dr_true_adj)) / s_ddr).square().mean()
    )

    v_com_p = (pred_v * geom.mass_fraction[None, None, :, None]).sum(dim=2, keepdim=True)
    v_com_t = (target_v * geom.mass_fraction[None, None, :, None]).sum(dim=2, keepdim=True)
    ke_atom_p = ((pred_v - v_com_p) * sm).square().sum(dim=-1)
    ke_atom_t = ((target_v - v_com_t) * sm).square().sum(dim=-1)
    ke_sys_p = ke_atom_p.mean(dim=-1, keepdim=True)
    ke_sys_t = ke_atom_t.mean(dim=-1, keepdim=True)
    eps_sys = (0.01 * ke_sys_t.detach()).clamp_min(1e-10)
    log_sys = torch.log((ke_sys_p + eps_sys) / (ke_sys_t + eps_sys))

    unique_z = torch.unique(geom.atomic_numbers)
    if len(unique_z) > 1:
        sp_ke, sp_r, sp_v = [], [], []
        for zv in unique_z:
            mk = geom.atomic_numbers == zv
            sp_r.append(err_r[:, :, mk].square().mean())
            sp_v.append(err_v[:, :, mk].square().mean())
            kp = ke_atom_p[:, :, mk].mean(dim=-1)
            kt = ke_atom_t[:, :, mk].mean(dim=-1)
            ep = (0.02 * kt.detach()).clamp_min(1e-10)
            lr = torch.log((kp + ep) / (kt + ep))
            sp_ke.append(lr.square().mean() + 0.50 * lr.mean(dim=0).square().mean())
        loss_r = 0.50 * loss_r + 0.50 * torch.stack(sp_r).mean()
        loss_v = 0.50 * loss_v + 0.50 * torch.stack(sp_v).mean()
        loss_ke = 0.35 * log_sys.square().mean() + 0.65 * torch.stack(sp_ke).mean()
    else:
        eps_at = (0.05 * ke_sys_t.detach()).clamp_min(1e-10)
        log_at = torch.log((ke_atom_p + eps_at) / (ke_atom_t + eps_at))
        loss_ke = 0.50 * log_sys.square().mean() + 0.30 * log_at.square().mean() + 0.40 * log_sys.mean(dim=0).square().mean()

    sm0 = geom.sqrt_mass[None, :, None]
    loss_a0 = ((sm0 * (pred_a0 - target_a0)) / max(ma0_scale, 1e-6)).square().mean()

    total = 0.45 * loss_r + 0.45 * loss_v + 0.35 * loss_spec + 0.24 * loss_ke + 0.25 * loss_a0
    return total, {
        "r": float(loss_r.detach()),
        "v": float(loss_v.detach()),
        "spec": float(loss_spec.detach()),
        "ke": float(loss_ke.detach()),
        "a0": float(loss_a0.detach()),
    }
