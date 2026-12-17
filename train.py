"""Continuous-lag training & evaluation script for CVNO (Paper 1 Release).

Trains MassWeightedVelocityOperator on 1 fs NVE crystal trajectory (.npz) files with:
  - Continuous multi-lag displacement & velocity supervision (e.g. [2, 5, 10, 15, 20] fs)
  - Dimensionless log-kinetic-energy ratio regularization
  - Optional t=0 exact force tangent supervision (F0 / m)
  - Multi-scale semigroup consistency & 2-step autoregressive pushforward stabilization
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from losses import mass_weighted_lag_loss, pushforward_2step_loss, semigroup_consistency_loss
from observables import compute_vdos, species_equipartition, vdos_overlap
from operator_model import DEFAULT_CONFIG, FastPeriodicEdges, MassWeightedVelocityOperator, make_geometry
from rollout import rollout_adaptive_cfl, rollout_arbitrary_stride, rollout_super_resolution_1fs
from thermostat import ASE_FS_UNIT, temperature_K

ACC_CONV = float(ASE_FS_UNIT ** 2)  # (eV/A)/amu -> A/fs^2


def load_crystal_npz(path: Path, device: str, cutoff: float = 4.5) -> dict:
    with np.load(path, allow_pickle=False) as d:
        geom = make_geometry(d["Z"], d["masses_amu"], d["cell_A"], d["pbc"], device=device, cutoff=cutoff)
        acc = None
        if "force_eV_per_A" in d:
            a = (d["force_eV_per_A"].astype(np.float64) / d["masses_amu"][None, :, None]) * ACC_CONV
            a -= (a * (d["masses_amu"][None, :, None] / d["masses_amu"].sum())).sum(axis=1, keepdims=True)
            acc = torch.from_numpy(a.astype(np.float32)).to(device)
        return {
            "name": str(d["name"].item()) if "name" in d else path.stem,
            "target_T_K": float(d["target_T_K"].item()) if "target_T_K" in d else 400.0,
            "geom": geom,
            "edges_fn": FastPeriodicEdges(geom),
            "r_A": torch.from_numpy(d["r_A"].astype(np.float32)).to(device),
            "v_A_fs": torch.from_numpy(d["v_A_fs"].astype(np.float32)).to(device),
            "acc_A_fs2": acc,
            "masses_amu": d["masses_amu"].astype(np.float64),
            "Z": d["Z"].astype(np.int64),
        }


def compute_dataset_scales(mats: list[dict], lags: list[int], train_end: int, device: str):
    mv2, ma02 = [], []
    mr2 = {l: [] for l in lags}
    mdv2 = {l: [] for l in lags}
    for m in mats:
        sm = m["geom"].sqrt_mass[None, :, None]
        T = min(train_end, len(m["r_A"]))
        v = m["v_A_fs"][:T]
        v_com = (v * m["geom"].mass_fraction[None, :, None]).sum(dim=1, keepdim=True)
        mv2.append(((v - v_com) * sm).square().mean().item())
        if m["acc_A_fs2"] is not None:
            ma02.append((m["acc_A_fs2"][:T] * sm).square().mean().item())
        for l in lags:
            mr2[l].append(((m["r_A"][l:T] - m["r_A"][:T - l]) * sm).square().mean().item())
            mdv2[l].append(((m["v_A_fs"][l:T] - m["v_A_fs"][:T - l]) * sm).square().mean().item())

    mv_rms = float(np.sqrt(np.mean(mv2)))
    ma0_rms = float(np.sqrt(np.mean(ma02))) if ma02 else 1.0
    mr_s = torch.tensor([float(np.sqrt(np.mean(mr2[l]))) for l in lags], dtype=torch.float32, device=device)
    mdv_s = torch.tensor([float(np.sqrt(np.mean(mdv2[l]))) for l in lags], dtype=torch.float32, device=device)
    return mv_rms, ma0_rms, mr_s, mdv_s


def main():
    p = argparse.ArgumentParser(description="Train and evaluate CVNO continuous-time velocity operator.")
    p.add_argument("--data-dir", type=Path, required=True, help="Directory of 1 fs crystal .npz trajectories")
    p.add_argument("--out-dir", type=Path, default=Path("runs/cvno"))
    p.add_argument("--lags", type=int, nargs="+", default=[2, 5, 10, 15, 20])
    p.add_argument("--train-frames", type=int, default=1500)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(args.data_dir.glob("*.npz"))
    mats = [load_crystal_npz(fp, device=args.device) for fp in paths]
    mv_rms, ma0_rms, mr_s, mdv_s = compute_dataset_scales(mats, args.lags, args.train_frames, args.device)

    cfg = {**DEFAULT_CONFIG}
    model = MassWeightedVelocityOperator(mv_rms=mv_rms, avg_neighbors=24.0, config=cfg).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)
    times = torch.tensor([float(l) for l in args.lags], dtype=torch.float32, device=args.device)
    max_lag = max(args.lags)

    t0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        m = mats[int(rng.integers(0, len(mats)))]
        T_lim = min(args.train_frames, len(m["r_A"])) - max(max_lag, 20) - 1
        starts = rng.integers(0, T_lim, size=args.batch)

        r0 = m["r_A"][starts]
        v0 = m["v_A_fs"][starts]
        t_dr = torch.stack([m["r_A"][starts + l] - r0 for l in args.lags], dim=1)
        t_v = torch.stack([m["v_A_fs"][starts + l] for l in args.lags], dim=1)
        t_a0 = m["acc_A_fs2"][starts] if m["acc_A_fs2"] is not None else None

        e0 = m["edges_fn"](r0)
        pred_dr, pred_v, pred_a0 = model(r0, v0, times, m["geom"], edges=e0, return_acc0=True)
        loss, parts = mass_weighted_lag_loss(
            pred_dr, pred_v, t_dr, t_v, m["geom"],
            mr_scale=mr_s, mdv_scale=mdv_s,
            pred_acc0=pred_a0, target_acc0=t_a0, ma0_scale=ma0_rms,
        )
        if step % 4 == 0:
            loss = loss + 0.05 * semigroup_consistency_loss(
                model, r0[:4], v0[:4], 5.0, 10.0, m["geom"], mv_rms=mv_rms, edges_fn=m["edges_fn"]
            )
        if step > int(0.65 * args.steps) and step % 2 == 0:
            loss = loss + 0.15 * pushforward_2step_loss(
                model, m["r_A"], m["v_A_fs"], starts[:6], 10, m["geom"], mv_rms=mv_rms, edges_fn=m["edges_fn"]
            )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 500 == 0 or step == args.steps:
            print(f"step={step:5d} loss={loss.item():.4f} (r={parts['loss_r']:.4f} v={parts['loss_v']:.4f} ke={parts['loss_ke']:.4f}) elapsed={time.perf_counter()-t0:.1f}s")

    ckpt_path = args.out_dir / "checkpoint_cvno.pt"
    torch.save({"model_state_dict": model.state_dict(), "mv_rms": mv_rms, "avg_neighbors": 24.0, "config": cfg}, ckpt_path)

    report = {}
    for m in mats:
        s0 = min(args.train_frames, len(m["r_A"]) - 1001)
        r_init, v_init = m["r_A"][s0 : s0 + 1], m["v_A_fs"][s0 : s0 + 1]
        v_ref_1fs = m["v_A_fs"][s0 : s0 + 1001].cpu().numpy()
        vd_ref = compute_vdos(v_ref_1fs, dt_fs=1.0, numbers=m["Z"])

        fixed = rollout_arbitrary_stride(model, r_init, v_init, m["geom"], stride_fs=10.0, duration_fs=1000.0, target_T_K=m["target_T_K"], edges_fn=m["edges_fn"])
        sr1fs = rollout_super_resolution_1fs(model, r_init, v_init, m["geom"], coarse_stride_fs=10, duration_fs=1000, target_T_K=m["target_T_K"], edges_fn=m["edges_fn"])
        adap = rollout_adaptive_cfl(model, r_init, v_init, m["geom"], duration_fs=1000.0, target_T_K=m["target_T_K"], edges_fn=m["edges_fn"])

        vd_sr = compute_vdos(sr1fs["v_1fs_A_fs"], dt_fs=1.0, numbers=m["Z"])
        vd_ad = compute_vdos(adap["v_1fs_A_fs"], dt_fs=1.0, numbers=m["Z"])
        eq = species_equipartition(fixed["v_A_fs"], m["Z"], m["masses_amu"])

        report[m["name"]] = {
            "fixed_10fs_T_K": round(float(np.mean(temperature_K(fixed["v_A_fs"], m["masses_amu"]))), 2),
            "sr_1fs_VDOS_overlap": round(vdos_overlap(vd_sr["total"], vd_ref["total"], vd_ref["freqs_cm1"]), 4),
            "adaptive_dt_mean_fs": round(adap["dt_mean_fs"], 2),
            "adaptive_1fs_VDOS_overlap": round(vdos_overlap(vd_ad["total"], vd_ref["total"], vd_ref["freqs_cm1"]), 4),
            "equipartition": {str(k): round(v["equipartition_ratio"], 3) for k, v in eq["species"].items()},
        }
    (args.out_dir / "eval_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
