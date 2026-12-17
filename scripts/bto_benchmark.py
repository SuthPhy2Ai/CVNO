"""320-Atom Perovskite BaTiO3 (500 K NVT-CSVR) Direct Benchmark vs TrajCast."""
from __future__ import annotations

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from losses import mass_weighted_lag_loss, semigroup_consistency_loss
from observables import compute_msd, compute_vdos, species_equipartition, vdos_overlap
from operator_model import DEFAULT_CONFIG, FastPeriodicEdges, MassWeightedVelocityOperator, make_geometry
from rollout import rollout_arbitrary_stride
from thermostat import temperature_K

VAL_ROOTS_REL = [0, 2228, 4456, 6685, 8913, 11142, 13370, 15599]


def load_bto(data_dir: Path, device: str):
    man = json.loads((data_dir / "manifest.json").read_text())
    if (data_dir / "train_0/positions.npy").exists():
        geom = make_geometry(man["atomic_numbers"], man["masses_amu"], man["cell"], man["pbc"], device=device, cutoff=4.5)
        train_slices = [
            (
                np.load(data_dir / "train_0/positions.npy", mmap_mode="r"),
                np.load(data_dir / "train_0/velocities.npy", mmap_mode="r"),
            )
        ]
        r_val = np.load(data_dir / "val/positions.npy", mmap_mode="r")
        v_val = np.load(data_dir / "val/velocities.npy", mmap_mode="r")
    else:
        tr_z = np.load(data_dir / "train_0.npz")
        va_z = np.load(data_dir / "val.npz")
        z_arr = tr_z["atomic_numbers"]
        z_to_sym = {v: k for k, v in man["species_atomic_numbers"].items()}
        m_arr = np.array([man["model_xyz_masses_amu"][z_to_sym[int(z)]] for z in z_arr], dtype=np.float64)
        geom = make_geometry(z_arr, m_arr, tr_z["cell"], tr_z["pbc"], device=device, cutoff=4.5)
        # Keep disjoint chronological slices separate so lag sampling never crosses 200 ps gaps.
        train_slices = []
        for k in range(3):
            fp = data_dir / f"train_{k}.npz"
            if fp.exists():
                with np.load(fp) as sl:
                    train_slices.append((sl["positions"].copy(), sl["velocities"].copy()))
        r_val, v_val = va_z["positions"], va_z["velocities"]
    return geom, train_slices, r_val, v_val


def compute_bto_scales(train_slices: list[tuple[np.ndarray, np.ndarray]], geom, rng):
    lags = [1, 2, 4, 6, 8]
    max_lag = max(lags)
    sm = geom.sqrt_mass[None, :, None]
    mv2_vals = []
    mr2_vals = {l: [] for l in lags}
    mdv2_vals = {l: [] for l in lags}
    n_per_slice = max(64, 256 // max(len(train_slices), 1))
    for r_tr, v_tr in train_slices:
        idx = rng.integers(0, len(r_tr) - max_lag - 1, size=n_per_slice)
        v0 = torch.from_numpy(np.array(v_tr[idx], dtype=np.float32)).to(geom.masses.device)
        v_com = (v0 * geom.mass_fraction[None, :, None]).sum(dim=1, keepdim=True)
        mv2_vals.append(float(((v0 - v_com) * sm).square().mean().item()))
        r0 = torch.from_numpy(np.array(r_tr[idx], dtype=np.float32)).to(geom.masses.device)
        for l in lags:
            r1 = torch.from_numpy(np.array(r_tr[idx + l], dtype=np.float32)).to(geom.masses.device)
            v1 = torch.from_numpy(np.array(v_tr[idx + l], dtype=np.float32)).to(geom.masses.device)
            mr2_vals[l].append(float(((r1 - r0) * sm).square().mean().item()))
            mdv2_vals[l].append(float(((v1 - v0) * sm).square().mean().item()))
    mv_rms = float(np.sqrt(np.mean(mv2_vals)))
    mr_scales = {l * 5.0: float(np.sqrt(np.mean(mr2_vals[l]))) for l in lags}
    mdv_scales = {l * 5.0: float(np.sqrt(np.mean(mdv2_vals[l]))) for l in lags}
    return mv_rms, mr_scales, mdv_scales


def main():
    p = argparse.ArgumentParser(description="320-atom BaTiO3 benchmark against TrajCast.")
    p.add_argument("--data-dir", type=Path, default=Path("data/bto320"))
    p.add_argument("--out-dir", type=Path, default=Path("runs/bto_benchmark"))
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    geom, train_slices, r_val, v_val = load_bto(args.data_dir, args.device)
    edges_fn = FastPeriodicEdges(geom)
    rng = np.random.default_rng(42)
    mv_rms, mr_scales, mdv_scales = compute_bto_scales(train_slices, geom, rng)

    model = MassWeightedVelocityOperator(mv_rms=mv_rms, avg_neighbors=24.0, config=DEFAULT_CONFIG).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)

    lags_frames = [1, 2, 4, 6, 8]
    max_lag = max(lags_frames)
    times = torch.tensor([l * 5.0 for l in lags_frames], dtype=torch.float32, device=args.device)
    mr_s = torch.tensor([mr_scales[l * 5.0] for l in lags_frames], dtype=torch.float32, device=args.device)
    mdv_s = torch.tensor([mdv_scales[l * 5.0] for l in lags_frames], dtype=torch.float32, device=args.device)

    t0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        model.train()
        r_tr, v_tr = train_slices[int(rng.integers(0, len(train_slices)))]
        starts = rng.integers(0, len(r_tr) - max_lag - 1, size=args.batch)
        r0 = torch.from_numpy(np.array(r_tr[starts], dtype=np.float32)).to(args.device)
        v0 = torch.from_numpy(np.array(v_tr[starts], dtype=np.float32)).to(args.device)
        t_dr = torch.stack([torch.from_numpy(np.array(r_tr[starts + l], dtype=np.float32)).to(args.device) - r0 for l in lags_frames], dim=1)
        t_v = torch.stack([torch.from_numpy(np.array(v_tr[starts + l], dtype=np.float32)).to(args.device) for l in lags_frames], dim=1)

        pred_dr, pred_v = model(r0, v0, times, geom, edges=edges_fn(r0))
        loss, parts = mass_weighted_lag_loss(pred_dr, pred_v, t_dr, t_v, geom, mr_scale=mr_s, mdv_scale=mdv_s, w_ke=0.10, w_acc0=0.0)
        if step % 4 == 0:
            loss = loss + 0.08 * semigroup_consistency_loss(model, r0, v0, 5.0, 10.0, geom, mv_rms=mv_rms, edges_fn=edges_fn)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 500 == 0 or step == args.steps:
            print(f"step={step:4d} loss={loss.item():.4f} elapsed={time.perf_counter()-t0:.1f}s")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_state_dict": model.state_dict(), "mv_rms": mv_rms, "avg_neighbors": 24.0, "config": DEFAULT_CONFIG},
        args.out_dir / "ckpt_bto320.pt",
    )
    m_np, z_np = geom.masses.cpu().numpy(), geom.atomic_numbers.cpu().numpy()
    all_T, all_heat, all_msd_o, eq_list, vdos_scores, times_s = [], [], [], [], [], []
    eval_roots = VAL_ROOTS_REL if len(r_val) > max(VAL_ROOTS_REL) + 401 else [0]
    for root in eval_roots:
        r_i = torch.from_numpy(np.array(r_val[root : root + 1], dtype=np.float32)).to(args.device)
        v_i = torch.from_numpy(np.array(v_val[root : root + 1], dtype=np.float32)).to(args.device)
        out = rollout_arbitrary_stride(model, r_i, v_i, geom, stride_fs=10.0, duration_fs=2000.0, target_T_K=500.0, edges_fn=edges_fn, seed=20261124 + root)
        times_s.append(out["wall_s"])
        all_T.append(float(np.mean(temperature_K(out["v_A_fs"], m_np))))
        all_heat.append(out["bath_heat_meV_atom"])
        all_msd_o.append(float(compute_msd(out["r_A"], z_np)["species"][8][-1]))
        eq_list.append(species_equipartition(out["v_A_fs"][len(out["v_A_fs"]) // 2 :], z_np, m_np)["species"])

        v_ref = np.array(v_val[root : root + 401 : 2], dtype=np.float64)
        vd_p = compute_vdos(out["v_A_fs"], dt_fs=10.0, numbers=z_np)
        vd_r = compute_vdos(v_ref[: len(out["v_A_fs"])], dt_fs=10.0, numbers=z_np)
        vdos_scores.append(vdos_overlap(vd_p["total"], vd_r["total"], vd_p["freqs_cm1"]))

    report = {
        "stride_fs": 10.0,
        "mean_prop_s": round(float(np.mean(times_s)), 4),
        "T_mean_K": round(float(np.mean(all_T)), 2),
        "bath_heat_meV_atom": round(float(np.mean(all_heat)), 2),
        "O_MSD_end_A2": round(float(np.mean(all_msd_o)), 4),
        "VDOS_overlap": round(float(np.mean(vdos_scores)), 4),
        "Ba_K_meV": round(float(np.mean([e[56]["K_meV_atom"] for e in eq_list])), 2),
        "Ti_K_meV": round(float(np.mean([e[22]["K_meV_atom"] for e in eq_list])), 2),
        "O_K_meV": round(float(np.mean([e[8]["K_meV_atom"] for e in eq_list])), 2),
    }
    (args.out_dir / "bto_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
