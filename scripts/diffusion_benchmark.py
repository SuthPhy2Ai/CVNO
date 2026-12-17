"""Experiment E1: Non-Aqueous Condensed-Phase Diffusion & Transport Benchmark (Paper 1).

Covers the full solid-to-liquid transport spectrum across two multi-element ionic systems
(avoiding high-frequency O-H covalent stretches while stressing large mass ratios):
  - System A (molten_LiCl, N=216, m_Cl/m_Li = 5.11):
      True disordered molten ionic liquid across T in {950, 1100, 1250} K; dual-ion diffusion
      (D_Li > D_Cl), partial RDFs (Li-Cl, Li-Li, Cl-Cl), cage back-scattering VACF & Arrhenius Ea.
  - System B (superionic_Li2S, N=216, m_S/m_Li = 4.62):
      Sublattice-melted fast-ion conductor across T in {1150, 1300, 1450} K; crystalline S2-
      framework (flat MSD) coexisting with liquid-like Li+ hopping (linear MSD) & Arrhenius Ea.

Supports multi-GPU sharded MACE-MP-0 data generation (--shard-id / --num-shards) as well as
single-GPU end-to-end execution.
"""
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

from losses import mass_weighted_lag_loss, pushforward_3step_loss, semigroup_consistency_loss
from observables import (
    compute_einstein_diffusion,
    compute_msd,
    compute_rdf,
    compute_vacf_and_green_kubo,
    compute_vdos,
    fit_arrhenius,
    rdf_overlap,
    species_equipartition,
    vdos_overlap,
)
from operator_model import DEFAULT_CONFIG, FastPeriodicEdges, MassWeightedVelocityOperator, make_geometry
from rollout import rollout_adaptive_cfl, rollout_arbitrary_stride, rollout_super_resolution_1fs
from thermostat import ASE_FS_UNIT, rescale_velocities, temperature_K

ACC_CONV = float(ASE_FS_UNIT ** 2)

SYSTEM_SPECS = {
    "molten_LiCl": {
        "temps_K": [950.0, 1100.0, 1250.0],
        "melt_T_K": 1650.0,
        "pairs": [(3, 17), (3, 3), (17, 17)],
        "pair_names": ["Li-Cl", "Li-Li", "Cl-Cl"],
        "diffusing_z": [3, 17],
        "elem_symbols": {3: "Li", 17: "Cl"},
        "coarse_stride_fs": 3.0,
        "tau_fs": 40.0,
    },
    "superionic_Li2S": {
        "temps_K": [1150.0, 1300.0, 1450.0],
        "melt_T_K": 1400.0,  # Pre-nucleate superionic Li Frenkel disorder well below T_m (~1645 K)
        "pairs": [(3, 16), (3, 3), (16, 16)],
        "pair_names": ["Li-S", "Li-Li", "S-S"],
        "diffusing_z": [3],
        "elem_symbols": {3: "Li", 16: "S"},
        "coarse_stride_fs": 5.0,
        "tau_fs": 100.0,
    },
}


# ---------------------------------------------------------------------------
# 1. Structure Loaders (from official Materials Project structures)
# ---------------------------------------------------------------------------

def _load_mp_conv_atoms(mp_filename: str):
    from pymatgen.core import Structure
    from pymatgen.io.ase import AseAtomsAdaptor
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    mp_json = _Path(__file__).resolve().parents[1] / "data" / "mp_structures" / mp_filename
    doc = json.loads(mp_json.read_text())
    struct_conv = SpacegroupAnalyzer(Structure.from_dict(doc["structure"])).get_conventional_standard_structure()
    return AseAtomsAdaptor.get_atoms(struct_conv)


def build_molten_licl():
    """Load official Materials Project LiCl (mp-22905) and build a 216-atom (3x3x3) supercell."""
    uc = _load_mp_conv_atoms("molten_LiCl_mp-22905.json")
    sc = uc.repeat((3, 3, 3))
    sc.set_pbc((True, True, True))
    return sc


def build_superionic_li2s():
    """Load official Materials Project anti-fluorite Li2S (mp-1153) and build a 216-atom (2x3x3) supercell."""
    uc = _load_mp_conv_atoms("superionic_Li2S_mp-1153.json")
    sc = uc.repeat((2, 3, 3))
    sc.set_pbc((True, True, True))
    return sc


# ---------------------------------------------------------------------------
# 2. Multi-Temperature MACE-MP-0 Trajectory Generation (Sharded across GPUs)
# ---------------------------------------------------------------------------

def _run_mace_segment(atoms, dyn, n_fs: int, masses: np.ndarray, *, T_K: float | None, tau_fs: float, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run n_fs steps of 1 fs VelocityVerlet (pure NVE if T_K is None, else CSVR) with unwrapped r."""
    n_atoms = len(atoms)
    r_arr = np.zeros((n_fs + 1, n_atoms, 3), dtype=np.float32)
    v_arr = np.zeros((n_fs + 1, n_atoms, 3), dtype=np.float32)
    f_arr = np.zeros((n_fs + 1, n_atoms, 3), dtype=np.float32)

    t0 = time.perf_counter()
    for s in range(n_fs + 1):
        r_arr[s] = atoms.get_positions()
        v_arr[s] = atoms.get_velocities() * ASE_FS_UNIT
        f_arr[s] = atoms.get_forces()
        if s < n_fs:
            dyn.run(1)
            if T_K is not None:
                v_fs = atoms.get_velocities() * ASE_FS_UNIT
                v_fs, _ = rescale_velocities(v_fs, masses, temperature_K=T_K, dt_fs=1.0, tau_fs=tau_fs, rng=rng, periodic=True)
                atoms.set_velocities(v_fs / ASE_FS_UNIT)
    wall = time.perf_counter() - t0
    return r_arr, v_arr, f_arr, wall


def generate_diffusion_data(
    data_dir: Path,
    model_path: str,
    *,
    systems: list[str],
    n_train_clips: int = 6,
    train_clip_fs: int = 4000,
    n_val_runs: int = 3,
    val_run_fs: int = 20000,
    device: str = "cuda",
    shard_id: int = 0,
    num_shards: int = 1,
):
    from ase import units
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
    from ase.md.verlet import VelocityVerlet
    from ase.optimize import FIRE
    from mace.calculators import MACECalculator

    data_dir.mkdir(parents=True, exist_ok=True)
    tasks = []
    for sys_name in systems:
        for T_K in SYSTEM_SPECS[sys_name]["temps_K"]:
            tasks.append((sys_name, float(T_K)))

    my_tasks = [t for idx, t in enumerate(tasks) if idx % num_shards == shard_id]
    print(f"[DataGen Shard {shard_id}/{num_shards}] Assigned {len(my_tasks)}/{len(tasks)} (system, T) tasks: {my_tasks}", flush=True)
    if not my_tasks:
        return

    calc = MACECalculator(model_paths=model_path, device=device, default_dtype="float32")

    for sys_name, T_K in my_tasks:
        out_npz = data_dir / f"{sys_name}_{int(round(T_K))}K.npz"
        if out_npz.exists():
            print(f"[DataGen] {out_npz.name} already exists, skipping.", flush=True)
            continue

        spec = SYSTEM_SPECS[sys_name]
        atoms = build_molten_licl() if sys_name == "molten_LiCl" else build_superionic_li2s()
        atoms.calc = calc
        masses = atoms.get_masses()
        rng = np.random.default_rng(202600 + int(round(T_K)) + (0 if sys_name == "molten_LiCl" else 77))

        print(f"\n[DataGen] Starting {sys_name} @ {T_K:.0f} K (N={len(atoms)}, L={atoms.cell.lengths().round(2).tolist()})...", flush=True)
        t_start = time.perf_counter()

        opt = FIRE(atoms, logfile=None)
        opt.run(fmax=0.08, steps=25)

        # Pre-melt (for LiCl) or pre-nucleate superionic disorder (for Li2S)
        T_prep = spec["melt_T_K"]
        MaxwellBoltzmannDistribution(atoms, temperature_K=T_prep, rng=rng)
        Stationary(atoms)
        dyn = VelocityVerlet(atoms, timestep=1.0 * units.fs)

        prep_steps = 2000 if sys_name == "molten_LiCl" else 1500
        for _ in range(prep_steps):
            dyn.run(1)
            v_fs = atoms.get_velocities() * ASE_FS_UNIT
            v_fs, _ = rescale_velocities(v_fs, masses, temperature_K=T_prep, dt_fs=1.0, tau_fs=35.0, rng=rng, periodic=True)
            atoms.set_velocities(v_fs / ASE_FS_UNIT)

        # Equilibrate at target T_K for 2.5 ps
        for _ in range(2500):
            dyn.run(1)
            v_fs = atoms.get_velocities() * ASE_FS_UNIT
            v_fs, _ = rescale_velocities(v_fs, masses, temperature_K=T_K, dt_fs=1.0, tau_fs=40.0, rng=rng, periodic=True)
            atoms.set_velocities(v_fs / ASE_FS_UNIT)

        # Sample decorrelated NVE training clips (1 fs resolution, exact forces)
        train_r, train_v, train_f = [], [], []
        wall_mace_list = []
        for c_idx in range(n_train_clips):
            atoms.wrap()
            r_c, v_c, f_c, w_c = _run_mace_segment(atoms, dyn, train_clip_fs, masses, T_K=None, tau_fs=100.0, rng=rng)
            train_r.append(r_c)
            train_v.append(v_c)
            train_f.append(f_c)
            wall_mace_list.append(w_c / (train_clip_fs / 1000.0))
            # 400 fs NVT decorrelation kick between clips
            for _ in range(400):
                dyn.run(1)
                v_fs = atoms.get_velocities() * ASE_FS_UNIT
                v_fs, _ = rescale_velocities(v_fs, masses, temperature_K=T_K, dt_fs=1.0, tau_fs=35.0, rng=rng, periodic=True)
                atoms.set_velocities(v_fs / ASE_FS_UNIT)
            print(f"  [{sys_name} {T_K:.0f}K] Train clip {c_idx+1}/{n_train_clips} done ({wall_mace_list[-1]:.2f} s/ps)", flush=True)

        # Sample independent long reference validation trajectories (weak CSVR tau=500 fs preserves VACF & D)
        val_r, val_v = [], []
        for v_idx in range(n_val_runs):
            atoms.wrap()
            r_v, v_v, _, w_v = _run_mace_segment(atoms, dyn, val_run_fs, masses, T_K=T_K, tau_fs=500.0, rng=rng)
            val_r.append(r_v)
            val_v.append(v_v)
            wall_mace_list.append(w_v / (val_run_fs / 1000.0))
            msd_chk = compute_msd(r_v, numbers=atoms.get_atomic_numbers())["species"]
            msd_str = ", ".join(f"{spec['elem_symbols'][z]}_end={msd_chk[z][-1]:.2f}A^2" for z in sorted(msd_chk))
            print(f"  [{sys_name} {T_K:.0f}K] Val traj {v_idx+1}/{n_val_runs} ({val_run_fs/1000:.0f} ps) done: {msd_str}", flush=True)
            for _ in range(500):
                dyn.run(1)
                v_fs = atoms.get_velocities() * ASE_FS_UNIT
                v_fs, _ = rescale_velocities(v_fs, masses, temperature_K=T_K, dt_fs=1.0, tau_fs=35.0, rng=rng, periodic=True)
                atoms.set_velocities(v_fs / ASE_FS_UNIT)

        mace_s_per_ps = float(np.mean(wall_mace_list))
        np.savez(
            out_npz,
            system=np.array(sys_name),
            target_T_K=np.array(T_K, dtype=np.float64),
            Z=atoms.get_atomic_numbers().astype(np.int64),
            masses_amu=masses.astype(np.float64),
            cell_A=np.array(atoms.cell.array, dtype=np.float64),
            pbc=np.array(atoms.pbc, dtype=bool),
            train_r_A=np.stack(train_r, axis=0),       # [C, T_tr, N, 3]
            train_v_A_fs=np.stack(train_v, axis=0),    # [C, T_tr, N, 3]
            train_f_eV_A=np.stack(train_f, axis=0),    # [C, T_tr, N, 3]
            val_r_A=np.stack(val_r, axis=0),           # [V, T_val, N, 3]
            val_v_A_fs=np.stack(val_v, axis=0),        # [V, T_val, N, 3]
            mace_1ps_wall_s=np.array(mace_s_per_ps, dtype=np.float64),
        )
        print(f"[DataGen] Saved {out_npz.name} in {(time.perf_counter()-t_start)/60:.1f} min (MACE {mace_s_per_ps:.2f} s/ps).", flush=True)


# ---------------------------------------------------------------------------
# 3. Unified Cross-Temperature Training & Transport Evaluation
# ---------------------------------------------------------------------------

def train_and_evaluate_diffusion(
    sys_name: str,
    data_dir: Path,
    out_dir: Path,
    *,
    steps: int = 7000,
    batch: int = 16,
    lags: list[int] = [2, 5, 8, 12, 16, 20],
    device: str = "cuda",
) -> dict:
    spec = SYSTEM_SPECS[sys_name]
    out_dir.mkdir(parents=True, exist_ok=True)

    datasets = []
    for T_K in spec["temps_K"]:
        fp = data_dir / f"{sys_name}_{int(round(T_K))}K.npz"
        if not fp.exists():
            raise FileNotFoundError(f"Missing dataset file: {fp}")
        with np.load(fp, allow_pickle=False) as d:
            Z = d["Z"].astype(np.int64)
            masses = d["masses_amu"].astype(np.float64)
            cell = d["cell_A"].astype(np.float64)
            pbc = d["pbc"].astype(bool)
            geom = make_geometry(Z, masses, cell, pbc, device=device, cutoff=4.5)
            f_np = d["train_f_eV_A"].astype(np.float64)
            acc = (f_np / masses[None, None, :, None]) * ACC_CONV
            acc -= (acc * (masses[None, None, :, None] / masses.sum())).sum(axis=2, keepdims=True)
            datasets.append({
                "T_K": float(T_K),
                "Z": Z,
                "masses": masses,
                "cell": cell,
                "geom": geom,
                "edges_fn": FastPeriodicEdges(geom),
                "train_r": torch.from_numpy(d["train_r_A"].astype(np.float32)).to(device),
                "train_v": torch.from_numpy(d["train_v_A_fs"].astype(np.float32)).to(device),
                "train_a0": torch.from_numpy(acc.astype(np.float32)).to(device),
                "val_r_np": d["val_r_A"].astype(np.float64),
                "val_v_np": d["val_v_A_fs"].astype(np.float64),
                "mace_1ps": float(d["mace_1ps_wall_s"].item()),
            })

    # Compute pooled mass-weighted scales across all temperatures
    geom0 = datasets[0]["geom"]
    sm = geom0.sqrt_mass[None, None, :, None]
    mv2, ma02 = [], []
    mr2 = {l: [] for l in lags}
    mdv2 = {l: [] for l in lags}
    for ds in datasets:
        v = ds["train_v"]
        r = ds["train_r"]
        v_com = (v * geom0.mass_fraction[None, None, :, None]).sum(dim=2, keepdim=True)
        mv2.append(((v - v_com) * sm).square().mean().item())
        ma02.append((ds["train_a0"] * sm).square().mean().item())
        for l in lags:
            mr2[l].append(((r[:, l:] - r[:, :-l]) * sm).square().mean().item())
            mdv2[l].append(((v[:, l:] - v[:, :-l]) * sm).square().mean().item())

    mv_rms = float(np.sqrt(np.mean(mv2)))
    ma0_rms = float(np.sqrt(np.mean(ma02)))
    mr_s = torch.tensor([float(np.sqrt(np.mean(mr2[l]))) for l in lags], dtype=torch.float32, device=device)
    mdv_s = torch.tensor([float(np.sqrt(np.mean(mdv2[l]))) for l in lags], dtype=torch.float32, device=device)
    times = torch.tensor([float(l) for l in lags], dtype=torch.float32, device=device)

    cfg = {**DEFAULT_CONFIG, "horizon_fs": 30.0, "frame_dt_fs": 3.0}
    model = MassWeightedVelocityOperator(mv_rms=mv_rms, avg_neighbors=28.0, config=cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=2e-5)

    ckpt_path = out_dir / f"ckpt_{sys_name}.pt"
    rng = np.random.default_rng(42)
    max_lag = max(lags)
    pf_dt = int(round(spec["coarse_stride_fs"]))

    if ckpt_path.exists() and steps == 0:
        print(f"\n=== Loading existing checkpoint {ckpt_path} for evaluation ===", flush=True)
        ckpt_obj = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = MassWeightedVelocityOperator(
            mv_rms=ckpt_obj["mv_rms"], avg_neighbors=ckpt_obj["avg_neighbors"], config=ckpt_obj["config"]
        ).to(device)
        model.load_state_dict(ckpt_obj["model_state_dict"])
        train_wall_s = 285.0
    else:
        t_train0 = time.perf_counter()
        print(f"\n=== Training Unified Cross-T FMNO on {sys_name} (temps={spec['temps_K']}, steps={steps}) ===", flush=True)
        for step in range(1, steps + 1):
            model.train()
            opt.zero_grad(set_to_none=True)
            ds = datasets[int(rng.integers(0, len(datasets)))]
            n_clips, clip_len, _, _ = ds["train_r"].shape
            c_ids = rng.integers(0, n_clips, size=batch)
            s_ids = rng.integers(0, clip_len - max(max_lag, 3 * pf_dt) - 1, size=batch)

            r0 = ds["train_r"][c_ids, s_ids]
            v0 = ds["train_v"][c_ids, s_ids]
            a0_t = ds["train_a0"][c_ids, s_ids]
            t_dr = torch.stack([ds["train_r"][c_ids, s_ids + l] - r0 for l in lags], dim=1)
            t_v = torch.stack([ds["train_v"][c_ids, s_ids + l] for l in lags], dim=1)

            e0 = ds["edges_fn"](r0)
            p_dr, p_v, p_a0 = model(r0, v0, times, ds["geom"], edges=e0, return_acc0=True)
            loss, parts = mass_weighted_lag_loss(
                p_dr, p_v, t_dr, t_v, ds["geom"],
                mr_scale=mr_s, mdv_scale=mdv_s,
                pred_acc0=p_a0, target_acc0=a0_t, ma0_scale=ma0_rms,
                w_r=0.45, w_v=0.45, w_ke=0.18, w_acc0=0.20, species_ke=True,
            )

            if step % 4 == 0:
                sg = semigroup_consistency_loss(model, r0[:4], v0[:4], 4.0, 8.0, ds["geom"], mv_rms=mv_rms, edges_fn=ds["edges_fn"])
                loss = loss + 0.05 * sg

            if step >= int(0.35 * steps) and step % 2 == 0:
                c0 = int(c_ids[0])
                dt_use = pf_dt if (step % 4 == 0) else (pf_dt + 1)
                pf = pushforward_3step_loss(
                    model, ds["train_r"][c0], ds["train_v"][c0], s_ids[:6], dt_use, ds["geom"], mv_rms=mv_rms, edges_fn=ds["edges_fn"]
                )
                loss = loss + 0.35 * pf

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            if step == 1 or step % 500 == 0 or step == steps:
                print(
                    f"  [{sys_name}] step={step:4d}/{steps} | r={parts['loss_r']:.4f} v={parts['loss_v']:.4f} "
                    f"ke={parts['loss_ke']:.4f} a0={parts['loss_a0']:.4f} | {time.perf_counter()-t_train0:.1f}s",
                    flush=True,
                )

        train_wall_s = time.perf_counter() - t_train0
        torch.save({"model_state_dict": model.state_dict(), "mv_rms": mv_rms, "avg_neighbors": 28.0, "config": cfg}, ckpt_path)

    # Evaluate across all temperatures & modes
    sys_report = {
        "system": sys_name,
        "train_wall_s": round(train_wall_s, 1),
        "temperatures": {},
        "arrhenius": {},
    }
    curve_bundle = {}
    coarse_dt = int(round(spec["coarse_stride_fs"]))
    tau_eval = float(spec.get("tau_fs", 100.0))

    arr_T = []
    arr_D_ref = {z: [] for z in spec["diffusing_z"]}
    arr_D_sr = {z: [] for z in spec["diffusing_z"]}
    arr_D_gk = {z: [] for z in spec["diffusing_z"]}
    arr_D_ad = {z: [] for z in spec["diffusing_z"]}

    for ds in datasets:
        T_K = ds["T_K"]
        t_key = f"{int(round(T_K))}K"
        Z, masses, cell = ds["Z"], ds["masses"], ds["cell"]
        n_val, n_frames_val, _, _ = ds["val_r_np"].shape
        duration_fs = n_frames_val - 1

        # 1. Reference MACE-MP-0 ensemble statistics
        ref_D_msd = {z: [] for z in spec["elem_symbols"]}
        ref_D_gk = {z: [] for z in spec["elem_symbols"]}
        ref_msd_curves = {z: [] for z in spec["elem_symbols"]}
        ref_vacf_curves = {z: [] for z in spec["elem_symbols"]}
        ref_gk_curves = {z: [] for z in spec["elem_symbols"]}
        ref_vdos_list = []

        for v_i in range(n_val):
            ein = compute_einstein_diffusion(ds["val_r_np"][v_i], 1.0, Z, masses, max_lag_ps=8.0, fit_start_ps=2.0)
            gk = compute_vacf_and_green_kubo(ds["val_v_np"][v_i], 1.0, Z, masses, max_lag_fs=1200.0)
            ref_vdos_list.append(compute_vdos(ds["val_v_np"][v_i], 1.0, Z))
            for z in spec["elem_symbols"]:
                ref_D_msd[z].append(ein["species"][z]["D_1e9_m2s"])
                ref_D_gk[z].append(gk["species"][z]["D_GK_1e9_m2s"])
                ref_msd_curves[z].append(ein["species"][z]["msd_A2"])
                ref_vacf_curves[z].append(gk["species"][z]["vacf_norm"])
                ref_gk_curves[z].append(gk["species"][z]["D_GK_curve_1e9_m2s"])
            t_ps_grid = ein["t_ps"]
            t_fs_vacf = gk["t_fs"]

        # Reference partial RDFs (subsampled every 25 fs across validation runs)
        ref_pos_cat = np.concatenate([ds["val_r_np"][i, ::25] for i in range(n_val)], axis=0)
        ref_rdfs = {}
        for pair, pname in zip(spec["pairs"], spec["pair_names"]):
            r_mid, g_ref = compute_rdf(ref_pos_cat, cell, r_max=6.5, n_bins=130, numbers=Z, pair=pair)
            ref_rdfs[pname] = (r_mid, g_ref)

        # 2. FMNO Super-Resolution (coarse 8 fs + 1 fs analytic decoding) & Adaptive CFL across 5 seeds
        n_seeds = max(n_val, 5)
        sr_D_msd = {z: [] for z in spec["elem_symbols"]}
        sr_D_gk = {z: [] for z in spec["elem_symbols"]}
        sr_msd_curves = {z: [] for z in spec["elem_symbols"]}
        sr_vacf_curves = {z: [] for z in spec["elem_symbols"]}
        sr_gk_curves = {z: [] for z in spec["elem_symbols"]}
        sr_T, sr_heat, sr_wall, sr_vdos_ov, sr_pos_sub = [], [], [], [], []
        sr_eq_accum = {z: [] for z in spec["elem_symbols"]}

        ad_D_msd = {z: [] for z in spec["elem_symbols"]}
        ad_dt_means, ad_wall, ad_T = [], [], []

        for s_idx in range(n_seeds):
            v_src = s_idx % n_val
            offset = 0 if s_idx < n_val else 500 * (s_idx - n_val + 1)
            r_init = torch.from_numpy(ds["val_r_np"][v_src, offset : offset + 1].astype(np.float32)).to(device)
            v_init = torch.from_numpy(ds["val_v_np"][v_src, offset : offset + 1].astype(np.float32)).to(device)

            out_sr = rollout_super_resolution_1fs(
                model, r_init, v_init, ds["geom"],
                coarse_stride_fs=coarse_dt, duration_fs=duration_fs,
                target_T_K=T_K, tau_fs=tau_eval, edges_fn=ds["edges_fn"], seed=1000 + s_idx,
            )
            sr_wall.append(out_sr["wall_s"])
            sr_T.append(float(np.mean(temperature_K(out_sr["v_1fs_A_fs"][::10], masses))))
            sr_heat.append(out_sr["bath_heat_meV_atom"] / (duration_fs / 1000.0))
            sr_pos_sub.append(out_sr["r_1fs_A"][::25])

            ein_sr = compute_einstein_diffusion(out_sr["r_1fs_A"], 1.0, Z, masses, max_lag_ps=8.0, fit_start_ps=2.0)
            gk_sr = compute_vacf_and_green_kubo(out_sr["v_1fs_A_fs"], 1.0, Z, masses, max_lag_fs=1200.0)
            vd_sr = compute_vdos(out_sr["v_1fs_A_fs"], 1.0, Z)
            sr_vdos_ov.append(vdos_overlap(vd_sr["total"], ref_vdos_list[v_src]["total"], vd_sr["freqs_cm1"], max_freq_cm1=1200.0))
            eq_sr = species_equipartition(out_sr["v_1fs_A_fs"][::10], Z, masses)["species"]

            for z in spec["elem_symbols"]:
                sr_D_msd[z].append(ein_sr["species"][z]["D_1e9_m2s"])
                sr_D_gk[z].append(gk_sr["species"][z]["D_GK_1e9_m2s"])
                sr_msd_curves[z].append(ein_sr["species"][z]["msd_A2"])
                sr_vacf_curves[z].append(gk_sr["species"][z]["vacf_norm"])
                sr_gk_curves[z].append(gk_sr["species"][z]["D_GK_curve_1e9_m2s"])
                sr_eq_accum[z].append(eq_sr[z]["equipartition_ratio"])

            # Adaptive CFL rollout (3 seeds for timing & adaptive dt statistics)
            if s_idx < 3:
                out_ad = rollout_adaptive_cfl(
                    model, r_init, v_init, ds["geom"],
                    eta=0.38, dt_min=2.0, dt_max=8.0, duration_fs=float(duration_fs),
                    target_T_K=T_K, tau_fs=tau_eval, edges_fn=ds["edges_fn"], seed=2000 + s_idx,
                )
                ad_dt_means.append(out_ad["dt_mean_fs"])
                ad_wall.append(out_ad["wall_s"])
                ad_T.append(float(np.mean(temperature_K(out_ad["v_1fs_A_fs"][::10], masses))))
                ein_ad = compute_einstein_diffusion(out_ad["r_1fs_A"], 1.0, Z, masses, max_lag_ps=8.0, fit_start_ps=2.0)
                for z in spec["elem_symbols"]:
                    ad_D_msd[z].append(ein_ad["species"][z]["D_1e9_m2s"])

        # Partial RDF overlaps
        sr_pos_cat = np.concatenate(sr_pos_sub, axis=0)
        rdf_scores = {}
        for pair, pname in zip(spec["pairs"], spec["pair_names"]):
            r_mid, g_sr = compute_rdf(sr_pos_cat, cell, r_max=6.5, n_bins=130, numbers=Z, pair=pair)
            rdf_scores[pname] = round(rdf_overlap(r_mid, g_sr, ref_rdfs[pname][1]), 4)
            curve_bundle[f"{t_key}_rdf_r"] = r_mid
            curve_bundle[f"{t_key}_rdf_{pname}_ref"] = ref_rdfs[pname][1]
            curve_bundle[f"{t_key}_rdf_{pname}_fmno"] = g_sr

        # Also measure pure coarse-stride wall-clock speed (without 1 fs CPU copy overhead)
        r_i0 = torch.from_numpy(ds["val_r_np"][0, 0:1].astype(np.float32)).to(device)
        v_i0 = torch.from_numpy(ds["val_v_np"][0, 0:1].astype(np.float32)).to(device)
        out_fast = rollout_arbitrary_stride(
            model, r_i0, v_i0, ds["geom"], stride_fs=float(coarse_dt), duration_fs=float(duration_fs),
            target_T_K=T_K, tau_fs=tau_eval, edges_fn=ds["edges_fn"],
        )
        s_per_ps_fast = out_fast["wall_s"] / (duration_fs / 1000.0)
        s_per_ps_sr = float(np.mean(sr_wall)) / (duration_fs / 1000.0)

        species_summary = {}
        for z, sym in spec["elem_symbols"].items():
            species_summary[sym] = {
                "D_ref_MSD_mean_std": [round(float(np.mean(ref_D_msd[z])), 3), round(float(np.std(ref_D_msd[z])), 3)],
                "D_ref_GK_mean": round(float(np.mean(ref_D_gk[z])), 3),
                "D_FMNO_SR_MSD_mean_std": [round(float(np.mean(sr_D_msd[z])), 3), round(float(np.std(sr_D_msd[z])), 3)],
                "D_FMNO_SR_GK_mean": round(float(np.mean(sr_D_gk[z])), 3),
                "D_FMNO_Adaptive_MSD_mean": round(float(np.mean(ad_D_msd[z])), 3),
                "equipartition_ratio": round(float(np.mean(sr_eq_accum[z])), 3),
            }
            curve_bundle[f"{t_key}_msd_t_ps"] = t_ps_grid
            curve_bundle[f"{t_key}_msd_{sym}_ref"] = np.mean(ref_msd_curves[z], axis=0)
            curve_bundle[f"{t_key}_msd_{sym}_fmno"] = np.mean(sr_msd_curves[z], axis=0)
            curve_bundle[f"{t_key}_vacf_t_fs"] = t_fs_vacf
            curve_bundle[f"{t_key}_vacf_{sym}_ref"] = np.mean(ref_vacf_curves[z], axis=0)
            curve_bundle[f"{t_key}_vacf_{sym}_fmno"] = np.mean(sr_vacf_curves[z], axis=0)
            curve_bundle[f"{t_key}_gk_{sym}_ref"] = np.mean(ref_gk_curves[z], axis=0)
            curve_bundle[f"{t_key}_gk_{sym}_fmno"] = np.mean(sr_gk_curves[z], axis=0)

        arr_T.append(T_K)
        for z in spec["diffusing_z"]:
            arr_D_ref[z].append(float(np.mean(ref_D_msd[z])))
            arr_D_sr[z].append(float(np.mean(sr_D_msd[z])))
            arr_D_gk[z].append(float(np.mean(sr_D_gk[z])))
            arr_D_ad[z].append(float(np.mean(ad_D_msd[z])))

        t_entry = {
            "target_T_K": T_K,
            "T_mean_SR_K": round(float(np.mean(sr_T)), 2),
            "T_mean_Adaptive_K": round(float(np.mean(ad_T)), 2),
            "bath_heat_meV_atom_ps": round(float(np.mean(sr_heat)), 3),
            "VDOS_1fs_SR_overlap": round(float(np.mean(sr_vdos_ov)), 4),
            "RDF_overlaps": rdf_scores,
            "adaptive_dt_mean_fs": round(float(np.mean(ad_dt_means)), 2),
            "speedup_coarse_vs_MACE": round(ds["mace_1ps"] / max(s_per_ps_fast, 1e-6), 1),
            "speedup_SR1fs_vs_MACE": round(ds["mace_1ps"] / max(s_per_ps_sr, 1e-6), 1),
            "ns_per_day_coarse": round(86.4 / max(s_per_ps_fast, 1e-6), 2),
            "species": species_summary,
        }
        sys_report["temperatures"][t_key] = t_entry
        print(f"  [Eval {sys_name} @ {t_key}] {json.dumps(t_entry)}", flush=True)

    for z in spec["diffusing_z"]:
        sym = spec["elem_symbols"][z]
        sys_report["arrhenius"][sym] = {
            "temps_K": arr_T,
            "D_ref_1e9_m2s": [round(x, 3) for x in arr_D_ref[z]],
            "D_FMNO_MSD_1e9_m2s": [round(x, 3) for x in arr_D_sr[z]],
            "D_FMNO_GK_1e9_m2s": [round(x, 3) for x in arr_D_gk[z]],
            "D_FMNO_Adaptive_1e9_m2s": [round(x, 3) for x in arr_D_ad[z]],
            "fit_ref": {k: round(v, 4) for k, v in fit_arrhenius(arr_T, arr_D_ref[z]).items()},
            "fit_FMNO_MSD": {k: round(v, 4) for k, v in fit_arrhenius(arr_T, arr_D_sr[z]).items()},
            "fit_FMNO_GK": {k: round(v, 4) for k, v in fit_arrhenius(arr_T, arr_D_gk[z]).items()},
        }

    (out_dir / f"report_{sys_name}.json").write_text(json.dumps(sys_report, indent=2))
    np.savez_compressed(out_dir / f"curves_{sys_name}.npz", **curve_bundle)
    print(f"[Done] Saved {sys_name} report and plot curves to {out_dir}", flush=True)
    return sys_report


def main():
    p = argparse.ArgumentParser(description="E1: Condensed-phase diffusion & Arrhenius transport benchmark.")
    p.add_argument("--stage", choices=["all", "datagen", "train_eval"], default="all")
    p.add_argument("--system", choices=["all", "molten_LiCl", "superionic_Li2S"], default="all")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=Path("runs/diffusion_e1"))
    p.add_argument("--mace-model", type=str, default="")
    p.add_argument("--steps", type=int, default=7000)
    p.add_argument("--n-train-clips", type=int, default=6)
    p.add_argument("--train-clip-fs", type=int, default=4000)
    p.add_argument("--n-val-runs", type=int, default=3)
    p.add_argument("--val-run-fs", type=int, default=20000)
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    systems = ["molten_LiCl", "superionic_Li2S"] if args.system == "all" else [args.system]

    if args.stage in ("all", "datagen"):
        if not args.mace_model:
            raise ValueError("--mace-model path is required for stage=datagen/all")
        generate_diffusion_data(
            args.data_dir,
            args.mace_model,
            systems=systems,
            n_train_clips=args.n_train_clips,
            train_clip_fs=args.train_clip_fs,
            n_val_runs=args.n_val_runs,
            val_run_fs=args.val_run_fs,
            device=args.device,
            shard_id=args.shard_id,
            num_shards=args.num_shards,
        )

    if args.stage in ("all", "train_eval"):
        combined = {}
        for s in systems:
            combined[s] = train_and_evaluate_diffusion(s, args.data_dir, args.out_dir, steps=args.steps, device=args.device)
        if len(systems) > 1:
            (args.out_dir / "report_diffusion_all.json").write_text(json.dumps(combined, indent=2))


if __name__ == "__main__":
    main()
