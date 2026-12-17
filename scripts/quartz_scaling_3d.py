"""Experiment E2: Converged alpha-Quartz Benchmark & 3D O(N) Supercell Scaling (Paper 1).

1. Generates decorrelated 300 K NVE training trajectories (8 x 4 ps = 32 ps) + held-out
   20 ps reference trajectory for 144-atom orthorhombic alpha-SiO2 using MACE-MP-0.
2. Trains SpeciesEmbedding FMNO (7,000 steps) and evaluates 50 ps NVT-CSVR accuracy across
   10 fs, 15 fs (+ 1 fs analytic super-resolution), 20 fs, and force-free adaptive CFL.
3. Verifies exact numerical equivalence of O(N) 3D GPU Cell-List vs O(N^2) reference.
4. Benchmarks 3D O(N) supercell scaling across N = 144 -> 1,152 -> 4,608 -> 12,960 -> 21,600
   atoms (throughput in ns/day & peak VRAM in GB) head-to-head against MACE-MP-0 & TrajCast.
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from cell_list_3d import gpu_cell_list_3d, gpu_csvr_step_3d
from losses import mass_weighted_lag_loss, pushforward_3step_loss, semigroup_consistency_loss
from observables import compute_rdf, compute_vdos, rdf_overlap, species_equipartition, vdos_overlap
from operator_model import DEFAULT_CONFIG, FastPeriodicEdges, MassWeightedVelocityOperator, make_geometry
from rollout import rollout_adaptive_cfl, rollout_arbitrary_stride, rollout_super_resolution_1fs
from thermostat import ASE_FS_UNIT, KB_EV_PER_K, rescale_velocities, temperature_K

ACC_CONV = float(ASE_FS_UNIT ** 2)

# Orthorhombic 18-atom base cell repeats -> 144, 1,152, 4,608, 12,960, 21,600 atoms
QUARTZ_SUPERCELL_REPS = [
    (2, 2, 2),    # 144 atoms
    (4, 4, 4),    # 1,152 atoms
    (8, 4, 8),    # 4,608 atoms (exceeds TrajCast 4,300-atom benchmark)
    (12, 6, 10),  # 12,960 atoms
    (15, 8, 10),  # 21,600 atoms
]


def build_ortho_quartz_unit():
    """Load official Materials Project alpha-quartz (mp-7000) and convert to orthorhombic 18-atom cell."""
    from ase.build import make_supercell
    from pymatgen.core import Structure
    from pymatgen.io.ase import AseAtomsAdaptor
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    mp_json = _Path(__file__).resolve().parents[1] / "data" / "mp_structures" / "alpha_SiO2_mp-7000.json"
    doc = json.loads(mp_json.read_text())
    struct_conv = SpacegroupAnalyzer(Structure.from_dict(doc["structure"])).get_conventional_standard_structure()
    q_hex = AseAtomsAdaptor.get_atoms(struct_conv)
    q_ortho = make_supercell(q_hex, [[1, 0, 0], [1, 2, 0], [0, 0, 1]])
    q_ortho.set_pbc((True, True, True))
    return q_ortho


def generate_quartz_data(
    npz_path: Path,
    model_path: str,
    *,
    n_train_clips: int = 8,
    train_clip_fs: int = 4000,
    val_fs: int = 20000,
    device: str = "cuda",
):
    if npz_path.exists():
        print(f"[Quartz Data] {npz_path} exists, skipping generation.", flush=True)
        return

    from ase import units
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
    from ase.md.verlet import VelocityVerlet
    from ase.optimize import FIRE
    from mace.calculators import MACECalculator

    npz_path.parent.mkdir(parents=True, exist_ok=True)
    calc = MACECalculator(model_paths=model_path, device=device, default_dtype="float32")

    unit18 = build_ortho_quartz_unit()
    unit18.calc = calc
    FIRE(unit18, logfile=None).run(fmax=0.03, steps=40)

    atoms = unit18.repeat((2, 2, 2))
    atoms.set_pbc((True, True, True))
    atoms.calc = calc
    masses = atoms.get_masses()
    rng = np.random.default_rng(202602)

    T_K = 300.0
    MaxwellBoltzmannDistribution(atoms, temperature_K=T_K, rng=rng)
    Stationary(atoms)
    dyn = VelocityVerlet(atoms, timestep=1.0 * units.fs)

    print(f"[Quartz Data] Equilibrating 144-atom alpha-SiO2 at {T_K} K...", flush=True)
    for _ in range(2000):
        dyn.run(1)
        v_fs = atoms.get_velocities() * ASE_FS_UNIT
        v_fs, _ = rescale_velocities(v_fs, masses, temperature_K=T_K, dt_fs=1.0, tau_fs=40.0, rng=rng, periodic=True)
        atoms.set_velocities(v_fs / ASE_FS_UNIT)

    train_r, train_v, train_f, walls = [], [], [], []
    for c_idx in range(n_train_clips):
        atoms.wrap()
        r_c = np.zeros((train_clip_fs + 1, len(atoms), 3), dtype=np.float32)
        v_c = np.zeros((train_clip_fs + 1, len(atoms), 3), dtype=np.float32)
        f_c = np.zeros((train_clip_fs + 1, len(atoms), 3), dtype=np.float32)
        t0 = time.perf_counter()
        for s in range(train_clip_fs + 1):
            r_c[s] = atoms.get_positions()
            v_c[s] = atoms.get_velocities() * ASE_FS_UNIT
            f_c[s] = atoms.get_forces()
            if s < train_clip_fs:
                dyn.run(1)
        walls.append((time.perf_counter() - t0) / (train_clip_fs / 1000.0))
        train_r.append(r_c)
        train_v.append(v_c)
        train_f.append(f_c)
        for _ in range(400):
            dyn.run(1)
            v_fs = atoms.get_velocities() * ASE_FS_UNIT
            v_fs, _ = rescale_velocities(v_fs, masses, temperature_K=T_K, dt_fs=1.0, tau_fs=35.0, rng=rng, periodic=True)
            atoms.set_velocities(v_fs / ASE_FS_UNIT)
        print(f"  [Quartz Data] Train clip {c_idx+1}/{n_train_clips} done ({walls[-1]:.2f} s/ps)", flush=True)

    atoms.wrap()
    val_r = np.zeros((val_fs + 1, len(atoms), 3), dtype=np.float32)
    val_v = np.zeros((val_fs + 1, len(atoms), 3), dtype=np.float32)
    t0 = time.perf_counter()
    for s in range(val_fs + 1):
        val_r[s] = atoms.get_positions()
        val_v[s] = atoms.get_velocities() * ASE_FS_UNIT
        if s < val_fs:
            dyn.run(1)
            v_fs = atoms.get_velocities() * ASE_FS_UNIT
            v_fs, _ = rescale_velocities(v_fs, masses, temperature_K=T_K, dt_fs=1.0, tau_fs=100.0, rng=rng, periodic=True)
            atoms.set_velocities(v_fs / ASE_FS_UNIT)
    walls.append((time.perf_counter() - t0) / (val_fs / 1000.0))

    np.savez(
        npz_path,
        unit18_Z=unit18.get_atomic_numbers().astype(np.int64),
        unit18_r_A=unit18.get_positions().astype(np.float32),
        unit18_cell_A=np.array(unit18.cell.array, dtype=np.float64),
        Z=atoms.get_atomic_numbers().astype(np.int64),
        masses_amu=masses.astype(np.float64),
        cell_A=np.array(atoms.cell.array, dtype=np.float64),
        pbc=np.array([True, True, True], dtype=bool),
        target_T_K=np.array(T_K, dtype=np.float64),
        train_r_A=np.stack(train_r, axis=0),
        train_v_A_fs=np.stack(train_v, axis=0),
        train_f_eV_A=np.stack(train_f, axis=0),
        val_r_A=val_r,
        val_v_A_fs=val_v,
        mace_1ps_wall_s=np.array(float(np.mean(walls)), dtype=np.float64),
    )
    print(f"[Quartz Data] Saved {npz_path} (MACE {np.mean(walls):.2f} s/ps).", flush=True)


def verify_3d_cell_list_exactness(unit18_z, unit18_r, unit18_cell, masses_18, device: str = "cuda") -> dict:
    """Verify exact edge count & distance match between gpu_cell_list_3d and FastPeriodicEdges on 1,152 atoms."""
    from ase import Atoms

    u = Atoms(numbers=unit18_z, positions=unit18_r, cell=unit18_cell, pbc=True)
    sc = u.repeat((4, 4, 4))  # 1,152 atoms, L = [19.66, 34.06, 21.62] A -> nx=4, ny=7, nz=4 (>= 3!)
    geom = make_geometry(sc.get_atomic_numbers(), sc.get_masses(), sc.cell.array, (True, True, True), device=device, cutoff=4.5)
    pos = torch.from_numpy(sc.get_positions().astype(np.float32)).to(device)[None]

    i1, j1, s1 = FastPeriodicEdges(geom, max_candidates=10_000_000)(pos)
    i2, j2, s2 = gpu_cell_list_3d(pos, geom)
    assert len(i1) == len(i2), f"3D Cell-List edge mismatch: {len(i1)} vs {len(i2)}"

    p0 = pos[0]
    d1 = torch.linalg.vector_norm(p0[j1] - p0[i1] + s1.to(dtype=p0.dtype) @ geom.cell, dim=-1).sort().values
    d2 = torch.linalg.vector_norm(p0[j2] - p0[i2] + s2.to(dtype=p0.dtype) @ geom.cell, dim=-1).sort().values
    max_diff = float((d1 - d2).abs().max().item())
    assert max_diff < 1e-4, f"Distance mismatch: {max_diff}"
    print(f"[Check] 3D GPU Cell-List EXACT match vs O(N^2): N={len(sc)}, edges={len(i2)}, max_diff={max_diff:.2e} A", flush=True)
    return {"N_verified": int(len(sc)), "n_edges": int(len(i2)), "max_diff_A": max_diff}


@torch.no_grad()
def benchmark_fmno_supercell_3d(
    model: MassWeightedVelocityOperator,
    atoms,
    *,
    target_T_K: float = 300.0,
    duration_ps: float = 5.0,
    stride_fs: float | None = 10.0,
    eta: float = 0.42,
    device: str = "cuda",
) -> dict:
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

    rng = np.random.default_rng(2026 + len(atoms))
    sc = atoms.copy()
    MaxwellBoltzmannDistribution(sc, temperature_K=target_T_K, rng=rng)
    Stationary(sc)

    geom = make_geometry(sc.get_atomic_numbers(), sc.get_masses(), sc.cell.array, (True, True, True), device=device, cutoff=4.5)
    r_cur = torch.from_numpy(sc.get_positions().astype(np.float32)).to(device)[None]
    v_cur = torch.from_numpy((sc.get_velocities() * ASE_FS_UNIT).astype(np.float32)).to(device)[None]
    sm = geom.sqrt_mass[None, :, None]
    v_th_mw = math.sqrt(KB_EV_PER_K * target_T_K) * ASE_FS_UNIT

    # Warmup 2 steps
    for _ in range(2):
        e_w = gpu_cell_list_3d(r_cur, geom)
        st_w = model.encode(r_cur, v_cur, geom, edges=e_w)
        _, _ = model.decode(v_cur, st_w, torch.tensor([10.0], device=device), geom)

    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    duration_fs = duration_ps * 1000.0
    t_cur = 0.0
    dt_hist, T_hist = [], []
    total_heat = 0.0
    exploded = False

    while t_cur < duration_fs - 1e-6:
        edges = gpu_cell_list_3d(r_cur, geom)
        state = model.encode(r_cur, v_cur, geom, edges=edges)
        if stride_fs is not None:
            dt = float(stride_fs)
        else:
            a0 = model.initial_acceleration(state, geom)
            a_rms = float((a0 * sm).square().mean().sqrt().item())
            dt = float(np.clip(eta * (v_th_mw / max(a_rms, 1e-8)), 3.0, 15.0))
        if t_cur + dt > duration_fs:
            dt = duration_fs - t_cur
        dt_hist.append(dt)

        dr, vp = model.decode(v_cur, state, torch.tensor([dt], dtype=r_cur.dtype, device=device), geom)
        r_cur = r_cur + dr[:, 0]
        v_cur, heat_eV, T_now = gpu_csvr_step_3d(vp[:, 0], geom, temperature_K=target_T_K, dt_fs=dt, tau_fs=100.0)
        if not math.isfinite(T_now) or T_now > 5000.0:
            exploded = True
            break
        total_heat += heat_eV
        T_hist.append(T_now)
        t_cur += dt

    if device.startswith("cuda"):
        torch.cuda.synchronize()
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    else:
        peak_gb = 0.0
    wall_s = time.perf_counter() - t0
    comp_ps = t_cur / 1000.0
    s_per_ps = wall_s / max(comp_ps, 1e-6)
    L = sc.cell.lengths()

    return {
        "N_atoms": int(len(sc)),
        "box_nm": [round(float(x) / 10.0, 2) for x in L],
        "mode": f"fixed_{stride_fs:g}fs" if stride_fs is not None else "adaptive_cfl",
        "dt_mean_fs": round(float(np.mean(dt_hist)), 2),
        "completed_ps": round(comp_ps, 2),
        "exploded": exploded,
        "s_per_ps": round(s_per_ps, 4),
        "ns_per_day": round(86.4 / max(s_per_ps, 1e-8), 2),
        "peak_vram_GB": round(peak_gb, 3),
        "T_mean_K": round(float(np.mean(T_hist)), 2),
        "heat_meV_atom_ps": round(total_heat / len(sc) * 1000.0 / max(comp_ps, 1e-6), 3),
    }


def benchmark_mace_supercells_3d(unit18, model_path: str, device: str = "cuda") -> dict:
    from mace.calculators import MACECalculator

    calc = MACECalculator(model_paths=model_path, device=device, default_dtype="float32")
    out = {}
    for reps in QUARTZ_SUPERCELL_REPS:
        sc = unit18.repeat(reps)
        sc.set_pbc((True, True, True))
        N = len(sc)
        sc.calc = calc
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        try:
            _ = sc.get_forces()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(5):
                sc.rattle(0.001)
                _ = sc.get_forces()
            torch.cuda.synchronize()
            dt_call = (time.perf_counter() - t0) / 5.0
            s_per_ps = dt_call * 1000.0
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            out[str(N)] = {
                "N_atoms": N,
                "s_per_ps": round(s_per_ps, 2),
                "ns_per_day": round(86.4 / s_per_ps, 3),
                "peak_vram_GB": round(peak_gb, 3),
                "oom": False,
            }
            print(f"  [MACE-MP-0 3D SiO2] N={N:6d} | {s_per_ps:7.1f} s/ps ({86.4/s_per_ps:.3f} ns/d) | VRAM={peak_gb:.2f} GB", flush=True)
        except RuntimeError as exc:
            out[str(N)] = {"N_atoms": N, "oom": True, "error": str(exc)[:120]}
            print(f"  [MACE-MP-0 3D SiO2] N={N:6d} | OOM: {str(exc)[:80]}", flush=True)
            torch.cuda.empty_cache()
            break
    return out


def train_and_benchmark_quartz(
    npz_path: Path,
    out_dir: Path,
    *,
    mace_model: str = "",
    steps: int = 7000,
    batch: int = 16,
    lags: list[int] = [2, 5, 10, 15, 20, 25],
    device: str = "cuda",
) -> dict:
    from ase import Atoms

    out_dir.mkdir(parents=True, exist_ok=True)
    with np.load(npz_path, allow_pickle=False) as d:
        unit18 = Atoms(numbers=d["unit18_Z"], positions=d["unit18_r_A"], cell=d["unit18_cell_A"], pbc=True)
        Z = d["Z"].astype(np.int64)
        masses = d["masses_amu"].astype(np.float64)
        cell = d["cell_A"].astype(np.float64)
        T_K = float(d["target_T_K"].item())
        train_r = torch.from_numpy(d["train_r_A"].astype(np.float32)).to(device)
        train_v = torch.from_numpy(d["train_v_A_fs"].astype(np.float32)).to(device)
        f_np = d["train_f_eV_A"].astype(np.float64)
        acc = (f_np / masses[None, None, :, None]) * ACC_CONV
        acc -= (acc * (masses[None, None, :, None] / masses.sum())).sum(axis=2, keepdims=True)
        train_a0 = torch.from_numpy(acc.astype(np.float32)).to(device)
        val_r_np = d["val_r_A"].astype(np.float64)
        val_v_np = d["val_v_A_fs"].astype(np.float64)
        mace_1ps = float(d["mace_1ps_wall_s"].item())

    geom = make_geometry(Z, masses, cell, (True, True, True), device=device, cutoff=4.5)
    edges_fn = FastPeriodicEdges(geom)
    sm = geom.sqrt_mass[None, None, :, None]
    v_com = (train_v * geom.mass_fraction[None, None, :, None]).sum(dim=2, keepdim=True)
    mv_rms = float(((train_v - v_com) * sm).square().mean().sqrt().item())
    ma0_rms = float((train_a0 * sm).square().mean().sqrt().item())
    mr_s = torch.tensor([float(((train_r[:, l:] - train_r[:, :-l]) * sm).square().mean().sqrt().item()) for l in lags], dtype=torch.float32, device=device)
    mdv_s = torch.tensor([float(((train_v[:, l:] - train_v[:, :-l]) * sm).square().mean().sqrt().item()) for l in lags], dtype=torch.float32, device=device)
    times = torch.tensor([float(l) for l in lags], dtype=torch.float32, device=device)

    cfg = {**DEFAULT_CONFIG, "horizon_fs": 40.0, "frame_dt_fs": 4.0}
    model = MassWeightedVelocityOperator(mv_rms=mv_rms, avg_neighbors=26.0, config=cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-5)

    rng = np.random.default_rng(42)
    n_clips, clip_len, _, _ = train_r.shape
    max_lag = max(lags)
    t_tr0 = time.perf_counter()
    print(f"\n=== Training Converged FMNO on 144-Atom alpha-SiO2 (steps={steps}, lags={lags}) ===", flush=True)
    for step in range(1, steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        c_ids = rng.integers(0, n_clips, size=batch)
        s_ids = rng.integers(0, clip_len - max(max_lag, 35) - 1, size=batch)
        r0 = train_r[c_ids, s_ids]
        v0 = train_v[c_ids, s_ids]
        a0_t = train_a0[c_ids, s_ids]
        t_dr = torch.stack([train_r[c_ids, s_ids + l] - r0 for l in lags], dim=1)
        t_v = torch.stack([train_v[c_ids, s_ids + l] for l in lags], dim=1)

        p_dr, p_v, p_a0 = model(r0, v0, times, geom, edges=edges_fn(r0), return_acc0=True)
        loss, parts = mass_weighted_lag_loss(
            p_dr, p_v, t_dr, t_v, geom,
            mr_scale=mr_s, mdv_scale=mdv_s,
            pred_acc0=p_a0, target_acc0=a0_t, ma0_scale=ma0_rms,
            w_r=0.45, w_v=0.45, w_ke=0.18, w_acc0=0.20, species_ke=True,
        )
        if step % 4 == 0:
            loss = loss + 0.05 * semigroup_consistency_loss(model, r0[:4], v0[:4], 5.0, 10.0, geom, mv_rms=mv_rms, edges_fn=edges_fn)
        if step >= int(0.35 * steps) and step % 2 == 0:
            c0 = int(c_ids[0])
            dt_pf = 8 if (step % 4 == 0) else 10
            loss = loss + 0.35 * pushforward_3step_loss(model, train_r[c0], train_v[c0], s_ids[:6], dt_pf, geom, mv_rms=mv_rms, edges_fn=edges_fn)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step == 1 or step % 500 == 0 or step == steps:
            print(f"  [Quartz] step={step:4d}/{steps} | r={parts['loss_r']:.4f} v={parts['loss_v']:.4f} ke={parts['loss_ke']:.4f} | {time.perf_counter()-t_tr0:.1f}s", flush=True)

    train_wall_s = time.perf_counter() - t_tr0
    torch.save({"model_state_dict": model.state_dict(), "mv_rms": mv_rms, "avg_neighbors": 26.0, "config": cfg}, out_dir / "ckpt_alpha_SiO2.pt")

    # 1. Accuracy evaluation (50 ps at 10 fs, 15 fs, 20 fs + 20 ps 1 fs super-res & adaptive)
    r_init = torch.from_numpy(val_r_np[0:1].astype(np.float32)).to(device)
    v_init = torch.from_numpy(val_v_np[0:1].astype(np.float32)).to(device)
    vd_ref_1fs = compute_vdos(val_v_np, 1.0, Z)
    rm_sio, g_sio_ref = compute_rdf(val_r_np[::25], cell, r_max=5.0, n_bins=100, numbers=Z, pair=(14, 8))
    _, g_oo_ref = compute_rdf(val_r_np[::25], cell, r_max=5.0, n_bins=100, numbers=Z, pair=(8, 8))

    accuracy = {}
    g_sio_10, g_oo_10 = None, None
    for st in (8.0, 10.0, 15.0, 20.0):
        out_st = rollout_arbitrary_stride(model, r_init, v_init, geom, stride_fs=st, duration_fs=50000.0, target_T_K=T_K, edges_fn=edges_fn)
        sub_r = out_st["r_A"][::max(1, len(out_st["r_A"]) // 400)]
        _, g_sio_p = compute_rdf(sub_r, cell, r_max=5.0, n_bins=100, numbers=Z, pair=(14, 8))
        _, g_oo_p = compute_rdf(sub_r, cell, r_max=5.0, n_bins=100, numbers=Z, pair=(8, 8))
        if abs(st - 10.0) < 1e-6:
            g_sio_10, g_oo_10 = g_sio_p, g_oo_p
        step_int = int(round(st))
        ref_coarse = val_v_np[::step_int]
        n_c = min(len(out_st["v_A_fs"]), len(ref_coarse))
        vd_p = compute_vdos(out_st["v_A_fs"][:n_c], st, Z)
        vd_r = compute_vdos(ref_coarse[:n_c], st, Z)
        eq = species_equipartition(out_st["v_A_fs"], Z, masses)["species"]
        s_per_ps = out_st["wall_s"] / 50.0
        accuracy[f"stride_{st:g}fs_50ps"] = {
            "T_mean_K": round(float(np.mean(temperature_K(out_st["v_A_fs"], masses))), 2),
            "bath_heat_meV_atom_ps": round(out_st["bath_heat_meV_atom"] / 50.0, 3),
            "VDOS_overlap": round(vdos_overlap(vd_p["total"], vd_r["total"], vd_p["freqs_cm1"]), 4),
            "RDF_SiO_overlap": round(rdf_overlap(rm_sio, g_sio_p, g_sio_ref), 4),
            "RDF_OO_overlap": round(rdf_overlap(rm_sio, g_oo_p, g_oo_ref), 4),
            "equipartition": {"Si": round(eq[14]["equipartition_ratio"], 3), "O": round(eq[8]["equipartition_ratio"], 3)},
            "ns_per_day": round(86.4 / s_per_ps, 2),
            "speedup_vs_MACE": round(mace_1ps / s_per_ps, 1),
        }

    out_sr = rollout_super_resolution_1fs(model, r_init, v_init, geom, coarse_stride_fs=10, duration_fs=20000, target_T_K=T_K, edges_fn=edges_fn)
    vd_sr = compute_vdos(out_sr["v_1fs_A_fs"], 1.0, Z)
    accuracy["superres_10to1fs_20ps"] = {
        "VDOS_1fs_total_overlap": round(vdos_overlap(vd_sr["total"], vd_ref_1fs["total"], vd_sr["freqs_cm1"], max_freq_cm1=1500.0), 4),
        "VDOS_1fs_Si_overlap": round(vdos_overlap(vd_sr["species"][14], vd_ref_1fs["species"][14], vd_sr["freqs_cm1"], max_freq_cm1=1500.0), 4),
        "VDOS_1fs_O_overlap": round(vdos_overlap(vd_sr["species"][8], vd_ref_1fs["species"][8], vd_sr["freqs_cm1"], max_freq_cm1=1500.0), 4),
    }

    # 2. Verify 3D Cell-List exactness + 144 -> 21,600-atom scaling
    exact_chk = verify_3d_cell_list_exactness(unit18.get_atomic_numbers(), unit18.get_positions(), unit18.cell.array, unit18.get_masses(), device=device)

    print("\n=== 3D O(N) GPU Cell-List Scaling on alpha-SiO2 (144 -> 21,600 atoms) ===", flush=True)
    fmno_scaling_10fs = []
    fmno_scaling_15fs = []
    for reps in QUARTZ_SUPERCELL_REPS:
        sc = unit18.repeat(reps)
        sc.set_pbc((True, True, True))
        dur = 5.0 if len(sc) <= 5000 else 2.0
        r10 = benchmark_fmno_supercell_3d(model, sc, target_T_K=300.0, duration_ps=dur, stride_fs=10.0, device=device)
        r15 = benchmark_fmno_supercell_3d(model, sc, target_T_K=300.0, duration_ps=dur, stride_fs=15.0, device=device)
        fmno_scaling_10fs.append(r10)
        fmno_scaling_15fs.append(r15)
        print(
            f"  [FMNO 3D SiO2] N={r10['N_atoms']:6d} | 10fs: {r10['ns_per_day']:6.1f} ns/d ({r10['peak_vram_GB']:.2f} GB, T={r10['T_mean_K']:.1f}K) "
            f"| 15fs: {r15['ns_per_day']:6.1f} ns/d",
            flush=True,
        )

    mace_scaling = {}
    prev_report = out_dir / "report_quartz_scaling_3d.json"
    if prev_report.exists():
        try:
            old_data = json.loads(prev_report.read_text())
            if old_data.get("mace_3d_scaling"):
                mace_scaling = old_data["mace_3d_scaling"]
                print("[Quartz] Reusing cached MACE-MP-0 3D scaling table.", flush=True)
        except Exception:
            pass
    if not mace_scaling and mace_model:
        print("\n=== MACE-MP-0 3D alpha-SiO2 Scaling Comparison ===", flush=True)
        mace_scaling = benchmark_mace_supercells_3d(unit18, mace_model, device=device)

    report = {
        "train_wall_min": round(train_wall_s / 60.0, 2),
        "trajcast_reference_note": "TrajCast paper: V100 single-stride fp64 training ~10 days; 4,300-atom SiO2 >15 ns/day",
        "cell_list_3d_exactness": exact_chk,
        "accuracy_144_atoms": accuracy,
        "fmno_3d_scaling_10fs": fmno_scaling_10fs,
        "fmno_3d_scaling_15fs": fmno_scaling_15fs,
        "mace_3d_scaling": mace_scaling,
    }
    (out_dir / "report_quartz_scaling_3d.json").write_text(json.dumps(report, indent=2))
    np.savez_compressed(
        out_dir / "curves_quartz_3d.npz",
        rdf_r=rm_sio,
        rdf_SiO_ref=g_sio_ref,
        rdf_OO_ref=g_oo_ref,
        rdf_SiO_fmno=g_sio_10,
        rdf_OO_fmno=g_oo_10,
        vdos_freqs_cm1=vd_sr["freqs_cm1"],
        vdos_ref=vd_ref_1fs["total"],
        vdos_fmno_sr=vd_sr["total"],
    )
    print(f"[Done] Saved alpha-SiO2 accuracy & 21,600-atom scaling report to {out_dir}", flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description="E2: Converged alpha-SiO2 & 21,600-atom 3D scaling benchmark.")
    p.add_argument("--stage", choices=["all", "datagen", "train_eval"], default="all")
    p.add_argument("--data-npz", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=Path("runs/quartz_e2"))
    p.add_argument("--mace-model", type=str, default="")
    p.add_argument("--steps", type=int, default=7000)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    if args.stage in ("all", "datagen"):
        if not args.mace_model:
            raise ValueError("--mace-model is required for stage=datagen/all")
        generate_quartz_data(args.data_npz, args.mace_model, device=args.device)

    if args.stage in ("all", "train_eval"):
        train_and_benchmark_quartz(args.data_npz, args.out_dir, mace_model=args.mace_model, steps=args.steps, device=args.device)


if __name__ == "__main__":
    main()
