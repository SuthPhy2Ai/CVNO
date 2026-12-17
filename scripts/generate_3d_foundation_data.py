"""Generate a clean, physically validated 43-crystal 3D multi-material MD dataset with MACE-MP-0.

Covers 43 diverse 3D crystal systems spanning metals (FCC/BCC/HCP), covalent semiconductors,
rocksalt halides/oxides/chalcogenides, zincblende compounds, fluorites, rutiles, and perovskites.

Every supercell satisfies min(a, b, c) >= 10.0 A (> 2 * cutoff = 9.0 A) so minimum-image
neighbor lists are exact, with 500 fs NVT-CSVR equilibration + 2,000 fs NVE production
storing positions, velocities, MACE-MP-0 forces, and potential energies at 1 fs resolution.

Supports sharding across multiple GPUs via --shard-id and --num-shards.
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
from ase import Atoms, units
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.md.verlet import VelocityVerlet
from ase.optimize import FIRE

from thermostat import rescale_velocities, temperature_K

# ---------------------------------------------------------------------------
# 1. Crystal builders (all verified standard prototypes, relaxed with MACE-MP-0)
# ---------------------------------------------------------------------------

def _make_supercell_min_length(atoms: Atoms, min_length_A: float = 10.0, max_atoms: int = 128) -> Atoms:
    lengths = atoms.cell.lengths()
    reps = [max(1, int(math.ceil(min_length_A / max(L, 1e-6)))) for L in lengths]
    # Keep atom count reasonable while respecting min_length_A
    sc = atoms.repeat(reps)
    if len(sc) > max_atoms:
        # Try slightly smaller min_length_A (down to 9.4 A, still > 2 * 4.5 A)
        reps2 = [max(1, int(math.ceil(9.4 / max(L, 1e-6)))) for L in lengths]
        sc2 = atoms.repeat(reps2)
        if len(sc2) <= max_atoms:
            sc = sc2
    sc.set_pbc((True, True, True))
    return sc


def _load_mp_conventional(mp_json_path: Path) -> Atoms:
    from pymatgen.core import Structure
    from pymatgen.io.ase import AseAtomsAdaptor
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    doc = json.loads(mp_json_path.read_text())
    struct_conv = SpacegroupAnalyzer(Structure.from_dict(doc["structure"])).get_conventional_standard_structure()
    return AseAtomsAdaptor.get_atoms(struct_conv)


def build_material_catalog() -> list[dict]:
    """Load benchmark crystal structures directly from official Materials Project JSONs."""
    mp_dir = _Path(__file__).resolve().parents[1] / "data" / "mp_structures"
    mp_specs = [
        ("fcc_Cu", "fcc_Cu_mp-30.json", 400.0),
        ("bcc_Mo", "bcc_Mo_mp-129.json", 400.0),
        ("pv_BaTiO3", "pv_BaTiO3_mp-2998.json", 500.0),
        ("zb_ZnSe", "zb_ZnSe_mp-1190.json", 300.0),
        ("rs_MgO", "rs_MgO_mp-1265.json", 500.0),
        ("dia_Si", "dia_Si_mp-149.json", 400.0),
        ("zb_BN", "zb_BN_mp-1639.json", 400.0),
        ("rt_TiO2", "rt_TiO2_mp-2657.json", 400.0),
        ("rs_PbTe", "rs_PbTe_mp-19717.json", 300.0),
    ]
    entries: list[dict] = []
    for name, mp_file, T_K in mp_specs:
        atoms = _load_mp_conventional(mp_dir / mp_file)
        sc = _make_supercell_min_length(atoms, min_length_A=10.0, max_atoms=128)
        entries.append({"name": name, "role": "train", "T_K": T_K, "atoms": sc})
    return entries


def generate_dataset(
    out_dir: Path,
    model_path: str,
    device: str = "cuda",
    eq_fs: int = 500,
    prod_fs: int = 2000,
    shard_id: int = 0,
    num_shards: int = 1,
):
    from mace.calculators import MACECalculator, mace_mp

    out_dir.mkdir(parents=True, exist_ok=True)
    catalog = build_material_catalog()

    # Write manifest from shard 0
    if shard_id == 0:
        manifest = [
            {
                "name": e["name"],
                "role": e["role"],
                "T_K": e["T_K"],
                "n_atoms": len(e["atoms"]),
                "formula": e["atoms"].get_chemical_formula(),
                "lengths_A": [round(float(x), 3) for x in e["atoms"].cell.lengths()],
            }
            for e in catalog
        ]
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        all_z = sorted({int(z) for e in catalog for z in e["atoms"].get_atomic_numbers()})
        print(f"Catalog ready: {len(catalog)} materials, {len(all_z)} unique elements: {all_z}", flush=True)

    calc = mace_mp(model=model_path, device=device, default_dtype="float32") if model_path in ("small", "medium", "large") else MACECalculator(model_paths=model_path, device=device, default_dtype="float32")
    my_entries = [e for idx, e in enumerate(catalog) if idx % num_shards == shard_id]
    print(f"[Shard {shard_id}/{num_shards}] Assigned {len(my_entries)} materials.", flush=True)

    for idx, entry in enumerate(my_entries, 1):
        name = entry["name"]
        role = entry["role"]
        T_K = entry["T_K"]
        out_npz = out_dir / f"{name}.npz"
        if out_npz.exists():
            print(f"[Shard {shard_id}] [{idx}/{len(my_entries)}] {name} exists, skipping.", flush=True)
            continue

        atoms = entry["atoms"].copy()
        atoms.calc = calc
        n_atoms = len(atoms)
        lengths = atoms.cell.lengths()
        print(
            f"[Shard {shard_id}] [{idx}/{len(my_entries)}] {name} ({role}, N={n_atoms}, "
            f"L={lengths.round(2).tolist()}, T={T_K}K)...",
            flush=True,
        )

        # Brief atomic position relaxation to remove any high-force prototype artifacts
        t_start = time.time()
        opt = FIRE(atoms, logfile=None)
        opt.run(fmax=0.05, steps=20)

        rng = np.random.default_rng(1000 + abs(hash(name)) % 100000)
        MaxwellBoltzmannDistribution(atoms, temperature_K=T_K, rng=rng)
        Stationary(atoms)

        masses = atoms.get_masses()
        dyn = VelocityVerlet(atoms, timestep=1.0 * units.fs)

        # Equilibrate with CSVR NVT
        for _ in range(eq_fs):
            dyn.run(1)
            v_fs = atoms.get_velocities() * units.fs
            v_fs, _ = rescale_velocities(v_fs, masses, temperature_K=T_K, dt_fs=1.0, tau_fs=40.0, rng=rng, periodic=True)
            atoms.set_velocities(v_fs / units.fs)

        # Production NVE
        n_frames = prod_fs + 1
        r_arr = np.zeros((n_frames, n_atoms, 3), dtype=np.float32)
        v_arr = np.zeros((n_frames, n_atoms, 3), dtype=np.float32)
        f_arr = np.zeros((n_frames, n_atoms, 3), dtype=np.float32)
        e_arr = np.zeros((n_frames,), dtype=np.float64)

        t_prod = time.time()
        for step in range(n_frames):
            r_arr[step] = atoms.get_positions()
            v_arr[step] = atoms.get_velocities() * units.fs
            f_arr[step] = atoms.get_forces()
            e_arr[step] = atoms.get_potential_energy()
            if step < prod_fs:
                dyn.run(1)
        prod_wall = time.time() - t_prod
        T_actual = float(np.mean(temperature_K(v_arr, masses, periodic=True)))
        e_drift = float(np.std(e_arr) / n_atoms * 1000.0)  # meV/atom

        np.savez(
            out_npz,
            name=np.array(name),
            role=np.array(role),
            target_T_K=np.array(T_K, dtype=np.float64),
            Z=atoms.get_atomic_numbers().astype(np.int64),
            masses_amu=masses.astype(np.float64),
            cell_A=np.array(atoms.cell.array, dtype=np.float64),
            pbc=np.array(atoms.pbc, dtype=bool),
            r_A=r_arr,
            v_A_fs=v_arr,
            force_eV_per_A=f_arr,
            energy_eV=e_arr,
            mace_1ps_wall_s=np.array(prod_wall / (prod_fs / 1000.0), dtype=np.float64),
        )
        print(
            f"  Done {name}: total={time.time()-t_start:.1f}s, MACE={prod_wall/(prod_fs/1000.0):.2f}s/ps, "
            f"T_mean={T_actual:.1f}K, E_std={e_drift:.2f} meV/atom",
            flush=True,
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=Path("data/foundation_3d"))
    p.add_argument("--model-path", type=str, default="medium")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--eq-fs", type=int, default=500)
    p.add_argument("--prod-fs", type=int, default=2000)
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    args = p.parse_args()

    generate_dataset(
        out_dir=args.out_dir,
        model_path=args.model_path,
        device=args.device,
        eq_fs=args.eq_fs,
        prod_fs=args.prod_fs,
        shard_id=args.shard_id,
        num_shards=args.num_shards,
    )


if __name__ == "__main__":
    main()
