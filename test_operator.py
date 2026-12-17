"""Self-contained physics verification suite for CVNO (Paper 1 Release).

Verifies:
  - Test A: Exact initial-value continuity (dr(0) == 0, v(0) == v0)
  - Test B: Exact center-of-mass linear momentum conservation across arbitrary query times
  - Test C: Exact analytic kinematics dr/dt == v(t) via closed-form erf integration
  - Test D: Exact analytic initial acceleration dv/dt|_{t=0} == initial_acceleration(state)
  - Test E: Species-aware composite lag loss & semigroup consistency backward pass
  - Test F: Arbitrary-stride, 1 fs super-resolution, adaptive CFL & Einstein/Green-Kubo/Arrhenius
  - Test G: Exact equivalence of O(N) 3D GPU Cell-List vs O(N^2) periodic neighbor list
"""
from __future__ import annotations

import numpy as np
import torch

from cell_list_3d import gpu_cell_list_3d, gpu_csvr_step_3d
from losses import mass_weighted_lag_loss, semigroup_consistency_loss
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
from operator_model import FastPeriodicEdges, MassWeightedVelocityOperator, StiffCovalentCVNO, make_geometry
from rollout import rollout_adaptive_cfl, rollout_arbitrary_stride, rollout_super_resolution_1fs
from thermostat import KB_EV_PER_K, rescale_velocities, temperature_K


def run_tests():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    # Multi-element perovskite BaTiO3 unit cell (Ba=137.3, Ti=47.9, O=16.0 amu)
    z = np.array([56, 22, 8, 8, 8, 56, 22, 8, 8, 8])
    masses = np.array([137.327, 47.867, 15.999, 15.999, 15.999, 137.327, 47.867, 15.999, 15.999, 15.999])
    cell = np.diag([8.0, 8.0, 8.0])
    geom = make_geometry(z, masses, cell, pbc=(True, True, True), device="cpu", cutoff=4.5)
    edges_fn = FastPeriodicEdges(geom)

    model = MassWeightedVelocityOperator(
        mv_rms=0.04,
        avg_neighbors=12.0,
        config={"width": 64, "vector_channels": 8, "time_basis": 16, "spatial_layers": 2},
    )
    with torch.no_grad():
        model.coefficients.weight.normal_(0.0, 0.05)
        model.response.weight.normal_(0.0, 0.05)

    r0 = torch.rand(2, len(z), 3) * 8.0
    v0 = torch.randn(2, len(z), 3) * 0.01 / geom.sqrt_mass[None, :, None]

    # Test A: Exact t=0 continuity
    dr0, v_t0 = model(r0, v0, torch.tensor([0.0]), geom)
    assert torch.allclose(dr0[:, 0], torch.zeros_like(r0), atol=1e-6), "dr(0) != 0"
    assert torch.allclose(v_t0[:, 0], v0, atol=1e-6), "v(0) != v0"
    print("[PASS] Test A: Exact t=0 continuity (dr(0)=0, v(0)=v0)")

    # Test B: Exact COM linear momentum conservation across arbitrary non-integer times
    times = torch.tensor([3.5, 7.5, 12.5, 20.0])
    dr, vp = model(r0, v0, times, geom, edges=edges_fn(r0))
    p0 = (v0 * geom.masses[None, :, None]).sum(dim=1, keepdim=True)
    p_pred = (vp * geom.masses[None, None, :, None]).sum(dim=2)
    max_dp = float((p_pred - p0).abs().max().detach().item())
    assert max_dp < 1e-5, f"COM momentum drift: {max_dp}"
    print(f"[PASS] Test B: Exact COM momentum conservation at arbitrary dt (max |dP| = {max_dp:.2e})")

    # Test C: Exact analytic kinematics dr/dt == v(t)
    t_mid, eps = 11.3, 1e-2
    dr_pm, v_pm = model(r0, v0, torch.tensor([t_mid - eps, t_mid, t_mid + eps]), geom)
    v_fd = (dr_pm[:, 2] - dr_pm[:, 0]) / (2.0 * eps)
    kin_err = float((v_fd - v_pm[:, 1]).abs().max().detach().item())
    assert kin_err < 1e-4, f"Kinematics mismatch: {kin_err}"
    print(f"[PASS] Test C: Exact analytic kinematics dr/dt == v(t) (max err = {kin_err:.2e})")

    # Test D: Exact analytic initial acceleration dv/dt|_{t=0} == a0
    dt_tiny = 1e-3
    _, v_dt, a0_analytic = model(r0, v0, torch.tensor([0.0, dt_tiny]), geom, return_acc0=True)
    a0_fd = (v_dt[:, 1] - v_dt[:, 0]) / dt_tiny
    acc_err = float((a0_fd - a0_analytic).abs().max().detach().item())
    assert acc_err < 2e-4, f"Initial acceleration mismatch: {acc_err}"
    print(f"[PASS] Test D: Exact analytic t=0 curvature a0 == dv/dt|_0 (max err = {acc_err:.2e})")

    # Test E: Species-aware composite lag loss + semigroup consistency backward pass
    loss_lag, _ = mass_weighted_lag_loss(
        dr, vp, torch.zeros_like(dr), v0[:, None].expand_as(vp), geom,
        mr_scale=torch.ones(4), mdv_scale=torch.ones(4),
        pred_acc0=a0_analytic, target_acc0=torch.zeros_like(a0_analytic),
        species_ke=True,
    )
    loss_sg = semigroup_consistency_loss(model, r0, v0, 5.0, 10.0, geom, mv_rms=0.04, edges_fn=edges_fn)
    (loss_lag + 0.1 * loss_sg).backward()
    grad_norm = sum(p.grad.norm().item() for p in model.parameters() if p.grad is not None)
    assert np.isfinite(grad_norm) and grad_norm > 0
    print(f"[PASS] Test E: Species-aware lag + semigroup backward pass (grad_norm = {grad_norm:.4e})")

    # Test F: Rollout modes + Einstein / Green-Kubo / Arrhenius transport observables
    res_arb = rollout_arbitrary_stride(model, r0[:1], v0[:1], geom, stride_fs=7.5, duration_fs=75.0, target_T_K=500.0, edges_fn=edges_fn)
    res_sr = rollout_super_resolution_1fs(model, r0[:1], v0[:1], geom, coarse_stride_fs=10, duration_fs=100, target_T_K=500.0, edges_fn=edges_fn)
    res_ad = rollout_adaptive_cfl(model, r0[:1], v0[:1], geom, duration_fs=100.0, target_T_K=500.0, edges_fn=edges_fn)
    assert res_sr["v_1fs_A_fs"].shape[0] == 101 and res_ad["v_1fs_A_fs"].shape[0] == 101 and res_ad["r_1fs_A"].shape[0] == 101

    eq = species_equipartition(res_sr["v_1fs_A_fs"], z, masses)
    vd = compute_vdos(res_sr["v_1fs_A_fs"], dt_fs=1.0, numbers=z)
    ov = vdos_overlap(vd["total"], vd["total"], vd["freqs_cm1"])
    r_mid, g_r = compute_rdf(res_arb["r_A"], cell, r_max=3.9, n_bins=30, numbers=z)
    assert abs(rdf_overlap(r_mid, g_r, g_r) - 1.0) < 1e-9
    ein = compute_einstein_diffusion(res_sr["r_1fs_A"], 1.0, z, masses, max_lag_ps=0.04, fit_start_ps=0.01)
    gk = compute_vacf_and_green_kubo(res_sr["v_1fs_A_fs"], 1.0, z, masses, max_lag_fs=40.0)
    assert np.isfinite(ein["total"]["D_1e9_m2s"]) and np.isfinite(gk["total"]["D_GK_1e9_m2s"])

    # Check exact Arrhenius activation barrier recovery
    true_Ea = 0.28
    T_arr = np.array([950.0, 1100.0, 1250.0])
    D_arr = 15.0 * np.exp(-true_Ea / (KB_EV_PER_K * T_arr))
    arr_fit = fit_arrhenius(T_arr, D_arr)
    assert abs(arr_fit["Ea_eV"] - true_Ea) < 1e-6
    print(f"[PASS] Test F: Rollout modes, Einstein/GK diffusion & Arrhenius fit (Ea={arr_fit['Ea_eV']:.3f} eV)")

    # Test G: O(N) 3D GPU Cell-List exactness vs O(N^2) FastPeriodicEdges on L=16 A box (nx=ny=nz=3)
    z_big = np.tile(z, 8)
    m_big = np.tile(masses, 8)
    cell_big = np.diag([16.0, 16.0, 16.0])
    geom_big = make_geometry(z_big, m_big, cell_big, pbc=(True, True, True), device="cpu", cutoff=4.5)
    pos_big = torch.rand(1, len(z_big), 3) * 25.0 - 5.0  # Unwrapped coordinates outside [0, L)!
    i1, j1, s1 = FastPeriodicEdges(geom_big)(pos_big)
    i2, j2, s2 = gpu_cell_list_3d(pos_big, geom_big)
    assert len(i1) == len(i2), f"Cell-list edge count mismatch: {len(i1)} vs {len(i2)}"
    d1 = torch.linalg.vector_norm(pos_big[0, j1] - pos_big[0, i1] + s1.float() @ geom_big.cell, dim=-1).sort().values
    d2 = torch.linalg.vector_norm(pos_big[0, j2] - pos_big[0, i2] + s2.float() @ geom_big.cell, dim=-1).sort().values
    max_diff = float((d1 - d2).abs().max().item())
    assert max_diff < 1e-5
    v_csvr, _, T_csvr = gpu_csvr_step_3d(torch.randn(1, len(z_big), 3) * 0.01, geom_big, temperature_K=500.0, dt_fs=10.0)
    assert v_csvr.shape == (1, len(z_big), 3) and np.isfinite(T_csvr)
    print(f"[PASS] Test G: O(N) 3D Cell-List exactness on unwrapped coordinates (edges={len(i2)}, max_diff={max_diff:.2e} A)")

    # Test H: StiffCovalentCVNO exact O(3) rotation + parity inversion equivariance & conservation laws
    stiff_model = StiffCovalentCVNO(
        mv_rms=0.04,
        avg_neighbors=12.0,
        config={"width": 64, "vector_channels": 8, "time_basis": 16, "radial_basis": 16, "spatial_layers": 2, "n_quad": 4},
    )
    with torch.no_grad():
        stiff_model.coefficients.weight.normal_(0.0, 0.05)
        stiff_model.response.weight.normal_(0.0, 0.05)
    stiff_model.eval()

    dr_s0, v_s0, a0_s = stiff_model(r0, v0, torch.tensor([0.0, 1e-3, 8.5]), geom, return_acc0=True)
    assert torch.allclose(dr_s0[:, 0], torch.zeros_like(r0), atol=1e-6)
    assert torch.allclose(v_s0[:, 0], v0, atol=1e-6)
    p_s = (v_s0[:, 2] * geom.masses[None, :, None]).sum(dim=1)
    assert float((p_s - p0[:, 0]).abs().max().item()) < 1e-5

    # Improper O(3) transformation Q with det(Q) = -1 (rotation + mirror reflection) on open cluster
    geom_open = make_geometry(z, masses, np.eye(3) * 50.0, pbc=(False, False, False), device="cpu", cutoff=4.5)
    r_open = (torch.rand(1, len(z), 3) - 0.5) * 3.0
    v_open = torch.randn(1, len(z), 3) * 0.01 / geom_open.sqrt_mass[None, :, None]
    q_mat, _ = torch.linalg.qr(torch.randn(3, 3))
    q_mat[:, 0] = -q_mat[:, 0]  # improper O(3) matrix (det = -1)
    dr_ref_o3, v_ref_o3 = stiff_model(r_open, v_open, torch.tensor([6.5]), geom_open)
    dr_rot_o3, v_rot_o3 = stiff_model(r_open @ q_mat.T, v_open @ q_mat.T, torch.tensor([6.5]), geom_open)
    o3_err = float((v_rot_o3 - (v_ref_o3 @ q_mat.T)).abs().max().item())
    assert o3_err < 1e-5, f"O(3) improper rotation equivariance error: {o3_err}"
    print(f"[PASS] Test H: StiffCovalentCVNO exact O(3) rotation+reflection equivariance (max err = {o3_err:.2e})")
    print("ALL PAPER-1 CONTINUOUS-TIME OPERATOR & SUPPLEMENTARY TESTS PASSED!")


if __name__ == "__main__":
    run_tests()
