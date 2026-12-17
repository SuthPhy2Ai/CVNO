"""Core Continuous-Time Equivariant Velocity Neural Operator (Paper 1 Unified Release).

Focuses strictly on:
  1. Continuous-time velocity operator mapping (r0, v0) -> (delta_r(t), v(t)) for any t in [0, H]
  2. Mass-weighted thermal velocity scaling for multi-element energy equipartition
  3. Unified float32 O(3)-equivariant scalar-vector (l=0,1) + traceless l=2 quadrupole 3-body
     message passing (exact T_i @ d_ij bond-bending and T_i @ V_i contractions, zero CG tables)
  4. Anchored Gaussian temporal basis with exact erf analytic integration & COM momentum conservation
  5. Analytic t=0 acceleration extraction for training tangent supervision and force-free adaptive stepping
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product
from math import prod

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DEFAULT_CONFIG = {
    "cutoff_A": 4.5,
    "width": 224,
    "vector_channels": 32,
    "time_basis": 128,
    "radial_basis": 32,
    "spatial_layers": 4,
    "n_quad": 6,
    "horizon_fs": 24.0,
    "min_width_fs": 0.80,
    "initial_width_fs": 3.2,
}


def _mlp(in_dim: int, hidden: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU(), nn.Linear(hidden, out_dim))


class SpeciesEmbedding(nn.Module):
    """Standard atomic-number lookup embedding for known chemical species."""

    def __init__(self, width: int, max_z: int = 119):
        super().__init__()
        self.embed = nn.Embedding(max_z, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.norm(self.embed(z))


@dataclass(frozen=True)
class MaterialGeometry:
    atomic_numbers: torch.Tensor
    masses: torch.Tensor
    sqrt_mass: torch.Tensor
    inv_sqrt_mass: torch.Tensor
    mass_fraction: torch.Tensor
    log_mass: torch.Tensor
    cell: torch.Tensor
    pbc: torch.Tensor
    image_dual: torch.Tensor
    periodic: bool
    single_image: bool
    cutoff: float


def make_geometry(z, masses, cell, pbc=(True, True, True), device="cpu", cutoff=4.5) -> MaterialGeometry:
    numbers = torch.as_tensor(z, dtype=torch.long, device=device)
    m = torch.as_tensor(masses, dtype=torch.float32, device=device)
    lattice = torch.as_tensor(cell, dtype=torch.float32, device=device)
    flags = torch.as_tensor(pbc, dtype=torch.bool, device=device)
    periodic = bool(flags.any())
    gram = lattice @ lattice.T
    lengths = gram.diag().sqrt()
    safe = torch.where(lengths > 0, lengths, torch.ones_like(lengths))
    corr = gram / (safe[:, None] * safe[None, :])
    orthogonal = torch.allclose(corr, torch.diag(corr.diag()), atol=1e-5, rtol=0.0)
    single_image = (not periodic) or (orthogonal and bool((lengths[flags] > 2.0 * cutoff).all()))
    dual = (lattice / safe[:, None].square()).T
    sqrt_m = m.sqrt()
    return MaterialGeometry(
        atomic_numbers=numbers,
        masses=m,
        sqrt_mass=sqrt_m,
        inv_sqrt_mass=1.0 / sqrt_m,
        mass_fraction=m / m.sum(),
        log_mass=m.log(),
        cell=lattice,
        pbc=flags,
        image_dual=dual,
        periodic=periodic,
        single_image=single_image,
        cutoff=float(cutoff),
    )


class FastPeriodicEdges:
    """Pure-PyTorch GPU multi-image periodic neighbor search for arbitrary 3D unit cells."""

    def __init__(self, geom: MaterialGeometry, max_candidates: int = 2_000_000):
        self.n_atoms = len(geom.atomic_numbers)
        self.cutoff = float(geom.cutoff)
        self.cell = geom.cell.detach().to(dtype=torch.float64)
        device = self.cell.device
        pbc = geom.pbc.detach().cpu().numpy()
        lattice = self.cell.cpu().numpy()
        dual = np.zeros((3, 3))
        if np.any(pbc):
            q, r = np.linalg.qr(lattice[pbc].T, mode="reduced")
            dual[:, pbc] = np.linalg.solve(r, q.T).T
        self.dual = torch.as_tensor(dual, device=device)
        bound = np.nextafter(0.5 + self.cutoff * np.linalg.norm(dual, axis=0), np.inf)
        limits = [int(np.floor(x)) for x in bound]
        self.n_images = prod(2 * k + 1 for k in limits)
        self.n_candidates = self.n_atoms ** 2 * self.n_images
        self.periodic = bool(np.any(pbc))
        self.max_candidates = max_candidates
        if self.n_candidates > max_candidates:
            self.shifts = None
            return
        shifts = list(product(*(range(-k, k + 1) for k in limits)))
        self.shifts = torch.tensor(shifts, dtype=torch.long, device=device)
        self.translations = self.shifts.to(self.cell.dtype) @ self.cell
        self.zero_image = shifts.index((0, 0, 0))
        self.atom_index = torch.arange(self.n_atoms, device=device)

    @torch.no_grad()
    def __call__(self, positions: torch.Tensor):
        if self.shifts is None or len(positions) * self.n_candidates > self.max_candidates:
            return None
        r = positions.detach().to(dtype=self.cell.dtype)
        delta = r[:, None, :, :] - r[:, :, None, :]
        if self.periodic:
            base = -torch.round(delta @ self.dual)
            delta = delta + base @ self.cell
        vectors = delta.unsqueeze(-2) + self.translations
        within = torch.linalg.vector_norm(vectors, dim=-1) < self.cutoff
        within[:, self.atom_index, self.atom_index, self.zero_image] = False
        batch, src, dst, image = within.nonzero(as_tuple=True)
        shift = self.shifts[image]
        if self.periodic:
            shift = shift + base[batch, src, dst].to(torch.long)
        offset = batch * self.n_atoms
        return offset + src, offset + dst, shift


class AngularQuadrupoleSpatialLayer(nn.Module):
    """Unified O(3)-equivariant scalar-vector layer with traceless l=2 quadrupole invariant & 3-body contractions."""

    def __init__(self, width: int, vectors: int, radial: int, n_quad: int = 6):
        super().__init__()
        self.n_quad = n_quad
        self.center = nn.Linear(width, width, bias=False)
        self.neighbor = nn.Linear(width, width, bias=False)
        self.geometry = nn.Linear(radial + 3, width)

        self.quad_weight = nn.Linear(width, n_quad)
        self.edge_ang_proj = nn.Linear(2 * n_quad, width, bias=False)
        self.message = nn.Linear(width, width + 3 * vectors)

        # Bias-free contractions preserve exact O(3) parity across rotations & reflections;
        # automatically vanish (T_i == 0) at ideal centrosymmetric sites.
        self.edge_quad_to_vec = nn.Linear(n_quad, vectors, bias=False)
        self.vec_to_quad = nn.Linear(vectors, n_quad, bias=False)
        self.node_quad_to_vec = nn.Linear(n_quad, vectors, bias=False)
        self.vec_mix = nn.Linear(vectors, vectors, bias=False)

        self.node = _mlp(2 * width + vectors + n_quad, width, width)
        self.norm = nn.LayerNorm(width)

    def forward(
        self,
        scalars: torch.Tensor,
        vectors: torch.Tensor,
        i: torch.Tensor,
        j: torch.Tensor,
        direction: torch.Tensor,
        geometry: torch.Tensor,
        traceless_dd: torch.Tensor,
        envelope: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_nodes, width = scalars.shape
        channels = vectors.shape[-2]
        nq = self.n_quad

        edge_pre = F.silu(self.center(scalars)[i] + self.neighbor(scalars)[j] + self.geometry(geometry))

        # 1. Local symmetric traceless rank-2 quadrupole tensor T_i [N, nq, 3, 3]
        qw = self.quad_weight(edge_pre) * envelope[:, None]
        q_msg = qw[:, :, None] * traceless_dd[:, None, :]
        q_sum = torch.zeros((n_nodes, nq, 9), device=scalars.device, dtype=scalars.dtype)
        q_sum.index_add_(0, i, q_msg)
        T_node = q_sum.reshape(n_nodes, nq, 3, 3)
        quad_inv = torch.log1p(q_sum.square().sum(dim=-1))

        # 2. 3-body bond-angle edge vector T_i @ d_ij and angular invariants d_ij^T T_i d_ij
        Td_i = torch.einsum("eqab,eb->eqa", T_node[i], direction)
        Td_j = torch.einsum("eqab,eb->eqa", T_node[j], direction)
        ang_i = (Td_i * direction[:, None, :]).sum(dim=-1)
        ang_j = (Td_j * direction[:, None, :]).sum(dim=-1)
        ang_feat = torch.cat((ang_i, ang_j), dim=-1)

        edge = F.silu(edge_pre + self.edge_ang_proj(ang_feat))
        scalar_m, rad_m, mix_m, bend_m = (self.message(edge) * envelope[:, None]).split(
            (width, channels, channels, channels), dim=-1
        )
        bend_dir = self.edge_quad_to_vec(Td_i.transpose(-1, -2)).transpose(-1, -2)

        scalar_sum = torch.zeros_like(scalars).index_add_(0, i, scalar_m)
        vec_msg = (
            rad_m[:, :, None] * direction[:, None, :]
            + mix_m[:, :, None] * vectors[j]
            + bend_m[:, :, None] * bend_dir
        )
        vec_agg = torch.zeros_like(vectors).index_add_(0, i, vec_msg)

        # 3. Node-level T_i @ V_i equivariant contraction
        v_q = self.vec_to_quad(vectors.transpose(-1, -2)).transpose(-1, -2)
        Tv = torch.einsum("nqab,nqb->nqa", T_node, v_q)
        Tv_out = self.node_quad_to_vec(Tv.transpose(-1, -2)).transpose(-1, -2)

        vectors = vectors + vec_agg + self.vec_mix(Tv_out.transpose(-1, -2)).transpose(-1, -2)

        vec_inv = torch.log1p(vectors.square().sum(dim=-1))
        node_in = torch.cat((scalars, scalar_sum, vec_inv, quad_inv), dim=-1)
        return self.norm(scalars + self.node(node_in)), vectors


_SpatialLayer = AngularQuadrupoleSpatialLayer


class MassWeightedVelocityOperator(nn.Module):
    """Unified force-free continuous-time velocity & displacement solution operator (CVNO)."""

    def __init__(self, mv_rms: float, avg_neighbors: float, config: dict | None = None):
        super().__init__()
        cfg = {**DEFAULT_CONFIG, **(config or {})}
        self.cfg = cfg
        width = int(cfg["width"])
        self.vector_channels = int(cfg["vector_channels"])
        self.time_basis = int(cfg["time_basis"])
        radial = int(cfg["radial_basis"])
        layers = int(cfg["spatial_layers"])
        n_quad = int(cfg.get("n_quad", 6))
        self.cutoff = float(cfg["cutoff_A"])
        self.horizon_fs = float(cfg["horizon_fs"])
        frame_fs = float(cfg.get("frame_dt_fs", 3.0))
        self.min_width_fs = float(cfg.get("min_width_fs", min(0.80, frame_fs / 2.0)))
        init_width_fs = float(cfg.get("initial_width_fs", 3.2))

        self.register_buffer("mv_rms", torch.tensor(float(mv_rms), dtype=torch.float32))
        self.register_buffer("avg_neighbors", torch.tensor(float(avg_neighbors), dtype=torch.float32))
        self.register_buffer("radial_centers", torch.linspace(0.18, 1.0, radial))
        centers = (torch.arange(self.time_basis, dtype=torch.float32) + 0.5) / self.time_basis
        self.register_buffer("center_logits", centers.logit())
        self.width_bias = math.log(math.expm1(max((init_width_fs - self.min_width_fs) / self.horizon_fs, 1e-3)))

        self.elements = SpeciesEmbedding(width)
        self.state_scalars = nn.Linear(2, width)
        self.initial_vectors = nn.Linear(width, self.vector_channels)
        self.layers = nn.ModuleList(
            AngularQuadrupoleSpatialLayer(width, self.vector_channels, radial, n_quad=n_quad)
            for _ in range(layers)
        )
        self.coefficients = nn.Linear(width, self.time_basis * (1 + self.vector_channels))
        self.response = nn.Linear(width, 2 * self.time_basis)

        nn.init.zeros_(self.coefficients.weight)
        nn.init.zeros_(self.coefficients.bias)
        nn.init.zeros_(self.response.weight)
        nn.init.zeros_(self.response.bias)

    @staticmethod
    def _build_edges(positions: torch.Tensor, geom: MaterialGeometry, precomputed_edges=None):
        if precomputed_edges is not None:
            i, j, shifts = precomputed_edges
            flat = positions.reshape(-1, 3)
            return i, j, flat[j] - flat[i] + shifts.to(dtype=flat.dtype) @ geom.cell

        batch, atoms, _ = positions.shape
        if geom.single_image:
            delta = positions[:, None, :, :] - positions[:, :, None, :]
            if geom.periodic:
                shift = (delta.detach() @ geom.image_dual).round() * geom.pbc
                delta = delta - shift @ geom.cell
            with torch.no_grad():
                r2 = delta.square().sum(dim=-1)
                b, i, j = torch.where((r2 > 0) & (r2 < geom.cutoff ** 2))
            return b * atoms + i, b * atoms + j, delta[b, i, j]

        multi_edges = FastPeriodicEdges(geom)(positions)
        if multi_edges is not None:
            i, j, shifts = multi_edges
            flat = positions.reshape(-1, 3)
            return i, j, flat[j] - flat[i] + shifts.to(dtype=flat.dtype) @ geom.cell

        from ase.neighborlist import primitive_neighbor_list

        idx_i, idx_j, images = [], [], []
        pbc = geom.pbc.detach().cpu().numpy()
        cell = geom.cell.detach().cpu().numpy()
        for b, pos in enumerate(positions.detach().cpu().numpy()):
            ii, jj, sh = primitive_neighbor_list("ijS", pbc, cell, pos, geom.cutoff)
            idx_i.append(torch.as_tensor(ii, dtype=torch.long, device=positions.device) + b * atoms)
            idx_j.append(torch.as_tensor(jj, dtype=torch.long, device=positions.device) + b * atoms)
            images.append(torch.as_tensor(sh, dtype=positions.dtype, device=positions.device))
        i, j = torch.cat(idx_i), torch.cat(idx_j)
        flat = positions.reshape(-1, 3)
        return i, j, flat[j] - flat[i] + torch.cat(images) @ geom.cell

    def encode(self, r0: torch.Tensor, v0: torch.Tensor, geom: MaterialGeometry, edges=None):
        batch, atoms, _ = r0.shape
        v_com = (v0 * geom.mass_fraction[None, :, None]).sum(dim=1, keepdim=True)
        mv_rel = ((v0 - v_com) * geom.sqrt_mass[None, :, None]) / self.mv_rms
        mv_flat = mv_rel.reshape(-1, 3)

        speed2 = mv_flat.square().sum(dim=-1)
        vel_dir = mv_flat / torch.sqrt(1.0 + speed2)[:, None]
        scalar_in = torch.stack((speed2.log1p(), geom.log_mass.repeat(batch)), dim=-1)

        scalars = self.elements(geom.atomic_numbers).repeat(batch, 1) + self.state_scalars(scalar_in)
        vectors = self.initial_vectors(scalars)[:, :, None] * vel_dir[:, None]

        i, j, edge = self._build_edges(r0, geom, edges)
        dist = torch.linalg.vector_norm(edge, dim=-1)
        direction = edge / dist.clamp_min(torch.finfo(edge.dtype).tiny)[:, None]
        x = dist / self.cutoff
        inv_spacing = max(len(self.radial_centers) - 1, 1) / (1.0 - 0.18)
        radial = torch.exp(-0.5 * ((x[:, None] - self.radial_centers) * inv_spacing).square())
        vi, vj = vel_dir[i], vel_dir[j]
        proj = torch.stack(((vi * direction).sum(-1), (vj * direction).sum(-1), (vi * vj).sum(-1)), -1)
        geometry = torch.cat((radial, proj), dim=-1)
        envelope = 0.5 * (1.0 + (math.pi * x).cos()) / torch.sqrt(self.avg_neighbors)

        outer = direction[:, :, None] * direction[:, None, :]
        eye = torch.eye(3, device=direction.device, dtype=direction.dtype)[None] / 3.0
        traceless_dd = (outer - eye).reshape(-1, 9)

        for layer in self.layers:
            scalars, vectors = layer(scalars, vectors, i, j, direction, geometry, traceless_dd, envelope)

        vec_basis = torch.cat((mv_flat[:, None], vectors), dim=1)
        mixing = self.coefficients(scalars).reshape(-1, self.time_basis, self.vector_channels + 1)
        mv_amp = torch.bmm(mixing, vec_basis) * (self.mv_rms / math.sqrt(vec_basis.shape[1]))
        mv_amp = mv_amp.reshape(batch, atoms, self.time_basis, 3)

        d_center, d_width = self.response(scalars).reshape(batch, atoms, 2 * self.time_basis).chunk(2, -1)
        centers = self.horizon_fs * torch.sigmoid(d_center + self.center_logits)
        widths = self.min_width_fs + self.horizon_fs * F.softplus(d_width + self.width_bias)
        return centers, widths, mv_amp

    def initial_acceleration(self, state, geom: MaterialGeometry) -> torch.Tensor:
        """Exact analytic acceleration dv/dt|_{t=0} in A/fs^2 from temporal basis derivatives."""
        centers, widths, mv_amp = state
        anchor = torch.exp(-0.5 * (centers / widths).square())
        db_dt0 = (centers / widths.square()) * anchor
        vel_amp = mv_amp * geom.inv_sqrt_mass[None, :, None, None]
        acc0 = torch.einsum("bnk,bnkc->bnc", db_dt0, vel_amp)
        return acc0 - (acc0 * geom.mass_fraction[None, :, None]).sum(dim=1, keepdim=True)

    def decode(self, v0: torch.Tensor, state, times_fs, geom: MaterialGeometry):
        times = torch.as_tensor(times_fs, dtype=v0.dtype, device=v0.device)
        if times.ndim == 0:
            times = times.reshape(1)
        if times.ndim == 1:
            times = times[None].expand(len(v0), -1)

        t = times[:, :, None, None]
        centers, widths, mv_amp = state
        centers, widths = centers[:, None], widths[:, None]

        start = -centers / widths
        end = (t - centers) / widths
        anchor = torch.exp(-0.5 * start.square())
        basis = torch.exp(-0.5 * end.square()) - anchor
        integral = (
            math.sqrt(math.pi / 2.0) * widths * (torch.erf(end / math.sqrt(2.0)) - torch.erf(start / math.sqrt(2.0)))
            - t * anchor
        )
        vel_amp = mv_amp * geom.inv_sqrt_mass[None, :, None, None]
        corr = torch.einsum("btnkp,bnkc->btnpc", torch.stack((basis, integral), dim=-1), vel_amp)
        corr = corr - (corr * geom.mass_fraction[None, None, :, None, None]).sum(dim=2, keepdim=True)
        delta_v, delta_r = corr.unbind(dim=-2)
        return t * v0[:, None] + delta_r, v0[:, None] + delta_v

    def forward(self, r0: torch.Tensor, v0: torch.Tensor, times_fs, geom: MaterialGeometry, edges=None, return_acc0: bool = False):
        state = self.encode(r0, v0, geom, edges)
        dr, vp = self.decode(v0, state, times_fs, geom)
        if return_acc0:
            return dr, vp, self.initial_acceleration(state, geom)
        return dr, vp


StiffCovalentCVNO = MassWeightedVelocityOperator
