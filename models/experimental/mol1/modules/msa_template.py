# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""MSA and TemplateEmbedder TTNN modules for Mol-1.

Matches upstream ``molence/Mol-1`` (``mol/model/modules/pairformer.py``) with strict
1-to-1 ``state_dict`` key compatibility via ``models.tt_dit.layers.module.Module``:
- ``TTMSAStack`` (AF3 Alg. 8 lines 7-8: MSAPairWeightedAveraging + Transition, chunked over N_msa)
- ``TTMSABlock`` (AF3 Alg. 8 lines 6-13: OuterProductMean + optional MSAStack + PairformerBlock(c_s=0))
- ``TTMSAModule`` (AF3 Alg. 8: linear_no_bias_m(34->c_m) + linear_no_bias_s(c_s_inputs->c_m) + blocks)
- ``TTTemplateEmbedder`` (AF3 Alg. 16: 108-ch template features -> PairformerStack(c_s=0) -> avg -> ReLU -> c_z)
"""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn.functional as F

import ttnn
from models.experimental.mol1.modules.common import (
    MolLayerNormModule,
    MolLinear,
    MolMSAPairWeightedAveraging,
    MolOuterProductMean,
    MolTransition,
    ensure_mesh_device,
)
from models.experimental.mol1.modules.pairformer import (
    TTPairformerBlock,
    TTPairformerStack,
    _as_compute_dtype,
    _residual_add_mixed,
)
from models.experimental.mol1.ops.common import Mol1OpPrecision, safe_deallocate
from models.tt_dit.layers.module import Module, ModuleList

# Number of residue classes in upstream ``mol.data.constants.STD_RESIDUES_WITH_GAP`` (21 pro + 5 RNA + 5 DNA + 1 gap).
NUM_STD_RESIDUES_WITH_GAP = 32
MSA_INPUT_CHANNELS = NUM_STD_RESIDUES_WITH_GAP + 1 + 1  # 34: msa(32) + has_deletion(1) + deletion_value(1)
TEMPLATE_INPUT_CHANNELS = 39 + 1 + NUM_STD_RESIDUES_WITH_GAP + NUM_STD_RESIDUES_WITH_GAP + 3 + 1  # 108


def _sample_msa_indices(
    n: int,
    *,
    lower_bound: int = 1,
    cutoff: int = 512,
    strategy: str = "random",
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Match upstream ``mol.model.utils.sample_indices`` + cutoff."""
    if strategy not in ("random", "topk"):
        raise ValueError(f"Unsupported MSA sampling strategy: {strategy!r}")
    sample_size = int(torch.randint(low=min(lower_bound, n), high=n + 1, size=(1,)).item())
    if strategy == "random":
        indices = torch.randperm(n=n, device=device)[:sample_size]
    else:
        indices = torch.arange(sample_size, device=device)
    if cutoff > 0:
        indices = indices[:cutoff]
    return indices


class TTMSAStack(Module):
    """Implements upstream ``mol.model.modules.pairformer.MSAStack`` (AF3 Alg. 8 lines 7-8)."""

    def __init__(
        self,
        c_m: int = 64,
        c_z: int = 128,
        c: int = 8,
        n_heads: int = 8,
        dropout: float = 0.15,
        msa_chunk_size: Optional[int] = 2048,
        msa_max_size: Optional[int] = 16384,
        *,
        pwa_chunk_size: int = 128,
        transition_msa_chunk_size: int = 256,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.bfloat16,
        high_precision: Optional[bool] = None,
        op_precision: Optional[Mol1OpPrecision] = None,
    ) -> None:
        super().__init__()
        ensure_mesh_device(mesh_device)
        self.c_m = int(c_m)
        self.c_z = int(c_z)
        self.c = int(c)
        self.n_heads = int(n_heads)
        self.p_drop = float(dropout)
        self.msa_chunk_size = msa_chunk_size
        self.msa_max_size = msa_max_size
        self.transition_msa_chunk_size = int(transition_msa_chunk_size)
        self.mesh_device = mesh_device
        self.dtype = dtype

        self.msa_pair_weighted_averaging = MolMSAPairWeightedAveraging(
            c_m=self.c_m,
            c=self.c,
            c_z=self.c_z,
            n_heads=self.n_heads,
            msa_chunk_size=pwa_chunk_size,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
            op_precision=op_precision,
        )
        self.transition_m = MolTransition(
            c_in=self.c_m,
            n=4,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
            op_precision=op_precision,
        )

    def _run_transition_chunked(self, m: ttnn.Tensor) -> ttnn.Tensor:
        """Apply ``m + transition_m(m)`` chunked along ``N_msa`` (dim -3) when large."""
        shape = tuple(int(s) for s in m.shape)
        num_msa = shape[-3]
        tr_chunk = self.transition_msa_chunk_size
        if tr_chunk <= 0 or num_msa <= tr_chunk:
            delta = self.transition_m(m)
            out = _residual_add_mixed(m, delta)
            ttnn.deallocate(delta)
            return out

        out_chunks: list[ttnn.Tensor] = []
        for start in range(0, num_msa, tr_chunk):
            end = min(start + tr_chunk, num_msa)
            starts = [0] * len(shape)
            ends = list(shape)
            starts[-3] = start
            ends[-3] = end
            m_c = ttnn.slice(m, starts, ends)
            d_c = self.transition_m(m_c)
            o_c = _residual_add_mixed(m_c, d_c)
            ttnn.deallocate(m_c)
            ttnn.deallocate(d_c)
            out_chunks.append(o_c)
        if len(out_chunks) == 1:
            return out_chunks[0]
        out = ttnn.concat(out_chunks, dim=-3)
        for c in out_chunks:
            ttnn.deallocate(c)
        return out

    def _forward_chunk(self, m: ttnn.Tensor, z: ttnn.Tensor, *, ccl=None) -> ttnn.Tensor:
        m_in, owns_m = _as_compute_dtype(m, self.dtype)
        z_in, owns_z = _as_compute_dtype(z, self.dtype)
        pwa_delta = self.msa_pair_weighted_averaging(m_in, z_in, ccl=ccl)
        if owns_m:
            ttnn.deallocate(m_in)
        if owns_z:
            ttnn.deallocate(z_in)
        m_mid = _residual_add_mixed(m, pwa_delta)
        ttnn.deallocate(pwa_delta)
        out = self._run_transition_chunked(m_mid)
        ttnn.deallocate(m_mid)
        return out

    def forward(
        self,
        m: ttnn.Tensor,
        z: ttnn.Tensor,
        *,
        msa_chunk_size: Optional[int] = None,
        ccl=None,
    ) -> ttnn.Tensor:
        """Run MSAStack on ``m [..., N_msa, N, c_m]`` and ``z [..., N, N, c_z]`` (or sharded)."""
        chunk_size = self.msa_chunk_size if msa_chunk_size is None else msa_chunk_size
        shape = tuple(int(s) for s in m.shape)
        num_msa = shape[-3]
        if chunk_size is None or num_msa <= chunk_size:
            return self._forward_chunk(m, z, ccl=ccl)

        out_chunks: list[ttnn.Tensor] = []
        for start in range(0, num_msa, chunk_size):
            end = min(start + chunk_size, num_msa)
            starts = [0] * len(shape)
            ends = list(shape)
            starts[-3] = start
            ends[-3] = end
            m_c = ttnn.slice(m, starts, ends)
            o_c = self._forward_chunk(m_c, z, ccl=ccl)
            ttnn.deallocate(m_c)
            out_chunks.append(o_c)
        if len(out_chunks) == 1:
            return out_chunks[0]
        out = ttnn.concat(out_chunks, dim=-3)
        for c in out_chunks:
            ttnn.deallocate(c)
        return out


class TTMSABlock(Module):
    """Implements upstream ``mol.model.modules.pairformer.MSABlock`` (AF3 Alg. 8 lines 6-13)."""

    def __init__(
        self,
        c_m: int = 64,
        c_z: int = 128,
        c_hidden: int = 32,
        is_last_block: bool = False,
        msa_dropout: float = 0.15,
        pair_dropout: float = 0.25,
        msa_chunk_size: Optional[int] = 2048,
        msa_max_size: Optional[int] = 16384,
        hidden_scale_up: bool = False,
        *,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.bfloat16,
        high_precision: Optional[bool] = None,
        op_precision: Optional[Mol1OpPrecision] = None,
    ) -> None:
        super().__init__()
        ensure_mesh_device(mesh_device)
        self.c_m = int(c_m)
        self.c_z = int(c_z)
        self.c_hidden = int(c_hidden)
        self.is_last_block = bool(is_last_block)
        self.mesh_device = mesh_device
        self.dtype = dtype

        self.outer_product_mean_msa = MolOuterProductMean(
            c_m=self.c_m,
            c_z=self.c_z,
            c_hidden=self.c_hidden,
            eps=1e-3,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
            op_precision=op_precision,
        )
        if not self.is_last_block:
            self.msa_stack: Optional[TTMSAStack] = TTMSAStack(
                c_m=self.c_m,
                c_z=self.c_z,
                dropout=msa_dropout,
                msa_chunk_size=msa_chunk_size,
                msa_max_size=msa_max_size,
                mesh_device=mesh_device,
                dtype=dtype,
                high_precision=high_precision,
                op_precision=op_precision,
            )
        else:
            self.msa_stack = None

        self.pair_stack = TTPairformerBlock(
            c_z=self.c_z,
            c_s=0,
            dropout=pair_dropout,
            hidden_scale_up=hidden_scale_up,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
            op_precision=op_precision,
        )

    def forward(
        self,
        m: ttnn.Tensor,
        z: ttnn.Tensor,
        pair_mask: Optional[ttnn.Tensor] = None,
        *,
        n_valid: Optional[int] = None,
        chunk_size: Optional[int] = None,
        msa_chunk_size: Optional[int] = None,
        pair_transition_chunk_size: Optional[int] = None,
        ccl=None,
        m_sharded: bool = False,
        n_msa_valid: Optional[int] = None,
        msa_valid_mask: Optional[ttnn.Tensor] = None,
    ) -> tuple[Optional[ttnn.Tensor], ttnn.Tensor]:
        m_in, owns_m_in = _as_compute_dtype(m, self.dtype)
        n_pad_z = int(z.shape[1]) if ccl is not None else None
        opm_delta = self.outer_product_mean_msa(
            m_in,
            ccl=ccl,
            n_pad_override=n_pad_z,
            n_msa_valid=n_msa_valid,
            msa_valid_mask=msa_valid_mask,
            m_sharded=m_sharded,
        )
        if owns_m_in:
            ttnn.deallocate(m_in)
        z_mid = _residual_add_mixed(z, opm_delta)
        ttnn.deallocate(opm_delta)

        m_out: Optional[ttnn.Tensor] = None
        if not self.is_last_block:
            assert self.msa_stack is not None
            m_out = self.msa_stack(m, z_mid, msa_chunk_size=msa_chunk_size, ccl=ccl)

        eff_chunk_size = chunk_size
        if eff_chunk_size is None and ccl is None and len(z_mid.shape) >= 2 and int(z_mid.shape[-2]) > 512:
            # Bound unsharded TriAtt QKV DRAM at N=1218 (c_z=448 -> 3*448=1344 ch = 4.09 GB unchunked -> 0.86 GB).
            eff_chunk_size = 256

        _, z_out = self.pair_stack(
            s=None,
            z=z_mid,
            pair_mask=pair_mask,
            n_valid=n_valid,
            chunk_size=eff_chunk_size,
            pair_transition_chunk_size=pair_transition_chunk_size,
            ccl=ccl,
        )
        ttnn.deallocate(z_mid)
        return m_out, z_out


class TTMSAModule(Module):
    """Implements upstream ``mol.model.modules.pairformer.MSAModule`` (AF3 Alg. 8)."""

    def __init__(
        self,
        n_blocks: int = 4,
        c_m: int = 64,
        c_z: int = 128,
        c_s_inputs: int = 449,
        msa_dropout: float = 0.15,
        pair_dropout: float = 0.25,
        blocks_per_ckpt: Optional[int] = 1,
        msa_chunk_size: Optional[int] = 2048,
        msa_max_size: Optional[int] = 16384,
        msa_configs: Optional[dict[str, Any]] = None,
        hidden_scale_up: bool = False,
        *,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.bfloat16,
        high_precision: Optional[bool] = None,
        op_precision: Optional[Mol1OpPrecision] = None,
    ) -> None:
        super().__init__()
        ensure_mesh_device(mesh_device)
        self.n_blocks = int(n_blocks)
        self.c_m = int(c_m)
        self.c_z = int(c_z)
        self.c_s_inputs = int(c_s_inputs)
        self.blocks_per_ckpt = blocks_per_ckpt
        self.msa_chunk_size = msa_chunk_size
        self.msa_max_size = msa_max_size
        self.mesh_device = mesh_device
        self.dtype = dtype

        cfg = msa_configs or {}
        self.msa_configs: dict[str, Any] = {
            "enable": cfg.get("enable", False),
            "strategy": cfg.get("strategy", "random"),
            "train_cutoff": cfg.get("sample_cutoff", {}).get("train", 512),
            "test_cutoff": cfg.get("sample_cutoff", {}).get("test", 16384),
            "train_lowerb": cfg.get("min_size", {}).get("train", 1),
            "test_lowerb": cfg.get("min_size", {}).get("test", 1),
        }

        self.linear_no_bias_m = MolLinear(
            MSA_INPUT_CHANNELS,
            self.c_m,
            bias=False,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
            op_precision=op_precision,
        )
        self.linear_no_bias_s = MolLinear(
            self.c_s_inputs,
            self.c_m,
            bias=False,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
            op_precision=op_precision,
        )
        self.blocks = ModuleList(
            TTMSABlock(
                c_m=self.c_m,
                c_z=self.c_z,
                is_last_block=(i + 1 == self.n_blocks),
                msa_dropout=msa_dropout,
                pair_dropout=pair_dropout,
                msa_chunk_size=self.msa_chunk_size,
                msa_max_size=self.msa_max_size,
                hidden_scale_up=hidden_scale_up,
                mesh_device=mesh_device,
                dtype=dtype,
                high_precision=high_precision,
                op_precision=op_precision,
            )
            for i in range(self.n_blocks)
        )

    def _build_msa_cat_torch(
        self,
        input_feature_dict: dict[str, Any],
        *,
        sample_msa: bool = False,
    ) -> torch.Tensor:
        """Encode ``{msa, has_deletion, deletion_value}`` into CPU float32 ``[..., N_msa, N, 34]``."""
        msa_t = input_feature_dict["msa"]
        has_del_t = input_feature_dict["has_deletion"]
        del_val_t = input_feature_dict["deletion_value"]

        if sample_msa:
            n_rows = int(msa_t.size(-2))
            indices = _sample_msa_indices(
                n_rows,
                lower_bound=int(self.msa_configs["test_lowerb"]),
                cutoff=int(self.msa_configs["test_cutoff"]),
                strategy=str(self.msa_configs["strategy"]),
                device=msa_t.device,
            )
            msa_t = torch.index_select(msa_t, dim=-2, index=indices)
            has_del_t = torch.index_select(has_del_t, dim=-2, index=indices)
            del_val_t = torch.index_select(del_val_t, dim=-2, index=indices)

        if msa_t.dtype in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8):
            msa_oh = F.one_hot(msa_t.long(), num_classes=NUM_STD_RESIDUES_WITH_GAP).to(torch.float32)
        else:
            msa_oh = msa_t.to(torch.float32)

        target_shape = msa_oh.shape[:-1]
        return torch.cat(
            [
                msa_oh,
                has_del_t.to(torch.float32).reshape(*target_shape, 1),
                del_val_t.to(torch.float32).reshape(*target_shape, 1),
            ],
            dim=-1,
        )

    def prepare_msa_features(
        self,
        input_feature_dict: dict[str, Any],
        *,
        sample_msa: bool = False,
    ) -> ttnn.Tensor:
        """Encode ``{msa, has_deletion, deletion_value}`` into ``[..., N_msa, N, 34]`` on device."""
        msa_cat = self._build_msa_cat_torch(input_feature_dict, sample_msa=sample_msa)
        torch_dtype = torch.float32 if self.dtype == ttnn.float32 else torch.bfloat16
        return ttnn.from_torch(
            msa_cat.to(dtype=torch_dtype).contiguous(),
            dtype=self.dtype,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh_device,
        )

    def _prepare_msa_features_sharded(
        self,
        input_feature_dict: dict[str, Any],
        *,
        ccl,
        sample_msa: bool = False,
    ) -> tuple[ttnn.Tensor, int, Optional[ttnn.Tensor]]:
        """Encode MSA features sharded across devices along ``N_msa`` (dim 0) with exact padding mask."""
        from models.experimental.mol1.ops.common import round_up_tile

        msa_cat = self._build_msa_cat_torch(input_feature_dict, sample_msa=sample_msa)
        assert msa_cat.ndim == 3, f"Sharded MSAModule expects 3D [N_msa, N, 34], got {tuple(msa_cat.shape)}"
        n_msa_valid = int(msa_cat.shape[0])
        n_res = int(msa_cat.shape[1])
        p = ccl.num_devices
        n_msa_pad = ((n_msa_valid + p - 1) // p) * p
        n_msa_local = n_msa_pad // p

        torch_dtype = torch.float32 if self.dtype == ttnn.float32 else torch.bfloat16
        if n_msa_pad > n_msa_valid:
            padded = torch.zeros((n_msa_pad, n_res, MSA_INPUT_CHANNELS), dtype=torch_dtype)
            padded[:n_msa_valid] = msa_cat.to(dtype=torch_dtype)
        else:
            padded = msa_cat.to(dtype=torch_dtype).contiguous()

        msa_tt = ttnn.from_torch(
            padded,
            dtype=self.dtype,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh_device,
            mesh_mapper=ttnn.ShardTensorToMesh(self.mesh_device, dim=0),
        )

        msa_valid_mask: Optional[ttnn.Tensor] = None
        if n_msa_pad > n_msa_valid:
            n_msa_pad_local = round_up_tile(n_msa_local)
            mask_cpu = torch.zeros((p, n_msa_pad_local, 1, 1), dtype=torch_dtype)
            for dev_idx in range(p):
                start = dev_idx * n_msa_local
                valid_here = max(0, min(n_msa_local, n_msa_valid - start))
                if valid_here > 0:
                    mask_cpu[dev_idx, :valid_here, 0, 0] = 1.0
            mask_cpu = mask_cpu.reshape(p * n_msa_pad_local, 1, 1).contiguous()
            msa_valid_mask = ttnn.from_torch(
                mask_cpu,
                dtype=self.dtype,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh_device,
                mesh_mapper=ttnn.ShardTensorToMesh(self.mesh_device, dim=0),
            )
        return msa_tt, n_msa_valid, msa_valid_mask

    def forward(
        self,
        msa_input: ttnn.Tensor | dict[str, Any],
        z: ttnn.Tensor,
        s_inputs: ttnn.Tensor,
        pair_mask: Optional[ttnn.Tensor] = None,
        *,
        n_valid: Optional[int] = None,
        chunk_size: Optional[int] = None,
        msa_chunk_size: Optional[int] = None,
        pair_transition_chunk_size: Optional[int] = None,
        sample_msa: bool = False,
        ccl=None,
    ) -> ttnn.Tensor:
        """Run MSAModule given pre-concatenated ``msa_feat_cat [..., N_msa, N, 34]`` OR ``input_feature_dict``."""
        if self.n_blocks < 1:
            return z

        owns_msa_in = False
        m_sharded = False
        n_msa_valid: Optional[int] = None
        msa_valid_mask: Optional[ttnn.Tensor] = None
        if isinstance(msa_input, dict):
            if "msa" not in msa_input or msa_input["msa"].dim() < 2:
                return z
            if ccl is not None:
                msa_in, n_msa_valid, msa_valid_mask = self._prepare_msa_features_sharded(
                    msa_input, ccl=ccl, sample_msa=sample_msa
                )
                m_sharded = True
            else:
                msa_in = self.prepare_msa_features(msa_input, sample_msa=sample_msa)
            owns_msa_in = True
        else:
            msa_in = msa_input

        m_proj = self.linear_no_bias_m(msa_in)
        if owns_msa_in:
            ttnn.deallocate(msa_in)

        s_in_comp, owns_s_comp = _as_compute_dtype(s_inputs, self.dtype)
        s_proj = self.linear_no_bias_s(s_in_comp)
        if owns_s_comp:
            ttnn.deallocate(s_in_comp)
        if len(s_proj.shape) == len(m_proj.shape) - 1:
            # Broadcast [N, c_m] -> [1, N, c_m] or [B, N, c_m] -> [B, 1, N, c_m]
            insert_dim = len(s_proj.shape) - 2
            s_bcast = ttnn.unsqueeze(s_proj, insert_dim)
        else:
            s_bcast = s_proj

        m_cur: Optional[ttnn.Tensor] = ttnn.add(m_proj, s_bcast)
        ttnn.deallocate(m_proj)
        safe_deallocate(s_bcast, s_proj)
        ttnn.deallocate(s_proj)

        # Preserve FP32 residual precision for m when z is FP32 (m reaches |m|~11072 in trained Mol-1)
        if z.dtype != m_cur.dtype:
            m_cast = ttnn.typecast(m_cur, z.dtype)
            ttnn.deallocate(m_cur)
            m_cur = m_cast

        z_cur = z
        owns_z = False
        owns_m = True
        try:
            for block in self.blocks:
                assert m_cur is not None
                m_next, z_next = block(
                    m_cur,
                    z_cur,
                    pair_mask=pair_mask,
                    n_valid=n_valid,
                    chunk_size=chunk_size,
                    msa_chunk_size=msa_chunk_size,
                    pair_transition_chunk_size=pair_transition_chunk_size,
                    ccl=ccl,
                    m_sharded=m_sharded,
                    n_msa_valid=n_msa_valid,
                    msa_valid_mask=msa_valid_mask,
                )
                if owns_m:
                    ttnn.deallocate(m_cur)
                if owns_z:
                    ttnn.deallocate(z_cur)
                m_cur = m_next
                z_cur = z_next
                owns_m = m_cur is not None
                owns_z = True
        finally:
            if msa_valid_mask is not None:
                ttnn.deallocate(msa_valid_mask)

        return z_cur


class TTTemplateEmbedder(Module):
    """Implements upstream ``mol.model.modules.pairformer.TemplateEmbedder`` (AF3 Alg. 16)."""

    def __init__(
        self,
        n_blocks: int = 2,
        c: int = 64,
        c_z: int = 128,
        num_intermediate_factor: int = 2,
        dropout: float = 0.25,
        blocks_per_ckpt: Optional[int] = None,
        hidden_scale_up: bool = False,
        *,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.bfloat16,
        high_precision: Optional[bool] = None,
        op_precision: Optional[Mol1OpPrecision] = None,
    ) -> None:
        super().__init__()
        ensure_mesh_device(mesh_device)
        self.n_blocks = int(n_blocks)
        self.c = int(c)
        self.c_z = int(c_z)
        self.num_intermediate_factor = int(num_intermediate_factor)
        self.mesh_device = mesh_device
        self.dtype = dtype

        self.linear_no_bias_z = MolLinear(
            self.c_z,
            self.c,
            bias=False,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
            op_precision=op_precision,
        )
        self.layernorm_z = MolLayerNormModule(
            self.c_z,
            mesh_device=mesh_device,
            dtype=dtype,
        )
        self.linear_no_bias_a = MolLinear(
            TEMPLATE_INPUT_CHANNELS,
            self.c,
            bias=False,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
            op_precision=op_precision,
        )
        self.pairformer_stack = TTPairformerStack(
            c_s=0,
            c_z=self.c,
            n_blocks=self.n_blocks,
            num_intermediate_factor=self.num_intermediate_factor,
            dropout=dropout,
            blocks_per_ckpt=blocks_per_ckpt,
            hidden_scale_up=hidden_scale_up,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
            op_precision=op_precision,
        )
        self.layernorm_v = MolLayerNormModule(
            self.c,
            mesh_device=mesh_device,
            dtype=dtype,
        )
        self.linear_no_bias_u = MolLinear(
            self.c,
            self.c_z,
            bias=False,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
            op_precision=op_precision,
        )

    def _build_single_template_at_torch(
        self,
        template_id: int,
        input_feature_dict: dict[str, Any],
        multichain_mask: torch.Tensor,
        pair_mask_2d: torch.Tensor,
        num_residues: int,
    ) -> torch.Tensor:
        """Build 108-channel template pair feature ``[N, N, 108]`` in exact upstream concatenation order."""
        # 1. Distogram [N, N, 39]
        dgram = (
            input_feature_dict["template_distogram"][template_id].to(torch.float32)
            * multichain_mask[..., None]
            * pair_mask_2d[..., None]
        )
        # 2. Pseudo-beta mask [N, N, 1]
        pseudo_beta_mask_2d = (
            input_feature_dict["template_pseudo_beta_mask"][template_id].to(torch.float32)
            * multichain_mask
            * pair_mask_2d
        ).unsqueeze(-1)
        # 3 & 4. One-hot template aatype expanded at dim=-3 (col/j) then dim=-2 (row/i), matching upstream expand_at_dim!
        aatype = F.one_hot(
            input_feature_dict["template_aatype"][template_id].long(),
            num_classes=NUM_STD_RESIDUES_WITH_GAP,
        ).to(torch.float32)
        aatype_col = aatype.unsqueeze(0).expand(num_residues, num_residues, NUM_STD_RESIDUES_WITH_GAP)
        aatype_row = aatype.unsqueeze(1).expand(num_residues, num_residues, NUM_STD_RESIDUES_WITH_GAP)
        # 5. Unit vector [N, N, 3]
        unit_vector = (
            input_feature_dict["template_unit_vector"][template_id].to(torch.float32)
            * multichain_mask[..., None]
            * pair_mask_2d[..., None]
        )
        # 6. Backbone frame mask [N, N, 1]
        backbone_mask_2d = (
            input_feature_dict["template_backbone_frame_mask"][template_id].to(torch.float32)
            * multichain_mask
            * pair_mask_2d
        ).unsqueeze(-1)

        return torch.cat(
            [dgram, pseudo_beta_mask_2d, aatype_col, aatype_row, unit_vector, backbone_mask_2d],
            dim=-1,
        )

    def prepare_template_features(
        self,
        input_feature_dict: dict[str, Any],
        pair_mask_torch: Optional[torch.Tensor] = None,
        *,
        ccl=None,
    ) -> list[ttnn.Tensor] | dict[str, Any]:
        """Precompute and upload per-template ``[N, N, 108]`` tensors to device (reusable across cycles).

        When ``ccl`` is provided, pads each template to ``[N_pad, N_pad, 108]`` and packs full
        waves of ``ccl.num_devices`` templates via ``ShardTensorToMesh(..., dim=0)`` for zero-CCL
        4-way template Data Parallelism, plus row-sharded remainder templates if ``num_templates % P != 0``.
        """
        asym_id = input_feature_dict["asym_id"]
        num_residues = int(asym_id.shape[0])
        num_templates = int(input_feature_dict["template_aatype"].shape[0])
        multichain_mask = (asym_id[:, None] == asym_id[None, :]).to(torch.float32)
        if pair_mask_torch is None:
            pair_mask_2d = torch.ones((num_residues, num_residues), dtype=torch.float32)
        else:
            pair_mask_2d = pair_mask_torch.detach().cpu().to(torch.float32)

        torch_dtype = torch.float32 if self.dtype == ttnn.float32 else torch.bfloat16
        if ccl is None:
            out: list[ttnn.Tensor] = []
            for template_id in range(num_templates):
                at_cpu = self._build_single_template_at_torch(
                    template_id=template_id,
                    input_feature_dict=input_feature_dict,
                    multichain_mask=multichain_mask,
                    pair_mask_2d=pair_mask_2d,
                    num_residues=num_residues,
                )
                out.append(
                    ttnn.from_torch(
                        at_cpu.to(dtype=torch_dtype).contiguous(),
                        dtype=self.dtype,
                        layout=ttnn.TILE_LAYOUT,
                        device=self.mesh_device,
                    )
                )
            return out

        n_pad = ccl.pad_len(num_residues)
        p = ccl.num_devices
        at_padded_list: list[torch.Tensor] = []
        for template_id in range(num_templates):
            at_cpu = self._build_single_template_at_torch(
                template_id=template_id,
                input_feature_dict=input_feature_dict,
                multichain_mask=multichain_mask,
                pair_mask_2d=pair_mask_2d,
                num_residues=num_residues,
            ).to(dtype=torch_dtype)
            if n_pad > num_residues:
                at_p = torch.zeros((n_pad, n_pad, TEMPLATE_INPUT_CHANNELS), dtype=torch_dtype)
                at_p[:num_residues, :num_residues, :] = at_cpu
            else:
                at_p = at_cpu.contiguous()
            at_padded_list.append(at_p)

        dp_waves: list[ttnn.Tensor] = []
        full_waves_end = (num_templates // p) * p
        shard0 = ttnn.ShardTensorToMesh(self.mesh_device, dim=0)
        for wave_start in range(0, full_waves_end, p):
            stacked = torch.stack(at_padded_list[wave_start : wave_start + p], dim=0).contiguous()
            dp_waves.append(
                ttnn.from_torch(
                    stacked,
                    dtype=self.dtype,
                    layout=ttnn.TILE_LAYOUT,
                    device=self.mesh_device,
                    mesh_mapper=shard0,
                )
            )
        sharded_rem: list[ttnn.Tensor] = []
        for rem_idx in range(full_waves_end, num_templates):
            sharded_rem.append(
                ttnn.from_torch(
                    at_padded_list[rem_idx].contiguous(),
                    dtype=self.dtype,
                    layout=ttnn.TILE_LAYOUT,
                    device=self.mesh_device,
                    mesh_mapper=shard0,
                )
            )
        return {
            "dp_waves": dp_waves,
            "sharded_rem": sharded_rem,
            "num_templates": num_templates,
            "n_pad": n_pad,
            "n_valid": num_residues,
        }

    @staticmethod
    def release_template_features(precomputed: Any) -> None:
        """Deallocate precomputed template tensors returned by ``prepare_template_features``."""
        if precomputed is None:
            return
        if isinstance(precomputed, dict):
            for key in ("dp_waves", "sharded_rem"):
                for t in precomputed.get(key, ()):
                    if isinstance(t, ttnn.Tensor):
                        ttnn.deallocate(t)
        elif isinstance(precomputed, (list, tuple)):
            for t in precomputed:
                if isinstance(t, ttnn.Tensor):
                    ttnn.deallocate(t)

    def _forward_sharded(
        self,
        input_feature_dict: dict[str, Any],
        z_shard: ttnn.Tensor,
        *,
        ccl,
        pair_mask_torch: Optional[torch.Tensor] = None,
        precomputed_template_at: Optional[dict[str, Any]] = None,
        n_valid: Optional[int] = None,
        chunk_size: Optional[int] = None,
    ) -> ttnn.Tensor | int:
        """4-chip parallel TemplateEmbedder taking & returning row-sharded ``[N_pad/P, N_pad, c_z]``.

        Runs full waves of ``P`` templates in 4-way Data Parallelism (1 template per chip,
        zero collectives inside template ``pairformer_stack``!), followed by 1 ``reduce_scatter_dim0``
        to sum and re-shard ``[N_pad, N_pad, 64] -> [N_pad/4, N_pad, 64]``.
        """
        owns_precomputed = False
        if precomputed_template_at is None:
            if "template_aatype" not in input_feature_dict or int(input_feature_dict["template_aatype"].shape[0]) == 0:
                return 0
            precomputed_template_at = self.prepare_template_features(
                input_feature_dict, pair_mask_torch=pair_mask_torch, ccl=ccl
            )
            owns_precomputed = True

        assert isinstance(precomputed_template_at, dict)
        num_templates = int(precomputed_template_at["num_templates"])
        if num_templates == 0:
            if owns_precomputed:
                self.release_template_features(precomputed_template_at)
            return 0

        n_pad = int(precomputed_template_at["n_pad"])
        effective_valid = int(precomputed_template_at["n_valid"]) if n_valid is None else int(n_valid)
        dp_waves: list[ttnn.Tensor] = precomputed_template_at["dp_waves"]
        sharded_rem: list[ttnn.Tensor] = precomputed_template_at["sharded_rem"]

        z_in_dtype = z_shard.dtype
        z_ln = self.layernorm_z(z_shard)
        z_proj_shard = self.linear_no_bias_z(z_ln)  # [shard_rows, n_pad, c]
        ttnn.deallocate(z_ln)

        u_acc: Optional[ttnn.Tensor] = None
        owns_u_acc = False
        try:
            if dp_waves:
                # Tiny all-gather of z_proj [shard_rows, n_pad, 64] -> [n_pad, n_pad, 64]
                z_proj_full, owns_zp = ccl.all_gather_dim0(z_proj_shard, col_major=False)
                for wave_at in dp_waves:
                    at_3d = ttnn.reshape(wave_at, (n_pad, n_pad, TEMPLATE_INPUT_CHANNELS))
                    a_proj = self.linear_no_bias_a(at_3d)
                    v_in = ttnn.add(z_proj_full, a_proj)
                    ttnn.deallocate(a_proj)

                    # Each chip runs 1 full template locally (ZERO collectives during template Pairformer!)
                    _, v_stack = self.pairformer_stack(
                        s=None,
                        z=v_in,
                        pair_mask=None,
                        n_valid=effective_valid,
                        chunk_size=chunk_size,
                        ccl=None,
                    )
                    ttnn.deallocate(v_in)

                    v_out = self.layernorm_v(v_stack)
                    ttnn.deallocate(v_stack)

                    # Sum the P templates across chips and scatter back to [shard_rows, n_pad, c]
                    wave_u_shard, owns_wu = ccl.reduce_scatter_dim0(v_out)
                    ttnn.deallocate(v_out)

                    if u_acc is None:
                        if owns_wu or (len(dp_waves) == 1 and not sharded_rem):
                            u_acc = wave_u_shard
                            owns_u_acc = owns_wu
                        else:
                            u_acc = ttnn.clone(wave_u_shard)
                            owns_u_acc = True
                    else:
                        u_next = ttnn.add(u_acc, wave_u_shard)
                        if owns_u_acc:
                            ttnn.deallocate(u_acc)
                        if owns_wu:
                            ttnn.deallocate(wave_u_shard)
                        u_acc = u_next
                        owns_u_acc = True
                if owns_zp:
                    ttnn.deallocate(z_proj_full)

            for rem_at in sharded_rem:
                a_proj = self.linear_no_bias_a(rem_at)
                v_in = ttnn.add(z_proj_shard, a_proj)
                ttnn.deallocate(a_proj)

                _, v_stack = self.pairformer_stack(
                    s=None,
                    z=v_in,
                    pair_mask=None,
                    n_valid=effective_valid,
                    chunk_size=chunk_size,
                    ccl=ccl,
                )
                ttnn.deallocate(v_in)

                v_out = self.layernorm_v(v_stack)
                ttnn.deallocate(v_stack)

                if u_acc is None:
                    u_acc = v_out
                    owns_u_acc = True
                else:
                    u_next = ttnn.add(u_acc, v_out)
                    if owns_u_acc:
                        ttnn.deallocate(u_acc)
                    ttnn.deallocate(v_out)
                    u_acc = u_next
                    owns_u_acc = True
        finally:
            ttnn.deallocate(z_proj_shard)
            if owns_precomputed:
                self.release_template_features(precomputed_template_at)

        assert u_acc is not None
        u_avg = ttnn.multiply(u_acc, 1.0 / (1e-7 + float(num_templates)))
        if owns_u_acc:
            ttnn.deallocate(u_acc)

        u_relu = ttnn.relu(u_avg)
        ttnn.deallocate(u_avg)

        out = self.linear_no_bias_u(u_relu)
        ttnn.deallocate(u_relu)
        if out.dtype != z_in_dtype:
            out_cast = ttnn.typecast(out, z_in_dtype)
            ttnn.deallocate(out)
            out = out_cast
        return out

    def forward(
        self,
        input_feature_dict: dict[str, Any],
        z: ttnn.Tensor,
        pair_mask: Optional[ttnn.Tensor] = None,
        *,
        pair_mask_torch: Optional[torch.Tensor] = None,
        precomputed_template_at: Optional[list[ttnn.Tensor] | dict[str, Any]] = None,
        n_valid: Optional[int] = None,
        chunk_size: Optional[int] = None,
        ccl=None,
    ) -> ttnn.Tensor | int:
        """Compute template pair embedding ``u [N, N, c_z]`` (or row-sharded ``[N_pad/P, N_pad, c_z]``)."""
        if self.n_blocks < 1:
            return 0
        if ccl is not None:
            return self._forward_sharded(
                input_feature_dict,
                z,
                ccl=ccl,
                pair_mask_torch=pair_mask_torch,
                precomputed_template_at=precomputed_template_at,
                n_valid=n_valid,
                chunk_size=chunk_size,
            )
        if precomputed_template_at is None and "template_aatype" not in input_feature_dict:
            return 0

        num_residues = int(z.shape[0])
        if precomputed_template_at is not None:
            num_templates = len(precomputed_template_at)
            multichain_mask = None
            pair_mask_2d = None
        else:
            num_templates = int(input_feature_dict["template_aatype"].shape[0])
            asym_id = input_feature_dict["asym_id"]
            multichain_mask = (asym_id[:, None] == asym_id[None, :]).to(torch.float32)
            if pair_mask_torch is not None:
                pair_mask_2d = pair_mask_torch.detach().cpu().to(torch.float32)
            elif pair_mask is not None:
                pair_mask_2d = ttnn.to_torch(pair_mask).to(torch.float32)
            else:
                pair_mask_2d = torch.ones((num_residues, num_residues), dtype=torch.float32)

        if num_templates == 0:
            return 0

        # Upstream applies layernorm_z(z) once before looping, and linear_no_bias_z(z_ln) is identical per template.
        z_in_dtype = z.dtype
        z_ln = self.layernorm_z(z)
        z_proj = self.linear_no_bias_z(z_ln)
        ttnn.deallocate(z_ln)

        torch_dtype = torch.float32 if self.dtype == ttnn.float32 else torch.bfloat16
        u_acc: Optional[ttnn.Tensor] = None
        for template_id in range(num_templates):
            if precomputed_template_at is not None:
                at_tt = precomputed_template_at[template_id]
                owns_at = False
            else:
                assert multichain_mask is not None and pair_mask_2d is not None
                at_cpu = self._build_single_template_at_torch(
                    template_id=template_id,
                    input_feature_dict=input_feature_dict,
                    multichain_mask=multichain_mask,
                    pair_mask_2d=pair_mask_2d,
                    num_residues=num_residues,
                )
                at_tt = ttnn.from_torch(
                    at_cpu.to(dtype=torch_dtype).contiguous(),
                    dtype=self.dtype,
                    layout=ttnn.TILE_LAYOUT,
                    device=self.mesh_device,
                )
                owns_at = True

            a_proj = self.linear_no_bias_a(at_tt)
            if owns_at:
                ttnn.deallocate(at_tt)

            v_in = ttnn.add(z_proj, a_proj)
            ttnn.deallocate(a_proj)

            _, v_stack = self.pairformer_stack(
                s=None,
                z=v_in,
                pair_mask=pair_mask,
                n_valid=n_valid,
                chunk_size=chunk_size,
            )
            ttnn.deallocate(v_in)

            v_out = self.layernorm_v(v_stack)
            ttnn.deallocate(v_stack)

            if u_acc is None:
                u_acc = v_out
            else:
                u_next = ttnn.add(u_acc, v_out)
                ttnn.deallocate(u_acc)
                ttnn.deallocate(v_out)
                u_acc = u_next

        ttnn.deallocate(z_proj)
        assert u_acc is not None

        u_avg = ttnn.multiply(u_acc, 1.0 / (1e-7 + float(num_templates)))
        ttnn.deallocate(u_acc)

        u_relu = ttnn.relu(u_avg)
        ttnn.deallocate(u_avg)

        out = self.linear_no_bias_u(u_relu)
        ttnn.deallocate(u_relu)
        if out.dtype != z_in_dtype:
            out_cast = ttnn.typecast(out, z_in_dtype)
            ttnn.deallocate(out)
            out = out_cast
        return out


__all__ = [
    "MSA_INPUT_CHANNELS",
    "NUM_STD_RESIDUES_WITH_GAP",
    "TEMPLATE_INPUT_CHANNELS",
    "TTMSABlock",
    "TTMSAModule",
    "TTMSAStack",
    "TTTemplateEmbedder",
]
