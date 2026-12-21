# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.3 layer-6 sparse MLA on CPU, with the indexer's top-k either computed or injected.

Built on the repo's CPU truth (cpu_deepseek_v32.SparseMLAReference, GLM config, random_mla_weights). Its
dense-mask forward cannot hold a 200K-key chunk in memory ([S, H, T] scores), so a chunk runs here as the
device does: the indexer over row blocks, then sparse_mla (the sparse_sdpa golden) over the top-k rows only.
``check_against_reference`` proves the two agree on a no-prefix chunk.
"""

from dataclasses import dataclass

import torch

from models.demos.deepseek_v3_d_p.reference.cpu_deepseek_v32 import SparseMLAReference, random_mla_weights
from models.demos.deepseek_v3_d_p.reference.cpu_deepseek_v32.sparse_sdpa_prefill import sparse_mla
from models.demos.deepseek_v3_d_p.reference.cpu_deepseek_v32.utils import apply_rotary_emb
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config, glm_5_3_hf_config

from .patterns import SENTINEL

LAYER = 6  # first GLM-5.3 MoE layer that owns its indexer (indexer_types[6] == "full")
ROW_BLOCK = 256


def layer_config(seq_len: int):
    cfg = glm_5_3_hf_config(max_seq=seq_len)
    assert cfg.indexer_types[LAYER] == "full" and LAYER >= GLM53Config.NUM_DENSE_LAYERS
    return cfg


def hidden_rows(start: int, rows: int, dim: int, seed: int) -> torch.Tensor:
    """Seeded unit-RMS rows standing in for the attention-normed input; a row depends only on its position."""
    assert start % 4096 == 0, "rows are drawn in position-keyed blocks of 4096"
    g = torch.Generator()
    out = torch.empty(rows, dim, dtype=torch.bfloat16)
    for b0 in range(0, rows, 4096):
        n = min(4096, rows - b0)
        g.manual_seed(seed * 1_000_003 + (start + b0) // 4096)
        out[b0 : b0 + n] = torch.randn(n, dim, generator=g).to(torch.bfloat16)
    return out.unsqueeze(0)


@dataclass
class LayerRun:
    out: torch.Tensor  # [1, S, hidden]
    indices: torch.Tensor  # [S, topk] int64, SENTINEL-padded: what the attention consumed


class GlmL6Attention:
    def __init__(self, seq_len: int, *, seed: int = 1000 + LAYER):
        self.config = layer_config(seq_len)
        self.weights = random_mla_weights(self.config, seed=seed)
        self.seq_len = seq_len
        self.ref = SparseMLAReference(self.config, self.weights, seq_len=seq_len)
        self.mla = self.ref._mla
        self.freqs = self.ref._freqs

    @torch.no_grad()
    def write_prefix(self, x: torch.Tensor, start: int) -> None:
        """Fill KV and index-key caches for rows [start, start + S) through this layer's own key projections.

        Only the key side runs: a prefix row's query never affects a later chunk, and skipping wq_a / wq_b and
        the quadratic scoring is what makes a 200K prefix affordable on CPU. Same ops as MLACPU.latent_projections
        and IndexerCPU.forward (BF16 keys, no Hadamard: the reference's default precision)."""
        mla = self.mla
        for b0 in range(0, x.shape[1], 8192):
            xb = x[:, b0 : b0 + 8192]
            s0, s1 = start + b0, start + b0 + xb.shape[1]
            f = self.freqs[s0:s1]
            kv, k_pe = torch.split(mla.wkv_a(xb), [mla.kv_lora_rank, mla.qk_rope_head_dim], dim=-1)
            mla.kv_cache[:1, s0:s1] = mla.kv_norm(kv)
            mla.pe_cache[:1, s0:s1] = apply_rotary_emb(k_pe.unsqueeze(2), f, interleaved=True).squeeze(2)
            self.write_index_keys(xb, s0)
        self.ref._filled = max(self.ref._filled, start + x.shape[1])

    @torch.no_grad()
    def forward_chunk(self, x: torch.Tensor, start: int, inject: torch.Tensor | None = None) -> LayerRun:
        """One chunk at ``start``. ``inject`` ([S, topk], SENTINEL-padded) replaces the indexer's selection."""
        mla, S = self.mla, x.shape[1]
        end = start + S
        f = self.freqs[start:end]
        qr, q_nope, q_pe, kv, k_pe = mla.latent_projections(x, f)
        mla.kv_cache[:1, start:end] = kv
        mla.pe_cache[:1, start:end] = k_pe.squeeze(2)
        if inject is None:
            indices = self._indexer_topk(x, qr, start)
        else:
            # Later chunks score against these keys, so the injected chunk still writes them.
            self.write_index_keys(x, start)
            indices = inject
        q = torch.cat([mla.absorb_query(q_nope), q_pe], dim=-1).transpose(1, 2)  # [1, H, S, 576]
        kvpe = torch.cat([mla.kv_cache[0, :end], mla.pe_cache[0, :end]], dim=-1)  # [end, 576]
        latent = torch.empty(1, q.shape[1], S, mla.kv_lora_rank, dtype=q.dtype)
        for b0 in range(0, S, ROW_BLOCK):
            b1 = min(S, b0 + ROW_BLOCK)
            blk = indices[b0:b1].view(1, 1, b1 - b0, -1)
            latent[:, :, b0:b1] = sparse_mla(q[:, :, b0:b1], kvpe, blk, mla.softmax_scale)
        out = self.ref.latent_attention_output(latent, x)
        self.ref._filled = max(self.ref._filled, end)
        return LayerRun(out, indices)

    def _indexer_topk(self, x, qr, start):
        """IndexerCPU.forward over row blocks: each block writes its keys, then scores against the prefix it may
        see. Slots the causal mask forced to -inf become SENTINEL, as the device top-k emits them."""
        idx, S = self.mla.indexer, x.shape[1]
        k = idx.index_topk
        rows = []
        for b0 in range(0, S, ROW_BLOCK):
            b1 = min(S, b0 + ROW_BLOCK)
            s0, s1 = start + b0, start + b1
            mask = torch.full((b1 - b0, s1), float("-inf")).triu_(s0 + 1)
            topk, _ = idx(x[:, b0:b1], qr[:, b0:b1], s0, self.freqs[s0:s1], mask)
            pad = torch.full((b1 - b0, k - topk.shape[-1]), SENTINEL, dtype=topk.dtype)
            rows.append(torch.cat([topk[0], pad], dim=1))
        top = torch.cat(rows)
        q = torch.arange(start, start + S).unsqueeze(1)
        return torch.where(top > q, torch.full_like(top, SENTINEL), top)

    def write_index_keys(self, x, start):
        idx = self.mla.indexer
        f = self.freqs[start : start + x.shape[1]]
        k = idx.k_norm(idx.wk(x.to(idx.wk.weight.dtype)))
        kr, kn = torch.split(k, [idx.rope_head_dim, idx.head_dim - idx.rope_head_dim], dim=-1)
        kr = apply_rotary_emb(kr.unsqueeze(2), f, interleaved=idx.rope_interleave).squeeze(2)
        idx.k_cache[:1, start : start + x.shape[1]] = torch.cat([kr, kn], dim=-1)


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))
