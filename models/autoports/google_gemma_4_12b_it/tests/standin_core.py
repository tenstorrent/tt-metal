# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Test fixture: a stand-in for ``tt/core.py:Gemma4Core`` built from plain ttnn ops.

It implements the core interface of ``doc/INTERFACE.md`` with two real-shaped layers of google/gemma-4-12B-it (one
sliding layer, one full layer, real weights from the snapshot) over the real paged KV layout vLLM produces (shared
HMA buffers, per-group page tables, sliding window 1024), plus the real embedding and tied LM head with softcap. It
exists only so the generator, the vLLM adapter and the server tooling can be exercised end to end before the fused
core lands. It is never served as the model: its output is not Gemma 4 (2 of 48 layers, no RoPE, unscaled norms).

Deviations a reader must know: no RoPE (positions still drive cache writes, masks and the sliding window), the full
layer's V is its raw K projection (k_eq_v without the V norm), prefill recomputes from ``start`` rounded down to 128 so
cache writes stay tile and block aligned (exact recomputation of positions the cache already holds).
"""

from __future__ import annotations

import math
import os

import torch

import ttnn
from models.autoports.google_gemma_4_12b_it.tt.kv_layout import (
    FULL_KV,
    SLIDING_KV,
    SLIDING_WINDOW,
    KVLayout,
    allocate_shared_kv,
    layer_kind,
)

SNAPSHOT = os.environ.get(
    "GEMMA4_SNAPSHOT",
    "/home/ttuser/bringup-gemma4-12b-p150/hf/hub/models--google--gemma-4-12B-it/snapshots/"
    "43c9d014b231474fa7212dbb48a762566c2b255d",
)
HIDDEN = 3840
FFN = 15360
N_Q = 16
VOCAB = 262144
SOFTCAP = 30.0
DRAM = ttnn.DRAM_MEMORY_CONFIG
ALIGN = 128  # prefill recompute alignment: lcm of the group block sizes and SDPA chunk sizes
PREFILL_CHUNK = 1024


CACHE_DIR = os.environ.get("GEMMA4_STANDIN_CACHE", "/home/ttuser/bringup-gemma4-12b-p150/work/tensor_cache/standin")


def _cache(name):
    return os.path.join(CACHE_DIR, name) if CACHE_DIR else None


def _load(names):
    from safetensors import safe_open

    with safe_open(os.path.join(SNAPSHOT, "model.safetensors"), "pt") as f:
        return {n: f.get_tensor(n) for n in names}


class Gemma4StandinCore:
    """Two-layer stand-in with the Gemma4Core interface (test fixture only)."""

    vocab_size = VOCAB
    rows = 32
    # bf16 embedding (2 GB) + bfp8 LM head (1.07 GB) + two layers (~0.4 GB); used by the adapter's KV pool sizing.
    WEIGHT_DRAM_BYTES = 3_600_000_000

    def __init__(self, mesh_device, max_seq_len=262144, layers=(0, 5), cache_dtype=ttnn.bfloat8_b):
        self.mesh = mesh_device
        self.max_seq_len = max_seq_len
        self.layers = list(layers)
        self.cache_dtype = cache_dtype
        self.prefill_qk = tuple(int(x) for x in os.environ.get("STANDIN_PREFILL_QK", "32,128").split(","))
        self.layout: KVLayout | None = None
        self.inputs = None
        self.grid = mesh_device.compute_with_storage_grid_size()
        self.compute = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, packer_l1_acc=True
        )
        p = "model.language_model."
        names = [p + "embed_tokens.weight", p + "norm.weight"]
        for i in self.layers:
            q = f"{p}layers.{i}."
            names += [
                q + n
                for n in (
                    "input_layernorm.weight",
                    "post_attention_layernorm.weight",
                    "pre_feedforward_layernorm.weight",
                    "post_feedforward_layernorm.weight",
                    "self_attn.q_proj.weight",
                    "self_attn.k_proj.weight",
                    "self_attn.o_proj.weight",
                    "mlp.gate_proj.weight",
                    "mlp.up_proj.weight",
                    "mlp.down_proj.weight",
                )
            ]
            if layer_kind(i) == "sliding":
                names.append(q + "self_attn.v_proj.weight")
        w = _load(names)
        emb = w[p + "embed_tokens.weight"]
        self.embed = ttnn.as_tensor(
            emb,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=DRAM,
            cache_file_name=_cache("embed_bf16_rm"),
        )
        # Tied LM head in column chunks so each matmul keeps a modest width.
        self.head_chunk = 32768
        self.head = [
            self._mat(emb[c : c + self.head_chunk].T.contiguous(), f"head_{c}")
            for c in range(0, VOCAB, self.head_chunk)
        ]
        self.final_norm = self._vec(w[p + "norm.weight"], "final_norm")
        self.w = {}
        for i in self.layers:
            q = f"{p}layers.{i}."
            kind = layer_kind(i)
            kq = w[q + "self_attn.k_proj.weight"]
            kv = kq if kind == "full" else w[q + "self_attn.v_proj.weight"]
            qkv = torch.cat([w[q + "self_attn.q_proj.weight"], kq, kv], 0).T.contiguous()
            self.w[i] = dict(
                kind=kind,
                ln_in=self._vec(w[q + "input_layernorm.weight"], f"l{i}_input_layernorm"),
                ln_post_attn=self._vec(w[q + "post_attention_layernorm.weight"], f"l{i}_post_attention_layernorm"),
                ln_pre_ffn=self._vec(w[q + "pre_feedforward_layernorm.weight"], f"l{i}_pre_feedforward_layernorm"),
                ln_post_ffn=self._vec(w[q + "post_feedforward_layernorm.weight"], f"l{i}_post_feedforward_layernorm"),
                qkv=self._mat(qkv, f"l{i}_qkv"),
                o=self._mat(w[q + "self_attn.o_proj.weight"].T.contiguous(), f"l{i}_o"),
                gate=self._mat(w[q + "mlp.gate_proj.weight"].T.contiguous(), f"l{i}_gate"),
                up=self._mat(w[q + "mlp.up_proj.weight"].T.contiguous(), f"l{i}_up"),
                down=self._mat(w[q + "mlp.down_proj.weight"].T.contiguous(), f"l{i}_down"),
            )
        del w, emb

    # ----------------------------------------------------------------- helpers
    def _vec(self, t, name):
        return ttnn.as_tensor(
            t.reshape(1, 1, -1, 32).float(),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh,
            memory_config=DRAM,
            cache_file_name=_cache(name),
        )

    def _mat(self, t, name):
        return ttnn.as_tensor(
            t,
            dtype=ttnn.bfloat8_b,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=DRAM,
            cache_file_name=_cache(name),
        )

    def _norm(self, x, weight):
        return ttnn.rms_norm(x, epsilon=1e-6, weight=weight, compute_kernel_config=self.compute)

    def _linear(self, x, w):
        return ttnn.linear(x, w, compute_kernel_config=self.compute, memory_config=DRAM)

    def _heads(self, i):
        return (N_Q,) + (FULL_KV if self.w[i]["kind"] == "full" else SLIDING_KV)

    def _window(self, i):
        return SLIDING_WINDOW if self.w[i]["kind"] == "sliding" else None

    def _mlp_block(self, h, lw):
        x = self._norm(h, lw["ln_pre_ffn"])
        g = ttnn.gelu(self._linear(x, lw["gate"]), fast_and_approximate_mode=True)
        f = self._linear(ttnn.mul(g, self._linear(x, lw["up"])), lw["down"])
        return ttnn.add(h, self._norm(f, lw["ln_post_ffn"]))

    def _head(self, h, out=None):
        x = self._norm(h, self.final_norm)
        parts = [ttnn.linear(x, w, compute_kernel_config=self.compute, memory_config=DRAM) for w in self.head]
        logits = ttnn.concat(parts, dim=-1, memory_config=DRAM)
        t = ttnn.tanh(ttnn.multiply(logits, 1.0 / SOFTCAP))
        if out is None:
            return ttnn.multiply(t, SOFTCAP)  # [1, 1, 32, V] bf16
        ttnn.multiply(t, SOFTCAP, output_tensor=out)
        return out

    # --------------------------------------------------------------- interface
    def allocate_kv_cache(self, layout: KVLayout):
        self.layout = layout
        kv, self._kv_buffers = allocate_shared_kv(self.mesh, layout, self.cache_dtype, layers=self.layers)
        return kv

    def decode_inputs(self, max_batch):
        if self.layout is None:
            raise RuntimeError("allocate_kv_cache must run before decode_inputs")

        def dev(t, dtype):
            return ttnn.from_torch(t, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh, memory_config=DRAM)

        self.inputs = dict(
            tokens=dev(torch.zeros(1, 1, 1, 32, dtype=torch.int32), ttnn.uint32),
            positions=dev(torch.full((32,), -1, dtype=torch.int32), ttnn.int32),
            page_tables=[
                dev(torch.zeros(32, g.table_width, dtype=torch.int32), ttnn.int32) for g in self.layout.groups
            ],
        )
        self.sdpa_decode_cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=self.grid, q_chunk_size=32, k_chunk_size=128, exp_approx_mode=False
        )
        return self.inputs

    def decode_step(self, kv, B, out=None):
        inp = self.inputs
        ids = ttnn.reshape(inp["tokens"], (1, 32))
        h = ttnn.embedding(ids, self.embed, layout=ttnn.TILE_LAYOUT, memory_config=DRAM)
        h = ttnn.multiply(ttnn.reshape(h, (1, 1, 32, HIDDEN)), math.sqrt(HIDDEN))
        for i in self.layers:
            lw = self.w[i]
            nq, nkv, d = self._heads(i)
            table = inp["page_tables"][self.layout.layer_group[i]]
            x = self._norm(h, lw["ln_in"])
            qkv = ttnn.to_memory_config(self._linear(x, lw["qkv"]), ttnn.L1_MEMORY_CONFIG)
            q, k, v = ttnn.experimental.nlp_create_qkv_heads_decode(
                qkv, num_heads=nq, num_kv_heads=nkv, memory_config=ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG
            )
            ttnn.experimental.paged_update_cache(kv[i][0], k, update_idxs_tensor=inp["positions"], page_table=table)
            ttnn.experimental.paged_update_cache(kv[i][1], v, update_idxs_tensor=inp["positions"], page_table=table)
            attn = ttnn.transformer.paged_scaled_dot_product_attention_decode(
                q,
                kv[i][0],
                kv[i][1],
                cur_pos_tensor=inp["positions"],
                page_table_tensor=table,
                scale=d**-0.5,
                sliding_window_size=self._window(i),
                program_config=self.sdpa_decode_cfg,
                compute_kernel_config=self.compute,
                memory_config=DRAM,
            )
            attn = ttnn.reshape(attn, (1, 1, 32, nq * d))  # [1, B, H, d] -> [1, 1, B, H*d]
            o = self._linear(attn, lw["o"])
            h = ttnn.add(h, self._norm(o, lw["ln_post_attn"]))
            h = self._mlp_block(h, lw)
        return self._head(h, out)

    def prefill(self, tokens, starts, ends, page_tables, kv):
        """Rows compute tokens[r, starts[r]:ends[r]] at absolute positions; last-token logits [1,1,32,V]."""
        rows = len(starts)
        lasts = []
        for r in range(rows):
            start, end = int(starts[r]), int(ends[r])
            astart = start - start % ALIGN
            tables = {}
            for g, grp in enumerate(self.layout.groups):
                t = torch.zeros(1, grp.table_width, dtype=torch.int32)
                src = page_tables[g][r]
                n = min(src.shape[0], grp.table_width)
                t[0, :n] = src[:n]
                tables[g] = t
            last = None
            for c0 in range(astart, end, PREFILL_CHUNK):
                c1 = min(end, c0 + PREFILL_CHUNK)
                last = self._prefill_chunk(tokens[r, c0:c1], c0, tables, kv, keep_last=(c1 == end))
            lasts.append(last)
        zero = (
            ttnn.zeros(
                (1, 1, 32 - rows, HIDDEN),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                memory_config=DRAM,
            )
            if rows < 32
            else None
        )
        h = ttnn.concat(lasts + ([zero] if zero is not None else []), dim=2, memory_config=DRAM)
        return self._head(h)

    def _prefill_chunk(self, ids, c0, tables, kv, keep_last):
        n = ids.shape[0]
        s = max(ALIGN, -(-n // ALIGN) * ALIGN)  # padded length bucket
        padded = torch.zeros(1, s, dtype=torch.int32)
        padded[0, :n] = ids.to(torch.int32)
        tt_ids = ttnn.from_torch(
            padded, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh, memory_config=DRAM
        )
        h = ttnn.embedding(tt_ids, self.embed, layout=ttnn.TILE_LAYOUT, memory_config=DRAM)
        h = ttnn.multiply(ttnn.reshape(h, (1, 1, s, HIDDEN)), math.sqrt(HIDDEN))
        for i in self.layers:
            lw = self.w[i]
            nq, nkv, d = self._heads(i)
            g = self.layout.layer_group[i]
            bs = self.layout.groups[g].block_size
            full_table = tables[g]
            # Pad the fill table so the padded tail [n, s) maps to real (or null) blocks.
            fill = full_table[:, c0 // bs :]
            need = -(-s // bs)
            if fill.shape[1] < need:
                fill = torch.nn.functional.pad(fill, (0, need - fill.shape[1]))
            fill_tt = ttnn.from_torch(
                fill, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh, memory_config=DRAM
            )
            table_tt = ttnn.from_torch(
                full_table, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh, memory_config=DRAM
            )
            x = self._norm(h, lw["ln_in"])
            q, k, v = ttnn.experimental.nlp_create_qkv_heads(
                self._linear(x, lw["qkv"]),
                num_heads=nq,
                num_kv_heads=nkv,
                transpose_k_heads=False,
                memory_config=DRAM,
            )
            ttnn.experimental.paged_fill_cache(kv[i][0], ttnn.typecast(k, self.cache_dtype), fill_tt, batch_idx=0)
            ttnn.experimental.paged_fill_cache(kv[i][1], ttnn.typecast(v, self.cache_dtype), fill_tt, batch_idx=0)
            attn = ttnn.transformer.chunked_scaled_dot_product_attention(
                q,
                kv[i][0],
                kv[i][1],
                table_tt,
                c0,
                scale=d**-0.5,
                sliding_window_size=self._window(i),
                program_config=ttnn.SDPAProgramConfig(
                    compute_with_storage_grid_size=self.grid,
                    q_chunk_size=self.prefill_qk[0],
                    k_chunk_size=self.prefill_qk[1],
                    exp_approx_mode=False,
                ),
                compute_kernel_config=self.compute,
            )
            attn = ttnn.experimental.nlp_concat_heads(attn, memory_config=DRAM)
            o = self._linear(attn, lw["o"])
            h = ttnn.add(h, self._norm(o, lw["ln_post_attn"]))
            h = self._mlp_block(h, lw)
        if not keep_last:
            return None
        return ttnn.slice(h, (0, 0, n - 1, 0), (1, 1, n, HIDDEN))
