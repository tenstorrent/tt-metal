# SPDX-License-Identifier: Apache-2.0
"""Gemma4Core: the model on one Blackhole chip (doc/INTERFACE.md).

Decode: one fused program per layer (M-core weight engine, tt/decode_layer.py, plus the attention stage on the other
cores), the embedding gather fused into layer 0, and one LM-head program writing softcapped logits. Prefill:
tt/prefill.py.
"""
import math
import os

import torch

import ttnn

from .decode_layer import DecodeLayerM, MBuffers, l1_floor
from .kv_layout import KVLayout, allocate_shared_kv
from .weights import Gemma4Config, Gemma4Weights

DRAM = ttnn.DRAM_MEMORY_CONFIG


def th_for(B):
    """Activation tile height for a decode bucket (TH 1 is not supported by the compute path; measured)."""
    for th in (2, 4, 8, 16):
        if B <= th:
            return th
    raise ValueError(f"decode batch {B} > 16")


class Gemma4Core:
    vocab_size = 262144
    rows = 32
    decode_buckets = (1, 2, 4, 8, 16)

    def __init__(self, mesh_device, max_seq_len=262144, weights=None, attn_mode=None, load_prefill=True):
        self.dev = mesh_device
        self.max_seq_len = max_seq_len
        self.cfg = Gemma4Config.from_snapshot()
        self.w = weights or Gemma4Weights(mesh_device, self.cfg)
        self.n_layers = len(self.w.layers)
        # attention source in decode: "stage" (fused attention stage) or "dram" (fixed tensor, M-engine timing only)
        self.attn_mode = attn_mode or os.environ.get("GEMMA4_DECODE_ATTN", "stage")
        self.bufs = MBuffers.create(mesh_device)
        self.engines = {}  # th -> DecodeLayerM
        self.programs = {}  # th -> list of ProgramDescriptor (layers..., lm head)
        self.wv = {}  # (th, layer) -> norm weight tile tensor
        self.layout = None
        self.inputs = None
        self.attn_stage = None
        self.prefill_engine = None
        if load_prefill:
            from .prefill import Gemma4Prefill

            self.prefill_engine = Gemma4Prefill(mesh_device, self.w, self.cfg)

    # ---- sizes -------------------------------------------------------------------------------------------------
    # DRAM the model keeps besides the KV pool (the adapter sizes the pool from it before the core exists):
    # bfp8 layer weights 40 x 238.1 MB + 8 x 256.9 MB, bfp8 LM head 1.07 GB, bf16 embedding 2.01 GB, attention RoPE
    # tables (fp32 cos|sin rows, 1 KB per position per layer kind at 262144 positions) 0.54 GB, small tensors and
    # decode scratch 0.3 GB.
    # KV cache dtype: bf16 by default (CPU bit-exact simulation: bfp8 K/V is the largest single source of KL spikes);
    # GEMMA4_KV_DTYPE=bfp8 for the compressed cache.
    KV_DTYPE = ttnn.bfloat8_b if os.environ.get("GEMMA4_KV_DTYPE", "bf16") == "bfp8" else ttnn.bfloat16
    KV_TILE_BYTES = 1088 if KV_DTYPE == ttnn.bfloat8_b else 2048
    WEIGHT_DRAM_BYTES = int(40 * 238.1e6 + 8 * 256.9e6 + 1.0695e9 + 2.0133e9 + 0.537e9 + 0.3e9)

    @classmethod
    def weight_dram_bytes(cls):
        return cls.WEIGHT_DRAM_BYTES

    def decode_weight_bytes(self):
        """Bytes of weights each decode step reads: every layer matrix and the LM head at their stored dtype."""
        bpe = {ttnn.bfloat8_b: 1.0625, ttnn.bfloat4_b: 0.5625, ttnn.bfloat16: 2}
        n = 0
        for L in self.w.layers:
            for k in ("wq", "wk", "wv", "wo", "wg", "wu", "wd"):
                if k in L:
                    n += math.prod(L[k].shape) * bpe[L[k].dtype]
        return int(n + math.prod(self.w.lm_head.shape) * bpe[self.w.lm_head.dtype])

    # ---- KV ----------------------------------------------------------------------------------------------------
    def allocate_kv_cache(self, layout: KVLayout):
        self.layout = layout
        kv, self._kv_buffers = allocate_shared_kv(self.dev, layout, self.KV_DTYPE)
        self.kv = kv
        self.attn_stage = None  # rebuilt for the new layout
        self.programs.clear()
        return kv

    # ---- prefill -----------------------------------------------------------------------------------------------
    def prefill(self, tokens, starts, ends, page_tables, kv):
        # Decode keeps ~620 KB of L1 per core between its programs; prefill's ttnn ops need that L1 for their CBs.
        # Release it for the prefill and re-allocate at the same addresses (checked) for the decode traces.
        self.bufs.release()
        try:
            return self.prefill_engine.forward(tokens, starts, ends, page_tables, kv, self.layout)
        finally:
            self._restore_l1()

    def _restore_l1(self):
        self.bufs.restore(self.dev)
        if self.attn_stage is not None:
            self.attn_stage.arena = self.bufs.big  # its arena is bufs.big's range on the non-column cores
        self.programs.clear()  # cached descriptors hold the old buffer objects; traces keep the (same) addresses

    def warmup_prefill(self, kv):
        if hasattr(self.prefill_engine, "warmup"):
            self.bufs.release()
            try:
                self.prefill_engine.warmup(kv, self.layout)
            finally:
                self._restore_l1()

    # ---- decode ------------------------------------------------------------------------------------------------
    def decode_inputs(self, max_batch):
        if self.layout is None:
            raise RuntimeError("allocate_kv_cache must run before decode_inputs")

        def dev(t, dtype):
            return ttnn.from_torch(t, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev, memory_config=DRAM)

        self.inputs = dict(
            tokens=dev(torch.zeros(1, 1, 1, 32, dtype=torch.int32), ttnn.uint32),
            positions=dev(torch.full((32,), -1, dtype=torch.int32), ttnn.int32),
            page_tables=[
                dev(torch.zeros(32, g.table_width, dtype=torch.int32), ttnn.int32) for g in self.layout.groups
            ],
        )
        self.programs.clear()
        return self.inputs

    def _engine(self, th):
        if th not in self.engines:
            self.engines[th] = DecodeLayerM(self.dev, self.cfg, self.bufs, th=th)
        return self.engines[th]

    def _wv(self, th, i):
        if (th, i) not in self.wv:
            L = self.w.layers[i]
            self.wv[(th, i)] = self._engine(th).wv_tensor(L["post_attn"], L["post_ff"])
        return self.wv[(th, i)]

    def _attn_dram(self, th):
        key = ("attn_dram", th)
        if key not in self.wv:
            self.wv[key] = ttnn.from_torch(
                torch.zeros(th, 8192),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                tile=ttnn.Tile([th, 32]),
                device=self.dev,
            )
        return self.wv[key]

    def _qkv_scratch(self, th):
        key = ("qkv_scratch", th)
        if key not in self.wv:
            self.wv[key] = ttnn.from_torch(
                torch.zeros(th, 8704),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                tile=ttnn.Tile([th, 32]),
                device=self.dev,
            )
        return self.wv[key]

    def ts_tensor(self, i):
        key = ("ts", i)
        if key not in self.wv:
            self.wv[key] = ttnn.from_torch(
                torch.zeros(16, 512, dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.dev,
            )
        return self.wv[key]

    def _build(self, th, out):
        eng = self._engine(th)
        if self.attn_mode != "dram" and self.attn_stage is None:
            from .attn_stage import AttnStage

            self.attn_stage = AttnStage(self.dev, self.cfg, self.w, self.bufs, self.layout, self.max_seq_len)
        a_parts = {}
        if self.attn_mode != "dram":
            for i in range(self.n_layers):  # attention first: it may allocate L1 that bounds the weight ring
                a_parts[i] = self.attn_stage.build(i, th, self.kv, self.inputs)
        eng.set_l1_floor(l1_floor(self.dev, self.bufs.big.buffer_address()))
        progs = []
        carry = None
        for i in range(self.n_layers):
            L = self.w.layers[i]
            kw = dict(
                carry_in=carry,
                next_L=self.w.layers[i + 1] if i + 1 < self.n_layers else None,
                x_from_dram=2 if i == 0 else 0,
                x_dram=self.w.embed if i == 0 else None,
                tokens=self.inputs["tokens"] if i == 0 else None,
            )
            if os.environ.get("GEMMA4_TS"):  # per-layer wall-clock stamps of the M cores (profiling only)
                kw["ts"] = self.ts_tensor(i)
            if self.attn_mode == "dram":
                kern, cbs, sems = eng.build(
                    L,
                    i,
                    self._wv(th, i),
                    attn_from_dram=True,
                    attn_dram=self._attn_dram(th),
                    qkv_out=2,
                    dbg=self._qkv_scratch(th),
                    **kw,
                )
            else:
                a_kern, a_cbs, a_sems, qkv_table, units = a_parts[i]
                kern, cbs, sems = eng.build(
                    L, i, self._wv(th, i), qkv_out=1, qkv_table=qkv_table, attn_units=units, **kw
                )
                kern, cbs, sems = kern + a_kern, cbs + a_cbs, sems + a_sems
            carry = eng.carry_out
            progs.append(ttnn.ProgramDescriptor(kernels=kern, cbs=cbs, semaphores=sems))
        kern, cbs, sems = eng.build_lmhead(
            self.w.lm_head, out, ts=self.ts_tensor(48) if os.environ.get("GEMMA4_TS") else None
        )
        progs.append(ttnn.ProgramDescriptor(kernels=kern, cbs=cbs, semaphores=sems))
        return progs

    def decode_step(self, kv, B, out=None):
        """Logits [1, 1, 32, 262144] bf16 (softcapped) into `out` (rows >= B are not meaningful)."""
        th = th_for(B)
        if out is None:
            out = ttnn.from_torch(
                torch.zeros(1, 1, 32, self.vocab_size),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.dev,
                memory_config=DRAM,
            )
        key = (th, out.buffer_address())
        if key not in self.programs:
            self.programs[key] = self._build(th, out)
        io = [self.inputs["tokens"], out]
        for pd in self.programs[key]:
            ttnn.generic_op(io, pd)
        return out
