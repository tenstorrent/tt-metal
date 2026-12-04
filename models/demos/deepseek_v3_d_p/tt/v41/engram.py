# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash Engram for the prefill (before layers 1 and 14), ``model.py`` ``Engram.forward``:

    kv          = wkv(rows)                     # rows: the 24 table rows x 256 of each position's n-grams, [S, 6144]
    key, value  = kv[:, :4 * D] (one key per hc copy), kv[:, 4 * D:]
    dot_c       = sum_d(h_c * q_w_c * k_w_c * key_c) * rstd(h_c) * rstd(key_c) / sqrt(D)     per hc copy c
    gate_c      = sigmoid(sign(dot_c) * sqrt(max(|dot_c|, 1e-6)))
    h_c        += gate_c * value

The hash and the table gather are host work (the tables are ~98 GB per layer): tt-blaze's ``EngramHost`` (the
checkpoint's own ``engram.py`` hashing) returns ``rows`` per position; they are uploaded per chunk, SP-sharded on S and
replicated over TP. The device does ``wkv`` and the gate. ``wkv``'s output columns are laid out per chip as
``[key_0 | key_1 | key_2 | key_3 | value]`` of that chip's D slice, so every key / value slice lines up with the
TP-sharded streams; the three per-(token, copy) sums (``h * w * key``, ``h^2``, ``key^2``) are TP partials, packed into
one fp32 [S_l, 32] row and finished by the one TP all-reduce (``tt/v4/hyper_connection.py``'s pattern).
"""

from __future__ import annotations

import os

import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tt.v4.hyper_connection import _TtHyperBase
from models.demos.deepseek_v3_d_p.tt.v4.trace_island import TraceIsland, copy_into

# DS41F-0119 (prefill bench 10-29: engram.dev = 129 ms of host issue per 8192 chunk): V41_PREFILL_ENGRAM_RM=1 uploads the
# [S, 6144] bf16 rows ROW_MAJOR and tilizes them on device, instead of the host tilize of ~100 MB per layer per chunk;
# bf16 tilize is a pure permutation, so the tensor is the same. V41_PREFILL_ENGRAM_RM_CHECK=N compares both on N uploads.
ENGRAM_RM = os.environ.get("V41_PREFILL_ENGRAM_RM", "0") == "1"
ENGRAM_RM_CHECK = [int(os.environ.get("V41_PREFILL_ENGRAM_RM_CHECK", "0"))]
# tt-blaze DS41F-0163 (TTFT, 11-19): V41_PREFILL_ENGRAM_ISLAND=1 replays ``forward`` (~70 eager ops: wkv, the 4 copies' dot / norm
# partials, the TP all-reduce, the gate) as a trace island on the island path -- a synced phase profile put its eager issue at
# ~28 ms per Engram layer per 4096 chunk (engram.dev 82 ms for 2 layers, of which the rows upload is ~12.5 ms each, host-40
# bench). The same ops on the same inputs: byte-identical by construction. Off = eager as before.
ENGRAM_ISLAND = os.environ.get("V41_PREFILL_ENGRAM_ISLAND", "0") == "1"
_JW_ENGRAM_TP_SPLIT = os.environ.get("V41_ENGRAM_TP_SPLIT", "0") == "1"  # jw: 1/tp of the rows per chip over PCIe
_JW_ENGRAM_CQ1 = os.environ.get("V41_ENGRAM_CQ1", "0") == "1"  # jw: rows upload on CQ1 (needs 2 CQs)

HC = 4
ROW = 32
DOT0, HSQ0, KSQ0 = 0, 4, 8  # columns of the partial-sum row


class V41PrefillEngram(_TtHyperBase):
    def __init__(self, device, cfg, layer: int, w: dict, *, sp_axis: int = 0, tp_axis: int = 1):
        D = int(cfg.dim)
        super().__init__(device, hidden=D, rms_eps=cfg.norm_eps, hc_eps=cfg.hc_eps, sp_axis=sp_axis, tp_axis=tp_axis)
        self.layer, self.D, self.eps = int(layer), D, float(cfg.norm_eps)
        tp = self.tp_factor
        D_l = D // tp
        self.D_l = D_l
        wkv = w["engram.wkv.weight"].float()  # [5 * D, K] (fp8 dequantised by V41Checkpoint)
        K = int(wkv.shape[1])
        self.K = K
        self._island = None
        if os.environ.get("V41_ENGRAM_FP8UP", "0") == "1":  # jw: the dequant's LUT, allocated before any capture
            from .jw_fp8deq import prepare

            prepare(device)
        assert wkv.shape[0] == (HC + 1) * D, wkv.shape
        # [K, 5, tp, D_l] -> [K, tp, 5, D_l]: chip t's columns are (key_0..key_3, value) of its D slice
        wt = wkv.t().reshape(K, HC + 1, tp, D_l).permute(0, 2, 1, 3).reshape(1, 1, K, tp * (HC + 1) * D_l)
        self.wkv = ttnn.from_torch(
            wt.contiguous(),
            device=device,
            dtype=ttnn.bfloat8_b,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=self._mesh_mapper(tp_dim=3),
        )
        qk = (w["engram.q_weight"].float() * w["engram.k_weight"].float()).reshape(HC, 1, 1, D)  # only the product
        self.qk = [self._const(qk[c].reshape(1, 1, 1, D), tp_dim=3) for c in range(HC)]
        # one-hot column selectors [D_l, 32] (the partial sums land in their own columns of one row)
        self.E = {}
        for c in range(3 * HC):
            e = torch.zeros(1, 1, D_l, ROW)
            e[..., c] = 1.0
            self.E[c] = self._const(e)
        # row -> per-copy columns 0..3: dot (identity on 0..3), mean h^2, mean key^2
        sel = lambda src, scale: torch.zeros(ROW, ROW).index_put_(  # noqa: E731
            (torch.arange(src, src + HC), torch.arange(HC)), torch.full((HC,), float(scale))
        )
        self.M_DOT = self._const(sel(DOT0, 1.0).view(1, 1, ROW, ROW))
        self.M_HSQ = self._const(sel(HSQ0, 1.0 / D).view(1, 1, ROW, ROW))
        self.M_KSQ = self._const(sel(KSQ0, 1.0 / D).view(1, 1, ROW, ROW))

    def _jw_upload_raw(self, rows, seq_pad: int, out=None):
        """jw V41_ENGRAM_FP8UP: RawRows (fp8 codes + e8m0 scale codes) -> the same bf16 TILE rows as the bf16 upload, half
        the PCIe bytes, dequantised exactly on device straight into ``out`` (the island's rows buffer) when given."""
        from .jw_fp8deq import dequant_

        S, K = rows.codes.shape
        if S == seq_pad:
            c, s = rows.codes.view(1, 1, S, K), rows.scales.view(1, 1, S, K // 32)
        else:
            c = torch.zeros(1, 1, seq_pad, K, dtype=torch.uint8)
            c[0, 0, :S] = rows.codes
            s = torch.full((1, 1, seq_pad, K // 32), 127, dtype=torch.uint8)
            s[0, 0, :S] = rows.scales
        mm = self._mesh_mapper(sp_dim=2)
        kw = dict(device=self.device, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                  mesh_mapper=mm)
        c_d = ttnn.from_torch(c, **kw)
        s_d = ttnn.from_torch(s, **kw)
        if out is None:
            out = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, int(c_d.shape[2]), K]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG
            )
        dequant_(c_d, s_d, out)
        out2 = None
        if os.environ.get("JW_FP8UP_CHECK", "0") == "1":
            out2 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, int(c_d.shape[2]), K]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                                  self.device, ttnn.DRAM_MEMORY_CONFIG)
            dequant_(c_d, s_d, out2)
            cb = [ttnn.to_torch(x) for x in ttnn.get_device_tensors(c_d)]
            exp_c = c.reshape(-1, K)
            cbad = [i for i, x in enumerate(cb) if not torch.equal(x.reshape(-1, K), exp_c[(i // 4) * x.shape[-2]:(i // 4 + 1) * x.shape[-2]])]
            logger.warning(f"[jw fp8up L{self.layer}] codes upload chips differing {cbad[:8]} ({len(cbad)}); c dtype {c_d.dtype} shape {tuple(cb[0].shape)} {cb[0].dtype}")
        ttnn.deallocate(c_d)
        ttnn.deallocate(s_d)
        if os.environ.get("JW_FP8UP_CHECK", "0") == "1":  # jw debug: the device dequant vs the bf16 upload of the same rows
            v = rows.codes.view(torch.float8_e4m3fn).to(torch.bfloat16)
            sc = rows.scales.view(torch.float8_e8m0fnu).to(torch.bfloat16)
            hb = (v.unflatten(-1, (-1, 32)) * sc.unsqueeze(-1)).flatten(-2).contiguous()
            ref = self.upload_rows(hb, seq_pad)
            a_ = [ttnn.to_torch(x) for x in ttnn.get_device_tensors(out)]
            b_ = [ttnn.to_torch(x) for x in ttnn.get_device_tensors(ref)]
            bad = [i for i, (x, y) in enumerate(zip(a_, b_)) if x.shape != y.shape or not torch.equal(x.view(torch.int16), y.view(torch.int16))]
            logger.warning(f"[jw fp8up L{self.layer}] out shape {tuple(a_[0].shape)} ref {tuple(b_[0].shape)} rows {tuple(rows.codes.shape)} "
                           f"pad {seq_pad}: chips differing {bad[:8]} ({len(bad)}/{len(a_)}); out is isl_rows {out is self.__dict__.get('_isl_rows')}")
            c_ = [ttnn.to_torch(x) for x in ttnn.get_device_tensors(out2)]
            for nm, xs in (("out", a_), ("fresh", c_)):
                x, y = xs[0].reshape(-1, K).view(torch.int16), b_[0].reshape(-1, K).view(torch.int16)
                eq = (x == y).float().mean().item()
                d = (x != y).nonzero()[:4].tolist()
                logger.warning(f"[jw fp8up L{self.layer}] chip0 {nm}: equal frac {eq:.4f} zero frac {(x == 0).float().mean().item():.3f} "
                               f"first diffs {[(r, k, hex(int(x[r, k]) & 0xFFFF), hex(int(y[r, k]) & 0xFFFF)) for r, k in d]}")
            ttnn.deallocate(out2)
            ttnn.deallocate(ref)
        return out

    def upload_rows(self, rows: torch.Tensor, seq_pad: int, out=None):
        """[S, 6144] host rows -> [1, 1, S_pad / sp, 6144] bf16 (SP-sharded on S, replicated over TP); pad rows are zero."""
        if not isinstance(rows, torch.Tensor):  # jw: RawRows (V41_ENGRAM_FP8UP)
            return self._jw_upload_raw(rows, seq_pad, out)
        S, K = rows.shape
        if S == seq_pad and rows.dtype == torch.bfloat16 and rows.is_contiguous():
            t = rows.view(
                1, 1, S, K
            )  # DS41F-0068: a full chunk needs no zero-filled copy (~100 MB written twice per layer)
        else:
            t = torch.zeros(1, 1, seq_pad, K, dtype=torch.bfloat16)
            t[0, 0, :S] = rows.to(torch.bfloat16)
        if ENGRAM_RM and _JW_ENGRAM_CQ1:
            # jw: the rows' host->device write on command queue 1 into a persistent buffer, so the PCIe transfer overlaps the
            # work queue 0 still has queued; queue 0 waits on the write's event right before the tilize (same bytes, same ops)
            host_t = ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._mesh_mapper(sp_dim=2))
            buf = self.__dict__.get("_jw_up_buf")
            if buf is None or tuple(buf.shape) != tuple(host_t.shape):
                buf = ttnn.allocate_tensor_on_device(
                    ttnn.Shape(list(host_t.shape)), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG
                )
                self._jw_up_buf = buf
                self._jw_op_event = None
            if self.__dict__.get("_jw_op_event") is not None:
                ttnn.wait_for_event(1, self._jw_op_event)  # queue 0 is done reading the previous chunk's rows
            ttnn.copy_host_to_device_tensor(host_t, buf, 1)
            ttnn.wait_for_event(0, ttnn.record_event(self.device, 1))
            out = ttnn.to_layout(buf, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            self._jw_op_event = ttnn.record_event(self.device, 0)
            return out
        if _JW_ENGRAM_TP_SPLIT and self.tp_factor > 1 and K % (32 * self.tp_factor) == 0:
            # jw: upload each TP chip only its quarter of the 6144 columns (the replicated upload pushes every SP shard over PCIe
            # tp times), then put the full rows back together on device with a TP all-gather. Pure data movement: same bytes.
            rm = ttnn.from_torch(
                t,
                device=self.device,
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=self._mesh_mapper(sp_dim=2, tp_dim=3),
            )
            part = ttnn.to_layout(rm, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(rm)
            out = ttnn.empty(
                [1, 1, int(part.shape[2]), K], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            ttnn.experimental.high_bw_all_gather(
                part, dim=3, output_tensor=out, num_links=self.ccl_num_links, cluster_axis=self.tp_axis
            )
            ttnn.deallocate(part)
            return out
        if ENGRAM_RM:
            rm = ttnn.from_torch(
                t,
                device=self.device,
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=self._mesh_mapper(sp_dim=2),
            )
            out = ttnn.to_layout(rm, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(rm)
            if ENGRAM_RM_CHECK[0] > 0:
                ENGRAM_RM_CHECK[0] -= 1
                ref = ttnn.from_torch(
                    t,
                    device=self.device,
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=self._mesh_mapper(sp_dim=2),
                )
                a = [ttnn.to_torch(x) for x in ttnn.get_device_tensors(out)]
                b = [ttnn.to_torch(x) for x in ttnn.get_device_tensors(ref)]
                same = all(
                    x.shape == y.shape and torch.equal(x.view(torch.int16), y.view(torch.int16)) for x, y in zip(a, b)
                )
                ttnn.deallocate(ref)
                logger.warning(
                    f"[v41 engram L{self.layer}] ENGRAM_RM_CHECK: device-tilized rows {'BIT-IDENTICAL' if same else 'DIFFER'} to "
                    f"the host-tilized upload on {len(a)} chips (shape {tuple(a[0].shape)})"
                )
            return out
        return ttnn.from_torch(
            t,
            device=self.device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=self._mesh_mapper(sp_dim=2),
        )

    def enable_island(self, streams: list, chunk_tokens: int) -> list:
        """V41_PREFILL_ENGRAM_ISLAND: capture ``forward`` once on persistent inputs -- clones of the stream templates and a rows
        buffer of the upload's layout (``upload_rows`` of zeros) -- and return its persistent outputs (the next block's capture
        template). Call after the eager warm-up built every program (``V41Prefill.enable_islands``)."""
        assert self._island is None, f"Engram L{self.layer} island already captured"
        self._isl_in = [ttnn.clone(t) for t in streams]
        self._isl_rows = self.upload_rows(
            torch.zeros(int(chunk_tokens), self.K, dtype=torch.bfloat16), int(chunk_tokens)
        )
        isl = TraceIsland(
            self.device,
            lambda *a: self.forward(list(a[:HC]), a[HC]),
            self._isl_in + [self._isl_rows],
            name=f"v41.engram.L{self.layer}",
        )
        out = list(isl.capture())
        self._island = isl
        return out

    def forward_island(self, streams: list, rows_dev) -> list:
        """``forward`` on the captured island: the inputs copied in, the island replayed (non-blocking). The outputs are the
        island's persistent buffers: the caller must not free them (the next block copies them in before its own replay).
        """
        for dst, src in zip(self._isl_in, streams):
            copy_into(dst, src)
        if rows_dev is not self._isl_rows:  # jw: the fp8 upload writes the island's rows buffer directly
            copy_into(self._isl_rows, rows_dev)
        return list(self._island.replay())

    def forward(self, streams: list, rows_dev) -> list:
        assert len(streams) == HC
        D_l = self.D_l
        S_l = int(streams[0].shape[2])
        kv = ttnn.linear(rows_dev, self.wkv, memory_config=self.memory_config)  # [1, 1, S_l, 5 * D_l]
        kvf = ttnn.typecast(kv, ttnn.float32)
        ttnn.deallocate(kv)
        key = [ttnn.slice(kvf, [0, 0, 0, c * D_l], [1, 1, S_l, (c + 1) * D_l]) for c in range(HC)]
        value = ttnn.slice(kvf, [0, 0, 0, HC * D_l], [1, 1, S_l, (HC + 1) * D_l])
        xf = [ttnn.typecast(x, ttnn.float32) for x in streams]
        part = None
        for c in range(HC):
            terms = (
                (ttnn.multiply(ttnn.multiply(xf[c], self.qk[c]), key[c]), DOT0 + c),
                (ttnn.multiply(xf[c], xf[c]), HSQ0 + c),
                (ttnn.multiply(key[c], key[c]), KSQ0 + c),
            )
            for t, col in terms:
                p = self._mm(t, self.E[col])
                ttnn.deallocate(t)
                part = p if part is None else ttnn.add(part, p)
        row = self._tp_all_reduce(part)  # [1, 1, S_l, 32] fp32 full sums
        dot = self._mm(row, self.M_DOT)
        rstd = ttnn.multiply(
            ttnn.rsqrt(ttnn.add(self._mm(row, self.M_HSQ), self.eps)),
            ttnn.rsqrt(ttnn.add(self._mm(row, self.M_KSQ), self.eps)),
        )
        dot = ttnn.multiply(ttnn.multiply(dot, rstd), self.D**-0.5)
        signed = ttnn.multiply(ttnn.sign(dot), ttnn.sqrt(ttnn.clamp(ttnn.abs(dot), min=1e-6)))
        gate = ttnn.sigmoid(signed)
        out = []
        for c in range(HC):
            o = ttnn.add(xf[c], ttnn.multiply(value, self._col(gate, c)))
            out.append(ttnn.typecast(o, streams[c].dtype))
            ttnn.deallocate(o)
        for t in xf + key + [value, kvf]:
            ttnn.deallocate(t)
        return out
