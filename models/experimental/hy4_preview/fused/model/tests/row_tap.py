# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Debug only: a few rows of the prefill stack's activations at every sublayer boundary, read back to the host.

``RowTap(mesh_device, rows, layers, out_dir)`` around an EAGER pass (not traced: it reads back inside the pass) wraps
TtPrefillBlock / TtMoe / the MoE gate for the pass and, for each layer in ``layers`` that runs whole (not kv-only),
saves ``row_tap_L{layer}_s{start}.pt``: a dict of host tensors, one row per entry of ``rows`` (positions within the chunk):

  attn_streams_in [N, n, H] fp32 (the streams entering the layer), attn_y [N, H] (the attention sublayer's input,
  sum_i pre_i x_i, BF16), attn_post [N, n], attn_out [N, H] (the attention block's output, o_proj included),
  attn_streams_out [N, n, H]; ffn_y, ffn_post, moe_in [N, H] (the FFN norm's output), gate_logits [N, E] (the
  router's matmul output, before its activation), gate_weights [N, k], gate_experts [N, k], shared_out [N, H],
  routed_out [N, H], ffn_out [N, H] (what the FFN site's hc_post receives), ffn_streams_out [N, n, H].

Rows are read per chip from the shards that hold them (sequence over mesh axis 0 in contiguous blocks of S / 8
within the chunk, the hidden over axis 1), so nothing is gathered on the device. Off unless a test builds one; the
stack's code is not changed (its methods are wrapped for the duration of the ``with`` and put back after).
"""

from __future__ import annotations

from pathlib import Path

import torch

import ttnn


class _Tapped:
    """Stands in for a MoE sub-module for one call: calls it, reads its output's rows; attributes go to the module."""

    def __init__(self, tap, inner, key):
        object.__setattr__(self, "_tap", tap)
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_key", key)

    def __call__(self, *args, **kwargs):
        out = self._inner(*args, **kwargs)
        self._tap.put(self._key, out, "hidden")
        return out

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __setattr__(self, name, value):
        setattr(self._inner, name, value)


class RowTap:
    def __init__(self, mesh_device, rows, layers, out_dir, n_streams: int = 4, start: int = 0):
        self.mesh = mesh_device
        self.start = int(start)  # the chunk's first position: files and the saved row list carry global positions
        self.rows = [int(r) for r in rows]
        self.layers = {int(v) for v in layers}
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.n = n_streams
        self.cur = None  # (layer, block) of the block running now, when tapped
        self.rec = {}

    # ------------------------------------------------------------------------------------------ read-back
    def _shards(self, t):
        ttnn.synchronize_device(self.mesh)
        return ttnn.get_device_tensors(t)

    def read(self, t, kind: str) -> torch.Tensor:
        """kind: "hidden" (last dim sharded over axis 1), "streams" (packed n streams, each sharded over axis 1),
        "rep" (replicated over axis 1). Rows: the leading dims flattened, sharded over axis 0."""
        shards = self._shards(t)
        R, C = tuple(self.mesh.shape)
        cache = {}

        def shard(r, c):
            if (r, c) not in cache:
                s = ttnn.to_torch(shards[r * C + c])
                cache[(r, c)] = s.reshape(-1, s.shape[-1])
            return cache[(r, c)]

        per = shard(0, 0).shape[0]
        out = []
        for row in self.rows:
            r, local = divmod(row, per)
            if kind == "rep":
                out.append(shard(r, 0)[local].clone())
            elif kind == "hidden":
                out.append(torch.cat([shard(r, c)[local] for c in range(C)]).clone())
            else:  # streams: per chip [n * H/C], stream-major within the chip
                out.append(torch.cat([shard(r, c)[local].reshape(self.n, -1) for c in range(C)], dim=-1).clone())
        res = torch.stack(out)
        return res.float() if res.is_floating_point() else res.to(torch.int64)

    def put(self, key, t, kind):
        self.rec.setdefault(self.cur[0], {})[key] = self.read(t, kind)

    # --------------------------------------------------------------------------------------------- hooks
    def __enter__(self):
        from models.demos.deepseek_v3_d_p.tt.moe.tt_moe import TtMoe
        from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import TtMoEGatePrefill
        from models.demos.deepseek_v3_d_p.tt.tt_prefill_block import TtPrefillBlock

        tap = self
        self.saved = [
            (TtPrefillBlock, "forward", TtPrefillBlock.__dict__["forward"]),
            (TtPrefillBlock, "_ihc_pre", TtPrefillBlock.__dict__["_ihc_pre"]),
            (TtPrefillBlock, "_ihc_post", TtPrefillBlock.__dict__["_ihc_post"]),
            (TtMoe, "forward", TtMoe.__dict__["forward"]),
            (TtMoEGatePrefill, "forward", TtMoEGatePrefill.__dict__["forward"]),
        ]
        block_fwd, pre, post = TtPrefillBlock.forward, TtPrefillBlock._ihc_pre, TtPrefillBlock._ihc_post
        moe_fwd, gate_fwd = TtMoe.forward, TtMoEGatePrefill.forward

        def site(wrap):
            if tap.cur is None:
                return None
            blk = tap.cur[1]
            return "attn" if wrap is blk.ihc_attn else ("ffn" if wrap is blk.ihc_ffn else None)

        def forward(block, x, *args, **kwargs):
            layer = int(block.mla.layer_idx)
            whole = not (block.kv_only or kwargs.get("force_kv_only", False))
            tap.cur = (layer, block) if (layer in tap.layers and whole and block.ihc) else None
            try:
                return block_fwd(block, x, *args, **kwargs)
            finally:
                if tap.cur is not None:
                    rec = tap.rec.pop(layer, {})
                    rec["rows"] = torch.tensor([tap.start + r for r in tap.rows])
                    torch.save(rec, tap.out / f"row_tap_L{layer}_s{tap.start}.pt")
                tap.cur = None

        def ihc_pre(wrap, streams):
            s = site(wrap)
            if s == "attn":
                tap.put("attn_streams_in", streams, "streams")
            y, p = pre(wrap, streams)
            if s is not None:
                tap.put(f"{s}_y", y, "hidden")
                tap.put(f"{s}_post", p, "rep")
            return y, p

        def ihc_post(wrap, sublayer_out, streams, p, free_streams):
            s = site(wrap)
            if s is not None:
                tap.put(f"{s}_out", sublayer_out, "hidden")
            new = post(wrap, sublayer_out, streams, p, free_streams)
            if s is not None:
                tap.put(f"{s}_streams_out", new, "streams")
            return new

        def moe_forward(moe, x, *args, **kwargs):
            if tap.cur is None:
                return moe_fwd(moe, x, *args, **kwargs)
            tap.put("moe_in", x, "hidden")
            swapped = {}
            for name, key in (("shared_expert", "shared_out"), ("hy4_sliced", "routed_out")):
                mod = getattr(moe, name, None)
                if mod is not None:
                    swapped[name] = mod
                    setattr(moe, name, _Tapped(tap, mod, key))
            try:
                return moe_fwd(moe, x, *args, **kwargs)
            finally:
                for name, mod in swapped.items():
                    setattr(moe, name, mod)

        def gate_forward(gate, x, *args, **kwargs):
            scores, indices, logits = gate_fwd(gate, x, *args, **kwargs)
            if tap.cur is not None:
                tap.put("gate_weights", scores, "rep")
                tap.put("gate_experts", indices, "rep")
                tap.put("gate_logits", logits, "rep")
            return scores, indices, logits

        TtPrefillBlock.forward = forward
        TtPrefillBlock._ihc_pre = staticmethod(ihc_pre)
        TtPrefillBlock._ihc_post = staticmethod(ihc_post)
        TtMoe.forward = moe_forward
        TtMoEGatePrefill.forward = gate_forward
        return self

    def __exit__(self, *exc):
        for cls, name, orig in self.saved:
            setattr(cls, name, orig)
        return False
