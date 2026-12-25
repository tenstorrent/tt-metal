# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Fast vision tower: the function of tt/vision/vision_model.py with block-float weights and fused ops.

  embed   pixels (one temporal frame, see below) @ W + b + position embedding
  block   ttnn.layer_norm -> qkv matmul -> 2D RoPE -> one SDPA -> proj; ttnn.layer_norm -> fc1 + gelu_tanh -> fc2
  merger  ttnn.layer_norm -> [N / 4, 3072] -> fc1 + gelu -> fc2

Differences from the functional tower that do not change the math:
  - A still image repeats its frame along the temporal axis of the patch (t == 1), so the patch embed takes one
    frame (768 values) and the sum of the two frames' weights. `HostPixels.check` checks that the frames are equal.
Images of one call with the same grid run as one batch [B, 1, S, 768]; other calls run one image after the other.

Images of at most `exact_patches` patches go through the functional tower: they have few tokens per band, so the
errors of single tokens do not average out in the pooled vectors, and they cost little.

Everything in `FastVisionInputs` except `pixels` depends on the image grids only.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import torch

import ttnn
from models.demos.pplx_embed_v2_context.tt.config import TILE
from models.demos.pplx_embed_v2_context.tt.mm_config import prefill_linear_kwargs
from models.demos.pplx_embed_v2_context.tt.vision.config import VisionConfig
from models.demos.pplx_embed_v2_context.tt.vision import attention_ring as ring_op
from models.demos.pplx_embed_v2_context.tt.vision.gelu_lut import gelu_lut
from models.demos.pplx_embed_v2_context.tt.vision.global_attention import (
    global_attention,
    ring_supported,
    rope_attention,
    supported,
)
from models.demos.pplx_embed_v2_context.tt.vision.heads_rope import heads_rope, rope_table
from models.demos.pplx_embed_v2_context.tt.vision.inputs import (
    KEY_PAD_BIAS,
    Segment,
    VisionInputs,
    bilinear_indices_and_weights,
    build_vision_inputs,
    plan_segments,
    rotary_positions,
)
from models.demos.pplx_embed_v2_context.tt.vision import join_rows, merge_rows
from models.demos.pplx_embed_v2_context.tt.vision.ln_split import layer_norm, residual_buffer
from models.demos.pplx_embed_v2_context.tt.vision.mlp_ring import mlp_ring, mlp_ring_weights, ones_tiles, preload
from models.demos.pplx_embed_v2_context.tt.vision.position import rotary_tables
from models.demos.pplx_embed_v2_context.tt.vision.tilize_pieces import tilize_pieces

PIECES = int(os.environ.get("PPLX_IMAGE_PIECES", "8"))  # pieces the pixels of a pass are uploaded in
MERGER_ROWS = 16384  # packed rows whose joined patches fit in L1
BYTE_PIXELS = os.environ.get("PPLX_IMAGE_BYTES", "1") == "1"  # 8-bit pixels are uploaded as uint8
PAIRED_READS = os.environ.get("PPLX_IMAGE_PAIRED", "1") == "1"  # see HostPixels._convert
MIN_PIECE_ROWS = 256
CHECK_ROWS = 64
# Conversions that overlap the device run in blocks of this many rows (30720 values), which torch does not split over its
# threads: on a busy host every parallel region can wait for a thread that is not scheduled, a single thread cannot.
SERIAL_ROWS = int(os.environ.get("PPLX_IMAGE_SERIAL_ROWS", "40"))
MERGE_L1_ROWS = 9216  # token + image rows up to which the merge works in L1

_FID = {
    "lofi": ttnn.MathFidelity.LoFi,
    "hifi2": ttnn.MathFidelity.HiFi2,
    "hifi3": ttnn.MathFidelity.HiFi3,
    "hifi4": ttnn.MathFidelity.HiFi4,
}
_DT = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b, "fp32": ttnn.float32}


def round_significant(w: torch.Tensor, bits: int = 5) -> torch.Tensor:
    """w rounded to nearest at `bits` significant bits. A LoFi matmul reads only that much of its second operand and
    drops the rest, a bias toward zero of about 2 % per weight; weights rounded first pass through unchanged."""
    m, e = torch.frexp(w)
    return torch.ldexp(torch.round(m * 2**bits) / 2**bits, e)


def _env(name: str, default):
    v = os.environ.get("PPLX_V_" + name.upper())
    return default if v is None else type(default)(v)


@dataclass
class FastVisionSettings:
    """Dtypes and fidelities; every field can be overridden with PPLX_V_<FIELD> for A/B runs."""

    weight: str = "bf8"
    qkv_fid: str = "lofi"
    proj_fid: str = "lofi"
    fc1_fid: str = "lofi"
    fc2_fid: str = "lofi"
    sdpa_fid: str = "lofi"
    qkv_out: str = "bf8"  # output of the qkv projection
    qkv_dtype: str = "bf8"  # q, k, v into SDPA
    hidden: str = "bf8"  # gelu output
    branch: str = "bf16"  # attention / MLP branch outputs
    normed: str = "bf16"  # layer norm outputs
    mm: str = "2d"  # 2d (ttnn.linear, 2D multicast) | min (minimal_matmul)
    lofi_round: int = 1  # weights of LoFi matmuls rounded to the 5 significant bits LoFi reads (it truncates)
    mm_l1: int = 1_050_000  # circular buffer bytes per core of a 2d matmul (the activations share L1)
    mm_fp32: int = 1  # fp32 dest accumulation in the matmuls
    gelu: str = "table"  # table (gelu_lut.py) | tanh (accurate, fused in fc1) | lut (ttnn fast gelu, fused in fc1)
    mlp: str = "ring"  # ring (mlp_ring.py: MLP and residual add in one op) | ops
    patch_fid: str = "lofi"  # patch embedding
    patch_w: str = "bf8"
    outer_fp32: int = 1  # fp32 dest accumulation in the matmuls of the patch embedding and the merger
    merger_hidden: str = "bf8"  # merger activations between its two matmuls
    join: int = 1  # 1: the merger joins 4 patches with join_rows, 0: untilize, reshape, tilize
    attn_in: str = "bf16"  # normalized input of attention_ring; bf8 costs too much accuracy on some images
    mlp_in: str = "bf8"  # normalized input of mlp_ring
    mlp_bf16_blocks: str = "0-5-11"  # blocks that keep bf16 there: the values of 5 and 11 have large outliers
    merge_passes: int = 1  # 1: one merger for the passes of up to MERGER_ROWS packed rows
    merge_op: int = 1  # 1: vision rows into the token embeddings with merge_rows, 0: untilize, concat, embedding
    merger_fid: str = "lofi"
    merger_gelu: str = "table"  # exact (ttnn.gelu) | table (gelu_lut.py)
    preload: int = 1  # 1: the norm before mlp_ring loads its first weight
    # block (attention_ring: projections, rotary, attention in one op) | ring (rope_attention) | own (global_attention) | ttnn;
    # the next one where one does not apply
    sdpa: str = "block"
    rot_dtype: str = "bf8"  # rotary table
    rot_l1: int = 1  # copy of the rotary table in L1 during a pass
    sdpa_first: int = 1  # blocks below this one have scores far outside global_attention's range: attention_ring with row_max, or the ttnn op
    row_max: int = 0  # 0: the ttnn op there. 1 is faster but less accurate on some images (scanned handwriting: band cosine .981 against .993)
    q_chunk: int = 0  # 0: see _q_chunk
    k_chunk: int = 512
    exp_approx: int = 1
    exact_patches: int = 512  # images up to this size run on the functional tower
    batch_rows: int = 4096  # equal images run together up to this many packed rows
    l1_rows: int = 4608  # largest number of packed rows whose activations stay in L1

    def __post_init__(self):
        for k in self.__dataclass_fields__:
            setattr(self, k, _env(k, getattr(self, k)))


@dataclass(frozen=True)
class Pass:
    """Consecutive images of one grid that run through the tower together, or one image of the functional tower."""

    first: int  # first image
    count: int
    table: int  # index into pos / rot / mask_of; -1: image `first` runs on the functional tower


@dataclass
class FastVisionInputs:
    segments: tuple[Segment, ...]
    passes: tuple[Pass, ...]
    pixels: tuple[ttnn.Tensor, ...]  # uint8 or bf16 [1, 1, R, 768] ROW_MAJOR pieces of all fast passes, in order
    pieces: tuple[tuple[int, int], ...]  # per pass of the fast tower: (first piece, number of pieces)
    pos: tuple[ttnn.Tensor, ...]  # per table: position embedding [1, 1, count * S, 768] bf16
    rot: tuple[ttnn.Tensor, ...]  # per table: [1, 1, S, 128], see heads_rope.rope_table
    masks: tuple[ttnn.Tensor, ...]  # per table with padded rows: [1, 1, S, S] key bias
    mask_of: tuple[int, ...]  # per table: index into masks, or -1
    small: VisionInputs | None  # the images of the functional tower
    merge_idx: ttnn.Tensor  # uint32 [1, T]: packed text row -> row of [token embeddings | merged vision rows]

    @property
    def as_bytes(self) -> bool:
        return bool(self.pixels) and self.pixels[0].dtype == ttnn.uint8

    @property
    def fast_passes(self) -> list[Pass]:
        return [p for p in self.passes if p.table >= 0]

    def deallocate(self) -> None:
        for t in (*self.pixels, *self.pos, *self.rot, *self.masks, self.merge_idx):
            ttnn.deallocate(t)
        if self.small is not None:
            self.small.deallocate()


class HostPixels:
    """Processor output [sum n_i, C * T * P * P] -> per pass [1, 1, R, C * P * P] host tensors (frame 0 of the two equal
    frames of a still image). The buffers are kept between calls (fresh pages cost more than the conversion).

    The processor normalizes 8-bit pixels p to (p - 127.5) / 127.5. When all values are of that form (`check`), the
    pixels travel as uint8 and the device normalizes them again (tilize_pieces), else as bf16."""

    def __init__(self, cfg: VisionConfig):
        self.cfg = cfg
        self.views: dict = {}  # as_bytes -> (rows, torch buffer of one piece, the ttnn view of it)
        self.scratch = None  # fp32, one piece
        self.offset = torch.tensor(128.0)
        self.work = None  # see check

    def frames(self, pixel_values, segments, p: Pass):
        cfg = self.cfg
        n0 = sum(s.n for s in segments[: p.first])
        n = sum(s.n for s in segments[p.first : p.first + p.count])
        return pixel_values[n0 : n0 + n].view(n, cfg.in_channels, cfg.temporal_patch_size, cfg.patch_size**2)

    def check(self, pixel_values, segments, p: Pass) -> bool:
        """Raises if the two frames of an image differ. -> whether every pixel is a normalized 8-bit value (to 1e-3 of a
        step, below the resolution of bf16). One pass over the pixels in small blocks with numpy, which uses no threads:
        it runs beside the device, and on a busy host a thread team can wait long for one of its threads."""
        x = self.frames(pixel_values, segments, p).numpy()
        shape = (CHECK_ROWS, x.shape[1], x.shape[3])
        if self.work is None or self.work[0].shape != shape:
            self.work = np.empty(shape, np.float32), np.empty(shape, np.float32), np.empty(shape, bool)
        as_bytes = True
        for i in range(0, x.shape[0], CHECK_ROWS):
            a, b = x[i : i + CHECK_ROWS, :, 0], x[i : i + CHECK_ROWS, :, 1]
            u, q, ne = (w[: a.shape[0]] for w in self.work)
            if np.not_equal(a, b, out=ne).any():
                raise ValueError("the temporal frames of a still image must be equal")
            if as_bytes:
                np.multiply(a, np.float32(127.5), out=u)
                np.add(u, np.float32(127.5), out=u)
                np.rint(u, out=q)
                as_bytes = bool(q.min() >= 0 and q.max() <= 255)
                np.subtract(u, q, out=u)
                as_bytes = as_bytes and bool(u.max() <= 1e-3 and u.min() >= -1e-3)
        return as_bytes

    def piece_rows(self, rows: int) -> int:
        """Packed rows per uploaded piece of a pass."""
        return min(rows, max(MIN_PIECE_ROWS, -(-rows // (PIECES * TILE)) * TILE))

    def _convert(self, dst, pixel_values, row: int) -> None:
        """Rows [row, row + len(dst)) of the processor output -> dst [rows, C, P * P]."""
        cfg, rows, n = self.cfg, dst.shape[0], dst[0, 0].numel()
        run, chans = 1, rows * cfg.in_channels
        flat = pixel_values.view(-1)[row * cfg.in_channels * 2 * n :]
        if PAIRED_READS and chans % 2 == 0:
            # the two frames are equal (`check`), so every channel may come from either: taking frame 1 and frame 0 in
            # turns makes the values contiguous in pairs of channels, which wastes less of the CPU's prefetching
            run, flat = 2, flat[n:]
        src = flat.as_strided((chans // run, run * n), (2 * run * n, 1))
        dst = dst.view(src.shape)
        if dst.dtype == torch.uint8:  # truncation of p + 0.5
            y = self.scratch.view(-1)[: src.numel()].view(src.shape)
            torch.add(self.offset, src, alpha=127.5, out=y)
            dst.copy_(y)
        else:
            dst.copy_(src)

    def pieces(self, pixel_values, segments, p: Pass, as_bytes: bool, serial: bool = False):
        """Yields the host tensors [1, 1, R, C * P * P] of a pass one after the other, each converted when it is
        asked for, so the upload of one piece overlaps the conversion of the next. All are the same small buffer,
        which stays in the CPU caches: hand a tensor to `copy_host_to_device_tensor` / `to_device` (both have copied
        it into the command queue when they return) before asking for the next. serial: convert without torch's
        threads, for passes that have time (see SERIAL_ROWS)."""
        cfg, segs = self.cfg, segments[p.first : p.first + p.count]
        rows = sum(s.s_pad for s in segs)
        r = self.piece_rows(rows)
        first = sum(s.n for s in segments[: p.first])  # processor rows ahead of this pass
        if as_bytes not in self.views or self.views[as_bytes][0] != r:
            spec = ttnn.TensorSpec(
                ttnn.Shape([1, 1, r, cfg.in_channels * cfg.patch_size**2]),
                ttnn.uint8 if as_bytes else ttnn.bfloat16,
                ttnn.ROW_MAJOR_LAYOUT,
                ttnn.DRAM_MEMORY_CONFIG,
            )
            buf = torch.zeros(
                r, cfg.in_channels, cfg.patch_size**2, dtype=torch.uint8 if as_bytes else torch.bfloat16
            )
            self.views[as_bytes] = r, buf, ttnn.host_tensor_from_bytes(buf.view(torch.uint8).view(-1).numpy(), spec)
            self.scratch = torch.zeros(r, cfg.in_channels, cfg.patch_size**2)
        _, buf, host = self.views[as_bytes]
        blank = 128 if as_bytes else 0  # about 0 after the normalization
        for i in range(-(-rows // r)):
            a, b = i * r, (i + 1) * r  # packed rows of this piece
            src = dst = 0
            for s in segs:
                lo, hi = max(a, dst), min(b, dst + s.n)
                if lo < hi:
                    step = SERIAL_ROWS if serial else hi - lo
                    for c in range(lo, hi, step):
                        self._convert(buf[c - a : min(c + step, hi) - a], pixel_values, first + src + c - dst)
                lo, hi = max(a, dst + s.n), min(b, dst + s.s_pad)
                if lo < hi:  # padding rows: masked as keys and never read as image tokens
                    buf[lo - a : hi - a] = blank
                src, dst = src + s.n, dst + s.s_pad
            if dst < b:
                buf[max(dst - a, 0) :] = blank
            yield host


class FastVisionTower:
    def __init__(
        self,
        state: dict[str, torch.Tensor],
        cfg: VisionConfig,
        device,
        exact_tower,
        settings: FastVisionSettings | None = None,
    ):
        """state: vision tensors without the `visual.` prefix; exact_tower: the functional VisionModel
        (its position embedding runs once per grid; its blocks run for small images)."""
        self.cfg, self.device, self.exact = cfg, device, exact_tower
        self.pos_embed, self.max_patches = exact_tower.pos_embed, exact_tower.max_patches
        self.s = settings or FastVisionSettings()
        self.state = state
        self.w = None
        self.host_pixels = HostPixels(cfg)

    # ---- weights -------------------------------------------------------------------------------
    def _up(self, t, dtype, layout=ttnn.TILE_LAYOUT):
        return ttnn.from_torch(
            t.contiguous(), dtype=dtype, layout=layout, device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )

    def _fold(self, w, b, norm=None, repeat=1, fid=None):
        """[out, in] weight and bias as they go to the device. norm: name of the LayerNorm whose output feeds this projection;
        its scale and shift are folded in: (x g + c) W^T + b = x (W g)^T + (W c + b). repeat: the merger applies the
        768-wide norm before 4 patches are joined."""
        w, b = w.float(), b.float()
        if norm is not None:
            g, c = (self.state[f"{norm}.{k}"].float().repeat(repeat) for k in ("weight", "bias"))
            b = (b.double() + w.double() @ c.double()).float()
            w = w * g
        if fid == "lofi" and self.s.lofi_round:
            w = round_significant(w)
        return w, b

    def _linear(self, w, b, dtype, norm=None, repeat=1, fid=None):
        """[out, in] weight and bias -> device, see _fold."""
        w, b = self._fold(w, b, norm, repeat, fid)
        return (
            self._up(w.float().T.reshape(1, 1, w.shape[1], w.shape[0]), dtype),
            self._up(b.float().reshape(1, 1, 1, -1), ttnn.bfloat16),
        )

    def load_device_weights(self) -> None:
        if self.w is not None:
            return
        st, cfg, dt = self.state, self.cfg, _DT[self.s.weight]
        self.pos_embed.load_device_weights()
        hs = cfg.hidden_size
        pw = st["patch_embed.proj.weight"].float().reshape(hs, cfg.in_channels, cfg.temporal_patch_size, -1).sum(2)
        w = {
            "patch": self._linear(
                pw.reshape(hs, -1), st["patch_embed.proj.bias"], _DT[self.s.patch_w], fid=self.s.patch_fid
            )
        }
        for i in range(cfg.depth):
            p = f"blocks.{i}."
            w[i] = {
                "qkv": self._linear(
                    st[p + "attn.qkv.weight"], st[p + "attn.qkv.bias"], dt, p + "norm1", fid=self.s.qkv_fid
                ),
                "proj": self._linear(st[p + "attn.proj.weight"], st[p + "attn.proj.bias"], dt, fid=self.s.proj_fid),
                "fc1": self._linear(
                    st[p + "mlp.linear_fc1.weight"], st[p + "mlp.linear_fc1.bias"], dt, p + "norm2", fid=self.s.fc1_fid
                ),
                "fc2": self._linear(
                    st[p + "mlp.linear_fc2.weight"], st[p + "mlp.linear_fc2.bias"], dt, fid=self.s.fc2_fid
                ),
            }
            if self.s.sdpa == "block" and (i >= self.s.sdpa_first or self.s.row_max):
                w[i]["attn"] = ring_op.attention_ring_weights(
                    self.device,
                    *self._fold(st[p + "attn.qkv.weight"], st[p + "attn.qkv.bias"], p + "norm1", fid="lofi"),
                    *self._fold(st[p + "attn.proj.weight"], st[p + "attn.proj.bias"], fid="lofi"),
                    cfg.num_heads,
                )
            if self.s.mlp == "ring":
                w[i]["mlp"] = mlp_ring_weights(
                    self.device,
                    *self._fold(
                        st[p + "mlp.linear_fc1.weight"], st[p + "mlp.linear_fc1.bias"], p + "norm2", fid="lofi"
                    ),
                    *self._fold(st[p + "mlp.linear_fc2.weight"], st[p + "mlp.linear_fc2.bias"], fid="lofi"),
                )
        if self.s.mlp == "ring":
            w["ones"] = ones_tiles(self.device)
        w["m1"] = self._linear(
            st["merger.linear_fc1.weight"],
            st["merger.linear_fc1.bias"],
            dt,
            "merger.norm",
            cfg.merge_unit,
            fid=self.s.merger_fid,
        )
        w["m2"] = self._linear(st["merger.linear_fc2.weight"], st["merger.linear_fc2.bias"], dt, fid=self.s.merger_fid)
        self.w = w
        self.state = None

    # ---- grid tables (one-time per grid) -----------------------------------------------------------
    def is_small(self, seg: Segment) -> bool:
        return seg.n <= self.s.exact_patches

    def prepare_inputs(self, pixel_values: torch.Tensor, grid: torch.Tensor, merge_rows: torch.Tensor):
        """pixel_values: processor output; merge_rows: see FastVisionInputs.merge_idx."""
        self.load_device_weights()
        cfg = self.cfg
        segs = plan_segments(grid, cfg, self.max_patches)
        grids = [tuple(g) for g in grid.tolist()]
        small_ids = [i for i, x in enumerate(segs) if self.is_small(x)]
        small = None
        if small_ids:
            starts = [0]
            for x in segs:
                starts.append(starts[-1] + x.n)
            small = build_vision_inputs(
                self.device,
                torch.cat([pixel_values[starts[i] : starts[i + 1]] for i in small_ids]),
                grid[small_ids],
                cfg,
                self.max_patches,
                self.exact.rotary.config.max_side,
                pixel_dtype=self.exact.precision.patch_embed_input_dtype,
                always_bias=True,
            )
        passes, table_of = [], {}
        i = 0
        while i < len(segs):
            if i in small_ids:
                passes.append(Pass(i, 1, -1))
                i += 1
                continue
            most, k = max(1, self.s.batch_rows // segs[i].s_pad), 1
            while k < most and i + k < len(segs) and grids[i + k] == grids[i]:
                k += 1
            passes.append(Pass(i, k, table_of.setdefault((grids[i], k), len(table_of))))
            i += k
        pos, rots, masks, mask_of = [], [], [], []
        for (t, h, w), nb in table_of:
            s = next(x for x, g in zip(segs, grids) if g == (t, h, w))
            idx = torch.zeros(4, s.s_pad, dtype=torch.int32)
            wts = torch.zeros(4, s.s_pad)
            idx4, w4 = bilinear_indices_and_weights(cfg, t, h, w)
            idx[:, : s.n], wts[:, : s.n] = idx4.to(torch.int32), w4
            d_idx = [self._up(x.reshape(1, -1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT) for x in idx]
            d_w = [self._up(x.reshape(1, 1, -1, 1), ttnn.float32) for x in wts]
            pe = self.pos_embed(d_idx, d_w)
            pe16 = ttnn.typecast(pe, ttnn.bfloat16)
            for x in (*d_idx, *d_w, pe):
                ttnn.deallocate(x)
            if nb > 1:
                one = pe16
                pe16 = ttnn.concat([one] * nb, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                ttnn.deallocate(one)
            pos.append(pe16)
            tab = rotary_tables(cfg, max(h, w))
            r, c = rotary_positions(cfg, t, h, w)
            row, col = torch.zeros(s.s_pad, dtype=torch.long), torch.zeros(s.s_pad, dtype=torch.long)
            row[: s.n], col[: s.n] = r, c
            half = cfg.head_dim // 2
            x = [(tab[f"row_{kind}"][row] + tab[f"col_{kind}"][col])[:, :half] for kind in ("cos", "sin")]
            rots.append(self._up(rope_table(*x), _DT[self.s.rot_dtype]))
            if s.n < s.s_pad:
                m = torch.zeros(1, 1, 1, s.s_pad)
                m[..., s.n :] = KEY_PAD_BIAS
                mask_of.append(len(masks))
                masks.append(self._up(m.expand(1, 1, s.s_pad, s.s_pad), ttnn.bfloat4_b))
            else:
                mask_of.append(-1)
        fast = [p for p in passes if p.table >= 0]
        kinds = [self.host_pixels.check(pixel_values, segs, p) for p in fast]
        as_bytes = BYTE_PIXELS and all(kinds)
        pixels, pieces = [], []
        for p in fast:
            first = len(pixels)
            pixels += [
                ttnn.to_device(t, self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                for t in self.host_pixels.pieces(pixel_values, segs, p, as_bytes)
            ]
            pieces.append((first, len(pixels) - first))
        return FastVisionInputs(
            segs,
            tuple(passes),
            tuple(pixels),
            tuple(pieces),
            tuple(pos),
            tuple(rots),
            tuple(masks),
            tuple(mask_of),
            small,
            self._up(merge_rows.to(torch.int32).reshape(1, -1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
        )

    # ---- device forward ------------------------------------------------------------------------
    def _ckc(self, fid, fp32=True):
        return ttnn.WormholeComputeKernelConfig(
            math_fidelity=_FID[fid], math_approx_mode=False, fp32_dest_acc_en=bool(fp32), packer_l1_acc=True
        )

    def _mm(self, x, wb, fid, dtype, mem, act=None, fp32=None):
        """x [1, 1, M, K] -> [1, 1, M, N]"""
        fp32 = self.s.mm_fp32 if fp32 is None else fp32
        if self.s.mm == "2d" and act is None and x.shape[-2] <= self.s.l1_rows:
            kw = prefill_linear_kwargs(
                self.device,
                x.shape[-2],
                x.shape[-1],
                wb[0].shape[-1],
                w_dtype=wb[0].dtype,
                act_dtype=x.dtype,
                out_dtype=_DT[dtype],
                fidelity=fid,
                fp32_acc=bool(fp32),
                memory_config=mem,
                l1_budget=self.s.mm_l1,
            )
            return ttnn.linear(x, wb[0], bias=wb[1], **kw)
        return ttnn.experimental.minimal_matmul(
            x,
            wb[0],
            bias_tensor=wb[1],
            fused_activation=act,
            dtype=_DT[dtype],
            memory_config=mem,
            compute_kernel_config=self._ckc(fid, fp32),
        )

    def _ln(self, x, mem):
        """LayerNorm without its scale and shift (folded into the next projection, see _linear)."""
        y = ttnn.layer_norm(
            x, epsilon=self.cfg.layer_norm_eps, memory_config=mem, compute_kernel_config=self._ckc("hifi4")
        )
        if self.s.normed != "bf16":
            z = ttnn.typecast(y, _DT[self.s.normed], memory_config=mem)
            ttnn.deallocate(y)
            y = z
        return y

    def _q_chunk(self, b, s_pad, masked):
        """SDPA q chunk (4 to 16 tile rows) with the fewest rows on the busiest core; the largest of equals. At most 8 with
        a mask, whose blocks share L1."""
        g, st, heads = self.device.compute_with_storage_grid_size(), s_pad // TILE, b * self.cfg.num_heads
        if st <= 4:
            return s_pad
        cost = lambda t: -(-(-(-st // t) * heads) // (g.x * g.y)) * t  # noqa: E731
        return min(range(min(8 if masked else 16, st), 3, -1), key=cost) * TILE

    def _attn(self, i, h, w, b, s_pad, rot, mask, mem):
        s, c = self.s, self.cfg
        qkv = self._mm(h, w["qkv"], s.qkv_fid, s.qkv_out, mem)
        ttnn.deallocate(h)
        own = s.sdpa in ("block", "ring", "own") and i >= s.sdpa_first and mask is None and s.qkv_dtype == "bf8"
        if own and s.sdpa != "own" and s.qkv_out == "bf8" and ring_supported(self.device, qkv, b, c.num_heads):
            o = rope_attention(qkv, rot, b, c.num_heads, _DT[s.qkv_dtype], mem)
            ttnn.deallocate(qkv)
            return self._project(o, w, b * s_pad, mem)
        q, k, v = heads_rope(qkv, rot, b, c.num_heads, _DT[s.qkv_dtype], mem)
        ttnn.deallocate(qkv)
        if own and supported(q):
            o = global_attention(q, k, v, _DT[s.qkv_dtype], mem)
        else:
            o = self._ttnn_sdpa(q, k, v, b, s_pad, mask, mem)
        for t in (q, k, v):
            ttnn.deallocate(t)
        return self._project(o, w, b * s_pad, mem)

    def _project(self, o, w, rows, mem):
        s = self.s
        y = self._mm(ttnn.reshape(o, (1, 1, rows, self.cfg.hidden_size)), w["proj"], s.proj_fid, s.branch, mem)
        ttnn.deallocate(o)
        return y

    def _ttnn_sdpa(self, q, k, v, b, s_pad, mask, mem):
        s, grid = self.s, self.device.compute_with_storage_grid_size()
        return ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            is_causal=False,
            output_concat_heads=True,
            memory_config=mem,
            program_config=ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=grid,
                q_chunk_size=s.q_chunk or self._q_chunk(b, s_pad, mask is not None),
                k_chunk_size=min(s.k_chunk, s_pad),
                exp_approx_mode=bool(s.exp_approx),
            ),
            compute_kernel_config=self._ckc(s.sdpa_fid, False),
        )

    def _group(self, px, pos, rot, mask, b, merge=True):
        """px: the pieces of the pass's pixels. merge False: -> the normalized input of the merger, in DRAM"""
        s, c = self.s, self.cfg
        n = pos.shape[-2]
        s_pad = n // b
        mem = ttnn.L1_MEMORY_CONFIG if n <= s.l1_rows else ttnn.DRAM_MEMORY_CONFIG
        p = tilize_pieces(px, n, mem)
        e = self._mm(p, self.w["patch"], s.patch_fid, "bf16", mem, fp32=s.outer_fp32)
        ttnn.deallocate(p)
        if s.mlp == "ring" and n <= s.l1_rows:  # its buffers grow with the rows per core
            h = self._blocks_local(e, pos, rot, mask, b, mem, mem if merge else ttnn.DRAM_MEMORY_CONFIG)
            return self._merger([h], mem) if merge else h
        x = ttnn.add(e, pos, memory_config=mem)
        ttnn.deallocate(e)
        act = (
            None
            if s.gelu == "table"
            else ttnn.UnaryWithParam(ttnn.UnaryOpType.GELU if s.gelu == "lut" else ttnn.UnaryOpType.GELU_TANH, 1.0)
        )
        for i in range(c.depth):
            w = self.w[i]
            a = self._attn(i, self._ln(x, mem), w, b, s_pad, rot, mask, mem)
            x1 = ttnn.add(x, a, memory_config=mem, dtype=ttnn.bfloat16)
            ttnn.deallocate(a)
            ttnn.deallocate(x)
            h = self._ln(x1, mem)
            f = self._mm(h, w["fc1"], s.fc1_fid, s.hidden, mem, act)
            ttnn.deallocate(h)
            if s.gelu == "table":
                f0, f = f, gelu_lut(f, _DT[s.hidden], mem)
                ttnn.deallocate(f0)
            m = self._mm(f, w["fc2"], s.fc2_fid, s.branch, mem)
            ttnn.deallocate(f)
            x = ttnn.add(x1, m, memory_config=mem, dtype=ttnn.bfloat16)
            ttnn.deallocate(x1)
            ttnn.deallocate(m)
        h = self._ln(x, mem)
        ttnn.deallocate(x)
        return self._merger([h], mem) if merge else h

    def _blocks_local(self, e, pos, rot, mask, b, mem, out_mem):
        """The blocks with a core-local residual (ln_split.py): patch embedding -> normalized input of the merger"""
        c, shape = self.cfg, (e.shape[-2], self.cfg.hidden_size)
        eps = c.layer_norm_eps
        table = rot  # every core reads its rows of the rotary table in every block: from L1
        rot = ttnn.to_memory_config(table, mem) if mem is not ttnn.DRAM_MEMORY_CONFIG and self.s.rot_l1 else table
        r = residual_buffer(self.device, shape[0] // TILE, shape[1] // TILE)
        one_op = (
            b == 1 and mask is None and self.s.sdpa == "block" and ring_op.supported(self.device, *shape, c.num_heads)
        )
        # before the first norm: no hole below it later
        share = ring_op.share_buffer(self.device, shape[1], c.num_heads) if one_op and "attn" in self.w[0] else None
        loaded = False  # share holds the weight of the next block
        h = layer_norm(e, eps, shape, add=pos, out=r, memory_config=mem)
        ttnn.deallocate(e)
        for i in range(c.depth):
            local = one_op and "attn" in self.w[i]
            attn_in = _DT[self.s.attn_in] if local else ttnn.bfloat16
            mlp_in = _DT["bf16" if str(i) in self.s.mlp_bf16_blocks.split("-") else self.s.mlp_in]
            into = None
            if local and share is None:
                share = ring_op.share_buffer(self.device, shape[1], c.num_heads)
            if i:
                into = ring_op.input_target(self.device, shape, c.num_heads, attn_in, rot.dtype) if local else None
                h = layer_norm(r, eps, shape, memory_config=mem, dtype=attn_in, into=into)
            if local:
                a = ring_op.attention_ring(
                    h,
                    self.w[i]["attn"],
                    rot,
                    share,
                    loaded,
                    self.w[i + 1]["attn"] if i + 1 < c.depth else None,
                    shape=shape if into else None,
                    row_max=i < self.s.sdpa_first,
                )
                loaded = True
                ttnn.deallocate(h)
            else:
                a = self._attn(i, h, self.w[i], b, shape[0] // b, rot, mask, mem)
            pre = preload(self.device, shape[0] // TILE, self.w[i]["mlp"]) if self.s.preload else None
            h = layer_norm(r, eps, shape, add=a, memory_config=mem, preload=pre, dtype=mlp_in, local=local)
            ttnn.deallocate(a)
            r, old = mlp_ring(h, r, self.w[i]["mlp"], self.w["ones"], pre), r
            if pre is not None:
                ttnn.deallocate(pre.buffer)
            ttnn.deallocate(old)
            ttnn.deallocate(h)
        if rot is not table:
            ttnn.deallocate(rot)
        if share is not None:
            ttnn.deallocate(share)
        h = layer_norm(r, eps, shape, memory_config=out_mem)
        ttnn.deallocate(r)
        return h

    def _merger(self, hs, mem, out_mem=None):
        """Normalized [1, 1, n_i, 768] of one or more passes -> [1, 1, sum n_i / 4, 1024] in out_mem (None: mem). Frees them."""
        c = self.cfg
        if self.s.join and join_rows.supported(hs, c.merge_unit):
            ht = join_rows.join_rows(hs, c.merge_unit, mem)
            for h in hs:
                ttnn.deallocate(h)
        else:
            (h,) = hs
            n = h.shape[-2]
            hr = ttnn.to_layout(h, ttnn.ROW_MAJOR_LAYOUT, memory_config=mem)
            ttnn.deallocate(h)
            hm = ttnn.reshape(hr, (1, 1, n // 4, c.merged_dim), memory_config=mem)
            ht = ttnn.tilize_with_zero_padding(hm, memory_config=mem)
            ttnn.deallocate(hm)
        f0 = self._mm(ht, self.w["m1"], self.s.merger_fid, self.s.merger_hidden, mem, fp32=self.s.outer_fp32)
        ttnn.deallocate(ht)
        f = (
            gelu_lut(f0, _DT[self.s.merger_hidden], mem)
            if self.s.merger_gelu == "table"
            else ttnn.gelu(f0, fast_and_approximate_mode=False, memory_config=mem)
        )
        ttnn.deallocate(f0)
        out = self._mm(f, self.w["m2"], self.s.merger_fid, "bf16", out_mem or mem, fp32=self.s.outer_fp32)
        ttnn.deallocate(f)
        return out  # [1, 1, B * S / 4, 1024] bf16

    def forward(self, v: FastVisionInputs, before_pass=None) -> list[ttnn.Tensor]:
        """-> merged vision rows per pass, in packed order (bf16). before_pass() is called ahead of every pass of the
        fast tower but the first (the trace capture starts a new trace there)."""
        small = None
        if v.small is not None:
            m = self.exact(v.small)
            m16 = ttnn.typecast(m, ttnn.bfloat16)
            ttnn.deallocate(m)
            small = ttnn.to_layout(m16, ttnn.ROW_MAJOR_LAYOUT)
            ttnn.deallocate(m16)
        outs, k, n_small = [], 0, 0
        # the merger is one tile row per 128 packed rows: a single pass leaves many cores with less work than the busiest, so it
        # runs once for several passes
        together = self.s.merge_passes and self.s.join and v.small is None and len(v.passes) > 1
        held, held_rows = [], 0
        # the results of many passes would take the L1 the next ones need
        many = sum(v.pos[p.table].shape[-2] for p in v.passes if p.table >= 0) > MERGER_ROWS

        def flush():
            outs.append(self._merger(list(held), ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG if many else None))
            held.clear()

        for p in v.passes:
            if p.table < 0:
                sg = v.small.segments[n_small]
                n_small += 1
                if len(v.small.segments) == 1:  # a slice of all rows would alias `small`
                    outs.append(small)
                    small = None
                    continue
                outs.append(
                    ttnn.slice(small, (0, 0, sg.offset // 4, 0), (1, 1, (sg.offset + sg.s_pad) // 4, small.shape[-1]))
                )
                continue
            if k and before_pass is not None:
                before_pass()
            mask = v.masks[v.mask_of[p.table]] if v.mask_of[p.table] >= 0 else None
            first, count = v.pieces[k]
            args = v.pixels[first : first + count], v.pos[p.table], v.rot[p.table], mask, p.count
            k += 1
            if not together:
                outs.append(self._group(*args))
                continue
            rows = args[1].shape[-2]
            if held and held_rows + rows > MERGER_ROWS:
                flush()
                held_rows = 0
            held.append(self._group(*args, merge=False))
            held_rows += rows
        if held:
            flush()
        if small is not None:
            ttnn.deallocate(small)
        return outs

    def merge(self, embeds: ttnn.Tensor, image: list[ttnn.Tensor], v: FastVisionInputs, out_mem) -> ttnn.Tensor:
        """Token embeddings [1, 1, T, D] with the image-token rows replaced by merged vision rows. Frees both."""
        parts, width = [], embeds.shape[-1]
        rows = sum(t.shape[-2] for t in (embeds, *image))
        mem = ttnn.L1_MEMORY_CONFIG if rows <= MERGE_L1_ROWS else ttnn.DRAM_MEMORY_CONFIG
        n = v.merge_idx.shape[-1]
        # allocated ahead of the tables: they are freed below, the result stays while the text layers run
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, n, width]), embeds.dtype, ttnn.TILE_LAYOUT, self.device, out_mem
        )
        if self.s.merge_op and merge_rows.supported(embeds, image, v.merge_idx):
            merge_rows.merge_rows(embeds, image, v.merge_idx, out)
            for t in (embeds, *image):
                ttnn.deallocate(t)
            return ttnn.reshape(out, (1, 1, n, width))
        for t in (embeds, *image):
            if t.layout != ttnn.ROW_MAJOR_LAYOUT:
                tile, t = t, ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT, memory_config=mem)
                ttnn.deallocate(tile)
            parts.append(t)
        table = ttnn.concat(parts, dim=2, memory_config=mem)
        for t in parts:
            ttnn.deallocate(t)
        ttnn.embedding(v.merge_idx, table, layout=ttnn.TILE_LAYOUT, memory_config=out_mem, output_tensor=out)
        ttnn.deallocate(table)
        return ttnn.reshape(out, (1, 1, n, width))
