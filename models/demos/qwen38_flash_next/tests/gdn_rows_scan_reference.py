# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pure-torch emulations of one GDN verify pass (no ttnn device, no device op): the chain the model runs today with the
prefix scan (tt/gdn.py conv_verify_rows -> verify_rows_inputs -> tt/fused/gdn_verify.py -> rms_norm -> gate) and the
fused program tt/fused/gdn_rows_scan.py at its rounding points and with its kernels' index arithmetic (the reader's
column tiles of the packed projection and its row compaction, the gate tiles' (row, column) elements, the writer's
slots and rows). The recurrence of both is tests/spec_kernel_reference.gdn_verify_reference (gdn_decode's step), as
the program runs gdn_verify's grouped compute.

Rounding points (bf16 = round to nearest even):
  chain    conv: bf16 after the first product and after every mac; SiLU bf16; beta = bf16(sigmoid(b));
           g = bf16(neg_exp_A * softplus(a + dt_bias)); fp32 recurrence; rms_norm in fp32 (o * rsqrt(mean(o^2) + eps)
           * w); gate bf16(sigmoid(z)) (silu); gated = fp32 product
  program  conv: fp32 sum of the 4 products, bf16 once; SiLU bf16; beta, g as the chain; the same recurrence; the norm
           in fp32; gated = bf16(product)
"""

import torch
import torch.nn.functional as F

from models.demos.qwen38_flash_next.tests.spec_kernel_reference import gdn_op_step, gdn_verify_reference
from models.demos.qwen38_flash_next.tt.fused.gdn_rows_scan import CONV_TAPS, HISTORY, TILE


def bf16(x):
    return x.float().to(torch.bfloat16).float()


def gate_fn(gate):
    return torch.sigmoid if gate == "sigmoid" else F.silu


class Bf16Ops:
    """The ttnn calls of tt/gdn.py's verify functions on torch tensors, with ttnn's output dtypes: a binary op of bf16
    operands and SiLU round to bf16, a typecast to fp32 is exact. Counts the ops; records what was freed."""

    L1_MEMORY_CONFIG = None

    def __init__(self):
        self.ops = 0
        self.freed = set()

    def _op(self):
        self.ops += 1

    def concat(self, parts, dim, **_):
        self._op()
        return torch.cat(parts, dim=dim)

    def matmul(self, a, b, **_):
        self._op()
        return a @ b

    def slice(self, x, start, end, output_tensor=None, **_):
        self._op()
        part = x[tuple(slice(s, e) for s, e in zip(start, end))].clone()
        if output_tensor is None:
            return part
        assert part.shape == output_tensor.shape, f"slice {tuple(part.shape)} into {tuple(output_tensor.shape)}"
        output_tensor.copy_(part)
        return output_tensor

    def multiply(self, a, b, dtype=None, **_):
        self._op()
        return a * b if dtype is not None else bf16(a * b)

    def mac(self, a, b, c, **_):
        self._op()
        return bf16(a * b + c)

    def add(self, a, b, **_):
        self._op()
        return bf16(a + b)

    def silu(self, x, **_):
        self._op()
        return bf16(F.silu(x))

    def copy(self, src, dst, **_):
        self._op()
        dst.copy_(src)

    def repeat_interleave(self, x, repeats, dim, **_):
        self._op()
        return torch.repeat_interleave(x, repeats, dim=dim)

    def repeat(self, x, reps, **_):
        self._op()
        return x.repeat(*reps)

    def typecast(self, x, dtype, **_):
        self._op()
        return x.float()

    @staticmethod
    def reshape(x, shape, **_):
        return x.reshape(shape)

    def deallocate(self, x):
        self.freed.add(id(x))


def gates(a, b, dt_bias, neg_exp_A):
    """beta = bf16(sigmoid(b)), g = bf16(neg_exp_A * softplus(a + dt_bias)) elementwise (fp32 add and softplus)."""
    return bf16(torch.sigmoid(b)), bf16(neg_exp_A * F.softplus(a + dt_bias, beta=1.0, threshold=20.0))


def gated_norm(o, w, z, eps, gate, out_bf16):
    """o [rows, H, Dv] fp32 -> (o * rsqrt(mean(o^2) + eps) * w) * bf16(gate(z)) [rows, H * Dv]."""
    n = o * torch.rsqrt((o * o).mean(-1, keepdim=True) + eps) * w
    out = n * bf16(gate_fn(gate)(z))
    out = out.reshape(o.shape[0], -1)
    return bf16(out) if out_bf16 else out


def chain_pass(conv_verify_rows, verify_rows_inputs, state, inputs, g, scale, eps, rms_eps, gate):
    """The chain (tt/gdn.py's scan path) on host tensors. state: dict live_conv (K x [1, users, C]), ahead_conv
    [A, users, C], select, live [users, H, K, V], ahead [(S-1) users, H, K, V], sel [users] (all updated in place);
    inputs: dict projected [rows, W] (bf16 values), taps K x [1, 1, C], dt_bias [H], neg_exp_A [H], norm_w [Dv],
    keep (DecodeKeep-like namespace or None). -> gated [rows, H * Dv] fp32."""
    ops = Bf16Ops()
    users, n, H = g.users, g.tokens, g.heads
    p = inputs["projected"]
    C = g.qkv_dim
    az = g.qkv_dim + H * g.dv
    qkv = p[None, :, :C].clone()
    z = p[:, C:az]
    a, b = p[:, az : az + H], p[:, az + H : az + 2 * H]  # qwen36 _project_qkvzab's slices
    beta_all, g_all = gates(a, b, inputs["dt_bias"], inputs["neg_exp_A"])
    keep = inputs["keep"]
    conv = conv_verify_rows(
        ops, state["live_conv"], state["ahead_conv"], state["select"], qkv, inputs["taps"], n, users, keep=keep
    )
    dims = (g.key_heads, H, g.dk, g.dv, g.key_heads * g.dk)
    q, k, v, beta, gg = verify_rows_inputs(
        ops, conv, beta_all[None], g_all[None], n, users, dims, None if keep is None else keep.gate
    )
    o = gdn_verify_reference(
        q[:, 0], k[:, 0], v[:, 0], beta[:, 0], gg[:, 0], state["live"], state["ahead"], state["sel"], n, scale, eps
    )
    return gated_norm(o, inputs["norm_w"], z.reshape(-1, H, g.dv), rms_eps, gate, out_bf16=False)


def _tile_cols(x, tile):
    return x[..., tile * TILE : (tile + 1) * TILE]


def program_pass(conv_window_commit, state, inputs, g, scale, eps, rms_eps, gate):
    """tt/fused/gdn_rows_scan.py's program (and conv_window_commit before it) on host tensors, item by item with the
    kernels' indexing; same arguments as chain_pass -> gated [rows, H * Dv] bf16 values."""
    ops = Bf16Ops()
    users, n, H, Kt, Vt = g.users, g.tokens, g.heads, g.kt, g.vt
    p = inputs["projected"]
    pad = (-p.shape[-1]) % TILE
    p = F.pad(p, (0, pad))  # the projection's tiles
    if p.shape[0] < TILE:
        p = F.pad(p, (0, 0, 0, TILE - p.shape[0]))
    qkv = inputs["projected"][None, :, : g.qkv_dim].clone()
    keep = inputs["keep"]
    start = conv_window_commit(
        ops, state["live_conv"], state["ahead_conv"], state["select"], qkv, n, users, keep=keep
    )  # [K, users, C]
    taps = [t[0, 0] for t in inputs["taps"]]
    # gates over the whole packed a / b tile (constant tiles: head j's value in column j of every row)
    ab = _tile_cols(p, g.ab_tile)
    dt = torch.zeros(TILE)
    dt[:H] = inputs["dt_bias"]
    nea = torch.zeros(TILE)
    nea[:H] = inputs["neg_exp_A"]
    beta_tile, g_tile = gates(ab, ab, dt, nea)  # beta of head j read in column H + j, g in column j
    taken = [True] * users if keep is None else [bool(keep.gate[b].item()) for b in range(users)]
    sel = state["sel"]
    slots = [state["live"]] + list(state["ahead"].split(users)) if state["ahead"] is not None else [state["live"]]
    o_rows = torch.zeros(TILE, H, g.dv)
    for b, j in g.items():
        cols = g.item_conv_columns(j)
        conv = []
        for col in cols:  # the reader's compaction and window, compute's fp32 sum, bf16, SiLU, bf16
            x = _tile_cols(p, col)
            hist = [_tile_cols(start[1 + s, b], col) for s in range(HISTORY)]
            window = hist + [x[i * users + b] for i in range(n)]
            rows = []
            for i in range(n):
                acc = window[i] * _tile_cols(taps[0], col)
                for s in range(1, CONV_TAPS):
                    acc = acc + window[i + s] * _tile_cols(taps[s], col)
                rows.append(bf16(F.silu(bf16(acc))))
            conv.append(torch.stack(rows))  # [n, 32]
        q = torch.cat(conv[:Kt], dim=-1)
        k = torch.cat(conv[Kt : 2 * Kt], dim=-1)
        v = torch.cat(conv[2 * Kt :], dim=-1)
        rows = [i * users + b for i in range(n)]
        gg = torch.stack([g_tile[r, g.a_col(j)] if taken[b] else torch.tensor(0.0) for r in rows])
        beta = torch.stack([beta_tile[r, g.b_col(j)] if taken[b] else torch.tensor(0.0) for r in rows])
        s0 = int(sel[b])
        h = slots[s0][b, j].clone()[None, None]  # read before any write
        for i in range(n):
            step = (x[i][None, None] for x in (q, k, v, beta, gg))
            o, h = gdn_op_step(*step, h, scale, eps)
            slots[i][b, j] = h[0, 0]
            o_rows[rows[i], j] = o[0, 0]
    z = torch.cat([_tile_cols(p, g.z_tile0 + c) for c in range(H * Vt)], dim=-1).reshape(TILE, H, g.dv)
    out = gated_norm(o_rows, inputs["norm_w"], z, rms_eps, gate, out_bf16=True)
    return out[: g.rows]
