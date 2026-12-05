# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Host side of the b2-gdn tests: a synthetic Qwen4 GDN layer, its CPU oracle (``qwen4_35b_a3b/tt/gdn.py`` from
PKG-SKELETON, config-driven, sigmoid gate, GQA by ``repeat_interleave``) and the TP4 shard packing every device variant
consumes.

The device runs ONE chip as "virtual TP4": the four head shards of the layer in turn, each with its own state and conv
ring; the sum of the four row-parallel out-projection partials is the oracle's layer output. The oracle's per-step
state is sliced per shard (value heads ``8 d .. 8 d + 7``) to check the fp32 state."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as D
from models.demos.blackhole.qwen4_35b_a3b.tt.gdn import Gdn, GdnDims, GdnWeights

TILE = 32
A_COLUMN = D.QKV_WIDTH + D.VALUE_WIDTH  # 3072: a tile; b tile follows (custom gdn_step row, 3136 wide)
PROJECTION_WIDTH = A_COLUMN + 2 * TILE
STOCK_WIDTH = A_COLUMN + TILE  # stock gdn_decode_step row: [q | k | v | z | a b], a|b in one tile (3104 wide)


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


def make_layer(seed: int) -> GdnWeights:
    """Random layer of the real shapes (qwen4_model_spec s2) at activation-realistic scales; A in [0.5, 16]."""

    g = torch.Generator().manual_seed(seed)

    def bf(*shape, scale):
        return (torch.randn(*shape, generator=g) * scale).to(torch.bfloat16)

    dims = GdnDims.from_config(D.CONFIG)
    qkv_width = dims.qkv_width
    return GdnWeights(
        dims=dims,
        eps=D.RMS_EPS,
        output_gate=D.OUTPUT_GATE,
        qkv=bf(qkv_width, D.HIDDEN, scale=0.03),
        z=bf(dims.value_width, D.HIDDEN, scale=0.03),
        a=bf(dims.value_heads, D.HIDDEN, scale=0.03),
        b=bf(dims.value_heads, D.HIDDEN, scale=0.03),
        out=bf(D.HIDDEN, dims.value_width, scale=0.02),
        conv=bf(qkv_width, 1, D.CONV_KERNEL, scale=0.4),
        dt_bias=bf(dims.value_heads, scale=0.5),
        A_log=torch.empty(dims.value_heads).uniform_(0.5, 16.0, generator=g).log().to(torch.bfloat16),
        norm=(1.0 + torch.randn(D.HEAD_DIM, generator=g) * 0.05).to(torch.bfloat16),
    )


def step_inputs(seed: int, steps: int, users: int = D.USERS) -> list[torch.Tensor]:
    """Per step a different ``[users, 2048]`` bf16 hidden state (varying inputs, one tile of rows)."""

    g = torch.Generator().manual_seed(seed)
    return [(torch.randn(users, D.HIDDEN, generator=g)).to(torch.bfloat16) for _ in range(steps)]


class OracleRun:
    """The oracle one token per call on ``[users, 1, 2048]`` with its state carried (fp32 state, bf16 conv)."""

    def __init__(self, weights: GdnWeights):
        self.model, self.state = Gdn(weights), None

    def step(self, x: torch.Tensor) -> torch.Tensor:
        out, self.state = self.model.forward(x.unsqueeze(1), self.state)
        return out[:, 0]


def shard_rows(weights: GdnWeights, shard: int, x: torch.Tensor, *, stock: bool = False) -> torch.Tensor:
    """Shard ``shard``'s fused in-projection rows ``[users, 3136]`` (``[users, 3104]`` for the stock op's packed a|b
    tile) as ``F.linear`` of the fused ``[qkv | z | a | b]`` weight, in bf16 like the oracle."""

    sh = weights.chip_shard(D.TP, shard)
    proj = F.linear(x, torch.cat((sh.qkv, sh.z, sh.a, sh.b), dim=0))  # [users, 2048 + 1024 + 8 + 8]
    heads = D.HEADS
    row = torch.zeros(x.shape[0], STOCK_WIDTH if stock else PROJECTION_WIDTH, dtype=torch.bfloat16)
    row[:, :A_COLUMN] = proj[:, :A_COLUMN]
    a, b = proj[:, A_COLUMN : A_COLUMN + heads], proj[:, A_COLUMN + heads : A_COLUMN + 2 * heads]
    if stock:
        row[:, A_COLUMN : A_COLUMN + heads], row[:, A_COLUMN + heads : A_COLUMN + 2 * heads] = a, b
    else:
        row[:, A_COLUMN : A_COLUMN + heads], row[:, A_COLUMN + TILE : A_COLUMN + TILE + heads] = a, b
    return row


def shard_constants(weights: Qwen38GDNWeights, shard: int):
    """(taps [4, 2048] bf16 oldest first, dt_bias [8] fp32, neg_exp_A [8] fp32, norm [128] bf16, out [2048, 1024])."""

    sh = weights.chip_shard(D.TP, shard)
    taps = sh.conv[:, 0, :].t().contiguous()  # [4, 2048]: tap 0 multiplies the oldest input
    return taps, sh.dt_bias.float(), -sh.A_log.float().exp(), sh.norm, sh.out


class HostRing:
    """Host model of the device ring for ``reference_step``: the last three raw q/k/v rows per shard."""

    def __init__(self, users: int = D.USERS):
        self.rows = [torch.zeros(users, D.QKV_WIDTH, dtype=torch.bfloat16) for _ in range(3)]

    def push(self, projected: torch.Tensor):
        older = list(self.rows)
        self.rows = [*self.rows[1:], projected[:, : D.QKV_WIDTH].clone()]
        return older
