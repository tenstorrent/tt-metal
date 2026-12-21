# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""``mla.qkv_decode`` with ``num_tokens=2`` (an MTP verify step: the bonus token and the draft at positions p, p + 1,
x in [2, 32] tiles) against the op run once per token, on a TP8 (8 x 1) column at GLM-5.3's per-chip shapes, random
weights, the default decode path (in-op projection + fabric row gather, in-op absorb, fused indexer with its fabric
query gather):

* the MQA query: row t * heads + h of the two-token call = row h of token t's call;
* the latent cache rows p and p + 1, the indexer key cache rows p and p + 1 (across a page boundary at p = 63);
* the indexer head weights (row t of every core's [2, Hi] shard) and query replicas (token t's [ring * hl, D] block).

The two-token norms (each row's RMS / LayerNorm scale from one Gram matrix, rsqrt taken in DEST on the exact sums
as the one-token op does) round exactly as the one-token op's: every output is compared bit for bit.

``test_qkv_decode_core_sharded_weights``: w_qkv_a, w_q_b (with the indexer's wq_b) and W_uk core-sharded in L1
(``tt/decode/qkv_core_sharded.py``: each core's circular buffer is its own shard) against the DRAM-interleaved run,
bit for bit, one and two tokens.

    pytest models/experimental/glm53/tests/decode/test_qkv_decode_tokens.py -s
"""

from __future__ import annotations

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.glm53.tests.decode.test_width_sharded_all_reduce import traced_us
from models.experimental.glm53.tt.common import TPContext
from models.experimental.glm53.tt.decode.qkv_core_sharded import (
    core_sharded_w_q_b,
    core_sharded_w_qkv_a_split,
    core_sharded_w_uk,
)

TILE = 32
K, QL, KVL, ROPE, NOPE = 6144, 2048, 512, 64, 192
HEADS, HI, DI = 64, 32, 128  # model-wide: query heads, indexer heads / dim
MAX_SEQ, BLOCK = 4096, 64


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.flatten().double(), b.flatten().double()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def _angles(pos: int) -> torch.Tensor:
    inv = 1.0 / (10000.0 ** (torch.arange(0, ROPE, 2).float() / ROPE))
    return (pos * inv).repeat_interleave(2)


def _trans() -> torch.Tensor:
    r = torch.zeros(TILE, TILE)
    for p in range(TILE // 2):
        r[2 * p, 2 * p + 1] = 1.0
        r[2 * p + 1, 2 * p] = -1.0
    return r


@pytest.fixture(autouse=True)
def _drop_programs(column):
    """Each cached qkv_decode program holds its row landing area in L1 (persistent, ~45 KB on core 0 at 8 tokens):
    the many configurations here would crowd later tests' circular buffers, so the cache goes after each test."""
    yield
    column.clear_program_cache()


class _Layer:
    """One attention layer's qkv_decode inputs on a TP stage (random weights) and fresh caches / outputs per run."""

    def __init__(self, ctx: TPContext, indexer: bool):
        self.ctx, self.indexer = ctx, indexer
        tp = ctx.tp
        self.h, self.hl = HEADS // tp, HI // tp
        torch.manual_seed(1)
        cols = QL + KVL + ROPE + (DI + HI if indexer else 0)
        self.per = -(-cols // (tp * TILE)) * TILE
        w_a = torch.randn(K, self.per * tp) / K**0.5
        w_a[:, cols:] = 0
        up = lambda t, dt=ttnn.bfloat16, lay=ttnn.TILE_LAYOUT, mapper=None: ttnn.from_torch(
            t,
            dtype=dt,
            layout=lay,
            device=ctx.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=mapper or ctx.replicate(),
        )
        self.up = up
        self.w_a = up(w_a, ttnn.bfloat8_b, mapper=ctx.shard(-1))
        self.w_q_b = up(torch.randn(QL, HEADS * (NOPE + ROPE)) / QL**0.5, ttnn.bfloat8_b, mapper=ctx.shard(-1))
        self.w_uk = up(torch.randn(1, 1, NOPE, HEADS * KVL) / NOPE**0.5, ttnn.bfloat8_b, mapper=ctx.shard(3))
        # the norms' weights in every row (row t serves token t)
        self.kv_gamma = up((1 + 0.1 * torch.randn(1, KVL)).expand(TILE, KVL).contiguous())
        self.trans = up(_trans())
        if indexer:
            self.idx_wq_b = up(torch.randn(QL, HI * DI) / QL**0.5, ttnn.bfloat8_b, mapper=ctx.shard(-1))
            wb = torch.cat([1 + 0.1 * torch.randn(DI), 0.1 * torch.randn(DI)])[None]
            self.idx_k_norm = up(wb.expand(TILE, 2 * DI).contiguous())
            self.page_table = up(
                torch.randperm(MAX_SEQ // BLOCK, dtype=torch.int32).reshape(1, -1), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT
            )
            grid = ctx.device.compute_with_storage_grid_size()
            self.n_cores = grid.x * grid.y
            self.all_cores = ttnn.CoreRangeSet(
                {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))}
            )

    def _replica(self, shape) -> ttnn.Tensor:
        mem = ttnn.create_sharded_memory_config(
            (shape[1] * shape[2], shape[3]),
            core_grid=self.all_cores,
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        return ttnn.from_torch(
            torch.zeros(shape),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.ctx.device,
            memory_config=mem,
            mesh_mapper=self.ctx.replicate(),
        )

    def run(self, x: torch.Tensor, pos: int, caches=None):
        """x [T, K] -> (op callable, outputs dict) with fresh caches (or the given ones) and output buffers."""
        ctx, up, tokens = self.ctx, self.up, x.shape[0]
        if tokens == 1:
            xd = up(x.reshape(1, 1, 1, K), lay=ttnn.ROW_MAJOR_LAYOUT)
        else:
            xd = ttnn.from_torch(
                x.reshape(1, 1, tokens, K),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                tile=ttnn.Tile([tokens, TILE]),
                device=ctx.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ctx.replicate(),
            )
        ang = torch.stack([_angles(pos + t) for t in range(tokens)])
        pad = lambda v: torch.nn.functional.pad(v, (0, 0, 0, TILE - tokens))
        cos, sin = up(pad(ang.cos())), up(pad(ang.sin()))
        if caches is None:
            caches = dict(kv=up(torch.zeros(1, 1, MAX_SEQ, KVL + ROPE), lay=ttnn.ROW_MAJOR_LAYOUT))
            if self.indexer:
                caches["ik"] = up(torch.zeros(MAX_SEQ // BLOCK, 1, BLOCK, DI))
        out = dict(caches)
        out["q"] = up(torch.zeros(1, 1, tokens * self.h, KVL + ROPE))
        cache_pos = up(torch.tensor([pos], dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        extra = {}
        if self.indexer:
            out["w"] = self._replica((self.n_cores, 1, tokens, HI))
            out["rep"] = self._replica((self.n_cores, tokens * HI, 1, DI))
            extra = dict(
                idx_wq_b=self.idx_wq_b,
                idx_q_heads=self.hl,
                idx_head_dim=DI,
                idx_k_norm=self.idx_k_norm,
                idx_key_cache=out["ik"],
                idx_page_table=self.page_table,
                idx_w_out=out["w"],
                idx_w_heads=HI,
                idx_k_eps=1e-6,
                idx_q_replica=out["rep"],
            )
        fn = lambda: ttnn.experimental.deepseek.mla.qkv_decode(
            xd,
            self.w_a,
            self.w_q_b,
            self.kv_gamma,
            cos,
            sin,
            self.trans,
            out["kv"],
            cache_pos,
            q_lora_rank=QL,
            kv_lora_rank=KVL,
            rope_dim=ROPE,
            num_heads=self.h,
            qk_head_dim=NOPE + ROPE,
            epsilon=1e-5,
            qkv_a_split=True,
            cluster_axis=ctx.axis,
            q_heads_tiled=True,
            q_nope_out=out["q"],
            w_uk=self.w_uk,
            num_tokens=tokens,
            **extra,
        )
        fn()
        return fn, out


def _chips(t: ttnn.Tensor) -> list[torch.Tensor]:
    return [ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(t)]


def _check(name: str, got: torch.Tensor, want: torch.Tensor) -> None:
    assert want.abs().sum() > 0, f"{name}: the reference is empty"
    assert torch.equal(got, want), (
        f"{name}: {(got != want).sum().item()} / {got.numel()} values differ, max |diff| "
        f"{(got - want).abs().max().item():.3e}, pcc {_pcc(got, want):.6f}"
    )


@pytest.mark.parametrize("pos", [5, 63, 2046], ids=["p5", "p63_page", "p2046"])
@pytest.mark.parametrize("indexer", [True, False], ids=["full", "shared"])
@pytest.mark.parametrize("T", [2, 4, 8], ids=["t2", "t4", "t8"])
def test_qkv_decode_tokens(column, indexer, pos, T) -> None:
    """T tokens at pos .. pos + T - 1 in one call vs each alone (8 tokens: the MQA query spans two tile rows, a
    chip's row run two fabric packets)."""
    ctx = TPContext(column)
    layer = _Layer(ctx, indexer)
    torch.manual_seed(pos)
    x = torch.randn(T, K)

    _, two = layer.run(x, pos)
    one = []
    caches = None
    for t in range(T):  # token t alone at pos + t, into shared caches (the second sees the first's rows)
        _, o = layer.run(x[t : t + 1], pos + t, caches)
        caches = {k: o[k] for k in ("kv", "ik") if k in o}
        one.append(o)

    h = layer.h
    q1 = [_chips(o["q"]) for o in one]
    for c, q2 in enumerate(_chips(two["q"])):
        for t in range(T):
            _check(f"chip {c} q token {t}", q2[0, 0, t * h : (t + 1) * h], q1[t][c][0, 0, :h])
    kv2, kv1 = _chips(two["kv"]), _chips(caches["kv"])
    for c in range(len(kv2)):
        for t in range(T):
            _check(f"chip {c} kv row {pos + t}", kv2[c][0, 0, pos + t], kv1[c][0, 0, pos + t])
        others = torch.cat([kv2[c][0, 0, :pos], kv2[c][0, 0, pos + T :]])
        assert others.abs().sum() == 0, f"kv rows outside pos .. pos + {T - 1} were written"
    if indexer:
        pt = ttnn.to_torch(ttnn.get_device_tensors(layer.page_table)[0])[0]
        ik2, ik1 = _chips(two["ik"]), _chips(caches["ik"])
        for c in range(len(ik2)):
            for t in range(T):
                p = pos + t
                page, r = int(pt[p // BLOCK]), p % BLOCK
                _check(f"chip {c} key row {p}", ik2[c][page, 0, r], ik1[c][page, 0, r])
            assert (ik2[c] != 0).sum() == T * DI, f"key rows outside pos .. pos + {T - 1} were written"
        for c, (w2, r2) in enumerate(zip(_chips(two["w"]), _chips(two["rep"]))):
            w1 = [_chips(o["w"])[c] for o in one]
            r1 = [_chips(o["rep"])[c] for o in one]
            assert torch.equal(w2, w2[:1].expand_as(w2)), f"chip {c}: the cores' head weights differ"
            assert torch.equal(r2, r2[:1].expand_as(r2)), f"chip {c}: the cores' query replicas differ"
            for t in range(T):
                # the head weights are copied, never normalized: exact
                assert torch.equal(w2[:, 0, t], w1[t][:, 0, 0]), f"chip {c} token {t}: head weights differ"
                _check(f"chip {c} idx query token {t}", r2[0, t * HI : (t + 1) * HI], r1[t][0])


@pytest.mark.parametrize("indexer", [True, False], ids=["full", "shared"])
def test_qkv_decode_two_tokens_time(column, indexer) -> None:
    """Traced: one two-token call vs one single-token call."""
    ctx = TPContext(column)
    layer = _Layer(ctx, indexer)
    x = torch.randn(2, K)
    fn2, _ = layer.run(x, 1000)
    fn1, _ = layer.run(x[:1], 1000)
    t2, t1 = traced_us(ctx.device, fn2), traced_us(ctx.device, fn1)
    logger.info(f"qkv_decode TP{ctx.tp} {'full' if indexer else 'shared'}: 2 tokens {t2:.1f} us, 1 token {t1:.1f} us")


@pytest.mark.parametrize("tokens", [1, 2, 8], ids=["t1", "t2", "t8"])
@pytest.mark.parametrize("indexer", [True, False], ids=["full", "shared"])
def test_qkv_decode_core_sharded_weights(column, indexer, tokens) -> None:
    ctx = TPContext(column)
    layer = _Layer(ctx, indexer)
    torch.manual_seed(7)
    x = torch.randn(tokens, K)
    pos = 63
    _, want = layer.run(x, pos)
    dram = (layer.w_a, layer.w_q_b, layer.w_uk)
    layer.w_a = core_sharded_w_qkv_a_split(ctx, dram[0])
    layer.w_q_b = core_sharded_w_q_b(ctx, dram[1], layer.idx_wq_b if indexer else None)
    layer.w_uk = core_sharded_w_uk(ctx, dram[2])
    for w in (layer.w_a, layer.w_q_b, layer.w_uk):
        mc = w.memory_config()
        assert mc.buffer_type == ttnn.BufferType.L1 and mc.memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED
    _, got = layer.run(x, pos)
    for k in want:
        for c, (g, w) in enumerate(zip(_chips(got[k]), _chips(want[k]))):
            _check(f"{k} chip {c}", g, w)
    for w in (layer.w_a, layer.w_q_b, layer.w_uk):
        ttnn.deallocate(w)
    layer.w_a, layer.w_q_b, layer.w_uk = dram
