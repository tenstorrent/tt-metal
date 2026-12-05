# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Host oracles of B4-LAYER0 (CPU only, fp32): HC read/write of a layer, the GDN mixer per TP4 shard on the weights AS THE DEVICE
HOLDS THEM (dequantized converter files) and on the original checkpoint weights, realistic layer inputs (embedding rows repeated
on the 4 HC streams, as ``tt/model.py`` builds the layer-0 residual).  Nothing here imports ttnn."""

from __future__ import annotations

from dataclasses import replace

import torch

from models.demos.blackhole.qwen4_35b_a3b.checkpoint import EMBEDDING_NAME, LM, Qwen4Checkpoint
from models.demos.blackhole.qwen4_35b_a3b.config import Qwen4Config
from models.demos.blackhole.qwen4_35b_a3b.tt.gdn import Gdn, GdnDims, GdnState, GdnWeights
from models.demos.blackhole.qwen4_35b_a3b.tt.gr import GatedResidual, GatedResidualWeights

ROWS, HIDDEN, BRANCHES = 32, 2048, 4


def hc_oracle(ck: Qwen4Checkpoint, layer: int, which: str) -> GatedResidual:
    """fp32 ``GatedResidual`` of ``attn`` / ``mlp`` of ``layer`` from the original checkpoint weights (bf16 -> fp32)."""
    ws = GatedResidualWeights.load(ck, ck.config, f"{LM}.layers.{layer}.{which}_hyper_connection")
    ws = replace(ws, norm=ws.norm.float(), down=ws.down.float(), up=ws.up.float(), inject=ws.inject.float())
    return GatedResidual(ws, ck.config)


def flat_residual(r4: torch.Tensor) -> torch.Tensor:
    """[4, rows, H] -> [rows, 4 * H] (flat index = branch * H + hidden)."""
    return r4.permute(1, 0, 2).reshape(r4.shape[1], -1).float()


def unflat_residual(flat: torch.Tensor) -> torch.Tensor:
    return flat.reshape(flat.shape[0], BRANCHES, -1).permute(1, 0, 2)


def embedding_inputs(ck: Qwen4Checkpoint, steps: int, seed: int = 0, users: int = ROWS) -> list[torch.Tensor]:
    """Per step a ``[4, users, 2048]`` bf16 residual = the embedding of random tokens repeated on the 4 streams (layer 0 input)."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(steps):
        ids = torch.randint(0, ck.config.vocab_size, (users,), generator=g)
        emb = ck.tensor_rows(EMBEDDING_NAME, ids).clone().bfloat16()  # [users, 2048]
        out.append(emb.unsqueeze(0).repeat(BRANCHES, 1, 1).contiguous())
    return out


def synthetic_inputs(steps: int, seed: int = 0, users: int = ROWS) -> list[torch.Tensor]:
    """Per step a ``[4, users, 2048]`` bf16 residual with DIFFERENT streams (per-stream scales, 3 outlier channels x20)."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(steps):
        r = torch.randn(BRANCHES, users, HIDDEN, generator=g) * torch.tensor([1.0, 2.0, 0.5, 4.0]).reshape(4, 1, 1)
        hot = torch.randint(0, HIDDEN, (BRANCHES, 3), generator=g)
        for b in range(BRANCHES):
            r[b, :, hot[b]] *= 20.0
        out.append(r.bfloat16())
    return out


def gdn_shard_dims(cfg: Qwen4Config, tp: int = 4) -> GdnDims:
    return replace(GdnDims.from_config(cfg), qk_heads=cfg.gdn_qk_heads // tp, value_heads=cfg.gdn_value_heads // tp)


def gdn_shard_weights_from_files(cfg: Qwen4Config, unit, chip: int) -> GdnWeights:
    """The shard's ``GdnWeights`` as the DEVICE holds them: dequantized converter files (``unit`` = ``layer.Unit``), fp32."""
    d = gdn_shard_dims(cfg)
    gin = unit.torch("gdn_in", chip).float()  # [2048, 3136] = q512 k512 v1024 z1024 a(32) b(32)
    qk, v = d.qk_width, d.value_width
    a0 = 2 * qk + 2 * v
    b0 = a0 + 32
    taps = unit.torch("gdn_conv_taps", chip).float().reshape(4, -1)  # [K, C]
    return GdnWeights(
        dims=d,
        eps=cfg.rms_norm_eps,
        output_gate=cfg.gdn_output_gate,
        qkv=gin[:, : 2 * qk + v].t().contiguous(),
        z=gin[:, 2 * qk + v : a0].t().contiguous(),
        a=gin[:, a0 : a0 + d.value_heads].t().contiguous(),
        b=gin[:, b0 : b0 + d.value_heads].t().contiguous(),
        out=unit.torch("gdn_out", chip).float().t().contiguous(),
        conv=taps.t().unsqueeze(1).contiguous(),
        dt_bias=unit.torch("gdn_dt_bias", chip).float(),
        A_log=torch.log(-unit.torch("gdn_neg_exp_A", chip).float()),
        norm=unit.torch("gdn_norm", chip).float(),
    )


def gdn_full_weights(ck: Qwen4Checkpoint, layer: int) -> GdnWeights:
    """The ORIGINAL checkpoint GDN weights of ``layer`` (full, 4 shards worth), fp32."""
    w = GdnWeights.load(ck, ck.config, f"{LM}.layers.{layer}")
    return replace(
        w, **{f: getattr(w, f).float() for f in ("qkv", "z", "a", "b", "out", "conv", "dt_bias", "A_log", "norm")}
    )


class GdnShardsOracle:
    """The 4 shards on device-view weights, each with its own state (carried), plus the original-weights full layer."""

    def __init__(self, ck: Qwen4Checkpoint, unit, layer: int, with_original: bool = True):
        self.cfg = ck.config
        self.shards = [Gdn(gdn_shard_weights_from_files(self.cfg, unit, c)) for c in range(4)]
        self.state: list[GdnState | None] = [None] * 4
        self.full = Gdn(gdn_full_weights(ck, layer)) if with_original else None
        self.full_state = None

    def step(self, block: torch.Tensor):
        """``block`` [32, 2048] -> (partials [4][32, 2048] fp32, full-original output [32, 2048] or None)."""
        x = block.float().unsqueeze(1)
        partials = []
        for c, g in enumerate(self.shards):
            out, self.state[c] = g.forward(x, self.state[c])
            partials.append(out[:, 0])
        full = None
        if self.full is not None:
            out, self.full_state = self.full.forward(x, self.full_state)
            full = out[:, 0]
        return partials, full

    def state_slice(self, chip: int) -> torch.Tensor:
        return self.state[chip].recurrent  # [32, 8, 128, 128] fp32

    def full_state_slice(self, chip: int) -> torch.Tensor:
        h = self.cfg.gdn_value_heads // 4
        return self.full_state.recurrent[:, chip * h : (chip + 1) * h]


# ------------------------------------------------------------------------------------------------ MoE
class MoeShardsOracle:
    """The MoE oracle of layer ``layer``: per chip the partial on the weights as the device holds them (bfp4 experts, bf8 shared,
    bf16 router, from the checkpoint through the tile-format round trip) with a GIVEN routing, and the original-weights full layer
    with its own router (fp32)."""

    def __init__(self, ck: Qwen4Checkpoint, layer: int, unit, with_original: bool = True):
        import ttnn
        from models.demos.blackhole.qwen4_35b_a3b.tt.moe import Moe, MoeWeights
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import moe_block as mb

        self.ck, self.cfg, self.es, self.mb = ck, ck.config, es, mb
        prefix = f"{LM}.layers.{layer}.mlp"
        e_i = self.cfg.expert_intermediate_size
        self.geos, self.q = [], []
        for c in range(4):
            g = es.Geo.from_config(self.cfg, ep=4, chip=c)
            lo, hi = g.expert_range
            gu = ck.tensor_slice(f"{prefix}.experts.gate_up_proj", (slice(lo, hi), slice(None), slice(None)))
            dn = ck.tensor_slice(f"{prefix}.experts.down_proj", (slice(lo, hi), slice(None), slice(None)))
            w0 = gu[:, :e_i, :].transpose(1, 2).contiguous().unsqueeze(0)
            w1 = gu[:, e_i:, :].transpose(1, 2).contiguous().unsqueeze(0)
            w2 = dn.transpose(1, 2).contiguous().unsqueeze(0)
            self.geos.append(g)
            self.q.append([es.quantize_like_device(t, ttnn.bfloat4_b) for t in (w0, w1, w2)])
        # the weights as the device holds them: the converter files dequantized (identical to quantize_like_device of the checkpoint)
        self.bw = mb.BlockWeights.from_checkpoint(ck, layer).device_view()
        self.original = None
        if with_original:

            class FloatSource:
                def tensor(self, name):
                    return ck.tensor(name).float()

                def tensor_slice(self, name, sel):
                    return ck.tensor_slice(name, sel).float()

            self.original = Moe(MoeWeights(FloatSource(), self.cfg, prefix))

    def partials(self, x: torch.Tensor, routing) -> list[torch.Tensor]:
        """Per chip partial [32, 2048] fp32 on the device-view weights with ``routing`` = (ids [32,8], scores [32,8])."""
        from models.demos.blackhole.qwen4_35b_a3b.tt.moe import MoeRouting

        r = MoeRouting(None, routing[1].float(), routing[0].long())
        return [self.mb.oracle_partial(x, self.bw, self.geos[c], c, *self.q[c], routing=r)[0] for c in range(4)]

    def original_forward(self, x: torch.Tensor):
        """Original bf16 weights, own router: -> (output [32, 2048], MoeRouting)."""
        out, routing = self.original(x.float())
        return out, routing


# ------------------------------------------------------------------------------------------------ QSA (layer 3)
def qsa_original_weights(ck: Qwen4Checkpoint, layer: int):
    """The ORIGINAL checkpoint QSA weights of ``layer`` (full, 16 q heads / 2 kv heads), bf16 as stored."""
    from models.demos.blackhole.qwen4_35b_a3b.tt.qsa import QsaWeights

    return QsaWeights.load(ck, ck.config, f"{LM}.layers.{layer}")


def qsa_shard_weights_from_files(w_full, unit, chip: int):
    """The chip's ``QsaWeights`` as the DEVICE holds them: dequantized converter files (columns ``[index_q|index_k|q+gate per head|k|v]``,
    the chain's order; gammas are stored as ``1 + w``), bf16.  ``w_full`` supplies dims/eps only."""
    d = w_full.dims
    qh, kvh = d.query_heads // 2, d.kv_heads // 2
    qw, kvw, iw = qh * d.head_dim, kvh * d.head_dim, (d.index_query_heads + 1) * d.index_head_dim
    if (
        unit.entry("qsa_qkvgi")["meta"]["qsa_order"] != "chain"
    ):  # wconv2: the file IS the chain's merged-projection order
        raise ValueError("qsa_qkvgi must be converted with qsa_order='chain' (recipe qsa v2)")
    m = (
        unit.torch("qsa_qkvgi", chip).float().reshape(d.hidden_size, -1).t()
    )  # [5248, 2048] rows [iq|ik|q+gate per head|k|v]
    ix, qg, k, v = m.split([iw, 2 * qw, kvw, kvw])
    gam = lambda n: unit.torch(n, chip).float().reshape(-1) - 1.0  # noqa: E731
    bf = lambda t: t.contiguous().bfloat16()
    return replace(
        w_full, dims=replace(d, query_heads=qh, kv_heads=kvh),
        qg=bf(qg), k=bf(k), v=bf(v), index_qk=bf(ix),
        out=bf(unit.torch("qsa_out", chip).float().reshape(qw, d.hidden_size).t()),
        q_norm=bf(gam("qsa_q_norm")), k_norm=bf(gam("qsa_k_norm")),
        index_q_norm=bf(gam("qsa_idx_q_norm")), index_k_norm=bf(gam("qsa_idx_k_norm")),
    )  # fmt: skip


def qsa_full_weights_from_files(w_full, unit):
    """Both kv-head shards of pair 0 (chips 0, 1) concatenated = the full 16-head weights as the device holds them."""
    a, b = (qsa_shard_weights_from_files(w_full, unit, c) for c in (0, 1))
    d = w_full.dims
    qg = torch.cat(
        [a.qg.reshape(a.dims.query_heads, -1, d.hidden_size), b.qg.reshape(b.dims.query_heads, -1, d.hidden_size)]
    ).reshape(-1, d.hidden_size)
    return replace(
        w_full, qg=qg, k=torch.cat([a.k, b.k]), v=torch.cat([a.v, b.v]), out=torch.cat([a.out, b.out], 1),
        index_qk=a.index_qk, q_norm=a.q_norm, k_norm=a.k_norm, index_q_norm=a.index_q_norm, index_k_norm=a.index_k_norm,
    )  # fmt: skip


def qsa_layer_case(w, x0: torch.Tensor, *, hist: int, steps: int, seed: int, planted: int = 12):
    """``qsa_data.make_case`` with a GIVEN step-0 hidden ``x0`` [users, H] (the layer's own HC-read output): context of ``hist`` tokens per
    user with ``planted`` blocks whose index key / attention keys are built from the step-0 queries on the NON-rotary dims (peaky
    attention, a real top-k).  -> dict(raw, keys, values, planted, cos, sin)."""
    import math

    import torch.nn.functional as F

    from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import qsa_data as qd

    d, users = w.dims, x0.shape[0]
    g = torch.Generator().manual_seed(seed)
    xs = x0.bfloat16()
    raw_std = F.linear(xs, w.index_qk)[:, -d.index_head_dim :].float().std().item()
    k_std, v_std = F.linear(xs, w.k).float().std().item(), F.linear(xs, w.v).float().std().item()
    raw = (torch.randn(users, hist, d.index_head_dim, generator=g) * raw_std).bfloat16()
    keys = (torch.randn(users, d.kv_heads, hist, d.head_dim, generator=g) * k_std).bfloat16()
    values = (torch.randn(users, d.kv_heads, hist, d.head_dim, generator=g) * v_std).bfloat16()
    cos, sin = qd.rope_table_cfg(d, hist + steps + 8)
    iq, q = qd.step0_queries(w, xs, cos[hist], sin[hist])
    rd, gain_k = d.rope_dim, 1.0 + w.index_k_norm.float()
    planted_blocks = torch.stack([torch.randperm(hist // 4, generator=g)[:planted] for _ in range(users)])
    ncast = d.query_heads // d.kv_heads
    for u in range(users):
        y = iq[u].float().sum(0)
        y[:rd] = 0.0
        y = y / y.norm() * math.sqrt(d.index_head_dim)
        pre = y / gain_k
        pre = pre / pre.square().mean().sqrt() * raw_std
        for b in planted_blocks[u].tolist():
            raw[u, 4 * b : 4 * b + 4] = pre.bfloat16()
            for j in range(4):
                t = 4 * b + j
                for gk in range(d.kv_heads):
                    qh = q[u, gk * ncast + (t % ncast)].float().clone()
                    qh[:rd] = 0.0
                    kk = torch.zeros(d.head_dim)
                    kk[rd:] = qh[rd:] * (160.0 / qh[rd:].square().sum())
                    keys[u, gk, t] = kk.bfloat16()
    return dict(raw=raw, keys=keys, values=values, planted=planted_blocks, cos=cos, sin=sin)


def correlated_inputs(
    ck: Qwen4Checkpoint, steps: int, seed: int = 0, corr: float = 0.9, users: int = ROWS
) -> list[torch.Tensor]:
    """Per step ``[4, users, 2048]`` bf16: ``h_t = corr * h_0 + sqrt(1 - corr^2) * noise`` (identical on the 4 streams, embedding-scale
    std) -- consecutive tokens' hidden states are correlated, which the planted QSA context relies on (see ``qsa_layer_case``).
    """
    import math

    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, ck.config.vocab_size, (users,), generator=g)
    h0 = ck.tensor_rows(EMBEDDING_NAME, ids).clone().float()
    out = []
    for t in range(steps):
        h = (
            h0
            if t == 0
            else corr * h0 + math.sqrt(1 - corr * corr) * torch.randn(users, HIDDEN, generator=g) * h0.std()
        )
        out.append(h.bfloat16().unsqueeze(0).repeat(BRANCHES, 1, 1).contiguous())
    return out


class QsaShardsOracle:
    """The QSA mixer of 32 users = 2 pairs x 16: per pair a FULL-weights oracle (device-view weights) and per chip (pair, kv head)
    a SHARD oracle with its own state.  ``step(block [32,2048], pos)`` -> (partials [4] of [32, 2048] zero outside the pair's rows,
    full y [32, 2048], per-chip aux tuples)."""

    def __init__(self, w_dev_full, shard_w, cases, hist: int, steps: int, users: int = 16):
        from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import qsa_data as qd

        self.qd, self.users = qd, users
        self.full = [
            qd.Oracle(w_dev_full, dict(raw=c["raw"], keys=c["keys"], values=c["values"]), users, hist, steps)
            for c in cases
        ]
        self.shards = [
            qd.Oracle(shard_w[c], qd.shard_case(cases[c // 2], w_dev_full, slice(0, users), c % 2), users, hist, steps)
            for c in range(4)
        ]
        self.cos, self.sin = self.full[0].cos, self.full[0].sin

    def step(self, block: torch.Tensor):
        u = self.users
        y = torch.zeros(ROWS, HIDDEN)
        parts, aux = [], []
        for p in range(2):
            hid = block[p * u : (p + 1) * u].bfloat16()
            y[p * u : (p + 1) * u] = self.full[p].step(hid)[0].float()
        for c in range(4):
            p, hid = c // 2, block[(c // 2) * u : (c // 2 + 1) * u].bfloat16()
            out, pre, sel, k, v = self.shards[c].step(hid)
            part = torch.zeros(ROWS, HIDDEN)
            part[p * u : (p + 1) * u] = out.float()
            parts.append(part)
            aux.append((pre, sel, k, v))
        return parts, y, aux
