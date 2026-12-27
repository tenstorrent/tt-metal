# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The MoE block's test models and meshes, shared by the block tests (models/demos/deepseek_v3_d_p/tests/moe_block) and
the op-level checks that run the block's stages (block_stages.py): a model config (BlockModel, MODELS) is what a model
brings - its block dims, seeded random weights, the host reference on them; MESHES the stages it runs on (SP on
mesh axis 0, TP on axis 1 on every one)."""

from dataclasses import dataclass
from typing import Callable

import torch

import ttnn
from models.demos.deepseek_v3_d_p.reference.glm_5_3.moe import glm_moe_reference
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config
from models.demos.deepseek_v3_d_p.reference.kimi_k3_1_config import KimiK31Config
from models.demos.deepseek_v3_d_p.reference.kimi_k3_config import KimiK3Config
from models.demos.deepseek_v3_d_p.reference.minimax_m3_config import MiniMaxM3Config
from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import MistralLarge4Config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import (
    fabric2d_device_params,
    torus_x_device_params,
    torus_xy_device_params,
    torus_y_device_params,
)
from models.demos.deepseek_v3_d_p.tt.moe_impl import (
    moe_block_fabric_payload,
    moe_block_split_rows,
    moe_block_words_slab,
)
from models.demos.nemochonk_flash_422b_a24b_preview.tt.model_config import FlashConfig

moe_block_utils = ttnn._ttnn.operations.experimental.moe_block


# ---------------------------------------------------------------------------------------------------- model configs
class DeepSeekV41FlashConfig:
    """DeepSeek V4.1-Flash's MoE as the block runs it (the old block matrix's dsv41_flash): DeepSeek V4's router and
    activation - sqrtsoftplus scores, top-6 over all experts, x 1.5; clamped SwiGLU (limit 10) - confirm against the V4.1
    checkpoint. Hash-routed layers are out of scope. Synthetic weights only."""

    NUM_ROUTED_EXPERTS = 384
    NUM_EXPERTS_PER_TOKEN = 6
    EMB_SIZE = 5120
    MOE_INTERMEDIATE_SIZE = 2304
    SHARED_EXPERT_INTERMEDIATE_SIZE = 2304
    ROUTE_SCALE = 1.5
    SWIGLU_LIMIT = 10.0
    SCORE_FUNC = "sqrtsoftplus"
    ROUTED_EXPERT_ACTIVATION = "clamped_silu"


class MiniMaxM3BlockConfig(MiniMaxM3Config):
    """MiniMax-M3's MoE as the block runs it (M3.1 has the same MoE: they differ in attention and checkpoint format
    only): 128 experts, top-4 of sigmoid scores + correction bias, renormalized x 2.0, no groups; the routed experts and
    the one shared expert (I 3072) clamped swigluoai (alpha 1.702, limit 7 - the kernels' fixed values)."""

    SWIGLU_ALPHA = 1.702
    SWIGLU_LIMIT = 7.0
    SHARED_EXPERT_INTERMEDIATE_SIZE = MiniMaxM3Config.SHARED_INTERMEDIATE_SIZE
    ROUTED_EXPERT_ACTIVATION = "swigluoai"


class Narrow512BlockConfig(MiniMaxM3BlockConfig):
    """Synthetic MoE with 512-wide rows (narrower than a tile), MiniMax-M3's router: 512 -> 1280 -> 512 experts."""

    EMB_SIZE = 512
    FABRIC_PAYLOAD_SIZE = EMB_SIZE
    MOE_INTERMEDIATE_SIZE = 1280
    SHARED_INTERMEDIATE_SIZE = 512
    SHARED_EXPERT_INTERMEDIATE_SIZE = 512


class MiniMaxM4BlockConfig:
    """MiniMax-M4's MoE as the block runs it: 384 experts, top-4 of sigmoid scores + correction bias, renormalized x 2.0,
    no groups; routed experts and the one shared expert I 5120 at H 7168, SiLU-GLU."""

    NUM_ROUTED_EXPERTS = 384
    NUM_EXPERTS_PER_TOKEN = 4
    EMB_SIZE = 7168
    MOE_INTERMEDIATE_SIZE = 5120
    SHARED_EXPERT_INTERMEDIATE_SIZE = 5120
    ROUTE_SCALE = 2.0
    NUM_EXPERT_GROUPS = 1
    SCORE_FUNC = "sigmoid"
    ROUTED_EXPERT_ACTIVATION = "silu"


class MistralLarge4BlockConfig:
    """Mistral Large 4's MoE as the block runs it (the checkpoint's config.json): 128 experts, top-4 of softmax scores
    renormalized x 1.0 (one group: the block's Softmax score), routed experts and the one shared expert I 6144 at H 6144,
    SiLU-GLU."""

    NUM_ROUTED_EXPERTS = 128
    NUM_EXPERTS_PER_TOKEN = 4
    EMB_SIZE = 6144
    MOE_INTERMEDIATE_SIZE = 6144
    SHARED_EXPERT_INTERMEDIATE_SIZE = 6144
    ROUTE_SCALE = 1.0
    NUM_EXPERT_GROUPS = 1
    SCORE_FUNC = "softmax"


_WINDOW_STEP = 10_007  # (_window_experts: values between two matrices' starts)


def _bf16_experts(n, hidden, inter, g):
    """n experts, bf16, 1/sqrt(fan-in) (test_prefill_block's random MoE weights)."""
    hs, ds = hidden**-0.5, inter**-0.5
    return [
        {
            "gate_proj": (torch.randn(inter, hidden, generator=g) * hs).to(torch.bfloat16),
            "up_proj": (torch.randn(inter, hidden, generator=g) * hs).to(torch.bfloat16),
            "down_proj": (torch.randn(hidden, inter, generator=g) * ds).to(torch.bfloat16),
        }
        for _ in range(n)
    ]


def _window_experts(n, hidden, inter, seed, scales=None, dtype=torch.bfloat16):
    """n distinct random experts in about 0.1 s: every matrix is a window of one random buffer, each starting
    _WINDOW_STEP values after the one before (384 experts drawn one by one: ~90 s of randn and 27 GB). The step is a
    prime, so no two matrices' rows and columns line up and the experts' outputs are uncorrelated: a token computed by
    a wrong expert still fails the accuracy checks. The matrices share memory: read-only.
    scales: gate / up's and down's (default 1/sqrt(fan-in), as _bf16_experts)."""
    hs, ds = scales or (hidden**-0.5, inter**-0.5)
    size = hidden * inter
    g = torch.Generator().manual_seed(seed * 1_000_003)  # (off the small seeds the other weights use)
    values = torch.randn(size + (3 * n - 1) * _WINDOW_STEP, generator=g)
    gate_up, down = (values * hs).to(dtype), (values * ds).to(dtype)

    def window(buf, k, rows, cols):
        return buf[k * _WINDOW_STEP : k * _WINDOW_STEP + size].view(rows, cols)

    return [
        {
            "gate_proj": window(gate_up, 3 * e, inter, hidden),
            "up_proj": window(gate_up, 3 * e + 1, inter, hidden),
            "down_proj": window(down, 3 * e + 2, hidden, inter),
        }
        for e in range(n)
    ]


def _bf16_gate(E, hidden, g):
    return {
        "weight": (torch.randn(E, hidden, generator=g) * hidden**-0.5).to(torch.bfloat16),
        "e_score_correction_bias": (torch.randn(E, generator=g) * 0.01).to(torch.float32),
    }


def _sum_experts(ids, w, routed, width, run):
    """[S, width]: every token's picks' outputs, weighted and summed. ids, w: the picks' experts and weights [S, k];
    run(expert, tok): the expert's output on token rows tok. Experts that are one object (one chip's repeated on every
    chip) run once, over all their tokens: 12 runs and not one for each of 384 experts on MiniMax-M4."""
    first = {}
    distinct = torch.tensor([first.setdefault(id(r), e) for e, r in enumerate(routed)])
    ids = distinct[ids]
    acc = torch.zeros(ids.shape[0], width)
    for e in torch.unique(ids).tolist():
        tok, kk = (ids == e).nonzero(as_tuple=True)
        acc.index_add_(0, tok, run(routed[e], tok) * w[tok, kk].unsqueeze(1))
    return acc


def _glm_weights(chips):
    K = GLM53Config
    g = torch.Generator().manual_seed(3)
    gate = _bf16_gate(K.NUM_ROUTED_EXPERTS, K.EMB_SIZE, g)
    routed = _window_experts(K.NUM_ROUTED_EXPERTS, K.EMB_SIZE, K.MOE_INTERMEDIATE_SIZE, seed=3)
    shared = _bf16_experts(1, K.EMB_SIZE, K.MOE_INTERMEDIATE_SIZE, g)[0]
    return {"gate_weights": gate, "routed_expert_weights": routed, "shared_expert_weights": shared}


def _glm_reference(x, sd):
    K = GLM53Config
    return (
        glm_moe_reference(
            x.reshape(1, *x.shape),  # ([1, seq, hidden])
            gate_weights=sd["gate_weights"],
            routed_expert_weights=sd["routed_expert_weights"],
            shared_expert_weights=sd["shared_expert_weights"],
            emb_dim=K.EMB_SIZE,
            num_experts_per_tok=K.NUM_EXPERTS_PER_TOKEN,
            n_group=K.NUM_EXPERT_GROUPS,
            topk_group=K.NUM_LIMITED_GROUPS,
            routed_scaling_factor=K.ROUTE_SCALE,
        )
        .float()
        .reshape(x.shape)
    )


def _k3_weights(chips):
    """K3's weights: init_helpers' creators and seeds (as TtMoe's K3 test made them), the routed experts in their scale
    and dtype from _window_experts, one chip's worth repeated on every chip (the block then packs one chip's, not
    all 896)."""
    from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import (
        create_gate_weights,
        create_latent_weights,
        create_shared_expert_weights,
    )

    K = KimiK3Config
    H, Hr, E = K.EMB_SIZE, K.ROUTED_EXPERT_HIDDEN_SIZE, K.NUM_ROUTED_EXPERTS
    epc = E // chips
    pool = _window_experts(epc, Hr, K.MOE_INTERMEDIATE_SIZE, seed=1234, scales=(0.02, 0.02), dtype=torch.float32)
    return {
        "gate_weights": create_gate_weights(E, H, seed=9012),
        "routed_expert_weights": [pool[e % epc] for e in range(E)],
        "shared_expert_weights": create_shared_expert_weights(H, K.SHARED_EXPERT_INTERMEDIATE_SIZE, seed=5678),
        "latent_weights": create_latent_weights(H, Hr, seed=3456),
    }


def _k3_reference(x, sd):
    """Kimi-K3's MoE in fp32: noaux_tc router (sigmoid + bias for the pick, one group), top-16 renormalized x
    ROUTE_SCALE; the routed experts at the latent width (down_proj in, SiTU-GLU, sum, latent RMSNorm, up_proj out); the
    SiTU-GLU shared expert at emb_dim."""
    K = KimiK3Config
    gate, routed, shared, latent = (
        sd["gate_weights"],
        sd["routed_expert_weights"],
        sd["shared_expert_weights"],
        sd["latent_weights"],
    )
    b, lb = K.ACTIVATION_SITU_BETA, K.ACTIVATION_SITU_LINEAR_BETA
    situ = lambda g, u: b * torch.tanh(g / b) * torch.sigmoid(g) * lb * torch.tanh(u / lb)  # noqa: E731
    x = x.float()
    scores = torch.sigmoid(x @ gate["weight"].float().T)
    ids = (scores + gate["e_score_correction_bias"].float()).topk(K.NUM_EXPERTS_PER_TOKEN, dim=-1).indices
    w = scores.gather(-1, ids)
    w = w / w.sum(-1, keepdim=True) * K.ROUTE_SCALE
    h = x @ latent["down_proj"].float().T

    def expert(r, tok):
        a = situ(h[tok] @ r["gate_proj"].float().T, h[tok] @ r["up_proj"].float().T)
        return a @ r["down_proj"].float().T

    acc = _sum_experts(ids, w, routed, h.shape[1], expert)
    acc = acc * torch.rsqrt(acc.pow(2).mean(-1, keepdim=True) + K.RMS_NORM_EPS) * latent["norm"].float()
    y = acc @ latent["up_proj"].float().T
    return y + situ(x @ shared["gate_proj"].float().T, x @ shared["up_proj"].float().T) @ shared["down_proj"].float().T


def _dsv41_weights(chips):
    K = DeepSeekV41FlashConfig
    g = torch.Generator().manual_seed(11)
    gate = _bf16_gate(K.NUM_ROUTED_EXPERTS, K.EMB_SIZE, g)
    routed = _window_experts(K.NUM_ROUTED_EXPERTS, K.EMB_SIZE, K.MOE_INTERMEDIATE_SIZE, seed=11)
    shared = _bf16_experts(1, K.EMB_SIZE, K.SHARED_EXPERT_INTERMEDIATE_SIZE, g)[0]
    return {"gate_weights": gate, "routed_expert_weights": routed, "shared_expert_weights": shared}


def _dsv41_reference(x, sd):
    """DeepSeek V4's MoE in fp32 (reference/deepseek_v4/modeling_deepseek_v4.py DeepseekV4TopKRouter, Experts): scores
    sqrt(softplus(logits)), top-6 of scores + bias, the scores renormalized x 1.5; experts down(silu(min(gate, L)) *
    clamp(up, -L, L)); the shared expert the same."""
    K = DeepSeekV41FlashConfig
    L = K.SWIGLU_LIMIT
    glu = lambda g, u: torch.nn.functional.silu(g.clamp(max=L)) * u.clamp(-L, L)  # noqa: E731
    gate, routed, shared = sd["gate_weights"], sd["routed_expert_weights"], sd["shared_expert_weights"]
    x = x.float()
    scores = torch.sqrt(torch.nn.functional.softplus(x @ gate["weight"].float().T))
    ids = (scores + gate["e_score_correction_bias"].float()).topk(K.NUM_EXPERTS_PER_TOKEN, dim=-1).indices
    w = scores.gather(-1, ids)
    w = w / (w.sum(-1, keepdim=True) + 1e-20) * K.ROUTE_SCALE
    acc = torch.zeros_like(x)
    for e in torch.unique(ids).tolist():
        tok, kk = (ids == e).nonzero(as_tuple=True)
        r = routed[e]
        a = glu(x[tok] @ r["gate_proj"].float().T, x[tok] @ r["up_proj"].float().T)
        acc.index_add_(0, tok, (a @ r["down_proj"].float().T) * w[tok, kk].unsqueeze(1))
    return acc + glu(x @ shared["gate_proj"].float().T, x @ shared["up_proj"].float().T) @ shared["down_proj"].float().T


def _m3_weights(chips, K=MiniMaxM3BlockConfig):
    """128 distinct experts."""
    g = torch.Generator().manual_seed(13)
    gate = _bf16_gate(K.NUM_ROUTED_EXPERTS, K.EMB_SIZE, g)
    routed = _window_experts(K.NUM_ROUTED_EXPERTS, K.EMB_SIZE, K.MOE_INTERMEDIATE_SIZE, seed=13)
    shared = _bf16_experts(1, K.EMB_SIZE, K.SHARED_INTERMEDIATE_SIZE, g)[0]
    return {"gate_weights": gate, "routed_expert_weights": routed, "shared_expert_weights": shared}


def _m3_reference(x, sd, K=MiniMaxM3BlockConfig):
    """MiniMax-M3's MoE in fp32 (minimax_m3/reference/model.py's sparse MoE): scores sigmoid(logits), top-4 of scores +
    bias, the scores renormalized x 2.0; experts down(swiglu_oai(gate, up)), swiglu_oai(g, u) = (clamp(u, +-7) + 1) *
    g' sigmoid(1.702 g'), g' = min(g, 7); plus the shared expert the same."""
    a, L = K.SWIGLU_ALPHA, K.SWIGLU_LIMIT

    def glu(g, u):
        g = g.clamp(max=L)
        return (u.clamp(-L, L) + 1.0) * g * torch.sigmoid(a * g)

    gate, routed, shared = sd["gate_weights"], sd["routed_expert_weights"], sd["shared_expert_weights"]
    x = x.float()
    scores = torch.sigmoid(x @ gate["weight"].float().T)
    ids = (scores + gate["e_score_correction_bias"].float()).topk(K.NUM_EXPERTS_PER_TOKEN, dim=-1).indices
    w = scores.gather(-1, ids)
    w = w / w.sum(-1, keepdim=True) * K.ROUTE_SCALE
    acc = torch.zeros_like(x)
    for e in torch.unique(ids).tolist():
        tok, kk = (ids == e).nonzero(as_tuple=True)
        r = routed[e]
        h = glu(x[tok] @ r["gate_proj"].float().T, x[tok] @ r["up_proj"].float().T)
        acc.index_add_(0, tok, (h @ r["down_proj"].float().T) * w[tok, kk].unsqueeze(1))
    return acc + glu(x @ shared["gate_proj"].float().T, x @ shared["up_proj"].float().T) @ shared["down_proj"].float().T


def _m4_weights(chips):
    """Random bf16 weights; the routed experts one chip's worth repeated on every chip (384 distinct experts of
    3 x 7168 x 5120 would take the host ~84 GB)."""
    K = MiniMaxM4BlockConfig
    g = torch.Generator().manual_seed(14)
    E, epc = K.NUM_ROUTED_EXPERTS, K.NUM_ROUTED_EXPERTS // chips
    gate = _bf16_gate(E, K.EMB_SIZE, g)
    pool = _window_experts(epc, K.EMB_SIZE, K.MOE_INTERMEDIATE_SIZE, seed=14)
    shared = _bf16_experts(1, K.EMB_SIZE, K.SHARED_EXPERT_INTERMEDIATE_SIZE, g)[0]
    return {
        "gate_weights": gate,
        "routed_expert_weights": [pool[e % epc] for e in range(E)],
        "shared_expert_weights": shared,
    }


def _m4_reference(x, sd):
    """MiniMax-M4's MoE in fp32: sigmoid scores, top-4 of scores + bias, renormalized x ROUTE_SCALE;
    experts down(silu(gate) * up); plus the shared expert the same."""
    K = MiniMaxM4BlockConfig
    gate, routed, shared = sd["gate_weights"], sd["routed_expert_weights"], sd["shared_expert_weights"]
    x = x.float()
    scores = torch.sigmoid(x @ gate["weight"].float().T)
    ids = (scores + gate["e_score_correction_bias"].float()).topk(K.NUM_EXPERTS_PER_TOKEN, dim=-1).indices
    w = scores.gather(-1, ids)
    w = w / w.sum(-1, keepdim=True) * K.ROUTE_SCALE

    def glu(p, v):
        return torch.nn.functional.silu(v @ p["gate_proj"].float().T) * (v @ p["up_proj"].float().T)

    acc = _sum_experts(ids, w, routed, x.shape[1], lambda r, tok: glu(r, x[tok]) @ r["down_proj"].float().T)
    return acc + glu(shared, x) @ shared["down_proj"].float().T


ML4_GATE_SCALE = 3.0  # (the random router's logits: std 3 - softmax weights from one-hot-like to spread)


def _bfp4_round_trip(w: torch.Tensor) -> torch.Tensor:
    """``w`` [out, in] with the values the block stores: its [in, out] transpose as bfloat4_b tiles (the block's
    ``_host_sources`` and the weight cache), read back as bf16 (exact: bfp4 values are bf16 values)."""
    t = ttnn.from_torch(w.T.contiguous(), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT)
    return ttnn.to_torch(t).T.to(torch.bfloat16)


def _flash_weights(chips):
    """Use the stage's BFP4_B storage reference and one chip's pool of two-matrix experts."""
    from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import create_latent_weights

    cfg = FlashConfig
    h, latent, intermediate = cfg.EMB_SIZE, cfg.ROUTED_EXPERT_HIDDEN_SIZE, cfg.MOE_INTERMEDIATE_SIZE
    g = torch.Generator().manual_seed(27)

    def expert(width):
        return {
            "up_proj": (torch.randn(intermediate, width, generator=g) * width**-0.5).bfloat16(),
            "down_proj": (torch.randn(width, intermediate, generator=g) * intermediate**-0.5).bfloat16(),
        }

    count = cfg.NUM_ROUTED_EXPERTS
    pool = [{name: _bfp4_round_trip(w) for name, w in expert(latent).items()} for _ in range(count // chips)]
    return {
        "gate_weights": _bf16_gate(count, h, g),
        "routed_expert_weights": [pool[e % len(pool)] for e in range(count)],
        "shared_expert_weights": expert(h),
        "latent_weights": create_latent_weights(h, latent, seed=3456),
    }


def _flash_shared_input(x):
    """Different from the shortcut on every row, independent of the padding mask."""
    return x.flip(-1)


def _flash_reference(x, sd):
    """Flash FP32 MoE with biased selection, unbiased combine and a separate shared input."""
    from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import clamped_relu2, rms_norm

    cfg = FlashConfig
    gate, latent = sd["gate_weights"], sd["latent_weights"]
    x = x.float()
    logits = x @ gate["weight"].float().T
    ids = (logits + gate["e_score_correction_bias"]).topk(cfg.NUM_EXPERTS_PER_TOKEN).indices
    weights = logits.gather(1, ids).sigmoid()
    weights = weights / weights.sum(-1, keepdim=True) * cfg.ROUTE_SCALE

    def expert(p, rows):
        up = rows @ p["up_proj"].float().T
        return clamped_relu2(up, cfg.ACTIVATION_TANH_CLAMP_SCALE) @ p["down_proj"].float().T

    z = x @ latent["down_proj"].float().T
    acc = torch.zeros_like(z)
    for e in torch.unique(ids).tolist():
        tok, k = (ids == e).nonzero(as_tuple=True)
        values = expert(sd["routed_expert_weights"][e], z[tok])
        acc.index_add_(0, tok, values * weights[tok, k, None])
    routed = rms_norm(acc, latent["norm"], 1e-5, torch.float32) @ latent["up_proj"].float().T
    return routed + expert(sd["shared_expert_weights"], _flash_shared_input(x))


def _ml4_weights(chips):
    """Random bf16 weights; the routed experts one chip's worth repeated on every chip (128 distinct experts of
    3 x 6144 x 6144 would take the host ~29 GB), the router bias omitted (Mistral Large 4 has none)."""
    K = MistralLarge4BlockConfig
    g = torch.Generator().manual_seed(4)
    E, epc = K.NUM_ROUTED_EXPERTS, K.NUM_ROUTED_EXPERTS // chips
    gate = _bf16_gate(E, K.EMB_SIZE, g)
    del gate["e_score_correction_bias"]
    pool = _window_experts(epc, K.EMB_SIZE, K.MOE_INTERMEDIATE_SIZE, seed=4)
    shared = _bf16_experts(1, K.EMB_SIZE, K.SHARED_EXPERT_INTERMEDIATE_SIZE, g)[0]
    return {
        "gate_weights": gate,
        "routed_expert_weights": [pool[e % epc] for e in range(E)],
        "shared_expert_weights": shared,
    }


def _ml4_stage_weights(chips):
    """Random bf16 weights; the routed experts one chip's worth repeated on every chip, as K3's (128 distinct experts of
    3 x 6144 x 6144 would take the host ~29 GB), already in the format the block stores them (bfloat4_b, round-tripped:
    the block stores the same bits), so the reference measures the device and not the model's chosen format (the
    exact-weight MoE differs from the stored-format one by NRMSE 0.115); the router has no bias, its
    rows scaled so the tokens' softmax weights range from nearly one-hot to spread over the picks."""
    K = MistralLarge4Config
    g = torch.Generator().manual_seed(17)
    E, H = K.NUM_ROUTED_EXPERTS, K.EMB_SIZE
    epc = E // chips
    gate = {"weight": (torch.randn(E, H, generator=g) * (ML4_GATE_SCALE * H**-0.5)).to(torch.bfloat16)}
    pool = [
        {k: _bfp4_round_trip(v) for k, v in expert.items()}
        for expert in _bf16_experts(epc, H, K.MOE_INTERMEDIATE_SIZE, g)
    ]
    shared = _bf16_experts(1, H, K.MOE_INTERMEDIATE_SIZE * K.NUM_SHARED_EXPERTS, g)[0]
    return {
        "gate_weights": gate,
        "routed_expert_weights": [pool[e % epc] for e in range(E)],
        "shared_expert_weights": shared,
    }


def _ml4_reference(x, sd):
    """Mistral Large 4's MoE in fp32, written from HF's modeling_mistral_large4.py (not from the block): the router -
    scores = softmax(logits) over all experts (n_group 1: the group mask keeps every expert), top-4 of the scores,
    weights = the picks' scores / (their sum + 1e-20) x routed_scaling_factor; the experts - down(silu(gate(x)) * up(x))
    weighted and summed per token; plus the shared expert (the same MLP) on every token."""
    K = MistralLarge4Config
    gate, routed, shared = sd["gate_weights"], sd["routed_expert_weights"], sd["shared_expert_weights"]
    x = x.float()
    scores = torch.nn.functional.linear(x, gate["weight"].float()).softmax(-1)
    ids = torch.topk(scores, k=K.NUM_EXPERTS_PER_TOKEN, dim=-1, sorted=False)[1]
    w = scores.gather(1, ids)
    w = w / (w.sum(dim=-1, keepdim=True) + 1e-20) * K.ROUTE_SCALE

    def mlp(p, v):
        return (torch.nn.functional.silu(v @ p["gate_proj"].float().T) * (v @ p["up_proj"].float().T)) @ p[
            "down_proj"
        ].float().T

    return _sum_experts(ids, w, routed, x.shape[1], lambda r, tok: mlp(r, x[tok])) + mlp(shared, x)


# The last seeded state dict built, by (weights function, chips): the cases of one process share it, and so do models with
# the same weights (Kimi-K3 and K3.1). Read-only after it is built: the adapter and the host references only read it.
_STATE_DICT_CACHE: dict = {}

BARRIER_L1_SMALL = 4096  # (test_moe_block_perf's barrier: L1_SMALL a bank for its all-gathers)


@dataclass(frozen=True)
class BlockModel:
    """What a model brings to the block tests."""

    name: str
    cfg: type  # (the model config TtMoEBlockFfn takes)
    weights: Callable[[int], dict]  # chips -> the state dict (seeded)
    reference: Callable[[torch.Tensor, dict], torch.Tensor]  # x [S, H], state dict -> y [S, H] fp32
    pcc: float  # the accuracy floor on random weights
    # (random weights: measure_accuracy's NRMSE bar of the output against the reference; None: reported only)
    nrmse: float | None = None
    layer: int = 1  # (the layer index the random-weight block is built as)
    x_scale: float = 1.0  # (the random input's scale)
    weka: bool = False  # real layers + golden activations on Weka
    shared_input: Callable[[torch.Tensor], torch.Tensor] | None = None
    payload_floor: int = 0

    def state_dict(self, chips: int) -> dict:
        """weights(chips), reused while the process asks for the same weights (one entry kept: the host holds one
        model's experts at a time)."""
        key = (self.weights, chips)
        if key not in _STATE_DICT_CACHE:
            _STATE_DICT_CACHE.clear()
            _STATE_DICT_CACHE[key] = self.weights(chips)
        return _STATE_DICT_CACHE[key]

    def mesh_params(self, trace_region: int = 64 << 20) -> dict:
        width = getattr(self.cfg, "ROUTED_EXPERT_HIDDEN_SIZE", None) or self.cfg.EMB_SIZE
        return dict(
            fabric_payload_size=max(
                self.payload_floor, moe_block_fabric_payload(width, moe_block_split_rows(self.cfg))
            ),
            worker_l1_size=ttnn._ttnn.device.DEFAULT_WORKER_L1_SIZE,
            # (the model's L1_SMALL_SIZE, else the block's words' slab and the allocator's 64 B alignment; + the perf
            # test's barrier: its all-gathers' semaphores go in L1_SMALL - DSv4.1's mesh opened with exactly the block's
            # 2368 B had none left)
            l1_small_size=max(getattr(self.cfg, "L1_SMALL_SIZE", 0), moe_block_words_slab(self.cfg) + 64)
            + BARRIER_L1_SMALL,
            trace_region_size=trace_region,
        )


MODELS = {
    "mistral_5_flash": BlockModel(
        "mistral_5_flash",
        FlashConfig,
        _flash_weights,
        _flash_reference,
        pcc=0.99,
        nrmse=0.10,
        layer=5,
        shared_input=_flash_shared_input,
        payload_floor=FlashConfig.FABRIC_PAYLOAD_SIZE,
    ),
    "glm53": BlockModel("glm53", GLM53Config, _glm_weights, _glm_reference, pcc=0.982, layer=6, x_scale=0.5),
    "kimi_k3": BlockModel("kimi_k3", KimiK3Config, _k3_weights, _k3_reference, pcc=0.965, weka=True),
    # K3.1: K3's MoE through K3.1's adapter, with K3.1's L1_SMALL_SIZE
    "kimi_k3_1": BlockModel("kimi_k3_1", KimiK31Config, _k3_weights, _k3_reference, pcc=0.965),
    "dsv41_flash": BlockModel("dsv41_flash", DeepSeekV41FlashConfig, _dsv41_weights, _dsv41_reference, pcc=0.98),
    "minimax_m3": BlockModel("minimax_m3", MiniMaxM3BlockConfig, _m3_weights, _m3_reference, pcc=0.98, layer=3),
    "narrow512": BlockModel(
        "narrow512",
        Narrow512BlockConfig,
        lambda chips: _m3_weights(chips, Narrow512BlockConfig),
        lambda x, sd: _m3_reference(x, sd, Narrow512BlockConfig),
        pcc=0.98,
        layer=3,
    ),
    # The whole-row, 8x4 block benchmark and the 4x4 prefill stage have different fabric payloads and seeded weights.
    "mistral_large_4": BlockModel("mistral_large_4", MistralLarge4BlockConfig, _ml4_weights, _ml4_reference, pcc=0.98),
    # Mistral Large 4 (synthetic weights, routed experts as stored in bfp4): bit-identical on repeat and on both 4x4
    # tray halves, so each bar is the worst clean row's error (1 - PCC, NRMSE) rounded up to two significant digits: PCC
    # 0.999818, NRMSE 0.01905. The PCC floor fails the picks' softmax scores left
    # un-renormalized (0.9875); the block's output scaled x0.97 / x1.03 keeps PCC 0.99982 and fails NRMSE (0.037 /
    # 0.036).
    "mistral_large_4_stage": BlockModel(
        "mistral_large_4_stage",
        MistralLarge4Config,
        _ml4_stage_weights,
        _ml4_reference,
        pcc=0.99981,
        nrmse=0.02,
    ),
    "minimax_m4": BlockModel("minimax_m4", MiniMaxM4BlockConfig, _m4_weights, _m4_reference, pcc=0.98),
}


# ----------------------------------------------------------------------------------------------------- test configs
MESHES = {  # id -> (mesh shape, device params maker, requires_mesh_topology's topology)
    "8x4": ((8, 4), torus_xy_device_params, "mesh-8x4"),
    "4x4-y": ((4, 4), torus_y_device_params, "mesh-4x4"),  # (SP ring, TP line)
    "4x4-xy": ((4, 4), torus_xy_device_params, "mesh-4x4"),  # (both rings)
    # MiniMax-M3's production stage: one tray, SP 2 x TP 4, plain Fabric2D - no wrap on either axis (run with
    # TT_MESH_GRAPH_DESC_PATH = experimental_descriptors/single_bh_galaxy_sub_2x4_graph_descriptor.textproto and
    # TT_VISIBLE_DEVICES = one tray's 8 chips, e.g. 0-7)
    "2x4": ((2, 4), fabric2d_device_params, "mesh-2x4"),
    # The 4x4 prefill stage: one tray half, SP on the axis-0 line, TP on the axis-1 ring (run with
    # TT_MESH_GRAPH_DESC_PATH = experimental_descriptors/single_bh_galaxy_tray_half_sp1_graph_descriptor.textproto and
    # TT_VISIBLE_DEVICES = the half's 16 chips, gen_pipeline_binding.py --layout 4x4)
    "4x4": ((4, 4), torus_x_device_params, "mesh-4x4"),
    # The [RING, RING] 4x4 prefill stage (sparse MLA's "Galaxy 4x4 subtorus"): the sub-torus carve of one Galaxy, both
    # axes rings (run through tests/run_subtorus_4x4_tests.sh, which narrows the Galaxy to the carve's 16 chips and the
    # single_bh_galaxy_subtorus_xy4 descriptor; its row selector matches the "-xy4" in the id)
    "xy4": ((4, 4), torus_xy_device_params, "mesh-4x4"),
    # MiniMax-M3 on a 4x2 stage (SP 4 x TP 2, one tray's 8 chips, plain Fabric2D: run with TT_MESH_GRAPH_DESC_PATH =
    # experimental_descriptors/single_bh_galaxy_sub_4x2_graph_descriptor.textproto and TT_VISIBLE_DEVICES = 0-7)
    "4x2": ((4, 2), fabric2d_device_params, "mesh-4x2"),
}
