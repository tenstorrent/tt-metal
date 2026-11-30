# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The MoE block's test models and meshes, shared by the block tests (models/demos/deepseek_v3_d_p/tests/moe_block) and
the op-level checks that run the block's stages (block_stages.py): a model config (BlockModel, MODELS) is what a model
brings - its block dims, seeded random weights, the host reference on them; MESHES the stages it runs on."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.reference.glm_5_3.moe import glm_moe_reference
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config
from models.demos.deepseek_v3_d_p.reference.kimi_k3_1_config import KimiK31Config
from models.demos.deepseek_v3_d_p.reference.kimi_k3_config import KimiK3Config
from models.demos.deepseek_v3_d_p.reference.minimax_m3_config import MiniMaxM3Config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import (
    fabric2d_device_params,
    torus_x_device_params,
    torus_xy_device_params,
    torus_y_device_params,
)
from models.demos.deepseek_v3_d_p.tt.moe_impl import moe_block_fabric_payload, moe_block_words_slab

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


class MiniMaxM3NoSharedBlockConfig(MiniMaxM3BlockConfig):
    """MiniMax-M3's MoE without its shared expert (synthetic: the block's no-shared-expert head - MoEModelDims
    shared_expert_hidden_dim None): the routed experts alone."""

    NUM_SHARED_EXPERTS = 0
    SHARED_EXPERT_INTERMEDIATE_SIZE = None


class MiMoV2FlashBlockConfig:
    """MiMo-V2.6-Flash's MoE (XiaomiMiMo/MiMo-V2.6-Flash-RL config.json, modeling_mimo_v2.py MiMoV2MoE; layers 1-47):
    256 experts, top-8 of sigmoid scores + e_score_correction_bias (noaux_tc, n_group = topk_group = 1), the scores
    renormalized (norm_topk_prob) x 1.0; SiLU SwiGLU experts (I 2048, MXFP4 in the checkpoint); no shared expert."""

    NUM_ROUTED_EXPERTS = 256
    NUM_EXPERTS_PER_TOKEN = 8
    EMB_SIZE = 4096
    MOE_INTERMEDIATE_SIZE = 2048
    NUM_SHARED_EXPERTS = 0
    SHARED_EXPERT_INTERMEDIATE_SIZE = None
    NUM_EXPERT_GROUPS = 1
    SCORE_FUNC = "sigmoid"
    ROUTE_SCALE = 1.0
    ROUTED_EXPERT_ACTIVATION = "silu"


# MiMo's real layers: the checkpoint's per-layer raw safetensors as models/demos/mimo_v2_d_p (mstaletovic/mimo-v2-dp)
# reference/weights.py extracts them (<snapshot>/extracted/layer_<i>.raw.safetensors: experts MXFP4, gate bf16 + fp32
# bias); $MIMO_V2_EXTRACTED names the directory. $MIMO_BLOCK_IO: a .pt of {"x" [S, H] bf16, "ref" [S, H] fp32, "layer"}
# (that tree's tests/perf/test_moe_cmp.py writes it: the layer's post-attention-normed real-token embeddings and the HF
# MLP on them in fp32) - the input and reference of the mimo_v2_flash_ckpt cases, the same as the TtMoE comparison's.
MIMO_EXTRACTED = os.environ.get(
    "MIMO_V2_EXTRACTED",
    "/mnt/models/huggingface/hub/models--XiaomiMiMo--MiMo-V2.6-Flash-RL/snapshots/"
    "dcd3fd83fb181622fbc606fbb1709901982a62c2/extracted",
)
MIMO_LAYER = int(os.environ.get("MIMO_BLOCK_LAYER", "1"))
_FP4 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
_FP4_BYTE = torch.stack([_FP4[torch.arange(256) & 0x0F], _FP4[torch.arange(256) >> 4]], -1)  # [256, 2] low nibble first


def _dequant_mxfp4(w, s, block=32):
    """uint8 [out, in / 2] (two E2M1 codes, low nibble first) x E8M0 scales [out, in / 32] -> bf16 [out, in] (exact)."""
    vals = torch.nn.functional.embedding(w.to(torch.int32), _FP4_BYTE.to(torch.bfloat16)).view(w.shape[0], -1, block)
    return (vals * torch.exp2(s.float() - 127.0).to(torch.bfloat16).unsqueeze(-1)).view(w.shape[0], -1)


def _mimo_weights(chips):
    """256 distinct random experts (bf16 ~13 GB on the host)."""
    K = MiMoV2FlashBlockConfig
    g = torch.Generator().manual_seed(17)
    gate = _bf16_gate(K.NUM_ROUTED_EXPERTS, K.EMB_SIZE, g)
    routed = _bf16_experts(K.NUM_ROUTED_EXPERTS, K.EMB_SIZE, K.MOE_INTERMEDIATE_SIZE, g)
    return {"gate_weights": gate, "routed_expert_weights": routed}


_PROJ = ("gate_proj", "up_proj", "down_proj")


def _mimo_ckpt_weights(chips):
    """Layer MIMO_LAYER's real MoE weights (dequantized MXFP4 -> bf16, exact); skips without the extracted layer."""
    from safetensors.torch import load_file

    path = Path(MIMO_EXTRACTED) / f"layer_{MIMO_LAYER}.raw.safetensors"
    if not path.exists():
        pytest.skip(f"no extracted MiMo layer at {path} ($MIMO_V2_EXTRACTED)")
    raw = load_file(str(path))
    p = "mlp.experts."
    routed = [
        {n: _dequant_mxfp4(raw[f"{p}{e}.{n}.weight"], raw[f"{p}{e}.{n}.weight_scale"]) for n in _PROJ}
        for e in range(MiMoV2FlashBlockConfig.NUM_ROUTED_EXPERTS)
    ]
    gate = {
        "weight": raw["mlp.gate.weight"].to(torch.bfloat16),
        "e_score_correction_bias": raw["mlp.gate.e_score_correction_bias"].float(),
    }
    return {"gate_weights": gate, "routed_expert_weights": routed}


def _mimo_ckpt_inputs(chunk):
    """($MIMO_BLOCK_IO's x, its reference) when it holds `chunk` rows of layer MIMO_LAYER, else None (random x)."""
    io = os.environ.get("MIMO_BLOCK_IO")
    if not io or not Path(io).exists():
        return None
    d = torch.load(io)
    if d["x"].shape[0] != chunk or int(d["layer"]) != MIMO_LAYER:
        return None
    return d["x"].to(torch.bfloat16), d["ref"].float()


def _mimo_reference(x, sd):
    """MiMo-V2's MoE in fp32 (modeling_mimo_v2.py MiMoV2MoEGate / MiMoV2MoE): scores sigmoid(fp32 logits), top-8 of
    scores + bias (one group), the scores renormalized (+1e-20) x 1.0; experts down(silu(gate) * up)."""
    K = MiMoV2FlashBlockConfig
    gate, routed = sd["gate_weights"], sd["routed_expert_weights"]
    x = x.float()
    scores = torch.sigmoid(x @ gate["weight"].float().T)
    ids = (scores + gate["e_score_correction_bias"].float()).topk(K.NUM_EXPERTS_PER_TOKEN, dim=-1).indices
    w = scores.gather(-1, ids)
    w = w / (w.sum(-1, keepdim=True) + 1e-20) * K.ROUTE_SCALE
    acc = torch.zeros_like(x)
    for e in torch.unique(ids).tolist():
        tok, kk = (ids == e).nonzero(as_tuple=True)
        r = routed[e]
        h = torch.nn.functional.silu(x[tok] @ r["gate_proj"].float().T) * (x[tok] @ r["up_proj"].float().T)
        acc.index_add_(0, tok, (h @ r["down_proj"].float().T) * w[tok, kk].unsqueeze(1))
    return acc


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


def _bf16_gate(E, hidden, g):
    return {
        "weight": (torch.randn(E, hidden, generator=g) * hidden**-0.5).to(torch.bfloat16),
        "e_score_correction_bias": (torch.randn(E, generator=g) * 0.01).to(torch.float32),
    }


def _glm_weights(chips):
    K = GLM53Config
    g = torch.Generator().manual_seed(3)
    gate = _bf16_gate(K.NUM_ROUTED_EXPERTS, K.EMB_SIZE, g)
    routed = _bf16_experts(K.NUM_ROUTED_EXPERTS, K.EMB_SIZE, K.MOE_INTERMEDIATE_SIZE, g)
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
    """K3's weights from init_helpers' creators and seeds (as TtMoe's K3 test made them); the routed experts one chip's
    worth repeated on every chip (896 distinct experts would take the host ~120 GB)."""
    from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import (
        create_gate_weights,
        create_latent_weights,
        create_shared_expert_weights,
        create_torch_expert_weights,
    )

    K = KimiK3Config
    H, Hr, E = K.EMB_SIZE, K.ROUTED_EXPERT_HIDDEN_SIZE, K.NUM_ROUTED_EXPERTS
    epc = E // chips
    pool = create_torch_expert_weights(epc, Hr, K.MOE_INTERMEDIATE_SIZE, seed=1234)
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
    acc = torch.zeros(x.shape[0], h.shape[1])
    for e in torch.unique(ids).tolist():
        tok, kk = (ids == e).nonzero(as_tuple=True)
        r = routed[e]
        a = situ(h[tok] @ r["gate_proj"].float().T, h[tok] @ r["up_proj"].float().T)
        acc.index_add_(0, tok, (a @ r["down_proj"].float().T) * w[tok, kk].unsqueeze(1))
    acc = acc * torch.rsqrt(acc.pow(2).mean(-1, keepdim=True) + K.RMS_NORM_EPS) * latent["norm"].float()
    y = acc @ latent["up_proj"].float().T
    return y + situ(x @ shared["gate_proj"].float().T, x @ shared["up_proj"].float().T) @ shared["down_proj"].float().T


def _dsv41_weights(chips):
    K = DeepSeekV41FlashConfig
    g = torch.Generator().manual_seed(11)
    gate = _bf16_gate(K.NUM_ROUTED_EXPERTS, K.EMB_SIZE, g)
    routed = _bf16_experts(K.NUM_ROUTED_EXPERTS, K.EMB_SIZE, K.MOE_INTERMEDIATE_SIZE, g)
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


def _m3_weights(chips):
    """128 distinct experts (bf16 ~14 GB on the host, less than GLM-5.3's 256)."""
    K = MiniMaxM3BlockConfig
    g = torch.Generator().manual_seed(13)
    gate = _bf16_gate(K.NUM_ROUTED_EXPERTS, K.EMB_SIZE, g)
    routed = _bf16_experts(K.NUM_ROUTED_EXPERTS, K.EMB_SIZE, K.MOE_INTERMEDIATE_SIZE, g)
    shared = _bf16_experts(1, K.EMB_SIZE, K.SHARED_INTERMEDIATE_SIZE, g)[0]
    return {"gate_weights": gate, "routed_expert_weights": routed, "shared_expert_weights": shared}


def _m3_noshared_weights(chips):
    """M3's router and routed experts (the same seeded draws as _m3_weights), no shared expert."""
    sd = _m3_weights(chips)
    return {"gate_weights": sd["gate_weights"], "routed_expert_weights": sd["routed_expert_weights"]}


def _m3_reference(x, sd):
    """MiniMax-M3's MoE in fp32 (minimax_m3/reference/model.py's sparse MoE): scores sigmoid(logits), top-4 of scores +
    bias, the scores renormalized x 2.0; experts down(swiglu_oai(gate, up)), swiglu_oai(g, u) = (clamp(u, +-7) + 1) *
    g' sigmoid(1.702 g'), g' = min(g, 7); plus the shared expert the same."""
    K = MiniMaxM3BlockConfig
    a, L = K.SWIGLU_ALPHA, K.SWIGLU_LIMIT

    def glu(g, u):
        g = g.clamp(max=L)
        return (u.clamp(-L, L) + 1.0) * g * torch.sigmoid(a * g)

    gate, routed, shared = sd["gate_weights"], sd["routed_expert_weights"], sd.get("shared_expert_weights")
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
    if shared is None:  # (no shared expert: the routed experts alone)
        return acc
    return acc + glu(x @ shared["gate_proj"].float().T, x @ shared["up_proj"].float().T) @ shared["down_proj"].float().T


# The last seeded state dict built, by (model, chips): GLM-5.3's 256 distinct experts take ~65 s of host randn, so the
# cases of one process share it. Read-only after it is built: the adapter and the host references only read it.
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
    layer: int = 1  # (the layer index the random-weight block is built as)
    x_scale: float = 1.0  # (the random input's scale)
    weka: bool = False  # real layers + golden activations on Weka
    # chunk -> (x [S, H] bf16, the reference output [S, H] fp32) to run on instead of the random x; None (or it
    # returning None): random x and `reference`
    inputs: Optional[Callable[[int], Optional[tuple]]] = None

    def state_dict(self, chips: int) -> dict:
        """weights(chips), reused while the process asks for the same (model, chips) (one entry kept: the host holds one
        model's experts at a time)."""
        key = (self.name, chips)
        if key not in _STATE_DICT_CACHE:
            _STATE_DICT_CACHE.clear()
            _STATE_DICT_CACHE[key] = self.weights(chips)
        return _STATE_DICT_CACHE[key]

    def mesh_params(self, trace_region: int = 64 << 20) -> dict:
        width = getattr(self.cfg, "ROUTED_EXPERT_HIDDEN_SIZE", None) or self.cfg.EMB_SIZE
        return dict(
            fabric_payload_size=moe_block_fabric_payload(width),
            worker_l1_size=ttnn._ttnn.device.DEFAULT_WORKER_L1_SIZE,
            # (the model's L1_SMALL_SIZE, else the block's words' slab and the allocator's 64 B alignment; + the perf
            # test's barrier: its all-gathers' semaphores go in L1_SMALL - DSv4.1's mesh opened with exactly the block's
            # 2368 B had none left)
            l1_small_size=max(getattr(self.cfg, "L1_SMALL_SIZE", 0), moe_block_words_slab(self.cfg) + 64)
            + BARRIER_L1_SMALL,
            trace_region_size=trace_region,
        )


MODELS = {
    "glm53": BlockModel("glm53", GLM53Config, _glm_weights, _glm_reference, pcc=0.982, layer=6, x_scale=0.5),
    "kimi_k3": BlockModel("kimi_k3", KimiK3Config, _k3_weights, _k3_reference, pcc=0.965, weka=True),
    # K3.1: K3's MoE through K3.1's adapter, with K3.1's L1_SMALL_SIZE
    "kimi_k3_1": BlockModel("kimi_k3_1", KimiK31Config, _k3_weights, _k3_reference, pcc=0.965),
    "dsv41_flash": BlockModel("dsv41_flash", DeepSeekV41FlashConfig, _dsv41_weights, _dsv41_reference, pcc=0.98),
    "minimax_m3": BlockModel("minimax_m3", MiniMaxM3BlockConfig, _m3_weights, _m3_reference, pcc=0.98, layer=3),
    # M3 without its shared expert: the block's no-shared-expert path (the head lands x, routes and preps only)
    "minimax_m3_noshared": BlockModel(
        "minimax_m3_noshared", MiniMaxM3NoSharedBlockConfig, _m3_noshared_weights, _m3_reference, pcc=0.98, layer=3
    ),
    # MiMo-V2.6-Flash (no shared expert): random weights, and a real layer (the checkpoint's extracted layer; with
    # $MIMO_BLOCK_IO its real-token input and the HF MLP's output)
    # (random bf16 gaussians rounded to bfloat4_b lose more than the checkpoint's MXFP4 experts: 0.979 on 2x4 c5120)
    "mimo_v2_flash": BlockModel("mimo_v2_flash", MiMoV2FlashBlockConfig, _mimo_weights, _mimo_reference, pcc=0.975),
    "mimo_v2_flash_ckpt": BlockModel(
        "mimo_v2_flash_ckpt",
        MiMoV2FlashBlockConfig,
        _mimo_ckpt_weights,
        _mimo_reference,
        pcc=0.97,
        layer=MIMO_LAYER,
        inputs=_mimo_ckpt_inputs,
    ),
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
    # The 4x4 prefill stage as #61481 runs it: one tray half, SP on the axis-1 ring, TP on the axis-0 line (run with
    # TT_MESH_GRAPH_DESC_PATH = experimental_descriptors/single_bh_galaxy_tray_half_sp1_graph_descriptor.textproto and
    # TT_VISIBLE_DEVICES = the half's 16 chips, gen_pipeline_binding.py --layout 4x4) - the block on the transposed mesh
    "4x4-sp1": ((4, 4), torus_x_device_params, "mesh-4x4"),
    # MiniMax-M3 on a 4x2 stage (SP 4 x TP 2, one tray's 8 chips, plain Fabric2D: run with TT_MESH_GRAPH_DESC_PATH =
    # experimental_descriptors/single_bh_galaxy_sub_4x2_graph_descriptor.textproto and TT_VISIBLE_DEVICES = 0-7)
    "4x2": ((4, 2), fabric2d_device_params, "mesh-4x2"),
    # The 4x4 stage on the single-Galaxy [RING, RING] carve (sparse MLA's "Galaxy 4x4 subtorus"): SP on mesh axis 1 as
    # on 4x4-sp1, rings on both axes (run through tests/run_subtorus_4x4_tests.sh, which narrows the Galaxy to the
    # carve's 16 chips and the xy4 descriptor; its row selector matches the "-xy4" in the id)
    "xy4-sp1": ((4, 4), torus_xy_device_params, "mesh-4x4"),
}
MESH_SP_AXIS = {"4x4-sp1": 1, "xy4-sp1": 1}  # (the mesh axis SP runs on; 0 elsewhere)
