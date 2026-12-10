# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Op tests for the Ming-Image MLLM (BailingMoeV2): partial-rotary video_rope, the MultiRouter gate and the
sparse routed experts, against the reference code of Ming-Image (MING_CODE) with the checkpoint's layer-1
weights (MING_WEIGHTS) when present.

The MLLM prefill sequence is [prompt, <start>, 256 query tokens, <end>]; 333 tokens for the spec prompts
(a 75-token prompt), run padded to a multiple of 32. 320 is a second length.
"""

from __future__ import annotations

import ast
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.encoders.ming_image import ops
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.utils import tensor as tensor_utils
from models.tt_dit.utils.check import assert_quality
from models.tt_dit.utils.test import line_params

# MING_CODE: a checkout of https://github.com/inclusionAI/Ming-Image (reference code, required).
# MING_WEIGHTS: the inclusionAI/Ming-Image-0.2-Design checkpoint (optional: random weights otherwise).
MING_CODE = Path(os.environ.get("MING_CODE", "Ming-Image"))
MING_WEIGHTS = Path(os.environ.get("MING_WEIGHTS", "Ming-Image-0.2-Design"))

HIDDEN = 2048
NUM_HEADS = 16
NUM_KV_HEADS = 4
HEAD_DIM = 128
NUM_EXPERTS = 256
TOP_K = 8
NUM_QUERY_TOKENS = 256
LAYER = 1  # first MoE layer
PREFIX = f"model.model.layers.{LAYER}."

MESH = [pytest.param((4, 8), id="4x8")]
SEQ_LENS = [pytest.param(333, id="s333"), pytest.param(320, id="s320")]


# ---------------------------------------------------------------------------------------------------
# reference code and weights
# ---------------------------------------------------------------------------------------------------

_REF = None


def ming_reference() -> SimpleNamespace:
    """The reference functions of modeling_bailing_moe_v2.py: imported, or (if the module's transformers
    imports do not resolve in this environment) the needed top-level definitions executed from its source."""
    global _REF
    if _REF is not None:
        return _REF
    sys.path.insert(0, str(MING_CODE))
    try:
        import modeling_bailing_moe_v2 as module  # noqa: PLC0415

        _REF = SimpleNamespace(**{k: getattr(module, k) for k in dir(module)})
        logger.info("reference: imported modeling_bailing_moe_v2")
        return _REF
    except Exception as e:  # noqa: BLE001
        logger.warning(f"reference import failed ({type(e).__name__}: {e}); executing its definitions")
    path = MING_CODE / "modeling_bailing_moe_v2.py"
    tree = ast.parse(path.read_text())
    names = {"rotate_half", "apply_3d_rotary_pos_emb", "get_t_scale_rope_index", "BailingMoeV2Gate"}
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    import typing  # noqa: PLC0415

    namespace = {
        "torch": torch,
        "nn": torch.nn,
        "F": torch.nn.functional,
        "math": math,
        **{k: getattr(typing, k) for k in ("Optional", "Tuple", "List", "Union")},
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)  # noqa: S102
    _REF = SimpleNamespace(**namespace)
    return _REF


def llm_config() -> dict:
    return json.loads((MING_WEIGHTS / "mllm" / "config.json").read_text())["llm_config"]


def load_layer_weights(keys: list[str]) -> dict[str, torch.Tensor] | None:
    """The given checkpoint tensors (names under PREFIX), or None when the checkpoint is not there."""
    mllm = MING_WEIGHTS / "mllm"
    if not (MING_WEIGHTS / ".complete").exists():
        return None
    from safetensors import safe_open  # noqa: PLC0415

    index = json.loads((mllm / "model.safetensors.index.json").read_text())["weight_map"]
    out = {}
    by_file: dict[str, list[str]] = {}
    for key in keys:
        by_file.setdefault(index[PREFIX + key], []).append(key)
    for filename, file_keys in by_file.items():
        with safe_open(str(mllm / filename), framework="pt") as f:
            for key in file_keys:
                out[key] = f.get_tensor(PREFIX + key)
    return out


def gate_weights() -> tuple[dict[str, torch.Tensor], str]:
    keys = [
        "mlp.gate.weight",
        "mlp.gate.expert_bias",
        "mlp.image_gate.weight",
        "mlp.image_gate.expert_bias",
        "post_attention_layernorm.weight",
    ]
    weights = load_layer_weights(keys)
    if weights is not None:
        return weights, f"checkpoint layer {LAYER}"
    torch.manual_seed(1)
    weights = {
        "mlp.gate.weight": torch.randn(NUM_EXPERTS, HIDDEN) * 0.02,
        "mlp.gate.expert_bias": torch.randn(NUM_EXPERTS) * 0.05,
        "mlp.image_gate.weight": torch.randn(NUM_EXPERTS, HIDDEN) * 0.02,
        "mlp.image_gate.expert_bias": torch.randn(NUM_EXPERTS) * 0.05,
        "post_attention_layernorm.weight": torch.ones(HIDDEN),
    }
    return {k: v.bfloat16() for k, v in weights.items()}, "random"


def prompt_layout(seq_len: int) -> tuple[int, torch.Tensor]:
    """Prompt length and the per-token image (query-token) mask of a seq_len-token MLLM input."""
    prompt_len = seq_len - NUM_QUERY_TOKENS - 2
    mask = torch.zeros(seq_len, dtype=torch.bool)
    mask[prompt_len + 1 : prompt_len + 1 + NUM_QUERY_TOKENS] = True
    return prompt_len, mask


def router_input(seq_len: int, norm_weight: torch.Tensor) -> torch.Tensor:
    """Hidden states as the router sees them: RMS-normalized, times the layer's post-attention norm weight."""
    torch.manual_seed(0)
    x = torch.randn(seq_len, HIDDEN)
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    return (x * norm_weight.float()).bfloat16()


def reference_routing(
    x: torch.Tensor, image_mask: torch.Tensor, weights: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    """BailingMoeV2SparseMoeBlock's MultiRouter routing: (topk_idx [S, 8], topk_weight [S, 8] fp32)."""
    ref = ming_reference()
    cfg = llm_config()
    config = SimpleNamespace(
        num_experts_per_tok=cfg["num_experts_per_tok"],
        num_experts=cfg["num_experts"],
        n_group=cfg["n_group"],
        topk_group=cfg["topk_group"],
        hidden_size=cfg["hidden_size"],
        routed_scaling_factor=cfg["routed_scaling_factor"],
    )
    gates = {}
    for name in ("gate", "image_gate"):
        gate = ref.BailingMoeV2Gate(config)
        gate.weight.data.copy_(weights[f"mlp.{name}.weight"].float())
        gate.expert_bias.data = weights[f"mlp.{name}.expert_bias"]  # dtype as loaded, as in the reference
        gates[name] = gate
    with torch.no_grad():
        image_idx, image_w, _ = gates["image_gate"](x)
        text_idx, text_w, _ = gates["gate"](x)
    m = image_mask.view(-1, 1)
    topk_idx = image_idx * m + text_idx * torch.logical_not(m)
    topk_weight = image_w * m + text_w * torch.logical_not(m)
    return topk_idx, topk_weight


def check(name: str, expected: torch.Tensor, found: torch.Tensor, *, pcc: float = 0.9999, rmse: float = 0.01) -> None:
    """Log PCC and RMSE/std with more digits than assert_quality, then assert the bars."""
    a = expected.detach().flatten().double()
    b = found.detach().flatten().double()
    pcc_found = torch.corrcoef(torch.stack([a, b]))[0, 1].item()
    rmse_found = (a - b).pow(2).mean().sqrt().item() / a.std().item()
    logger.info(f"METRIC {name}: PCC {pcc_found:.6f} (bar {pcc}), RMSE/std {rmse_found * 100:.3f} % (bar {rmse * 100} %)")
    assert_quality(expected, found, pcc=pcc, relative_rmse=rmse)


def pad_rows(x: torch.Tensor, rows: int) -> torch.Tensor:
    return torch.nn.functional.pad(x, (0, 0, 0, rows - x.shape[0]))


# ---------------------------------------------------------------------------------------------------
# video_rope
# ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mesh_device", MESH, indirect=True)
@pytest.mark.parametrize("device_params", [line_params], indirect=True)
@pytest.mark.parametrize("seq_len", SEQ_LENS)
@pytest.mark.parametrize("variant", ["slice_concat", "permuted_full"])
def test_video_rope(*, mesh_device: ttnn.MeshDevice, seq_len: int, variant: str) -> None:
    ref = ming_reference()
    cfg = llm_config()
    prompt_len, _ = prompt_layout(seq_len)

    # positions: ours vs the reference's get_t_scale_rope_index on the token ids of the layout
    start, patch, end = cfg["image_start_token"], cfg["image_patch_token"], cfg["image_end_token"]
    torch.manual_seed(0)
    input_ids = torch.cat(
        [
            torch.randint(0, 150000, (prompt_len,)),
            torch.tensor([start]),
            torch.full((NUM_QUERY_TOKENS,), patch),
            torch.tensor([end]),
        ]
    ).unsqueeze(0)
    config = SimpleNamespace(
        spatial_merge_size=cfg["spatial_merge_size"],
        image_patch_token=patch,
        video_patch_token=cfg["video_patch_token"],
        image_start_token=start,
        video_start_token=cfg["video_start_token"],
    )
    image_grid_thw = torch.tensor([[1, 2, 2 * NUM_QUERY_TOKENS]])
    ref_pos, _ = ref.get_t_scale_rope_index(config, input_ids, image_grid_thw, None, None, scale_factor=2.0)
    pos = ops.video_rope_position_ids(prompt_len, NUM_QUERY_TOKENS)
    assert torch.equal(ref_pos[:, 0, :], pos), "position ids differ from get_t_scale_rope_index"
    assert not torch.equal(pos[0], pos[2]), "expected the query block's w axis to differ from t"

    # reference cos/sin as BailingMoeV2RotaryEmbedding3D builds them: [3, 1, S, 64] fp32 → bf16
    rope_dim = int(HEAD_DIM * cfg["partial_rotary_factor"])
    inv_freq = 1.0 / (cfg["rope_theta"] ** (torch.arange(0, rope_dim, 2, dtype=torch.int64).float() / rope_dim))
    inv_freq_expanded = inv_freq[None, None, :, None].float().expand(3, 1, -1, 1)
    freqs = (inv_freq_expanded @ ref_pos[:, :, None, :].float()).transpose(2, 3)
    emb = torch.cat((freqs, freqs), dim=-1)
    ref_cos, ref_sin = emb.cos().bfloat16(), emb.sin().bfloat16()

    q = torch.randn(1, NUM_HEADS, seq_len, HEAD_DIM).bfloat16()
    k = torch.randn(1, NUM_KV_HEADS, seq_len, HEAD_DIM).bfloat16()
    q_ref, k_ref = ref.apply_3d_rotary_pos_emb(
        q, k, ref_cos, ref_sin, mrope_section=[8, 12, 12], rope_type=cfg["rope_scaling"]["type"]
    )

    # device, at the padded length the MLLM runs at (pad positions get position 0)
    padded = math.ceil(seq_len / 32) * 32
    cos, sin = ops.video_rope_cos_sin(
        pos, head_dim=HEAD_DIM, partial_rotary_factor=cfg["partial_rotary_factor"], theta=cfg["rope_theta"]
    )
    cos = torch.cat([cos, torch.ones(padded - seq_len, rope_dim, dtype=cos.dtype)])
    sin = torch.cat([sin, torch.zeros(padded - seq_len, rope_dim, dtype=sin.dtype)])
    perm = ops.partial_rope_head_permutation(HEAD_DIM, rope_dim)
    if variant == "permuted_full":
        cos, sin = ops.permuted_full_cos_sin(cos, sin, HEAD_DIM)
    tt_cos, tt_sin = ops.rope_tables_to_device(cos, sin, device=mesh_device)

    for name, x, x_ref in (("q", q, q_ref), ("k", k, k_ref)):
        x_in = torch.nn.functional.pad(x, (0, 0, 0, padded - seq_len))
        if variant == "permuted_full":
            x_in = x_in[..., perm]
            tt_x = tensor_utils.from_torch(x_in, device=mesh_device)
            tt_out = ttnn.experimental.rotary_embedding_hf(tt_x, tt_cos, tt_sin, is_decode_mode=False)
            out = tensor_utils.to_torch(tt_out)[..., torch.argsort(perm)]
        else:
            tt_x = tensor_utils.from_torch(x_in, device=mesh_device)
            out = tensor_utils.to_torch(ops.apply_partial_rope(tt_x, tt_cos, tt_sin))
        out = out[:, :, :seq_len]
        logger.info(f"video_rope {variant} {name} {list(x.shape)}")
        check(f"video_rope {variant} {name} S={seq_len}", x_ref.float(), out.float())
        # the pass-through half is untouched
        assert torch.equal(out[..., rope_dim:].bfloat16(), x[..., rope_dim:])


# ---------------------------------------------------------------------------------------------------
# MultiRouter gate
# ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mesh_device", MESH, indirect=True)
@pytest.mark.parametrize("device_params", [line_params], indirect=True)
@pytest.mark.parametrize("seq_len", SEQ_LENS)
def test_moe_gate(*, mesh_device: ttnn.MeshDevice, seq_len: int) -> None:
    impl = "fp32"
    weights, source = gate_weights()
    logger.info(f"gate weights: {source}")
    for name in ("gate", "image_gate"):
        b = weights[f"mlp.{name}.expert_bias"]
        logger.info(f"{name}.expert_bias dtype {b.dtype} min {b.min():.4f} max {b.max():.4f} std {b.float().std():.4f}")
    _, image_mask = prompt_layout(seq_len)
    x = router_input(seq_len, weights["post_attention_layernorm.weight"])
    ref_idx, ref_w = reference_routing(x, image_mask, weights)
    logger.info("reference precision: fp32 logits, sigmoid, bias add, selection and weights")

    padded = math.ceil(seq_len / 32) * 32
    gate = ops.MingMoeGate(
        mesh_device=mesh_device,
        text_weight=weights["mlp.gate.weight"],
        text_bias=weights["mlp.gate.expert_bias"],
        image_weight=weights["mlp.image_gate.weight"],
        image_bias=weights["mlp.image_gate.expert_bias"],
    )
    tt_x = tensor_utils.from_torch(pad_rows(x, padded).reshape(1, 1, padded, HIDDEN), device=mesh_device)
    tt_mask = ops.image_mask_to_device(pad_rows(image_mask.float().view(-1, 1), padded).view(-1), NUM_EXPERTS, device=mesh_device)

    # fp32 sigmoid accuracy on device, vs torch
    logits, _ = gate.select_logits_and_bias(tt_x, tt_mask)
    logits_host = tensor_utils.to_torch(logits)[0, 0, :seq_len]
    s = tensor_utils.to_torch(ops.MingMoeGate.sigmoid(logits))[0, 0, :seq_len]
    logger.info(f"sigmoid max abs error {(s - torch.sigmoid(logits_host)).abs().max().item():.3e}")
    tt_w, tt_idx = gate.forward(tt_x, tt_mask)

    idx = tensor_utils.to_torch(tt_idx).reshape(padded, TOP_K)[:seq_len].long()
    w = tensor_utils.to_torch(tt_w).float().reshape(padded, TOP_K)[:seq_len]

    ref_sorted, ref_order = ref_idx.sort(dim=-1)
    dev_sorted, dev_order = idx.sort(dim=-1)
    agree = (ref_sorted == dev_sorted).all(dim=-1)
    mismatched = int((~agree).sum())
    rate = mismatched / seq_len
    differing_slots = int((ref_sorted != dev_sorted).sum())
    logger.info(
        f"gate {impl} S={seq_len}: index sets agree on {seq_len - mismatched}/{seq_len} tokens "
        f"(mismatch rate {rate:.4f}, {differing_slots} differing sorted slots); "
        f"image tokens mismatched {int((~agree & image_mask).sum())}"
    )
    ref_w_sorted = ref_w.gather(-1, ref_order)[agree]
    dev_w_sorted = w.gather(-1, dev_order)[agree]
    check(f"gate {impl} weights at agreeing tokens S={seq_len}", ref_w_sorted, dev_w_sorted)
    assert rate <= 0.01, f"fp32 routing disagrees with the reference on {mismatched} tokens"


# ---------------------------------------------------------------------------------------------------
# sparse routed experts
# ---------------------------------------------------------------------------------------------------


def expert_weights() -> tuple[dict[str, torch.Tensor], str]:
    keys = [f"mlp.experts.{e}.{n}.weight" for e in range(NUM_EXPERTS) for n in ("gate_proj", "up_proj", "down_proj")]
    keys += [f"mlp.shared_experts.{n}.weight" for n in ("gate_proj", "up_proj", "down_proj")]
    state = load_layer_weights(keys)
    if state is not None:
        return ops.expert_weights_from_state_dict(state, "mlp.", NUM_EXPERTS), f"checkpoint layer {LAYER}"
    torch.manual_seed(2)
    inter = 512
    s = 0.02
    return {
        "gate_proj": (torch.randn(NUM_EXPERTS, inter, HIDDEN) * s).bfloat16(),
        "up_proj": (torch.randn(NUM_EXPERTS, inter, HIDDEN) * s).bfloat16(),
        "down_proj": (torch.randn(NUM_EXPERTS, HIDDEN, inter) * s).bfloat16(),
        "shared_gate_proj": (torch.randn(inter, HIDDEN) * s).bfloat16(),
        "shared_up_proj": (torch.randn(inter, HIDDEN) * s).bfloat16(),
        "shared_down_proj": (torch.randn(HIDDEN, inter) * s).bfloat16(),
    }, "random"


def reference_experts(x: torch.Tensor, idx: torch.Tensor, w: torch.Tensor, weights: dict[str, torch.Tensor]):
    """sum_k w[s, k] * expert_{idx[s, k]}(x_s) + shared(x_s), in fp32 from the bf16 weights and input."""

    def swiglu(h, g, u, d):
        return (torch.nn.functional.silu(h @ g.float().T) * (h @ u.float().T)) @ d.float().T

    xf = x.float()
    out = torch.zeros_like(xf)
    for e in idx.unique().tolist():
        tokens, slots = (idx == e).nonzero(as_tuple=True)
        y = swiglu(xf[tokens], weights["gate_proj"][e], weights["up_proj"][e], weights["down_proj"][e])
        out.index_add_(0, tokens, y * w[tokens, slots].unsqueeze(-1))
    routed = out.clone()
    out += swiglu(xf, weights["shared_gate_proj"], weights["shared_up_proj"], weights["shared_down_proj"])
    return out, routed


@pytest.mark.parametrize("mesh_device", MESH, indirect=True)
@pytest.mark.parametrize("device_params", [line_params], indirect=True)
@pytest.mark.parametrize("seq_len", SEQ_LENS)
def test_sparse_experts(*, mesh_device: ttnn.MeshDevice, seq_len: int) -> None:
    gweights, gsource = gate_weights()
    eweights, esource = expert_weights()
    logger.info(f"gate weights: {gsource}; expert weights: {esource}")
    _, image_mask = prompt_layout(seq_len)
    x = router_input(seq_len, gweights["post_attention_layernorm.weight"])
    idx, w = reference_routing(x, image_mask, gweights)
    ref_out, ref_routed = reference_experts(x, idx, w, eweights)

    padded = math.ceil(seq_len / 32) * 32
    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=1, topology=ttnn.Topology.Linear)
    experts = ops.MingSparseExperts(
        mesh_device=mesh_device,
        ccl_manager=ccl_manager,
        gate_proj=eweights["gate_proj"],
        up_proj=eweights["up_proj"],
        down_proj=eweights["down_proj"],
        shared_gate_proj=eweights["shared_gate_proj"],
        shared_up_proj=eweights["shared_up_proj"],
        shared_down_proj=eweights["shared_down_proj"],
    )
    plan = experts.plan(idx, w, padded)
    st = plan.stats
    logger.info(
        f"sparsity S={seq_len}: {st['rows_per_device']} expert rows per device "
        f"(dense would be {st['dense_rows_per_device']}), rows per slot {st['rows_per_slot']}, "
        f"max tokens per expert {st['max_tokens_per_expert']}, active experts {st['active_experts']}"
    )
    tt_x = tensor_utils.from_torch(pad_rows(x, padded).reshape(1, 1, padded, HIDDEN), device=mesh_device)
    routed = tensor_utils.to_torch(experts.forward_routed(tt_x, plan))[0, 0, :seq_len].float()
    out = tensor_utils.to_torch(experts.forward(tt_x, plan))[0, 0, :seq_len].float()

    check(f"routed experts S={seq_len}", ref_routed, routed)
    check(f"routed+shared experts S={seq_len}", ref_out, out)

    # routing given on device (no host plan): every local expert on every row, same sums as the host plan
    pad = (0, 0, 0, padded - seq_len)
    tt_idx = tensor_utils.from_torch(
        torch.nn.functional.pad(idx.float(), pad).reshape(1, 1, padded, TOP_K), device=mesh_device, dtype=ttnn.float32
    )
    tt_w = tensor_utils.from_torch(
        torch.nn.functional.pad(w.float(), pad).reshape(1, 1, padded, TOP_K), device=mesh_device, dtype=ttnn.float32
    )
    dense = tensor_utils.to_torch(experts.forward_dense(tt_x, tt_w, tt_idx))[0, 0, :seq_len].float()
    check(f"routed+shared experts, device routing S={seq_len}", ref_out, dense)
    differ = int((dense != out).sum())
    logger.info(f"device routing vs host plan S={seq_len}: {differ}/{out.numel()} elements differ, max abs diff {(dense - out).abs().max().item():.3e}")
    assert differ == 0, "device routing differs from the host plan"
