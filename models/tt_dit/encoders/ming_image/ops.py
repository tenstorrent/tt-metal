# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Parts of the two Ming-Image text encoders: the shared decoder layer with Ming's weight names, checkpoint reading, the
rotary tables, and the mixture of experts of the MLLM (BailingMoeV2)."""

from __future__ import annotations

import json
from pathlib import Path

import torch

import ttnn

from ...layers.module import Module, Parameter
from ...parallel.manager import CCLManager
from ...utils import tensor as tensor_utils
from ..transformer import LINEAR_DTYPE, FeedForward, TransformerContext, TransformerEncoderLayer

# Hugging Face names (Qwen2 and BailingMoeV2) -> names in encoders/transformer.py
_RENAMES = (
    ("self_attn.", "attn."),
    ("attention.", "attn."),
    ("dense.", "o_proj."),
    ("input_layernorm.", "attn_norm."),
    ("post_attention_layernorm.", "ff_norm."),
    ("mlp.", "ff."),
    ("gate_proj.", "gate."),
    ("up_proj.", "linear_in."),
    ("down_proj.", "linear_out."),
)


def read_safetensors(folder: Path, *prefixes: str, strip: str = "") -> dict[str, torch.Tensor]:
    """The tensors of a (sharded or single-file) checkpoint folder whose key starts with one of `prefixes`, keyed
    without `strip`."""
    from safetensors import safe_open

    index = folder / "model.safetensors.index.json"
    if index.exists():
        files = {file for key, file in json.loads(index.read_text())["weight_map"].items() if key.startswith(prefixes)}
    else:
        files = {"model.safetensors"}
    state = {}
    for file in sorted(files):
        with safe_open(folder / file, framework="pt") as f:
            state |= {key.removeprefix(strip): f.get_tensor(key) for key in f.keys() if key.startswith(prefixes)}
    return state


def replicated_context(mesh_device: ttnn.MeshDevice) -> TransformerContext:
    """No parallelism: every device holds the whole weights, and no layer needs a CCL manager."""
    return TransformerContext(device=mesh_device, tp_axis=None, ccl_manager=None, sp_axis=None, fsdp_axis=None)


def use_bf16_weights(module: Module) -> None:
    """Load the linears the shared layers create as bf8 in bf16, the dtype of Ming's checkpoint. Call before loading."""
    for _, parameter in module.named_parameters():
        if parameter.dtype == LINEAR_DTYPE:
            parameter.dtype = ttnn.bfloat16
    for _, child in module.named_children():
        use_bf16_weights(child)


class MingEncoderLayer(TransformerEncoderLayer):
    """The shared pre-norm decoder layer, replicated, loading Hugging Face weight names. `config`: either encoder's."""

    def __init__(self, config, *, qkv_bias: bool, qk_norm: bool, mesh_device: ttnn.MeshDevice) -> None:
        super().__init__(
            head_size=config.head_dim,
            embed_size=config.hidden_size,
            num_heads=config.num_heads,
            num_kv_heads=config.num_kv_heads,
            ff_size=config.intermediate_size,
            norm_eps=config.norm_eps,
            attn_qkv_bias=qkv_bias,
            attn_out_bias=False,
            attn_qk_norm=qk_norm,
            attn_qkv_dtype=ttnn.bfloat16,
            cache_id=None,
            ctx=replicated_context(mesh_device),
        )
        use_bf16_weights(self)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        for key in list(state):
            name = key
            for old, new in _RENAMES:
                name = name.replace(old, new)
            state[name] = state.pop(key)


def inverse_frequencies(dim: int, theta: float) -> torch.Tensor:
    return 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))


def rope_tables(angles: torch.Tensor, *, device: ttnn.MeshDevice) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    """cos and sin [1, S, head_dim] for the fp32 angles [S, head_dim / 2] of the rotary pairs (i, i + head_dim / 2)."""
    emb = torch.cat([angles, angles], dim=-1).unsqueeze(0)
    return tuple(tensor_utils.from_torch(t.bfloat16(), device=device) for t in (emb.cos(), emb.sin()))


def video_rope_position_ids(prompt_len: int, num_query_tokens: int) -> torch.Tensor:
    """The (3, S) positions `get_t_scale_rope_index` gives the text-to-image layout.

    The sequence is [prompt (prompt_len tokens), <start>, num_query_tokens query tokens, <end>]. The query
    tokens are one image of grid (1, 2, 2 * num_query_tokens), i.e. an LLM grid t=1, h=1, w=num_query_tokens.
    Text counts up on all three axes; the query block takes t = h = (text length), w centered on it
    ("body-diagonal symmetry"); the token after it continues at t + 1.
    """
    text_len = prompt_len + 1
    text = torch.arange(text_len).expand(3, -1)
    w = torch.arange(num_query_tokens) - (num_query_tokens - 1) // 2 + text_len
    full = torch.full((num_query_tokens,), text_len)
    end = torch.full((3, 1), text_len + 1)
    return torch.cat([text, torch.stack([full, full, w]), end], dim=1)


def video_rope_angles(
    position_ids: torch.Tensor, *, head_dim: int, rope_dim: int, theta: float, mrope_section: tuple[int, ...]
) -> torch.Tensor:
    """Angles [S, head_dim / 2] for (3, S) positions, in the head-dim order of `partial_rope_head_permutation`.

    Follows `apply_3d_rotary_pos_emb(rope_type="video_rope")`: h and w alternate over the first pairs, t takes the
    rest. The pass-through dims get angle 0 (cos 1, sin 0).
    """
    t, h, w = mrope_section
    axes = torch.tensor([1, 2] * ((h + w) // 2) + [0] * t)
    angles = position_ids[axes].T.float() * inverse_frequencies(rope_dim, theta)
    return torch.nn.functional.pad(angles, (0, (head_dim - rope_dim) // 2))


def partial_rope_head_permutation(head_dim: int, rope_dim: int) -> torch.Tensor:
    """Head-dim order under which full-width rotate_half equals partial rotate_half on the first rope_dim dims.

    Partial rotary pairs dim i with i + rope_dim/2 (i < rope_dim/2); full-width rotate_half pairs i with
    i + head_dim/2. The order [rot[:half], pass[:p/2], rot[half:], pass[p/2:]] puts each rotary pair at
    distance head_dim/2 and pairs the pass-through dims among themselves. Applying the same permutation to q and k
    (i.e. to their projection weights and q/k-norm weights) leaves q·k unchanged.
    """
    rotary, passthrough = torch.arange(head_dim).split([rope_dim, head_dim - rope_dim])
    return torch.cat([part for pair in zip(rotary.chunk(2), passthrough.chunk(2)) for part in pair])


def _hifi4_config(mesh_device: ttnn.MeshDevice) -> ttnn.DeviceComputeKernelConfig:
    return ttnn.init_device_compute_kernel_config(
        mesh_device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


class MingMoeGate(Module):
    """BailingMoeV2 MultiRouter: text gate for text tokens, image gate for the query (image) tokens.

    Per gate: logits = x W^T (fp32), scores = sigmoid(logits); selection ranks scores + expert_bias:
    group score = sum of the top 2 of each of n_group groups, keep topk_group groups, top_k experts of the
    kept groups. Weights are the unbiased scores of the selected experts, renormalized and scaled. Each
    token's logits and bias are taken from its gate before the selection, which equals the reference's
    choosing between the two gates' outputs per token.

    The selection runs in fp32 on purpose: the checkpoint's expert_bias is ~17 for every expert, where bf16
    resolves only 0.125, so a bf16 score + bias (as in ttnn.experimental.deepseek_grouped_gate) loses the
    sigmoid scores; that op chose a different expert set than the reference on ~95% of tokens.
    """

    def __init__(self, config, *, mesh_device: ttnn.MeshDevice) -> None:
        super().__init__()
        self.config = config
        e = config.num_experts
        fp32 = {"device": mesh_device, "dtype": ttnn.float32}
        self.weight = Parameter(total_shape=[config.hidden_size, 2 * e], **fp32)  # [text gate | image gate]
        self.text_bias = Parameter(total_shape=[1, 1, 1, e], **fp32)
        self.image_bias = Parameter(total_shape=[1, 1, 1, e], **fp32)
        self.compute_kernel_config = _hifi4_config(mesh_device)

    def _logits_and_bias(self, x: ttnn.Tensor, image_mask: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Each token's fp32 logits [1, 1, S, E] and selection bias [1, 1, S, E] from its gate."""
        seq_len = x.shape[2]
        num_experts = self.config.num_experts
        logits = ttnn.linear(
            ttnn.typecast(x, ttnn.float32),
            self.weight.data,
            dtype=ttnn.float32,
            compute_kernel_config=self.compute_kernel_config,
        )  # [1, 1, S, 2E]
        text_logits = ttnn.slice(logits, [0, 0, 0, 0], [1, 1, seq_len, num_experts])
        image_logits = ttnn.slice(logits, [0, 0, 0, num_experts], [1, 1, seq_len, 2 * num_experts])
        # m is exactly 0 or 1, so a*(1-m) + b*m selects a or b exactly.
        text_mask = ttnn.rsub(image_mask, 1.0)
        logits = ttnn.add(ttnn.mul(text_logits, text_mask), ttnn.mul(image_logits, image_mask))
        bias = ttnn.add(ttnn.mul(text_mask, self.text_bias.data), ttnn.mul(image_mask, self.image_bias.data))
        return logits, bias

    def forward(self, x: ttnn.Tensor, image_mask: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """x [1, 1, S, hidden] → (weights [1, 1, S, top_k] fp32, expert indices [1, 1, S, top_k] integer)."""
        cfg = self.config
        seq_len = x.shape[2]
        logits, bias = self._logits_and_bias(x, image_mask)
        scores = ttnn.sigmoid(logits)
        biased = ttnn.add(scores, bias)

        # group score: sum of the two largest biased scores of each group
        grouped = ttnn.reshape(biased, (1, seq_len, cfg.n_group, cfg.num_experts // cfg.n_group))
        first = ttnn.max(grouped, dim=-1, keepdim=True)  # [1, S, G, 1]
        is_first = ttnn.eq(grouped, first)
        second = ttnn.max(ttnn.sub(grouped, ttnn.mul(is_first, 1e9)), dim=-1, keepdim=True)
        group_scores = ttnn.add(first, second)  # [1, S, G, 1]

        # keep the topk_group groups: a group is dropped when topk_group others score higher
        group_scores_row = ttnn.reshape(group_scores, (1, seq_len, 1, cfg.n_group))
        higher = ttnn.gt(group_scores_row, group_scores)  # [1, S, G, G]: [g, j] = score_j > score_g
        num_higher = ttnn.sum(higher, dim=-1, keepdim=True)  # [1, S, G, 1]
        dropped = ttnn.ge(num_higher, cfg.topk_group - 0.5)
        masked = ttnn.sub(grouped, ttnn.mul(dropped, 1e9))
        masked = ttnn.reshape(masked, (1, 1, seq_len, cfg.num_experts))

        _, indices = ttnn.topk(masked, k=cfg.top_k, dim=-1, largest=True, sorted=True)
        weights = ttnn.gather(scores, -1, indices)
        denominator = ttnn.add(ttnn.sum(weights, dim=-1, keepdim=True), 1e-20)
        weights = ttnn.mul(ttnn.div(weights, denominator), cfg.routed_scaling_factor)
        return weights, indices


class MingMoe(Module):
    """Gate, routed SwiGLU experts sharded over the mesh (`experts_per_device` per device) and the shared expert.

    Each device runs its local experts on every token as three batched matmuls (batch index = slot) and combines
    them with a per-device combine matrix built on device from the routing, followed by an all-reduce over the mesh.
    The prefill is ~330 tokens, where running every local expert on every token costs less than gathering each
    expert's tokens on the host, and no shape depends on the routing or the prompt length within a tile bucket.

    The combine is one fp32 matmul [S, epd * S] x [epd * S, H] whose K runs over the local slots in order, with exactly
    one (token, slot) term per K tile per token: the same sums as gathering each expert's tokens, and so the same
    expert choices in later layers.
    """

    def __init__(self, config, *, mesh_device: ttnn.MeshDevice, ccl_manager: CCLManager) -> None:
        super().__init__()
        rows, cols = tuple(mesh_device.shape)
        num_devices = rows * cols
        if config.num_experts % num_devices != 0:
            msg = f"{config.num_experts} experts do not divide over {num_devices} devices"
            raise ValueError(msg)
        self.mesh_device = mesh_device
        self.ccl_manager = ccl_manager
        self.top_k = config.top_k
        self.experts_per_device = epd = config.num_experts // num_devices
        self.compute_kernel_config = _hifi4_config(mesh_device)

        self.gate = MingMoeGate(config, mesh_device=mesh_device)
        shared_size = config.moe_intermediate_size * config.num_shared_experts
        self.shared_experts = FeedForward(config.hidden_size, shared_size, replicated_context(mesh_device))
        use_bf16_weights(self.shared_experts)

        # Per device [1, epd, in, out]: device row * cols + col holds the next epd experts in order.
        def stacked(in_dim: int, out_dim: int) -> Parameter:
            shape = [rows, cols * epd, in_dim, out_dim]
            return Parameter(total_shape=shape, mesh_axes=[0, 1, None, None], device=mesh_device)

        self.experts_gate = stacked(config.hidden_size, config.moe_intermediate_size)
        self.experts_linear_in = stacked(config.hidden_size, config.moe_intermediate_size)
        self.experts_linear_out = stacked(config.moe_intermediate_size, config.hidden_size)

        # Per device [1, 1, 1, epd * top_k] fp32: entry j * top_k + k is the expert held in slot j.
        ids = torch.arange(config.num_experts).repeat_interleave(self.top_k).float().reshape(rows, cols, 1, -1)
        self._slot_ids = tensor_utils.from_torch(
            ids, device=mesh_device, dtype=ttnn.float32, mesh_axes=[0, 1, None, None]
        )
        self._combine_consts: dict[int, tuple[ttnn.Tensor, ttnn.Tensor]] = {}

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        # Text and image tokens only: the checkpoint's third router, audio_gate, is not used.
        for name in ("weight", "expert_bias"):
            state.pop(f"audio_gate.{name}", None)
        gates = [state.pop(f"{gate}.weight") for gate in ("gate", "image_gate")]
        state["gate.weight"] = torch.cat(gates, dim=0).float().T
        state["gate.text_bias"] = state.pop("gate.expert_bias").float().reshape(1, 1, 1, -1)
        state["gate.image_bias"] = state.pop("image_gate.expert_bias").float().reshape(1, 1, 1, -1)
        num_experts = self.gate.config.num_experts
        for name in ("gate", "linear_in", "linear_out"):
            weights = torch.stack([state.pop(f"experts.{e}.{name}.weight") for e in range(num_experts)])
            shape = self._parameters[f"experts_{name}"].total_shape
            state[f"experts_{name}"] = weights.transpose(1, 2).reshape(shape)

    def _combine_constants(self, seq_len: int) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """(spread [epd * top_k, epd * S], eye [S, epd * S]) fp32 0/1 constants, replicated."""
        if seq_len not in self._combine_consts:
            epd = self.experts_per_device
            spread = torch.block_diag(*[torch.ones(self.top_k, seq_len)] * epd)
            eye = torch.eye(seq_len).repeat(1, epd)
            self._combine_consts[seq_len] = tuple(
                tensor_utils.from_torch(t.reshape(1, 1, *t.shape), device=self.mesh_device, dtype=ttnn.float32)
                for t in (spread, eye)
            )
        return self._combine_consts[seq_len]

    def _combine_matrix(self, weights: ttnn.Tensor, indices: ttnn.Tensor) -> ttnn.Tensor:
        """Routing weights / expert ids [1, 1, S, top_k] → per device combine matrix [1, 1, S, epd * S] fp32: entry
        (s, j * S + s) is token s's weight for this device's slot-j expert, or 0."""
        repeats = ttnn.Shape([1, 1, 1, self.experts_per_device])
        # [S, epd * top_k]: column j * top_k + k = idx[k]
        hits = ttnn.eq(ttnn.repeat(ttnn.typecast(indices, ttnn.float32), repeats), self._slot_ids)
        selected = ttnn.mul(hits, ttnn.repeat(weights, repeats))  # the weight where slot j's expert is the k-th choice
        spread, eye = self._combine_constants(weights.shape[2])
        per_slot = ttnn.matmul(selected, spread, dtype=ttnn.float32, compute_kernel_config=self.compute_kernel_config)
        return ttnn.mul(per_slot, eye)

    def forward(self, x: ttnn.Tensor, image_mask: ttnn.Tensor) -> ttnn.Tensor:
        """x [1, S, H] and image_mask [1, 1, S, E] (fp32 0/1), replicated → [1, S, H], replicated."""
        cfg = self.compute_kernel_config
        epd = self.experts_per_device
        _, seq_len, hidden = x.shape
        x4 = ttnn.unsqueeze(x, 1)
        combine = self._combine_matrix(*self.gate.forward(x4, image_mask))
        xs = ttnn.repeat(x4, ttnn.Shape([1, epd, 1, 1]))  # [1, epd, S, H]: batch j for slot j
        g = ttnn.matmul(xs, self.experts_gate.data, compute_kernel_config=cfg)  # [1, epd, S, I]
        u = ttnn.matmul(xs, self.experts_linear_in.data, compute_kernel_config=cfg)
        h = ttnn.mul(ttnn.silu(g), u)
        y = ttnn.matmul(h, self.experts_linear_out.data, compute_kernel_config=cfg)  # [1, epd, S, H]
        # the combine reads fp32 y and its fp32 result is cast to bf16: combining in bf16 changes the low bits, and
        # with them the routing of later layers
        y = ttnn.typecast(ttnn.reshape(y, (1, 1, epd * seq_len, hidden)), ttnn.float32)  # row j * S + s
        out = ttnn.matmul(combine, y, dtype=ttnn.float32, compute_kernel_config=cfg)
        out = ttnn.typecast(out, ttnn.bfloat16)
        # all-reduce over the mesh: reduce-scatter on both axes, then all-gather back
        for axis in (1, 0):
            out = self.ccl_manager.reduce_scatter(out, dim=3, mesh_axis=axis)
        for axis in (0, 1):
            out = self.ccl_manager.all_gather(out, dim=3, mesh_axis=axis, use_hyperparams=False)
        return ttnn.add(ttnn.reshape(out, (1, seq_len, hidden)), self.shared_experts.forward(x))
