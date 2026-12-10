# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Composite ops of the Ming-Image MLLM text encoder (BailingMoeV2).

- `video_rope`: rotary embedding on the first `rope_dim` of each head's dims (partial rotary), with the
  model's own position ids and per-dimension axis order. Tables are built on the host; the device applies
  them with `ttnn.experimental.rotary_embedding_hf` (rotate_half convention).
- `MingMoeGate`: the MultiRouter gate (text gate, image gate for the query tokens) with sigmoid scores,
  a selection-only expert bias, group-limited top-k and renormalized, scaled weights. Selection runs in
  fp32 like the reference.
- `MingSparseExperts`: routed SwiGLU experts sharded over the mesh plus the shared expert; either each expert run
  only on the tokens routed to it (host-built plan), or every local expert on every token combined on device
  (`forward_dense`, no host round trip; bit-identical results).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

import ttnn

from ...parallel.manager import CCLManager
from ...utils import tensor as tensor_utils

TILE = 32


def _round_up(value: int, multiple: int) -> int:
    return (value + multiple - 1) // multiple * multiple


def _hifi4_config(mesh_device: ttnn.MeshDevice) -> ttnn.DeviceComputeKernelConfig:
    return ttnn.init_device_compute_kernel_config(
        mesh_device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


# ---------------------------------------------------------------------------------------------------
# video_rope
# ---------------------------------------------------------------------------------------------------


def video_rope_position_ids(prompt_len: int, num_query_tokens: int = 256, *, scale_factor: float = 2.0) -> torch.Tensor:
    """The (3, S) positions `get_t_scale_rope_index` gives the text-to-image layout.

    The sequence is [prompt (prompt_len tokens), <start>, num_query_tokens query tokens, <end>]. The query
    tokens are one image of grid (1, 2, 2 * num_query_tokens), i.e. an LLM grid t=1, h=1, w=num_query_tokens.
    Text counts up on all three axes; the query block takes t = h = (text length), w centered on it
    ("body-diagonal symmetry"); the token after it continues at t + 1.
    """
    text_len = prompt_len + 1
    text = torch.arange(text_len).expand(3, -1)
    t0 = text_len + int(0 * scale_factor)  # frame index 0, scaled, after the text
    w =torch.arange(num_query_tokens) - (num_query_tokens - 1) // 2 + t0
    full = torch.full((num_query_tokens,), t0)
    query = torch.stack([full, full, w])
    end = torch.full((3, 1), t0 + 1)
    return torch.cat([text, query, end], dim=1).long()


def video_rope_axis_per_dim(mrope_section: tuple[int, ...] = (8, 12, 12)) -> list[int]:
    """For each rotary dim, the position axis (0 = t, 1 = h, 2 = w) whose angle it uses.

    Follows `apply_3d_rotary_pos_emb(rope_type="video_rope")`: sections [h+w, t] per half, h and w
    interleaved dim by dim.
    """
    sections = [mrope_section[0], mrope_section[1] + mrope_section[2]] * 2
    sections = sections[::-1]
    axes = []
    for i, section in enumerate(sections):
        if i % 2 == 0:
            axes += [1 if j % 2 == 0 else 2 for j in range(section)]
        else:
            axes += [0] * section
    return axes


def video_rope_cos_sin(
    position_ids: torch.Tensor,
    *,
    head_dim: int = 128,
    partial_rotary_factor: float = 0.5,
    theta: float = 600000.0,
    mrope_section: tuple[int, ...] = (8, 12, 12),
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """cos, sin of shape (S, rope_dim) for (3, S) positions, in the reference's dim order and dtype.

    The reference computes the angles in fp32 and casts cos/sin to the hidden-state dtype (bf16).
    """
    rope_dim = int(head_dim * partial_rotary_factor)
    inv_freq = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, dtype=torch.int64).float() / rope_dim))
    freqs = position_ids.float()[:, :, None] * inv_freq[None, None, :]  # (3, S, rope_dim / 2)
    emb = torch.cat([freqs, freqs], dim=-1)  # (3, S, rope_dim)
    cos = emb.cos().to(dtype)
    sin = emb.sin().to(dtype)
    axes = torch.tensor(video_rope_axis_per_dim(mrope_section))
    dims = torch.arange(rope_dim)
    cos = cos.permute(1, 2, 0)[:, dims, axes]
    sin = sin.permute(1, 2, 0)[:, dims, axes]
    return cos, sin


def partial_rope_head_permutation(head_dim: int = 128, rope_dim: int = 64) -> torch.Tensor:
    """Head-dim order under which full-width rotate_half equals partial rotate_half on the first rope_dim dims.

    Partial rotary pairs dim i with i + rope_dim/2 (i < rope_dim/2); full-width rotate_half pairs i with
    i + head_dim/2. The order [rot[:half], pass[:p/2], rot[half:], pass[p/2:]] puts each rotary pair at
    distance head_dim/2 and pairs the pass-through dims among themselves (cos 1, sin 0 there). Applying the
    same permutation to q and k (i.e. to their projection weights and q/k-norm weights) leaves q·k unchanged.
    """
    half = rope_dim // 2
    pass_half = (head_dim - rope_dim) // 2
    return torch.cat(
        [
            torch.arange(0, half),
            torch.arange(rope_dim, rope_dim + pass_half),
            torch.arange(half, rope_dim),
            torch.arange(rope_dim + pass_half, head_dim),
        ]
    )


def permuted_full_cos_sin(cos: torch.Tensor, sin: torch.Tensor, head_dim: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """(S, head_dim) tables for `partial_rope_head_permutation` order, from (S, rope_dim) tables."""
    seq_len, rope_dim = cos.shape
    half = rope_dim // 2
    pass_half = (head_dim - rope_dim) // 2
    ones = torch.ones(seq_len, pass_half, dtype=cos.dtype)
    zeros = torch.zeros(seq_len, pass_half, dtype=sin.dtype)
    cos_full = torch.cat([cos[:, :half], ones, cos[:, half:], ones], dim=-1)
    sin_full = torch.cat([sin[:, :half], zeros, sin[:, half:], zeros], dim=-1)
    return cos_full, sin_full


def rope_tables_to_device(
    cos: torch.Tensor, sin: torch.Tensor, *, device: ttnn.MeshDevice
) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    """(S, D) host tables as replicated [1, 1, S, D] bf16 tile tensors."""
    tt_cos = tensor_utils.from_torch(cos.reshape(1, 1, *cos.shape), device=device, dtype=ttnn.bfloat16)
    tt_sin = tensor_utils.from_torch(sin.reshape(1, 1, *sin.shape), device=device, dtype=ttnn.bfloat16)
    return tt_cos, tt_sin


def apply_partial_rope(x: ttnn.Tensor, cos: ttnn.Tensor, sin: ttnn.Tensor) -> ttnn.Tensor:
    """Rotate_half RoPE on the first cos.shape[-1] dims of x [1, H, S, head_dim]; the rest pass through."""
    batch, heads, seq_len, head_dim = x.shape
    rope_dim = cos.shape[-1]
    if rope_dim == head_dim:
        return ttnn.experimental.rotary_embedding_hf(x, cos, sin, is_decode_mode=False)
    x_rot = ttnn.slice(x, [0, 0, 0, 0], [batch, heads, seq_len, rope_dim])
    x_pass = ttnn.slice(x, [0, 0, 0, rope_dim], [batch, heads, seq_len, head_dim])
    x_rot = ttnn.experimental.rotary_embedding_hf(x_rot, cos, sin, is_decode_mode=False)
    return ttnn.concat([x_rot, x_pass], dim=-1)


# ---------------------------------------------------------------------------------------------------
# MultiRouter gate
# ---------------------------------------------------------------------------------------------------


def image_mask_to_device(image_mask: torch.Tensor, num_experts: int, *, device: ttnn.MeshDevice) -> ttnn.Tensor:
    """Per-token bool mask (S,) as a replicated [1, 1, S, num_experts] fp32 0/1 tensor."""
    mask = image_mask.float().reshape(1, 1, -1, 1).expand(1, 1, -1, num_experts).contiguous()
    return tensor_utils.from_torch(mask, device=device, dtype=ttnn.float32)


class MingMoeGate:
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

    def __init__(
        self,
        *,
        mesh_device: ttnn.MeshDevice,
        text_weight: torch.Tensor,
        text_bias: torch.Tensor,
        image_weight: torch.Tensor,
        image_bias: torch.Tensor,
        n_group: int = 8,
        topk_group: int = 4,
        top_k: int = 8,
        routed_scaling_factor: float = 2.5,
    ) -> None:
        self.mesh_device = mesh_device
        self.num_experts = text_weight.shape[0]
        self.n_group = n_group
        self.topk_group = topk_group
        self.top_k = top_k
        self.routed_scaling_factor = routed_scaling_factor
        weight = torch.cat([text_weight, image_weight], dim=0).float().T.contiguous()  # [hidden, 2E]
        self.weight = tensor_utils.from_torch(weight, device=mesh_device, dtype=ttnn.float32)
        self.text_bias = tensor_utils.from_torch(
            text_bias.float().reshape(1, 1, 1, -1), device=mesh_device, dtype=ttnn.float32
        )
        self.image_bias = tensor_utils.from_torch(
            image_bias.float().reshape(1, 1, 1, -1), device=mesh_device, dtype=ttnn.float32
        )
        self.compute_kernel_config = _hifi4_config(mesh_device)

    def select_logits_and_bias(self, x: ttnn.Tensor, image_mask: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Each token's fp32 logits [1, 1, S, E] and selection bias [1, 1, S, E] from its gate."""
        seq_len = x.shape[2]
        num_experts = self.num_experts
        if x.dtype != ttnn.float32:
            x = ttnn.typecast(x, ttnn.float32)
        logits = ttnn.linear(
            x, self.weight, dtype=ttnn.float32, compute_kernel_config=self.compute_kernel_config
        )  # [1, 1, S, 2E]
        text_logits = ttnn.slice(logits, [0, 0, 0, 0], [1, 1, seq_len, num_experts])
        image_logits = ttnn.slice(logits, [0, 0, 0, num_experts], [1, 1, seq_len, 2 * num_experts])
        # m is exactly 0 or 1, so a*(1-m) + b*m selects a or b exactly.
        text_mask = ttnn.rsub(image_mask, 1.0)
        logits = ttnn.add(ttnn.mul(text_logits, text_mask), ttnn.mul(image_logits, image_mask))
        bias = ttnn.add(ttnn.mul(text_mask, self.text_bias), ttnn.mul(image_mask, self.image_bias))
        return logits, bias

    @staticmethod
    def sigmoid(logits: ttnn.Tensor) -> ttnn.Tensor:
        """fp32 sigmoid (accurate mode; max abs error ~2e-7 vs torch on the checkpoint's logits)."""
        return ttnn.sigmoid(logits)

    def forward(self, x: ttnn.Tensor, image_mask: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """x [1, 1, S, hidden] → (weights [1, 1, S, top_k] fp32, expert indices [1, 1, S, top_k] uint32)."""
        seq_len = x.shape[2]
        n_group = self.n_group
        group_size = self.num_experts // n_group
        logits, bias = self.select_logits_and_bias(x, image_mask)
        scores = self.sigmoid(logits)
        biased = ttnn.add(scores, bias)

        # group score: sum of the two largest biased scores of each group
        grouped = ttnn.reshape(biased, (1, seq_len, n_group, group_size))
        first = ttnn.max(grouped, dim=-1, keepdim=True)  # [1, S, G, 1]
        is_first = ttnn.eq(grouped, first)
        second = ttnn.max(ttnn.sub(grouped, ttnn.mul(is_first, 1e9)), dim=-1, keepdim=True)
        group_scores = ttnn.add(first, second)  # [1, S, G, 1]

        # keep the topk_group groups: a group is dropped when topk_group others score higher
        group_scores_row = ttnn.reshape(group_scores, (1, seq_len, 1, n_group))
        higher = ttnn.gt(group_scores_row, group_scores)  # [1, S, G, G]: [g, j] = score_j > score_g
        num_higher = ttnn.sum(higher, dim=-1, keepdim=True)  # [1, S, G, 1]
        dropped = ttnn.ge(num_higher, self.topk_group - 0.5)
        masked = ttnn.sub(grouped, ttnn.mul(dropped, 1e9))
        masked = ttnn.reshape(masked, (1, 1, seq_len, self.num_experts))

        _, indices = ttnn.topk(masked, k=self.top_k, dim=-1, largest=True, sorted=True)
        weights = ttnn.gather(scores, -1, indices)
        denominator = ttnn.add(ttnn.sum(weights, dim=-1, keepdim=True), 1e-20)
        weights = ttnn.mul(ttnn.div(weights, denominator), self.routed_scaling_factor)
        return weights, indices


# ---------------------------------------------------------------------------------------------------
# Sparse routed experts
# ---------------------------------------------------------------------------------------------------


@dataclass
class MingExpertPlan:
    """Where each (token, expert) pair goes on its expert's device; built on the host from the routing.

    Every device holds `experts_per_device` experts in slots 0..epd-1. Slot j's tokens on every device
    occupy rows [offsets[j], offsets[j] + rows[j]) of the gathered buffer, rows[j] = the largest count of
    any device's slot-j expert rounded up to a tile (all devices run the same program shapes).
    """

    rows: list[int]
    offsets: list[int]
    indices: ttnn.Tensor  # per device [1, 1, P] uint32: the token gathered into each row
    combine: ttnn.Tensor  # per device [1, 1, S, P] fp32: routing weight of each row for each token
    stats: dict = field(default_factory=dict)


class MingSparseExperts:
    """Routed SwiGLU experts sharded over the mesh (experts_per_device per device) plus the shared expert.

    Each expert runs only on the tokens routed to it (padded to whole tiles): tokens are gathered with
    `ttnn.embedding`, each local expert's three projections are `ttnn.linear`, and the weighted outputs are
    summed back into token order with a combine matmul and an all-reduce over the mesh. The routing plan
    (which token goes to which row) is built on the host from the top-k indices; the MLLM runs once per image,
    so the host read of the indices is not on a traced path.
    """

    def __init__(
        self,
        *,
        mesh_device: ttnn.MeshDevice,
        ccl_manager: CCLManager,
        gate_proj: torch.Tensor,  # [E, I, H] (HF layout: out, in)
        up_proj: torch.Tensor,  # [E, I, H]
        down_proj: torch.Tensor,  # [E, H, I]
        shared_gate_proj: torch.Tensor | None = None,  # [I_s, H]
        shared_up_proj: torch.Tensor | None = None,
        shared_down_proj: torch.Tensor | None = None,  # [H, I_s]
        weights_dtype: ttnn.DataType = ttnn.bfloat16,
    ) -> None:
        self.mesh_device = mesh_device
        self.ccl_manager = ccl_manager
        mesh_rows, mesh_cols = tuple(mesh_device.shape)
        self.mesh_shape = (mesh_rows, mesh_cols)
        self.num_devices = mesh_rows * mesh_cols
        self.num_experts, self.intermediate_size, self.hidden_size = gate_proj.shape
        if self.num_experts % self.num_devices != 0:
            msg = f"{self.num_experts} experts do not divide over {self.num_devices} devices"
            raise ValueError(msg)
        self.experts_per_device = self.num_experts // self.num_devices
        self.compute_kernel_config = _hifi4_config(mesh_device)

        def slot_weight(w: torch.Tensor, slot: int) -> ttnn.Tensor:
            # device d = row * cols + col holds experts d * epd ... d * epd + epd - 1
            ids = torch.arange(self.num_devices) * self.experts_per_device + slot
            stacked = w[ids].transpose(1, 2).reshape(mesh_rows, mesh_cols, w.shape[2], w.shape[1])
            tt = tensor_utils.from_torch(stacked, device=mesh_device, dtype=weights_dtype, mesh_axes=[0, 1, None, None])
            return ttnn.reshape(tt, (w.shape[2], w.shape[1]))  # per device [in, out]

        def slot_weights_cat(w: torch.Tensor) -> ttnn.Tensor:
            # per device [in, epd * out]: the device's experts side by side, slot-major
            epd = self.experts_per_device
            stacked = w.reshape(self.num_devices, epd, w.shape[1], w.shape[2]).permute(0, 3, 1, 2)  # [D, in, epd, out]
            stacked = stacked.reshape(mesh_rows, mesh_cols, w.shape[2], epd * w.shape[1])
            tt = tensor_utils.from_torch(stacked, device=mesh_device, dtype=weights_dtype, mesh_axes=[0, 1, None, None])
            return ttnn.reshape(tt, (w.shape[2], epd * w.shape[1]))

        # gate and up of the device's experts in one weight each (columns j * I .. (j + 1) * I are slot j)
        self.gate_proj_cat = slot_weights_cat(gate_proj)
        self.up_proj_cat = slot_weights_cat(up_proj)
        self.down_proj = [slot_weight(down_proj, j) for j in range(self.experts_per_device)]

        # device routing: for column c = j * top_k + k of the repeated top-k indices, the expert of slot j on
        # this device (set by `device_routing_ids` once top_k is known)
        self._routing_ids: dict[int, ttnn.Tensor] = {}
        self._combine_consts: dict[tuple[int, int], tuple[ttnn.Tensor, ttnn.Tensor]] = {}

        self.shared = None
        if shared_gate_proj is not None:
            self.shared = tuple(
                tensor_utils.from_torch(w.T.contiguous(), device=mesh_device, dtype=weights_dtype)
                for w in (shared_gate_proj, shared_up_proj, shared_down_proj)
            )

    def device_of_expert(self, expert: int) -> tuple[int, int]:
        return expert // self.experts_per_device, expert % self.experts_per_device

    def plan(self, topk_indices: torch.Tensor, topk_weights: torch.Tensor, seq_len: int) -> MingExpertPlan:
        """Build the gather / combine tables from the routing of the first topk_indices.shape[0] tokens.

        seq_len is the (padded) sequence length of the hidden states the plan is used with.
        """
        num_tokens, top_k = topk_indices.shape
        epd = self.experts_per_device
        lists: dict[tuple[int, int], list[tuple[int, float]]] = {}
        for s in range(num_tokens):
            for k in range(top_k):
                expert = int(topk_indices[s, k])
                lists.setdefault(self.device_of_expert(expert), []).append((s, float(topk_weights[s, k])))

        rows = []
        for j in range(epd):
            most = max((len(lists.get((d, j), [])) for d in range(self.num_devices)), default=0)
            rows.append(_round_up(most, TILE))
        offsets = [sum(rows[:j]) for j in range(epd)]
        total_rows = max(sum(rows), TILE)

        gather = torch.zeros(self.num_devices, total_rows, dtype=torch.int32)
        combine = torch.zeros(self.num_devices, seq_len, total_rows, dtype=torch.float32)
        for (d, j), pairs in lists.items():
            for n, (s, w) in enumerate(pairs):
                gather[d, offsets[j] + n] = s
                combine[d, s, offsets[j] + n] = w

        mesh_rows, mesh_cols = self.mesh_shape
        tt_gather = tensor_utils.from_torch(
            gather.reshape(mesh_rows, mesh_cols, total_rows),
            device=self.mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_axes=[0, 1, None],
        )
        tt_combine = tensor_utils.from_torch(
            combine.reshape(mesh_rows, mesh_cols, seq_len, total_rows),
            device=self.mesh_device,
            dtype=ttnn.float32,
            mesh_axes=[0, 1, None, None],
        )
        counts = [len(v) for v in lists.values()]
        stats = {
            "rows_per_device": total_rows,
            "dense_rows_per_device": epd * num_tokens,
            "max_tokens_per_expert": max(counts) if counts else 0,
            "active_experts": len(counts),
            "rows_per_slot": rows,
        }
        return MingExpertPlan(rows=rows, offsets=offsets, indices=tt_gather, combine=tt_combine, stats=stats)

    def _swiglu(self, x: ttnn.Tensor, gate: ttnn.Tensor, up: ttnn.Tensor, down: ttnn.Tensor) -> ttnn.Tensor:
        cfg = self.compute_kernel_config
        g = ttnn.linear(x, gate, compute_kernel_config=cfg)
        u = ttnn.linear(x, up, compute_kernel_config=cfg)
        h = ttnn.mul(ttnn.silu(g), u)
        return ttnn.linear(h, down, compute_kernel_config=cfg)

    def forward_routed(self, x: ttnn.Tensor, plan: MingExpertPlan) -> ttnn.Tensor:
        """Routed-expert sum only, x [1, 1, S, H] replicated → [1, 1, S, H] replicated."""
        _, _, seq_len, hidden = x.shape
        total_rows = plan.indices.shape[-1]

        table = ttnn.to_layout(ttnn.reshape(x, (seq_len, hidden)), ttnn.ROW_MAJOR_LAYOUT)
        rows_idx = ttnn.reshape(plan.indices, (1, total_rows))
        gathered = ttnn.embedding(rows_idx, table, layout=ttnn.TILE_LAYOUT)  # [1, P, H]
        gathered = ttnn.reshape(gathered, (1, 1, total_rows, hidden))

        inter = self.intermediate_size
        outputs = []
        for j, (rows, offset) in enumerate(zip(plan.rows, plan.offsets)):
            if rows == 0:
                continue
            xj = ttnn.slice(gathered, [0, 0, offset, 0], [1, 1, offset + rows, hidden])
            gate = ttnn.slice(self.gate_proj_cat, [0, j * inter], [hidden, (j + 1) * inter])
            up = ttnn.slice(self.up_proj_cat, [0, j * inter], [hidden, (j + 1) * inter])
            outputs.append(self._swiglu(xj, gate, up, self.down_proj[j]))
        y = outputs[0] if len(outputs) == 1 else ttnn.concat(outputs, dim=2)
        if y.shape[2] < total_rows:  # only when no token is routed anywhere
            y = ttnn.pad(y, [(0, 0), (0, 0), (0, total_rows - y.shape[2]), (0, 0)], 0.0)

        y = ttnn.typecast(y, ttnn.float32)
        partial = ttnn.matmul(
            plan.combine, y, dtype=ttnn.float32, compute_kernel_config=self.compute_kernel_config
        )  # [1, 1, S, H]: this device's experts' weighted sum per token
        partial = ttnn.typecast(partial, ttnn.bfloat16)

        # all-reduce over the mesh: reduce-scatter on both axes, then all-gather back
        for axis in (1, 0):
            partial = self.ccl_manager.reduce_scatter(partial, dim=3, mesh_axis=axis)
        for axis in (0, 1):
            partial = self.ccl_manager.all_gather(partial, dim=3, mesh_axis=axis, use_hyperparams=False)
        return partial

    def forward(self, x: ttnn.Tensor, plan: MingExpertPlan) -> ttnn.Tensor:
        """Routed experts + shared expert, x [1, 1, S, H] replicated → [1, 1, S, H] replicated."""
        out = self.forward_routed(x, plan)
        if self.shared is not None:
            out = ttnn.add(out, self._swiglu(x, *self.shared))
        return out

    # ---- routing on device: every local expert on every row, combined by the routing weights ----
    #
    # Same arithmetic per real token as the host plan: each expert's SwiGLU of the token's row (row-independent
    # matmuls), and the combine as one fp32 matmul whose K runs over the local slots in order, with exactly one
    # (token, slot) term per K tile per token. The host plan's combine matrix is [S, P] with the token's weight at
    # its gathered row; here it is [S, epd * S] with the weight at row j * S + s. The zero terms add nothing, so
    # the sums (and the expert choice of later layers) are unchanged, without reading the routing back.

    def _device_routing_ids(self, top_k: int) -> ttnn.Tensor:
        """Per device [1, 1, 1, epd * top_k] fp32: entry j * top_k + k is the expert held in slot j."""
        if top_k not in self._routing_ids:
            epd = self.experts_per_device
            mesh_rows, mesh_cols = self.mesh_shape
            ids = torch.arange(self.num_devices).reshape(-1, 1) * epd + torch.arange(epd).reshape(1, -1)  # [D, epd]
            ids = ids.repeat_interleave(top_k, dim=1).float().reshape(mesh_rows, mesh_cols, 1, epd * top_k)
            self._routing_ids[top_k] = tensor_utils.from_torch(
                ids, device=self.mesh_device, dtype=ttnn.float32, mesh_axes=[0, 1, None, None]
            )
        return self._routing_ids[top_k]

    def _combine_constants(self, seq_len: int, top_k: int) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """(spread [epd * top_k, epd * S], eye [S, epd * S]) fp32 0/1 constants, replicated."""
        key = (seq_len, top_k)
        if key not in self._combine_consts:
            epd = self.experts_per_device
            spread = torch.zeros(epd * top_k, epd * seq_len)
            for j in range(epd):
                spread[j * top_k : (j + 1) * top_k, j * seq_len : (j + 1) * seq_len] = 1.0
            eye = torch.eye(seq_len).repeat(1, epd)
            self._combine_consts[key] = tuple(
                tensor_utils.from_torch(t.reshape(1, 1, *t.shape), device=self.mesh_device, dtype=ttnn.float32)
                for t in (spread, eye)
            )
        return self._combine_consts[key]

    def device_combine(self, weights: ttnn.Tensor, indices: ttnn.Tensor) -> ttnn.Tensor:
        """Routing weights / expert ids [1, 1, S, top_k] (any int or float dtype) → per device combine matrix
        [1, 1, S, epd * S] fp32: entry (s, j * S + s) is token s's weight for this device's slot-j expert, or 0."""
        seq_len, top_k = weights.shape[2], weights.shape[3]
        epd = self.experts_per_device
        cfg = self.compute_kernel_config
        if indices.dtype != ttnn.float32:
            indices = ttnn.typecast(indices, ttnn.float32)
        if weights.dtype != ttnn.float32:
            weights = ttnn.typecast(weights, ttnn.float32)
        idx_rep = ttnn.repeat(indices, ttnn.Shape([1, 1, 1, epd]))  # [S, epd * top_k]: column j * top_k + k = idx[k]
        w_rep = ttnn.repeat(weights, ttnn.Shape([1, 1, 1, epd]))
        hits = ttnn.eq(idx_rep, self._device_routing_ids(top_k))
        selected = ttnn.mul(hits, w_rep)  # the weight where slot j's expert is the token's k-th choice
        spread, eye = self._combine_constants(seq_len, top_k)
        per_slot = ttnn.matmul(selected, spread, dtype=ttnn.float32, compute_kernel_config=cfg)  # [S, epd * S]
        return ttnn.mul(per_slot, eye)

    def forward_routed_dense(self, x: ttnn.Tensor, combine: ttnn.Tensor) -> ttnn.Tensor:
        """Routed-expert sum with a `device_combine` matrix; x [1, 1, S, H] replicated → [1, 1, S, H] replicated."""
        cfg = self.compute_kernel_config
        inter = self.intermediate_size
        g = ttnn.linear(x, self.gate_proj_cat, compute_kernel_config=cfg)  # [S, epd * I]
        u = ttnn.linear(x, self.up_proj_cat, compute_kernel_config=cfg)
        h = ttnn.mul(ttnn.silu(g), u)
        seq_len = x.shape[2]
        ys = []
        for j in range(self.experts_per_device):
            hj = ttnn.slice(h, [0, 0, 0, j * inter], [1, 1, seq_len, (j + 1) * inter])
            ys.append(ttnn.linear(hj, self.down_proj[j], compute_kernel_config=cfg))
        y = ttnn.typecast(ttnn.concat(ys, dim=2), ttnn.float32)  # [1, 1, epd * S, H]
        partial = ttnn.matmul(combine, y, dtype=ttnn.float32, compute_kernel_config=cfg)
        partial = ttnn.typecast(partial, ttnn.bfloat16)
        for axis in (1, 0):
            partial = self.ccl_manager.reduce_scatter(partial, dim=3, mesh_axis=axis)
        for axis in (0, 1):
            partial = self.ccl_manager.all_gather(partial, dim=3, mesh_axis=axis, use_hyperparams=False)
        return partial

    def forward_dense(self, x: ttnn.Tensor, weights: ttnn.Tensor, indices: ttnn.Tensor) -> ttnn.Tensor:
        """Routed experts (routing given on device) + shared expert; no host round trip."""
        out = self.forward_routed_dense(x, self.device_combine(weights, indices))
        if self.shared is not None:
            out = ttnn.add(out, self._swiglu(x, *self.shared))
        return out


def expert_weights_from_state_dict(
    state_dict: dict[str, torch.Tensor], prefix: str, num_experts: int
) -> dict[str, torch.Tensor]:
    """Stack `{prefix}experts.{e}.{gate,up,down}_proj.weight` into [E, ...] tensors, plus the shared expert."""
    out = {
        name: torch.stack([state_dict[f"{prefix}experts.{e}.{name}.weight"] for e in range(num_experts)])
        for name in ("gate_proj", "up_proj", "down_proj")
    }
    for name in ("gate_proj", "up_proj", "down_proj"):
        key = f"{prefix}shared_experts.{name}.weight"
        if key in state_dict:
            out[f"shared_{name}"] = state_dict[key]
    return out


__all__ = [
    "MingExpertPlan",
    "MingMoeGate",
    "MingSparseExperts",
    "apply_partial_rope",
    "expert_weights_from_state_dict",
    "image_mask_to_device",
    "partial_rope_head_permutation",
    "permuted_full_cos_sin",
    "rope_tables_to_device",
    "video_rope_axis_per_dim",
    "video_rope_cos_sin",
    "video_rope_position_ids",
]
