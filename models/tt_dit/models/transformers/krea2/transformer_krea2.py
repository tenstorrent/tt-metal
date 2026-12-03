# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Krea-2 single-stream DiT (reference: models/tt_dit/reference/krea2/mmdit.py, SingleStreamDiT).

Layout on the mesh (as Ideogram4 / Wan): the residual stream is [1, L/sp, hidden/tp], sequence
sharded on the SP axis and hidden fractured on the TP axis. Each block:

    pre/post scale, shift, gate = tvec + block bias        (6 chunks, no tanh)
    x = x + pregate  * attn((1 + prescale)  * prenorm(x)  + preshift)
    x = x + postgate * mlp ((1 + postscale) * postnorm(x) + postshift)

Attention is GQA 48 q / 12 kv heads (head_dim 128) with QK RMSNorm, 3-axis RoPE (adjacent pairs,
as the fused norm+RoPE op) and a sigmoid output gate. The text key-padding mask becomes token order
[valid text | image | text padding] with the padding masked by ring SDPA's logical_n; positions
are explicit, so the reorder is exact on the valid rows.
"""

from __future__ import annotations

import math

import torch

import ttnn

from ....layers.linear import ColParallelLinear, Linear
from ....layers.module import Module, ModuleList, Parameter
from ....layers.normalization import DistributedRMSNorm, RMSNorm
from ....parallel.config import DiTParallelConfig
from ....parallel.manager import CCLManager
from ....utils.mochi import get_rot_transformation_mat
from ....utils.substate import pop_substate
from ....utils import tensor
from ....utils.tensor import bf16_tensor

NUM_MODULATIONS = 6  # prescale, preshift, pregate, postscale, postshift, postgate


def _device_major(t: torch.Tensor, parts: list[int], ndev: int) -> torch.Tensor:
    """Reorder dim 0 of t, made of len(parts) blocks of the given sizes, so that device d's
    contiguous 1/ndev slice is [block0_d | block1_d | ...]: what a column-parallel matmul with
    those chunks must see per device."""
    blocks = torch.split(t, parts, dim=0)
    per_dev = [b.reshape(ndev, b.shape[0] // ndev, *b.shape[1:]) for b in blocks]
    return torch.cat(per_dev, dim=1).reshape(t.shape)


def _gelu_tanh(x: ttnn.Tensor) -> ttnn.Tensor:
    """GELU, tanh form (nn.GELU(approximate="tanh")), written out: it runs once per step on [1, 1, hidden]."""
    cube = ttnn.multiply(ttnn.multiply(x, x), x)
    inner = ttnn.multiply(ttnn.add(x, ttnn.multiply(cube, 0.044715)), math.sqrt(2.0 / math.pi))
    return ttnn.multiply(ttnn.multiply(x, 0.5), ttnn.add(ttnn.tanh(inner, fast_and_approximate_mode=False), 1.0))


def _compute_config(arch, fidelity: ttnn.MathFidelity, *, packer_l1_acc: bool = True):
    return ttnn.init_device_compute_kernel_config(
        arch, math_fidelity=fidelity, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=packer_l1_acc
    )


class KreaTransformerBlock(Module):
    def __init__(
        self,
        *,
        hidden_size: int = 6144,
        num_heads: int = 48,
        num_kv_heads: int = 12,
        intermediate_size: int = 16384,
        norm_eps: float = 1e-5,
        mesh_device: ttnn.MeshDevice,
        ccl_manager: CCLManager,
        parallel_config: DiTParallelConfig,
        # HiFi2 measured 1.04% RMSE/std on block 27 (bf16 floor 0.53%); HiFi4 0.55% (job 249844).
        matmul_fidelity: ttnn.MathFidelity = ttnn.MathFidelity.HiFi4,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden_size // num_heads
        self.mesh_device = mesh_device
        self.ccl_manager = ccl_manager
        self.parallel_config = parallel_config

        self.tp_factor = parallel_config.tensor_parallel.factor
        self.tp_axis = parallel_config.tensor_parallel.mesh_axis
        self.sp_factor = parallel_config.sequence_parallel.factor
        self.sp_axis = parallel_config.sequence_parallel.mesh_axis
        assert num_kv_heads % self.tp_factor == 0, "kv heads must divide over TP"
        self.n_local_heads = num_heads // self.tp_factor
        self.n_local_kv_heads = num_kv_heads // self.tp_factor
        q_dim = num_heads * self.head_dim
        kv_dim = num_kv_heads * self.head_dim

        # Per-block modulation bias (reference DoubleSharedModulation.lin, [6 * hidden]), stored so
        # each TP device holds its hidden slice of all 6 chunks (same order as KreaTransformer.tproj).
        self.modulation = Parameter(
            total_shape=[1, 1, NUM_MODULATIONS * hidden_size], mesh_axes=[None, None, self.tp_axis], device=mesh_device
        )

        def block_norm():
            return DistributedRMSNorm(
                embedding_dim=hidden_size,
                norm_eps=norm_eps,
                norm_elementwise_affine=True,
                bias=False,
                mesh_axis=self.tp_axis,
                mesh_device=mesh_device,
                ccl_manager=ccl_manager,
            )

        self.prenorm = block_norm()
        self.postnorm = block_norm()

        # q and gate share one matmul, k and v another: equal chunk widths per device.
        self.to_qg = ColParallelLinear(
            hidden_size, 2 * q_dim, bias=False, chunks=2, mesh_device=mesh_device, mesh_axis=self.tp_axis,
            ccl_manager=ccl_manager,
        )  # fmt: skip
        self.to_kv = ColParallelLinear(
            hidden_size, 2 * kv_dim, bias=False, chunks=2, mesh_device=mesh_device, mesh_axis=self.tp_axis,
            ccl_manager=ccl_manager,
        )  # fmt: skip
        self.to_out = ColParallelLinear(
            q_dim, hidden_size, bias=False, mesh_device=mesh_device, mesh_axis=self.tp_axis, ccl_manager=ccl_manager
        )

        # Per-head QK RMSNorm fused with RoPE; weight = scale + 1 tiled over heads.
        def qk_norm(heads):
            return DistributedRMSNorm(
                embedding_dim=heads * self.head_dim,
                norm_eps=1e-5,
                norm_elementwise_affine=True,
                bias=False,
                mesh_axis=self.tp_axis,
                mesh_device=mesh_device,
                ccl_manager=ccl_manager,
            )

        self.norm_q = qk_norm(num_heads)
        self.norm_k = qk_norm(num_kv_heads)

        self.ff1 = ColParallelLinear(
            hidden_size, intermediate_size, bias=False, activation_fn="swiglu", mesh_device=mesh_device,
            mesh_axis=self.tp_axis, ccl_manager=ccl_manager,
        )  # fmt: skip
        self.ff2 = ColParallelLinear(
            intermediate_size, hidden_size, bias=False, mesh_device=mesh_device, mesh_axis=self.tp_axis,
            ccl_manager=ccl_manager,
        )  # fmt: skip

        arch = mesh_device.arch()
        self.matmul_config = _compute_config(arch, matmul_fidelity)
        # Ring SDPA needs HiFi4 + fp32 accumulation here: HiFi2 measured 1.4-2.25% RMSE/std (stage 1b).
        self.sdpa_compute_config = _compute_config(arch, ttnn.MathFidelity.HiFi4, packer_l1_acc=False)
        grid = mesh_device.compute_with_storage_grid_size()
        # Ring SDPA keeps the last core row for the K/V all-gather.
        self.sdpa_worker_grid = (grid.x, grid.y - 1)
        self.sdpa_program_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=self.sdpa_worker_grid,
            q_chunk_size=128,
            k_chunk_size=512,
            exp_approx_mode=False,
            min_blocked_pack_tiles=2,
        )
        self.rope_trans_mat = bf16_tensor(get_rot_transformation_mat(), device=mesh_device)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        ndev = self.tp_factor
        hs = self.hidden_size
        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim

        mod = pop_substate(state, "mod")
        if "lin" in mod:
            state["modulation"] = _device_major(mod["lin"], [hs] * NUM_MODULATIONS, ndev).reshape(1, 1, -1)

        for name in ("prenorm", "postnorm"):
            norm = pop_substate(state, name)
            if "scale" in norm:
                state[f"{name}.weight"] = norm["scale"].float() + 1.0

        attn = pop_substate(state, "attn")
        if "wq.weight" in attn and "gate.weight" in attn:
            state["to_qg.weight"] = _device_major(
                torch.cat([attn["wq.weight"], attn["gate.weight"]]), [q_dim, q_dim], ndev
            )
        if "wk.weight" in attn and "wv.weight" in attn:
            state["to_kv.weight"] = _device_major(
                torch.cat([attn["wk.weight"], attn["wv.weight"]]), [kv_dim, kv_dim], ndev
            )
        if "wo.weight" in attn:
            state["to_out.weight"] = attn["wo.weight"]
        if "qknorm.qnorm.scale" in attn:
            state["norm_q.weight"] = (attn["qknorm.qnorm.scale"].float() + 1.0).repeat(self.num_heads)
        if "qknorm.knorm.scale" in attn:
            state["norm_k.weight"] = (attn["qknorm.knorm.scale"].float() + 1.0).repeat(self.num_kv_heads)

        mlp = pop_substate(state, "mlp")
        if "up.weight" in mlp and "gate.weight" in mlp:
            # Fused SwiGLU takes [up | gate] and computes up * silu(gate).
            state["ff1.weight"] = torch.cat([mlp["up.weight"], mlp["gate.weight"]])
        if "down.weight" in mlp:
            state["ff2.weight"] = mlp["down.weight"]

    def _gather_hidden(self, t: ttnn.Tensor) -> ttnn.Tensor:
        if self.tp_factor == 1:
            return t
        return self.ccl_manager.all_gather_persistent_buffer(t, dim=2, mesh_axis=self.tp_axis, use_hyperparams=True)

    def _norm(self, norm: DistributedRMSNorm, x: ttnn.Tensor, scale1p: ttnn.Tensor, shift: ttnn.Tensor) -> ttnn.Tensor:
        x = norm(ttnn.unsqueeze(x, 0), dynamic_weight=scale1p, dynamic_bias=shift)
        return ttnn.squeeze(x, 0)

    def forward(
        self, x: ttnn.Tensor, *, tvec: ttnn.Tensor, cos: ttnn.Tensor, sin: ttnn.Tensor, logical_n: int
    ) -> ttnn.Tensor:
        """x: [1, L/sp, hidden/tp]. tvec: [1, 1, 6 * hidden/tp] (KreaTransformer.tproj output).
        cos/sin: [1, 1, L/sp, head_dim]. logical_n: tokens before the text padding (valid text +
        image). Returns [1, L/sp, hidden/tp]."""
        mod = ttnn.add(tvec, self.modulation.data)
        prescale, preshift, pregate, postscale, postshift, postgate = ttnn.chunk(mod, NUM_MODULATIONS, -1)

        h = self._norm(self.prenorm, x, ttnn.add(prescale, 1.0), preshift)
        x = ttnn.addcmul(x, pregate, self._attention(h, cos=cos, sin=sin, logical_n=logical_n), value=1.0)

        h = self._norm(self.postnorm, x, ttnn.add(postscale, 1.0), postshift)
        h = self.ff1(self._gather_hidden(h), compute_kernel_config=self.matmul_config)
        h = self.ff2(self._gather_hidden(h), compute_kernel_config=self.matmul_config)
        return ttnn.addcmul(x, postgate, h, value=1.0)

    def _center_keys(self, k: ttnn.Tensor) -> ttnn.Tensor:
        """Subtract one vector per kv head from every key: the mean of the first tile of keys on each SP device.

        softmax(q.(k_j - c)) equals softmax(q.k_j) for any c shared by all keys, so this is exact. Some heads have
        near-constant keys (block 0: |mean| ~600, spread 0.3-10), which puts raw scores near 3.5e5. Ring SDPA reads
        scores and its running max as TF32 when it subtracts the max and merges ring steps, and loses those heads.
        After centering, the scores are the spread within a row. k - c is exact in bf16 for keys near c.
        """
        rows = ttnn.slice(k, [0, 0, 0, 0], [k.shape[0], k.shape[1], ttnn.TILE_SIZE, k.shape[3]])
        rows = self.ccl_manager.all_gather(rows, dim=2, mesh_axis=self.sp_axis, use_hyperparams=False)
        return ttnn.subtract(k, ttnn.mean(rows, dim=2, keepdim=True))

    def _attention(self, x: ttnn.Tensor, *, cos: ttnn.Tensor, sin: ttnn.Tensor, logical_n: int) -> ttnn.Tensor:
        x = self._gather_hidden(x)
        q, gate = self.to_qg(x, compute_kernel_config=self.matmul_config)  # [1, L/sp, local heads * hd] each
        k, v = self.to_kv(x, compute_kernel_config=self.matmul_config)

        q = self.norm_q(
            ttnn.unsqueeze(q, 0),
            num_heads_per_device=self.n_local_heads,
            rope_cos=cos,
            rope_sin=sin,
            trans_mat=self.rope_trans_mat,
            per_head_norm=True,
        )  # [1, local heads, L/sp, hd]
        k = self.norm_k(
            ttnn.unsqueeze(k, 0),
            num_heads_per_device=self.n_local_kv_heads,
            rope_cos=cos,
            rope_sin=sin,
            trans_mat=self.rope_trans_mat,
            per_head_norm=True,
        )
        v, _, _ = ttnn.experimental.nlp_create_qkv_heads(
            ttnn.unsqueeze(v, 0), num_heads=self.n_local_kv_heads, num_kv_heads=0, transpose_k_heads=False
        )
        k = self._center_keys(k)

        # GQA is refused with joint tensors, so the joint inputs stay None: text is in the main sequence.
        out, _joint, _lse = ttnn.transformer.ring_joint_scaled_dot_product_attention(
            q,
            k,
            v,
            persistent_output_buffer_k=self.ccl_manager.get_ag_ping_pong_buffer(k.shape, 2, self.sp_axis),
            persistent_output_buffer_v=self.ccl_manager.get_ag_ping_pong_buffer(v.shape, 2, self.sp_axis),
            joint_strategy="rear",
            logical_n=logical_n,
            program_config=self.sdpa_program_config,
            compute_kernel_config=self.sdpa_compute_config,
            dim=2,
            multi_device_global_semaphore=self.ccl_manager.get_ag_ping_pong_semaphore(self.sp_axis),
            num_links=self.ccl_manager.num_links,
            cluster_axis=self.sp_axis,
            mesh_device=self.mesh_device,
            topology=self.ccl_manager.topology,
            subdevice_id=self.ccl_manager.ccl_sub_device_id,
            ccl_core_grid_offset=(0, self.sdpa_worker_grid[1]),
        )
        out = ttnn.transformer.concatenate_heads(out)  # [1, L/sp, local heads * hd]
        # The gate's TP slice covers the same channels as this device's heads.
        out = ttnn.multiply(out, ttnn.sigmoid(gate))
        return self.to_out(self._gather_hidden(out), compute_kernel_config=self.matmul_config)


class KreaTransformer(Module):
    """SingleStreamDiT without the text fusion (its output, the `context`, is an input here).

    Once per prompt: context -> txtmlp (`embed_context`), placed in device token order
    (`place_text`). Per step: image tokens in device order (`place_image`, zeros on text rows)
    -> first, masked to image rows, plus the placed text; t -> temb (host) -> tmlp -> tproj;
    28 blocks; last layer. Token order and padding are built on host, so no device op slices at
    a row that is not tile-aligned.
    """

    def __init__(
        self,
        *,
        hidden_size: int = 6144,
        num_heads: int = 48,
        num_kv_heads: int = 12,
        num_layers: int = 28,
        intermediate_size: int = 16384,
        in_channels: int = 64,
        txt_dim: int = 2560,
        tdim: int = 256,
        mesh_device: ttnn.MeshDevice,
        ccl_manager: CCLManager,
        parallel_config: DiTParallelConfig,
        matmul_fidelity: ttnn.MathFidelity = ttnn.MathFidelity.HiFi4,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.head_dim = hidden_size // num_heads
        self.tdim = tdim
        self.mesh_device = mesh_device
        self.ccl_manager = ccl_manager
        self.parallel_config = parallel_config
        self.tp_factor = parallel_config.tensor_parallel.factor
        self.tp_axis = parallel_config.tensor_parallel.mesh_axis
        self.sp_factor = parallel_config.sequence_parallel.factor
        self.sp_axis = parallel_config.sequence_parallel.mesh_axis

        self.first = ColParallelLinear(
            in_channels, hidden_size, bias=True, mesh_device=mesh_device, mesh_axis=self.tp_axis,
            ccl_manager=ccl_manager,
        )  # fmt: skip
        self.tmlp_in = Linear(tdim, hidden_size, bias=True, activation_fn="gelu_tanh", mesh_device=mesh_device)
        self.tmlp_out = Linear(hidden_size, hidden_size, bias=True, mesh_device=mesh_device)
        # Shared by all blocks; output laid out like each block's modulation bias.
        self.tproj = ColParallelLinear(
            hidden_size, NUM_MODULATIONS * hidden_size, bias=True, mesh_device=mesh_device, mesh_axis=self.tp_axis,
            ccl_manager=ccl_manager,
        )  # fmt: skip
        self.txt_norm = RMSNorm(txt_dim, norm_eps=1e-5, bias=False, mesh_device=mesh_device)
        self.txt_in = Linear(txt_dim, hidden_size, bias=True, activation_fn="gelu_tanh", mesh_device=mesh_device)
        self.txt_out = Linear(hidden_size, hidden_size, bias=True, mesh_device=mesh_device)

        self.blocks = ModuleList(
            KreaTransformerBlock(
                hidden_size=hidden_size,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                intermediate_size=intermediate_size,
                mesh_device=mesh_device,
                ccl_manager=ccl_manager,
                parallel_config=parallel_config,
                matmul_fidelity=matmul_fidelity,
            )
            for _ in range(num_layers)
        )

        # LastLayer SimpleModulation.lin rows: scale, shift.
        self.last_scale = Parameter(total_shape=[1, 1, hidden_size], device=mesh_device)
        self.last_shift = Parameter(total_shape=[1, 1, hidden_size], device=mesh_device)
        self.last_norm = DistributedRMSNorm(
            embedding_dim=hidden_size,
            norm_eps=1e-5,
            norm_elementwise_affine=True,
            bias=False,
            mesh_axis=self.tp_axis,
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
        )
        self.last_linear = Linear(hidden_size, in_channels, bias=True, mesh_device=mesh_device)

        # Once-per-step small projections: HiFi4.
        self.hifi4_config = _compute_config(mesh_device.arch(), ttnn.MathFidelity.HiFi4)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        pop_substate(state, "txtfusion")  # KreaTextFusion loads these
        state.pop("posemb.axdims", None)
        for src, dst in (("tmlp.0", "tmlp_in"), ("tmlp.2", "tmlp_out"), ("txtmlp.1", "txt_in"), ("txtmlp.3", "txt_out")):
            for p in ("weight", "bias"):
                if f"{src}.{p}" in state:
                    state[f"{dst}.{p}"] = state.pop(f"{src}.{p}")
        if "txtmlp.0.scale" in state:
            state["txt_norm.weight"] = state.pop("txtmlp.0.scale").float() + 1.0
        ndev = self.tp_factor
        hs = self.hidden_size
        if "tproj.1.weight" in state:
            state["tproj.weight"] = _device_major(state.pop("tproj.1.weight"), [hs] * NUM_MODULATIONS, ndev)
        if "tproj.1.bias" in state:
            state["tproj.bias"] = _device_major(state.pop("tproj.1.bias"), [hs] * NUM_MODULATIONS, ndev)
        last = pop_substate(state, "last")
        if "modulation.lin" in last:
            state["last_scale"] = last["modulation.lin"][0].reshape(1, 1, hs)
            state["last_shift"] = last["modulation.lin"][1].reshape(1, 1, hs)
        if "norm.scale" in last:
            state["last_norm.weight"] = last["norm.scale"].float() + 1.0
        for p in ("weight", "bias"):
            if f"linear.{p}" in last:
                state[f"last_linear.{p}"] = last[f"linear.{p}"]

    # ---- host-side helpers (parameter-free) ----

    @staticmethod
    def timestep_embedding(t: float, dim: int = 256) -> torch.Tensor:
        """Reference temb (cos then sin), [1, 1, dim], computed in fp32 and cast to bf16 as the reference."""
        half = dim // 2
        freqs = torch.exp(-math.log(1e4) * torch.arange(half, dtype=torch.float32) / half)
        args = (torch.tensor([t]).float() * 1e3)[:, None, None] * freqs
        return torch.cat((torch.cos(args), torch.sin(args)), dim=-1).bfloat16()

    @staticmethod
    def rope_tables(pos: torch.Tensor, axes=(32, 48, 48), theta: float = 1e3) -> tuple[torch.Tensor, torch.Tensor]:
        """pos [L, 3] -> cos, sin [1, 1, L, 128], one value per adjacent pair repeated for both members."""
        cos, sin = [], []
        for i, d in enumerate(axes):
            scale = torch.arange(0, d, 2, dtype=torch.float64) / d
            omega = 1.0 / (theta**scale)
            angle = pos[:, i].double()[:, None] * omega
            cos.append(torch.cos(angle).float())
            sin.append(torch.sin(angle).float())
        cos = torch.cat(cos, dim=-1).repeat_interleave(2, dim=-1)
        sin = torch.cat(sin, dim=-1).repeat_interleave(2, dim=-1)
        return cos[None, None], sin[None, None]

    @staticmethod
    def token_order(valid_text: int, text_len: int, image_len: int) -> torch.Tensor:
        """Reference token indices ([text | image]) in device order [valid text | image | text padding]."""
        return torch.cat(
            [torch.arange(valid_text), torch.arange(text_len, text_len + image_len), torch.arange(valid_text, text_len)]
        )

    @staticmethod
    def positions(text_len: int, grid_h: int, grid_w: int) -> torch.Tensor:
        """sampling.prepare: text at (0, 0, 0), image token (h, w) at (0, h, w). [L, 3], reference order."""
        img = torch.zeros(grid_h, grid_w, 3)
        img[..., 1] = torch.arange(grid_h)[:, None]
        img[..., 2] = torch.arange(grid_w)[None, :]
        return torch.cat([torch.zeros(text_len, 3), img.reshape(-1, 3)])

    # ---- device ----

    def embed_context(self, context: ttnn.Tensor) -> ttnn.Tensor:
        """txtmlp on the text-fusion output [1, text_len, txt_dim] (replicated) -> [1, text_len, hidden]."""
        h = self.txt_norm(context, compute_kernel_config=self.hifi4_config)
        h = self.txt_in(h, compute_kernel_config=self.hifi4_config)
        return self.txt_out(h, compute_kernel_config=self.hifi4_config)

    def _seq_axes(self, rank: int, *, fracture_last: bool) -> list[int | None]:
        axes = [None] * rank
        axes[-2] = self.sp_axis if self.sp_factor > 1 else None
        if fracture_last and self.tp_factor > 1:
            axes[-1] = self.tp_axis
        return axes

    def place_text(self, txt: ttnn.Tensor, *, valid_text: int, image_len: int) -> ttnn.Tensor:
        """embed_context output [1, text_len, hidden] -> [1, L, hidden] in device order, zeros on the
        image rows, sharded on SP and fractured on TP. Once per prompt (host round trip)."""
        t = ttnn.to_torch(ttnn.get_device_tensors(txt)[0]).reshape(1, -1, self.hidden_size)
        text_len = t.shape[1]
        full = torch.zeros(1, text_len + image_len, self.hidden_size, dtype=t.dtype)
        full[:, :valid_text] = t[:, :valid_text]
        full[:, valid_text + image_len :] = t[:, valid_text:]
        return tensor.from_torch(full, device=self.mesh_device, mesh_axes=self._seq_axes(3, fracture_last=True))

    def image_mask(self, *, valid_text: int, text_len: int, image_len: int) -> ttnn.Tensor:
        """1 on image rows, 0 on text rows: [1, L, hidden] in device order, sharded like x."""
        m = torch.zeros(1, text_len + image_len, self.hidden_size, dtype=torch.bfloat16)
        m[:, valid_text : valid_text + image_len] = 1
        return tensor.from_torch(m, device=self.mesh_device, mesh_axes=self._seq_axes(3, fracture_last=True))

    def place_image(self, img: torch.Tensor, *, valid_text: int, text_len: int) -> ttnn.Tensor:
        """Patchified latent [1, image_len, 64] -> [1, L, 64] in device order (zeros on text rows), on SP."""
        image_len = img.shape[1]
        full = torch.zeros(1, text_len + image_len, img.shape[2], dtype=torch.bfloat16)
        full[:, valid_text : valid_text + image_len] = img
        return tensor.from_torch(full, device=self.mesh_device, mesh_axes=self._seq_axes(3, fracture_last=False))

    def place_rope(self, pos: torch.Tensor, *, valid_text: int, text_len: int) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Reference-order positions [L, 3] -> device-order cos/sin [1, 1, L, head_dim] on SP."""
        order = self.token_order(valid_text, text_len, pos.shape[0] - text_len)
        cos, sin = self.rope_tables(pos[order])
        axes = self._seq_axes(4, fracture_last=False)
        return (
            tensor.from_torch(cos, device=self.mesh_device, mesh_axes=axes),
            tensor.from_torch(sin, device=self.mesh_device, mesh_axes=axes),
        )

    def forward(
        self,
        *,
        img: ttnn.Tensor,
        txt: ttnn.Tensor,
        image_mask: ttnn.Tensor,
        temb: ttnn.Tensor,
        cos: ttnn.Tensor,
        sin: ttnn.Tensor,
        logical_n: int,
    ) -> ttnn.Tensor:
        """img: place_image output. txt: place_text output. image_mask: image_mask output.
        temb: [1, 1, 256] (timestep_embedding), replicated. cos/sin: place_rope output.
        logical_n: valid text + image tokens. Returns [1, L/sp, 64] in device order, sharded on
        SP, replicated on TP; image rows are valid_text .. valid_text + image_len - 1."""
        x = self.first(img, compute_kernel_config=self.hifi4_config)  # [1, L/sp, hidden/tp]
        x = ttnn.add(ttnn.multiply(x, image_mask), txt)

        t = self.tmlp_out(
            self.tmlp_in(temb, compute_kernel_config=self.hifi4_config), compute_kernel_config=self.hifi4_config
        )
        tvec = self.tproj(_gelu_tanh(t), compute_kernel_config=self.hifi4_config)

        for block in self.blocks:
            x = block(x, tvec=tvec, cos=cos, sin=sin, logical_n=logical_n)

        scale1p = ttnn.add(ttnn.add(t, self.last_scale.data), 1.0)
        shift = ttnn.add(t, self.last_shift.data)
        if self.tp_factor > 1:
            scale1p = ttnn.mesh_partition(scale1p, dim=2, cluster_axis=self.tp_axis)
            shift = ttnn.mesh_partition(shift, dim=2, cluster_axis=self.tp_axis)
        x = ttnn.squeeze(self.last_norm(ttnn.unsqueeze(x, 0), dynamic_weight=scale1p, dynamic_bias=shift), 0)
        if self.tp_factor > 1:
            x = self.ccl_manager.all_gather_persistent_buffer(x, dim=2, mesh_axis=self.tp_axis, use_hyperparams=True)
        return self.last_linear(x, compute_kernel_config=self.hifi4_config)
