# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""MoE MLP for MiniMax-M3: host top-k router + always-on shared expert + expert-parallel routed experts.

Expert-parallel only (the deployment path): the routed experts run TtMiniMaxMoE (the DeepSeek EP
dispatch/combine reused verbatim + the fused unified_routed_expert_ffn kernel with M3's clamped
swigluoai activation) across the mesh. Needs multi-device + fabric. The single-device / non-EP
expert backends were removed in the prefill cleanup; this mirrors deepseek_v3_d_p's EP-only MoE.
"""

import os
from collections.abc import Mapping, Sequence

import ttnn
from models.demos.minimax_m3.utils.checkpoint import ROUTED_EXPERT_SWIGLU
from models.demos.minimax_m3.utils.general_utils import get_cache_file_name
from models.demos.minimax_m3.utils.profiler_utils import FINE, zone
from models.demos.minimax_m3.utils.substate import substate

from .attention.operations import assert_sharded_residual_unpadded
from .dense_mlp import DenseMLP
from .moe.shared_overlap import fuse_shared_rs_enabled
from .residual import use_sharded_residual
from .topk import TopKRouter


def _key_substate(state, key: str) -> dict:
    """substate() that tests key names before reading any value (a lazy state dict reads only the matches)."""
    prefix = f"{key}."
    return {k[len(prefix) :]: state[k] for k in state if k.startswith(prefix)}


class _PrefixView(Mapping):
    """substate(state, key) as a view: values are read from `state` on access, nothing is held."""

    def __init__(self, state, key: str):
        self.state, self.prefix = state, f"{key}."
        self._keys = [k[len(self.prefix) :] for k in state if k.startswith(self.prefix)]

    def __getitem__(self, k):
        return self.state[self.prefix + k]

    def __iter__(self):
        return iter(self._keys)

    def __len__(self):
        return len(self._keys)


_ROUTED_KEYS = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}


class _ExpertView(Mapping):
    """{gate_proj, up_proj, down_proj} of one expert, each read from the experts state dict on access."""

    def __init__(self, sd, e: int):
        self.sd, self.e = sd, e

    def __getitem__(self, key):
        return self.sd[f"{self.e}.{_ROUTED_KEYS[key]}.weight"]

    def __iter__(self):
        return iter(_ROUTED_KEYS)

    def __len__(self):
        return len(_ROUTED_KEYS)


class _LazyRoutedExperts(Sequence):
    """The routed-expert list TtRoutedExpert converts, as views: nothing is held between accesses."""

    def __init__(self, sd, n: int):
        self.sd, self.n = sd, n

    def __getitem__(self, e):
        if not 0 <= e < self.n:
            raise IndexError(e)
        return _ExpertView(self.sd, e)

    def __len__(self):
        return self.n


def _make_cache_subdir(tensor_cache_path, name):
    """Create (if needed) and return a Path subdir of the layer's weight cache for EP / composite
    expert weights (they do `path / cache_name`). Returns None when no cache path is configured.

    Raises a clear, actionable error if the cache dir is not writable — typically the shared weight
    cache is owned by another user (read-only), so building a NOT-yet-cached set of weights (e.g. the
    composite MoE on its first run) fails. The fix is to point TT_CACHE_PATH at a directory you own."""
    if not tensor_cache_path:
        return None
    from pathlib import Path

    d = Path(str(tensor_cache_path)) / name
    try:
        d.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise PermissionError(
            f"Cannot create weight-cache dir {d}: {e}. The cache directory is not writable (often "
            f"because it is owned by another user). Set TT_CACHE_PATH to a directory you own to "
            f"populate the cache there — optionally seed it from the existing cache first with "
            f"`cp -a --reflink=auto '<existing tensor_cache_...>' \"$TT_CACHE_PATH\"/` to avoid "
            f"re-tilizing the shared weights."
        ) from e
    return d


def _ep_cache_dir(tensor_cache_path):
    """Cache dir for the DeepSeek-style EP sub-modules (gate / routed_expert)."""
    return _make_cache_subdir(tensor_cache_path, "experts_ep")


class MLP:
    """Router + shared expert + expert-parallel routed experts (EP MoE)."""

    def __init__(
        self,
        mesh_device,
        hf_config,
        state_dict,
        ccl_manager,
        dtype=ttnn.bfloat16,
        tensor_cache_path=None,
        mesh_config=None,
        expert_weight_dtype=ttnn.bfloat4_b,
        use_ep_moe=False,
        ep_seq_len_per_chip=1024,
        overlap_shared_expert=True,
        shared_weight_dtype=ttnn.bfloat16,
    ):
        self.mesh_device = mesh_device
        self.mesh_config = mesh_config
        self.ccl = ccl_manager
        # Residual-stream layout (tt/residual.py). Sharded => this block CONSUMES full emb (the layer's
        # single pre-MLP all-gather, shared with the router and the shared expert) and RETURNS emb/tp:
        # the routed side stops at its reduce-scatter, the shared expert reduce-scatters instead of
        # all-reducing, and the two are added in emb/tp. That removes two of the three all-gathers this
        # block pays under the replicated layout.
        self.sharded_residual = use_sharded_residual() and mesh_config is not None and mesh_config.tp > 1
        # Split state dict. MiniMax's SparseMoeBlock has `gate.weight` (no bias) plus a sibling
        # `e_score_correction_bias` buffer; experts live under `experts.*`.
        # M4_WCACHE_STREAM_EXPERTS=1: substate() runs state.items(), which on a lazy state dict (M4's checkpoint view)
        # reads and dequantizes EVERY expert once per call; select by key first, and keep the experts as a view.
        stream = os.environ.get("M4_WCACHE_STREAM_EXPERTS", "0") == "1"
        sub = _key_substate if stream else substate
        router_state_dict = dict(sub(state_dict, "gate"))
        if state_dict and "e_score_correction_bias" in state_dict:
            router_state_dict["e_score_correction_bias"] = state_dict["e_score_correction_bias"]
        experts_state_dict = _PrefixView(state_dict, "experts") if stream else substate(state_dict, "experts")

        self.router = TopKRouter(
            mesh_device,
            hf_config,
            router_state_dict,
            tensor_cache_path=get_cache_file_name(tensor_cache_path, "router"),
            # Tokens per device per forward — lets the router size the fused gate's wide bias at init.
            num_tokens=ep_seq_len_per_chip,
            mesh_config=mesh_config,
        )

        # Cache-only loading: an empty state_dict means "load every tilized weight from the on-disk
        # cache" (the source bf16 was skipped). Conditional submodules must then be built from the
        # cache rather than skipped, so key their construction off the model config / cache, not off
        # substate presence (which is empty in this mode). See tt/weight_cache.py.
        cache_only = not state_dict

        # Always-on shared expert (block_sparse_moe.shared_experts.{gate,up,down}_proj), a plain
        # clamped-swigluoai FFN at shared_intermediate_size. Its output is ADDED to the routed-expert
        # output (the routed side already carries routed_scaling_factor from the router). Reuses DenseMLP.
        # n_shared_experts is 1 (check_supported_config) -> build it from cache in cache-only mode.
        assert hf_config.n_shared_experts == 1, f"n_shared_experts={hf_config.n_shared_experts}: exactly one is built"
        shared_state_dict = sub(state_dict, "shared_experts")
        self.shared_expert = (
            DenseMLP(
                mesh_device,
                hf_config,
                shared_state_dict,
                mesh_config=mesh_config,
                ccl_manager=ccl_manager,
                weight_dtype=shared_weight_dtype,
                tensor_cache_path=get_cache_file_name(tensor_cache_path, "shared_expert"),
            )
            if (shared_state_dict or cache_only)
            else None
        )

        # Expert-parallel routed experts (TtMiniMaxMoE): expert-parallel, host gate. Bundles its own
        # gate, so we bypass self.router for routing inside it. Needs multi-device + fabric.
        self.use_ep_moe = use_ep_moe and mesh_device.get_num_devices() > 1
        if not self.use_ep_moe:
            raise NotImplementedError(
                "MiniMax-M3 MoE is expert-parallel only (use_ep_moe=True + multi-device). The "
                "single-device / non-EP expert backends were removed in the prefill cleanup."
            )

        from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import compute_constants, extract_mesh_config

        from .moe.tt_minimax_moe import TtMiniMaxMoE

        mc = extract_mesh_config(mesh_device)
        dgs, ndg = mc.dispatch_group_size, mc.num_dispatch_groups
        E = hf_config.num_local_experts
        # Size the dispatch buffer for the worst case (all top-k picks of every column token on one
        # chip) so dispatch can never drop rows; TtMiniMaxMoE relies on that to run combine with
        # init_zeros=False. compute_constants' base capacity is dgs*seq, hence factor = top-k.
        # DRAM cost vs the previous factor 2 (+2*dgs*seq = 16384 rows x emb 6144 per chip): the bf16
        # ROW_MAJOR dispatch buffer grows ~192 MiB, and the fused routed-expert op allocates a fresh
        # bfp8 TILE output of the same row count (~102 MiB) while the dispatch buffer is still alive,
        # so the peak growth during experts_mm is ~294 MiB per chip. Combine output is seq*topk rows
        # and does not scale with this factor.
        topk = hf_config.num_experts_per_tok
        experts_per_chip, metadata_len, max_buf, max_tok = compute_constants(
            ep_seq_len_per_chip, E, topk, mesh_device.get_num_devices(), dgs, topk
        )
        assert max_buf >= dgs * ep_seq_len_per_chip * topk, "dispatch buffer below worst case; rows could drop"
        # MiniMax experts: w1=gate, w3=up, w2=down (direct map, no transpose). None in cache-only mode —
        # TtRoutedExpert then loads the tilized per-expert weights straight from the cache.
        # M4_WCACHE_STREAM_EXPERTS=1: hand the conversion a lazy view instead of a list, so an expert's bf16 weights
        # are read on access and dropped after its local-index step (8 experts live, not all E: the list holds
        # ~84 GB for 384 experts). Same tensors in the same per-file order, so the same cache bytes.
        if cache_only:
            routed_w = None
        elif stream:
            routed_w = _LazyRoutedExperts(experts_state_dict, E)
        else:
            routed_w = [
                {
                    "gate_proj": experts_state_dict[f"{e}.w1.weight"],
                    "up_proj": experts_state_dict[f"{e}.w3.weight"],
                    "down_proj": experts_state_dict[f"{e}.w2.weight"],
                }
                for e in range(E)
            ]
        # The MoE's closing TP reduce-scatter. Routed through MeshConfig so it uses
        # reduce_scatter_minimal_async with the same ping-pong + barrier semaphores as every other M3
        # collective, instead of the plain `ttnn.reduce_scatter` prim (which carries no barrier
        # semaphore), so every M3 collective goes through one managed path.
        # Contract: reduce over the TP axis, scatter on the last dim.
        # dim is resolved from the tensor's rank rather than passed as -1: MeshConfig.reduce_scatter
        # forwards straight to reduce_scatter_minimal_async, which (unlike the ttnn.reduce_scatter
        # wrapper it replaces) does not normalize a negative dim.
        moe_reduce_scatter = None
        if mesh_config is not None and ccl_manager is not None and mesh_config.tp > 1:
            # Same guard attention's apply_reduce_scatter runs: a non-tile-aligned hidden/tp would land
            # output-dim padding inside one TP column's residual slice after the scatter.
            assert_sharded_residual_unpadded(mesh_config, hf_config.hidden_size)
            moe_reduce_scatter = lambda t: mesh_config.reduce_scatter(  # noqa: E731
                t, ccl_manager, dim=len(t.shape) - 1, axis=mesh_config.tp_axis
            )

        # Shared-expert schedule (tt/moe/shared_overlap.py), both on by default: overlap_shared runs it on its
        # own sub-device while dispatch runs (TtPrefillRuntimeConfig.overlap_shared_expert); fuse_shared_rs
        # folds its TP collective into the routed reduce-scatter.
        self.overlap_shared = overlap_shared_expert and self.shared_expert is not None
        self.fuse_shared_rs = fuse_shared_rs_enabled() and self.shared_expert is not None

        # Routed experts: DeepSeek EP dispatch/combine + the fused unified_routed_expert_moe kernel with the
        # clamped swigluoai activation, whose alpha / limit are baked into the kernel. See TtMiniMaxMoE.
        assert (hf_config.swiglu_alpha, hf_config.swiglu_limit) == ROUTED_EXPERT_SWIGLU, (
            f"config swiglu alpha/limit {(hf_config.swiglu_alpha, hf_config.swiglu_limit)} != the routed-expert "
            f"kernel's {ROUTED_EXPERT_SWIGLU}"
        )
        assert hf_config.scoring_func == "sigmoid", f"scoring_func={hf_config.scoring_func!r}: the gate is sigmoid-only"
        self.experts = TtMiniMaxMoE(
            mesh_device=mesh_device,
            dispatch_group_size=dgs,
            num_dispatch_groups=ndg,
            experts_per_chip=experts_per_chip,
            num_routed_experts=E,
            num_experts_per_tok=hf_config.num_experts_per_tok,
            metadata_len=metadata_len,
            max_dispatched_tokens_per_expert=max_tok,
            max_dispatch_buffer_token_size=max_buf,
            seq_len_per_chip=ep_seq_len_per_chip,
            emb_dim=hf_config.hidden_size,
            hidden_dim=hf_config.intermediate_size,
            gate_weights=router_state_dict,
            routed_expert_weights=routed_w,
            num_links=ccl_manager.num_links,
            routed_expert_weights_dtype=expert_weight_dtype,
            weight_cache_path=_ep_cache_dir(tensor_cache_path),
            # The model's routed_scaling_factor: the internal gate applies it to the top-k weights whenever
            # gate_fallback_mode selects it over the caller-supplied topk.
            route_scale=hf_config.routed_scaling_factor,
            reduce_scatter_fn=moe_reduce_scatter,
            overlap_shared_expert=self.overlap_shared,
        )
        self.ep_num_links = ccl_manager.num_links

    def __call__(self, hidden_states, chunks=None):
        """Forward (prefill): shared expert + expert-parallel routed experts.

        chunks: the forward's PrefillChunks (common/prefill/prefill_chunk.py), or None for all rows real. Their real-token
        ranges drive the padding config below (see TopKRouter.build_padding_config); a wrong range silently
        drops real tokens.

        hidden_states: per-device [1,1,S,H] at FULL emb (the prompts/seq-shards live in the mesh rows).
        Under a sharded residual that full width comes from the layer's single pre-MLP all-gather, and
        all three consumers here — the router, the shared expert and the EP dispatch — read that one
        tensor. The EP dispatch reads rows via cluster_axis=0; the router runs per-row (each row routes
        its own tokens).

        Returns emb/tp under a sharded residual (routed reduce-scatter + shared reduce-scatter, added),
        or full emb under the replicated one (the routed output is all-gathered back and the shared
        expert all-reduced), matching the layer residual either way.

        With overlap_shared / fuse_shared_rs the shared expert runs inside the MoE, right after dispatch is
        enqueued (concurrently with it under overlap_shared), and its TP collective runs after the MoE or,
        under fuse_shared_rs, is folded into the routed reduce-scatter. The output contract is the same.
        """
        scheduled = self.overlap_shared or self.fuse_shared_rs
        shared_out = None
        if self.shared_expert is not None and not scheduled:
            with zone("shared_expert"):
                shared_out = self.shared_expert(hidden_states)

        Hfull = hidden_states.shape[-1]
        # ONE padding config per forward, shared by the gate and the EP dispatch. Built (and memoized) by
        # the router; None when every row is real. Both consumers must see the SAME tensor — the gate
        # sentinel-marks the padded rows and dispatch shortens its token loop to match. See tt/topk.py.
        padding_config = self.router.build_padding_config(chunks)
        with zone("router_topk"):
            idx, wts = self.router(hidden_states, padding_config=padding_config)  # per-row top-k
        x3d = ttnn.squeeze(hidden_states, dim=0)  # [1,1,S,H] -> [1,S,H] per device
        if scheduled:

            def shared_fn(sub_device, keep_alive):
                return self.shared_expert.partial(hidden_states, sub_device=sub_device, keep_alive=keep_alive)

            out, shared_partial = self.experts(
                x3d,
                topk_indices=idx,
                topk_weights=wts,
                padding_config=padding_config,
                shared_fn=shared_fn,
                overlap=self.overlap_shared,
                fuse_shared=self.fuse_shared_rs,
            )
            if shared_partial is not None:
                with zone("shared_expert"):
                    shared_out = self.shared_expert.reduce(shared_partial)
        else:
            out = self.experts(
                x3d, topk_indices=idx, topk_weights=wts, padding_config=padding_config
            )  # -> [1,S,H/tp] reduce-scattered
        out = ttnn.unsqueeze(out, dim=0)  # -> [1,1,S,H/tp]
        if not self.sharded_residual and self.mesh_device.shape[1] > 1 and out.shape[-1] < Hfull:
            # TP all-gather (reduce-scattered emb -> full emb). Use the MANAGED all_gather_async
            # (mesh_config.allgather, semaphore/barrier-managed — the path DeepSeek's MoE uses) instead of
            # the raw ttnn.all_gather: the raw op left a stale tile-face on a non-device-0 TP column's
            # slice under the full-model footprint -> ~1e38 garbage -> token-0 (token-0 hunt 2026-06-29).
            with zone("tp_allgather"):
                if self.mesh_config is not None and self.ccl is not None:
                    out = self.mesh_config.allgather(out, self.ccl, axis=1, dim=3)
                else:
                    out = ttnn.all_gather(
                        out, dim=-1, cluster_axis=1, num_links=self.ep_num_links, topology=ttnn.Topology.Linear
                    )
        if shared_out is not None:
            with zone("add_shared", FINE):
                out = ttnn.add(out, shared_out)
            shared_out.deallocate(True)
        return out
