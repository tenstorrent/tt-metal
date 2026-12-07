# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash MoE for the prefill: the shared ``TtMoe`` with V4.1's routing.

``model.py`` ``Gate`` / ``Expert`` / ``MoE``: 384 routed experts, top-6, ``sqrtsoftplus`` scores, the correction bias
(``ffn.gate.bias``) picks the experts but the weights come from the raw scores, normalised (``norm_topk_prob``) and
scaled by ``route_scale`` 1.5; one shared expert of the same 2304 intermediate; SwiGLU with ``swiglu_limit`` 10 (up clamped
both sides, gate from above) on both. No hash-routed layers. That is V4-Flash's gate with other counts, so the V4-Flash
kernels serve it (``GateComputeMode.DEVICE_FP32``, the fused ``SiluClamped`` routed experts).

The routed experts are FP4 in the checkpoint (e2m1 + an e8m0 scale per 32 along K): ``TtMoe`` converts a list of
per-expert HF-orientation dicts, so ``LazyExperts`` dequantises each expert only when the conversion asks for it (all 384
experts of a layer in fp32 would be 54 GB of host RAM). With ``weight_cache_path`` the converted tensors are cached as
.tensorbin and later builds pass ``routed_expert_weights=None``.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

import ttnn
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import compute_constants, extract_mesh_config
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe import TtMoe
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import GateComputeMode


_JW_STORE = [None, False]
# JW: the Dec 7 chip-calibrated GPTQ store (tools/jw_prefill_opt/README.md section 3f); the encoder layers 0-19 are in
# layers_00-19/, the decoder layers 20-39 in layers_20-39/.
_JW_GPTQ_HF = "jerrywangTT/DeepSeek-V4.1-Flash-1017-GPTQ-BFP4-experts/layers_00-19"


def _jw_hf_split(spec: str):
    """``hf`` -> (repo, folder) of ``_JW_GPTQ_HF``; ``hf:<org>/<repo>/<folder>`` -> that repo and folder ("" = repo root)."""
    parts = (_JW_GPTQ_HF if spec == "hf" else spec[3:]).strip("/").split("/")
    return "/".join(parts[:2]), "/".join(parts[2:])


def _jw_gptq_hf(spec: str) -> str:
    """Downloads only the store's folder (143 GB for the default) into the Hugging Face cache (``HF_HOME``; a later call
    finds it there) and returns its local path."""
    from huggingface_hub import snapshot_download

    repo, sub = _jw_hf_split(spec)
    root = Path(snapshot_download(repo, allow_patterns=[f"{sub}/*"] if sub else None))
    return str(root / sub) if sub else str(root)


def _jw_hf_store(gs, spec: str):
    """A Hugging Face store that knows its layers from the repo's file list and downloads on the first layer read, so a
    build that only needs layers the store does not hold (e.g. BFP4 decoder layers) downloads nothing."""
    from huggingface_hub import list_repo_files

    repo, sub = _jw_hf_split(spec)
    held = set()
    for f in list_repo_files(repo):
        p = Path(f)
        if p.parent.as_posix() == (sub or ".") and p.name.startswith("layer_") and p.suffix == ".pt":
            held.add(int(p.stem.split("_")[1]))
    st = gs.Store(".")
    load = st.layer

    def layer(L, _st=st, _load=load):
        if not getattr(_st, "_jw_fetched", False):
            _st.root, _st._jw_fetched = Path(_jw_gptq_hf(spec)), True
        return _load(L)

    st.layer = layer
    st.layers = lambda _h=frozenset(held): _h
    return st


def _jw_gptq_store():
    """JW: GPTQ-rounded routed experts for the layers whose routed experts are BFP4 (``LazyExperts(gptq=True)``).
    V41_PREFILL_GPTQ_STORE: unset or ``hf`` = the Dec 7 store from Hugging Face (``_JW_GPTQ_HF``, see
    ``_jw_hf_store``); ``hf:<org>/<repo>/<subdir>`` = another Hugging Face store; ``<dir>`` = a local store
    (jw_gptq_store format, layer_L.pt); ``none`` = off (plain rounding of the checkpoint). Only a build that converts the
    routed experts reads it; once the ttnn weight cache is complete, launches load the cache and never touch the store."""
    d = os.environ.get("V41_PREFILL_GPTQ_STORE", "hf").strip()
    if d.lower() in ("", "0", "none", "off"):
        return None
    if not _JW_STORE[1]:
        from . import jw_gptq_store as gs

        if d == "hf" or d.startswith("hf:"):
            st = _jw_hf_store(gs, d)
        else:
            st = gs.Store(d)
            st.layers = lambda _d=d: {int(f.stem.split("_")[1]) for f in Path(_d).glob("layer_*.pt")}
        _JW_STORE[0], _JW_STORE[1] = st, True
    return _JW_STORE[0]


class LazyExperts(Sequence):
    """``[expert e] -> {"gate_proj": w1, "up_proj": w3, "down_proj": w2}`` (bf16, ``[out, in]``), read from the checkpoint
    on access. ``gptq``: take the layer's experts from the GPTQ store when it holds the layer (BFP4 builds only: the
    store's values sit on the BFP4 grid, so a BFP8 build would lose the checkpoint's extra precision)."""

    def __init__(self, ck, layer: int, n_experts: int, gptq: bool = False):
        self.ck, self.layer, self.n, self.gptq = ck, int(layer), int(n_experts), bool(gptq)
        self._last = (None, None)  # the gather reads [e]["gate_proj"], [e]["up_proj"], [e]["down_proj"] back to back

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, e):
        if isinstance(e, slice):
            return [self[i] for i in range(*e.indices(self.n))]
        e = int(e)
        if self._last[0] != e:
            store = _jw_gptq_store() if self.gptq else None
            if store is not None and self.layer in store.layers():
                # JW: GPTQ-rounded weights already on the BFP4 grid (16 outputs share an exponent, no gamma fold)
                w = {pp: store.logical(self.layer, e, pp).t().contiguous() for pp in ("w1", "w2", "w3")}
            else:
                w = self.ck.expert(self.layer, e)
            self._last = (
                e,
                {"gate_proj": w["w1"].bfloat16(), "up_proj": w["w3"].bfloat16(), "down_proj": w["w2"].bfloat16()},
            )
        return self._last[1]


def _routed_cache_complete(path: Path, layer: int, experts_per_chip: int, dtype) -> bool:
    """Every routed-expert .tensorbin of this layer in THIS dtype (``TtRoutedExpert.check_cache_complete`` globs without the
    dtype, so a BFP8 cache would pass for a BFP4 build and load-cache mode would then convert empty tensors)."""
    tag = {ttnn.bfloat8_b: "BFLOAT8_B", ttnn.bfloat4_b: "BFLOAT4_B"}[dtype]
    return all(
        (path / f"layer_{layer}.routed_expert.local_{i}_{proj}_dtype_{tag}_layout_TILE.tensorbin").exists()
        for i in range(experts_per_chip)
        for proj in ("gate", "up", "down")
    )


def build_v41_moe(
    mesh_device,
    cfg,
    layer: int,
    w: dict,
    *,
    seq_len_per_chip: int,
    ck=None,
    num_links=2,
    topology=ttnn.Topology.Linear,
    dispatch_buffer_capacity_factor: int = 2,
    routed_expert_weights_dtype=None,
    weight_cache_path: Optional[Path] = None,
    load_routed_from_cache: bool = False,
) -> TtMoe:
    """``w``: the layer's ``V41Checkpoint.layer(L)`` dict (gate / shared expert); the routed experts are read through
    ``ck`` (``LazyExperts``) unless ``load_routed_from_cache`` (a complete .tensorbin cache under ``weight_cache_path``).
    Routed weights default to BFP8 (``V41_PREFILL_EXPERT_DTYPE=bfp4`` for BFP4): a BFP block shares one exponent over 16
    OUTPUT channels of ``W.T`` whose e8m0 scales differ, so BFP4's 3 mantissa bits cannot hold the FP4 values (tt-blaze
    DS41F-0019: the decode ring's BFP4 experts cost 0.009-0.016 MoE PCC); at 384 x 2304 BFP8 is ~9 GB per chip for the 20
    encoder layers on 8 x 4."""
    # WS2 (prefill TTFT plan 3.2): V41_MOE_ROW_RING=1 runs the SP-axis (axis 0) dispatch and combine as Ring -- pure data
    # movement, so the same values land in the same slots -- and keeps every TP-axis collective (gate all-reduce, shared
    # expert reduce-scatter, post-combine reduce) Linear, i.e. the same summation order. Needs a fabric that wraps axis 0
    # (PREFILL_FABRIC_MODE=2d_torus_y or 2d_torus_xy on an 8 x 4 Galaxy).
    if os.environ.get("V41_MOE_ROW_RING", "0") == "1" and not isinstance(topology, tuple):
        topology = (ttnn.Topology.Ring, topology)
    # jw: V41_MOE_COL_RING=1 also runs the TP-axis (axis 1) collectives as Ring -- needs PREFILL_FABRIC_MODE=2d_torus_xy.
    # Changes the TP reduction order (gate all-reduce, shared RS, routed RS), so it is not bit-identical by construction.
    if os.environ.get("V41_MOE_COL_RING", "0") == "1" and isinstance(topology, tuple):
        topology = (topology[0], ttnn.Topology.Ring)
    if routed_expert_weights_dtype is None:
        routed_expert_weights_dtype = (
            ttnn.bfloat4_b if os.environ.get("V41_PREFILL_EXPERT_DTYPE", "bfp8") == "bfp4" else ttnn.bfloat8_b
        )
        # JW: V41_PREFILL_EXPERT_BFP8_LAYERS="15-19,3" keeps those layers' routed experts at BFP8 (precision by layer)
        keep = set()
        for part in os.environ.get("V41_PREFILL_EXPERT_BFP8_LAYERS", "").split(","):
            if "-" in part:
                a, b = part.split("-")
                keep.update(range(int(a), int(b) + 1))
            elif part.strip():
                keep.add(int(part))
        if int(layer) in keep:
            routed_expert_weights_dtype = ttnn.bfloat8_b
    mesh_config = extract_mesh_config(mesh_device)
    n_experts = int(cfg.n_routed_experts)
    from . import jw_eplb as _eplb  # jw

    _jw_eplb_on = _eplb.enabled()
    n_gate = n_experts
    if _jw_eplb_on:  # jw: renumbered expert space with SPARE replica slots per chip
        n_experts = mesh_device.get_num_devices() * _eplb.epc()
        if weight_cache_path is not None:
            weight_cache_path = Path(os.environ.get("JW_EPLB_CACHE", "/mnt/nvme0/jerrywang/sd/v41p_eplb")) / Path(weight_cache_path).name
            Path(weight_cache_path).mkdir(parents=True, exist_ok=True)
    (
        experts_per_chip,
        metadata_len,
        max_dispatch_buffer_token_size,
        max_dispatched_tokens_per_expert,
    ) = compute_constants(
        seq_len_per_chip,
        n_experts,
        cfg.n_activated_experts,
        mesh_device.get_num_devices(),
        mesh_config.dispatch_group_size,
        dispatch_buffer_capacity_factor,
    )
    if not load_routed_from_cache and weight_cache_path is not None:
        load_routed_from_cache = _routed_cache_complete(
            Path(weight_cache_path), layer, experts_per_chip, routed_expert_weights_dtype
        )
    routed = (
        None
        if load_routed_from_cache
        else LazyExperts(ck, layer, n_gate, gptq=routed_expert_weights_dtype == ttnn.bfloat4_b)
    )
    if _jw_eplb_on and routed is not None:
        routed = _eplb.ReplicaExperts(routed, layer, mesh_device.get_num_devices())
    shared = {
        "gate_proj": w["ffn.shared_experts.w1.weight"].float(),
        "up_proj": w["ffn.shared_experts.w3.weight"].float(),
        "down_proj": w["ffn.shared_experts.w2.weight"].float(),
    }
    return TtMoe(
        mesh_device=mesh_device,
        dispatch_group_size=mesh_config.dispatch_group_size,
        num_dispatch_groups=mesh_config.num_dispatch_groups,
        experts_per_chip=experts_per_chip,
        num_routed_experts=n_experts,
        num_experts_per_tok=cfg.n_activated_experts,
        # main defaults Blackhole routed-expert weights to ND-sharded DRAM; keep the interleaved placement this prefill was
        # validated with (DRAM headroom at 1M, the measured TTFT table) until an A/B says otherwise
        routed_expert_weights_dram_nd_sharded=os.environ.get("V41_EXPERT_ND_SHARDED", "0") == "1",  # jw A/B
        routed_expert_hybrid_token_threshold=(int(os.environ["V41_HYBRID_T"]) if os.environ.get("V41_HYBRID_T") else None),  # jw
        metadata_len=metadata_len,
        max_dispatched_tokens_per_expert=max_dispatched_tokens_per_expert,
        max_dispatch_buffer_token_size=max_dispatch_buffer_token_size,
        seq_len_per_chip=seq_len_per_chip,
        emb_dim=cfg.dim,
        hidden_dim=cfg.moe_inter_dim,
        n_expert_groups=1,
        n_limited_groups=1,
        route_scale=float(cfg.route_scale),
        num_links=num_links,
        topology=topology,
        routed_expert_weights=routed,
        shared_expert_weights=shared,
        routed_expert_activations_dtype=ttnn.bfloat8_b,
        routed_expert_weights_dtype=routed_expert_weights_dtype,
        shared_expert_activations_dtype=ttnn.bfloat16,
        activation=getattr(ttnn.RoutedExpertActivation, "SiluClamped", ttnn.RoutedExpertActivation.Silu),
        shared_expert_swiglu_limit=float(cfg.swiglu_limit),
        # JW: V41_PREFILL_SHARED_DTYPE=bfp4 -> encoder layers' (L < 20) shared expert weights in BFP4
        shared_expert_weights_dtype=(
            ttnn.bfloat4_b
            if os.environ.get("V41_PREFILL_SHARED_DTYPE") == "bfp4" and int(layer) < 20
            else ttnn.bfloat8_b
        ),
        gate_weights={"weight": w["ffn.gate.weight"].float(), "e_score_correction_bias": w["ffn.gate.bias"].float()},
        gate_fallback_mode=GateComputeMode.DEVICE_FP32,
        weight_cache_path=weight_cache_path,
        layer_idx=layer,
        jw_gate_experts=n_gate if _jw_eplb_on else None,
        jw_eplb=_eplb.Remap(mesh_device, layer) if _jw_eplb_on else None,
        overlap_shared_expert_with_dispatch=True,
        routing_use_l1_small_for_semaphores=True,
        rms_norm_eps=cfg.norm_eps,
        score_func=cfg.score_func,
    )
