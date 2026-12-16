# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Imports the MAGI-2 preview and refiner model files (SandAI-org/MAGI-2-preview @ f68a0f9, Apache-2.0) on CPU, as
the reference for the module tests. The model files hard-import GPU-only packages, so this module installs stubs
before importing them, and replaces the GPU kernels the forward passes call with torch code:

| Replaced | By |
|---|---|
| `triton`, `triton.language`, `torch.library.triton_op` / `wrap_triton` | inert stubs (only the CUDA paths use them) |
| `flash_attn_interface`, `magi_attn_extensions`, `flash_attn` | stubs; `flash_attn.layers.rotary.apply_rotary_emb` = the preview's own `apply_rotary_emb_torch` |
| `magi_compiler` (`magi_compile`, `magi_register_custom_op`, `CompileConfig`) | identity decorators |
| `torch.compile` (decorates swiglu7 and the RMSNorm torch paths) | identity, so no CPU C++ build is needed |
| `inference.infra.*` (process groups, Ulysses CP) | world size 1 |
| `inference.common.magi2_config` | plain namespaces built by `preview_config()` / `refiner_config()` |
| preview `flash_attn_with_sink` (FA3 + sink) | fp32 softmax attention on bf16 q/k/v per varlen segment, times sigmoid(lse - sink), bf16 out |
| preview MoE `flash_mh_moe_fwd` (Triton) | loop over experts in fp32, hidden rounded to the weight dtype, bf16 out |
| refiner `flex_flash_attn_with_cp` (MagiAttention) | fp32 attention on bf16 q/k/v under the block-window mask of `RefinerWindowGeometry` |

Routing (`inference/flash_mh_moe/route.py`) is the model's own torch code. The model code location comes from the
env var MAGI2_CODE (the clone's root, containing `inference/`).
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import math
import os
import sys
import types
from types import SimpleNamespace

import torch

_IDENTITY = lambda *a, **k: (lambda f: f)  # noqa: E731


def stub_module(name: str, **attrs) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    mod.__path__ = []
    mod.__spec__ = importlib.machinery.ModuleSpec(name, None)  # importlib.util.find_spec() rejects a None spec
    sys.modules[name] = mod
    return mod


class _Anything:
    """Stand-in for unused GPU symbols: any attribute or call returns another stand-in."""

    def __getattr__(self, name):
        return _Anything()

    def __call__(self, *args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return _Anything()


class _Constexpr:
    def __init__(self, value=None):
        self.value = value


_IMPORT_ONLY = ("triton", "triton.language")  # removed again after the import, so torch never sees a fake triton


def _install_stubs(code_root: str) -> None:
    torch.library.triton_op = _IDENTITY
    torch.library.wrap_triton = lambda f: f

    triton = stub_module("triton", jit=lambda f=None, **k: (f if f is not None else (lambda g: g)), cdiv=lambda a, b: -(-a // b),
                     next_power_of_2=lambda n: 1 << (int(n) - 1).bit_length(), autotune=_IDENTITY,
                     Config=_Anything(), heuristics=_IDENTITY)  # fmt: skip
    triton.language = stub_module("triton.language", constexpr=_Constexpr, float32=None, bfloat16=None, int32=None)
    stub_module("flash_attn_interface", flash_attn_3_cuda=_Anything(), flash_attn_func=_Anything())
    stub_module("magi_attn_extensions")
    stub_module("magi_attn_extensions.fa3_interface_with_sink", FA3VarlenFuncWithSink=_Anything(),
            fa3_func_with_sink=_Anything(), fa3_varlen_func_with_sink=_Anything())  # fmt: skip
    stub_module("magi_compiler", magi_compile=_IDENTITY, magi_register_custom_op=_IDENTITY)
    stub_module("magi_compiler.api", magi_register_custom_op=_IDENTITY)
    stub_module("magi_compiler.config", CompileConfig=object)
    try:
        import einops  # noqa: F401
    except ImportError:  # only the RoPE table repeat is used on CPU

        def repeat(t, pattern, **_):
            assert pattern in ("... d -> ... 1 (2 d)", "... d -> ... 1 (d 2)"), pattern
            t = t.unsqueeze(-2)
            return torch.cat([t, t], -1) if "(2 d)" in pattern else t.repeat_interleave(2, -1)

        stub_module("einops", repeat=repeat, rearrange=_Anything())
    stub_module("flash_attn")
    stub_module("flash_attn.layers")
    stub_module("flash_attn.layers.rotary", apply_rotary_emb=lambda x, cos, sin, interleaved=False: _rope(x, cos, sin))

    inference = stub_module("inference")
    inference.__path__ = [os.path.join(code_root, "inference")]
    psm = SimpleNamespace(get_world_size=lambda *_: 1, get_parallel_group=lambda *_: None, get_local_rank=lambda *_: 0)
    stub_module("inference.infra")
    stub_module("inference.infra.distributed", psm=psm)
    stub_module("inference.infra.parallelism")
    stub_module("inference.infra.parallelism.all_to_all_primitive", batch_scatter_head_gather_seqlen=_Anything(),
            scatter_seqlen_gather_head=_Anything())  # fmt: skip
    stub_module("inference.infra.parallelism.context_parallel", ulysses_scheduler=_Anything())
    stub_module("inference.utils", env_is_true=lambda *_: False)
    stub_module("inference.common")
    stub_module("inference.common.magi2_config", ModelConfig=SimpleNamespace, MoEConfig=SimpleNamespace,
            Magi2RefinerModelConfig=SimpleNamespace)  # fmt: skip
    route = _load("inference.flash_mh_moe.route", os.path.join(code_root, "inference/flash_mh_moe/route.py"))
    stub_module("inference.flash_mh_moe", compute_topk_probs_and_indices=route.compute_topk_probs_and_indices,
            flash_mh_moe_global_sort=route.flash_mh_moe_global_sort, flash_mh_moe_fwd=_mh_moe_fwd)  # fmt: skip
    stub_module("inference.model")


def _load(name: str, path: str) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _rope(x, cos, sin):
    return _PREVIEW.apply_rotary_emb_torch(x, cos, sin)


def attention_bf16_inputs(q, k, v, scale, mask=None, sink=None):
    """q [Hq, Sq, D], k / v [Hkv, Sk, D] (GQA by repetition), fp32 math on the bf16-rounded inputs, as FA3 reads
    them. `sink` [Hq]: out * sigmoid(lse - sink). Returns fp32 [Hq, Sq, D]."""
    group = q.shape[0] // k.shape[0]
    q, k, v = (t.bfloat16().float() for t in (q, k, v))
    k, v = k.repeat_interleave(group, 0), v.repeat_interleave(group, 0)
    outs = []
    for h in range(0, q.shape[0], 4):  # 4 heads at a time bounds the [H, Sq, Sk] logits
        logits = torch.einsum("hqd,hkd->hqk", q[h : h + 4], k[h : h + 4]) * scale
        if mask is not None:
            logits = logits.masked_fill(~mask, -math.inf)
        lse = torch.logsumexp(logits, dim=-1)
        out = torch.einsum("hqk,hkd->hqd", torch.softmax(logits, dim=-1), v[h : h + 4])
        if sink is not None:
            out = out * torch.sigmoid(lse - sink.float()[h : h + 4].view(-1, 1)).unsqueeze(-1)
        outs.append(out)
    return torch.cat(outs, 0)


def _flash_attn_with_sink(q, k, v, varlen_handler, cp_split_sizes, attn_softcap, attn_sinks):
    """The preview's FA3 + sink: q / k / v [1, S, H, D] -> [S, H, D] bf16; varlen segments attend within."""
    assert attn_softcap <= 0
    q, k, v = q[0], k[0], v[0]
    cu = varlen_handler.cu_seqlens_q.tolist()
    sink = attn_sinks.view(-1) if attn_sinks is not None and attn_sinks.numel() else None
    scale = q.shape[-1] ** -0.5
    outs = []
    for a, b in zip(cu[:-1], cu[1:]):
        o = attention_bf16_inputs(q[a:b].transpose(0, 1), k[a:b].transpose(0, 1), v[a:b].transpose(0, 1), scale,
                                  sink=sink)  # fmt: skip
        outs.append(o.transpose(0, 1))
    return torch.cat(outs, 0).bfloat16()


def _mh_moe_fwd(x, gather_ids, probs, expert_offsets, W_gate, W_up, W_down):
    """Triton multi-head MoE forward in torch: x [S, H, d]; experts sorted (CSR) over H*E global ids."""
    s, h_count, d = x.shape
    e_count = W_gate.shape[0] // h_count
    out = torch.zeros(s, h_count, d, dtype=torch.float32)
    offsets = expert_offsets.tolist()
    for g in range(len(offsets) - 1):
        a, b = offsets[g], offsets[g + 1]
        if a == b:
            continue
        h = g // e_count
        tok = gather_ids[a:b].long()
        xs = x[tok, h].float()
        gate = xs @ W_gate[g].float()
        up = xs @ W_up[g].float()
        act = gate.clamp(max=7.0) * torch.sigmoid(1.702 * gate.clamp(max=7.0)) * (up.clamp(-7.0, 7.0) + 1)
        hidden = act.to(W_down.dtype).float()
        out[:, h].index_add_(0, tok, (hidden @ W_down[g].float()) * probs[a:b].float().unsqueeze(-1))
    return out.to(x.dtype)


class WindowMask:
    """Refiner block-window mask over the refiner's token order, from `reference_magi2.RefinerWindowGeometry`."""

    geometry = None

    @classmethod
    def dense(cls) -> torch.Tensor:
        g = cls.geometry
        mask = torch.zeros(g.n_tokens, g.n_tokens, dtype=torch.bool)
        for w in range(g.n_windows):
            rows = slice(int(g.block_start[w]), int(g.block_end[w]))
            mask[rows, g.window_keys(w)] = True
        mask[g.n_video :, :] = True
        return mask


def _flex_flash_attn_with_cp(q, k, v, q_ranges, k_ranges, attn_type_map, max_seqlen_q, auto_range_merge,
                             sparse_load, cp_split_sizes):  # fmt: skip
    """q [1, S, Hq, D], k / v [1, S, Hkv, D] -> [S, Hq, D] bf16 under the window mask."""
    mask = WindowMask.dense()
    out = attention_bf16_inputs(q[0].transpose(0, 1), k[0].transpose(0, 1), v[0].transpose(0, 1),
                                q.shape[-1] ** -0.5, mask=mask)  # fmt: skip
    return out.transpose(0, 1).bfloat16()


_PREVIEW = None
_REFINER = None


def load():
    """Returns (preview module, refiner module)."""
    global _PREVIEW, _REFINER
    if _PREVIEW is None:
        root = os.environ.get("MAGI2_CODE")
        if not root or not os.path.isdir(os.path.join(root, "inference")):
            raise RuntimeError("set MAGI2_CODE to the MAGI-2-preview clone (f68a0f9)")
        compile_, saved = torch.compile, {k: sys.modules.get(k) for k in _IMPORT_ONLY}
        torch.compile = lambda *a, **k: (a[0] if a and callable(a[0]) else (lambda f: f))
        _install_stubs(root)
        try:
            _PREVIEW = _load("inference.model.magi2_preview", os.path.join(root, "inference/model/magi2_preview.py"))
            _REFINER = _load("inference.model.magi2_refiner", os.path.join(root, "inference/model/magi2_refiner.py"))
        finally:
            torch.compile = compile_
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v
        _PREVIEW.flash_attn_with_sink = _flash_attn_with_sink
        _REFINER.flex_flash_attn_with_cp = _flex_flash_attn_with_cp
    return _PREVIEW, _REFINER


_DATA_PROXY = None


def load_data_proxy() -> types.ModuleType:
    """`inference/pipeline/preview_data_proxy.py` (its `SingleData` packs a preview sequence: token order, coords,
    modality, per-token time) on top of `load()`. `unfoldNd` (only its `Magi2DataProxy.img2tokens` uses it) is stubbed
    when not installed."""
    global _DATA_PROXY
    if _DATA_PROXY is None:
        load()
        sys.modules["inference.common.magi2_config"].DataProxyConfig = SimpleNamespace
        try:
            import unfoldNd  # noqa: F401
        except ImportError:
            stub_module("unfoldNd", UnfoldNd=_Anything())
        stub_module("inference.pipeline")
        root = os.environ["MAGI2_CODE"]
        _DATA_PROXY = _load("inference.pipeline.preview_data_proxy",
                            os.path.join(root, "inference/pipeline/preview_data_proxy.py"))  # fmt: skip
    return _DATA_PROXY


def preview_config(**overrides) -> SimpleNamespace:
    """The preview's arch config (configs/magi2_preview.json), with `num_heads_q/kv` filled as the pipeline does."""
    moe = SimpleNamespace(num_experts=256, top_k=6, score_func="sigmoid", route_norm=True, route_scale=4.9,
                          moe_layers=list(range(2, 38)), expert_intermediate_size=1280,
                          shared_expert_intermediate_size=1280, modality_specific_expert_intermediate_size=1280,
                          num_heads=12, split_merge_intermediate_size=None)  # fmt: skip
    cfg = SimpleNamespace(num_layers=40, hidden_size=3072, head_dim=128, num_query_groups=24, video_in_channels=48,
                          audio_in_channels=64, text_in_channels=5120, params_dtype=torch.bfloat16,
                          intermediate_factor=4, mm_layers=[0, 1, 38, 39], layer_activation_types={},
                          activation_type="swiglu7", attn_softcap=-1.0,
                          attn_gating=SimpleNamespace(enable=True),
                          attn_sinks=SimpleNamespace(enable=True, sink_token_num=1),
                          mhc_config=SimpleNamespace(enable=True, num_stream=4, alpha_init=0.01),
                          moe_config=moe, num_heads_q=24, num_heads_kv=24)  # fmt: skip
    cfg.__dict__.update(overrides)
    return cfg


def refiner_config(**overrides) -> SimpleNamespace:
    """The refiner's arch config (configs/magi2_refiner.json); num_heads_q 32, num_heads_kv 8 (GQA)."""
    cfg = SimpleNamespace(num_layers=30, hidden_size=4096, head_dim=128, num_query_groups=8, video_in_channels=48,
                          audio_in_channels=64, text_in_channels=5120, checkpoint_qk_layernorm_rope=False,
                          params_dtype=torch.bfloat16, mm_layers=[0, 1, 28, 29], local_attn_layers=list(range(30)),
                          enable_attn_gating=True, post_norm_layers=[], activation_type="swiglu7",
                          layer_activation_types={}, num_heads_q=32, num_heads_kv=8)  # fmt: skip
    cfg.__dict__.update(overrides)
    return cfg


def randomize_(module: torch.nn.Module, gen: torch.Generator) -> None:
    """Seeded weights at trained-model scale: linears 1/sqrt(fan_in), RMSNorm weights (stored as w, used as 1 + w)
    0.1 std, mHC alpha ~ 1, biases 0.5 std, phi 1/sqrt(n*C), sinks the checkpoint's range, MoE gate 1/sqrt(d)."""
    with torch.no_grad():
        for name, p in module.named_parameters():
            leaf = name.rsplit(".", 1)[-1]
            if "sinks" in leaf:
                v = 0.4 * torch.randn(p.shape, generator=gen) + 0.2
            elif leaf.startswith("mhc_alpha"):
                v = 0.5 + torch.rand(p.shape, generator=gen)
            elif leaf.startswith("mhc_bias"):
                v = 0.5 * torch.randn(p.shape, generator=gen)
            elif leaf.startswith("mhc_phi"):
                v = torch.randn(p.shape, generator=gen)
            elif p.dim() == 1:  # RMSNorm weights and linear biases
                v = 0.1 * torch.randn(p.shape, generator=gen)
            elif leaf in ("W_gate", "W_up", "W_down"):
                v = torch.randn(p.shape, generator=gen) / math.sqrt(p.shape[1])
            else:  # [out, in] linear weights, the MoE router gate [H*E, d]
                v = torch.randn(p.shape, generator=gen) / math.sqrt(p.shape[-1])
            p.copy_(v.to(p.dtype))
        for name, b in module.named_buffers():
            if name.endswith("expert_bias"):
                b.copy_(0.02 * torch.randn(b.shape, generator=gen))
