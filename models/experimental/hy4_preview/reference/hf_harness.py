# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Golden data from the real HF transformers ``hy_v4`` model (tenstorrent/tt-metal#65893).

Loads HYV4Model from the BF16 checkpoint truncated to its first N layers, runs a prompt through
it in prefill (no cache) and records, per layer, the state of the residual streams after each
sublayer and each sublayer's input and output. The record is cached on disk; the device tests
and the pure-torch reference (decoder.py) are compared against it.

Truncating is exact for what is recorded: a layer's output depends only on the layers below it.
The stream-collapsing head and the final norm that HYV4Model applies after its last layer are not
recorded, since after a truncated stack they are not the model's.

Loading. ``from_pretrained`` with a config cut to N layers memory-maps the tensors it needs out
of the 131 shards and nothing else, so the model costs page cache rather than process memory:
1.2 GB of weights for layer 0, 20 GB for each MoE layer, 1.5 GB for the embedding (about 102 GB
for layers 0-5). It keeps the checkpoint's BF16; HF holds the iHC parameters, the sinks, the router
bias and the indexer's k_norm / weights_proj in fp32 whatever the model dtype.

Dense attention and the indexer. HYV4Indexer.forward ends with
``topk = min(index_topk, T); index_scores.topk(topk)`` and HYV4Attention.forward masks every key
that is not among the picks. For a prompt of T <= index_topk (2048) tokens each query picks all
T keys, the DSA mask is empty and the layer computes plain causal attention; that also holds for
the "shared" layers, which reuse the picks of the last "full" layer. The recorder does not take
this on trust: for every layer it counts the keys a query may causally see that its picks leave
out (``dsa_dropped``). Zero means a dense causal core reproduces the layer.

This module imports transformers only inside the functions that run the HF model, so the device
tests, whose environment has no ``hy_v4``, can still read cached goldens through it.

A second kind of golden, for decode after a prefill (record_decode_golden, ``--decode-steps``):
the cut model with its head, final norm and LM head, run over a long prompt and its own greedy
continuation, with HF's cache rows of every position and the per-layer record of the decode
positions. Its layout is in that function's docstring.

Which model (hy4_specs/hy4_backbone_decode_spec.md 5.1, 3.4). The recorder runs transformers' ``hy_v4`` class for
both checkpoints, configured from the checkpoint's text config (checkpoint.py ``checkpoint().text``; tencent/Hy4's
``layer_types`` / ``mlp_layer_types`` are only in its ``text_config``). For tencent/Hy4 it is patched to Tencent's
own Hy4 class (transformers v5.24.0 ``hy_v4_vl``) in the two places the classes differ for text: RoPE rotates
adjacent pairs in fp32 and rounds once, and the latent norms (q_a / kv_a_layernorm) use ``rms_norm_eps``. The
preview keeps what it was recorded with (adjacent pairs rotated in BF16, latent eps 1e-6), bit for bit. A golden's
meta names the model, both eps and the recorder; ``load_golden`` refuses a golden of another model or latent eps
than the process's (a file without the fields is a preview golden at 1e-6).

Golden file (``torch.save``), all tensors without the batch dim, in the dtype HF produced them:
    meta         dict: checkpoint dir, num_layers, model dtype, prompt, seq_len, layer types, versions; ``model``
                 (checkpoint.CheckpointInfo.stamp()), ``latent_eps``, ``index_key_eps``, ``recorder`` (class,
                 transformers version, the patches, the config keys the class does not take)
    input_ids    [S] int64
    positions    [S] int64
    embedding    [S, hidden]            embed_tokens output, before it is expanded to n streams
    layers       list of N dicts with the decoder.STAGES tensors plus
                   q_resid [S, q_lora]            q_a_layernorm output (also the indexer's input)
                   kv_a    [S, kv_lora + rope]    kv_a_proj_with_mqa output: (kv_pass | k_rope before RoPE)
                   k_pass  [S, kv_lora]           kv_a_layernorm output: the cached latent minus k_rope
                   router_weights, router_indices [S, top_k]   MoE layers only
                   topk_indices [S, min(index_topk, S)] int32  the DSA picks this layer attends with
                   dsa_dropped  int               causally visible keys the picks leave out
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import inspect
import os
import re
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch

from models.experimental.hy4_preview.checkpoint import (
    PREVIEW,
    PREVIEW_LATENT_EPS,
    assert_text_only,
    checkpoint,
    checkpoint_or_none,
)
from models.experimental.hy4_preview.reference.attention import ROPE_PAIRING_ENV, rope_pairing
from models.experimental.hy4_preview.reference.decoder import STAGES

# (the goldens of the default RoPE pairing, "interleaved"; the half-split ones recorded before are another directory)
GOLDEN_ROOT = Path(os.environ.get("HY4_GOLDEN_DIR", "generated/hy4_preview/golden_interleaved"))
HY4_HF_MODEL_ENV = "HY4_HF_MODEL"

# The default prompt: a little over 128 tokens through the chat template, cut to the first 128.
DEFAULT_PROMPT = (
    "A Blackhole Galaxy holds thirty-two accelerator chips wired as a four by eight mesh. Explain, "
    "step by step, how a large mixture-of-experts language model can be laid out on such a mesh: "
    "which weights are split across the rows, which across the columns, where the key-value cache "
    "lives for a very long context, and what has to travel between chips for every generated token. "
    "Then list the three numbers you would measure first, and say why each of them matters. Keep the "
    "answer short enough to read in two minutes, use plain words, and end with one open question."
)
DEFAULT_SEQ_LEN = 128
DEFAULT_NUM_LAYERS = 6

# HF module name -> checkpoint name, the inverse of transformers' conversion mapping for hy_v4.
_HF_TO_CHECKPOINT = (
    (r"\.attn_hc\.(fn|base|scale)$", r".hc_attn_layer.hc_pre.hc_\1"),
    (r"\.ffn_hc\.(fn|base|scale)$", r".hc_mlp_layer.hc_pre.hc_\1"),
    (r"\.self_attn\.sinks$", ".self_attn.learnable_sink_param"),
    (r"\.self_attn\.gate_proj\.", ".self_attn.linear_gate."),
    (r"(^|\.)hc_head\.hc_(fn|base|scale)$", r"\1hc_head.hc_head_\2"),
)


def hf_to_checkpoint_name(name: str) -> str:
    """An HF hy_v4 state-dict key as the checkpoint spells it (without any ``model.`` prefix change)."""
    for pattern, replacement in _HF_TO_CHECKPOINT:
        name = re.sub(pattern, replacement, name)
    return name


def layer_tensors(state_dict: dict, layer: int, prefix: str = "layers.") -> dict:
    """One layer's tensors out of an HF state dict, keyed the way reference.decoder.Hy4DecoderLayer.load
    and the device layer take them: by checkpoint name under ``model.layers.{L}.``."""
    head = f"{prefix}{layer}."
    return {hf_to_checkpoint_name(k)[len(head) :]: v for k, v in state_dict.items() if k.startswith(head)}


# ---------------------------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------------------------
def _first(value):
    return value[0] if isinstance(value, (tuple, list)) else value


# Rows of the batch a recorded pass runs (the prompt repeated; row 0 is recorded). 1 everywhere but in a recording
# made to see the reference's own spread: the BF16 CPU model does not reproduce itself across batch shapes
# (REFERENCE_HEALTH.md), so a golden says in its meta which shapes it was recorded with.
_RECORD = {"rows": 1}


def _unbatch(t: torch.Tensor) -> torch.Tensor:
    assert t.shape[0] == _RECORD["rows"], f"the recorder expects a batch of {_RECORD['rows']}, got {t.shape[0]}"
    return t[0].detach().clone()


@contextmanager
def record_layer(layer, first_row: int = 0):
    """Record one HYV4DecoderLayer's intermediates with forward hooks while it runs.

    Yields the dict being filled; it is complete once the layer's forward has returned. Every
    entry is what an HF module received or returned, never something recomputed here.
    ``first_row`` keeps only the positions from that one on (a decode golden wants the last few
    rows of a long sequence: all 78 layers of a 5K-token pass would hold some 150 GB otherwise);
    ``dsa_dropped`` is then not computed.
    """
    rec, handles = {}, []

    def keep(t):
        t = _unbatch(t)
        return t[first_row:].clone() if first_row else t

    def output(module, key, pick=_first):
        handles.append(module.register_forward_hook(lambda m, args, out: rec.__setitem__(key, keep(pick(out)))))

    def first_input(module, key):
        handles.append(module.register_forward_pre_hook(lambda m, args: rec.__setitem__(key, keep(args[0]))))

    attn = layer.self_attn
    # HYV4HyperConnection returns (post, collapsed stream) and is called with the streams.
    first_input(layer.attn_hc, "streams_in")
    output(layer.attn_hc, "attn_post", lambda out: out[0])
    output(layer.attn_hc, "attn_hc", lambda out: out[1])
    output(layer.input_layernorm, "attn_in")
    output(attn, "attn_out")
    output(attn, "topk_indices", lambda out: out[2])
    first_input(layer.ffn_hc, "streams_mid")
    output(layer.ffn_hc, "mlp_post", lambda out: out[0])
    output(layer.ffn_hc, "mlp_hc", lambda out: out[1])
    output(layer.post_attention_layernorm, "mlp_in")
    output(layer.mlp, "mlp_out")
    output(layer, "streams_out")
    output(attn.q_a_layernorm, "q_resid")
    output(attn.kv_a_proj_with_mqa, "kv_a")
    output(attn.kv_a_layernorm, "k_pass")
    if hasattr(layer.mlp, "gate"):  # HYV4TopkRouter returns (logits, weights, indices), tokens flattened
        handles.append(
            layer.mlp.gate.register_forward_hook(
                lambda m, args, out: rec.update(  # (tokens flattened batch-major: row 0 is the first S of them)
                    router_weights=out[1][: out[1].shape[0] // _RECORD["rows"]][first_row:].detach().clone(),
                    router_indices=out[2][: out[2].shape[0] // _RECORD["rows"]][first_row:].detach().clone(),
                )
            )
        )
    try:
        yield rec
    finally:
        for handle in handles:
            handle.remove()
        if "topk_indices" in rec and not first_row:
            rec["dsa_dropped"] = dsa_dropped(rec["topk_indices"])


def dsa_dropped(topk_indices: torch.Tensor) -> int:
    """How many (query, key) pairs with key <= query the DSA picks leave out. topk_indices: [S, k]
    for S queries over S keys. Zero means the layer's attention was dense causal attention."""
    S = topk_indices.shape[0]
    picked = torch.zeros(S, S, dtype=torch.bool).scatter(-1, topk_indices.long(), True)
    visible = torch.ones(S, S, dtype=torch.bool).tril()
    return int((visible & ~picked).sum())


def record_model(model, input_ids=None, inputs_embeds=None) -> dict:
    """Run an HF HYV4Model on one prompt in prefill and record every layer.

    Give ``input_ids`` [S], or ``inputs_embeds`` [S, hidden] to skip the embedding. Returns
    {"input_ids", "positions", "embedding", "layers"} as the golden file holds them.
    """
    assert (input_ids is None) != (inputs_embeds is None), "give input_ids or inputs_embeds, not both"
    captured = {}
    hook = model.embed_tokens.register_forward_hook(lambda m, args, out: captured.__setitem__("e", _unbatch(out)))
    try:
        with torch.no_grad(), ExitStack() as stack:
            layers = model.layers[: model.config.num_hidden_layers]
            records = [stack.enter_context(record_layer(layer)) for layer in layers]
            if input_ids is not None:
                model(input_ids=input_ids[None], use_cache=False)
            else:
                model(inputs_embeds=inputs_embeds[None], use_cache=False)
    finally:
        hook.remove()
    seq_len = (input_ids if input_ids is not None else inputs_embeds).shape[0]
    for index, rec in enumerate(records):
        missing = [key for key in STAGES if key not in rec]
        assert not missing, f"layer {index}: the hooks did not record {missing}"
    return {
        "input_ids": input_ids,
        "positions": torch.arange(seq_len),
        "embedding": captured.get("e", inputs_embeds),
        "layers": records,
    }


# ---------------------------------------------------------------------------------------------
# The real model
# ---------------------------------------------------------------------------------------------
def model_dir(path=None) -> Path:
    path = path or os.environ.get(HY4_HF_MODEL_ENV)
    assert path, f"give the checkpoint dir or set {HY4_HF_MODEL_ENV}"
    return Path(path)


def model_checkpoint(path=None):
    """The checkpoint.CheckpointInfo of the recorder's directory (``path``, default $HY4_HF_MODEL), validated."""
    return checkpoint(model_dir(path))


# rope_parameters keys HF's hy_v4 class reads (rope_type "default"). tencent/Hy4's mrope_section / mrope_interleaved
# are dropped: for text the three M-RoPE position rows are equal and the rotation is the plain one (spec 2 row 8).
_HF_ROPE_KEYS = ("rope_theta", "rope_type")
_REPORTED_DROPS = set()


def _hf_layer_types(values: list) -> list:
    """A per-layer list as HF's config stores it (newer transformers rename legacy attention layer types, e.g.
    deepseek_sparse_attention -> indexed_attention)."""
    try:
        from transformers.configuration_utils import remap_legacy_layer_types
    except ImportError:
        return list(values)
    return list(remap_legacy_layer_types(list(values)))


def hf_config(ck):
    """(HF's HYV4Config of checkpoint ``ck`` at full depth, the keys of ``ck.text`` it was built without).

    Built from the checkpoint's text config, never from a VL file's top level: tencent/Hy4's ``layer_types`` and
    ``mlp_layer_types`` exist only in its ``text_config``. Keys the class does not take (no field of it: the VL,
    drafter and MTP keys, the flags it hard-codes, the M-RoPE fields) are dropped, reported once per directory, and
    recorded in a golden's meta. HF reads only its fields, so for the preview this is the config from_pretrained
    built. The per-layer lists of the result must equal the text config's (spec Q3): a list HF re-derived from
    other keys would be another model."""
    from transformers.models.hy_v4.configuration_hy_v4 import HYV4Config

    try:
        known = {f.name for f in dataclasses.fields(HYV4Config)}
    except TypeError:  # a transformers whose config classes are not dataclasses
        known = set(inspect.signature(HYV4Config.__init__).parameters) - {"self", "kwargs"}
    text = copy.deepcopy(ck.text)
    values = {key: value for key, value in text.items() if key in known}
    dropped = sorted(key for key in text if key not in known)
    rope = values.get("rope_parameters")
    if isinstance(rope, dict):
        dropped += [f"rope_parameters.{key}" for key in sorted(rope) if key not in _HF_ROPE_KEYS]
        values["rope_parameters"] = {key: value for key, value in rope.items() if key in _HF_ROPE_KEYS}
    config = HYV4Config.from_dict(values)
    for key in ("layer_types", "mlp_layer_types", "indexer_types"):
        have, want = list(getattr(config, key)), _hf_layer_types(text[key])
        assert have == want, f"{ck.name}: HF's config holds {key} {have}, the checkpoint's text config {want}"
    if ck.root not in _REPORTED_DROPS:
        _REPORTED_DROPS.add(ck.root)
        print(f"hf_harness: {ck.name}: config keys HF's hy_v4 class does not take, dropped: {dropped}", flush=True)
    return config, dropped


def truncated_config(path=None, num_layers: int = DEFAULT_NUM_LAYERS):
    """The checkpoint's HYV4Config (hf_config) cut to its first ``num_layers`` layers, eager attention."""
    config, _ = hf_config(model_checkpoint(path))
    assert 1 <= num_layers <= config.num_hidden_layers, num_layers
    config.num_hidden_layers = num_layers
    for per_layer in ("mlp_layer_types", "indexer_types", "layer_types"):
        setattr(config, per_layer, list(getattr(config, per_layer))[:num_layers])
    return config


def _apply_rotary_pos_emb_interleaved(q, k, cos, sin, unsqueeze_dim=1):
    """transformers' hy_v4 apply_rotary_pos_emb with the pairs (2i, 2i + 1) (vLLM's hy_v4, is_neox_style=False) in
    place of HF's (i, i + d/2), at the same frequencies. HF hands cos / sin as cat(freqs, freqs) [B, S, d]: the first
    half holds the d/2 frequencies.

    The preview's rotation: products and sums in the model dtype (BF16). Its goldens were recorded with it, so it
    may not change (tests/test_hf_harness_host.py holds it bit-equal to a frozen copy)."""
    half = cos.shape[-1] // 2
    cos = cos[..., :half].unsqueeze(unsqueeze_dim)
    sin = sin[..., :half].unsqueeze(unsqueeze_dim)

    def rot(x):
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).flatten(-2)

    return rot(q), rot(k)


def _apply_rotary_pos_emb_interleaved_fp32(q, k, cos, sin, unsqueeze_dim=1):
    """tencent/Hy4's rotation, as both of Tencent's implementations do it: adjacent pairs; x and the cos / sin HF
    hands (in the model dtype) taken to fp32, ``x1 cos - x2 sin`` and ``x2 cos + x1 sin`` computed in fp32 and
    rounded once to x's dtype (transformers v5.24.0 hy_v4_vl apply_rotary_pos_emb; vLLM hy_v4 common/mrope.py
    _rope_into). Bit-equal to the v5.24.0 function (tests/test_hf_harness_host.py)."""
    half = cos.shape[-1] // 2
    cos = cos[..., :half].unsqueeze(unsqueeze_dim).float()
    sin = sin[..., :half].unsqueeze(unsqueeze_dim).float()

    def rot(x):
        x1, x2 = x[..., 0::2].float(), x[..., 1::2].float()
        return torch.stack((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).flatten(-2).to(x.dtype)

    return rot(q), rot(k)


# The process-wide state of the patch: the module's own function per module name ("original", name), the pairing and
# precision in force, and "calls", the number of calls of a replacement (the check that it is used at all).
_HF_ROTARY = {}
_ROPE_SITE = "apply_rotary_pos_emb"
_ROPE_CALLERS = ("HYV4Attention", "HYV4Indexer")


def _check_rope_site(module) -> None:
    """The patch replaces a module-level function by name: it does something only if the module has that function
    and its attention and indexer look it up by that name when they run (transformers main renamed it and changed
    the output layout; a patch of a name nobody calls would leave HF's half-split rotation in force, silently)."""
    name = getattr(module, "__name__", repr(module))
    if not callable(getattr(module, _ROPE_SITE, None)):
        raise AssertionError(
            f"{name} has no {_ROPE_SITE}: the RoPE pairing patch would do nothing (another transformers version?)"
        )
    for cls_name in _ROPE_CALLERS:
        cls = getattr(module, cls_name, None)
        forward = inspect.unwrap(getattr(cls, "forward", None)) if cls is not None else None
        code = getattr(forward, "__code__", None)
        if code is None or _ROPE_SITE not in code.co_names:
            raise AssertionError(
                f"{name}.{cls_name}.forward does not call {_ROPE_SITE} by name: the RoPE pairing patch would not "
                f"reach it (another transformers version?)"
            )


def _counted(fn):
    def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
        _HF_ROTARY["calls"] = _HF_ROTARY.get("calls", 0) + 1
        return fn(q, k, cos, sin, unsqueeze_dim)

    apply_rotary_pos_emb.rotation = fn
    return apply_rotary_pos_emb


def set_hf_rope_pairing(pairing: str | None = None, fp32: bool = False, module=None) -> str:
    """Make transformers' hy_v4 IN THIS PROCESS rotate in ``pairing`` (default: the process's, HY4_ROPE_PAIRING;
    reference/attention.py rope_pairing). Nothing on disk is edited: the module's apply_rotary_pos_emb, which both
    HYV4Attention and HYV4Indexer call, is replaced ("interleaved") or put back ("half_split": HF as it is). The
    model's weights are the same either way. ``fp32``: the interleaved rotation in fp32, rounded once (tencent/Hy4);
    else in the model dtype (the preview's goldens). ``module``: the modeling module (default transformers' hy_v4).
    Asserts first that the module has the function and that its callers call it by name (_check_rope_site).
    Returns the pairing now in force for every hy_v4 model of the process."""
    if module is None:
        from transformers.models.hy_v4 import modeling_hy_v4 as module
    _check_rope_site(module)
    pairing = rope_pairing(pairing)
    original = _HF_ROTARY.setdefault(("original", module.__name__), getattr(module, _ROPE_SITE))
    if pairing == "half_split":
        assert not fp32, "the fp32 rotation is only the interleaved one"
        setattr(module, _ROPE_SITE, original)
    else:
        rotation = _apply_rotary_pos_emb_interleaved_fp32 if fp32 else _apply_rotary_pos_emb_interleaved
        setattr(module, _ROPE_SITE, _counted(rotation))
    _HF_ROTARY.update(pairing=pairing, fp32=bool(fp32))
    return pairing


@contextmanager
def hf_rope_patched(module=None, pairing: str | None = None, fp32: bool = False):
    """HF's hy_v4 rotating in ``pairing`` (default the process's, HY4_ROPE_PAIRING) while the block runs, the
    module's own function put back afterwards. For tests that build HF models directly (not through
    load_truncated_model, which patches for its checkpoint): without it, under "interleaved", HF's half-split rotation
    is compared with the reference's adjacent pairs. Yields the pairing in force."""
    if module is None:
        from transformers.models.hy_v4 import modeling_hy_v4 as module
    before = getattr(module, _ROPE_SITE, None)
    pairing = set_hf_rope_pairing(pairing, fp32, module)  # raises before changing anything on a bad module
    try:
        yield pairing
    finally:
        setattr(module, _ROPE_SITE, before)


def _rotation(fn):
    """The rotation a module-level RoPE function performs: the replacement's own function, or ``fn`` itself (HF's)."""
    return getattr(fn, "rotation", fn)


def _watch_rope(model, module) -> None:
    """At every forward of ``model``: the rotation it was loaded with is still the module's (the patch is
    process-wide: a model loaded later with another pairing or precision would change this one's; a later load with
    the same rotation installs a new wrapper of the same function and is accepted), and, when a replacement is in
    force, it was called at least once per layer (every attention rotates its query and key)."""
    installed = _rotation(getattr(module, _ROPE_SITE))
    replaced = hasattr(getattr(module, _ROPE_SITE), "rotation")
    seen = {}

    def before(m, args):
        now = _rotation(getattr(module, _ROPE_SITE))
        if now is not installed:
            raise AssertionError(
                f"the hy_v4 RoPE function changed since this model was loaded (pairing {m.rope_pairing}, rotation "
                f"{getattr(installed, '__name__', installed)}; now {getattr(now, '__name__', now)}): a "
                f"set_hf_rope_pairing with another pairing or precision in this process"
            )
        seen["calls"] = _HF_ROTARY.get("calls", 0)

    def after(m, args, out):
        if replaced:
            calls = _HF_ROTARY.get("calls", 0) - seen["calls"]
            if calls < len(m.layers):
                raise AssertionError(
                    f"the RoPE patch ({m.rope_pairing}) was called {calls} times in a forward of {len(m.layers)} "
                    f"layers: HF did not rotate through it"
                )

    model.register_forward_pre_hook(before)
    model.register_forward_hook(after)


def golden_pairing(golden: dict) -> str:
    """The RoPE pairing a golden was recorded with (files from before the field existed: HF as it is)."""
    return golden["meta"].get("rope_pairing", "half_split")


def _check_pairing(golden: dict, file) -> dict:
    """A golden recorded under the other pairing is refused: its rows, streams and tokens belong to another model."""
    have, want = golden_pairing(golden), rope_pairing()
    assert have == want, (
        f"{file} was recorded with RoPE pairing {have!r}; this process runs {want!r} "
        f"(HY4_ROPE_PAIRING and HY4_GOLDEN_DIR must change together)"
    )
    return golden


def golden_model(golden: dict) -> tuple:
    """(checkpoint name, latent eps) a golden was recorded with. A file without the fields (every golden before
    2026-12-09) is the preview's at 1e-6."""
    meta = golden["meta"]
    name = (meta.get("model") or {}).get("name", PREVIEW)
    return name, float(meta.get("latent_eps", PREVIEW_LATENT_EPS))


def process_model(ck=None) -> tuple:
    """(checkpoint name, latent eps) of ``ck``, default the process's (checkpoint_or_none). A process without
    HY4_HF_MODEL (host tests on stand-ins) counts as a preview process at 1e-6."""
    ck = ck if ck is not None else checkpoint_or_none()
    return (PREVIEW, PREVIEW_LATENT_EPS) if ck is None else (ck.name, float(ck.latent_eps))


def _check_model(golden: dict, file, ck=None) -> dict:
    """A golden of another checkpoint or another latent eps is refused: the goldens of tencent/Hy4 carry the same
    file names as the preview's (the name holds depth, length, dtype and the prompt's hash, not the model)."""
    have, want = golden_model(golden), process_model(ck)
    if have != want:
        raise AssertionError(
            f"{file} was recorded on {have[0]} at latent eps {have[1]:g}; this process runs {want[0]} at "
            f"{want[1]:g} (HY4_HF_MODEL and HY4_GOLDEN_DIR must change together)"
        )
    return golden


def load_golden(path, ck=None) -> dict:
    """A recorded golden by its path, refused when it was recorded under the other RoPE pairing, or on another
    checkpoint or latent eps than ``ck`` (default the process's: checkpoint_or_none, none = the preview at 1e-6).
    Every reader of a golden file goes through here: a golden of another model compared anyway reads as a model
    regression."""
    golden = torch.load(path, weights_only=False)
    return _check_model(_check_pairing(golden, path), path, ck)


_EPS_ATTR = "variance_epsilon"


def _check_eps_site(norm) -> None:
    """The eps patch sets an attribute by name: it does something only if the norm has that attribute and its forward
    reads it by that name (a norm class keeping its eps under another name would get a new, unread attribute and
    run at its own eps, silently). The same kind of guard as _check_rope_site."""
    forward = getattr(type(norm), "forward", None)
    code = getattr(inspect.unwrap(forward), "__code__", None) if forward is not None else None
    if not hasattr(norm, _EPS_ATTR) or code is None or _EPS_ATTR not in code.co_names:
        raise AssertionError(
            f"{type(norm).__module__}.{type(norm).__name__} does not keep its eps in {_EPS_ATTR} (or its forward "
            f"does not read it): the latent eps patch would do nothing (another transformers version?)"
        )


def _set_eps(model, ck) -> None:
    """The checkpoint's eps on the HF model. The latent norms (q_a_layernorm, kv_a_layernorm) are built with HF's
    RMSNorm default 1e-6 whatever the config says; tencent/Hy4 uses rms_norm_eps (1e-5) there (v5.24.0 hy_v4_vl, vLLM)
    and the preview 1e-6 (``ck.latent_eps``; for the preview this leaves the value as it was). The other eps come
    from the config; each is asserted equal to the checkpoint's."""
    for index, layer in enumerate(model.layers):
        attn = layer.self_attn
        for norm in (attn.q_a_layernorm, attn.kv_a_layernorm):
            _check_eps_site(norm)
            norm.variance_epsilon = float(ck.latent_eps)
        for norm in (layer.input_layernorm, layer.post_attention_layernorm):
            assert norm.variance_epsilon == ck.norm_eps, (index, norm.variance_epsilon, ck.norm_eps)
        if attn.indexer is not None:
            assert attn.indexer.k_norm.eps == ck.index_key_eps, (index, attn.indexer.k_norm.eps, ck.index_key_eps)
        for hc in (layer.attn_hc, layer.ffn_hc):
            assert hc.hc_eps == ck.hc_eps, (index, hc.hc_eps, ck.hc_eps)
    assert model.norm.variance_epsilon == ck.norm_eps, (model.norm.variance_epsilon, ck.norm_eps)
    assert model.hc_head.eps == ck.hc_eps, (model.hc_head.eps, ck.hc_eps)


def run_checkpoint(ck, latent_eps=None):
    """``ck`` as a recording runs it: with ``latent_eps`` in place of its own latent eps when one is given (spec 5.3
    gate 4's recording of tencent/Hy4 at 1e-6, a measurement kept apart from the goldens: load_golden refuses it in
    a process of the checkpoint's own eps)."""
    if latent_eps is None or float(latent_eps) == ck.latent_eps:
        return ck
    return dataclasses.replace(ck, latent_eps=float(latent_eps))


# Marks the file name of a recording at another latent eps than its checkpoint's (run_checkpoint).
EPS_OVERRIDE_TAG = "_latent_eps"


def measurement_target(target: Path, ck, own) -> Path:
    """Where a recording of ``ck`` (run_checkpoint of ``own``) is saved, given its ordinary path ``target``.

    The checkpoint's own eps: ``target``. Another eps (a measurement): the eps is added to the file name, and the
    directory must be neither HY4_GOLDEN_DIR nor one that holds an ordinary golden. The finders pick the NEWEST file
    of a depth and length in a directory, and the name of a measurement otherwise equals the golden's: one in a
    golden directory would replace the golden (--recompute) or become the file the tests read (refused there by
    load_golden, which disables the directory)."""
    if ck is own:
        return target
    out = target.with_name(f"{target.stem}{EPS_OVERRIDE_TAG}{ck.latent_eps:g}{target.suffix}")
    directory = out.parent.resolve()
    if directory == Path(GOLDEN_ROOT).resolve():
        raise AssertionError(
            f"a recording at latent eps {ck.latent_eps:g} (not {own.name}'s {own.latent_eps:g}) may not go into the "
            f"golden directory {directory} (HY4_GOLDEN_DIR): give another --root"
        )
    plain = sorted(p.name for p in directory.glob("hy4_*.pt") if EPS_OVERRIDE_TAG not in p.name)
    if plain:
        raise AssertionError(
            f"{directory} holds goldens at the checkpoint's own eps ({plain[0]}, ..): a recording at latent eps "
            f"{ck.latent_eps:g} goes into a directory of its own (give another --root)"
        )
    return out


def load_truncated_model(
    path=None,
    num_layers: int = DEFAULT_NUM_LAYERS,
    dtype=torch.bfloat16,
    pairing: str | None = None,
    latent_eps: float | None = None,
):
    """HYV4Model with the checkpoint's weights for layers 0 .. num_layers-1 (and the embedding), rotating in
    ``pairing`` (set_hf_rope_pairing; ``model.rope_pairing`` says which), configured and patched for its
    checkpoint (module text): ``model.checkpoint_info`` is the checkpoint as run (``latent_eps``: another latent eps
    than the checkpoint's, a measurement only), ``model.recorder`` the golden meta's ``recorder`` field.

    The tensors are memory-mapped, so this returns at once; the pages are read when a layer runs.
    The checkpoint's keys for the layers above are reported as unexpected and ignored.
    """
    import transformers
    from transformers.models.hy_v4 import modeling_hy_v4 as M

    own = model_checkpoint(path)
    ck = run_checkpoint(own, latent_eps)
    if ck is not own:
        print(
            f"hf_harness: {ck.name} at latent eps {ck.latent_eps:g}, NOT the checkpoint's {own.latent_eps:g}",
            flush=True,
        )
    hy4 = ck.family == "hy4"
    pairing = rope_pairing(pairing)
    assert not (hy4 and pairing != "interleaved"), f"{ck.name} rotates adjacent pairs: pairing {pairing!r} refused"
    config = truncated_config(path, num_layers)
    _, dropped = hf_config(ck)
    model = M.HYV4Model.from_pretrained(str(model_dir(path)), config=config, dtype=dtype).eval()
    assert model.config._attn_implementation == "eager", model.config._attn_implementation
    assert len(model.layers) == num_layers
    _set_eps(model, ck)
    model.rope_pairing = set_hf_rope_pairing(pairing, fp32=hy4, module=M)
    _watch_rope(model, M)
    model.checkpoint_info = ck
    rotation = {"half_split": None, "interleaved": "fp32, rounded once" if hy4 else "model dtype"}[pairing]
    version = transformers.__version__
    summary = (
        f"transformers {version} hy_v4, patched to v5.24.0 hy_v4_vl in the pairing (fp32) and the latent eps"
        if hy4
        else f"transformers {version} hy_v4"
        + (", RoPE patched to adjacent pairs (model-dtype rotation)" if pairing == "interleaved" else "")
    )
    if ck is not own:
        summary += f"; latent eps overridden to {ck.latent_eps:g} (the checkpoint's is {own.latent_eps:g})"
    model.recorder = {
        "class": f"{M.HYV4Model.__module__}.{M.HYV4Model.__name__}",
        "transformers": version,
        "summary": summary,
        "patches": {"rope": {"pairing": pairing, "rotation": rotation}, "latent_eps": float(ck.latent_eps)},
        "config_dropped": dropped,
    }
    return model


# Hy4 (hy_v4_vl) checkpoint names -> HYV4VLTextModel names; transformers 5.24.0's conversion mapping for hy_v4
# (the layer renames are the ones the official cross-check loaded strictly; the experts are stored fused already).
# Read by reference/hy4/vision_golden.py (the official layer 0 of the image goldens).
_HY4_TO_MODULE = (
    (r"^model\.layers\.(\d+)\.hc_attn_layer\.hc_pre\.hc_(fn|base|scale)$", r"layers.\1.attn_hc.\2"),
    (r"^model\.layers\.(\d+)\.hc_mlp_layer\.hc_pre\.hc_(fn|base|scale)$", r"layers.\1.ffn_hc.\2"),
    (r"^model\.layers\.(\d+)\.self_attn\.learnable_sink_param$", r"layers.\1.self_attn.sinks"),
    (r"^model\.layers\.(\d+)\.self_attn\.linear_gate\.", r"layers.\1.self_attn.gate_proj."),
    (r"^model\.hc_head\.hc_head_(fn|base|scale)$", r"hc_head.hc_\1"),
    (r"^model\.", ""),
)
_MMAPS = []  # the shard mappings the mapped weights point into (kept for the life of the process)


def hy4_module_name(name: str) -> str:
    for pattern, replacement in _HY4_TO_MODULE:
        new = re.sub(pattern, replacement, name)
        if new != name:
            return new
    return name


def model_meta(model) -> dict:
    """The meta fields that name the model a golden was recorded on (spec 3.4)."""
    ck = model.checkpoint_info
    return {
        "model": ck.stamp(),
        "latent_eps": float(ck.latent_eps),
        "index_key_eps": float(ck.index_key_eps),
        "recorder": copy.deepcopy(model.recorder),
    }


def _mapped_tensors(root: Path, names) -> dict:
    """Checkpoint tensors by name as zero-copy views of a private memory map of their shard: page cache, not process
    memory, as ``from_pretrained`` gives the preview's model (Hy4's 1.55 TB of BF16 cannot be held in RAM)."""
    import json
    import mmap
    import struct
    import warnings

    weight_map = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    dtypes = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16, "I64": torch.int64}
    by_shard = {}
    for name in names:
        by_shard.setdefault(weight_map[name], []).append(name)
    out = {}
    for shard, shard_names in by_shard.items():
        with open(root / shard, "rb") as f:
            (header_len,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(header_len))
            mapped = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)
        _MMAPS.append(mapped)
        base = 8 + header_len
        for name in shard_names:
            entry = header[name]
            dtype = dtypes[entry["dtype"]]
            start, end = entry["data_offsets"]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                t = torch.frombuffer(mapped, dtype=dtype, count=(end - start) // dtype.itemsize, offset=base + start)
            out[name] = t.view(entry["shape"])
    return out


def official_text_config(path=None, num_layers: int = DEFAULT_NUM_LAYERS):
    """Hy4's (hy_v4_vl) HYV4VLTextConfig, the official class's, cut to its first ``num_layers`` layers, eager
    attention: what ``load_official_hy4_text_model`` builds (``truncated_config`` is the hy_v4 class's, module text)."""
    from transformers.models.hy_v4_vl.configuration_hy_v4_vl import HYV4VLConfig

    config = HYV4VLConfig.from_pretrained(str(model_dir(path))).text_config
    config._attn_implementation = "eager"
    assert 1 <= num_layers <= config.num_hidden_layers, num_layers
    config.num_hidden_layers = num_layers
    for per_layer in ("mlp_layer_types", "indexer_types", "layer_types"):
        setattr(config, per_layer, list(getattr(config, per_layer))[:num_layers])
    return config


def load_official_hy4_text_model(path, num_layers: int, dtype=torch.bfloat16, pairing: str | None = None):
    """Hy4's text backbone, the official transformers ``HYV4VLTextModel``, cut to ``num_layers`` layers, with the
    checkpoint's tensors memory-mapped where the module keeps the checkpoint's dtype (fp32 parameters, which HF keeps
    in fp32 whatever the model dtype, are copied). Loaded strictly: every parameter and buffer of the model is
    assigned, and no tensor of the kept layers is left over. hy_v4_vl ropes interleaved natively (its
    apply_rotary_pos_emb), so nothing is patched and only ``interleaved`` is accepted. Not ``load_truncated_model``
    (transformers' hy_v4 class patched for Hy4, the text goldens' recorder): this one takes 3-axis M-RoPE
    ``position_ids``, which the image goldens need (reference/hy4/vision_golden.py)."""
    import json

    from transformers.models.hy_v4_vl.modeling_hy_v4_vl import HYV4VLRotaryEmbedding, HYV4VLTextModel

    pairing = rope_pairing(pairing)
    assert pairing == "interleaved", f"hy_v4_vl ropes interleaved; {pairing!r} asked for"
    root = model_dir(path)
    config = official_text_config(path, num_layers)
    weight_map = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    keep = re.compile(r"^model\.(embed_tokens\.|norm\.|hc_head\.|layers\.(\d+)\.)")
    names = [n for n in weight_map if (m := keep.match(n)) and (m.group(2) is None or int(m.group(2)) < num_layers)]
    default = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with torch.device("meta"):
            model = HYV4VLTextModel(config)
    finally:
        torch.set_default_dtype(default)
    wanted = {**dict(model.named_parameters()), **dict(model.named_buffers())}
    mapped = _mapped_tensors(root, names)
    state = {}
    for name, tensor in mapped.items():
        module_name = hy4_module_name(name)
        assert module_name in wanted, f"{name} -> {module_name}: not a tensor of HYV4VLTextModel"
        want = wanted[module_name]
        assert tuple(tensor.shape) == tuple(want.shape), (name, tuple(tensor.shape), tuple(want.shape))
        state[module_name] = tensor if tensor.dtype == want.dtype else tensor.to(want.dtype)
    # the rotary inverse frequencies are a non-persistent buffer computed at construction: build that module for real
    rotary = HYV4VLRotaryEmbedding(config=config)
    missing = [n for n in wanted if n not in state and not n.startswith("rotary_emb.")]
    assert not missing, f"checkpoint tensors missing for {missing[:8]} ({len(missing)})"
    model.load_state_dict(state, strict=False, assign=True)
    model.rotary_emb = rotary
    meta_left = [n for n, t in {**dict(model.named_parameters()), **dict(model.named_buffers())}.items() if t.is_meta]
    assert not meta_left, meta_left
    model.eval()
    assert model.config._attn_implementation == "eager", model.config._attn_implementation
    assert len(model.layers) == num_layers
    model.rope_pairing = pairing
    return model


def checkpoint_tensors(names, path=None, dtype=torch.float32) -> list:
    """Read tensors by checkpoint name from the shards, cast to ``dtype`` (None keeps the stored one)."""
    import json

    import safetensors

    root = model_dir(path)
    weight_map = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    out = []
    for name in names:
        with safetensors.safe_open(str(root / weight_map[name]), framework="pt") as f:
            tensor = f.get_tensor(name)
        out.append(tensor if dtype is None else tensor.to(dtype))
    return out


def tokenize(prompt: str, path=None, seq_len: int | None = None) -> torch.Tensor:
    """The prompt as one user turn through the checkpoint's chat template -> token ids [S], cut to
    ``seq_len`` tokens when given (and required to be at least that long)."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir(path)))
    encoded = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=True
    )
    ids = torch.tensor(encoded if isinstance(encoded, list) else encoded["input_ids"], dtype=torch.long).flatten()
    if seq_len is not None:
        assert ids.numel() >= seq_len, f"the prompt is {ids.numel()} tokens, shorter than seq_len = {seq_len}"
        ids = ids[:seq_len]
    return ids


def golden_path(num_layers: int, input_ids: torch.Tensor, dtype=torch.bfloat16, root=None) -> Path:
    """Where the golden for these tokens lives: the name carries the depth, length, dtype and a hash of the ids."""
    digest = hashlib.sha256(input_ids.to(torch.int64).numpy().tobytes()).hexdigest()[:12]
    name = f"hy4_prefill_L{num_layers}_S{input_ids.numel()}_{str(dtype).removeprefix('torch.')}_{digest}.pt"
    return Path(root or GOLDEN_ROOT) / name


def record_golden(
    prompt: str = DEFAULT_PROMPT,
    num_layers: int = DEFAULT_NUM_LAYERS,
    seq_len: int | None = DEFAULT_SEQ_LEN,
    path=None,
    dtype=torch.bfloat16,
    root=None,
    recompute: bool = False,
    latent_eps: float | None = None,
) -> dict:
    """The golden record for ``prompt`` through layers 0 .. num_layers-1, from disk if it is there,
    otherwise computed with the HF model and saved. Needs transformers with ``hy_v4``. ``latent_eps``: another
    latent eps than the checkpoint's (run_checkpoint; give another ``root``)."""
    import transformers

    own = model_checkpoint(path)
    ck = run_checkpoint(own, latent_eps)
    input_ids = tokenize(prompt, path, seq_len)
    assert_text_only(input_ids, ck)
    target = measurement_target(golden_path(num_layers, input_ids, dtype, root), ck, own)
    if target.is_file() and not recompute:
        golden = load_golden(target, ck)
        golden["meta"]["file"] = str(target)  # (in memory only, as the finders do)
        return golden

    model = load_truncated_model(path, num_layers, dtype, latent_eps=latent_eps)
    golden = record_model(model, input_ids=input_ids)
    golden["meta"] = {
        **model_meta(model),
        "checkpoint": str(model_dir(path)),
        "num_layers": num_layers,
        "dtype": str(dtype),
        "prompt": prompt,
        "seq_len": int(input_ids.numel()),
        "rope_pairing": model.rope_pairing,
        "mlp_layer_types": list(model.config.mlp_layer_types),
        "indexer_types": list(model.config.indexer_types),
        "index_topk": int(model.config.index_topk),
        "transformers": transformers.__version__,
        "torch": torch.__version__,
    }
    del model
    target.parent.mkdir(parents=True, exist_ok=True)
    scratch = target.with_suffix(".tmp")
    torch.save(golden, scratch)
    scratch.replace(target)
    golden["meta"]["file"] = str(target)  # (after the save: the file does not hold its own path)
    return golden


def find_golden(num_layers: int = DEFAULT_NUM_LAYERS, seq_len: int = DEFAULT_SEQ_LEN, dtype=torch.bfloat16, root=None):
    """The newest cached golden of this depth, length and dtype, or None. Needs torch only: this is
    how a device test, which cannot run the HF model, gets its ground truth."""
    pattern = f"hy4_prefill_L{num_layers}_S{seq_len}_{str(dtype).removeprefix('torch.')}_*.pt"
    found = sorted(Path(root or GOLDEN_ROOT).glob(pattern), key=lambda p: p.stat().st_mtime)
    if not found:
        return None
    golden = load_golden(found[-1])
    golden["meta"]["file"] = str(found[-1])
    return golden


# ---------------------------------------------------------------------------------------------
# Prefill followed by decode: the golden of a prompt and its greedy continuation
# ---------------------------------------------------------------------------------------------
DECODE_STAGES = STAGES + ("q_resid", "topk_indices")


def decode_golden_path(
    num_layers: int, prompt_len: int, steps: int, input_ids, dtype=torch.bfloat16, root=None
) -> Path:
    digest = hashlib.sha256(input_ids[:prompt_len].to(torch.int64).numpy().tobytes()).hexdigest()[:12]
    name = f"hy4_decode_L{num_layers}_P{prompt_len}_T{steps}_{str(dtype).removeprefix('torch.')}_{digest}.pt"
    return Path(root or GOLDEN_ROOT) / name


def find_decode_golden(num_layers: int, prompt_len: int, steps: int | None = None, dtype=torch.bfloat16, root=None):
    """The newest cached decode golden of this depth and prompt length (and step count when given),
    or None. Needs torch only."""
    steps = "*" if steps is None else steps
    pattern = f"hy4_decode_L{num_layers}_P{prompt_len}_T{steps}_{str(dtype).removeprefix('torch.')}_*.pt"
    found = sorted(Path(root or GOLDEN_ROOT).glob(pattern), key=lambda p: p.stat().st_mtime)
    if not found:
        return None
    golden = load_golden(found[-1])
    golden["meta"]["file"] = str(found[-1])
    return golden


def record_decode_golden(
    prompt_ids: torch.Tensor,
    steps: int,
    num_layers: int = DEFAULT_NUM_LAYERS,
    path=None,
    dtype=torch.bfloat16,
    root=None,
    recompute: bool = False,
    batch_rows: int = 1,
    latent_eps: float | None = None,
) -> dict:
    """What HF computes for a prompt of N tokens and ``steps`` decode steps after it, with the model
    cut to ``num_layers`` layers (the head, the final norm and the LM head applied to the cut stack).

    A decode engine that takes over after a prefill of the N prompt tokens runs step ``j`` for the
    token at position ``N - 1 + j``: step 0 re-runs the last prompt token (a prefill hands over
    caches, not that token's state) and predicts token N; step j feeds token ``N - 1 + j`` and
    predicts the next. The golden holds, for exactly those positions:

        input_ids    [N + steps] int64: the prompt, then HF's greedy continuation. Step j's input is
                     ``input_ids[N - 1 + j]`` and its prediction ``input_ids[N + j]``.
        cache        per layer {"latent" [S, kv_lora + rope], "index_key" [S, 128] (full layers)}, the
                     rows of HF's own DynamicCache after it generated the continuation: positions
                     [0, N) from its prefill pass, [N, S) from its cached decode steps; S = N + steps - 1.
                     HF frame: (k_pass | k_rope after RoPE in the golden's pairing, meta["rope_pairing"]), index
                     key [pass | rope].
        layers       per layer, the DECODE_STAGES tensors of positions N - 1 .. S - 1 ([steps, ...]) from
                     ONE full-sequence pass over the S tokens (no cache), which is what a cached step
                     must reproduce; ``topk_indices`` are the DSA picks of those rows.
        hc_head, hidden, logits   [steps, hidden] x 2 and [steps, vocab] fp32: the stream-collapsing
                     head, the final norm, and lm_head (fp32, as HYV4ForCausalLM applies it).
        cached_logits_argmax      [steps] what HF's cached generation picked (= input_ids[N:]).

    Batch shapes (meta["batch"]): the generation runs [1, N] and then [1, 1] cached steps; the recorded pass runs
    [batch_rows, S] (the sequence repeated, row 0 recorded). batch_rows = 1 is the golden; another value is a second
    recording of the same tokens that shows the reference's own spread across batch shapes.

    ``latent_eps``: another latent eps than the checkpoint's (run_checkpoint; a measurement: give another ``root``).
    """
    import time

    import transformers

    prompt_ids = prompt_ids.to(torch.int64).flatten()
    N = prompt_ids.numel()
    assert steps >= 1 and N >= 2, (steps, N)
    own = model_checkpoint(path)
    ck = run_checkpoint(own, latent_eps)
    assert_text_only(prompt_ids, ck)
    target = measurement_target(decode_golden_path(num_layers, N, steps, prompt_ids, dtype, root), ck, own)
    if target.is_file() and not recompute:
        golden = load_golden(target, ck)
        golden["meta"]["file"] = str(target)  # (in memory only, as the finders do)
        return golden

    t0 = time.perf_counter()
    model = load_truncated_model(path, num_layers, dtype, latent_eps=latent_eps)
    (head,) = checkpoint_tensors(["lm_head.weight"], path, torch.float32)

    def logits_of(hidden):
        return hidden.float() @ head.T

    # Pass 1: HF generates greedily through its own cache. This fixes the continuation and leaves
    # the cache HF itself would decode from.
    with torch.no_grad():
        out = model(input_ids=prompt_ids[None], use_cache=True)
        # transformers renamed the cache argument and output field ("past_key_values" -> "cache")
        name = "cache" if hasattr(out, "cache") else "past_key_values"
        cache = getattr(out, name)
        ids = prompt_ids.tolist()
        ids.append(int(logits_of(out.last_hidden_state[0, -1]).argmax()))
        for _ in range(steps - 1):
            out = model(input_ids=torch.tensor([[ids[-1]]]), use_cache=True, **{name: cache})
            ids.append(int(logits_of(out.last_hidden_state[0, -1]).argmax()))
    ids = torch.tensor(ids, dtype=torch.int64)
    S = N + steps - 1
    cached = []
    for index, layer in enumerate(cache.layers[:num_layers]):
        k_pass, k_rope = layer.keys, layer.values  # cache.update(k_pass, k_rot): [1, 1, S, width] each
        assert k_pass.shape[-2] == S and k_rope.shape[-2] == S, (index, tuple(k_pass.shape), tuple(k_rope.shape))
        entry = {"latent": torch.cat([k_pass[0, 0], k_rope[0, 0]], dim=-1).detach().clone()}
        if getattr(layer, "indexer_keys", None) is not None and layer.indexer_keys.numel():
            entry["index_key"] = layer.indexer_keys[0].detach().clone()
        cached.append(entry)
    t1 = time.perf_counter()

    # Pass 2: the S tokens in one pass without a cache, recorded.
    tail = {}
    hooks = [
        model.hc_head.register_forward_hook(
            lambda m, a, o: tail.__setitem__("hc_head", o[0, N - 1 :].detach().clone())
        ),
        model.norm.register_forward_hook(lambda m, a, o: tail.__setitem__("hidden", o[0, N - 1 :].detach().clone())),
    ]
    try:
        with torch.no_grad(), ExitStack() as stack:
            # Only the decode positions are kept as the pass runs (record_layer first_row).
            records = [stack.enter_context(record_layer(layer, N - 1)) for layer in model.layers[:num_layers]]
            _RECORD["rows"] = int(batch_rows)
            model(input_ids=ids[None, :S].repeat(int(batch_rows), 1), use_cache=False)
    finally:
        _RECORD["rows"] = 1
        for hook in hooks:
            hook.remove()
    layers = []
    for rec in records:
        row = {key: rec[key] for key in DECODE_STAGES}
        row["k_pass"] = rec["k_pass"]
        picks = rec["topk_indices"]  # rows N - 1 .. S - 1
        # per step: the keys the query may see that its picks leave out (0 while the context fits the top-k)
        row["dsa_dropped_rows"] = [
            p + 1 - int(torch.unique(picks[p - (N - 1)][picks[p - (N - 1)] <= p]).numel()) for p in range(N - 1, S)
        ]
        if "router_indices" in rec:
            row["router_indices"] = rec["router_indices"].reshape(steps, -1)
            row["router_weights"] = rec["router_weights"].reshape(steps, -1)
        layers.append(row)
    logits = logits_of(tail["hidden"])
    golden = {
        "meta": {
            **model_meta(model),
            "checkpoint": str(model_dir(path)),
            "num_layers": num_layers,
            "dtype": str(dtype),
            "prompt_len": N,
            "steps": steps,
            "rope_pairing": model.rope_pairing,
            "batch": {"generate": [1, N], "cached_steps": [1, 1], "record_pass": [int(batch_rows), S]},
            "threads": torch.get_num_threads(),
            "positions": list(range(N - 1, S)),
            "mlp_layer_types": list(model.config.mlp_layer_types),
            "indexer_types": list(model.config.indexer_types),
            "index_topk": int(model.config.index_topk),
            "transformers": transformers.__version__,
            "torch": torch.__version__,
            "seconds": {"generate": t1 - t0, "record": time.perf_counter() - t1},
            "model_type": checkpoint_model_type(path),
        },
        "input_ids": ids,
        "cache": cached,
        "layers": layers,
        "hc_head": tail["hc_head"],
        "hidden": tail["hidden"],
        "logits": logits,
        "cached_logits_argmax": ids[N:].clone(),
    }
    del model, records, cache
    target.parent.mkdir(parents=True, exist_ok=True)
    scratch = target.with_suffix(".tmp")
    torch.save(golden, scratch)
    scratch.replace(target)
    golden["meta"]["file"] = str(target)  # (after the save: the file does not hold its own path)
    return golden


def decode_stamp(path=None, repo_id: str | None = None, revision: str | None = None) -> dict:
    """The stamp of the image decode goldens (reference/hy4/vision_golden.py): the checkpoint's identity (reference/hy4
    Hy4Checkpoint.stamp, the one the prefill goldens carry) and the reference that computed it. The text decode
    goldens of record_decode_golden carry the model record instead (``model_meta``: checkpoint.CheckpointInfo.stamp()).
    """
    import subprocess

    import transformers

    from models.demos.deepseek_v3_d_p.reference.hy4.checkpoint import Hy4Checkpoint

    config = official_text_config(path, 1)
    commit = subprocess.run(
        ["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    return {
        "checkpoint": Hy4Checkpoint(model_dir(path)).stamp(repo_id, revision),
        "reference": {
            "name": f"transformers {transformers.__version__} {type(config).__name__}",
            "dtype": "the checkpoint's bf16 (HF's fp32 modules in fp32), eager attention; lm_head in fp32",
            "rope_pairing": rope_pairing(),
            "rms_norm_eps": float(config.rms_norm_eps),
            "code_commit": commit or None,
        },
    }


GATE1_AGREE = 29 / 32  # spec 5.3 gate 1: the cached generation's argmax equals the full pass's on 29 of 32 steps
GATE1_MARGIN = 0.5  # and at every other step the full pass prefers its token by less than 0.5 logit


def decode_gate(golden: dict) -> tuple:
    """Spec 5.3 gate 1 on a decode golden: (passed, one line saying why). The logits are finite; the cached
    generation's token (``cached_logits_argmax``) equals the full pass's argmax on at least ceil(29 / 32 x steps)
    steps; at every other step the full pass's logit of its own pick exceeds its logit of the cached pick by less
    than 0.5 (a near tie of two BF16 computations, not another model). Stated for P31 T32 (G6, G78a); for other
    goldens the same line is a report."""
    import math

    logits = golden["logits"].float()
    cached = golden["cached_logits_argmax"].long()
    full = logits.argmax(-1)
    steps = int(cached.numel())
    finite = bool(torch.isfinite(logits).all())
    same = int((full == cached).sum())
    need = math.ceil(GATE1_AGREE * steps)
    others = [
        (j, round(float(logits[j, full[j]] - logits[j, cached[j]]), 3)) for j in range(steps) if full[j] != cached[j]
    ]
    passed = finite and same >= need and all(m < GATE1_MARGIN for _, m in others)
    line = (
        f"gate 1: logits {'finite' if finite else 'NOT FINITE'}, cached == full-pass argmax on {same} of {steps} "
        f"steps (need {need}); the others (step, full-pass logit of its pick minus the cached pick's, need < "
        f"{GATE1_MARGIN}): {others}: {'PASS' if passed else 'FAIL'}"
    )
    return passed, line


def prompt_ids_from_text(text_path, num_tokens: int, path=None) -> torch.Tensor:
    """BOS + the tokens of a text file, cut to ``num_tokens`` (a long, plain prompt for prefill)."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir(path)))
    config = truncated_config(path, 1)
    ids = tokenizer(Path(text_path).read_text(), add_special_tokens=False)["input_ids"]
    ids = torch.tensor([config.bos_token_id] + list(ids), dtype=torch.int64)
    assert ids.numel() >= num_tokens, f"{text_path} is {ids.numel()} tokens, shorter than {num_tokens}"
    return ids[:num_tokens]


def main():
    parser = argparse.ArgumentParser(
        description="Record goldens of the checkpoint in --model / $HY4_HF_MODEL (tencent/Hy4 or tencent/Hy4-preview) "
        "with the HF hy_v4 model."
    )
    parser.add_argument("--model", default=None, help=f"checkpoint dir (default ${HY4_HF_MODEL_ENV})")
    parser.add_argument("--layers", type=int, default=DEFAULT_NUM_LAYERS)
    parser.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--root", default=None, help=f"golden dir (default {GOLDEN_ROOT})")
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--decode-steps", type=int, default=0, help="record a prefill + decode golden instead")
    parser.add_argument(
        "--prompt-file", default=None, help="text file the long prompt is cut from (with --decode-steps)"
    )
    parser.add_argument(
        "--prompt-golden",
        default=None,
        help="a decode golden whose prompt (its first --seq-len ids) is used again (with --decode-steps): the same "
        "tokens under another pairing; it is read whatever pairing it was recorded with",
    )
    parser.add_argument(
        "--batch-rows",
        type=int,
        default=1,
        help="rows of the recorded pass (the sequence repeated, row 0 recorded): 1 for a golden; another value "
        "records the same tokens with another batch shape (give another --root)",
    )
    parser.add_argument("--threads", type=int, default=None, help="torch threads (recorded in the meta)")
    parser.add_argument(
        "--latent-eps",
        type=float,
        default=None,
        help="the latent norms' eps, default the checkpoint's; another value is a measurement (spec 5.3 gate 4: "
        "tencent/Hy4 at 1e-6), recorded as such in the meta: give another --root",
    )
    parser.add_argument(
        "--pairing",
        default=None,
        help="RoPE pairing of this run: half_split | interleaved (default: $HY4_ROPE_PAIRING)",
    )
    args = parser.parse_args()
    if args.pairing:
        os.environ[ROPE_PAIRING_ENV] = args.pairing
    if args.threads:
        torch.set_num_threads(args.threads)
    ck = model_checkpoint(args.model)
    print(
        f"checkpoint {ck.name} ({ck.root}, revision {ck.revision}), latent eps {ck.latent_eps:g}; "
        f"RoPE pairing: {rope_pairing()}; goldens under {args.root or GOLDEN_ROOT}"
    )
    if args.decode_steps:
        if args.prompt_golden:
            old = torch.load(args.prompt_golden, weights_only=False)
            assert old["meta"]["prompt_len"] == args.seq_len, (old["meta"]["prompt_len"], args.seq_len)
            ids = old["input_ids"][: args.seq_len].clone()
            del old
        else:
            ids = prompt_ids_from_text(args.prompt_file, args.seq_len, args.model)
        golden = record_decode_golden(
            ids,
            args.decode_steps,
            args.layers,
            args.model,
            root=args.root,
            recompute=args.recompute,
            batch_rows=args.batch_rows,
            latent_eps=args.latent_eps,
        )
        print(golden["meta"]["file"])
        print(f"seconds: {golden['meta']['seconds']}")
        print(f"recorder: {golden['meta'].get('recorder', {}).get('summary')}; model {golden['meta'].get('model')}")
        print(f"continuation: {golden['input_ids'][args.seq_len:].tolist()}")
        print(f"full-pass argmax: {golden['logits'].argmax(-1).tolist()}")
        for index, rec in enumerate(golden["layers"]):
            print(f"layer {index}: visible keys the picks leave out, per step: {rec['dsa_dropped_rows']}")
        passed, line = decode_gate(golden)
        print(line, flush=True)
        return 0 if passed else 1  # the exit status of the recording is gate 1's
    golden = record_golden(
        args.prompt,
        args.layers,
        args.seq_len,
        args.model,
        root=args.root,
        recompute=args.recompute,
        latent_eps=args.latent_eps,
    )
    print(golden["meta"]["file"])
    print(f"recorder: {golden['meta'].get('recorder', {}).get('summary')}; model {golden['meta'].get('model')}")
    for index, rec in enumerate(golden["layers"]):
        grow = rec["streams_out"].float().norm() / rec["streams_in"].float().norm()
        print(f"layer {index}: dsa_dropped={rec['dsa_dropped']} |streams_out| / |streams_in| = {grow:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
