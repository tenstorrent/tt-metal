# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""gpt-oss-20b release settings (the accuracy fixes), and how the model code reads its GPT_OSS_* switches.

The model code reads each switch with setting(name) when it builds or runs, never at import:

1. a GPT_OSS_* environment variable that is set (even to "") wins: it is an explicit override;
2. else the release value, if the last ModelArgs turned the release settings on (configure_release_defaults);
3. else the switch's own default (off).

Nothing here writes os.environ: importing the package changes nothing, and the settings of a process are those of the
model it built.

ModelArgs (tt/model_config.py) calls configure_release_defaults(model_path, mesh_device) before it loads any weight.
The release settings turn on for gpt-oss-20b with its real weights on a QuietBox 2 only:

- QuietBox 2: ttnn's cluster type is P300_X2 (2 x P300 cards) and the mesh is 1x4. The settings were measured there,
  nowhere else. A 4 x P150 host (P150_X4), P300, LoudBox, Galaxy and the Wormhole machines keep every switch off.
- GPT_OSS_RELEASE_DEFAULTS=0 turns all of them off. GPT_OSS_RELEASE_DEFAULTS=1 turns them on on any machine (QuietBox 2
  emulation on 4 Galaxy chips, say); the gpt-oss-20b checkpoint rules below still apply.
- gpt-oss-120b gets none of them: the per-layer ranks and the rounded weights below are gpt-oss-20b's.
- Nor does a config-only gpt-oss-20b directory (the unit tests' models/demos/gpt_oss/configs/gpt-oss-20b, random
  weights) or dummy weights: the rounded weights replace the checkpoint's values, so they only fit the real checkpoint.
- The decode switches act only on the fused decode path (1x4 Blackhole mesh); elsewhere they are read and unused.
- The rounded weights are Hugging Face Hub locations at pinned revisions (tt/weight_source.py), downloaded once into
  the Hub cache and checked against the revision's SHA256SUMS. Prefill and decode read the same GPTQ-rounded values:
  the dense weights' GPTQ rounding (GPT_OSS_DENSE_ROUNDED_DECODE; the name predates prefill reading it) and the
  experts' GPTQ rounding on layers 2-23 (GPT_OSS_PREFILL_GPTQ). Prefill keeps more exact experts where decode has them:
  bf8 checkpoint values on layers 0 and 1 (experts/prefill_routed.py), while decode's exact top-1 experts
  (GPT_OSS_DECODE_SPLIT_RANKS) are decode-only.

To turn one switch off, set it (for example GPT_OSS_DECODE_SPLIT_NATIVE_FOLD=0, GPT_OSS_BOUNDARY_FIDELITY=HiFi2, or
GPT_OSS_DENSE_ROUNDED_DECODE= ).
"""

import os

_ROUNDED_WEIGHTS = "hf://jerrywangTT/gpt-oss-20b-qb2-kgptq@110a7d8d43e2a0ec9ac12bea3f6b681e2c2d0961"

# gpt-oss-20b's release settings (tt-inference-server workflows/model_specs/dev/llm.yaml, gpt-oss-20b on P300X2),
# with the GPTQ prefill experts in place of that entry's output-grouped GPTQ expert package.
RELEASE_DEFAULTS_20B = {
    # dense weights (attention, router, LM head) GPTQ-rounded, for prefill and decode
    "GPT_OSS_DENSE_ROUNDED_DECODE": f"{_ROUNDED_WEIGHTS}/dense/dense_gptq_device.pt",
    # decode boundary RMSNorm multiplies at HiFi3
    "GPT_OSS_BOUNDARY_FIDELITY": "HiFi3",
    # prefill RMSNorm with FP32 accumulation; prefill residual stream in bf16
    "GPT_OSS_PREFILL_NORM_FP32": "1",
    "GPT_OSS_PREFILL_RESIDUAL_BF16": "1",
    # fused QKV + RoPE loads y / cos / sin exactly (the cheaper variant)
    "GPT_OSS_QKV_ROPE_EXACT": "2",
    # decode experts: the exact MXFP4 split, exact top-1 expert on the listed layers (0, 1, 15, 17, 19, 20, 22, 23),
    # GPTQ rounding elsewhere. Prefill reads the GPTQ rounding of every layer from these streams
    # (experts/prefill_routed.py, TP mode), so no layer keeps a prefill copy of its experts.
    "GPT_OSS_DECODE_EXPERTS_SPLIT": "1",
    "GPT_OSS_DECODE_SPLIT_RANKS": "1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,1,0,1,1,0,1,1",
    "GPT_OSS_DECODE_SPLIT_ROUND_DIR": f"{_ROUNDED_WEIGHTS}/kgptq_experts",
    "GPT_OSS_DECODE_SPLIT_ROUND_ONLY": "1",
    "GPT_OSS_DECODE_SPLIT_NATIVE": "1",
    # the native split's two accumulators folded in FP32 on the SFPU (the kernel fix)
    "GPT_OSS_DECODE_SPLIT_NATIVE_FOLD": "1",
    # decode speedups
    "GPT_OSS_DECODE_BOUNDARY_EARLY_SUM": "1",
    "GPT_OSS_DECODE_ROUTER_FAST_TOPK": "1",
    # prefill experts read the same GPTQ weights as decode (tile-transposed); short prompts padded into that path
    "GPT_OSS_PREFILL_GPTQ": "1",
}

# The release values in effect: set by configure_release_defaults (the last ModelArgs), empty until then.
_release = {}


def setting(name, default=""):
    """The value of switch `name`: its environment variable if set (even to ""), else its release value if the release
    settings are on, else default."""
    value = os.environ.get(name)
    if value is not None:
        return value
    return _release.get(name, default)


def flag(name, on="1"):
    """Whether switch `name` has the value `on`."""
    return setting(name).strip() == on


_GPT_OSS_20B_HUB_ID = "openai/gpt-oss-20b"


def is_gpt_oss_20b(path):
    """Whether path is the gpt-oss-20b checkpoint the GPTQ release weights were rounded from: the Hub id
    openai/gpt-oss-20b, or a local directory named gpt-oss-20b (the name ModelArgs requires). Any other Hub id or
    directory name (a fine-tune, say) gets no release settings. A fine-tune saved under the directory name gpt-oss-20b
    cannot be told apart here: set GPT_OSS_RELEASE_DEFAULTS=0 for it."""
    if not os.path.isdir(path):
        return path.strip("/") == _GPT_OSS_20B_HUB_ID
    return os.path.basename(os.path.normpath(path)) == "gpt-oss-20b"


def has_checkpoint(path):
    """Whether path names real weights: a Hub id (not a local directory) or a directory with safetensors files. The
    repo's config-only directories (models/demos/gpt_oss/configs/*, random weights) have none."""
    if not os.path.isdir(path):
        return True
    return any(f.endswith(".safetensors") or f.endswith(".safetensors.index.json") for f in os.listdir(path))


def is_quietbox_2(mesh_device):
    """A QuietBox 2: ttnn reports the P300_X2 cluster (2 x P300; a 4 x P150 host is P150_X4) and the mesh is 1x4."""
    import ttnn

    if mesh_device is None or tuple(mesh_device.shape) != (1, 4):
        return False
    return ttnn.cluster.get_cluster_type() == ttnn.cluster.ClusterType.P300_X2


def release_defaults_on(model_path, mesh_device, dummy_weights=False):
    """Whether the release settings apply to this model on this mesh (module docstring)."""
    mode = os.environ.get("GPT_OSS_RELEASE_DEFAULTS", "").strip()
    if mode == "0" or dummy_weights or not is_gpt_oss_20b(model_path) or not has_checkpoint(model_path):
        return False
    return mode == "1" or is_quietbox_2(mesh_device)


def configure_release_defaults(model_path, mesh_device, dummy_weights=False):
    """Turn the release settings on or off for the model ModelArgs is about to build; returns the release switches in
    effect (those with no environment override)."""
    global _release
    _release = dict(RELEASE_DEFAULTS_20B) if release_defaults_on(model_path, mesh_device, dummy_weights) else {}
    return [k for k in _release if k not in os.environ]
