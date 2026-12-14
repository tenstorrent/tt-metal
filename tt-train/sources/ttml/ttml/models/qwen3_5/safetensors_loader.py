# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Load an HF Qwen3.5 checkpoint (``model.language_model.*``) into ``ttml.models.qwen3_5.Qwen3_5``.

Vision (``model.visual.*``) and MTP (``mtp.*``) tensors are skipped. Transforms applied (see transformer.py, attention.py and gated_deltanet.py):
  * zero-centered RMSNorm weights -> 1 + w (input/post-attention/final norms, q_norm, k_norm);
  * q_proj rows: per-head [query | gate] -> [all queries | all gates];
  * q/k rows and q_norm/k_norm: first ``rotary_dim`` dims of each head from half-split to interleaved pairs;
  * k_proj and v_proj fused into kv_proj = [K | V];
  * conv1d.weight [C, 1, 4] -> four taps [C];
  * linear_attn.norm.weight -> norm_weight (plain weight, no +1).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

import ttml
from ttml.common.utils import resolve_padded_load_shape
from ttml.models import WeightTyingType
from ttml.sharding import Sharding

_PREFIX = "model.language_model."
_LAYER_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.+)$")
_ZERO_CENTERED = (
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
)


def resolve_checkpoint_dir(model) -> Path:
    """A local checkpoint directory as is, or an HF hub id downloaded (config, tokenizer and safetensors only)."""
    path = Path(model)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(str(model), allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"]))


def _interleave_rotary_rows(w: np.ndarray, n_heads: int, head_dim: int, rotary_dim: int) -> np.ndarray:
    """Per head, reorder the first rotary_dim rows [0..r/2-1, r/2..r-1] -> [0, r/2, 1, r/2+1, ...]."""
    tail = w.shape[1:]
    v = w.reshape(n_heads, head_dim, *tail).copy()
    rot = v[:, :rotary_dim]
    half = rotary_dim // 2
    v[:, :rotary_dim] = rot.reshape(n_heads, 2, half, *tail).swapaxes(1, 2).reshape(n_heads, rotary_dim, *tail)
    return v.reshape(w.shape)


def _regroup_q_gate(w: np.ndarray, n_heads: int, head_dim: int) -> np.ndarray:
    """HF q_proj rows per head [query(head_dim) | gate(head_dim)] -> [queries of all heads | gates of all heads]."""
    v = w.reshape(n_heads, 2, head_dim, *w.shape[1:])
    return np.concatenate(
        [v[:, 0].reshape(n_heads * head_dim, *w.shape[1:]), v[:, 1].reshape(n_heads * head_dim, *w.shape[1:])], axis=0
    )


class _Checkpoint:
    """Lazy view of the text-model tensors in a sharded safetensors checkpoint: one tensor in host memory at a time."""

    def __init__(self, path: Path, num_layers: int):
        from safetensors import safe_open

        shards = sorted(path.glob("*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"no .safetensors files in {path}")
        self._handles = [safe_open(str(s), framework="pt") for s in shards]
        self._where: dict[str, object] = {}
        for h in self._handles:
            for k in h.keys():
                if not (k.startswith(_PREFIX) or k == "lm_head.weight"):
                    continue
                m = _LAYER_RE.match(k)
                if m is not None and int(m.group(1)) >= num_layers:  # a truncated model loads only its own layers
                    continue
                if k in self._where:
                    raise ValueError(f"{k} is in more than one shard of {path}")
                self._where[k] = h

    def __contains__(self, key: str) -> bool:
        return key in self._where

    def keys(self):
        return sorted(self._where)

    def pop(self, key: str) -> np.ndarray:
        return self._where.pop(key).get_tensor(key).float().numpy()


def _global_shape_and_mapper(param):
    """Global shape and upload mapper of a (possibly FSDP-sharded) parameter.

    A sharded parameter's ``shape()`` is its per-device shard; the mapper re-slices the global host
    array exactly as the parameter is distributed (same approach as ttml.models.qwen3.weights).
    """
    sharding = Sharding.from_tensor(param)
    mapper = sharding.derive_mapper()
    if mapper is None or sharding.is_fully_replicated:
        device = ttml.autograd.AutoContext.get_instance().get_device()
        if device.get_num_devices() > 1:
            return list(param.shape()), ttml.core.distributed.replicate_to_mesh_mapper(device)
        return list(param.shape()), None
    return sharding.global_shape, mapper


def _assign(parameters, name: str, arr: np.ndarray) -> None:
    if name not in parameters:
        raise KeyError(f"model has no parameter {name}")
    param = parameters[name]
    shape, mapper = _global_shape_and_mapper(param)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, 1, 1, -1)
    elif arr.ndim == 2:
        arr = arr.reshape(1, 1, *arr.shape)
    if list(arr.shape) != shape:
        # Only tile padding (e.g. the embedding's vocab rounded up to 32) is allowed: zero-pad, never crop.
        shape = list(resolve_padded_load_shape(arr.shape, shape, name=name))
        padded = np.zeros(shape, dtype=np.float32)
        padded[tuple(slice(0, a) for a in arr.shape)] = arr
        arr = padded
    ttml.autograd.assign_numpy(param, arr, mapper=mapper)


def load_from_safetensors(model, safetensors_path, config) -> None:
    """Load every text-model tensor; raise if any model parameter is left unloaded."""
    hf = _Checkpoint(Path(safetensors_path), config.num_hidden_layers)
    parameters = model.parameters()
    root = next(iter(parameters)).split("/", 1)[0]
    loaded = set()
    tied = config.weight_tying == WeightTyingType.Enabled
    H, KVH, D, R = config.num_attention_heads, config.num_key_value_heads, config.head_dim, config.rotary_dim

    def put(name, arr):
        _assign(parameters, name, arr)
        loaded.add(name)

    emb = hf.pop(_PREFIX + "embed_tokens.weight")
    emb_name = f"{root}/tok_emb/weight" if f"{root}/tok_emb/weight" in parameters else f"{root}/fc/weight"
    put(emb_name, emb)
    if "lm_head.weight" in hf:
        head = hf.pop("lm_head.weight")
        if not tied:
            put(f"{root}/fc/weight", head)
    elif not tied:
        raise KeyError("checkpoint has no lm_head.weight but the config is untied")
    put(f"{root}/ln_fc/weight", hf.pop(_PREFIX + "norm.weight") + 1.0)

    staged_kv: dict[int, dict[str, np.ndarray]] = {}
    for hf_name in hf.keys():
        m = _LAYER_RE.match(hf_name)
        if m is None:
            raise KeyError(f"unexpected tensor {hf_name}")
        i, rest = int(m.group(1)), m.group(2)
        base = f"{root}/blocks/{i}"
        arr = hf.pop(hf_name)

        if rest in _ZERO_CENTERED:
            arr = arr + 1.0
            if rest.startswith("self_attn."):
                arr = _interleave_rotary_rows(arr, 1, D, R)
            put(f"{base}/{rest.replace('.', '/')}", arr)
        elif rest == "self_attn.q_proj.weight":
            q_gate = _regroup_q_gate(arr, H, D)
            q, gate = q_gate[: H * D], q_gate[H * D :]
            put(f"{base}/self_attn/q_proj/weight", np.concatenate([_interleave_rotary_rows(q, H, D, R), gate]))
        elif rest in ("self_attn.k_proj.weight", "self_attn.v_proj.weight"):
            staged_kv.setdefault(i, {})[rest.split(".")[1]] = arr
        elif rest == "linear_attn.conv1d.weight":
            for j in range(arr.shape[-1]):
                put(f"{base}/linear_attn/conv_tap{j}", arr[:, 0, j])
        elif rest == "linear_attn.norm.weight":
            put(f"{base}/linear_attn/norm_weight", arr)
        elif rest in ("linear_attn.A_log", "linear_attn.dt_bias"):
            put(f"{base}/linear_attn/{rest.split('.')[1]}", arr)
        else:
            put(f"{base}/{rest.replace('.', '/')}", arr)

    for i, kv in staged_kv.items():
        k = _interleave_rotary_rows(kv["k_proj"], KVH, D, R)
        put(f"{root}/blocks/{i}/self_attn/kv_proj/weight", np.concatenate([k, kv["v_proj"]]))

    missing = [n for n in parameters if n not in loaded]
    if tied:
        missing = [n for n in missing if not n.endswith(("/fc/weight", "/tok_emb/weight"))]
    if missing:
        raise RuntimeError(f"{len(missing)} parameters not loaded from the checkpoint, e.g. {missing[:5]}")


# ---------------------------------------------------------------------------------------------------------------------
# Export: the inverse of load_from_safetensors, gathering FSDP-sharded parameters back to full host arrays.
# ---------------------------------------------------------------------------------------------------------------------


def _deinterleave_rotary_rows(w: np.ndarray, n_heads: int, head_dim: int, rotary_dim: int) -> np.ndarray:
    """Inverse of _interleave_rotary_rows: interleaved pairs -> HF half-split layout."""
    tail = w.shape[1:]
    v = w.reshape(n_heads, head_dim, *tail).copy()
    rot = v[:, :rotary_dim]
    half = rotary_dim // 2
    v[:, :rotary_dim] = rot.reshape(n_heads, half, 2, *tail).swapaxes(1, 2).reshape(n_heads, rotary_dim, *tail)
    return v.reshape(w.shape)


def _gather(param) -> np.ndarray:
    """Full host copy of a (possibly FSDP-sharded) parameter as fp32, leading unit dims dropped."""
    arr = np.asarray(Sharding.from_tensor(param).gather(param), dtype=np.float32)
    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr[0]
    return arr.reshape(-1) if arr.ndim == 2 and arr.shape[0] == 1 else arr


def hf_text_tensors(model, config, *, gradients: bool = False):
    """Yield ``(HF name, fp32 array)`` for every text-model parameter, or its gradient, in the HF layout.

    The inverse of ``load_from_safetensors``'s transforms (used by ``export_hf_model``; with ``gradients``, by the HF
    parity test). Zero-centered norms are stored as ``1 + w``: their values are shifted back, their gradients are not.
    """
    parameters = model.parameters()
    root = next(iter(parameters)).split("/", 1)[0]
    H, KVH, D, R = config.num_attention_heads, config.num_key_value_heads, config.head_dim, config.rotary_dim
    V, hid = config.vocab_size, config.hidden_size
    tied = config.weight_tying == WeightTyingType.Enabled
    offset = 0.0 if gradients else 1.0

    def get(name):
        param = parameters[f"{root}/{name}"]
        return _gather(param.get_grad_tensor() if gradients else param)

    emb_name = "tok_emb/weight" if f"{root}/tok_emb/weight" in parameters else "fc/weight"
    yield (_PREFIX + "embed_tokens.weight", get(emb_name)[:V, :hid])
    if not tied:
        yield ("lm_head.weight", get("fc/weight")[:V, :hid])
    yield (_PREFIX + "norm.weight", get("ln_fc/weight") - offset)

    for i, layer_type in enumerate(config.layer_types):
        b, p = f"blocks/{i}", f"{_PREFIX}layers.{i}."
        yield (p + "input_layernorm.weight", get(f"{b}/input_layernorm/weight") - offset)
        yield (p + "post_attention_layernorm.weight", get(f"{b}/post_attention_layernorm/weight") - offset)
        for proj in ("gate_proj", "up_proj", "down_proj"):
            yield (p + f"mlp.{proj}.weight", get(f"{b}/mlp/{proj}/weight"))
        if layer_type == "full_attention":
            a = f"{b}/self_attn"
            for norm in ("q_norm", "k_norm"):
                yield (
                    p + f"self_attn.{norm}.weight",
                    _deinterleave_rotary_rows(get(f"{a}/{norm}/weight") - offset, 1, D, R),
                )
            qg = get(f"{a}/q_proj/weight")
            q = _deinterleave_rotary_rows(qg[: H * D], H, D, R).reshape(H, 1, D, hid)
            gate = qg[H * D :].reshape(H, 1, D, hid)
            yield (p + "self_attn.q_proj.weight", np.concatenate([q, gate], axis=1).reshape(2 * H * D, hid))
            kv = get(f"{a}/kv_proj/weight")
            yield (p + "self_attn.k_proj.weight", _deinterleave_rotary_rows(kv[: KVH * D], KVH, D, R))
            yield (p + "self_attn.v_proj.weight", kv[KVH * D :])
            yield (p + "self_attn.o_proj.weight", get(f"{a}/o_proj/weight"))
        else:
            la = f"{b}/linear_attn"
            for proj in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"):
                yield (p + f"linear_attn.{proj}.weight", get(f"{la}/{proj}/weight"))
            taps = [get(f"{la}/conv_tap{j}") for j in range(config.linear_conv_kernel_dim)]
            yield (p + "linear_attn.conv1d.weight", np.stack(taps, axis=-1)[:, None, :])
            yield (p + "linear_attn.norm.weight", get(f"{la}/norm_weight"))
            yield (p + "linear_attn.A_log", get(f"{la}/A_log"))
            yield (p + "linear_attn.dt_bias", get(f"{la}/dt_bias"))


# Tensors HF Qwen3.5 checkpoints store in fp32 (used when there is no source checkpoint to take dtypes from).
_FP32_SUFFIXES = ("linear_attn.A_log", "linear_attn.norm.weight")


def export_hf_model(model, config, out_dir, hf_source_dir=None, shard_bytes: int = 4 << 30) -> Path:
    """Write the model as an HF Qwen3.5 checkpoint (safetensors) in ``out_dir``.

    Each tensor keeps its dtype in ``hf_source_dir`` (bf16, with fp32 ``A_log`` and DeltaNet norm weights in the
    released checkpoints); without a source those two are fp32 and the rest bf16.

    Text-model weights come from the device; the vision tower and MTP head (not modelled here) are copied unchanged
    from ``hf_source_dir``, together with its config and tokenizer files, so the output is a drop-in replacement.
    Without ``hf_source_dir`` only the text-model weights are written.
    """
    import json
    import shutil

    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    out_dir = Path(out_dir)
    source_dir = Path(hf_source_dir) if hf_source_dir is not None else None
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    dtypes = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}
    source_dtype: dict[str, torch.dtype] = {}
    for shard in sorted(source_dir.glob("*.safetensors")) if source_dir else []:
        with safe_open(str(shard), framework="pt") as h:
            for k in h.keys():
                source_dtype[k] = dtypes.get(h.get_slice(k).get_dtype(), torch.bfloat16)

    def emit(name, arr):
        default = torch.float32 if name.endswith(_FP32_SUFFIXES) else torch.bfloat16
        dtype = source_dtype.get(name, default)
        tensors[name] = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(dtype)

    for name, arr in hf_text_tensors(model, config):
        emit(name, arr)

    # Untouched parts of the source checkpoint (vision tower, MTP head, and anything we did not model).
    for shard in sorted(source_dir.glob("*.safetensors")) if source_dir else []:
        with safe_open(str(shard), framework="pt") as h:
            for k in h.keys():
                if k not in tensors and not (k.startswith(_PREFIX) or k == "lm_head.weight"):
                    tensors[k] = h.get_tensor(k)

    # Shard and write, with the index HF expects.
    names, shards, cur, cur_bytes = sorted(tensors), [], {}, 0
    for n in names:
        nbytes = tensors[n].numel() * tensors[n].element_size()
        if cur and cur_bytes + nbytes > shard_bytes:
            shards.append(cur)
            cur, cur_bytes = {}, 0
        cur[n] = tensors[n]
        cur_bytes += nbytes
    shards.append(cur)
    weight_map, total = {}, 0
    for idx, part in enumerate(shards, 1):
        fname = f"model.safetensors-{idx:05d}-of-{len(shards):05d}.safetensors"
        save_file(part, str(out_dir / fname), metadata={"format": "pt"})
        for n, t in part.items():
            weight_map[n] = fname
            total += t.numel() * t.element_size()
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=2)
    )
    for f in source_dir.iterdir() if source_dir else []:
        if f.name == "config.json":  # describe the exported model, which may be truncated (num_hidden_layers)
            hf_config = json.loads(f.read_text())
            text = hf_config.get("text_config", hf_config)
            text["num_hidden_layers"] = config.num_hidden_layers
            text["layer_types"] = list(config.layer_types)
            (out_dir / f.name).write_text(json.dumps(hf_config, indent=2))
        elif f.suffix in (".json", ".txt", ".jinja") and f.name != "model.safetensors.index.json":
            shutil.copy(f, out_dir / f.name)
    return out_dir
