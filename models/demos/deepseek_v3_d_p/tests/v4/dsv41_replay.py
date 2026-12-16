# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Replay native V4.1 Flash layer dumps on CPU, independently of device execution."""

import json
from collections.abc import Mapping
from pathlib import Path

import torch
from safetensors import safe_open

from models.demos.deepseek_v3_d_p.tests.measure.accuracy import Accuracy, assert_equal, measure_accuracy

# Frozen 554541d6bae packs four streams and their pending pre weights at block boundaries.
_WIDTHS = {
    "in": 20484,
    "x": 20484,
    "out": 20484,
    "h_mid": 20480,
    "engram_rows": 6144,
    "engram_kv": 25600,
    "attn_hc": 24,
    "attn_in": 5120,
    "attn_norm": 5120,
    "q_resid": 1280,
    "kv": 512,
    "compressed": 640,
    "topk": 512,
    "attn_out": 5120,
    "ffn_hc": 24,
    "ffn_in": 5120,
    "ffn_norm": 5120,
    "router": 384,
    "experts_out": 5120,
    "shared_out": 5120,
    "mlp_out": 5120,
}


def load_taps(chunk: Path, layer: int, *names: str, start: int, stop: int) -> dict[str, torch.Tensor]:
    """Read chunk-relative tokens [start, stop). Compressed taps require complete groups."""
    manifest = json.loads((chunk.parent / "manifest.json").read_text())
    if (
        manifest["model"] != "deepseek-ai/DeepSeek-V4.1-Flash"
        or manifest["numerics"] != "native"
        or manifest["compute_dtype"] != "float32"
    ):
        raise ValueError(f"{chunk}: expected native float32 V4.1 Flash trace")
    size = manifest["chunk"]
    if type(layer) is not int or layer not in manifest["layers"] or not 0 <= layer <= 20:
        raise ValueError(f"{chunk}: invalid prefill layer {layer}")
    if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= size:
        raise ValueError(f"{chunk}: invalid token span [{start}, {stop}) for chunk size {size}")
    if not names or len(set(names)) != len(names):
        raise ValueError("Expected distinct tap names")

    path = chunk / f"layer_{layer:02}.safetensors"
    result = {}
    with safe_open(path, framework="pt") as taps:
        for name in names:
            if name not in taps.keys():
                raise KeyError(f"{path}: missing tap {name}")
            stride = 2 if name == "compressed" and layer < 20 else 1
            if start % stride or stop % stride:
                raise ValueError(f"{path}: {name} requires token boundaries aligned to {stride}")
            source = taps.get_slice(name)
            shape = source.get_shape()
            dtype = "I32" if name == "topk" else "F32"
            if size % stride or shape != [size // stride, _WIDTHS.get(name)] or source.get_dtype() != dtype:
                raise ValueError(f"{path}: invalid {name} metadata {shape} {source.get_dtype()}")
            result[name] = source[start // stride : stop // stride]
    return result


def compare_taps(expected: Mapping[str, torch.Tensor], actual: Mapping[str, torch.Tensor]) -> dict[str, Accuracy]:
    """Return worst per-row metrics without floating-point thresholds. Discrete taps must match exactly."""
    if not expected or expected.keys() != actual.keys():
        raise ValueError(f"Expected taps {list(expected)}, got {list(actual)}")
    results = {}
    for name, reference in expected.items():
        if not reference.numel() or not reference.ndim:
            raise ValueError(f"{name}: expected nonempty rows")
        candidate = actual[name]
        if not reference.is_floating_point():
            assert_equal(reference, candidate, name=name)
        score = measure_accuracy(reference, candidate, name=name, slice_dim=0, pcc_threshold=None, nrmse_threshold=None)
        if not score.ok:
            raise AssertionError("; ".join(score.failures))
        results[name] = score
    return results
