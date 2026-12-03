# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-side preparation of one DeepSeek-V4.1-Flash MoE layer for ``TTMoEGate`` / ``TTMoEDecode``.

Checkpoint (per layer, ``layers.{L}.ffn.*``):
    gate.weight [384, 5120] bf16, gate.bias [384] fp32 (selection-only correction bias)
    experts.{e}.w1/w3 [2304, 5120] fp4 (packed int8 [2304, 2560]) + e8m0 scales [2304, 160]  -> gate / up
    experts.{e}.w2    [5120, 2304] fp4 (packed int8 [5120, 1152]) + e8m0 scales [5120, 72]   -> down
    shared_experts.w1/w3/w2: fp8 e4m3 + e8m0 scales on 32x32 blocks

TTMoEDecode computes ``silu(x @ w0) * (x @ w1) @ w2`` with ``w0, w1: [L, E, hidden, inter]`` and
``w2: [L, E, inter, hidden]``, so w0 = gate (checkpoint w1), w1 = up (checkpoint w3), all transposed to
``[in, out]``. The checkpoint's swiglu clamp (|up|<=10, gate<=10) is applied in ``moe_compute`` through its SILU_CLAMPED activation
(``swiglu_limit`` in configs/deepseek_v41_flash.yaml).
"""

import json
import os

import torch
from safetensors import safe_open

from models.demos.blackhole.deepseek_v41_flash.reference import ref_kernels
from models.demos.blackhole.deepseek_v41_flash.tt import layer_fmt
from models.demos.blackhole.deepseek_v41_flash.tt.ckpt_stamp import ensure_stamp

CKPT_DIR = os.environ.get("DSV41_CKPT", "/mnt/tt-data/ssinghal/deepseek-v41-flash")
NUM_ROUTED = 384
HIDDEN = 5120
INTER = 2304


def _vision_enabled():
    return os.environ.get("DSV41_VISION", "0") == "1"


class _Shards:
    def __init__(self, ckpt_dir=CKPT_DIR):
        self.dir = ckpt_dir
        self.index = json.load(open(os.path.join(ckpt_dir, "model.safetensors.index.json")))["weight_map"]
        self._h = {}
        import threading

        self._lock = threading.Lock()

    def get(self, key):
        path = os.path.join(self.dir, self.index[key])
        with self._lock:
            if path not in self._h:
                self._h[path] = safe_open(path, "pt")
            h = self._h[path]
        return h.get_tensor(key)


def _fp4_expert(sh, prefix, dtype):
    w = ref_kernels.dequant_fp4_weight(sh.get(prefix + ".weight"), sh.get(prefix + ".scale"))
    return w.T.contiguous().to(dtype)  # [in, out]


def _fp8_linear(sh, prefix, dtype):
    w = ref_kernels.dequant_fp8_weight(sh.get(prefix + ".weight"), sh.get(prefix + ".scale"), 32)
    return w.T.contiguous().to(dtype)  # [in, out]


WEIGHT_CACHE = os.environ.get("DSV41_WEIGHT_CACHE", "/mnt/tt-data/ssinghal/dsv4-weight-cache")


def ring_cache_suffix(fmt=None):
    """MOE_COMPUTE_RING=N (default off): the packed expert tensors are laid out for a matmul ring of N cores, so the directories carry the ring size."""
    r = (str(fmt["ring"]) if fmt["ring"] != 8 else "") if fmt else os.environ.get("MOE_COMPUTE_RING", "")
    return f"_r{r}" if r else ""


def quant_cache_suffix():
    """(pone share, default off) DSV41_MOE_QUANT=mse: the routed experts re-quantized with a least-squares shared exponent
    per 16-value group along the output dim ("d_mse": rel7's layout, bytes and kernels; each group's exponent the max or
    one below, whichever has the smaller squared error) - its own cache key, the directories written by the share track's
    host tool (relpf/pone/share/dmse_requant.py), never built here."""
    q = os.environ.get("DSV41_MOE_QUANT", "")
    if q in ("", "rne"):
        return ""
    if q != "mse":
        raise ValueError(f"DSV41_MOE_QUANT={q}: '' / rne (ttnn's packer) or mse")
    return "_qmse"


def expert_cache_dir(layer_id: int, fmt=None):
    """Directory of the packed + quantized routed-expert tensors (see TTMoEDecode ``weight_cache_dir``); None = off."""
    from models.demos.blackhole.deepseek_v41_flash.tt import moe_place

    ensure_stamp(
        WEIGHT_CACHE
    )  # the packed tensors are in DEVICE order: a placement (DSV41_MOE_PLACE) keys the directory by its permutation
    return (
        os.path.join(
            WEIGHT_CACHE,
            f"layer_{layer_id}{moe_place.cache_suffix(layer_id)}{ring_cache_suffix(fmt)}{quant_cache_suffix()}",
        )
        if WEIGHT_CACHE and WEIGHT_CACHE != "0"
        else None
    )


def _expert_cache_warm(layer_id: int, fmt=None):
    d = expert_cache_dir(layer_id, fmt)
    tag = (
        ("bfp4" if fmt["bfp4"] else "bfp8")
        if fmt
        else ("bfp8" if os.environ.get("MOE_COMPUTE_BFP8_WEIGHTS", "0") != "0" else "bfp4")
    )
    return bool(d) and all(
        os.path.exists(os.path.join(d, f))
        for f in (f"moe_w0_w1_{tag}.tensorbin", f"moe_w2_{tag}.tensorbin", f"moe_meta_{tag}.json")
    )


def load_moe_layer(layer_id: int, dtype=torch.bfloat16, ckpt_dir=CKPT_DIR, experts=None, load_experts=True):
    """Return a dict of host tensors for one MoE layer.

    experts: optional iterable of routed expert ids to load (default: all 384; the rest stay zero) —
    handy for single-expert unit tests. Shapes follow TTMoEDecode with L=1.
    load_experts=False: the routed-expert tensors are not needed (the model already holds the device weights of this layer, tt/dsv41_model.py
    ``Model.reconfigure``): w0/w1/w2 are None and ``cache_dir`` is None, only the gate + shared-expert tensors are read.
    """
    sh = _Shards(ckpt_dir)
    p = f"layers.{layer_id}.ffn."
    warm = (
        experts is None and _expert_cache_warm(layer_id, layer_fmt.fmt(layer_id))
    ) or not load_experts  # packed experts are cached: skip the 384-expert dequant
    if quant_cache_suffix() and experts is None and load_experts and not warm:
        # (DSV41_MOE_QUANT=mse: the d_mse tensors come from the share track's host re-quantizer only - a cold build here
        # would write ttnn's RNE packing under the mse key)
        raise RuntimeError(
            f"DSV41_MOE_QUANT=mse: no d_mse cache for layer {layer_id} at {expert_cache_dir(layer_id, layer_fmt.fmt(layer_id))}"
            " (write it with relpf/pone/share/dmse_requant.py)"
        )
    ids = [] if warm else (list(range(NUM_ROUTED)) if experts is None else list(experts))
    w0 = w1 = w2 = None
    if not warm:
        w0 = torch.zeros(1, NUM_ROUTED, HIDDEN, INTER, dtype=dtype)
        w1 = torch.zeros(1, NUM_ROUTED, HIDDEN, INTER, dtype=dtype)
        w2 = torch.zeros(1, NUM_ROUTED, INTER, HIDDEN, dtype=dtype)

    def one(e):  # torch ops release the GIL, so experts dequantise in parallel
        ep = f"{p}experts.{e}."
        w0[0, e] = _fp4_expert(sh, ep + "w1", dtype)
        w1[0, e] = _fp4_expert(sh, ep + "w3", dtype)
        w2[0, e] = _fp4_expert(sh, ep + "w2", dtype)

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=int(os.environ.get("DSV41_LOAD_THREADS", "24"))) as ex:
        list(ex.map(one, ids))
    sp = p + "shared_experts."
    shared = {
        NUM_ROUTED: (
            _fp8_linear(sh, sp + "w1", dtype)[None, None],
            _fp8_linear(sh, sp + "w3", dtype)[None, None],
            _fp8_linear(sh, sp + "w2", dtype)[None, None],
        )
    }
    from models.demos.blackhole.deepseek_v41_flash.tt import moe_place

    return {
        "expert_mapping": moe_place.assignment(layer_id)
        if experts is None
        else None,  # DSV41_MOE_PLACE: chip of every expert (None: sequential)
        "gate_weight": sh.get(p + "gate.weight").T.contiguous().to(torch.float32),  # [hidden, 384]
        "gate_bias": sh.get(p + "gate.bias").to(torch.float32),  # [384]
        "gate_bias_vl": sh.get(p + "gate.bias_vl").to(torch.float32)
        if _vision_enabled()
        else None,  # [384] selection bias of image tokens
        "fmt": layer_fmt.fmt(
            layer_id
        ),  # DSV41_BFP4_LAYERS / DSV41_BFP4_MAX_LAYER: this layer's expert format (None: the global switches)
        "w0": w0,
        "w1": w1,
        "w2": w2,
        "cache_dir": expert_cache_dir(layer_id, layer_fmt.fmt(layer_id))
        if (experts is None and load_experts)
        else None,
        "shared_w0": {k: v[0] for k, v in shared.items()},
        "shared_w1": {k: v[1] for k, v in shared.items()},
        "shared_w2": {k: v[2] for k, v in shared.items()},
    }
