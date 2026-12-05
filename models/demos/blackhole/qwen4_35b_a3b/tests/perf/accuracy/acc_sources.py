# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Tensor sources for the CPU oracle in DEVICE number format (host only, no device).

``QuantSource(base, {family: dtype})`` returns, for every tensor of a quantized family, ``dequant(pack(x))`` with the host packers the
converter used (``ttnn.from_torch(dtype=bfloat8_b | bfloat4_b, TILE)``), applied in the DEVICE layout (dense ``[in, out]`` = ``W.t()``;
routed experts gate / up ``[H, I]`` and down ``[I, H]``) so the shared-exponent groups (16 along the last dim) fall on the same elements as
in the converter files; everything else passes through. ``DEVICE_DTYPES`` is the converter's default ``Flags`` (what the files hold).
"""

import os
import re
from pathlib import Path

import torch

os.environ.setdefault(
    "TT_METAL_MOCK_CLUSTER_DESC_PATH",
    str(
        Path(os.environ.get("TT_METAL_HOME", "/home/ttuser/ssinghal/main/tt-metal"))
        / "tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_P150.yaml"
    ),
)
import ttnn  # noqa: E402

DEVICE_DTYPES = dict(
    experts="bfp4",
    shared="bfp8",
    gdn_proj="bfp8",
    qsa_proj="bfp8",
    hc="bf16",
    router="bf16",
    ple="bf16",
    lm_head="bfp8",
)
FAMILIES = tuple(DEVICE_DTYPES)
_PATTERNS = [
    (re.compile(r"\.mlp\.experts\.(gate_up_proj|down_proj)$"), "experts"),
    (re.compile(r"\.mlp\.shared_expert\.(gate|up|down)_proj\.weight$"), "shared"),
    (re.compile(r"\.mlp\.gate\.weight$"), "router"),
    (re.compile(r"\.linear_attn\.(in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)\.weight$"), "gdn_proj"),
    (re.compile(r"\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.weight$"), "qsa_proj"),
    (re.compile(r"\.self_attn\.indexer\.index_qk_proj\.weight$"), "qsa_proj"),
    (re.compile(r"(input_mix_weight_down|input_mix_weight_up|block_inject_weight)\.weight$"), "hc"),
    (re.compile(r"\.ple\.(key_proj|value_proj)\.weight$"), "ple"),
    (re.compile(r"^lm_head\.weight$"), "lm_head"),
]
_TT = {"bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b}


def family(name: str):
    for pat, fam in _PATTERNS:
        if pat.search(name):
            return fam
    return None


def best_exponent_bfp4(x: torch.Tensor) -> torch.Tensor:
    """``x [R, C]`` (groups of 16 along C) rounded to the bfp4 grid of exponent e-1, e or e+1 per group, whichever is closer (e = exponent of the max)."""
    rows, cols = x.shape
    g = x.float().reshape(rows, cols // 16, 16)
    e0 = torch.floor(torch.log2(g.abs().amax(-1, keepdim=True).clamp_min(1e-30)))
    best, best_err = None, None
    for de in (-1, 0, 1):
        step = torch.exp2(e0 + de - 2)
        q = (g / step).round().clamp(-7, 7) * step
        err = ((q - g) ** 2).sum(-1, keepdim=True)
        if best is None:
            best, best_err = q, err
        else:
            take = err < best_err
            best, best_err = torch.where(take, q, best), torch.minimum(err, best_err)
    return best.reshape(rows, cols)


def roundtrip(x: torch.Tensor, dtype: str) -> torch.Tensor:
    """dequant(pack(x)) in x's own layout (groups of 16 along the last dim), float32."""
    if dtype == "bf16":
        return x.to(torch.bfloat16).float()
    if dtype in ("fp32", "orig"):
        return x.float()
    if (
        dtype == "bfp4opt"
    ):  # bfp4 with the converter pre-rounding every group on the better of the exponents e-1, e, e+1 (a candidate converter change)
        return roundtrip(best_exponent_bfp4(x.float()), "bfp4")
    host = ttnn.from_torch(x.contiguous().to(torch.bfloat16), dtype=_TT[dtype], layout=ttnn.TILE_LAYOUT)
    return ttnn.to_torch(host).float()


def _dense(w: torch.Tensor, dtype: str) -> torch.Tensor:  # checkpoint [out, in] -> device [in, out] -> back
    return roundtrip(w.t(), dtype).t().contiguous().to(w.dtype)


def _experts_gate_up(
    w: torch.Tensor, dtype: str
) -> torch.Tensor:  # [n, 2I, H]: gate rows [0, I), up rows [I, 2I); device [H, I] each
    n, two_i, _ = w.shape
    i = two_i // 2
    out = torch.empty_like(w)
    for e in range(n):
        out[e, :i] = roundtrip(w[e, :i].t(), dtype).t().to(w.dtype)
        out[e, i:] = roundtrip(w[e, i:].t(), dtype).t().to(w.dtype)
    return out


def _experts_down(w: torch.Tensor, dtype: str) -> torch.Tensor:  # [n, H, I]; device [I, H]
    out = torch.empty_like(w)
    for e in range(w.shape[0]):
        out[e] = roundtrip(w[e].t(), dtype).t().to(w.dtype)
    return out


class QuantSource:
    """``base`` tensor source with the families in ``dtypes`` replaced by their dequantized value (see module docstring)."""

    def __init__(self, base, dtypes: dict[str, str]):
        self.base, self.dtypes = base, dict(dtypes)

    def __getattr__(self, item):
        return getattr(self.base, item)

    def _dtype(self, name):
        fam = family(name)
        return fam, self.dtypes.get(fam)

    def tensor(self, name: str) -> torch.Tensor:
        w = self.base.tensor(name)
        fam, dt = self._dtype(name)
        if dt is None or fam == "experts":
            return w
        if fam in ("router", "hc", "ple") or dt == "bf16":
            return roundtrip(w, "bf16").to(w.dtype)
        return _dense(w, dt)

    def tensor_slice(self, name: str, selection) -> torch.Tensor:
        w = self.base.tensor_slice(name, selection)
        fam, dt = self._dtype(name)
        if (
            fam == "experts"
        ):  # ``experts_gu`` / ``experts_dn`` override the dtype of the gate/up or the down matrices only
            dt = self.dtypes.get("experts_gu" if name.endswith("gate_up_proj") else "experts_dn", dt)
        if fam != "experts" or dt is None:
            return w
        if w.dim() == 2:  # one expert squeezed by the caller never reaches here; keep the batched form
            w = w.unsqueeze(0)
        return (_experts_gate_up if name.endswith("gate_up_proj") else _experts_down)(w, dt)

    def tensor_rows(self, name: str, indices: torch.Tensor) -> torch.Tensor:
        return self.base.tensor_rows(name, indices)


def device_source(base, only=None, **override):
    """The device number format for the families in ``only`` (default all of ``DEVICE_DTYPES``), with dtype overrides, e.g. ``experts='bfp8'``."""
    dt = {f: d for f, d in DEVICE_DTYPES.items() if only is None or f in only}
    dt.update(override)
    return QuantSource(base, dt)
