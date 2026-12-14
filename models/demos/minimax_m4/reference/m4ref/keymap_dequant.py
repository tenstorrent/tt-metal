"""MiniMax-M4 checkpoint key map, packing and dequantization: the ONE release-day module.

The synthetic checkpoint (write_checkpoint.py) and every loader (m4ref, blaze decode, prefill) go
through this file. On release day only this file changes if the real checkpoint's key names,
quant formats or scale layouts differ from the guesses below. Torch + safetensors only.

Formats (guesses until the release; mirrored by shared/quant/m4quant/formats.py, the numpy
reference this module is tested against):
  * routed experts: MXFP4 (OCP MX v1.0). E2M1 codes, two per uint8 (even element in the low
    nibble, bit 3 = sign), one E8M0 scale (uint8, bias 127) per 32 elements along the HF 'in'
    axis. Keys ``<proj>.weight`` (uint8 [out, in/2]) and ``<proj>.weight_scale`` (uint8 [out, in/32]).
  * attention / indexer / shared-expert / dense linears: FP8 E4M3fn with an fp32 scale per
    128x128 block (DeepSeek/MiniMax style). Keys ``<proj>.weight`` (float8_e4m3fn [out, in]) and
    ``<proj>.weight_scale_inv`` (fp32 [out/128, in/128]); value = q * scale_inv.
  * norms, router, embeddings, LM head: bf16; the router correction bias: fp32.

Every dequantized tensor is returned as bf16 (exact for MXFP4; RNE of q*scale for FP8), so all
consumers see identical values.

Orientation: HF stores linears as [out, in]. ``routed_expert``/``ffn_expert`` return the m4ref
logical orientation (gate/up [H, W], down [W, H]), i.e. the transposes.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import torch

FORMAT_VERSION = 1  # bump on any change to keys/packing; it is part of every cache fingerprint
MX_BLOCK = 32
FP8_BLOCK = 128
FP8_MAX = 448.0

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)

# ------------------------------------------------------------------------------------------- keys
EDGE_KEYS = {
    "embedding": "model.embed_tokens.weight",
    "lm_head": "lm_head.weight",
    "final_norm": "model.norm.weight",
}

# m4ref logical name -> (HF suffix under model.layers.{L}., format)
_LAYER = {
    "q": ("self_attn.q_proj", "fp8"),
    "shared_kv": ("self_attn.kv_proj", "fp8"),
    "o": ("self_attn.o_proj", "fp8"),
    "attention_norm": ("input_layernorm", "bf16"),
    "ffn_norm": ("post_attention_layernorm", "bf16"),
    "q_norm": ("self_attn.q_norm", "bf16"),
    "k_norm": ("self_attn.k_norm", "bf16"),
}
_MOE = {
    "router": ("block_sparse_moe.gate", "bf16"),
    "router_bias": ("block_sparse_moe.e_score_correction_bias", "fp32"),
    "shared_gate": ("block_sparse_moe.shared_experts.gate_proj", "fp8"),
    "shared_up": ("block_sparse_moe.shared_experts.up_proj", "fp8"),
    "shared_down": ("block_sparse_moe.shared_experts.down_proj", "fp8"),
}
_DENSE = {
    "gate": ("mlp.gate_proj", "fp8"),
    "up": ("mlp.up_proj", "fp8"),
    "down": ("mlp.down_proj", "fp8"),
}
_INDEXER = {
    "query": ("self_attn.index_q_proj", "fp8"),
    "key": ("self_attn.index_k_proj", "fp8"),
    "pool_query": ("self_attn.index_pool_query", "bf16"),  # raw; consumers apply their x100
    "q_norm": ("self_attn.index_q_norm", "bf16"),
    "k_norm": ("self_attn.index_k_norm", "bf16"),
}
ROUTED_PROJ = {"gate": "w1", "down": "w2", "up": "w3"}


def _bare(suffix: str) -> str:
    """Key of a bf16/fp32 tensor: norms and the bias have no '.weight' for the bias only."""
    return suffix if suffix.endswith("bias") else f"{suffix}.weight"


def layer_entries(layer: int, is_moe: bool) -> dict[str, tuple[str, str]]:
    """m4ref name -> (HF base key, format) for the non-routed tensors of a layer (indexer as 'indexer.<n>')."""
    table = dict(_LAYER)
    table.update(_MOE if is_moe else _DENSE)
    out = {n: (f"model.layers.{layer}.{s}", f) for n, (s, f) in table.items()}
    out.update({f"indexer.{n}": (f"model.layers.{layer}.{s}", f) for n, (s, f) in _INDEXER.items()})
    return out


def routed_base(layer: int, expert: int, proj: str) -> str:
    return f"model.layers.{layer}.block_sparse_moe.experts.{expert}.{ROUTED_PROJ[proj]}"


def stored_keys(base: str, fmt: str) -> list[str]:
    if fmt == "fp8":
        return [f"{base}.weight", f"{base}.weight_scale_inv"]
    if fmt == "mxfp4":
        return [f"{base}.weight", f"{base}.weight_scale"]
    return [_bare(base)]


QUANTIZATION_CONFIG = {
    "quant_method": "tt_m4_synthetic",
    "format_version": FORMAT_VERSION,
    "routed_experts": {"format": "mxfp4", "block": MX_BLOCK, "scale": "e8m0", "axis": "in"},
    "linear": {"format": "float8_e4m3fn", "block": [FP8_BLOCK, FP8_BLOCK], "scale": "weight_scale_inv"},
    "bf16": ["norms", "router", "embed_tokens", "lm_head"],
}


# ------------------------------------------------------------------------------------------ MXFP4
def quant_mxfp4(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[out, in] float -> (codes uint8 [out, in/2], scales uint8 [out, in/32]). OCP MX v1.0, RNE.

    Same values as m4quant.formats.mxfp4_quant_kn on the transpose (blocks along 'in').
    bf16 input stays bf16 (scaling by a power of two is exact), anything else goes through fp32.
    """
    out_f, in_f = w.shape
    b = w.reshape(out_f, in_f // MX_BLOCK, MX_BLOCK)
    if b.dtype != torch.bfloat16:
        b = b.float()
    a = b.abs()
    amax = a.amax(-1).float()
    # floor(log2(amax)) exactly: frexp gives amax = m * 2^ex with m in [0.5, 1).
    _, ex = torch.frexp(torch.where(amax > 0, amax, torch.ones_like(amax)))
    e = (ex.to(torch.int32) - 1 - 2).clamp_(-127, 127)  # emax(E2M1) = 2
    a = a * torch.ldexp(torch.ones_like(amax), -e).to(a.dtype)[..., None]
    # E2M1 index, ties to the even index (0.25->0, 0.75->1.0, 1.25->1.0, 1.75->2, 2.5->2, 3.5->4, 5->4):
    # count of boundaries <= a, with the '>' boundaries nudged up one ulp.
    top = torch.tensor(9.0, dtype=a.dtype)
    up = [torch.nextafter(torch.tensor(t, dtype=a.dtype), top).item() for t in (0.25, 1.25, 2.5, 5.0)]
    bounds = torch.tensor([up[0], 0.75, up[1], 1.75, up[2], 3.5, up[3]], dtype=a.dtype)
    idx = torch.bucketize(a, bounds, right=True).to(torch.uint8)
    code = (idx | ((torch.signbit(b) & (idx > 0)).to(torch.uint8) << 3)).reshape(out_f, in_f)
    packed = code[:, 0::2] | (code[:, 1::2] << 4)
    return packed.contiguous(), (e + 127).to(torch.uint8).contiguous()


def dequant_mxfp4(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """(uint8 [out, in/2], uint8 [out, in/32]) -> bf16 [out, in] (exact)."""
    out_f = packed.shape[0]
    code = torch.stack((packed & 0xF, packed >> 4), -1).reshape(out_f, -1)
    e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])  # local: cache transforms hash this code
    mag = e2m1[(code & 7).long()]
    val = torch.where((code & 8) != 0, -mag, mag)
    e = scale.to(torch.int32) - 127
    val = val.reshape(out_f, -1, MX_BLOCK) * torch.ldexp(torch.ones(e.shape), e)[..., None]
    return val.reshape(out_f, -1).to(torch.bfloat16)


# -------------------------------------------------------------------------------------------- FP8
def _round_e4m3(x: torch.Tensor) -> torch.Tensor:
    """float64 -> nearest e4m3fn value (RNE, saturating, subnormal step 2^-9), still float64.

    torch's float64 -> float8 cast goes through float32 and double-rounds ties; this does not.
    """
    a = x.abs()
    _, ex = torch.frexp(torch.where(a > 0, a, torch.ones_like(a)))
    e = (ex - 1).clamp_(min=-6)
    step = torch.ldexp(torch.ones_like(a), e - 3)
    q = torch.round(a / step) * step  # torch.round is half-to-even
    return torch.sign(x) * q.clamp_(max=FP8_MAX)


def quant_fp8_block(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[out, in] float -> (float8_e4m3fn [out, in], fp32 scale_inv [out/128, in/128]).

    Same values as m4quant.formats.fp8_block_quant_kn (fp32 scale = amax/448, RNE, saturating).
    """
    o, i = w.shape
    b = w.double().reshape(o // FP8_BLOCK, FP8_BLOCK, i // FP8_BLOCK, FP8_BLOCK)
    amax = b.abs().amax(dim=(1, 3), keepdim=True)
    s = (amax / FP8_MAX).float().double()
    s = torch.where(s > 0, s, torch.ones_like(s))
    q = _round_e4m3(b / s).to(torch.float8_e4m3fn)  # exact: already on the e4m3 grid
    return q.reshape(o, i).contiguous(), s.reshape(o // FP8_BLOCK, i // FP8_BLOCK).float().contiguous()


def dequant_fp8_block(q: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    o, i = q.shape
    v = q.float().reshape(o // FP8_BLOCK, FP8_BLOCK, i // FP8_BLOCK, FP8_BLOCK)
    v = v * scale_inv.float()[:, None, :, None]
    return v.reshape(o, i).to(torch.bfloat16)


def quantize(base: str, fmt: str, w: torch.Tensor) -> dict[str, torch.Tensor]:
    """Logical bf16 tensor ([out, in] for linears) -> the stored tensors for ``base``."""
    if fmt == "fp8":
        q, s = quant_fp8_block(w)
        return {f"{base}.weight": q, f"{base}.weight_scale_inv": s}
    if fmt == "mxfp4":
        q, s = quant_mxfp4(w)
        return {f"{base}.weight": q, f"{base}.weight_scale": s}
    dtype = torch.float32 if fmt == "fp32" else torch.bfloat16
    return {_bare(base): w.to(dtype).contiguous()}


# ----------------------------------------------------------------------------------------- reader
class CheckpointReader:
    """Lazy, dequantizing view of an M4 checkpoint directory (config.json + safetensors index)."""

    def __init__(self, path: str | Path, *, allow_partial: bool = False):
        self.path = Path(path)
        if (self.path / "_INCOMPLETE").exists() and not allow_partial:
            raise ValueError(f"{self.path} is a partial checkpoint build (_INCOMPLETE present)")
        self.config = json.loads((self.path / "config.json").read_text())
        qc = self.config.get("quantization_config", {})
        if qc.get("quant_method") != QUANTIZATION_CONFIG["quant_method"] or qc.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"unsupported M4 checkpoint quantization_config: {qc}")
        self.weight_map = json.loads((self.path / "model.safetensors.index.json").read_text())["weight_map"]
        self.moe_layers = tuple(self.config["moe_layer_freq"])

    @lru_cache(maxsize=64)
    def _file(self, name: str):
        from safetensors import safe_open

        return safe_open(str(self.path / name), framework="pt")

    def raw(self, key: str) -> torch.Tensor:
        return self._file(self.weight_map[key]).get_tensor(key)

    def _load(self, base: str, fmt: str) -> torch.Tensor:
        if fmt == "fp8":
            return dequant_fp8_block(self.raw(f"{base}.weight"), self.raw(f"{base}.weight_scale_inv"))
        if fmt == "mxfp4":
            return dequant_mxfp4(self.raw(f"{base}.weight"), self.raw(f"{base}.weight_scale"))
        t = self.raw(_bare(base))
        return t if fmt == "fp32" else t.to(torch.bfloat16)

    def edge(self, name: str) -> torch.Tensor:
        return self.raw(EDGE_KEYS[name]).to(torch.bfloat16)

    def layer(self, layer: int, name: str) -> torch.Tensor:
        """A non-routed tensor in its stored orientation ([out, in] for linears), dequantized."""
        base, fmt = layer_entries(layer, bool(self.moe_layers[layer]))[name]
        return self._load(base, fmt)

    def ffn_expert(self, layer: int, prefix: str, expert: int = 0):
        """m4ref-logical (gate [H, W], up [H, W], down [W, H]) for prefix '', 'shared_' or 'routed_'."""
        if prefix == "routed_":
            g, u, d = (self._load(routed_base(layer, expert, p), "mxfp4") for p in ("gate", "up", "down"))
        else:
            g, u, d = (self.layer(layer, f"{prefix}{p}") for p in ("gate", "up", "down"))
        return g.T, u.T, d.T
