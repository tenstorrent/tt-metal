# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in weight override for Kimi-K3.1 prefill: chosen layers take GPTQ'd tensors instead of the checkpoint's.

Off unless K3_WEIGHT_OVERRIDE_DIR is set (production: every hook below is one module-global check). The directory is
the GPTQ tools' pipeline output (tt-blaze `tools/k31_gptq/pipeline.py --out`), read as is:

    <dir>/layer_LL/DONE                       the layer is complete (only layers with it are overridden)
    <dir>/layer_LL/carriers.safetensors       bf16 carriers on their grid, HF [out, in], keyed by checkpoint name
    <dir>/layer_LL/carriers_alt.safetensors   "<...>.b_proj.weight:joint": KDA b_proj on prefill's block grouping
    <dir>/layer_LL/carriers_folded.safetensors  routed_expert_up_proj with routed_expert_norm folded in (on the grid)
    <dir>/layer_LL/experts/shard_*.safetensors  routed experts w1 / w3 / w2 (bf4 grid), by checkpoint name: a bf16
                                carrier (HF [out, in]) or packed bf4 (`<key>:exp` uint8 [in, out/16], the canonical block
                                exponent, + `<key>:bf4` uint8 [in, out/2], value 2j in the low nibble, sign << 3 | m)

Keys may carry any root ("language_model.model.", "model."): a tensor is matched by `layers.L.<rest>`.

The directory may instead be a PACKED GPTQ checkpoint (format "k31-gptq-packed/1", tt-blaze `tools/k31_gptq/ckpt.py`;
recognised by its <dir>/manifest.json), an overlay on the base checkpoint:

    <dir>/manifest.json                       {"format": "k31-gptq-packed/1", "base": ..., "layers": [...]}
    <dir>/layer_LL/manifest.json              one record per dense tensor: key, hf name/shape, variant, fmt, layout
    <dir>/layer_LL/dense.safetensors          "<hf>:<variant>:exp" (uint8 [..., K, N/16], canonical block exponent) +
                                              "<hf>:<variant>:codes" (bf8 uint8 [..., K, N]; bf4 [..., K, N/2]) in the
                                              tensor's block layout: T (= HF transposed), kv_b1 [96, 128, 512] (per head
                                              the HF nope rows, blocks along kv_lora), kv_b2 [96, 512, 128] (per head
                                              the HF v rows transposed), kda_b_prefill [7168, 128] (b_proj
                                              transposed, each TP rank's 24 heads padded to 32: prefill's grouping)
    <dir>/layer_LL/experts/shard_*.safetensors  as above (packed bf4)

Every layer with a layer_LL/manifest.json is overridden (no DONE file). Each HF tensor is rebuilt from its codes exactly
(bf4/bf8 values are bf16 values); MLA kv_b_proj and o_proj take the bf8 variant (production) unless
K3_WEIGHT_OVERRIDE_MLA_BF4=1; KDA b_proj takes the joint variant (the only one shipped). No tensor of a packed
checkpoint is folded (the gammas are the checkpoint's own norms, applied by prefill at run time).

By default (K3_WEIGHT_OVERRIDE_GRIDS=prefill) a packed dense tensor replaces the checkpoint's only where its grid IS
prefill's own format (record fmt == prefill_dtype, no Round4): the checkpoint's grids are decode's, and where decode is
coarser (MLA q_a / kv_a / g_proj / q_b and the layer-0 MLP gate / up at bf4, KDA g / b / f_a / f_b / o and the KDA-layer
latent down / up and shared gate / up / down on Round4, indexer weights_proj at bf8 vs prefill's bf16) prefill keeps its
stock build, as main does (user, 12-02). Routed experts are bf4 in both and always come from the checkpoint.
K3_WEIGHT_OVERRIDE_GRIDS=checkpoint loads every packed dense tensor (decode's grids in prefill).

    K3_WEIGHT_OVERRIDE_DIR      the directory above
    K3_WEIGHT_OVERRIDE_GRIDS    packed checkpoints only: "prefill" (default: a dense tensor only where its grid is
                                prefill's format) or "checkpoint" (every packed dense tensor)
    K3_WEIGHT_OVERRIDE_LAYERS   comma list of layers to override (default: every layer_LL with DONE); each must have DONE
    K3_WEIGHT_OVERRIDE_VERIFY   "1": check that every bf4 / bf8 conversion made while an overridden layer is built is the
                                identity on its input (no re-rounding), and log a per-layer tally at exit
    K3_WEIGHT_OVERRIDE_VERIFY_OUT   also write that tally (json) here
    K3_WEIGHT_OVERRIDE_FOLDED   "1": the unit-gamma rule (GPTQ tools RESULTS.md, G4): every tensor of carriers_folded
                                (GPTQ'd in decode's folded space) replaces its unfolded carrier, and each norm whose
                                consumers are all among them is set to ones - MLA input_layernorm and q_a_layernorm, the MoE
                                post_attention_layernorm (the router then becomes bf16(fp32 gamma x fp32 W)) and
                                routed_expert_norm; the indexer's run-time scale drops n_heads^-0.5 (already in the
                                folded weights_proj). Retired from G6 (user decision 11-27: unfolded GPTQ); kept for decode-space experiments. Off:
                                carriers_folded is ignored.

How a layer is overridden (so no stale tensorbin can stand in for a carrier):
* every read of the dequantized checkpoint for that layer (`weights.load_tensors`, the KDA loader, the bf8 routed
  expert reader) returns the carrier where the override has one, the checkpoint's tensor otherwise;
* the layer is built from that state dict with the TTNN weight cache bypassed (`TtKimiK3Transformer` passes no
  `weight_cache_path` for it), so nothing is read from or written to the cache for it;
* its routed experts are laid out from the carrier shards (bf4, or bf8 where K3_ACC_ROUTED_BF8 covers the layer: the
  same values), not from TtMoe's bf4 cache;
* KDA b_proj takes the ":joint" copy (prefill packs 16 consecutive heads of a TP rank per block; the per-element copy
  would be re-rounded). Everything else comes from carriers.safetensors, the UNFOLDED GPTQ output (user decision 11-27:
  no pre-folded tensors): prefill applies input_layernorm, q_a_layernorm and post_attention_layernorm at run time, so
  those consumers load exactly. carriers_folded is ignored (and a layer whose carriers_folded holds a tensor that
  carriers.safetensors lacks is refused: decode-space output).

Inexact by design in prefill (logged, not refused): KDA f_b_proj (prefill multiplies it by exp(A_log) and rounds to bf16
on device after loading it exactly); routed_expert_up_proj (moe_tail folds routed_expert_norm into it on the host in fp32
and packs bf16 under K3_ACC_BF16_WEIGHTS / bf8 in production: measured on teacher Grams, the re-round alone is 56.5 dB
(bf16) / 43.8 dB (bf8) at the latent-up output; applying the norm at run time needs a moe_tail kernel change).
"""

from __future__ import annotations

import atexit
import os
import re
import threading
from pathlib import Path

import torch
from loguru import logger

_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)$")
JOINT = ":joint"
LATENT_UP = "block_sparse_moe.routed_expert_up_proj.weight"
LATENT_NORM = "block_sparse_moe.routed_expert_norm.weight"
INEXACT_IN_PREFILL = ("self_attn.f_b_proj.weight",)
ROUTER = "block_sparse_moe.gate.weight"
WEIGHTS_PROJ = "self_attn.indexer.weights_proj.weight"
# (unit-gamma rule) norm -> the consumers decode folds it into; it becomes ones when they are all folded carriers
FOLD_GROUPS = {
    "input_layernorm.weight": (
        "self_attn.q_a_proj.weight",
        "self_attn.kv_a_proj_with_mqa.weight",
        "self_attn.g_proj.weight",
        "self_attn.indexer.wk.weight",
        WEIGHTS_PROJ,
    ),
    "self_attn.q_a_layernorm.weight": ("self_attn.q_b_proj.weight", "self_attn.indexer.wq_b.weight"),
    "post_attention_layernorm.weight": (
        "block_sparse_moe.routed_expert_down_proj.weight",
        "block_sparse_moe.shared_experts.gate_proj.weight",
        "block_sparse_moe.shared_experts.up_proj.weight",
    ),
    LATENT_NORM: (LATENT_UP,),
}

OVERRIDE = None  # the active WeightOverride, None in production
_INIT = False


def active():
    """The active override (K3_WEIGHT_OVERRIDE_DIR set), else None."""
    global OVERRIDE, _INIT
    if not _INIT:
        _INIT = True
        root = os.environ.get("K3_WEIGHT_OVERRIDE_DIR")
        if root:
            OVERRIDE = WeightOverride(Path(root))
    return OVERRIDE


def unpack_bf4(exp: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
    """Packed bf4 (the GPTQ tools' pack.py) -> float32 [K, N]: value = (-1)^s m 2^(e - 129) per 16-value block of N."""
    c = torch.stack([codes & 0xF, codes >> 4], -1).reshape(codes.shape[0], -1)
    e = exp.to(torch.int32)
    if bool(((e <= 2) & (e > 0)).any()):  # (a subnormal block scale: the slow exact path)
        mag = (c & 0x7).to(torch.float64)
        shift = e.to(torch.int64).repeat_interleave(16, dim=-1)[..., : c.shape[-1]] - 129
        v = mag * torch.pow(torch.tensor(2.0, dtype=torch.float64), shift.to(torch.float64))
        return torch.where((c >> 3) != 0, -v, v).to(torch.float32)
    # 2^(e - 129) built from its float32 bits (exponent field e - 2), once per block; m <= 7 times it is exact
    scale = ((e - 2).clamp(min=0) << 23).view(torch.float32).repeat_interleave(16, dim=-1)[..., : c.shape[-1]]
    v = (c & 0x7).to(torch.float32) * scale
    return torch.where((c >> 3) != 0, -v, v)


PACKED_FORMAT = "k31-gptq-packed/1"
MLA_HEADS = 96
_GRID_ORDER = {"bf4": 0, "bf8": 1, "bf16": 2}  # (coarse to fine)


def coarser_than_prefill(rec: dict) -> bool:
    """A packed record whose grid is coarser than prefill's own format for that tensor: bf4 where prefill builds bf8,
    bf8 where prefill keeps bf16, or decode's Round4 (5 significant bits) anywhere."""
    pre = str(rec["prefill_dtype"]).split()[0]
    return bool(rec.get("round4")) or _GRID_ORDER[rec["fmt"]] < _GRID_ORDER.get(pre, _GRID_ORDER["bf16"])
KDA_PREFILL_TP, KDA_HEADS_PER_RANK = 4, 24  # (the joint b_proj grouping; prefill packs each rank's heads padded to 32)


def unpack_bfp(exp: torch.Tensor, codes: torch.Tensor, fmt: str) -> torch.Tensor:
    """Packed bf8 / bf4 (ckpt.py, any leading dims) -> float32 [..., K, N], exactly: value = (-1)^s m 2^(e - 126 - W)
    per 16-value block of N, W = 7 (bf8) / 3 (bf4)."""
    w = 7 if fmt == "bf8" else 3
    c = codes.to(torch.int32)
    if fmt == "bf4":
        c = torch.stack([c & 0xF, c >> 4], -1).reshape(*c.shape[:-1], -1)
    e = exp.to(torch.int32)
    n = c.shape[-1]
    if bool(((e > 0) & (e < w)).any()):  # (a block scale 2^(e - 126 - W) below float32's normal range: slow exact path)
        mag = (c & ((1 << w) - 1)).to(torch.float64)
        shift = e.to(torch.int64).repeat_interleave(16, dim=-1)[..., :n] - (126 + w)
        v = torch.ldexp(mag, shift.to(torch.float64))
        return torch.where((c >> w) != 0, -v, v).to(torch.float32)
    # 2^(e - 126 - W) from its float32 bits (exponent field e + 1 - W), once per block; m < 2^W times it is exact
    scale = ((e + 1 - w).clamp(min=0) << 23).view(torch.float32).repeat_interleave(16, dim=-1)[..., :n]
    v = (c & ((1 << w) - 1)).to(torch.float32) * scale
    return torch.where((c >> w) != 0, -v, v)


def packed_hf(rec: dict, block: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """One packed record's float32 block layout -> its HF [out, in] tensor (kv_b parts fill their half of `out`)."""
    lay = rec["layout"]
    if lay == "T":
        return block.T.contiguous()
    if lay == "kda_b_prefill":  # [K, TP * 32] -> drop each rank's pads -> [K, H] -> [H, K]
        k = block.shape[0]
        return block.reshape(k, KDA_PREFILL_TP, 32)[:, :, :KDA_HEADS_PER_RANK].reshape(k, -1).T.contiguous()
    if out is None:
        out = torch.zeros(rec["hf_shape"], dtype=torch.float32)
    heads = out.reshape(MLA_HEADS, 256, -1)
    if lay == "kv_b1":  # [96, 128 nope, 512 kv_lora] = the HF rows as they are
        heads[:, :128, :] = block
    elif lay == "kv_b2":  # [96, 512, 128 v] = the HF v rows transposed
        heads[:, 128:, :] = block.transpose(1, 2)
    else:
        raise ValueError(f"{rec['key']}: unknown layout {lay}")
    return out


def split_key(key: str):
    """(layer, layer-relative name) of a checkpoint key, or None for a non-layer key."""
    m = _LAYER_RE.search(key)
    return (int(m.group(1)), m.group(2)) if m else None


def lookup(key: str):
    """The override's tensor for this full checkpoint key, or None (no override, other layer, or not overridden)."""
    ov = active()
    if ov is None:
        return None
    parts = split_key(key)
    return None if parts is None else ov.tensor(*parts)


def weights_proj_prescaled(layer_idx: int) -> bool:
    """Whether this layer's indexer weights_proj already carries n_heads^-0.5 (a folded carrier, unit-gamma rule): the
    indexer then scales it by head_dim^-0.5 alone (not a power of two: one bf16 rounding, inexact by design)."""
    ov = active()
    return ov is not None and ov.folded and int(layer_idx) in ov.layers and WEIGHTS_PROJ in ov.dense(int(layer_idx))


def has_layer(layer_idx: int) -> bool:
    ov = active()
    return ov is not None and int(layer_idx) in ov.layers


class WeightOverride:
    def __init__(self, root: Path):
        import json

        self.root = root
        man = root / "manifest.json"
        self.packed = man.is_file() and json.loads(man.read_text()).get("format") == PACKED_FORMAT
        if man.is_file() and not self.packed:
            raise ValueError(f"{man}: format {json.loads(man.read_text()).get('format')}, expected {PACKED_FORMAT}")
        mark = "layer_*/manifest.json" if self.packed else "layer_*/DONE"
        done = {int(p.parent.name.split("_")[1]) for p in root.glob(mark)}
        want = [x.strip() for x in os.environ.get("K3_WEIGHT_OVERRIDE_LAYERS", "").split(",") if x.strip()]
        if want:
            layers = {int(x) for x in want}
            missing = sorted(layers - done)
            assert not missing, f"K3_WEIGHT_OVERRIDE_LAYERS {missing} have no DONE in {root}"
        else:
            layers = done
        self.layers = layers
        self.verify = os.environ.get("K3_WEIGHT_OVERRIDE_VERIFY", "") not in ("", "0")
        self.folded = os.environ.get("K3_WEIGHT_OVERRIDE_FOLDED", "") not in ("", "0")
        if self.packed and self.folded:
            raise ValueError("a packed checkpoint is unfolded: K3_WEIGHT_OVERRIDE_FOLDED does not apply")
        self.mla_fmt = "bf4" if os.environ.get("K3_WEIGHT_OVERRIDE_MLA_BF4", "") not in ("", "0") else "bf8"
        self.grids = os.environ.get("K3_WEIGHT_OVERRIDE_GRIDS", "prefill")
        if self.grids not in ("prefill", "checkpoint"):
            raise ValueError(f"K3_WEIGHT_OVERRIDE_GRIDS={self.grids!r}: prefill or checkpoint")
        self.checkpoint = None  # (the dequantized checkpoint: the runtime sets it; the folded router reads it)
        self._dense: dict = {}  # layer -> {rel name: bf16 tensor}
        self._experts: dict = {}  # layer -> {rel name: shard path}
        self._lock = threading.Lock()
        self.tally: dict = {}  # layer -> {"exact": n, "inexact": [(what, shape, n differing)]}
        self.building = None  # the layer being built (verify)
        logger.warning(
            f"K3_WEIGHT_OVERRIDE: layers {sorted(layers)} from {root} (verify {self.verify}, folded {self.folded}, "
            f"grids {self.grids if self.packed else 'n/a'})"
        )

    def _layer_dir(self, layer: int) -> Path:
        return self.root / f"layer_{layer:02d}"

    def dense(self, layer: int) -> dict:
        """Every non-expert carrier of an override layer, by layer-relative name (as the checkpoint names it)."""
        from safetensors import safe_open

        with self._lock:
            got = self._dense.get(layer)
            if got is not None:
                return got
            if self.packed:
                got = self._dense[layer] = self._packed_dense(layer)
                return got
            got, folded = {}, set()
            d = self._layer_dir(layer)
            for f in ("carriers", "carriers_alt", "carriers_folded"):  # (later files win: joint b_proj, folded up)
                path = d / f"{f}.safetensors"
                if not path.is_file():
                    continue
                with safe_open(str(path), framework="pt", device="cpu") as h:
                    for k in h.keys():
                        parts = split_key(k)
                        assert parts and parts[0] == layer, f"{path}: key {k} is not layer {layer}'s"
                        rel = parts[1]
                        if f == "carriers_alt":
                            if not rel.endswith(JOINT):  # (bf4 alternates of MLA o_proj / kv_b: not used here)
                                continue
                            rel = rel[: -len(JOINT)]  # (b_proj on prefill's grouping replaces the per-element copy)
                        elif f == "carriers_folded":
                            if not self.folded:  # (folded-space copies: the unit-gamma mode only)
                                continue
                            folded.add(rel)
                        got[rel] = h.get_tensor(k)
            # Decode-space GPTQ output (the tools' default) keeps the decode-folded tensors ONLY in carriers_folded; the
            # default mode would load the checkpoint's for them (stock weights): refuse.
            path = d / "carriers_folded.safetensors"
            if not self.folded and path.is_file():
                with safe_open(str(path), framework="pt", device="cpu") as h:
                    only = sorted(split_key(k)[1] for k in h.keys() if split_key(k)[1] not in got)
                assert not only, (
                    f"layer {layer}: {only} are only in carriers_folded (decode-space GPTQ): "
                    f"set K3_WEIGHT_OVERRIDE_FOLDED=1 to load them"
                )
            # A folded consumer already holds its norm, which prefill applies again: give each fully folded norm ones.
            for norm, consumers in FOLD_GROUPS.items():
                have = [c for c in consumers if c in folded]
                if not have:
                    continue
                assert len(have) == len(consumers), f"layer {layer}: {norm} folded into {have}, not all of {consumers}"
                got[norm] = torch.ones(got[have[0]].shape[1], dtype=torch.bfloat16)
                if norm == "post_attention_layernorm.weight":
                    got[ROUTER] = self._folded_router(layer)
            if WEIGHTS_PROJ in folded:
                logger.warning(
                    f"K3_WEIGHT_OVERRIDE: layer {layer} weights_proj folded: scaled by head_dim^-0.5 (inexact)"
                )
            if LATENT_UP in got and LATENT_UP not in folded:
                logger.warning(
                    f"K3_WEIGHT_OVERRIDE: layer {layer} latent up has no folded carrier (prefill re-rounds it)"
                )
            for rel in INEXACT_IN_PREFILL:
                if rel in got:
                    logger.warning(f"K3_WEIGHT_OVERRIDE: layer {layer} {rel} is folded on device (inexact by design)")
            self._dense[layer] = got
            logger.warning(f"K3_WEIGHT_OVERRIDE: layer {layer}: {len(got)} dense tensors")
            return got

    def _packed_dense(self, layer: int) -> dict:
        """A packed checkpoint layer's dense tensors, HF [out, in] bf16 by layer-relative name, rebuilt exactly."""
        import json

        from safetensors import safe_open

        d = self._layer_dir(layer)
        man = json.loads((d / "manifest.json").read_text())
        if man["format"] != PACKED_FORMAT or man["layer"] != layer:
            raise ValueError(f"{d}: format {man['format']} layer {man['layer']}")
        recs = man["dense"]["tensors"]
        fmts: dict = {}
        for r in recs:
            fmts.setdefault(r["hf"], set()).add(r["fmt"])
        multi = {k for k, s in fmts.items() if len(s) > 1}  # (MLA kv_b_proj / o_proj in bf8 and bf4: take mla_fmt)
        got: dict = {}
        stock: set = set()  # (coarser than prefill's format: left to prefill's own build)
        with safe_open(str(d / "dense.safetensors"), framework="pt", device="cpu") as h:
            for r in recs:
                if r["hf"] in multi and r["fmt"] != self.mla_fmt:
                    continue
                parts = split_key(r["hf"])
                assert parts and parts[0] == layer, f"{d}: key {r['hf']} is not layer {layer}'s"
                rel = parts[1]
                if self.grids == "prefill" and coarser_than_prefill(r):
                    stock.add(rel)
                    continue
                block = unpack_bfp(h.get_tensor(r["key"] + ":exp"), h.get_tensor(r["key"] + ":codes"), r["fmt"])
                assert list(block.shape) == r["block_shape"], f"{r['key']}: block shape {list(block.shape)}"
                got[rel] = packed_hf(r, block, got.get(rel) if r["layout"] in ("kv_b1", "kv_b2") else None)
        for rel, v in got.items():
            b = v.to(torch.bfloat16)
            assert torch.equal(b.float(), v), f"layer {layer} {rel}: not exact in bf16"
            got[rel] = b
        if LATENT_UP in got:
            logger.warning(f"K3_WEIGHT_OVERRIDE: layer {layer} latent up: moe_tail folds its norm (re-rounds)")
        for rel in INEXACT_IN_PREFILL:
            if rel in got:
                logger.warning(f"K3_WEIGHT_OVERRIDE: layer {layer} {rel} is folded on device (inexact by design)")
        logger.warning(
            f"K3_WEIGHT_OVERRIDE: layer {layer}: {len(got)} dense tensors (packed, MLA {self.mla_fmt}, grids "
            f"{self.grids}); {len(stock)} left stock (coarser than prefill's format): {sorted(stock)}"
        )
        return got

    def _folded_router(self, layer: int) -> torch.Tensor:
        """decode's router under the unit-gamma rule: bf16(fp32(post_attention_layernorm) x fp32(W)), W [E, hidden]."""
        import json

        from safetensors import safe_open

        assert self.checkpoint is not None, "K3_WEIGHT_OVERRIDE_FOLDED: the runtime sets the checkpoint first"
        ckpt = Path(self.checkpoint)
        wm = json.loads((ckpt / "model.safetensors.index.json").read_text())["weight_map"]
        root = "language_model.model." if any(k.startswith("language_model.model.") for k in wm) else "model."
        p = f"{root}layers.{layer}."

        def get(rel):
            with safe_open(str(ckpt / wm[p + rel]), framework="pt", device="cpu") as h:
                return h.get_tensor(p + rel)

        gamma = get("post_attention_layernorm.weight").float()
        return (get(ROUTER).float() * gamma[None, :]).to(torch.bfloat16)

    def expert_index(self, layer: int) -> dict:
        """{layer-relative expert key: (shard file, full key, packed)} of an override layer (empty without shards)."""
        from safetensors import safe_open

        with self._lock:
            got = self._experts.get(layer)
            if got is not None:
                return got
            got = {}
            for path in sorted((self._layer_dir(layer) / "experts").glob("shard_*.safetensors")):
                with safe_open(str(path), framework="pt", device="cpu") as h:
                    for k in h.keys():
                        parts = split_key(k)
                        assert parts and parts[0] == layer, f"{path}: key {k} is not layer {layer}'s"
                        rel = parts[1]
                        if rel.endswith(":bf4"):  # (packed bf4: the codes; ":exp" is their exponents)
                            got[rel[: -len(":bf4")]] = (path, k[: -len(":bf4")], True)
                        elif not rel.endswith(":exp"):
                            got[rel] = (path, k, False)  # (a bf16 carrier, HF [out, in])
            self._experts[layer] = got
            if got:
                logger.warning(f"K3_WEIGHT_OVERRIDE: layer {layer}: {len(got)} routed expert tensors")
            return got

    def has_experts(self, layer: int) -> bool:
        return int(layer) in self.layers and bool(self.expert_index(int(layer)))

    def tensor(self, layer: int, rel: str):
        if layer not in self.layers:
            return None
        if rel.startswith("block_sparse_moe.experts."):
            hit = self.expert_index(layer).get(rel)
            if hit is None:
                return None
            from safetensors import safe_open

            path, key, packed = hit
            with safe_open(str(path), framework="pt", device="cpu") as h:
                if not packed:
                    return h.get_tensor(key)
                # (packed: logical [in, out] -> HF [out, in]; exact)
                return unpack_bfp(h.get_tensor(key + ":exp"), h.get_tensor(key + ":bf4"), "bf4").T
        return self.dense(layer).get(rel)

    # --- verification (K3_WEIGHT_OVERRIDE_VERIFY) ---

    def check(self, what: str, x: torch.Tensor, dtype) -> None:
        """Record whether packing `x` to `dtype` (bfloat4_b / bfloat8_b, TILE) is the identity: the host packer's round
        trip, ttnn's own code. Called on the host tensor a module hands the packer, in the layout it hands it."""
        import ttnn

        if not self.verify or self.building is None or dtype not in (ttnn.bfloat4_b, ttnn.bfloat8_b):
            return
        src = x.detach().float().contiguous()
        t = self.tally.setdefault(self.building, {"exact": 0, "inexact": [], "unchecked": []})
        if src.dim() < 2 or src.shape[-1] % 32 or src.shape[-2] % 32:
            t["unchecked"].append((what, tuple(src.shape)))  # (tile padding on the device side: not modelled here)
            return
        pack = _ORIG.get("from_torch", ttnn.from_torch)
        back = ttnn.to_torch(pack(src.reshape(-1, src.shape[-1]), dtype=dtype, layout=ttnn.TILE_LAYOUT))
        back = back.float().reshape(src.shape)
        n = int((back != src).sum())
        if n == 0:
            t["exact"] += 1
        else:
            t["inexact"].append((what, tuple(src.shape), str(dtype).split(".")[-1], n))

    def verify_report(self) -> dict:
        return {
            layer: {"exact": t["exact"], "inexact": t["inexact"], "unchecked": t["unchecked"]}
            for layer, t in sorted(self.tally.items(), key=lambda kv: str(kv[0]))
        }


def _report_at_exit():
    """K3_WEIGHT_OVERRIDE_VERIFY: log the tally (the MoE weights are made at the first forward, so this runs at exit) and
    write it to K3_WEIGHT_OVERRIDE_VERIFY_OUT when that is set."""
    ov = OVERRIDE
    if ov is None or not ov.verify:
        return
    rep = ov.verify_report()
    for layer, t in rep.items():
        logger.warning(
            f"K3_WEIGHT_OVERRIDE_VERIFY layer {layer}: {t['exact']} bf4/bf8 conversions exact, "
            f"{len(t['inexact'])} re-rounded {t['inexact']}, {len(t['unchecked'])} unchecked {t['unchecked']}"
        )
    out = os.environ.get("K3_WEIGHT_OVERRIDE_VERIFY_OUT")
    if out:
        import json

        Path(out).write_text(json.dumps({str(k): v for k, v in rep.items()}, indent=1))


atexit.register(_report_at_exit)


class building:
    """`with weight_override.building(layer):` - bf4/bf8 conversions inside are checked (K3_WEIGHT_OVERRIDE_VERIFY)."""

    def __init__(self, layer):
        self.layer = layer

    def __enter__(self):
        ov = active()
        self.prev = None
        if ov is not None and ov.verify and has_layer(self.layer):
            self.prev, ov.building = ov.building, self.layer
            _patch_converters()
        return self

    def __exit__(self, *exc):
        ov = active()
        if ov is not None and ov.verify and has_layer(self.layer):
            ov.building = self.prev


_PATCHED = False
_ORIG: dict = {}  # the unpatched converters (check() packs with these)


def _patch_converters():
    """Route ttnn.from_torch / ttnn.as_tensor through `check` while a layer is being built (verify mode only)."""
    global _PATCHED
    if _PATCHED:
        return
    import ttnn

    _PATCHED = True
    orig_from, orig_as = ttnn.from_torch, ttnn.as_tensor
    _ORIG.update(from_torch=orig_from, as_tensor=orig_as)

    def from_torch(tensor, *args, **kwargs):
        ov = active()
        if ov is not None and ov.building is not None and isinstance(tensor, torch.Tensor):
            ov.check("from_torch", tensor, kwargs.get("dtype", args[0] if args else None))
        return orig_from(tensor, *args, **kwargs)

    def as_tensor(tensor, *args, **kwargs):
        ov = active()
        if ov is not None and ov.building is not None and isinstance(tensor, torch.Tensor):
            ov.check(f"as_tensor {kwargs.get('cache_file_name', '')}", tensor, kwargs.get("dtype"))
        return orig_as(tensor, *args, **kwargs)

    ttnn.from_torch, ttnn.as_tensor = from_torch, as_tensor
