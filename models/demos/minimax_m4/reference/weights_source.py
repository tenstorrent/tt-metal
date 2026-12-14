# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M4 WEIGHTS SEAM: synthetic (seed 51) or the real checkpoint, chosen by env, with the same test bodies.

Mode (weights_mode()):
  M4_WEIGHTS=synthetic|real   explicit;
  otherwise HF_MODEL set      -> real (as M3's tests do);
  otherwise                   -> synthetic.
Synthetic: M4_SEED (default 51), M4_SYNTHETIC_DISTINCT_EXPERTS (0 = all 384; expert e reuses e % N), routed experts
from the node-local expert bank (tt/expert_bank.py) for the layers asked for. Bit-identical to decode's generator.
Real: HF_MODEL = the checkpoint directory. A missing path SKIPS (tests) via require_weights(); the loader itself
(RealM4Weights) is a stub until the checkpoint and its key map arrive (release day).

Every weights object has the SyntheticM4Weights interface the layers and the reference use:
  attention(l) -> {q, kv, o, input_gain, q_gain, kv_gain}; indexer(l) -> {key, query, pool_query, q_norm, k_norm};
  ffn_gamma(l); ffn_expert(l, prefix in {"", "shared_", "routed_"}, e) -> (gate [H,W], up [H,W], down [W,H]);
  router(l) -> ([H,E], bias [E]); embedding(); final_norm(); lm_head().
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import torch

from models.demos.minimax_m4.reference.m4ref import M4Config, SyntheticM4Weights

# The M3 modules M4 reuses pick their prefill precision switches (minimax_m3/tt/compute_configs.py) from the M3 variant
# of $PREFILL_HF_MODEL / $HF_MODEL's config.json, which raises on an M4 checkpoint ("cannot tell which MiniMax-M3
# variant"). Every M4 run so far (synthetic: no checkpoint) got the default variant, so pin it: the checkpoint path then
# runs the same precision as the synthetic one. An explicit M3_MODEL_VARIANT still wins.
os.environ.setdefault("M3_MODEL_VARIANT", "MiniMax-M3")

SYNTHETIC, REAL = "synthetic", "real"
DEFAULT_SEED = 51


def weights_mode() -> str:
    m = os.environ.get("M4_WEIGHTS", "").strip().lower()
    if m:
        if m not in (SYNTHETIC, REAL):
            raise ValueError(f"M4_WEIGHTS must be '{SYNTHETIC}' or '{REAL}', got {m!r}")
        return m
    return REAL if os.environ.get("HF_MODEL") else SYNTHETIC


def synthetic_seed() -> int:
    return int(os.environ.get("M4_SEED", str(DEFAULT_SEED)))


def real_weights_path() -> Path | None:
    p = os.environ.get("HF_MODEL")
    return Path(p) if p else None


def real_weights_available() -> tuple[bool, str]:
    """(available, reason). Real mode needs HF_MODEL pointing at a directory with a config.json and safetensors."""
    p = real_weights_path()
    if p is None:
        return False, "HF_MODEL is not set"
    if not p.is_dir():
        return False, f"HF_MODEL={p} does not exist"
    if not (p / "config.json").exists() or not any(p.glob("*.safetensors")):
        return False, f"HF_MODEL={p} has no config.json + *.safetensors"
    return True, ""


def require_weights() -> str:
    """For tests: the mode, or pytest.skip when real weights were asked for but are not there."""
    mode = weights_mode()
    if mode == REAL:
        ok, why = real_weights_available()
        if not ok:
            import pytest

            pytest.skip(f"real-weights mode: {why}")
    return mode


def load_config(**overrides) -> M4Config:
    """The config for the active mode: the checkpoint's config.json in real mode, the in-tree one otherwise."""
    if weights_mode() == REAL and real_weights_path() is not None and (real_weights_path() / "config.json").exists():
        return M4Config.load(real_weights_path() / "config.json", **overrides)
    return M4Config.load(**overrides)


class QuantizedExperts:
    """Routed experts served after a host block-float round trip (bf4 / bf8) in TtRoutedExpert's [K, N] orientation:
    the equal-weights reference that separates weight quantization from kernel error. Wraps any weights object."""

    def __init__(self, base, quant: str):
        self.base, self.quant = base, quant

    def __getattr__(self, name):
        return getattr(self.base, name)

    @lru_cache(maxsize=4)
    def _q(self, layer: int, expert: int):
        from models.demos.minimax_m4.tt.expert_bank import _quantize

        return tuple(_quantize(t, self.quant) for t in self.base.ffn_expert(layer, "routed_", expert))

    def ffn_expert(self, layer: int, prefix: str, expert: int = 0):
        if prefix != "routed_":
            return self.base.ffn_expert(layer, prefix, expert)
        return self._q(layer, expert)


class RealM4Weights:
    """A checkpoint in the release format behind the SyntheticM4Weights interface (reports/1m/WEIGHTS_PLAN.md): the
    synthetic s51 checkpoint now, the real one on release day. Every key name, packing and dequantization goes
    through the vendored m4ref.keymap_dequant (the ONE release-day module, shared with decode); this class only
    maps its tensors onto the accessors the tt/ modules already use, in m4ref's logical orientation, as bf16
    (gains 1 + norm in fp32, as the synthetic path). The layouts the tt/ modules derive (latent_perm, index_perm,
    M3 MLP keys) do not change.
    """

    def __init__(self, cfg: M4Config, path: Path):
        from .m4ref.keymap_dequant import CheckpointReader

        self.cfg, self.path = cfg, Path(path)
        # M4_CKPT_ALLOW_PARTIAL=1 reads a checkpoint still being written (_INCOMPLETE present): only the layers whose
        # shards exist load; reading any other layer raises from the reader.
        self.reader = CheckpointReader(self.path, allow_partial=os.environ.get("M4_CKPT_ALLOW_PARTIAL") == "1")

    def _l(self, layer: int, name: str) -> torch.Tensor:
        return self.reader.layer(layer, name)

    def attention(self, layer):
        g = lambda n: 1 + self._l(layer, n).float()  # noqa: E731
        return {
            "q": self._l(layer, "q"),  # [128*256, H]
            "kv": self._l(layer, "shared_kv"),  # [256, H]
            "o": self._l(layer, "o"),  # [H, 128*192]
            "input_gain": g("attention_norm"),
            "q_gain": g("q_norm"),
            "kv_gain": g("k_norm"),
        }

    def indexer(self, layer):
        v = {n: self._l(layer, f"indexer.{n}") for n in ("query", "key", "pool_query", "q_norm", "k_norm")}
        v["pool_query"] = v["pool_query"] * 100  # the stored value is raw; consumers apply the x100 (bf16 op)
        return v

    def ffn_gamma(self, layer):
        return 1 + self._l(layer, "ffn_norm").float()

    def ffn_expert(self, layer, prefix, expert=0):
        return self.reader.ffn_expert(layer, prefix, expert)

    def router(self, layer):
        return self._l(layer, "router").T.contiguous(), self._l(layer, "router_bias")  # [H, E], [E]

    def embedding(self):
        return self.reader.edge("embedding")

    def final_norm(self):
        return self.reader.edge("final_norm")

    def lm_head(self):
        return self.reader.edge("lm_head")


def load_weights(
    cfg: M4Config,
    layers=(),
    *,
    expert_quant: str | None = None,
    banked: bool = True,
    stream=False,
    seed: int | None = None,
    root=None,
):
    """The weights object for the active mode.

    layers: MoE layers whose routed experts the caller will touch (synthetic: built into / read from the expert bank;
    ~84 GB per layer at N=0, use M4_SYNTHETIC_DISTINCT_EXPERTS or banked=False for small configs).
    expert_quant: "bf4"/"bf8" -> routed experts after the device's weight quantization (the kernel-gate reference).
    """
    mode = weights_mode()
    if mode == REAL:
        ok, why = real_weights_available()
        if not ok:
            raise FileNotFoundError(f"real-weights mode: {why}")
        w = RealM4Weights(cfg, real_weights_path())
        return QuantizedExperts(w, expert_quant) if expert_quant else w
    seed = synthetic_seed() if seed is None else seed
    if banked and any(cfg.is_moe(l) for l in layers):
        from models.demos.minimax_m4.tt.expert_bank import BankedSyntheticM4Weights

        kw = {"root": root} if root is not None else {}
        return BankedSyntheticM4Weights(cfg, seed=seed, layers=list(layers), quant=expert_quant, stream=stream, **kw)
    w = SyntheticM4Weights(cfg, seed=seed)
    n = int(os.environ.get("M4_SYNTHETIC_DISTINCT_EXPERTS", "0"))
    if n:
        w = _DistinctExperts(w, n)
    return QuantizedExperts(w, expert_quant) if expert_quant else w


class _DistinctExperts:
    """Unbanked synthetic weights with decode's distinct-experts rule (routed expert e reuses e % N's draws)."""

    def __init__(self, base, n: int):
        self.base, self.n = base, n

    def __getattr__(self, name):
        return getattr(self.base, name)

    def ffn_expert(self, layer: int, prefix: str, expert: int = 0):
        return self.base.ffn_expert(layer, prefix, expert % self.n if prefix == "routed_" else expert)


def fingerprint(t: torch.Tensor) -> tuple[float, float, float]:
    """(sum, sum of squares, first element) in fp64: a cheap identity check of a weight draw."""
    f = t.double().flatten()
    return (f.sum().item(), (f * f).sum().item(), f[0].item())
