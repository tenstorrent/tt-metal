# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host (torch) reference of the DFlash 2 block drafter for zai-org/GLM-5.3 (``incoai/GLM-5.3-DFlash2``).

The same forward as ``models/autoports/zai_org_glm_5_3_flash/tt/dflash2_ref.py`` (the GLM-5.3-Flash drafter's reference,
bf16 rounding points, fp32 math), for the GLM-5.3 checkpoint, which differs from the Flash one in what it leaves to the
target (z-lab/dflash ``dflash/model.py``):

* no embedding, mask embedding or lm_head of its own: the block's rows are the TARGET's ``embed_tokens`` of
  ``[bonus, mask_token_id x K]`` and its logits the target's ``lm_head`` (raw logits, no softcap);
* every layer is a sliding-window layer (``sliding_window`` 2048, non-causal): block query ``q`` sees the keys with
  ``|q - key| < window`` (the context keys ``> q - window``);
* the taps are the target's residual stream after decoder layers ``dflash_config.target_layer_ids`` (HF
  ``hidden_states[layer + 1]``), concatenated in that order.

One step (positions absolute): ``ctx(taps, p0)`` writes the context K / V of positions ``p0 ..``; ``propose(bonus, c)``
runs the block ``[bonus, mask x 7]`` at ``c .. c + 7`` over the context ``< c`` and walks the candidate selector from
the bonus -> the 7 drafts. Greedy acceptance: the longest prefix of drafts equal to the target's argmax of the rows
before them; the committed tokens are those drafts and the target's token after them (the next bonus)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

import torch

BF16 = torch.bfloat16
HF_REPO = "incoai/GLM-5.3-DFlash2"
HF_REVISION = "8f02251dc71a9da2053dfc15bfa293fbee5579b0"


def drafter_dir(path: Optional[str] = None) -> Path:
    """The drafter's snapshot: ``path``, ``$GLM53_DFLASH2``, or the Hugging Face cache at :data:`HF_REVISION`."""
    import os

    path = path or os.environ.get("GLM53_DFLASH2")
    if path:
        return Path(path)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(HF_REPO, revision=HF_REVISION, local_files_only=True))


def rope_cos_sin(pos: torch.Tensor, theta: float, hd: int):
    """NeoX (rotate-half) cos / sin [n, hd] fp32 at absolute positions ``pos``."""
    half = hd // 2
    inv = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) / half))
    ang = pos.float()[:, None] * inv[None, :]
    return torch.cat([ang.cos(), ang.cos()], -1), torch.cat([ang.sin(), ang.sin()], -1)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], -1)


class DFlash2:
    """The drafter on the host. ``w``: HF-named weights (the drafter's) plus ``embed`` / ``lm_head`` (the target's)."""

    def __init__(self, cfg: dict, w: dict, max_seq: int = 1 << 16, window: Optional[int] = None):
        dc = cfg["dflash_config"]
        self.cfg = cfg
        self.H, self.L = cfg["hidden_size"], cfg["num_hidden_layers"]
        self.nh, self.nkv, self.hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        self.eps, self.theta = cfg["rms_norm_eps"], cfg["rope_parameters"]["rope_theta"]
        self.taps, self.mask_id = list(dc["target_layer_ids"]), dc["mask_token_id"]
        self.group, self.rank, self.top_k, self.K = (
            dc["conv_group_size"],
            dc["selector_rank"],
            dc["selector_top_k"],
            dc["block_size"] - 1,
        )
        self.ng = self.H // self.group
        if window is None and cfg.get("use_sliding_window"):
            window = cfg.get("sliding_window")
        self.window = window
        # fp32 copies of the bf16 weights (the reference's lin rounds its inputs to bf16 and accumulates in fp32)
        self.w = {k: v.to(BF16).float() for k, v in w.items()}
        self.Kc = torch.zeros(self.L, max_seq, self.nkv, self.hd)
        self.Vc = torch.zeros(self.L, max_seq, self.nkv, self.hd)

    @classmethod
    def load(cls, target_snapshot, path: Optional[str] = None, **kw) -> "DFlash2":
        from safetensors import safe_open

        from models.experimental.glm53.reference.checkpoint import load_tensors, shard_headers

        d = drafter_dir(path)
        cfg = json.loads((d / "config.json").read_text())
        with safe_open(str(d / "model.safetensors"), framework="pt", device="cpu") as f:
            w = {k: f.get_tensor(k) for k in f.keys()}
        t = load_tensors(
            target_snapshot, ["model.embed_tokens.weight", "lm_head.weight"], shard_headers(target_snapshot)
        )
        w["embed"], w["lm_head"] = t["model.embed_tokens.weight"], t["lm_head.weight"]
        return cls(cfg, w, **kw)

    # ---------------------------------------------------------------------------------------------------- pieces
    @staticmethod
    def lin(x: torch.Tensor, w: torch.Tensor, out=BF16) -> torch.Tensor:
        return (x.to(BF16).float() @ w.t()).to(out)

    def rms(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(BF16)
        return (w * y.float()).to(BF16)

    def conv(self, x: torch.Tensor, cf: torch.Tensor, side: int, base: torch.Tensor) -> torch.Tensor:
        """The grouped 2-tap dynamic conv: ``out[r] = c0[r] x[r] + c1[r] x[r - 1]`` (row 0 has no predecessor),
        ``c_t = base[side, t] + cf[:, side, t, group]``."""
        xf = x.float()
        xp = torch.cat([torch.zeros_like(xf[:1]), xf[:-1]], 0)
        o = side * 2 * self.ng
        out = torch.zeros_like(xf)
        for t, src in ((0, xf), (1, xp)):
            delta = cf[:, o + t * self.ng : o + (t + 1) * self.ng].float().repeat_interleave(self.group, dim=-1)
            out = out + (base[side, t][None, :] + delta) * src
        return out.to(BF16)

    def rope(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        cos, sin = rope_cos_sin(pos, self.theta, self.hd)
        xf = x.float()
        return (xf * cos[:, None, :] + rotate_half(xf) * sin[:, None, :]).to(BF16)

    def heads(self, x: torch.Tensor, n: int) -> torch.Tensor:
        return x.reshape(x.shape[0], n, self.hd)

    # ------------------------------------------------------------------------------------------------- the context
    def ctx(self, taps: torch.Tensor, p0: int) -> None:
        """``taps [n, n_taps, H]`` (or ``[n, n_taps * H]``) of positions ``p0 .. p0 + n - 1`` -> the context K / V."""
        w = self.w
        n = int(taps.shape[0])
        x = taps.to(BF16).reshape(n, len(self.taps) * self.H)
        nrm = self.rms(self.lin(x, w["fc.weight"]), w["hidden_norm.weight"])
        pos = torch.arange(p0, p0 + n)
        for i in range(self.L):
            a = f"layers.{i}.self_attn."
            k = self.rope(
                self.rms(self.heads(self.lin(nrm, w[a + "k_proj.weight"]), self.nkv), w[a + "k_norm.weight"]), pos
            )
            v = self.heads(self.lin(nrm, w[a + "v_proj.weight"]), self.nkv)
            self.Kc[i, p0 : p0 + n] = k.float()
            self.Vc[i, p0 : p0 + n] = v.float()

    # --------------------------------------------------------------------------------------------------- the block
    def block(self, bonus: int, q0: int, n_ctx: Optional[int] = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Rows ``[bonus, mask x K]`` at ``q0 .. q0 + K`` over the context ``< n_ctx`` (default ``q0``) and the block
        (non-causal) -> ``(hid [K + 1, H] bf16, logits [K + 1, V] fp32)``."""
        w, K = self.w, self.K
        n_ctx = q0 if n_ctx is None else n_ctx
        g = self.nh // self.nkv
        scale = 1.0 / math.sqrt(self.hd)
        ids = torch.tensor([bonus] + [self.mask_id] * K)
        h, res = w["embed"][ids].to(BF16), None
        pos = torch.arange(q0, q0 + K + 1)
        kpos = torch.cat([torch.arange(n_ctx), pos])
        visible = torch.ones(K + 1, n_ctx + K + 1, dtype=torch.bool)
        if self.window is not None:
            visible = (pos[:, None] - kpos[None, :]).abs() < self.window
        for i in range(self.L):
            p, a = f"layers.{i}.", f"layers.{i}.self_attn."
            res = h if res is None else (res.float() + h.float()).to(BF16)
            x = self.rms(res, w[p + "input_layernorm.weight"])
            cf = self.lin(x, w[p + "attention_conv.kernel_projection.weight"])
            x = self.conv(x, cf, 0, w[p + "attention_conv.base_kernel"])
            q = self.rope(
                self.rms(self.heads(self.lin(x, w[a + "q_proj.weight"]), self.nh), w[a + "q_norm.weight"]), pos
            )
            k = self.rope(
                self.rms(self.heads(self.lin(x, w[a + "k_proj.weight"]), self.nkv), w[a + "k_norm.weight"]), pos
            )
            v = self.heads(self.lin(x, w[a + "v_proj.weight"]), self.nkv)
            kall = torch.cat([self.Kc[i, :n_ctx], k.float()], 0)
            vall = torch.cat([self.Vc[i, :n_ctx], v.float()], 0)
            s = torch.einsum("rkgd,skd->rkgs", q.float().reshape(K + 1, self.nkv, g, self.hd), kall) * scale
            s = s.masked_fill(~visible[:, None, None, :], float("-inf"))
            att = torch.einsum("rkgs,skd->rkgd", torch.softmax(s, -1), vall).reshape(K + 1, self.nh * self.hd)
            o = self.conv(self.lin(att.to(BF16), w[a + "o_proj.weight"]), cf, 1, w[p + "attention_conv.base_kernel"])
            res = (res.float() + o.float()).to(BF16)
            x = self.rms(res, w[p + "post_attention_layernorm.weight"])
            cf2 = self.lin(x, w[p + "mlp_conv.kernel_projection.weight"])
            x = self.conv(x, cf2, 0, w[p + "mlp_conv.base_kernel"])
            gate, up = self.lin(x, w[p + "mlp.gate_proj.weight"]), self.lin(x, w[p + "mlp.up_proj.weight"])
            act = (torch.nn.functional.silu(gate.float()).to(BF16).float() * up.float()).to(BF16)
            h = self.conv(self.lin(act, w[p + "mlp.down_proj.weight"]), cf2, 1, w[p + "mlp_conv.base_kernel"])
        hid = self.rms((res.float() + h.float()).to(BF16), w["norm.weight"])
        return hid, self.lin(hid, w["lm_head"], torch.float32)

    # ------------------------------------------------------------------------------------------------ the selector
    def select(self, hid: torch.Tensor, logits: torch.Tensor, bonus: int) -> list[int]:
        """The candidate selector: top-k raw logits of each mask row, bilinear predecessor / successor scores, the
        greedy walk from the bonus -> the K drafts."""
        w, K = self.w, self.K
        unary, cand = torch.topk(logits[1 : K + 1].float(), self.top_k, dim=-1)
        hp = hid[1 : K + 1].to(BF16).float() @ w["candidate_selector.hidden_projection.weight"].t()
        succ = w["candidate_selector.successor_codebook"][cand]
        prev_ids = torch.cat([torch.full((1, self.top_k), bonus, dtype=cand.dtype), cand[:-1]], 0)
        pred = w["candidate_selector.predecessor_codebook"][prev_ids]
        scores = unary[:, None, :] + torch.einsum("lpr,lcr->lpc", pred * hp[:, None, :], succ)
        prev, out = 0, []
        for s in range(K):
            j = int(torch.argmax(scores[s, prev]))
            out.append(int(cand[s, j]))
            prev = j
        return out

    def propose(self, bonus: int, c: int) -> list[int]:
        """The K drafts after ``bonus`` at position ``c`` (the context holds positions ``< c``)."""
        hid, logits = self.block(bonus, c)
        return self.select(hid, logits, bonus)


def acceptance(drafts: list[int], target: list[int]) -> int:
    """How many drafts the target accepts: ``target[j]`` is its argmax after the bonus and ``drafts[:j]``."""
    n = 0
    while n < len(drafts) and drafts[n] == target[n]:
        n += 1
    return n
