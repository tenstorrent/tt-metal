# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Standalone fp32 reference for Hy4's DFly2 drafter (``model.dfly_layers.*``), and its golden.

No transformers release implements DFly2. What this follows is the serving code that does, read on this host:
vLLM main ``vllm/models/hy_v4/`` at 3a1f132 (``nvidia/dfly.py``, ``common/dfly_speculator.py``,
``common/dfly_inputs.py``, ``common/dfly_target_reuse.py``, ``dfly_config.py``) and SGLang PR #51672
(``models/hunyuan_v4_dfly.py``, ``speculative/hy4_dfly_worker_v2.py``), which agree on every point below.

One draft step of one conversation (``W`` = query width = 1 anchor + ``W - 1`` drafts; config ``dfly_block_size`` 7,
vLLM uses ``num_speculative_tokens + 1``):

* **source row**: the target row of the last accepted token, at position ``p``. The target sampled the *bonus*
  token from it; ``anchor = p + 1`` is the bonus token's position.
* **inputs**: ``ids = [bonus, mask, ..., mask]`` (mask = ``dfly_mask_token_id`` 120009) at positions
  ``anchor .. anchor + W - 1`` (plus the request's M-RoPE delta, all three axes equal). Embedded with the TARGET's
  embedding table. Row 0 only: ``e0 + gate * eh_proj([enorm(e0) | hnorm(h_tgt)])`` (``mtp_fusion``, "slot0"), with
  ``h_tgt`` the target's FINAL hidden state of the source row (after ``hc_head`` and the final norm, the LM head's
  input).
* **5 draft layers**, pre-norm, single residual stream (no iHC): ``x += attn(rms(x))``, ``x += mlp(rms(x))``; dense
  SwiGLU MLP (18432). Attention is the target's gated MLA with the learnable sink (q_a/kv_a latent norms, eps
  ``rms_norm_eps``; interleaved RoPE on 64 dims; scale ``(192 + 64) ** -0.5``; elementwise sigmoid gate). Draft
  layer ``i`` reads and writes the KV storage of target layer ``dfly_target_kv_layers[i]`` (61, 65, 69, 73, 77): the
  keys of a query row are (a) the target's top-2,048 picks of index layer ``dfly_target_index_layer[i]`` for the
  SOURCE row, restricted to ``< anchor`` (the target's own latent rows ``[kv_a_layernorm | roped k_pe]``, decompressed
  with the DRAFT layer's ``kv_b_proj``), then (b) the block's own rows ``anchor .. anchor + k`` (causal), which the
  draft layer computes and writes into the target layer's cache at those positions (the target's verify pass
  overwrites them). No indexer runs in the drafter. ``dfly_context_local_window`` is null: no extra window.
* **final norm** over the block rows: ``hidden [W, D]``.
* **drafts, sequential**: ``prev = bonus``; for ``k = 1 .. W - 1``: ``c = hidden[k] + down(silu(gate(z)) * up(z))``
  with ``z = [hidden_norm(hidden[k]) | embed_norm(embed(prev))]`` (``hidden_correction``); logits ``c @ lm_head.T``
  through the TARGET's LM head; ``prev = argmax`` (greedy). Row 0's output is not sampled. ``confidence_head`` is not
  used by either implementation.
* **verify** (not the drafter's work): the target runs ``[bonus, d_1 .. d_{W-1}]`` at ``anchor ..``; the accepted
  drafts are the longest prefix with ``d_k == target argmax of row k - 1``, plus the target's token after it (SGLang
  ``compute_dflash_correct_drafts_and_bonus`` / ``block_accept_tokens``). Greedy serving equals plain decode.

Rows < ``k`` never see row ``k`` (causal block, one history for all rows), so a block of ``W`` gives the same rows as
a block of ``W' > W`` cut to ``W``: a golden at 7 also is the golden at 6 (vLLM's recipe, 5 drafts).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

from models.demos.deepseek_v3_d_p.reference.hy4.model import apply_rope_interleaved, rms_norm, rope_cos_sin

F32 = torch.float32
DFLY_PREFIX = "model.dfly_layers."
GOLDEN_FORMAT = "hy4_dfly_golden_v1"


@dataclass(frozen=True)
class DFlyDims:
    """What the drafter's math needs: the backbone's attention shapes plus the ``dfly_*`` fields."""

    hidden_size: int = 6144
    num_heads: int = 64
    q_lora_rank: int = 2048
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 192
    qk_rope_head_dim: int = 64
    v_head_dim: int = 256
    rms_norm_eps: float = 1e-5
    rope_theta: float = 1e7
    vocab_size: int = 120832
    num_layers: int = 5
    block_size: int = 7
    mask_token_id: int = 120009
    target_kv_layers: tuple = (61, 65, 69, 73, 77)
    target_index_layer: tuple = (61, 65, 69, 73, 77)
    target_index_topk: int = 2048

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def softmax_scale(self) -> float:
        return self.qk_head_dim**-0.5

    @classmethod
    def from_config_json(cls, raw: dict) -> "DFlyDims":
        """From Hy4's config.json (top level + text_config), checked by ``hy4_vl_config.read_hy4_vl_config``."""
        from models.demos.deepseek_v3_d_p.reference.hy4_vl_config import read_hy4_vl_config

        vl = read_hy4_vl_config(raw)
        t, d = vl.text, vl.dfly
        rope = t["rope_parameters"]
        return cls(
            hidden_size=t["hidden_size"],
            num_heads=t["num_attention_heads"],
            q_lora_rank=t["q_lora_rank"],
            kv_lora_rank=t["kv_lora_rank"],
            qk_nope_head_dim=t["qk_nope_head_dim"],
            qk_rope_head_dim=t["qk_rope_head_dim"],
            v_head_dim=t["v_head_dim"],
            rms_norm_eps=t["rms_norm_eps"],
            rope_theta=rope["rope_theta"],
            vocab_size=t["vocab_size"],
            num_layers=d.num_hidden_layers,
            block_size=d.block_size,
            mask_token_id=d.mask_token_id,
            target_kv_layers=tuple(d.target_kv_layers),
            target_index_layer=tuple(d.target_index_layer),
            target_index_topk=d.target_index_topk,
        )


# ------------------------------------------------------------------------------------------------ weights
LAYER_TENSORS = (
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "self_attn.q_a_proj.weight",
    "self_attn.q_a_layernorm.weight",
    "self_attn.q_b_proj.weight",
    "self_attn.kv_a_proj_with_mqa.weight",
    "self_attn.kv_a_layernorm.weight",
    "self_attn.kv_b_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.linear_gate.weight",
    "self_attn.learnable_sink_param",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
)
SHARED_TENSORS = (
    "mtp_fusion.enorm.weight",
    "mtp_fusion.hnorm.weight",
    "mtp_fusion.eh_proj.weight",
    "mtp_fusion.gate",
    "hidden_correction.hidden_norm.weight",
    "hidden_correction.embed_norm.weight",
    "hidden_correction.gate_proj.weight",
    "hidden_correction.up_proj.weight",
    "hidden_correction.down_proj.weight",
    "final_norm.weight",
)
UNUSED_TENSORS = ("confidence_head.proj.weight", "confidence_head.proj.bias")  # ignored by vLLM and SGLang


def dfly_tensor_names(num_layers: int = 5) -> list[str]:
    """Every ``model.dfly_layers.*`` tensor the drafter reads (80 of the checkpoint's 82; not ``confidence_head``)."""
    names = [f"{DFLY_PREFIX}{i}.{n}" for i in range(num_layers) for n in LAYER_TENSORS]
    return names + [DFLY_PREFIX + n for n in SHARED_TENSORS]


def load_dfly_weights(ckpt, dims: DFlyDims) -> dict:
    """The drafter's tensors in fp32 by their name under ``model.dfly_layers.``; plus ``embed`` and ``lm_head`` (the
    target's, which the drafter shares)."""
    w = {n.removeprefix(DFLY_PREFIX): ckpt.get(n, F32) for n in dfly_tensor_names(dims.num_layers)}
    w["embed"] = ckpt.get("model.embed_tokens.weight", F32)
    w["lm_head"] = ckpt.get("lm_head.weight", F32)
    return w


# ------------------------------------------------------------------------------------------------ math
@dataclass
class TargetState:
    """What the target hands the drafter for one conversation at one step (all from the source row, position
    ``anchor - 1``): the bonus token, the final hidden state, and per draft layer the history it attends to: the
    target index layer's picks (positions ``< anchor``) and the target KV layer's latent rows at those positions,
    ``[kv_a_layernorm(c_kv) (512) | k_pe roped interleaved (64)]``."""

    bonus: int
    anchor: int
    hidden: torch.Tensor  # [D]
    history_positions: list  # per draft layer, int64 [K_i]
    history_kvpe: list  # per draft layer, [K_i, kv_lora + rope]


@dataclass
class DraftResult:
    input_ids: torch.Tensor  # [W]
    positions: torch.Tensor  # [W]
    fused_row0: torch.Tensor  # [D] mtp_fusion output (row 0's layer input)
    layer_out: list = field(default_factory=list)  # per draft layer, residual stream after it [W, D]
    block_kvpe: list = field(default_factory=list)  # per draft layer, the block's own KV rows [W, 576]
    hidden: torch.Tensor | None = None  # [W, D] after the final norm
    corrected: torch.Tensor | None = None  # [W - 1, D] hidden_correction outputs of rows 1..W-1
    logits: torch.Tensor | None = None  # [W - 1, vocab] fp32
    drafts: torch.Tensor | None = None  # [W - 1] greedy draft ids


class Hy4DFlyReference:
    """fp32 math on the checkpoint's bf16 weights (``load_dfly_weights``)."""

    def __init__(self, weights: dict, dims: DFlyDims = DFlyDims()):
        self.w = weights
        self.d = dims

    def embed(self, ids) -> torch.Tensor:
        return self.w["embed"][torch.as_tensor(ids, dtype=torch.long)]

    def fusion(self, e0: torch.Tensor, target_hidden: torch.Tensor) -> torch.Tensor:
        w, eps = self.w, self.d.rms_norm_eps
        z = torch.cat(
            [
                rms_norm(e0, w["mtp_fusion.enorm.weight"], eps),
                rms_norm(target_hidden, w["mtp_fusion.hnorm.weight"], eps),
            ],
            -1,
        )
        return e0 + w["mtp_fusion.gate"] * (z @ w["mtp_fusion.eh_proj.weight"].T)

    def hidden_correction(self, hidden: torch.Tensor, prev_embed: torch.Tensor) -> torch.Tensor:
        w, eps = self.w, self.d.rms_norm_eps
        z = torch.cat(
            [
                rms_norm(hidden, w["hidden_correction.hidden_norm.weight"], eps),
                rms_norm(prev_embed, w["hidden_correction.embed_norm.weight"], eps),
            ],
            -1,
        )
        act = F.silu(z @ w["hidden_correction.gate_proj.weight"].T) * (z @ w["hidden_correction.up_proj.weight"].T)
        return hidden + act @ w["hidden_correction.down_proj.weight"].T

    def attention(self, i: int, h: torch.Tensor, cos, sin, hist_kvpe: torch.Tensor):
        """Draft layer ``i``'s gated sparse MLA for the block rows ``h`` [W, D] (normed): keys = ``hist_kvpe`` (every
        query row sees all of it) then the block's own rows (causal). Returns (out [W, D], block kvpe [W, 576])."""
        d, w, p = self.d, self.w, f"{i}.self_attn."
        W, H, L, R, NOPE = h.shape[0], d.num_heads, d.kv_lora_rank, d.qk_rope_head_dim, d.qk_nope_head_dim
        q_resid = rms_norm(h @ w[p + "q_a_proj.weight"].T, w[p + "q_a_layernorm.weight"], d.rms_norm_eps)
        q = (q_resid @ w[p + "q_b_proj.weight"].T).view(W, H, d.qk_head_dim)
        q_nope, q_pe = q[..., :NOPE], apply_rope_interleaved(q[..., NOPE:], cos, sin)
        ckv = h @ w[p + "kv_a_proj_with_mqa.weight"].T
        own = torch.cat(
            [
                rms_norm(ckv[:, :L], w[p + "kv_a_layernorm.weight"], d.rms_norm_eps),
                apply_rope_interleaved(ckv[:, L:], cos, sin),
            ],
            -1,
        )
        keys = torch.cat([hist_kvpe.to(F32), own], 0)  # [K + W, L + R]
        K = hist_kvpe.shape[0]
        visible = torch.ones(W, K + W, dtype=torch.bool)
        visible[:, K:] = torch.ones(W, W, dtype=torch.bool).tril()
        wkv = w[p + "kv_b_proj.weight"].view(H, NOPE + d.v_head_dim, L)
        w_uk, w_uv = wkv[:, :NOPE], wkv[:, NOPE:]
        q_lat = torch.einsum("whd,hdc->whc", q_nope, w_uk)
        scores = (
            torch.einsum("whc,kc->whk", q_lat, keys[:, :L]) + torch.einsum("whr,kr->whk", q_pe, keys[:, L:])
        ) * d.softmax_scale
        scores = scores.masked_fill(~visible.unsqueeze(1), float("-inf"))
        logits = torch.cat([scores, w[p + "learnable_sink_param"].view(1, H, 1).expand(W, H, 1)], -1)
        probs = torch.softmax(logits - logits.amax(-1, keepdim=True), -1)[..., :-1]
        o = torch.einsum("whc,hvc->whv", torch.einsum("whk,kc->whc", probs, keys[:, :L]), w_uv)
        o = o * torch.sigmoid((h @ w[p + "linear_gate.weight"].T).view(W, H, d.v_head_dim))
        return o.reshape(W, H * d.v_head_dim) @ w[p + "o_proj.weight"].T, own

    def mlp(self, i: int, h: torch.Tensor) -> torch.Tensor:
        w, p = self.w, f"{i}.mlp."
        return (F.silu(h @ w[p + "gate_proj.weight"].T) * (h @ w[p + "up_proj.weight"].T)) @ w[p + "down_proj.weight"].T

    def draft(self, state: TargetState, block_size: int | None = None) -> DraftResult:
        d, w = self.d, self.w
        W = block_size or d.block_size
        ids = torch.full((W,), d.mask_token_id, dtype=torch.long)
        ids[0] = int(state.bonus)
        positions = torch.arange(state.anchor, state.anchor + W)
        cos, sin = rope_cos_sin(positions, d.qk_rope_head_dim, d.rope_theta)
        x = self.embed(ids)
        x[0] = self.fusion(x[0], state.hidden.to(F32))
        res = DraftResult(input_ids=ids, positions=positions, fused_row0=x[0].clone())
        for i in range(d.num_layers):
            pos = torch.as_tensor(state.history_positions[i])
            assert pos.numel() == 0 or int(pos.max()) < state.anchor, "history rows must precede the anchor"
            out, own = self.attention(
                i, rms_norm(x, w[f"{i}.input_layernorm.weight"], d.rms_norm_eps), cos, sin, state.history_kvpe[i]
            )
            x = x + out
            x = x + self.mlp(i, rms_norm(x, w[f"{i}.post_attention_layernorm.weight"], d.rms_norm_eps))
            res.layer_out.append(x.clone())
            res.block_kvpe.append(own)
        res.hidden = rms_norm(x, w["final_norm.weight"], d.rms_norm_eps)
        prev, corrected, logits, drafts = int(state.bonus), [], [], []
        for k in range(1, W):
            c = self.hidden_correction(res.hidden[k], self.embed(prev))
            lg = c @ w["lm_head"].T
            prev = int(lg.argmax())
            corrected.append(c)
            logits.append(lg)
            drafts.append(prev)
        res.corrected, res.logits = torch.stack(corrected), torch.stack(logits)
        res.drafts = torch.tensor(drafts, dtype=torch.long)
        return res


def accepted_drafts(drafts, target_tokens) -> int:
    """Greedy verify: how many leading drafts equal the target's tokens at the same positions (``target_tokens`` may
    be shorter than ``drafts`` when the golden ends; the count is then a lower bound)."""
    n = 0
    for a, b in zip(list(drafts), list(target_tokens)):
        if int(a) != int(b):
            break
        n += 1
    return n


# --------------------------------------------------------------------------------------- from a decode golden
def history_from_decode_golden(golden: dict, step: int, dims: DFlyDims):
    """The target state for the drafter after decode step ``step`` of a decode golden (hf_harness
    ``record_decode_golden``): source row ``p = N - 1 + step`` (its final hidden ``golden["hidden"][step]``),
    bonus = ``input_ids[p + 1]`` (the target's greedy token from row p), the picks ``layers[L]["topk_indices"][step]``
    of each target index layer cut to positions ``<= p``, and the rows ``cache[L]["latent"]`` of each target KV
    layer at those picks."""
    N = golden["meta"]["prompt_len"]
    p = N - 1 + step
    ids = golden["input_ids"]
    positions, kvpe = [], []
    for kv_layer, index_layer in zip(dims.target_kv_layers, dims.target_index_layer):
        picks = golden["layers"][index_layer]["topk_indices"][step].long()
        picks = torch.unique(picks[(picks >= 0) & (picks <= p)])  # sorted; HF picks masked keys when S <= top-k
        positions.append(picks)
        kvpe.append(golden["cache"][kv_layer]["latent"][picks].to(F32))
    return TargetState(
        bonus=int(ids[p + 1]),
        anchor=p + 1,
        hidden=golden["hidden"][step].to(F32),
        history_positions=positions,
        history_kvpe=kvpe,
    )


def _code_commit() -> str | None:
    here = Path(__file__).resolve().parent
    try:
        head = subprocess.run(["git", "-C", str(here), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "-C", str(here), "status", "--porcelain", "."], capture_output=True, text=True)
        return head.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def dfly_golden_name(decode_file: Path, block_size: int) -> str:
    """``hy4_dfly_<the decode golden's L/P/T/dtype/hash>_W<block>.pt``."""
    stem = Path(decode_file).stem  # hy4_decode_L78_P31_T32_bfloat16_cd4eeac1fb5e
    return stem.replace("hy4_decode_", "hy4_dfly_") + f"_W{block_size}.pt"


def acceptance_summary(steps) -> dict:
    """Accepted drafts per step of a DFly2 golden, and their mean over the COMPLETE steps only: a step near the end
    of the decode golden has fewer than ``W - 1`` target tokens (``target_tokens_complete`` False), so its count is a
    lower bound, not an acceptance."""
    per_step = [int(r["accepted"]) for r in steps]
    full = [int(r["accepted"]) for r in steps if r["target_tokens_complete"]]
    return {
        "per_step": per_step,
        "complete": len(full),
        "truncated": len(per_step) - len(full),
        "mean_complete": sum(full) / len(full) if full else None,
    }


# The checkpoint name (checkpoint.CheckpointInfo.name, the decode golden's model record) of each reference family.
_FAMILY_NAMES = {"hy4": "tencent/Hy4", "hy4_preview": "tencent/Hy4-preview"}


def check_same_checkpoint(decode_meta: dict, ckpt_stamp: dict) -> None:
    """Refuse a decode golden that is not from the drafter's checkpoint: the golden's model record (``meta["model"]``,
    hf_harness.model_meta: checkpoint.CheckpointInfo.stamp(), the record hy4/dev's recorder writes) against
    ``Hy4Checkpoint.stamp()`` of the drafter's weights. A preview decode golden read with Hy4's drafter weights would
    otherwise write a golden stamped as Hy4's. A golden without the record is refused too (hf_harness.load_golden
    reads such a file as the preview's). The revisions must agree when both are known."""
    found = decode_meta.get("model")
    if not found:
        raise ValueError(
            "the decode golden carries no model record (meta['model']): cannot tell which checkpoint it is from"
        )
    want = {"name": _FAMILY_NAMES[ckpt_stamp["model_family"]], "revision": ckpt_stamp.get("revision")}
    keys = ["name"] + (["revision"] if found.get("revision") and want["revision"] else [])
    diff = {k: (found.get(k), want[k]) for k in keys if found.get(k) != want[k]}
    if diff:
        raise ValueError(f"the decode golden is from another checkpoint than the drafter's weights: {diff}")


def record_dfly_golden(
    ckpt, decode_file, out_dir, *, block_size: int | None = None, steps=None, repo_id=None, revision=None
) -> Path:
    """Run the drafter after every step of a decode golden and save inputs and outputs (``GOLDEN_FORMAT``)."""
    from models.experimental.hy4_preview.reference.hf_harness import load_golden

    t0 = time.perf_counter()
    dims = DFlyDims.from_config_json(ckpt.raw_config)
    W = block_size or dims.block_size
    from models.experimental.hy4_preview.checkpoint import checkpoint

    # (checked against the drafter's directory, not the process's: hf_harness refuses a golden of another model)
    golden = load_golden(decode_file, checkpoint(ckpt.model_dir))
    assert golden["meta"]["num_layers"] == 78, "the drafter reads layers 61..77: needs a 78-layer decode golden"
    check_same_checkpoint(golden["meta"], ckpt.stamp(repo_id, revision))
    N, T = golden["meta"]["prompt_len"], golden["meta"]["steps"]
    ids = golden["input_ids"]
    ref = Hy4DFlyReference(load_dfly_weights(ckpt, dims), dims)
    t_load = time.perf_counter() - t0
    records = []
    for step in range(T) if steps is None else steps:
        st = history_from_decode_golden(golden, step, dims)
        r = ref.draft(st, W)
        target_next = ids[st.anchor + 1 : st.anchor + W]  # the target's greedy tokens at the draft positions
        records.append(
            {
                "step": step,
                "source_position": st.anchor - 1,
                "anchor": st.anchor,
                "bonus": st.bonus,
                "target_hidden": st.hidden.clone(),
                "history_positions": [x.to(torch.int32) for x in st.history_positions],
                "history_kvpe": [x.clone() for x in st.history_kvpe],
                "input_ids": r.input_ids,
                "positions": r.positions,
                "fused_row0": r.fused_row0,
                "layer_out": r.layer_out,
                "block_kvpe": r.block_kvpe,
                "hidden": r.hidden,
                "corrected": r.corrected,
                "logits": r.logits,
                "drafts": r.drafts,
                "target_tokens": target_next.clone(),
                "accepted": accepted_drafts(r.drafts, target_next),
                "target_tokens_complete": int(target_next.numel()) == W - 1,
            }
        )
    meta = {
        "format": GOLDEN_FORMAT,
        "block_size": W,
        "dims": {k: (list(v) if isinstance(v, tuple) else v) for k, v in dims.__dict__.items()},
        "decode_golden": str(decode_file),
        "decode_golden_meta": {
            k: golden["meta"][k] for k in ("prompt_len", "steps", "num_layers", "dtype", "stamp") if k in golden["meta"]
        },
        "prompt_len": N,
        "steps": [r["step"] for r in records],
        "stamp": {
            "checkpoint": ckpt.stamp(repo_id, revision),
            "reference": {
                "name": "Hy4DFlyReference (models/demos/deepseek_v3_d_p/reference/hy4/dfly.py)",
                "follows": "vLLM main vllm/models/hy_v4 @ 3a1f132 (dfly.py, dfly_speculator.py, dfly_inputs.py); SGLang PR #51672",
                "dtype": "float32 math on the checkpoint's bf16 weights; target inputs as the decode golden stores them (bf16)",
                "rope_pairing": "interleaved",
                "rope_angles": "fp64, rounded once to fp32",
                "rms_norm_eps": dims.rms_norm_eps,
                "sampling": "greedy",
                "code_commit": _code_commit(),
            },
        },
        "seconds": {"load": t_load, "total": time.perf_counter() - t0},
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
    }
    out = Path(out_dir) / dfly_golden_name(decode_file, W)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    torch.save({"meta": meta, "steps": records, "input_ids": ids.clone()}, tmp)
    tmp.replace(out)
    return out


def main(argv=None) -> int:
    from models.demos.deepseek_v3_d_p.reference.hy4.checkpoint import Hy4Checkpoint

    ap = argparse.ArgumentParser(description="DFly2 golden from a 78-layer decode golden (CPU, fp32)")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--decode-golden", required=True, action="append")
    ap.add_argument("--out", required=True)
    ap.add_argument("--block-size", type=int, default=None, help="query width (default dfly_block_size, 7)")
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--hf-repo-id", default=None)
    ap.add_argument("--hf-revision", default=None)
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    ckpt = Hy4Checkpoint(args.model_dir)
    for f in args.decode_golden:
        out = record_dfly_golden(
            ckpt, f, args.out, block_size=args.block_size, repo_id=args.hf_repo_id, revision=args.hf_revision
        )
        g = torch.load(out, weights_only=False)
        acc = acceptance_summary(g["steps"])
        mean = "n/a (no complete step)" if acc["mean_complete"] is None else f"{acc['mean_complete']:.2f}"
        print(
            f"{out}: {out.stat().st_size / 1e6:.1f} MB, accepted per step {acc['per_step']}, mean over the "
            f"{acc['complete']} complete steps {mean} ({acc['truncated']} steps whose targets the golden cuts short "
            f"left out: their counts are lower bounds)"
        )
        print(json.dumps({"seconds": g["meta"]["seconds"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
