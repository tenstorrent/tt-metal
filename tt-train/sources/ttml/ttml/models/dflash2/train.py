"""Train a DFlash 2 drafter (post-train from --drafter, or --from-scratch) on DP x TP the way TorchSpec's ``DFlashTrainer`` does, with every output on disk.

    python -m ttml.models.dflash2.train --run <run dir> --drafter <upstream checkpoint dir> --target <target dir> \
        --taps stream|files [--steps 160 --seqs-per-step 64 --anchors 512 ...]

One optimizer step is ``--seqs-per-step`` sequences, taken as passes of one sequence per ``"dp"`` replica. Every
sequence gets its own anchors (``recipe.sample_anchor_positions`` over its loss mask, redrawn each epoch) and row
weights normalized over the whole step (``recipe.device_row_weights``), so the summed loss is TorchSpec's token-pooled
objective. The gradients accumulate in fp32 over the passes, are summed over ``"dp"``
(``sum_data_parallel_gradients``), clipped to a global norm (``clip_gradients``; a non-finite norm skips the update)
and applied by AdamW (``adamw``) at ``recipe.learning_rate``.

Data (``<run>/``, written by data generation): ``index.jsonl`` with one line per sequence ``{"seq_id", "split",
"length", "loss_start", "loss_end"}`` (the loss mask is ``[loss_start, loss_end)``: the assistant's last turn), and
``generations/<seq_id>.npy`` (int64 token ids). Taps: ``--taps stream`` receives them live from the prefill feeder
(``dflash_taps``; ``TapIngest`` with one sequence per replica per micro-batch) in the order of
``<run>/schedule/epoch-<e>.json``, which this script writes before the epoch starts; ``--taps files`` reads
``<taps dir>/<seq_id>.safetensors`` (``taps`` ``[num_taps, C, target_hidden]`` bf16), which the held-out evaluation
always uses.

Training taps reach the device through ``TapIngest`` with either source: with ``--taps files`` a background thread
reads each micro-batch's files in schedule order and publishes them into the ring as the receiver would.
``--taps-upload overlap`` (the default when the device has two command queues, ``TTML_NUM_COMMAND_QUEUES=2``) copies
the next micro-batch to the device on the second queue while the current one computes; ``borrowed`` (the default
otherwise) uploads the ring's bytes without a host copy on the step's critical path; ``host`` (``--taps files`` only)
builds each batch from host arrays with ``make_batch``, as the held-out evaluation does.

Outputs (``<run>/``): ``config/train.json``, ``logs/train.jsonl`` (one line per step), ``eval/step-XXXX.json``,
``checkpoints/step-XXXX.ckpt`` (``ttml.checkpointing``: parameters and AdamW state at full shape; the last ``--keep``
are kept),
``final/model.safetensors`` + ``config.json`` (upstream layout, bf16) and ``report.json``. ``--resume`` continues
from the newest checkpoint.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import threading
import time
from pathlib import Path

import ml_dtypes
import numpy as np
import torch
from safetensors import safe_open
from safetensors.numpy import save_file

import ttnn
import ttml
from ttml import checkpointing
from ttml.common.utils import get_tt_metal_runtime_root

from . import DFlash2Config, DFlash2Drafter, _host_shards, adamw, clip_gradients, make_batch, scale_gradients
from . import sum_data_parallel_gradients, tp_sharded_flags
from . import recipe
from .prepare_run import HELDOUT_BASE


def log(*a):
    print("[dflash2-train]", *a, flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run", required=True, type=Path, help="run directory (data in, every output out)")
    p.add_argument(
        "--drafter", type=Path, default=None, help="upstream drafter checkpoint dir (config.json, model.safetensors)"
    )
    p.add_argument(
        "--drafter-config",
        type=Path,
        default=None,
        help="drafter config.json (default <--drafter>/config.json); with --from-scratch, the architecture",
    )
    p.add_argument(
        "--from-scratch",
        action="store_true",
        help="start from the init in DFlash2Drafter (seeded by --seed) instead of --drafter's weights",
    )
    p.add_argument("--target", required=True, type=Path, help="target checkpoint dir (embedding and LM head)")
    p.add_argument("--taps", choices=("stream", "files"), default="stream")
    p.add_argument("--train-taps-dir", type=Path, default=None, help="--taps files: train taps dir")
    p.add_argument(
        "--heldout-taps-dir", type=Path, default=None, help="held-out taps dir (default <run>/heldout_latents)"
    )
    p.add_argument("--dp", type=int, default=4)
    p.add_argument("--tp", type=int, default=8)
    p.add_argument("--context", type=int, default=8192, help="tap rows per sequence slot (prompt + response)")
    p.add_argument("--steps", type=int, default=160)
    p.add_argument("--seqs-per-step", type=int, default=64)
    p.add_argument("--anchors", type=int, default=512)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--min-lr", type=float, default=5e-6)
    p.add_argument("--warmup", type=int, default=6)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--wd-2d-only", action="store_true", help="skip weight decay on 1D norms, conv bases and codebooks")
    p.add_argument("--beta2", type=float, default=0.999)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--gamma", type=float, default=7.0)
    p.add_argument("--objective", choices=("decay", "dpace"), default="decay")
    p.add_argument(
        "--anchor-sampler",
        choices=("torchspec", "uniform"),
        default="torchspec",
        help="torchspec: TorchSpec's strided walk; uniform: the DFlash paper's uniform random draw",
    )
    p.add_argument(
        "--selector-swap-label",
        action="store_true",
        help="swap the label into the selector's top-k when missing (TorchSpec); default: selector CE only on "
        "rows whose label is in the top-k (SpecForge)",
    )
    p.add_argument("--dpace-alpha", type=float, default=0.5)
    p.add_argument("--selector-loss-alpha", type=float, default=1.0)
    p.add_argument(
        "--labels",
        choices=("sampled", "argmax"),
        default="sampled",
        help="train on the data's sampled tokens or on the target's argmax (needs --labels-dir)",
    )
    p.add_argument(
        "--labels-dir",
        type=Path,
        default=None,
        help="capture_labels output: <dir>/<split>/<seq_id>.npz (ids, probs [L, 32]); also scores held-out "
        "tau against the target's argmax when the held-out labels are there",
    )
    p.add_argument(
        "--labels-bank",
        type=Path,
        default=None,
        help="instead of --labels-dir: the datagen bank prepare_run read (--data), whose <split>/generations/"
        "<line>.top32.npz hold the target's top-32 over each response",
    )
    p.add_argument(
        "--first-error-alpha",
        type=float,
        default=0.0,
        help="first-error focal weight (with --objective dpace), times the target's top-1 prob with labels",
    )
    p.add_argument(
        "--distill-beta",
        type=float,
        default=0.0,
        help="weight of the soft cross-entropy against the target's top-32 (needs --labels-dir or --labels-bank); "
        "the hard label is the data token with --labels sampled, the argmax with --labels argmax",
    )
    p.add_argument("--min-loss-tokens", type=int, default=32)
    p.add_argument(
        "--eval-every", type=int, default=25, help="held-out eval period in steps; 0: no evaluation (no held-out taps)"
    )
    p.add_argument(
        "--eval-seqs", type=int, default=64, help="held-out sequences per periodic eval (all at start and end)"
    )
    p.add_argument("--eval-anchors", type=int, default=512)
    p.add_argument("--eval-dist", action="store_true", help="also record top-16 distribution stats (needs labels)")
    p.add_argument("--ckpt-every", type=int, default=20)
    p.add_argument("--keep", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--eval-only",
        type=int,
        default=None,
        metavar="STEP",
        help="evaluate --drafter on every held-out sequence, write eval/step-STEP-full.json, and exit",
    )
    p.add_argument("--taps-ring", default="/dev/shm/dflash_taps_ring")
    p.add_argument("--taps-ring-slots", type=int, default=4, help="ring slots (the receiver's --ring)")
    p.add_argument(
        "--taps-upload",
        choices=("overlap", "borrowed", "host"),
        default=None,
        help="default: overlap with TTML_NUM_COMMAND_QUEUES=2, else borrowed",
    )
    p.add_argument("--taps-timeout-s", type=float, default=600.0)
    args = p.parse_args(argv)
    if args.drafter_config is None:
        if args.drafter is None:
            p.error("--drafter or --drafter-config is required")
        args.drafter_config = args.drafter / "config.json"
    if not args.from_scratch and args.drafter is None:
        p.error("--drafter is required unless --from-scratch")
    if args.labels_dir is not None and args.labels_bank is not None:
        p.error("--labels-dir and --labels-bank are alternatives")
    has_labels = args.labels_dir is not None or args.labels_bank is not None
    if args.labels == "argmax" and not has_labels:
        p.error("--labels argmax needs --labels-dir or --labels-bank")
    if args.distill_beta and not has_labels:
        p.error("--distill-beta needs --labels-dir or --labels-bank")
    if args.taps_upload is None:
        args.taps_upload = "overlap" if os.environ.get("TTML_NUM_COMMAND_QUEUES") == "2" else "borrowed"
    if args.taps_upload == "host" and args.taps == "stream":
        p.error("--taps-upload host needs --taps files")
    return args


# --- data ------------------------------------------------------------------------------------------------------------


class Data:
    """The run's sequences: tokens and loss masks by ``seq_id``, split into train and held-out."""

    def __init__(
        self,
        run: Path,
        context: int,
        min_loss_tokens: int,
        labels_dir: Path | None = None,
        labels_bank: Path | None = None,
    ):
        self.run, self.labels_dir, self.labels_bank = run, labels_dir, labels_bank
        self.rows = {}
        for line in open(run / "index.jsonl"):
            r = json.loads(line)
            if r["length"] > context or r["loss_end"] - r["loss_start"] < min_loss_tokens:
                continue
            self.rows[int(r["seq_id"])] = r
        self.train = sorted(k for k, r in self.rows.items() if r["split"] == "train")
        self.heldout = sorted(k for k, r in self.rows.items() if r["split"] == "heldout")
        self.context = context

    def tokens(self, seq_id: int) -> np.ndarray:
        t = np.load(self.run / "generations" / f"{seq_id}.npy").astype(np.int64)
        out = np.zeros(self.context, np.int64)
        out[: len(t)] = t[: self.context]
        return out

    def teacher(self, seq_id: int, required: bool = True):
        """The target's top-32 ``(ids int32 [C, 32], probs float32 [C, 32])`` after each position (ids -1 where there
        is no label), or None when the sequence has no labels file and ``required`` is False."""
        if self.labels_bank is not None:
            return self._bank_teacher(seq_id, required)
        split = self.rows[seq_id]["split"]
        f = None if self.labels_dir is None else self.labels_dir / split / f"{seq_id}.npz"
        if f is None or not f.exists():
            if required:
                raise FileNotFoundError(f"no target labels for {split} sequence {seq_id}: {f}")
            return None
        z = np.load(f)
        n = min(len(z["ids"]), self.context)
        ids = np.full((self.context, 32), -1, np.int32)
        probs = np.zeros((self.context, 32), np.float32)
        ids[:n], probs[:n] = z["ids"][:n], z["probs"][:n]
        return ids, probs

    def _bank_teacher(self, seq_id: int, required: bool):
        """``teacher`` from the bank's ``<line>.top32.npz``: row r is the target's top-32 for response token r (absolute
        position loss_start + r), sampled from rank ``sampled_rank[r]``. A held-out sequence's line is in the bank's
        held-out split, or in its train split under ``prepare_run --heldout-from-train``: the file whose sampled ranks
        reproduce the sequence's tokens is the one."""
        r = self.rows[seq_id]
        start = r["loss_start"]
        if start < 1:
            raise ValueError(f"sequence {seq_id}: loss_start {start}, the first label row needs a preceding position")
        line = seq_id - HELDOUT_BASE if r["split"] == "heldout" else seq_id
        splits = ("heldout", "train") if r["split"] == "heldout" else ("train",)
        files = [
            f for f in (self.labels_bank / sp / "generations" / f"{line:06d}.top32.npz" for sp in splits) if f.exists()
        ]
        if not files:
            if required:
                raise FileNotFoundError(f"no target labels for {r['split']} sequence {seq_id} in {self.labels_bank}")
            return None
        resp = np.load(self.run / "generations" / f"{seq_id}.npy")[start:]
        for f in files:
            z = np.load(f)
            rank = z["sampled_rank"].astype(np.int64)
            ok = rank >= 0
            if len(z["ids"]) == len(resp) and np.array_equal(z["ids"][ok, rank[ok]], resp[ok]):
                break
        else:
            raise ValueError(f"sequence {seq_id}: no labels file in {[str(f) for f in files]} reproduces its tokens")
        ids = np.full((self.context, 32), -1, np.int32)
        probs = np.zeros((self.context, 32), np.float32)
        n = max(0, min(len(resp), self.context - start + 1))  # row r goes to position start - 1 + r
        ids[start - 1 : start - 1 + n], probs[start - 1 : start - 1 + n] = z["ids"][:n], z["probs"][:n]
        return ids, probs

    def loss_mask(self, seq_id: int) -> np.ndarray:
        r = self.rows[seq_id]
        m = np.zeros(self.context, np.float32)
        m[r["loss_start"] : min(r["loss_end"], self.context)] = 1
        return m


def read_taps(path: Path, context: int) -> np.ndarray:
    """``[num_taps, context, hidden]`` bf16 taps of one sequence from its safetensors file (zero rows past its end)."""
    with safe_open(str(path), framework="np") as f:
        t = f.get_tensor("taps")
    if t.dtype != ml_dtypes.bfloat16:
        t = t.view(ml_dtypes.bfloat16) if t.dtype == np.uint16 else t.astype(ml_dtypes.bfloat16)
    out = np.zeros((t.shape[0], context, t.shape[2]), ml_dtypes.bfloat16)
    out[:, : min(t.shape[1], context)] = t[:, :context]
    return out


# --- the step's plan --------------------------------------------------------------------------------------------------


def plan_step(
    data: Data,
    seq_ids,
    cfg: DFlash2Config,
    anchors: int,
    gamma: float,
    rng: np.random.Generator,
    objective: str = "decay",
    sampler: str = "torchspec",
) -> dict:
    """Per sequence of one optimizer step: sorted anchors and its device row weights (normalized over the step under
    ``decay``, or the binary eligibility mask under ``dpace``)."""
    raw = {}
    eff_gamma = 0.0 if objective == "dpace" else gamma
    for s in seq_ids:
        if sampler == "uniform":
            a, k = recipe.sample_anchor_positions_uniform(data.loss_mask(s), anchors, rng)
        else:
            a, k = recipe.sample_anchor_positions(data.loss_mask(s), anchors, cfg.block_size, rng)
        w = recipe.loss_weights(a, k, data.loss_mask(s), cfg.block_size, eff_gamma).reshape(anchors, -1)
        o = np.argsort(a, kind="stable")
        raw[s] = (a[o], w[o].reshape(-1))
    if objective == "dpace":
        return {s: (a, w.astype(np.float32)) for s, (a, w) in raw.items()}, 0.0
    total = sum(w.sum() for _, w in raw.values())
    return {s: (a, recipe.device_row_weights(w, total)) for s, (a, w) in raw.items()}, float(total)


# --- evaluation -------------------------------------------------------------------------------------------------------


def evaluate(
    model, cfg, data: Data, seq_ids, taps_dir: Path, anchors: int, dp: int, tp: int, gamma: float, dist: bool = False
) -> dict:
    """Held-out loss (TorchSpec's pooled objective) and acceptance: tau = 1 + leading matches over slots 1..B-1, for
    the argmax and for the selector walk (tokenspeed ``_score_edges``), on fixed anchors (seed 12345 per sequence)."""
    ctx = ttml.autograd.AutoContext.get_instance()
    composer = ttml.core.distributed.concat_mesh_to_tensor_composer(ctx.get_device(), 0)
    B, K = cfg.block_size, cfg.selector_top_k
    local_vocab = cfg.vocab_size // tp
    pred_cb = succ_cb = None
    if cfg.use_selector:
        sel = model.candidate_selector
        pred_cb, succ_cb = sel.codebook("predecessor_codebook"), sel.codebook("successor_codebook")
    num = den = 0.0
    acc_u, acc_s, acc_ids = [], [], []
    agree = recipe.AgreementStats(B - 1, K)
    dstats = recipe.TopKDistStats(B - 1, min(16, K)) if dist else None
    acc_ua, acc_sa, acc_ida = [], [], []  # against the target's argmax, for sequences with labels
    for i in range(0, len(seq_ids) - len(seq_ids) % dp, dp):
        group = seq_ids[i : i + dp]
        plans = []
        for s in group:
            rng = np.random.default_rng(12345 + s)
            a, k = recipe.sample_anchor_positions(data.loss_mask(s), anchors, B, rng)
            w = recipe.loss_weights(a, k, data.loss_mask(s), B, gamma).reshape(anchors, -1)
            o = np.argsort(a, kind="stable")
            plans.append((a[o], k[o], w[o].reshape(-1)))
        D = sum(w.sum() for _, _, w in plans)
        taps = np.stack([read_taps(taps_dir / f"{s}.safetensors", data.context) for s in group])
        toks = np.stack([data.tokens(s) for s in group])
        batch = make_batch(
            cfg,
            taps,
            toks,
            np.stack([a for a, _, _ in plans]),
            weights=np.stack([recipe.device_row_weights(w, D) for _, _, w in plans]),
        )
        hidden = model.hidden(batch)
        logits = model.logits(hidden)
        loss = model.loss(batch)  # its own forward: the loss graph is dropped before the top-K readback
        v = ttnn.to_torch(loss.get_value(), mesh_composer=composer).float().numpy().ravel()
        per_rep = v.reshape(dp * tp, -1)[:, 0].reshape(dp, tp)[:, 0]
        num += float(per_rep.sum()) * D
        den += D
        vals, ids = ttnn.topk(logits.get_value(), K, dim=-1)
        if dist:  # per-shard max and sum of exp, for the full-vocabulary log-normalizer
            lv = ttnn.typecast(logits.get_value(), ttnn.DataType.FLOAT32)
            lmax = ttnn.max(lv, dim=-1, keepdim=True)
            lsum = ttnn.sum(ttnn.exp(ttnn.subtract(lv, lmax)), dim=-1, keepdim=True)
            ttnn.deallocate(lv)
            lmax, lsum = _host_shards(lmax).astype(np.float64), _host_shards(lsum).astype(np.float64)
        vals, ids = _host_shards(vals), _host_shards(ids)  # [devices, 1, 1, rows, K], devices replica-major
        hp = (
            _host_shards(
                ttml.ops.linear.linear(
                    hidden, model.candidate_selector.hidden_projection.weight.tensor, None
                ).get_value()
            )
            if cfg.use_selector
            else None
        )
        for r, (s, (a, keep, _)) in enumerate(zip(group, plans)):
            kept = keep.astype(bool)
            if not kept.any():
                continue
            vv = vals[r * tp : (r + 1) * tp, 0, 0].astype(np.float64)  # replica r's TP shards: [tp, rows, K]
            ii = ids[r * tp : (r + 1) * tp, 0, 0].astype(np.int64) + (np.arange(tp) * local_vocab)[:, None, None]
            rows = len(a) * B
            vv, ii = vv.transpose(1, 0, 2).reshape(rows, -1), ii.transpose(1, 0, 2).reshape(rows, -1)
            top = np.argsort(-vv, -1, kind="stable")[:, :K]
            unary = np.take_along_axis(vv, top, -1).reshape(len(a), B, K)[kept, 1:]
            cand = np.take_along_axis(ii, top, -1).reshape(len(a), B, K)[kept, 1:]
            tok = data.tokens(s)
            an = a[kept]
            labels = tok[an[:, None] + np.arange(1, B)[None]]
            sup = data.loss_mask(s)[an[:, None] + np.arange(1, B)[None]] > 0.5
            acc_ids.append(s)
            acc_u.append(np.cumprod((cand[:, :, 0] == labels) & sup, 1).sum(1))
            teach = data.teacher(s, required=False)
            arg_labels = None
            if teach is not None:
                tid = teach[0][:, 0]
                arg_labels = tid[an[:, None] + np.arange(0, B - 1)[None]]  # label of position p is tid[p - 1]
                sup_a = sup & (arg_labels >= 0)
                acc_ida.append(s)
                acc_ua.append(np.cumprod((cand[:, :, 0] == arg_labels) & sup_a, 1).sum(1))
                t_rows = an[:, None] + np.arange(0, B - 1)[None]
                agree.add(cand, labels, arg_labels, teach[0][t_rows], teach[1][t_rows], sup_a)
                if dist:
                    mx, sm = lmax[r * tp : (r + 1) * tp, 0, 0, :, 0], lsum[r * tp : (r + 1) * tp, 0, 0, :, 0]
                    top = mx.max(0)
                    lse = (top + np.log((sm * np.exp(mx - top)).sum(0))).reshape(len(a), B)[kept, 1:]
                    dstats.add(cand, np.exp(unary - lse[..., None]), teach[0][t_rows], teach[1][t_rows], sup_a)
            if cfg.use_selector:
                h = hp[r * tp, 0, 0].reshape(len(a), B, -1)[kept, 1:]
                pred = tok[an]
                picks = np.empty_like(labels)
                for j in range(B - 1):
                    sc = unary[:, j] + np.einsum("nr,nkr->nk", pred_cb[pred] * h[:, j], succ_cb[cand[:, j]])
                    picks[:, j] = cand[np.arange(len(an)), j, sc.argmax(-1)]
                    pred = picks[:, j]
                acc_s.append(np.cumprod((picks == labels) & sup, 1).sum(1))
                if arg_labels is not None:
                    acc_sa.append(np.cumprod((picks == arg_labels) & sup_a, 1).sum(1))
        ctx.reset_graph()
    out = {"loss": num / den if den else float("nan"), "sequences": len(seq_ids) - len(seq_ids) % dp}
    u = recipe.acceptance_summary(acc_ids, acc_u, B)
    out["tau_argmax"] = u["tau"]
    out["acceptance"] = {"argmax": u}
    if acc_s:
        sel = recipe.acceptance_summary(acc_ids, acc_s, B)
        out["tau_selector"] = sel["tau"]
        out["acceptance"]["selector"] = sel
    if acc_ua:  # the same drafts scored against the target's argmax (greedy verification)
        ua = recipe.acceptance_summary(acc_ida, acc_ua, B)
        out["tau_argmax_vs_target_argmax"] = ua["tau"]
        out["acceptance"]["argmax_vs_target_argmax"] = ua
        if acc_sa:
            sa = recipe.acceptance_summary(acc_ida, acc_sa, B)
            out["tau_selector_vs_target_argmax"] = sa["tau"]
            out["acceptance"]["selector_vs_target_argmax"] = sa
        out["agreement"] = agree.summary()
        if dist:
            out["dist"] = dstats.summary()
    return out


# --- checkpoints ------------------------------------------------------------------------------------------------------


def _named(params: dict):
    """The trainable parameters as the ``NamedParameters`` ``ttml.checkpointing`` streams."""
    named = ttml.NamedParameters()
    for k, t in params.items():
        named[k] = t
    return named


def checkpoint_paths(run: Path) -> list:
    return sorted((run / "checkpoints").glob("step-[0-9][0-9][0-9][0-9].ckpt"))


def save_checkpoint(run: Path, step: int, params, opt, extra: dict, keep: int) -> Path:
    """Parameters and AdamW state (moments and step count) through ``ttml.checkpointing``: each tensor gathered to its
    full shape by its own mesh layout, so a checkpoint loads into any layout of the same model."""
    path = run / "checkpoints" / f"step-{step:04d}.ckpt"
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpointing.save_checkpoint(
        str(path),
        header={"step": step, "opt_steps": int(opt.get_steps()), **extra},
        model_params=_named(params),
        optimizer=opt,
    )
    for old in checkpoint_paths(run)[:-keep]:
        old.unlink(missing_ok=True)
    return path


def load_checkpoint(path: Path, params, opt) -> dict:
    """Inverse of ``save_checkpoint``, into the live parameters and optimizer (any mesh layout); returns the header."""
    return checkpointing.load_checkpoint(str(path), model_params=_named(params), optimizer=opt)


def export_final(run: Path, model, config_path: Path) -> None:
    d = run / "final"
    d.mkdir(parents=True, exist_ok=True)
    sd = model.export_torch_state_dict()
    save_file(
        {k: v.astype(ml_dtypes.bfloat16) for k, v in sd.items()},
        str(d / "model.safetensors"),
        metadata={"format": "pt"},
    )
    shutil.copy(config_path, d / "config.json")


# --- main -------------------------------------------------------------------------------------------------------------


def main(argv=None):
    # numpy madvises huge pages for big arrays; on a host with fragmented memory every page fault then stalls in
    # direct compaction (1.2 GB of taps took 55 s instead of 0.5 s), so allocate with base pages.
    np.core.multiarray._set_madvise_hugepage(False)
    args = parse_args(argv)
    run = args.run
    for sub in ("config", "logs", "eval", "checkpoints", "schedule"):
        (run / sub).mkdir(parents=True, exist_ok=True)
    heldout_dir = args.heldout_taps_dir or run / "heldout_latents"
    hf = json.load(open(args.drafter_config))
    cfg = DFlash2Config.from_hf(
        hf,
        kv_tile_ranges=True,
        init_seed=args.seed,
        use_selector=True,
        selector_loss_alpha=args.selector_loss_alpha,
        tap_major_features=True,
        distill_beta=args.distill_beta,
        first_error_alpha=args.first_error_alpha,
        selector_swap_label=args.selector_swap_label,
    )
    if args.seqs_per_step % args.dp:
        raise ValueError(f"--seqs-per-step {args.seqs_per_step} is not a multiple of dp {args.dp}")
    data = Data(run, args.context, args.min_loss_tokens, args.labels_dir, args.labels_bank)
    steps_per_epoch = len(data.train) // args.seqs_per_step

    def teacher_kw(group) -> dict:
        """``make_batch``'s target-label arguments for ``group``: the target's argmax as the hard labels
        (``--labels argmax``) and/or the top-32 distillation (``--distill-beta``)."""
        if args.labels != "argmax" and not args.distill_beta:
            return {}
        teach = [data.teacher(s) for s in group]
        return dict(
            teacher_ids=np.stack([t[0] for t in teach]),
            teacher_p=np.stack([t[1] for t in teach]),
            distill=bool(args.distill_beta),
            teacher_targets=args.labels == "argmax",
        )

    json.dump(
        {
            **{k: str(v) for k, v in vars(args).items()},
            "cfg": repr(cfg),
            "train_sequences": len(data.train),
            "heldout_sequences": len(data.heldout),
            "steps_per_epoch": steps_per_epoch,
        },
        open(run / "config" / "train.json", "w"),
        indent=1,
    )
    log(f"{len(data.train)} train / {len(data.heldout)} held-out sequences; {steps_per_epoch} steps per epoch")

    mgd = os.environ.setdefault(
        "TT_MESH_GRAPH_DESC_PATH",
        os.path.join(
            get_tt_metal_runtime_root(),
            "tt-train",
            "configs",
            "mgd",
            f"bh_galaxy_{args.dp}_{args.tp}_ring_ring.textproto",
        ),
    )
    if not os.path.isfile(mgd):
        raise FileNotFoundError(f"no mesh graph descriptor for --dp {args.dp} --tp {args.tp}: {mgd}")
    from .tap_ingest import command_queues

    ttml.open_device_mesh(ttml.Mesh((args.dp, args.tp), ("dp", "tp")), num_command_queues=command_queues())
    ctx = ttml.autograd.AutoContext.get_instance()
    composer = ttml.core.distributed.concat_mesh_to_tensor_composer(ctx.get_device(), 0)

    sd = {}
    if not args.from_scratch:
        with safe_open(str(args.drafter / "model.safetensors"), framework="pt") as f:
            for k in f.keys():
                sd[k] = f.get_tensor(k).float().numpy()
    idx = json.load(open(args.target / "model.safetensors.index.json"))["weight_map"]
    tw = {}
    for name in ("model.embed_tokens.weight", "lm_head.weight"):
        with safe_open(str(args.target / idx[name]), framework="pt") as f:
            tw[name] = f.get_tensor(name).float().numpy()
    model = DFlash2Drafter(cfg)
    if args.from_scratch:
        model.load_target(tw["model.embed_tokens.weight"], tw["lm_head.weight"])
    else:
        model.load_torch_state_dict(sd, tw["model.embed_tokens.weight"], tw["lm_head.weight"])
    del sd, tw
    params = model.trainable_parameters()
    sharded = tp_sharded_flags(params, model)
    opt = adamw(params, lr=args.lr, weight_decay=args.weight_decay, beta2=args.beta2, wd_2d_only=args.wd_2d_only)

    start = 0
    if args.resume:
        ckpts = checkpoint_paths(run)
        if ckpts:
            meta = load_checkpoint(ckpts[-1], params, opt)
            start = meta["step"]
            log(f"resumed from {ckpts[-1]} (step {start}, optimizer steps {meta['opt_steps']})")

    def schedule(epoch: int) -> list:
        f = run / "schedule" / f"epoch-{epoch}.json"
        if not f.exists():
            order = np.random.default_rng(args.seed + 1000 * epoch).permutation(data.train).tolist()
            json.dump(order, open(f, "w"))
        return json.load(open(f))

    ingest = None
    if args.taps_upload != "host":
        from .tap_ingest import BatchPlan, TapIngest

        ingest = TapIngest(
            cfg,
            args.dp,
            args.context,
            ring_path=args.taps_ring,
            ring_slots=args.taps_ring_slots,
            timeout_s=args.taps_timeout_s,
            upload=args.taps_upload,
            layout="device",
        )
        log(f"taps: {args.taps} through TapIngest, upload {args.taps_upload}, ring {args.taps_ring}")
        if args.taps == "files" and args.eval_only is None:
            # Every epoch's order, written here before the feeder thread reads it.
            orders = {e: schedule(e) for e in range(start // steps_per_epoch, (args.steps - 1) // steps_per_epoch + 1)}

            def feed_files():
                """Publish every training micro-batch's taps from their files, in the order the loop consumes them."""
                try:
                    mb = 0
                    for step in range(start, args.steps):
                        epoch, k = divmod(step, steps_per_epoch)
                        seqs = orders[epoch][k * args.seqs_per_step : (k + 1) * args.seqs_per_step]
                        for i in range(0, len(seqs), args.dp):
                            group = seqs[i : i + args.dp]
                            taps = np.stack(
                                [read_taps(args.train_taps_dir / f"{s}.safetensors", args.context) for s in group]
                            )
                            tokens = np.stack([data.tokens(s) for s in group]).astype(np.int32)
                            valid = [min(int(data.rows[s]["length"]), args.context) for s in group]
                            ingest.forward(taps.view(np.uint16), mb, group, valid, tokens)
                            mb += 1
                except BaseException as e:  # noqa: BLE001  (the loop then times out waiting for these taps)
                    log(f"taps feeder failed at micro-batch {mb}: {e!r}")
                    raise

            threading.Thread(target=feed_files, daemon=True).start()

    rng_eval_subset = np.random.default_rng(args.seed + 7).permutation(data.heldout)[: args.eval_seqs].tolist()
    log_f = open(run / "logs" / "train.jsonl", "a")

    def run_eval(step: int, full: bool):
        t0 = time.perf_counter()
        ids = data.heldout if full else rng_eval_subset
        r = evaluate(
            model, cfg, data, ids, heldout_dir, args.eval_anchors, args.dp, args.tp, args.gamma, dist=args.eval_dist
        )
        r.update(step=step, full=full, seconds=time.perf_counter() - t0)
        json.dump(r, open(run / "eval" / f"step-{step:04d}{'-full' if full else ''}.json", "w"), indent=1)
        log(
            f"eval step {step} ({'all' if full else len(ids)} held-out): "
            + json.dumps({k: v for k, v in r.items() if k not in ("acceptance", "agreement", "dist")})
        )
        return r

    if args.eval_only is not None:
        run_eval(args.eval_only, full=True)
        return
    use_dpace = args.objective == "dpace"
    dpace_arg = args.dpace_alpha if use_dpace else None
    rows_per_seq = args.anchors * cfg.block_size
    first_eval = run_eval(0, full=True) if start == 0 and args.eval_every else None
    mbs_per_step = args.seqs_per_step // args.dp
    total_mbs = (args.steps - start) * mbs_per_step
    for step in range(start, args.steps):
        t0 = time.perf_counter()
        epoch, k = divmod(step, steps_per_epoch)
        seqs = schedule(epoch)[k * args.seqs_per_step : (k + 1) * args.seqs_per_step]
        plan, total_w = plan_step(
            data,
            seqs,
            cfg,
            args.anchors,
            args.gamma,
            np.random.default_rng(args.seed * 7919 + step),
            args.objective,
            args.anchor_sampler,
        )
        loss_dev = None
        opt.zero_grad()
        for i in range(0, len(seqs), args.dp):
            group = seqs[i : i + args.dp]
            if ingest is not None:

                def fn(entry, group=group):
                    # The forwarder sends seq_id as dataset_index; the files feeder publishes them as seq_ids.
                    got = [int(s) for s in entry["dataset_index" if args.taps == "stream" else "seq_ids"]]
                    if got != group:
                        raise RuntimeError(f"step {step}: the feeder sent sequences {got}, the schedule says {group}")
                    return np.stack([plan[s][0] for s in got]), np.stack([plan[s][1] for s in got]), teacher_kw(got)

                batch, _ = ingest.next_batch(BatchPlan(fn))
            else:
                taps = np.stack([read_taps(args.train_taps_dir / f"{s}.safetensors", args.context) for s in group])
                batch = make_batch(
                    cfg,
                    taps,
                    np.stack([data.tokens(s) for s in group]),
                    np.stack([plan[s][0] for s in group]),
                    weights=np.stack([plan[s][1] for s in group]),
                    **teacher_kw(group),
                )
            loss = model.loss(batch, dpace_alpha=dpace_arg)
            if use_dpace:
                total_w += model.last_dpace_weight_sum
            loss_dev = loss.get_value() if loss_dev is None else ttnn.add(loss_dev, loss.get_value())
            loss.backward(False)
            ctx.reset_graph()
            if ingest is not None and ingest.mb < total_mbs:
                ingest.prefetch()  # upload="overlap": the next micro-batch's CQ1 copy, behind this one's compute
            del batch
        sum_data_parallel_gradients(params)
        if use_dpace:
            scale_gradients(params, rows_per_seq / total_w if total_w > 0 else 0.0)
        norm, finite = clip_gradients(params, sharded, args.clip)
        lr = recipe.learning_rate(step, args.lr, args.steps, args.warmup, args.min_lr)
        if finite:
            opt.set_lr(lr)
            opt.step()
        v = ttnn.to_torch(loss_dev, mesh_composer=composer).float().numpy().ravel()
        step_loss = float(v.reshape(args.dp * args.tp, -1)[:, 0].reshape(args.dp, args.tp)[:, 0].sum())
        if use_dpace:
            step_loss *= rows_per_seq / total_w if total_w > 0 else 0.0
        rec = dict(
            step=step + 1,
            epoch=epoch,
            loss=step_loss,
            grad_norm=norm,
            lr=lr,
            skipped=not finite,
            loss_weight=total_w,
            seconds=time.perf_counter() - t0,
            tap_wait_s=(sum(ingest.stats.wait_each[-mbs_per_step:]) if ingest else 0.0),
            tap_upload_s=(sum(ingest.stats.upload_each[-mbs_per_step:]) if ingest else 0.0),
        )
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        log(json.dumps(rec))
        if (step + 1) % args.ckpt_every == 0 or step + 1 == args.steps:
            save_checkpoint(run, step + 1, params, opt, {"epoch": epoch}, args.keep)
        if args.eval_every and (step + 1) % args.eval_every == 0 and step + 1 != args.steps:
            run_eval(step + 1, full=False)
    if not args.eval_every:
        export_final(run, model, args.drafter_config)
        log("evaluation off (--eval-every 0): no report")
        if ingest is not None:
            ingest.close()
        return
    last = run_eval(args.steps, full=True)
    export_final(run, model, args.drafter_config)
    base = first_eval or json.load(open(run / "eval" / "step-0000-full.json"))  # written by the first run
    small = lambda r: {k: v for k, v in r.items() if k != "acceptance"}
    report = {
        "baseline": small(base),
        "final": small(last),
        "steps": args.steps,
        "delta_tau_selector": last.get("tau_selector", float("nan")) - base.get("tau_selector", float("nan")),
        "delta_loss": last["loss"] - base["loss"],
    }
    json.dump(report, open(run / "report.json", "w"), indent=1)
    log("report " + json.dumps(report))
    if ingest is not None:
        ingest.close()


if __name__ == "__main__":
    main()
