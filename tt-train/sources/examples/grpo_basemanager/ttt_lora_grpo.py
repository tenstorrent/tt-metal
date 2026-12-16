# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Single-chip Tenstorrent (tt-train / ttml) LoRA GRPO Trainer over RLBridgeManager.

Standalone 1:1 counterpart to `ttt_rl_poc.cli_gpu_trainer` for a single Blackhole chip
(32 GB DRAM, e.g. P150 / single P300 chip) training `Qwen/Qwen3-4B-Instruct-2507` LoRA
(`r=32`, `alpha=64`, all 7 projections) with `RunnerType.MemoryEfficient`.

Connects to Process 1 (`ttt-rollout-server`) over the BaseManager socket/TCP address,
pulls pre-scored `WireSample`s, runs micro-batch=1 gradient-accumulated clipped GRPO +
Masked Importance Sampling + optional Schulman k3 KL-to-base via `LoraModel.disable_adapter()`,
exports versioned PEFT adapters via `ttml.formats.peft.export_peft`, and calls
`client.publish_lora(step, adapter_dir)` for vLLM hot-swap.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    from .bridge_client import RLBridgeClient, WireSample
except ImportError:
    from bridge_client import RLBridgeClient, WireSample

logger = logging.getLogger(__name__)

QWEN3_LORA_TARGETS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def _round_up_to_tile(value: int, tile: int = 32) -> int:
    return ((int(value) + int(tile) - 1) // int(tile)) * int(tile)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Single-chip TT LoRA GRPO Trainer over RLBridgeManager (Process 2)")
    p.add_argument("--bridge-address", default="/tmp/ttt-rl-bridge.sock", help="Unix socket path or TCP host:port")
    p.add_argument(
        "--model",
        default="Qwen/Qwen3-4B-Instruct-2507",
        help="Local HuggingFace model directory or HF Hub repo id",
    )
    p.add_argument(
        "--base-model-name",
        default=None,
        help="base_model_name_or_path written to adapter_config.json (defaults to --model)",
    )
    p.add_argument("--output-dir", default="/tmp/ttt-tt-run1")
    p.add_argument("--steps", type=int, default=40, help="Number of optimizer steps")
    p.add_argument("--samples-per-step", type=int, default=8, help="WireSamples accumulated per optimizer step")
    p.add_argument("--sync-interval", type=int, default=1, help="Publish LoRA every N optimizer steps")
    p.add_argument("--max-staleness", type=int, default=2, help="Drop samples older than cur_ver - max_staleness")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=float, default=64.0)
    p.add_argument("--clip-eps", type=float, default=0.2, help="PPO/GRPO ratio clip epsilon")
    p.add_argument("--is-clip-max", type=float, default=2.0, help="Masked importance sampling upper cap")
    p.add_argument("--kl-beta", type=float, default=0.02, help="KL-to-base penalty coefficient (0 to disable)")
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--max-seq-len", type=int, default=8192, help="Skip samples longer than this")
    p.add_argument(
        "--master-dtype",
        choices=("float32", "bfloat16"),
        default="float32",
        help="Master weight dtype for trainable LoRA parameters (base model stays bf16)",
    )
    p.add_argument("--device-id", type=int, default=None, help="Optional single TT chip device id")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--connect-timeout-s", type=float, default=60.0)
    p.add_argument(
        "--upload-lora-over-bridge",
        action="store_true",
        help="Stream exported PEFT adapter bytes over BaseManager to remote rollout server",
    )
    p.add_argument("--stop-server", action="store_true", help="Call request_stop() when training finishes")
    return p.parse_args(argv)


def prepare_shifted_sample(
    sample: WireSample,
    pad_token_id: int,
    *,
    tile_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int] | None:
    """Build tile-aligned shifted `(inputs, targets, comp_mask_2d, old_nlog_2d, n_comp)` for one WireSample.

    Matches `cli_gpu_trainer.py`:
      - Position 0 of `sample.input_ids` has no predecessor token and is never trained on.
      - Column `j` (`0 <= j < len(input_ids) - 1`) predicts `input_ids[j + 1]` from `input_ids[:j + 1]`.
      - Right-pads to `Tp = round_up_to_tile(len(input_ids) - 1)` with `pad_token_id` and zero mask.
      - Stores negative old log-probs `-old_log_probs[1:]` to align with `policy_nlog_probs`.
    """
    ids = np.asarray(sample.input_ids, dtype=np.int64).reshape(-1)
    comp = np.asarray(sample.completion_mask, dtype=bool).reshape(-1)
    old_lp = np.asarray(sample.old_log_probs, dtype=np.float32).reshape(-1)

    seq_len = int(ids.shape[0])
    if seq_len < 2:
        return None
    if comp.shape[0] != seq_len or old_lp.shape[0] != seq_len:
        raise ValueError(
            f"Mismatched sample array lengths: input_ids={seq_len}, "
            f"completion_mask={comp.shape[0]}, old_log_probs={old_lp.shape[0]}"
        )

    # Position 0 has no predecessor; shifted slice [1:] enforces comp_mask[0] = False.
    comp_shifted = comp[1:]
    n_comp = int(comp_shifted.sum())
    if n_comp == 0:
        return None

    L = seq_len - 1
    Tp = _round_up_to_tile(L, tile_size)

    inputs = np.full((1, Tp), int(pad_token_id), dtype=np.uint32)
    targets = np.full((1, Tp), int(pad_token_id), dtype=np.uint32)
    comp_mask_2d = np.zeros((1, Tp), dtype=bool)
    old_nlog_2d = np.zeros((1, Tp), dtype=np.float32)

    inputs[0, :L] = ids[:-1].astype(np.uint32)
    targets[0, :L] = ids[1:].astype(np.uint32)
    comp_mask_2d[0, :L] = comp_shifted
    old_nlog_2d[0, :L] = -old_lp[1:]

    return inputs, targets, comp_mask_2d, old_nlog_2d, n_comp


def compute_mis_mask_and_diagnostics(
    *,
    new_nlog_np: np.ndarray,
    old_nlog_np: np.ndarray,
    comp_mask_2d: np.ndarray,
    is_clip_max: float,
) -> tuple[np.ndarray, int, float, float, float]:
    """Compute Masked Importance Sampling indicator `[0.5, is_clip_max]` and step diagnostics on host.

    `new_nlog_np` and `old_nlog_np` are `[1, Tp]` negative log-probs (`-log p`), so
    `old_nlog - new_nlog == new_lp - old_lp`.
    """
    raw_log_ratio_2d = old_nlog_np - new_nlog_np
    log_ratio_2d = np.clip(raw_log_ratio_2d, -10.0, 10.0)
    ratio_2d = np.exp(log_ratio_2d)

    is_in_bounds_2d = comp_mask_2d & (ratio_2d >= 0.5) & (ratio_2d <= is_clip_max)
    n_in_bounds = int(is_in_bounds_2d.sum())

    raw_log_ratio_c = raw_log_ratio_2d[comp_mask_2d]
    ratio_c = ratio_2d[comp_mask_2d]
    is_in_bounds_c = is_in_bounds_2d[comp_mask_2d]
    n_comp = int(comp_mask_2d.sum())

    gap_abs = float(np.abs(raw_log_ratio_c).mean())
    is_oob_frac = float((~is_in_bounds_c).mean())
    ess_num = float(ratio_c.sum() ** 2)
    ess_den = float(n_comp * (ratio_c**2).sum()) + 1e-8
    ess_norm = ess_num / ess_den

    return is_in_bounds_2d.astype(np.float32), n_in_bounds, gap_abs, is_oob_frac, ess_norm


def resolve_hf_dir(model_ref: str) -> Path:
    """Resolve a local HuggingFace checkpoint directory or download from HuggingFace Hub."""
    local = Path(model_ref)
    if local.is_dir():
        return local
    from huggingface_hub import snapshot_download

    logger.info("Resolving HuggingFace repo %s via snapshot_download...", model_ref)
    return Path(snapshot_download(model_ref))


def _grpo_sample_step(
    model: Any,
    sample: WireSample,
    *,
    pad_token_id: int,
    grad_accum_steps: int,
    clip_eps: float,
    is_clip_max: float,
    kl_beta: float,
) -> dict[str, float] | None:
    """Run one micro-batch=1 forward + clipped GRPO/MIS/KL loss + backward + graph reset."""
    import ttml
    import ttnn
    from ttml.common.utils import deallocate_tensors, no_grad
    from ttml.trainers.grpo_trainer.grpo_trainer import policy_nlog_probs

    prepared = prepare_shifted_sample(sample, pad_token_id)
    if prepared is None:
        return None
    inputs, targets, comp_mask_2d, old_nlog_2d, n_comp = prepared
    Tp = int(inputs.shape[1])

    to_deallocate: list[Any] = []

    # Run reference forward BEFORE policy forward so saved activations from the grad pass
    # are not resident in DRAM at the same time as the base-model forward pass.
    nlog_ref = None
    if kl_beta > 0.0:
        with no_grad(), model.disable_adapter():
            nlog_ref = policy_nlog_probs(model, inputs, targets)
        nlog_ref.set_requires_grad(False)
        to_deallocate.append(nlog_ref)

    nlog_new = policy_nlog_probs(model, inputs, targets)
    to_deallocate.append(nlog_new)

    new_val = nlog_new.get_value()
    layout = new_val.layout
    dtype = new_val.dtype
    new_nlog_np = nlog_new.to_numpy(ttnn.DataType.FLOAT32)

    pg_mask_f32, n_in_bounds, gap_abs, is_oob_frac, ess_norm = compute_mis_mask_and_diagnostics(
        new_nlog_np=new_nlog_np,
        old_nlog_np=old_nlog_2d,
        comp_mask_2d=comp_mask_2d,
        is_clip_max=is_clip_max,
    )

    nlog_old = ttml.autograd.Tensor.from_numpy(old_nlog_2d, layout, dtype)
    nlog_old.set_requires_grad(False)
    pg_mask_tt = ttml.autograd.Tensor.from_numpy(pg_mask_f32, layout, dtype)
    pg_mask_tt.set_requires_grad(False)
    to_deallocate.extend([nlog_old, pg_mask_tt])

    delta = ttml.ops.unary.clip(nlog_old - nlog_new, -10.0, 10.0)
    ratio = ttml.ops.unary.exp(delta)
    clipped_ratio = ttml.ops.unary.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)

    adv = float(sample.advantage)
    pg_loss_1 = ratio * (-adv)
    pg_loss_2 = clipped_ratio * (-adv)
    pg_loss_tok = ttml.ops.binary.max(pg_loss_1, pg_loss_2)
    masked_pg = pg_loss_tok * pg_mask_tt
    masked_pg_4d = ttml.ops.reshape.reshape(masked_pg, [1, 1, 1, Tp])
    pg_scale = (float(Tp) / float(n_in_bounds)) if n_in_bounds > 0 else 0.0
    pg_loss = ttml.ops.unary.mean(masked_pg_4d) * pg_scale
    to_deallocate.append(pg_loss)

    kl_val = 0.0
    if kl_beta > 0.0 and nlog_ref is not None:
        # Schulman k3 KL estimator: exp(ref_lp - new_lp) - (ref_lp - new_lp) - 1
        # With negative log-probs: ref_lp - new_lp == new_nlog - ref_nlog.
        kl_diff = ttml.ops.unary.clip(nlog_new - nlog_ref, -10.0, 10.0)
        ones_tt = ttml.autograd.Tensor.from_numpy(np.ones((1, Tp), dtype=np.float32), layout, dtype)
        ones_tt.set_requires_grad(False)
        comp_mask_tt = ttml.autograd.Tensor.from_numpy(comp_mask_2d.astype(np.float32), layout, dtype)
        comp_mask_tt.set_requires_grad(False)
        kl_tok = ttml.ops.unary.exp(kl_diff) - kl_diff - ones_tt
        masked_kl_4d = ttml.ops.reshape.reshape(kl_tok * comp_mask_tt, [1, 1, 1, Tp])
        kl_loss = ttml.ops.unary.mean(masked_kl_4d) * (float(Tp) / float(n_comp))
        kl_val = float(kl_loss.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0])
        total_loss = pg_loss + kl_loss * float(kl_beta)
        to_deallocate.extend([ones_tt, comp_mask_tt, kl_loss, total_loss])
    else:
        total_loss = pg_loss

    pg_val = float(pg_loss.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0])
    total_val = float(total_loss.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0])

    scaled_loss = total_loss * (1.0 / float(max(1, grad_accum_steps)))
    scaled_loss.backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    deallocate_tensors([*to_deallocate, scaled_loss])

    return {
        "loss": total_val,
        "pg_loss": pg_val,
        "kl_to_base": kl_val,
        "logp_gap_abs": gap_abs,
        "is_oob_frac": is_oob_frac,
        "ess_norm": ess_norm,
        "n_comp_tokens": float(n_comp),
        "reward": float(sample.metrics.get("reward_trained", 0.0)),
        "win_or_draw": float(sample.metrics.get("ttt/win_or_draw", 0.0)),
        "win": float(sample.metrics.get("ttt/win", 0.0)),
        "illegal": float(sample.metrics.get("ttt/had_illegal_move", 0.0)),
    }


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)

    import ttml
    import ttnn
    from transformers import AutoTokenizer
    from ttml.common.utils import (
        apply_precision,
        create_optimizer,
        deallocate_tensors,
        resolve_pad_token_id,
        round_up_to_tile,
        set_seed,
    )
    import ttml.formats.peft as peft_format

    out_dir = Path(args.output_dir)
    adapters_dir = out_dir / "adapters"
    adapters_dir.mkdir(parents=True, exist_ok=True)
    metrics_log = out_dir / "train_metrics.jsonl"

    hf_dir = resolve_hf_dir(args.model)
    base_model_name = args.base_model_name or args.model
    max_seq_len_aligned = round_up_to_tile(args.max_seq_len)

    tokenizer = AutoTokenizer.from_pretrained(str(hf_dir))
    pad_token_id = resolve_pad_token_id(tokenizer)

    ctx = ttml.autograd.AutoContext.get_instance()
    device_ids = [args.device_id] if args.device_id is not None else []
    logger.info("Opening single-chip TT device (mesh=[1, 1], device_ids=%s)...", device_ids)
    ctx.open_device([1, 1], device_ids)
    set_seed(args.seed)

    client = RLBridgeClient(args.bridge_address)
    connected = False

    try:
        logger.info(
            "Loading %s via ttml.models.from_hf (max_seq_len=%d, r=%d, alpha=%.1f, MemoryEfficient)...",
            hf_dir,
            max_seq_len_aligned,
            args.lora_r,
            args.lora_alpha,
        )
        built = ttml.models.from_hf(
            hf_dir,
            max_sequence_length=max_seq_len_aligned,
            runner_type=ttml.models.RunnerType.MemoryEfficient,
            lora=ttml.models.HfLora(
                targets=QWEN3_LORA_TARGETS,
                rank=args.lora_r,
                alpha=float(args.lora_alpha),
            ),
        )
        model = built.model
        model.train()

        if args.master_dtype == "float32":
            apply_precision(model, {"master_dtype": "float32"})
        else:
            apply_precision(model, None)

        optimizer = create_optimizer(
            model,
            {
                "type": "AdamW",
                "lr": float(args.lr),
                "weight_decay": 0.0,
            },
        )
        optimizer.zero_grad()

        trainable_tensors = sum(1 for p in model.parameters().values() if p.get_requires_grad())
        logger.info(
            "Model ready: %d trainable LoRA tensors (master_dtype=%s), pad_token_id=%d",
            trainable_tensors,
            args.master_dtype,
            pad_token_id,
        )

        client.connect(timeout_s=args.connect_timeout_s)
        connected = True
        logger.info("Connected to RLBridgeManager at %s", args.bridge_address)

        for step in range(1, args.steps + 1):
            t_step = time.monotonic()
            batch: list[WireSample] = []
            while len(batch) < args.samples_per_step:
                item = client.get_sample(timeout_s=5.0, max_staleness=args.max_staleness)
                if item is None:
                    hb_age = time.time() - client.get_heartbeat()
                    logger.info(
                        "Step %d: waiting for samples (%d/%d, hb_age=%.1fs)",
                        step,
                        len(batch),
                        args.samples_per_step,
                        hb_age,
                    )
                    continue
                if isinstance(item, int):
                    continue
                if int(item.input_ids.shape[0]) > args.max_seq_len:
                    logger.warning(
                        "Skipping sample len=%d > max_seq_len=%d",
                        int(item.input_ids.shape[0]),
                        args.max_seq_len,
                    )
                    continue
                batch.append(item)

            optimizer.zero_grad()
            step_diags: list[dict[str, float]] = []
            valid_count = 0
            consumed_tokens = 0
            grad_accum_steps = max(1, len(batch))

            for sample in batch:
                diag = _grpo_sample_step(
                    model,
                    sample,
                    pad_token_id=pad_token_id,
                    grad_accum_steps=grad_accum_steps,
                    clip_eps=args.clip_eps,
                    is_clip_max=args.is_clip_max,
                    kl_beta=args.kl_beta,
                )
                consumed_tokens += int(np.asarray(sample.completion_mask, dtype=bool).sum())
                if diag is None:
                    continue
                step_diags.append(diag)
                valid_count += 1

            grad_norm = 0.0
            if valid_count > 0:
                grad_norm_t = ttml.core.clip_grad_norm(model.parameters(), float(args.max_grad_norm))
                grad_norm = float(grad_norm_t.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0])
                deallocate_tensors([grad_norm_t])
                optimizer.step()
                optimizer.zero_grad()

            client.add_token_allowance(consumed_tokens)

            published_info: dict[str, Any] = {}
            if step % args.sync_interval == 0:
                adapter_path = adapters_dir / f"v{step}"
                peft_format.export_peft(
                    model,
                    built.hf_spec,
                    adapter_path,
                    base_model_name_or_path=base_model_name,
                )
                if args.upload_lora_over_bridge:
                    published_info = client.publish_lora_bytes(step, adapter_path)
                else:
                    tokenizer.save_pretrained(str(adapter_path))
                    published_info = client.publish_lora(step, str(adapter_path))

            agg: dict[str, Any] = {
                "step": step,
                "valid_samples": valid_count,
                "grad_norm": grad_norm,
                "step_time_s": round(time.monotonic() - t_step, 2),
                "model_version": client.get_model_version(),
                "published": published_info,
            }
            if step_diags:
                for k in step_diags[0]:
                    agg[k] = float(np.mean([d[k] for d in step_diags]))

            with metrics_log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(agg) + "\n")

            logger.info(
                "Step %02d/%02d | reward=%+.3f | win=%.2f | win+draw=%.2f | illegal=%.2f | "
                "loss=%.4f | kl=%.4f | gap=%.4f | ess=%.3f | grad=%.3f | ver=%d | %.1fs",
                step,
                args.steps,
                agg.get("reward", 0.0),
                agg.get("win", 0.0),
                agg.get("win_or_draw", 0.0),
                agg.get("illegal", 0.0),
                agg.get("loss", 0.0),
                agg.get("kl_to_base", 0.0),
                agg.get("logp_gap_abs", 0.0),
                agg.get("ess_norm", 0.0),
                grad_norm,
                agg["model_version"],
                agg["step_time_s"],
            )
    finally:
        if connected and args.stop_server:
            client.request_stop()
            logger.info("Requested rollout server stop.")
        gc.collect()
        ctx.close_device()


if __name__ == "__main__":
    main()
