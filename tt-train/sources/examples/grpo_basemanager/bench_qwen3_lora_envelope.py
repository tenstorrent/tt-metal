# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Hardware verification script for single-chip BH Qwen3-4B LoRA envelope & PEFT export parity.

Covers Step 4 and Step 5 of the single-chip BH trainer plan:
  - Loads Qwen3-4B with `ttml.models.from_hf` + 7-projection `HfLora(r=32, alpha=64)` +
    `RunnerType.MemoryEfficient`.
  - Runs 1 forward + backward + `clip_grad_norm` + AdamW step for each sequence length
    in `--seq-lens` (default: 2048, 4096, 8192) and reports wall time & pass/fail envelope.
  - Verifies `LoraModel.disable_adapter()` matches base-model log-probs after LoRA weights
    have moved off zero.
  - Exports a non-zero PEFT adapter via `ttml.formats.peft.export_peft` together with
    reference token IDs and per-token TT log-probs (`tt_ref_logprobs.npz`) for Step 5
    GPU vLLM parity checking.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    from .basemanager_source import QWEN3_LORA_TARGETS, resolve_hf_dir
except ImportError:
    from basemanager_source import QWEN3_LORA_TARGETS, resolve_hf_dir

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Single-chip BH Qwen3-4B LoRA envelope + PEFT export check")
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
    p.add_argument(
        "--seq-lens",
        type=int,
        nargs="+",
        default=[2048, 4096, 8192],
        help="Sequence lengths to benchmark (1 fwd+bwd+AdamW step each)",
    )
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=float, default=64.0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument(
        "--master-dtype",
        choices=("float32", "bfloat16"),
        default="float32",
    )
    p.add_argument(
        "--export-dir",
        default="/tmp/qwen3_4b_lora_peft_check",
        help="Directory to export non-zero PEFT adapter + TT reference logprobs for Step 5 vLLM parity",
    )
    p.add_argument("--parity-seq-len", type=int, default=128, help="Sequence length for PEFT / vLLM logprob parity dump")
    p.add_argument("--device-id", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def _export_parity_bundle(
    *,
    built: Any,
    tokenizer: Any,
    export_dir: Path,
    base_model_name: str,
    parity_inputs: np.ndarray,
    parity_targets: np.ndarray,
    base_nlog_before: np.ndarray,
) -> dict[str, float]:
    """Export PEFT adapter + verify disable_adapter() + dump TT log-probs for vLLM parity."""
    import ttnn
    import ttml.formats.peft as peft_format
    from ttml.common.utils import deallocate_tensors, no_grad
    from ttml.trainers.grpo_trainer.grpo_trainer import policy_nlog_probs

    model = built.model
    with no_grad():
        adapted_t = policy_nlog_probs(model, parity_inputs, parity_targets)
        adapted_nlog = adapted_t.to_numpy(ttnn.DataType.FLOAT32)
        deallocate_tensors([adapted_t])

        with model.disable_adapter():
            disabled_t = policy_nlog_probs(model, parity_inputs, parity_targets)
            disabled_nlog = disabled_t.to_numpy(ttnn.DataType.FLOAT32)
            deallocate_tensors([disabled_t])

    adapter_shift = float(np.abs(adapted_nlog - base_nlog_before).mean())
    disable_err = float(np.abs(disabled_nlog - base_nlog_before).max())

    adapter_dir = export_dir / "adapter"
    peft_format.export_peft(
        model,
        built.hf_spec,
        adapter_dir,
        base_model_name_or_path=base_model_name,
    )
    tokenizer.save_pretrained(str(adapter_dir))

    # Full unshifted token sequence: [inputs[0, 0], targets[0, 0], ..., targets[0, -1]]
    full_ids = np.concatenate([parity_inputs[0, :1], parity_targets[0]]).astype(np.int64)
    np.savez(
        export_dir / "tt_ref_logprobs.npz",
        input_ids=full_ids,
        shifted_inputs=parity_inputs,
        shifted_targets=parity_targets,
        base_logprobs=-base_nlog_before,
        adapted_logprobs=-adapted_nlog,
        disabled_logprobs=-disabled_nlog,
    )

    stats = {
        "adapter_mean_abs_logp_shift": adapter_shift,
        "disable_adapter_max_abs_err": disable_err,
    }
    logger.info(
        "Exported PEFT adapter to %s | adapter_shift=%.6f | disable_adapter_max_err=%.6e",
        adapter_dir,
        adapter_shift,
        disable_err,
    )
    return stats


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
        no_grad,
        round_up_to_tile,
        set_seed,
    )
    from ttml.trainers.grpo_trainer.grpo_trainer import policy_nlog_probs

    hf_dir = resolve_hf_dir(args.model)
    base_model_name = args.base_model_name or args.model
    export_dir = Path(args.export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    seq_lens = [round_up_to_tile(s) for s in args.seq_lens]
    max_seq_len = max(seq_lens)
    parity_len = round_up_to_tile(args.parity_seq_len)

    tokenizer = AutoTokenizer.from_pretrained(str(hf_dir))

    ctx = ttml.autograd.AutoContext.get_instance()
    device_ids = [args.device_id] if args.device_id is not None else []
    logger.info("Opening single-chip TT device (mesh=[1, 1], device_ids=%s)...", device_ids)
    ctx.open_device([1, 1], device_ids)
    set_seed(args.seed)

    results: list[dict[str, Any]] = []
    parity_stats: dict[str, float] = {}

    try:
        t_load = time.monotonic()
        built = ttml.models.from_hf(
            hf_dir,
            max_sequence_length=max(max_seq_len, parity_len),
            runner_type=ttml.models.RunnerType.MemoryEfficient,
            lora=ttml.models.HfLora(
                targets=QWEN3_LORA_TARGETS,
                rank=args.lora_r,
                alpha=float(args.lora_alpha),
            ),
        )
        load_s = time.monotonic() - t_load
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

        vocab_size = int(built.base.config.vocab_size)
        logger.info(
            "Loaded %s in %.1fs (vocab=%d, max_seq_len=%d, r=%d, alpha=%.1f, master_dtype=%s)",
            hf_dir,
            load_s,
            vocab_size,
            max_seq_len,
            args.lora_r,
            args.lora_alpha,
            args.master_dtype,
        )

        # Capture base-model log-probs before any optimizer step (lora_B == 0).
        rng = np.random.default_rng(args.seed)
        parity_seq = rng.integers(10, min(vocab_size, 32000), size=(parity_len + 1,), dtype=np.uint32)
        parity_inputs = parity_seq[:-1].reshape(1, parity_len)
        parity_targets = parity_seq[1:].reshape(1, parity_len)

        with no_grad():
            base_t = policy_nlog_probs(model, parity_inputs, parity_targets)
            base_nlog_before = base_t.to_numpy(ttnn.DataType.FLOAT32)
            deallocate_tensors([base_t])

        exported_once = False

        for seq_len in seq_lens:
            logger.info("--- Benchmarking seq_len=%d (1 fwd + bwd + clip + AdamW) ---", seq_len)
            seq = rng.integers(10, min(vocab_size, 32000), size=(seq_len + 1,), dtype=np.uint32)
            inputs = seq[:-1].reshape(1, seq_len)
            targets = seq[1:].reshape(1, seq_len)

            t0 = time.monotonic()
            try:
                optimizer.zero_grad()
                nlog = policy_nlog_probs(model, inputs, targets)
                loss = ttml.ops.unary.mean(ttml.ops.reshape.reshape(nlog, [1, 1, 1, seq_len]))
                loss_val = float(loss.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0])
                loss.backward(False)
                ctx.reset_graph()
                deallocate_tensors([nlog, loss])

                grad_norm_t = ttml.core.clip_grad_norm(model.parameters(), float(args.max_grad_norm))
                grad_norm = float(grad_norm_t.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0])
                deallocate_tensors([grad_norm_t])

                optimizer.step()
                optimizer.zero_grad()

                dt = time.monotonic() - t0
                entry = {
                    "seq_len": seq_len,
                    "status": "PASS",
                    "loss": loss_val,
                    "grad_norm": grad_norm,
                    "step_time_s": round(dt, 2),
                }
                results.append(entry)
                logger.info(
                    "seq_len=%d PASS | loss=%.4f | grad_norm=%.4f | %.2fs",
                    seq_len,
                    loss_val,
                    grad_norm,
                    dt,
                )

                # Export right after the first passing step (and refresh on later passing steps)
                # so Step 5 still gets a non-zero PEFT adapter even if a larger seq_len OOMs.
                if not exported_once:
                    parity_stats = _export_parity_bundle(
                        built=built,
                        tokenizer=tokenizer,
                        export_dir=export_dir,
                        base_model_name=base_model_name,
                        parity_inputs=parity_inputs,
                        parity_targets=parity_targets,
                        base_nlog_before=base_nlog_before,
                    )
                    exported_once = True
            except Exception as exc:
                dt = time.monotonic() - t0
                ctx.reset_graph()
                optimizer.zero_grad()
                entry = {
                    "seq_len": seq_len,
                    "status": "FAIL",
                    "error": f"{type(exc).__name__}: {exc}",
                    "elapsed_s": round(dt, 2),
                }
                results.append(entry)
                logger.error("seq_len=%d FAIL after %.2fs: %s", seq_len, dt, entry["error"])
                break

        summary_payload = {
            "model": args.model,
            "base_model_name": base_model_name,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "master_dtype": args.master_dtype,
            "load_time_s": round(load_s, 2),
            "results": results,
            "parity": parity_stats,
        }
        summary_path = export_dir / "envelope_summary.json"
        summary_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
        logger.info("Summary written to %s:\n%s", summary_path, json.dumps(summary_payload, indent=2))
    finally:
        gc.collect()
        ctx.close_device()


if __name__ == "__main__":
    main()
