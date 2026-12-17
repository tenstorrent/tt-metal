# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Single-chip Tenstorrent LoRA GRPO runner driving `ExternalLoRAGRPOTrainer` over `RLBridgeManager`.

Runs on a single Blackhole chip (32 GB DRAM, e.g. P150 / single P300 chip) training
`Qwen/Qwen3-4B-Instruct-2507` LoRA (`r=32`, `alpha=64`, all 7 projections) with
`RunnerType.MemoryEfficient`.

Wires together:
  - `ttml.models.from_hf(..., lora=HfLora(...))` -> passed directly as pre-built `model` to `ExternalLoRAGRPOTrainer`
  - `BaseManagerRolloutBatchSource` (subclassing `RolloutBatchSource`) over `RLBridgeClient`
  - `ExternalLoRAGRPOTrainer` (subclassing `ttml.trainers.GRPOTrainer`) with multi-turn `loss_mask`,
    pre-computed `advantages`, Masked Importance Sampling (`[0.5, is_clip_max]`), optional Schulman
    k3 KL-to-base via `LoraModel.disable_adapter()`, and post-step `weight_sync_hook` exporting PEFT
    adapters + publishing over BaseManager (`--upload-lora-over-bridge` -> `publish_lora_bytes`, or
    shared-FS `publish_lora`).
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import time
from pathlib import Path
from typing import Any

try:
    from .basemanager_source import (
        QWEN3_LORA_TARGETS,
        BaseManagerRolloutBatchSource,
        make_peft_weight_sync_hook,
        resolve_hf_dir,
    )
    from .bridge_client import RLBridgeClient
except ImportError:
    from basemanager_source import (
        QWEN3_LORA_TARGETS,
        BaseManagerRolloutBatchSource,
        make_peft_weight_sync_hook,
        resolve_hf_dir,
    )
    from bridge_client import RLBridgeClient

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Single-chip TT LoRA GRPO runner using ttml.trainers.GRPOTrainer over RLBridgeManager"
    )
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
    p.add_argument("--output-dir", default="/tmp/ttt-tt-grpo-trainer-run1")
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
    p.add_argument("--report-to", choices=("none", "wandb"), default="none", help="GRPOMonitor reporting sink")
    p.add_argument("--run-name", default=None, help="Optional wandb run name")
    return p.parse_args(argv)


class JsonlMetricsCallback:
    """TrainerCallback writing `train_metrics.jsonl` matching `ttt_lora_grpo.py`'s schema."""

    def __init__(self, *, metrics_path: Path, client: RLBridgeClient, total_steps: int) -> None:
        self._metrics_path = Path(metrics_path)
        self._client = client
        self._total_steps = int(total_steps)

    def on_train_begin(self, trainer: Any) -> None:
        self._metrics_path.parent.mkdir(parents=True, exist_ok=True)

    def on_before_optimizer_step(self, trainer: Any) -> None:
        pass

    def on_save(self, trainer: Any, step: int, ckpt_dir: str) -> None:
        pass

    def on_train_end(self, trainer: Any) -> None:
        pass

    def on_step_end(self, trainer: Any, step: int, **kwargs: Any) -> None:
        step_time_s = kwargs.get("step_time_s")
        if step_time_s is None:
            step_start = getattr(trainer, "_step_start_time", None)
            step_time_s = (time.perf_counter() - step_start) if step_start else 0.0

        published_info = kwargs.get("weight_sync_info")
        if not isinstance(published_info, dict):
            published_info = {}

        model_version = self._client.get_model_version()
        record: dict[str, Any] = {
            "step": int(step),
            "valid_samples": int(round(float(kwargs.get("valid_samples", 0.0)))),
            "grad_norm": float(kwargs.get("grad_norm", 0.0)),
            "step_time_s": round(float(step_time_s), 2),
            "model_version": int(model_version),
            "published": published_info,
            "loss": float(kwargs.get("loss", 0.0)),
            "pg_loss": float(kwargs.get("pg_loss", 0.0)),
            "kl_to_base": float(kwargs.get("kl_to_base", 0.0)),
            "logp_gap_abs": float(kwargs.get("logp_gap_abs", 0.0)),
            "is_oob_frac": float(kwargs.get("is_oob_frac", 0.0)),
            "ess_norm": float(kwargs.get("ess_norm", 0.0)),
            "n_comp_tokens": float(kwargs.get("n_comp_tokens", 0.0)),
            "reward": float(kwargs.get("reward", kwargs.get("reward_mean", 0.0))),
            "win_or_draw": float(kwargs.get("win_or_draw", 0.0)),
            "win": float(kwargs.get("win", 0.0)),
            "illegal": float(kwargs.get("illegal", 0.0)),
        }

        with self._metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        logger.info(
            "Step %02d/%02d | reward=%+.3f | win=%.2f | win+draw=%.2f | illegal=%.2f | "
            "loss=%.4f | kl=%.4f | gap=%.4f | ess=%.3f | grad=%.3f | ver=%d | %.1fs",
            step,
            self._total_steps,
            record["reward"],
            record["win"],
            record["win_or_draw"],
            record["illegal"],
            record["loss"],
            record["kl_to_base"],
            record["logp_gap_abs"],
            record["ess_norm"],
            record["grad_norm"],
            record["model_version"],
            record["step_time_s"],
        )


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)

    import ttml
    from transformers import AutoTokenizer
    from ttml.common.utils import round_up_to_tile, set_seed
    from ttml.trainers import GRPOConfig

    try:
        from .external_lora_grpo_trainer import ExternalLoRAGRPOTrainer
    except ImportError:
        from external_lora_grpo_trainer import ExternalLoRAGRPOTrainer

    out_dir = Path(args.output_dir)
    adapters_dir = out_dir / "adapters"
    adapters_dir.mkdir(parents=True, exist_ok=True)
    metrics_log = out_dir / "train_metrics.jsonl"

    hf_dir = resolve_hf_dir(args.model)
    base_model_name = args.base_model_name or args.model
    max_seq_len_aligned = round_up_to_tile(args.max_seq_len)

    tokenizer = AutoTokenizer.from_pretrained(str(hf_dir))

    ctx = ttml.autograd.AutoContext.get_instance()
    device_ids = [args.device_id] if args.device_id is not None else []
    logger.info("Opening single-chip TT device (mesh=[1, 1], device_ids=%s)...", device_ids)
    ctx.open_device([1, 1], device_ids)
    set_seed(args.seed)

    client = RLBridgeClient(args.bridge_address)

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

        trainable_tensors = sum(1 for p in built.model.parameters().values() if p.get_requires_grad())
        logger.info(
            "Model loaded: %d trainable LoRA tensors (master_dtype=%s)",
            trainable_tensors,
            args.master_dtype,
        )

        client.connect(timeout_s=args.connect_timeout_s)
        logger.info("Connected to RLBridgeManager at %s", args.bridge_address)

        source = BaseManagerRolloutBatchSource(
            client=client,
            num_steps=args.steps,
            samples_per_step=args.samples_per_step,
            max_staleness=args.max_staleness,
            max_seq_len=args.max_seq_len,
            sync_interval=args.sync_interval,
            stop_server_on_close=args.stop_server,
        )

        weight_sync_hook = make_peft_weight_sync_hook(
            client=client,
            hf_spec=built.hf_spec,
            adapters_dir=adapters_dir,
            base_model_name=base_model_name,
            sync_interval=args.sync_interval,
            upload_lora_over_bridge=args.upload_lora_over_bridge,
            tokenizer=tokenizer,
        )

        precision = {"master_dtype": "float32"} if args.master_dtype == "float32" else None
        grpo_cfg = GRPOConfig(
            epsilon=float(args.clip_eps),
            per_device_train_batch_size=1,
            num_iterations=1,
            gradient_accumulation_steps=int(args.samples_per_step),
            logging_steps=1,
            output_dir=str(out_dir),
            checkpointing=False,
            checkpoint_interval=1,
            prompts_to_train=int(args.steps),
            temperature=1.0,
            max_completion_length=int(args.max_seq_len),
            num_generations=1,
            warmup_steps=0,
            rollout_backend="ttml_in_process_sync",
            lr_scheduler_type="constant",
            use_clip_grad_norm=True,
            clip_grad_norm_max_norm=float(args.max_grad_norm),
            report_to=args.report_to,
            run_name=args.run_name,
            max_staleness=int(args.max_staleness),
            precision=precision,
        )

        metrics_cb = JsonlMetricsCallback(
            metrics_path=metrics_log,
            client=client,
            total_steps=args.steps,
        )

        trainer = ExternalLoRAGRPOTrainer(
            model=built.model,
            tokenizer=tokenizer,
            rollout_batch_source=source,
            config=grpo_cfg,
            optimizer_dict={
                "type": "AdamW",
                "lr": float(args.lr),
                "weight_decay": 0.0,
            },
            weight_sync_hook=weight_sync_hook,
            is_clip_min=0.5,
            is_clip_max=float(args.is_clip_max),
            kl_beta=float(args.kl_beta),
            callbacks=[metrics_cb],
            model_source=base_model_name,
        )
        trainer.train()
    finally:
        gc.collect()
        ctx.close_device()


if __name__ == "__main__":
    main()
