#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""All-TT Disaggregated P/D GRPO Trainer on Llama-3.1-8B-Instruct (Tic-Tac-Toe).

Connects all four layers with zero mocks or fakes:
  * Prefill (`tt-metal`): `llama_3p1_8b_d_p` via `prefill_runner.py` (1 BH Galaxy, 4x8 SP4/TP8)
  * Decode (`tt-blaze`): `blaze_models.llama.llama_3p1_8b.serve` (1 BH Galaxy, 13-stage reload ring)
  * Frontend & KV/Weight Transport (`tt-d-gen`): Dynamo `/v1/completions` + KVM (`kv_manager`)
  * Trainer (`tt-train`): `GRPOTrainer` with FSDP on 1 BH LoudBox (8 chips, `mesh_shape: [1, 8]`)
    or 1 BH Galaxy (`mesh_shape: [4, 8]`), pushing live weights to BOTH Prefill and Decode pools
    through `PDWeightCoordinator` + `MultiPoolKvmWeightSender`.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from datasets import Dataset
from transformers import AutoTokenizer

from ttml.common.config import DeviceConfig, TrainingConfig, get_model_config, load_config
from ttml.common.utils import get_tt_metal_runtime_root, set_seed
from ttml.trainers import GRPOTrainer, get_grpo_config
from ttml.trainers.grpo_trainer.grpo_ttml_model import weights_hf_host_dict
from ttml.trainers.grpo_trainer.remote_rollout.blaze_decode_weight_sender import LlamaBlazeDecodeWeightSender
from ttml.trainers.grpo_trainer.remote_rollout.disaggregated_weight_bridge import (
    DisaggregatedWeightSender,
    MultiPoolDisaggregatedWeightSender,
)
from ttml.trainers.grpo_trainer.remote_rollout.llama_pd_disagg import pack_hf_weights_for_llama_prefill

# Allow direct execution from anywhere without requiring package install of examples/
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from tictactoe_env import (  # noqa: E402
    build_tictactoe_prompt,
    generate_tictactoe_positions,
    tictactoe_reward,
)

DEFAULT_CONFIG = "tt-train/configs/training_configs/grpo_tictactoe_llama31_8b_disagg_pd.yaml"
DEFAULT_MODEL_PATH = "/mnt/models/meta-llama/Llama-3.1-8B-Instruct"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="All-TT Disaggregated P/D GRPO (Llama-3.1-8B-Instruct, Tic-Tac-Toe)")
    parser.add_argument(
        "--config", default=DEFAULT_CONFIG, help="YAML config path (absolute or relative to TT_METAL_RUNTIME_ROOT)"
    )
    parser.add_argument("--model-path", default=None, help="Override local HF model directory")
    parser.add_argument("--frontend-url", default=None, help="Dynamo frontend URL (e.g. http://<host>:8000)")
    parser.add_argument("--frontend-model", default=None, help="Served model name on Dynamo /v1/completions")
    parser.add_argument("--coordinator-url", default=None, help="PDWeightCoordinator URL (e.g. http://<host>:18090)")
    parser.add_argument("--prefill-kvm-url", default=None, help="Trainer->Prefill kv_manager HTTP URL")
    parser.add_argument("--decode-kvm-url", default=None, help="Trainer->Decode kv_manager HTTP URL")
    parser.add_argument(
        "--prefill-manifest", default=None, help="Path to prefill_weights.manifest.json exported by prefill_runner"
    )
    parser.add_argument(
        "--decode-layout", default=None, help="Path to decode_weight_layout.json exported by tt-blaze serve.py"
    )
    parser.add_argument("--train-prefill-pb", default=None, help="Output path for trainer_prefill_weights.pb")
    parser.add_argument("--train-decode-pb", default=None, help="Output path for trainer_decode_weights.pb")
    parser.add_argument(
        "--trainer-device-map", default=None, help="Output path for trainer_device_map.txt (mesh chip asic lines)"
    )
    parser.add_argument("--prefill-kvm-id", default=None, help="Target KVM formation/manager ID for Prefill pool")
    parser.add_argument("--decode-kvm-id", default=None, help="Target KVM formation/manager ID for Decode pool")
    parser.add_argument("--prefill-host-name", default=None, help="KVM host_name in trainer_prefill_weights.pb")
    parser.add_argument("--decode-host-name", default=None, help="KVM host_name in trainer_decode_weights.pb")
    parser.add_argument("--output-dir", default=None, help="Override GRPO output_dir")
    parser.add_argument("--prompts-to-train", type=int, default=None, help="Override grpo_config.prompts_to_train")
    parser.add_argument("--num-generations", type=int, default=None, help="Override grpo_config.num_generations")
    parser.add_argument(
        "--max-completion-length", type=int, default=None, help="Override grpo_config.max_completion_length"
    )
    parser.add_argument("--weight-sync-every", type=int, default=None, help="Override grpo_config.weight_sync_every")
    parser.add_argument(
        "--rollout-backend",
        default=None,
        choices=("http_remote_sync", "http_remote_async"),
        help="Override rollout_backend",
    )
    parser.add_argument("--mesh-shape", default=None, help="Override device_config.mesh_shape, e.g. '1,8' or '4,8'")
    parser.add_argument(
        "--enable-ddp", action="store_true", default=None, help="Enable DDP alongside FSDP (e.g. 4x8 HSDP)"
    )
    parser.add_argument("--ready-timeout-s", type=float, default=None, help="Override http_rollout ready_timeout_s")
    parser.add_argument(
        "--num-dataset-examples", type=int, default=64, help="Number of Tic-Tac-Toe board prompts to generate"
    )
    parser.add_argument(
        "--opponent", default="minimax", choices=("minimax", "random"), help="Tic-Tac-Toe opponent scorer"
    )
    return parser.parse_args()


def _apply_cli_overrides(raw: Dict[str, Any], args: argparse.Namespace) -> None:
    tc = raw.setdefault("training_config", {})
    gc = raw.setdefault("grpo_config", {})
    dc = raw.setdefault("device_config", {})
    hc = raw.setdefault("http_rollout_config", {})

    if args.model_path:
        tc["model_source"] = args.model_path
    if args.output_dir:
        gc["output_dir"] = args.output_dir
    if args.prompts_to_train is not None:
        gc["prompts_to_train"] = int(args.prompts_to_train)
    if args.num_generations is not None:
        gc["num_generations"] = int(args.num_generations)
    if args.max_completion_length is not None:
        gc["max_completion_length"] = int(args.max_completion_length)
    if args.weight_sync_every is not None:
        gc["weight_sync_every"] = int(args.weight_sync_every)
    if args.rollout_backend is not None:
        gc["rollout_backend"] = args.rollout_backend

    if args.mesh_shape:
        dc["mesh_shape"] = [int(x.strip()) for x in args.mesh_shape.split(",")]
    if args.enable_ddp:
        dc["enable_ddp"] = True

    if args.frontend_url:
        hc["worker_url"] = args.frontend_url
    if args.frontend_model:
        hc["model_name"] = args.frontend_model
    if args.coordinator_url:
        hc["control_url"] = args.coordinator_url
    if args.prefill_kvm_url:
        hc["weight_transfer_url"] = args.prefill_kvm_url
    if args.train_prefill_pb:
        hc["weight_table_path"] = args.train_prefill_pb
    if args.prefill_manifest:
        hc["manifest_path"] = args.prefill_manifest
    if args.prefill_kvm_id:
        hc["receiver_id"] = args.prefill_kvm_id
    if args.prefill_host_name:
        hc["sender_id"] = args.prefill_host_name
    if args.ready_timeout_s is not None:
        hc["ready_timeout_s"] = float(args.ready_timeout_s)


def _export_trainer_device_map(device: Any, path: str) -> None:
    """Write ``<mesh_id> <chip_id> <unique_asic_id>`` lines atomically for trainer kv_manager."""
    import ttnn

    rows, cols = int(device.shape[0]), int(device.shape[1])
    lines: List[str] = []
    for r in range(rows):
        for c in range(cols):
            fnid = device.get_fabric_node_id(ttnn.MeshCoordinate(r, c))
            mid, cid = int(fnid.mesh_id), int(fnid.chip_id)
            uid = int(ttnn.cluster.get_chip_unique_id_from_fabric_node_id(device, mid, cid))
            lines.append(f"{mid} {cid} {uid}\n")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_text("".join(lines), encoding="utf-8")
    os.replace(tmp_path, out_path)
    logging.info("Exported trainer device map (%d chips) -> %s", len(lines), out_path)


def _build_dual_pool_sender_factory(
    *,
    prefill_manifest_path: str,
    prefill_pb_path: str,
    prefill_kvm_url: str,
    prefill_kvm_id: str,
    prefill_host_name: str,
    decode_layout_path: str,
    decode_pb_path: str,
    decode_kvm_url: str,
    decode_kvm_id: str,
    decode_host_name: str,
    trainer_device_map_path: Optional[str],
    ready_timeout_s: float,
):
    """Return a ``weight_sender_factory(model, device)`` for ``GRPOTrainer``."""

    def factory(model: Any, device: Any) -> MultiPoolDisaggregatedWeightSender:
        logging.info(
            "Initializing dual-pool disaggregated weight senders on trainer mesh=%s:\n"
            "  Prefill: manifest=%s pb=%s transfer=%s target=%s\n"
            "  Decode : layout=%s pb=%s transfer=%s target=%s",
            tuple(device.shape),
            prefill_manifest_path,
            prefill_pb_path,
            prefill_kvm_url,
            prefill_kvm_id,
            decode_layout_path,
            decode_pb_path,
            decode_kvm_url,
            decode_kvm_id,
        )
        if trainer_device_map_path:
            _export_trainer_device_map(device, trainer_device_map_path)
        manifest = json.loads(Path(prefill_manifest_path).read_text(encoding="utf-8"))

        # ttml Llama already applies unpermute_proj_rows on Q/K during safetensors load,
        # so weights_hf_host_dict(model) emits Meta-interleaved Q/K -> hf_rope=False!
        def pack_prefill(hf_weights: Dict[str, Any]) -> Dict[str, Any]:
            return pack_hf_weights_for_llama_prefill(hf_weights, tp=8, hf_rope=False)

        prefill_sender = DisaggregatedWeightSender(
            mesh_device=device,
            manifest=manifest,
            pb_path=prefill_pb_path,
            transfer_url=prefill_kvm_url,
            host_name=prefill_host_name,
            receiver_id=prefill_kvm_id,
            mesh_id_override=None,
            allow_sharded=True,
            allow_row_major=True,
            pack_fn=pack_prefill,
            http_timeout_s=max(120.0, float(ready_timeout_s)),
        )
        decode_sender = LlamaBlazeDecodeWeightSender(
            mesh_device=device,
            layout_path=decode_layout_path,
            pb_path=decode_pb_path,
            transfer_url=decode_kvm_url,
            host_name=decode_host_name,
            receiver_id=decode_kvm_id,
            mesh_id_override=None,
            hf_rope=False,
            http_timeout_s=max(120.0, float(ready_timeout_s)),
        )

        return MultiPoolDisaggregatedWeightSender(
            senders_by_receiver={
                prefill_kvm_id: prefill_sender,
                decode_kvm_id: decode_sender,
            },
            extract_fn=weights_hf_host_dict,
            requires_pause_before_migrate=True,
        )

    return factory


def main() -> None:
    logging.basicConfig(
        level=os.environ.get("GRPO_LOGLEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
    args = parse_args()

    tt_metal_root = get_tt_metal_runtime_root()
    config_path = args.config if os.path.isabs(args.config) else os.path.join(tt_metal_root, args.config)
    raw = load_config(config_path)
    _apply_cli_overrides(raw, args)

    training_config = TrainingConfig(raw)
    set_seed(training_config.seed)
    device_config = DeviceConfig(raw)
    grpo_config = get_grpo_config(raw)

    model_source = raw["training_config"].get("model_source") or DEFAULT_MODEL_PATH
    assert training_config.model_config, "training_config.model_config must be set"
    transformer_config = get_model_config(training_config.model_config)
    optimizer_dict = raw["training_config"]["optimizer"]

    http_cfg = grpo_config.http_rollout
    if http_cfg is None:
        raise ValueError("grpo_config.http_rollout must be configured for disaggregated P/D GRPO")

    # Resolve dual-pool weight-sync paths from CLI args -> env -> config
    prefill_manifest = args.prefill_manifest or os.environ.get("PREFILL_WEIGHT_MANIFEST") or http_cfg.manifest_path
    decode_layout = args.decode_layout or os.environ.get("DECODE_WEIGHT_LAYOUT")
    prefill_pb = args.train_prefill_pb or os.environ.get("TRAINER_PREFILL_WEIGHT_PB") or http_cfg.weight_table_path
    decode_pb = args.train_decode_pb or os.environ.get("TRAINER_DECODE_WEIGHT_PB")
    prefill_kvm_url = args.prefill_kvm_url or os.environ.get("TRAINER_PREFILL_KVM_URL") or http_cfg.weight_transfer_url
    decode_kvm_url = args.decode_kvm_url or os.environ.get("TRAINER_DECODE_KVM_URL")
    prefill_kvm_id = (
        args.prefill_kvm_id or os.environ.get("PREFILL_KVM_TARGET_ID") or http_cfg.receiver_id or "prefill-weights"
    )
    decode_kvm_id = args.decode_kvm_id or os.environ.get("DECODE_KVM_TARGET_ID") or "decode-weights"
    prefill_host_name = (
        args.prefill_host_name or os.environ.get("TRAINER_PREFILL_KVM_HOST") or http_cfg.sender_id or "trainer-prefill"
    )
    decode_host_name = args.decode_host_name or os.environ.get("TRAINER_DECODE_KVM_HOST") or "trainer-decode"
    trainer_device_map = args.trainer_device_map or os.environ.get("TRAINER_DEVICE_MAP_PATH")

    missing = [
        name
        for name, val in (
            ("prefill_manifest", prefill_manifest),
            ("decode_layout", decode_layout),
            ("prefill_pb", prefill_pb),
            ("decode_pb", decode_pb),
            ("prefill_kvm_url", prefill_kvm_url),
            ("decode_kvm_url", decode_kvm_url),
        )
        if not val
    ]
    if missing:
        raise ValueError(f"Missing required dual-pool weight-sync settings: {', '.join(missing)}")

    logging.info(
        "Starting All-TT Disaggregated P/D Tic-Tac-Toe GRPO | model=%s mesh=%s fsdp=%s ddp=%s "
        "backend=%s frontend=%s coordinator=%s prompts=%d gens=%d max_new=%d sync_every=%d",
        model_source,
        device_config.mesh_shape,
        device_config.enable_fsdp,
        device_config.enable_ddp,
        grpo_config.rollout_backend,
        http_cfg.worker_url,
        http_cfg.control_url,
        grpo_config.prompts_to_train,
        grpo_config.num_generations,
        grpo_config.max_completion_length,
        grpo_config.weight_sync_every,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_source)
    positions = generate_tictactoe_positions(
        max(int(args.num_dataset_examples), int(grpo_config.prompts_to_train) * 2),
        seed=training_config.seed,
    )
    dataset = Dataset.from_list(
        [
            {
                "prompt": build_tictactoe_prompt(tokenizer, ex.board, ex.move_number),
                "board": ex.board,
                "move_number": ex.move_number,
                "best_value": ex.best_value,
            }
            for ex in positions
        ]
    )

    def reward_fn(completions: List[str], board: List[str], **kwargs) -> List[float]:
        return tictactoe_reward(completions, board, opponent=args.opponent)

    sender_factory = _build_dual_pool_sender_factory(
        prefill_manifest_path=str(prefill_manifest),
        prefill_pb_path=str(prefill_pb),
        prefill_kvm_url=str(prefill_kvm_url),
        prefill_kvm_id=str(prefill_kvm_id),
        prefill_host_name=str(prefill_host_name),
        decode_layout_path=str(decode_layout),
        decode_pb_path=str(decode_pb),
        decode_kvm_url=str(decode_kvm_url),
        decode_kvm_id=str(decode_kvm_id),
        decode_host_name=str(decode_host_name),
        trainer_device_map_path=str(trainer_device_map) if trainer_device_map else None,
        ready_timeout_s=float(http_cfg.ready_timeout_s),
    )

    trainer = GRPOTrainer(
        transformer_config=transformer_config,
        device_config=device_config,
        model_source=model_source,
        dataset_func=lambda: dataset,
        optimizer_dict=optimizer_dict,
        reward_funcs=[reward_fn],
        config=grpo_config,
        weight_sender_factory=sender_factory,
    )
    trainer.train()
    logging.info("ALL_TT_DISAGG_PD_GRPO_DONE")


if __name__ == "__main__":
    main()
