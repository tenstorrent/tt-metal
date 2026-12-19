# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Launch the pinned vLLM/TT stack against the local Inkling 2 Mini checkpoint."""

import argparse
import json
import os
import shlex
import sys
from pathlib import Path

from ..tt.configuration import SMALL_L1, TRACE_BYTES, WORKER_L1
from .template import text_template

MODEL = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("TT_METAL_HOME", MODEL.parents[2]))
LOCAL = Path(os.environ.get("INKLING_LOCAL", MODEL / ".local"))
SNAPSHOT = "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"
CHECKPOINT = ROOT.parent / "hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots" / SNAPSHOT
NAME = "thinkingmachines/Inkling-2-Mini"
ARCH = "Inkling2ForCausalLM"
UNIFORM = "models.autoports.thinkingmachines_inkling_2_mini.tt.generator_vllm:" + ARCH


TARGET = "models.autoports.thinkingmachines_inkling_2_mini.tt.hybrid:" + ARCH


def metadata(checkpoint, dest, standin):
    """Adapt scheduling metadata only. The generator reads the original checkpoint."""
    source = json.loads((checkpoint / "config.json").read_text())
    if source["model_type"] != "inkling2_loop":
        raise ValueError("Expected an Inkling 2 loop checkpoint")
    text = source["text_config"]
    loop = text["loop_config"]
    # vLLM 0.32 knows the original Inkling text config. Its vocab_size
    # is normalized to unpadded_vocab_size. Describe all logical cache layers.
    config = dict(
        text,
        model_type="inkling_model",
        architectures=[ARCH],
        num_hidden_layers=text["num_hidden_layers"]
        + (loop["core_end"] - loop["core_start"]) * (loop["num_passes"] - 1),
        max_position_embeddings=text["model_max_length"],
        eos_token_id=source["eos_token_id"],
        inkling_checkpoint=str(checkpoint),
        inkling_standin=standin,
    )
    if not standin:
        # ModelConfig.get_sliding_window reads the standard HF spelling.
        # Keep the original field as well for the Inkling text config.
        config["sliding_window"] = text["sliding_window_size"]
        # All 48 logical visits follow the physical six-layer pattern.
        config["local_layer_ids"] = [i for i in range(config["num_hidden_layers"]) if i % 6 != 5]
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    for filename in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "generation_config.json",
    ):
        path = dest / filename
        if path.is_symlink() and path.resolve() == (checkpoint / filename).resolve():
            continue
        path.symlink_to(checkpoint / filename)
    (dest / "visible.jinja").write_text(text_template(checkpoint))
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--port", type=int, default=8912)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--context", type=int, default=1048576)
    parser.add_argument("--pool", type=int, help="Total KV tokens before plugin output reservations")
    parser.add_argument("--chunk", type=int, default=2048)
    parser.add_argument("--standin", action="store_true", help="Serve random weights under a distinct model name")
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--trace-bytes", type=int, default=TRACE_BYTES)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.batch <= 16 or not 1 <= args.context <= 1048576:
        parser.error("Batch must be in [1,16] and context in [1,1048576]")
    checkpoint = args.checkpoint.resolve()
    suffix = "-standin" if args.standin else ""
    dest = LOCAL / ("vllm" + suffix) / checkpoint.name
    metadata(checkpoint, dest, args.standin)
    os.environ.update(
        MESH_DEVICE="P300x2",
        TT_METAL_TRACE_ALLOC_TRACKING="1",
        TT_MODEL_CLASS_OVERRIDES=f"{ARCH}={UNIFORM if args.standin else TARGET}",
        INKLING_KV_TOKENS=str(args.pool if args.pool is not None else args.context),
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        VLLM_PLUGINS="tt,tt_model_registry",
        VLLM_SERVER_DEV_MODE="0",
        VLLM_NO_USAGE_STATS="1",
        OMP_NUM_THREADS=os.environ.get("INKLING_HOST_THREADS", "4"),
    )
    tt = dict(
        trace_mode="none" if args.eager or args.standin else "decode_only",
        trace_region_size=args.trace_bytes,
        worker_l1_size=1368 * 1024 if args.standin else WORKER_L1,
        l1_small_size=24576 if args.standin else SMALL_L1,
        fabric_config="FABRIC_1D",
    )
    if not args.standin:
        tt["sample_on_device_mode"] = "decode_only"
        os.environ["INKLING_FILTER_PARALLEL"] = "1"
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        str(dest),
        "--served-model-name",
        NAME + suffix,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--max-model-len",
        str(args.context),
        "--max-num-seqs",
        str(args.batch),
        "--max-num-batched-tokens",
        str(args.chunk),
        "--block-size",
        "128",
        "--dtype",
        "bfloat16",
        "--shutdown-timeout",
        "15",
        "--no-async-scheduling" if args.standin else "--async-scheduling",
        "--enable-chunked-prefill",
        "--enable-prefix-caching",
        "--enable-prompt-tokens-details",
        "--chat-template",
        str(dest / "visible.jinja"),
        "--chat-template-content-format",
        "string",
        "--reasoning-parser",
        "inkling",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "inkling",
        "--additional-config",
        json.dumps({"tt": tt}),
    ]
    if not args.standin:
        # Retain evictable sliding-window checkpoints at every completed
        # page, including pages filled during generation. With interval
        # zero, resuming a tool loop repeats the generated suffix.
        cmd.extend(["--no-disable-hybrid-kv-cache-manager", "--prefix-cache-retention-interval", "128"])
    print(shlex.join(cmd), flush=True)
    if not args.dry_run:
        os.execv(sys.executable, cmd)


if __name__ == "__main__":
    main()
