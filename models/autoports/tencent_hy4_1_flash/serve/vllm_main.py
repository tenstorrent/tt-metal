# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""`vllm serve` for Hy4.1-flash with every flag pinned. Started by serve/launch_server.sh.

The text-only config must be registered before vLLM reads the checkpoint, in this process and in the engine process
(which imports this module again), hence the module-level call.
"""

import argparse
import json
import os
import sys
from pathlib import Path

from models.autoports.tencent_hy4_1_flash.tt import hf_config

hf_config.register()

MODEL_NAME = "tencent/Hy4.1-flash"
ADAPTER = "models.autoports.tencent_hy4_1_flash.tt.generator_vllm:Hy41FlashForCausalLM"
SLOTS = 16


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="checkpoint snapshot directory")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--max-model-len", type=int, default=1048576)
    ap.add_argument("--interleave", default="1,3", help="prefill steps, decode steps while a prompt is waiting; a chunk of 2048 is 0.35 s, a step of 16 users about 0.03 s: 3 keep the others above 5 tokens/s")
    ap.add_argument("--pid-file")
    ap.add_argument("--dry-run", action="store_true", help="print the vLLM command line and environment, then exit")
    return ap.parse_known_args()  # the rest goes to vLLM unchanged


def main():
    a, extra = parse()
    env = {
        "MESH_DEVICE": "P300x2",
        "TT_MODEL_CLASS_OVERRIDES": f"{hf_config.ARCH}={ADAPTER}",
        "TT_DECODE_SLOT_ORDER": "1",
        "TT_PREFILL_WAIT_FOR_GRID": "1",
        # 1 opens vLLM's endpoints for development (/reset_prefix_cache, /sleep, ...). Only the checks need them: set it for those
        "VLLM_SERVER_DEV_MODE": os.environ.get("VLLM_SERVER_DEV_MODE", "0"),
        "HF_HUB_OFFLINE": "1",
        "VLLM_NO_USAGE_STATS": "1",
        "DO_NOT_TRACK": "1",
    }
    os.environ.update(env)

    from models.autoports.tencent_hy4_1_flash.tt.generator_vllm import backend_class

    plan = backend_class().plan(hf_config.load_text_config(a.model), 4, a.max_model_len, SLOTS)
    prefill_steps, decode_steps = (int(x) for x in a.interleave.split(","))
    tt = {
        "sample_on_device_mode": "all",
        "trace_mode": "all",
        "fabric_config": "FABRIC_1D_RING",
        "prefill_chunk_alignment": plan.prefill_chunk,
        "prefill_rows_per_step": 1,
        "decode_interleave_enabled": True,
        "decode_interleave_prefill_steps": prefill_steps,
        "decode_interleave_decode_steps": decode_steps,
    }
    flags = {
        "--served-model-name": MODEL_NAME,
        "--host": a.host,
        "--port": a.port,
        "--hf-overrides": json.dumps(hf_config.HF_OVERRIDES),
        "--max-model-len": plan.max_len,
        "--max-num-seqs": plan.slots,
        "--max-num-batched-tokens": plan.prefill_chunk,
        "--block-size": plan.kv_block,
        "--distributed-executor-backend": "uni",
        # vLLM's default, 0, kills the engine process at once: the plugin never closes the mesh
        "--shutdown-timeout": 100,
        "--reasoning-parser": "hy_v4",
        "--tool-call-parser": "hy_v4",
        "--additional-config": json.dumps({"tt": tt}),
    }
    switches = [
        "--async-scheduling",
        "--enable-chunked-prefill",
        "--enable-prefix-caching",
        "--enable-prompt-tokens-details",
        "--enable-auto-tool-choice",
        "--enable-log-requests",
        "--enable-log-outputs",
        "--no-enable-log-deltas",
    ]
    argv = ["vllm", "serve", a.model] + [str(x) for kv in flags.items() for x in kv] + switches + extra
    print("vllm argv:", json.dumps(argv), "\nenv:", json.dumps(env), "\nplan:", plan, flush=True)
    if a.dry_run:
        return
    if a.pid_file:
        Path(a.pid_file).write_text(str(os.getpid()))
    from vllm.entrypoints.cli.main import main as vllm_main

    sys.argv = argv
    vllm_main()


if __name__ == "__main__":
    main()
