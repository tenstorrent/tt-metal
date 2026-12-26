# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Capture only the model launch arguments, overrides by name, and counter settings."""

import json
import os
import sys
from pathlib import Path

COUNTERS = ("CASCADE_PROFILE_DECODE", "CASCADE_PROFILE_PREFILL", "CASCADE_PROFILE_PREFILL_EVENTS")
# The client harness sets these independently of the server.
HARNESS = {
    "CASCADE_API_HOME",
    "CASCADE_COMPARE_GENERATOR",
    "CASCADE_EVAL_LABEL",
    "CASCADE_HARNESS_REV",
    "CASCADE_POINT_SEED",
    "CASCADE_PROBE_BASELINE",
    "CASCADE_REPLAY_PLAN",
    "CASCADE_SAMPLING_COUNTS",
}


def capture(args, env):
    return {
        "argv": list(args),
        "mesh": env["MESH_DEVICE"],
        "adapter": env["TT_MODEL_CLASS_OVERRIDES"],
        "plugins": env["VLLM_PLUGINS"],
        "trace_tracking": env["TT_METAL_TRACE_ALLOC_TRACKING"],
        "counters": {k: env.get(k) for k in COUNTERS},
        "overrides": sorted(k for k in env if k.startswith("CASCADE_") and k not in HARNESS and k not in COUNTERS),
    }


def verify(settings):
    if settings["overrides"]:
        raise ValueError(f'Launch used overrides instead of the committed defaults: {settings["overrides"]}')
    argv = settings["argv"]

    def option(name):
        assert argv.count(name) == 1, name
        return argv[argv.index(name) + 1]

    assert settings["counters"] == dict.fromkeys(COUNTERS, "1")
    assert settings["mesh"] == "P300x2"
    assert settings["plugins"] == "tt,tt_model_registry" and settings["trace_tracking"] == "1"
    assert settings["adapter"].endswith(".tt.generator_vllm:PromptCascadeForCausalLM")
    assert option("--served-model-name") == "nemotron-cascade-3"
    assert option("--max-model-len") == "1048576" and option("--max-num-seqs") == "16"
    assert option("--block-size") == "128" and option("--max-num-batched-tokens") == "1024"
    assert {"--enable-prefix-caching", "--async-scheduling", "--enable-chunked-prefill"} <= set(argv)
    assert json.loads(option("--default-chat-template-kwargs")) == dict(
        enable_thinking=True, truncate_history_thinking=False
    )
    assert json.loads(option("--override-generation-config")) == dict(temperature=1.0, top_p=0.95, top_k=-1)
    assert json.loads(option("--additional-config"))["tt"]["sample_on_device_mode"] == "all"


def compare(folders):
    captures = [json.loads((d / "served_settings.json").read_text()) for d in folders]
    verify(captures[0])
    for folder, record in zip(folders, captures, strict=True):
        if record != captures[0]:
            raise ValueError(f"Server settings changed in {folder}")


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        compare([Path(s) for s in sys.argv[2:]])
    elif sys.argv[1] == "capture":
        with Path("served_settings.json").open("x") as f:
            json.dump(capture(sys.argv[2:], os.environ), f, indent=2)
    else:
        raise SystemExit("Expected capture or compare")
