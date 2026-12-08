# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU (serving venv, mock cluster, no chips): the server launch of ``ttnn/server/launch.py`` against vLLM 0.34's own argument parser and
engine-config build with the tt plugin and our adapter class.  Needs the prepared model dir (QWEN4_SERVING_MODEL_DIR) and TT_METAL_MOCK_CLUSTER_DESC_PATH
(the child process must never open a real device)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("vllm")

from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import launch, levers

MODEL_DIR = Path(os.environ.get("QWEN4_SERVING_MODEL_DIR", launch.MODEL_DIR))
needs_model_dir = pytest.mark.skipif(
    not (MODEL_DIR / "tiktoken.model").is_file(), reason=f"no model dir at {MODEL_DIR}"
)

CHILD = r"""
import json, sys
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.utils.argparse_utils import FlexibleArgumentParser

ns = make_arg_parser(FlexibleArgumentParser()).parse_args(json.loads(sys.argv[1]))
ns.model = ns.model_tag  # what `vllm serve` does
cfg = AsyncEngineArgs.from_cli_args(ns).create_engine_config()
ac = cfg.additional_config
print("RESULT " + json.dumps(dict(
    plan={k: list(v) if isinstance(v, tuple) else v for k, v in ac["_tt_spec_plan"].items()},
    tt=ac["tt"],
    sched=[cfg.scheduler_config.max_num_seqs, cfg.scheduler_config.max_num_batched_tokens, cfg.scheduler_config.enable_chunked_prefill, cfg.scheduler_config.async_scheduling],
    cache=[cfg.cache_config.block_size, cfg.cache_config.enable_prefix_caching],
    spec=[cfg.speculative_config.model, cfg.speculative_config.num_speculative_tokens],
    arch=cfg.model_config.architectures,
    max_len=cfg.model_config.max_model_len,
    sampling=cfg.model_config.get_diff_sampling_param(),
)))
"""


@pytest.mark.parametrize("B", [4, 8, 16])
def test_the_catalog_env_passes_the_drift_guard_with_va_off_and_every_lever_listed(B):
    env = launch.serve_env(B)
    assert levers.check_levers(B, env) == []
    assert env["QWEN4_VERDICT_ADVANCE"] == "0"  # D-330 4
    assert set(env) >= set(levers.lever_names()) - levers.PARAMS
    assert env["VLLM_ENGINE_READY_TIMEOUT_S"] == "3600"  # S1 audit F1: cold boot 5-10 min vs the 600 s default
    assert "QWEN4_PREFILL_STRICT" not in env  # S1 audit F5: window-only, never a production default
    off = launch.serve_env(B, off=True)
    assert all(off[n] == "0" for n in levers.lever_names() if n not in levers.PARAMS)  # the bisect entry


def test_the_command_line_prints_only_shell_lines():
    """``eval "$(python -m ...launch 4)"``: the decode's own "levers on" print must not reach stdout."""
    run = subprocess.run(
        [sys.executable, "-m", "models.demos.blackhole.qwen4_35b_a3b.ttnn.server.launch", "4"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert run.returncode == 0, run.stderr[-500:]
    lines = run.stdout.splitlines()
    assert lines and all(line.startswith(("export ", "vllm serve ")) for line in lines), lines[:3]
    assert lines[-1].startswith("vllm serve ") and "--max-num-seqs 4 " in lines[-1]
    assert "export VLLM_ENGINE_READY_TIMEOUT_S=3600" in lines


def test_other_batches_are_not_served(expect_error):
    for B in (1, 2, 5, 12, 24, 32):
        with expect_error(ValueError, "served tiers"):
            launch.serve_argv(B)


@needs_model_dir
@pytest.mark.parametrize("B", [4, 16])
def test_vllm_accepts_the_launch_and_the_plugin_admits_the_speculative_plan(B, tmp_path):
    mock = os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH")
    if not mock:
        pytest.skip("TT_METAL_MOCK_CLUSTER_DESC_PATH not set: the child would open real devices")
    argv = launch.serve_argv(B, model_dir=str(MODEL_DIR))
    env = os.environ | launch.serve_env(B) | {"HF_HUB_OFFLINE": "1", "TT_METAL_MOCK_CLUSTER_DESC_PATH": mock}
    run = subprocess.run(
        [sys.executable, "-c", CHILD, json.dumps(argv[2:])],  # argv[:2] is "vllm serve"
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert run.returncode == 0, run.stderr[-1500:]
    got = json.loads(next(line for line in run.stdout.splitlines() if line.startswith("RESULT "))[7:])
    assert got["plan"]["effective_k"] == 1 and got["plan"]["lanes_per_request"] == 2
    assert got["plan"]["accept_modes"] == ["argmax_ids"] and got["plan"]["supports_narrow_decode"] is False
    assert got["tt"] == launch.TT_CONFIG and got["tt"]["trace_region_size"] == 1 << 30
    assert got["tt"]["trace_mode"] in (
        "all",
        "decode_only",
    )  # "none" would leave the mesh without a trace region (plugin worker.py)
    assert got["sched"] == [B, 8192, False, False]  # chunked prefill off, async scheduling turned off by the class
    assert got["cache"] == [64, False]
    assert got["spec"] == [launch.SPECULATIVE_CONFIG["model"], 1]
    assert got["arch"] == ["Qwen4MoeForConditionalGeneration"] and got["max_len"] == 8192
    assert (
        got["sampling"]["temperature"] == 0
    )  # greedy by default; top_k / top_p come along and are ignored at temperature 0
