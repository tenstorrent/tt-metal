# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""agentx/serve_hy4_vllm.sh (tencent/Hy4 behind ``vllm serve``) gives the vLLM route the form of the standalone
agentx/serve_hy4.sh: with DRY=1 (nothing started) the same family directories and model-build switches, the engine's
arguments (serve_hy4.sh's --engine-arg list, as HY4_VLLM_MODEL_ARGS; max_positions follows --max-model-len) and the
loop's settings (its --set list, as HY4_VLLM_SERVE), for both forms; the caller's JSON is merged over them; on the
mock with a stand-in model the stand-in's DFly2 form replaces the drafter. And serve_vllm.sh refuses an unknown
HY4_FAMILY before anything else. Host only: bash and python, no device, no vLLM.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

AGENTX = Path(__file__).resolve().parents[1] / "agentx"
SERVE = AGENTX.parent

FAMILY = """
[ "$HY4_FAMILY" = hy4 ] || { echo "[family] stand-in: hy4 only"; exit 2; }
export HY4_HF_MODEL=$HY4_HOST_ROOT/models/Hy4 HY4_MOE_STREAMS=$HY4_HOST_ROOT/w/moe HY4_SHARED_STREAMS=$HY4_HOST_ROOT/w/moe_shared
export HY4_DFLY_SHARD=$HY4_HOST_ROOT/models/Hy4/shard HY4_DFLY2_WEIGHTS=$HY4_HOST_ROOT/w/dfly2 HY4_ROPE_PAIRING=interleaved
export HY4_DM_SPLIT=tp8g4 PREFILL_TTNN_CACHE=$HY4_HOST_ROOT/prefill-cache-hy4
unset HY4_MTP_STREAMS HY4_MTP_SHARED_STREAMS HY4_MTP_TABLE_DIR HY4_MLP2_PRE HY4_MLP2_PRE_TABLE
"""


def dry(script, tmp_path, **env):
    family = tmp_path / "family.sh"
    family.write_text(FAMILY)
    base = {"PATH": os.environ["PATH"], "HOME": os.environ.get("HOME", "/tmp")}
    run = subprocess.run(
        ["bash", str(script), "x", "1234"],
        env={**base, "HY4_HOST_ROOT": str(tmp_path), "HY4_FAMILY_FILE": str(family), "DRY": "1", **env},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    envs = dict(l[4:].split("=", 1) for l in run.stdout.splitlines() if l.startswith("env "))
    cmd = [l for l in run.stdout.splitlines() if l.startswith("cmd ")]
    return envs, cmd[0] if cmd else ""


def standalone_args(cmd: str):
    """serve_hy4.sh's --engine-arg and --set lists from its DRY command line."""
    words = cmd.split()
    engine, sets = {}, {}
    for flag, value in zip(words, words[1:]):
        if flag in ("--engine-arg", "--set"):
            k, v = value.split("=", 1)
            try:
                v = json.loads(v)
            except ValueError:
                pass
            (engine if flag == "--engine-arg" else sets)[k] = v
    return engine, sets


@pytest.mark.parametrize("form", ["dfly2", "plain"])
def test_the_vllm_form_is_the_standalone_form(tmp_path, form):
    v_env, v_cmd = dry(AGENTX / "serve_hy4_vllm.sh", tmp_path, FORM=form)
    s_env, s_cmd = dry(AGENTX / "serve_hy4.sh", tmp_path, FORM=form)
    assert v_cmd.endswith("serve_vllm.sh x 1234"), v_cmd
    model, serve = json.loads(v_env.pop("HY4_VLLM_MODEL_ARGS")), json.loads(v_env.pop("HY4_VLLM_SERVE"))
    # the same environment (family, switches, walk and packs), the launch's own variables aside
    for k in ("HY4_VLLM_CLASS", "HY4_FAMILY_FILE"):
        v_env.pop(k)
    assert v_env == s_env
    engine, sets = standalone_args(s_cmd)
    engine.pop("max_positions")  # (vLLM's --max-model-len)
    assert model == engine
    sets.pop("dfly2", None) if form == "plain" else None
    assert {k: serve[k] for k in sets} == {k: (float(v) if isinstance(serve[k], float) else v) for k, v in sets.items()}
    if form == "dfly2":
        assert model["dfly2"] == "bf16" and model["block_max"] == 7 and serve["dfly2"] is True
        assert v_env["HY4_DM_WALK"] == "1" and v_env["HY4_DM_PACK"] == "1"
    else:
        assert "dfly2" not in model and serve["block_max"] == 1 and "dfly2" not in serve


def test_the_callers_json_wins_and_the_stand_in_drafts(tmp_path):
    envs, _ = dry(
        AGENTX / "serve_hy4_vllm.sh",
        tmp_path,
        HY4_VLLM_MOCK="1",
        HY4_VLLM_MODEL="m:C",
        HY4_VLLM_MODEL_ARGS='{"pool_frames": 64, "layers": 6}',
        HY4_VLLM_SERVE='{"policy_k": 128}',
    )
    model, serve = json.loads(envs["HY4_VLLM_MODEL_ARGS"]), json.loads(envs["HY4_VLLM_SERVE"])
    assert model["drafts_on_device"] is True and "dfly2" not in model and model["layers"] == 6
    assert model["pool_frames"] == 64 and serve["policy_k"] == 128 and serve["dfly2"] is True


def test_serve_vllm_refuses_an_unknown_family(tmp_path):
    tree = Path(__file__).resolve().parents[6]
    if not (tree / "python_env" / "bin" / "vllm").exists():
        pytest.skip(f"{tree}/python_env has no vllm (serve_vllm.sh checks it first)")
    run = subprocess.run(
        ["bash", str(SERVE / "serve_vllm.sh"), "x", "18999"],
        env={
            "PATH": os.environ["PATH"],
            "HY4_HOST_ROOT": str(tmp_path),
            "HY4_FAMILY": "other",
            "HY4_KBUILD": str(tree),
            "HY4_KTREE": str(tree),
            "HY4_LOGS": str(tmp_path),
        },  # fmt: skip
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run.returncode == 2 and "HY4_FAMILY=other: hy4 or preview" in run.stdout, run.stdout + run.stderr
    missing = subprocess.run(
        ["bash", str(SERVE / "serve_vllm.sh"), "x", "18999"],
        env={
            "PATH": os.environ["PATH"],
            "HY4_HOST_ROOT": str(tmp_path),
            "HY4_FAMILY": "hy4",
            "HY4_KBUILD": str(tree),
            "HY4_KTREE": str(tree),
            "HY4_LOGS": str(tmp_path),
        },  # fmt: skip
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert missing.returncode == 2 and "no family file" in missing.stdout, missing.stdout + missing.stderr
