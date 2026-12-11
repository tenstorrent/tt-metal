# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The AgentX launch directory (serve/agentx) without a board.

1. ``serve_r30.sh`` with DRY=1 prints the environment it sets and the server's command and starts nothing: the
   switch file's set (with the four decode switches of 2026-12-02 and the walk), the paths under HY4_HOST_ROOT, the
   engine arguments and the scheduler's settings of the runs of record at the start. Without DRY, an expert root that
   is not a directory ends it at once (status 2).
2. Nothing in the directory names a path of a host.
3. The server's command of (1) on a stand-in engine (the emulated one behind ``BoardEngine.open``, as
   test_engine_server.py: the plugin's server, HTTP thread and scheduler as on the board), then ``run_r30.sh`` with a
   stub in the client's place: the settings in force are the form's WITHOUT an /admin call, the client gets the
   arguments of record, and a control run (PARK=0) changes the one setting it names.
CPU only, no ttnn, no device.
"""

from __future__ import annotations

import importlib.util
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

AGENTX = Path(__file__).resolve().parents[1] / "agentx"
MODEL_DIR = os.environ.get("HY4_HF_MODEL", "/path/to/Hy4-preview")
# the finder of the serving loop (the plugin): a test that starts a server in a process of its own is skipped where
# the finder does not find it, exactly when that server could not import the loop
PLUGIN = "models.experimental.hy4_preview.fused.serve._plugin"
FOUR = ("HY4_SEL_ONE", "HY4_DRAFT_HEAD_BFP8", "HY4_P1_QA2", "HY4_MLP_RELAY_PAUSE")
GUARD = "guard(no prefill while an answer of <= 256 tokens decodes, or after 7 s)"

DRIVER = """
import sys, threading
from models.experimental.hy4_preview.fused.serve import board_engine, server
from models.experimental.hy4_preview.fused.serve.config import ServeConfig
from models.experimental.hy4_preview.fused.serve.engine import EmulatedEngine

class StandIn(EmulatedEngine):
    pool_frames, bench_frames, max_context = 314, 128, 1048576
    def close(self):
        print("STANDIN closed", flush=True)

def open_(**kw):
    print("STANDIN open", sorted(kw.items()), flush=True)
    assert kw["max_positions"] == 1048576 and kw["spin_wait"] is True and kw["layers"] == 78, kw
    assert kw["check_every"] == 4096, kw
    return StandIn(ServeConfig.load(time_scale=0.0, block_max=4, grid=kw["prefill_grid"]), filler_ids=list(range(1000, 1100)))

board_engine.BoardEngine.open = staticmethod(open_)
server.main(sys.argv[1:])
"""

CLIENT = """#!/usr/bin/env bash
# (in aiperf's place: the arguments kept, the console table written where the run script reads it)
out=""; prev=""
for a in "$@"; do [ "$prev" = "--output-artifact-dir" ] && out=$a; prev=$a; done
mkdir -p "$out"
printf '%s\\n' "$@" > "$out/argv.txt"
echo "Output Token Throughput Per User (tokens/sec/user) | 1.00" > "$out/profile_export_console.txt"
"""


# (what the caller's environment may give the serve script: a test's own run must not inherit them)
CALLERS = ("HY4_MOE_STREAMS", "HY4_SHARED_STREAMS", "HY4_MTP_SHARED_STREAMS", "HY4_MTP_TABLE_DIR", "HY4_MLP2_PRE_TABLE")
CALLERS += ("EXTRA_ENV", "PARK", "GRID", "OUT", "DRY")


def dry(tmp_path, more=(), **env):
    base = {k: v for k, v in os.environ.items() if k not in CALLERS}
    # (SAST: the command is this test's own (a helper it built or the tree's launcher); no outside input reaches it)
    # bearer:disable python_lang_os_command_injection
    run = subprocess.run(
        ["bash", str(AGENTX / "serve_r30.sh"), "agentx_test", "18999", *more],
        env={**base, "HY4_HOST_ROOT": str(tmp_path), "DRY": "1", **env},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    lines = run.stdout.splitlines()
    envs = dict(line[4:].split("=", 1) for line in lines if line.startswith("env "))
    (cmd,) = [line[4:].split() for line in lines if line.startswith("cmd ")]
    return envs, cmd


def switch_file(name="r30.env"):
    lines = [line.strip() for line in (AGENTX / name).read_text().splitlines()]
    return dict(line.split("=", 1) for line in lines if line and not line.startswith("#"))


def test_the_serve_script_sets_the_form_of_record(tmp_path):
    envs, cmd = dry(tmp_path)
    switches = switch_file()
    assert len(switches) == 35 and all(envs[k] == v for k, v in switches.items())
    assert all(switches[k] == "1" for k in FOUR + ("HY4_DM_WALK", "HY4_DM_PACK", "HY4_PROMPT_ENTRIES"))
    assert (switches["HY4_PREFILL_SHORT"], switches["HY4_PF_FUSE"]) == ("1024", "ihc,coef")
    weights = f"{tmp_path}/hy4/kernel/weights"
    assert envs["HY4_MOE_STREAMS"] == f"{weights}/moe" and envs["HY4_SHARED_STREAMS"] == f"{weights}/moe_shared"
    assert (
        envs["HY4_MTP_SHARED_STREAMS"] == f"{weights}/moe_mtp_shared" and envs["HY4_MTP_TABLE_DIR"] == f"{weights}/mtp"
    )
    assert envs["HY4_MLP2_PRE_TABLE"] == str(AGENTX / "pre_table.pt") and envs["HY4_ROPE_PAIRING"] == "interleaved"
    # (what no reader of this form takes is not set: the decode weight cache, the MTP layer's files of the other order)
    assert "HY4_DECODE_WEIGHT_CACHE" not in envs and "HY4_MTP_STREAMS" not in envs
    # (the sliced MoE's dispatch buffer takes the code's default, the picks a token: no switch in the form)
    assert "HY4_SHARED_CAPACITY" not in envs and "HY4_SHARED_CAPACITY" not in switches
    assert cmd[0].endswith("/serve_engine_board.sh") and cmd[1:3] == ["agentx_test", "18999"]
    pairs = list(zip(cmd[3::2], cmd[4::2]))
    engine = dict(v.split("=", 1) for k, v in pairs if k == "--engine-arg")
    cfg = dict(v.split("=", 1) for k, v in pairs if k == "--set")
    assert engine == {
        "layers": "78",
        "max_positions": "1048576",
        "check_every": "4096",
        "draft_steps": "2",
        "shard_tables": "true",
        "shared_layers": "[" + ",".join(str(n) for n in range(1, 46)) + "]",
        "pass_clock": "true",
        "sync_before_read": "false",
        "prefill_grid": "512",
        "spin_wait": "true",
    }
    assert cfg == {
        "policy": "guard",
        "policy_k": "256",
        "max_wait_s": "7",
        "queue": "sjf",
        "prefill_cap": "8",
        "block_max": "4",
        "block_rule": "short",
        "park_rows": "5",
        "park_short": "256",
        "park_max_s": "2",
    }
    assert dict(pairs)["--out"] == f"{tmp_path}/hy4/serve_runs/agentx_test/server"
    envs, cmd = dry(
        tmp_path,
        PARK="0",
        EXTRA_ENV="HY4_MLP2_PRE=0 HY4_SHARED_CAPACITY=4",
        HY4_MTP_TABLE_DIR="/elsewhere/mtp",
        HY4_SHARED_CAPACITY="2",
    )
    assert "park_rows=0" in cmd and envs["HY4_MLP2_PRE"] == "0"
    assert envs["HY4_SHARED_CAPACITY"] == "4", "the caller's own value is dropped, EXTRA_ENV's is set (r29's: 4)"
    # arguments behind the port go to the server behind the form's (a later one of the same name wins there)
    _, cmd = dry(tmp_path, more=("--engine-arg", "layers=6", "--set", "time_scale=0"))
    assert cmd[-4:] == ["--engine-arg", "layers=6", "--set", "time_scale=0"] and "layers=78" in cmd
    assert envs["HY4_MTP_TABLE_DIR"] == "/elsewhere/mtp", "a place the caller names is kept"


def test_a_root_that_is_not_a_directory_ends_the_start_at_once(tmp_path):
    """Without DRY: an expert root that is not a directory (a mistyped path) ends serve_r30.sh with status 2 and
    names it, before serve_engine_board.sh (its expert files' step, the Galaxy lock, the server) is started."""
    base = {k: v for k, v in os.environ.items() if k not in CALLERS}
    roots = {name: tmp_path / "weights" / name.lower() for name in CALLERS[:3]}
    for path in roots.values():
        path.mkdir(parents=True)
    for name in roots:
        given = {k: str(v) + ("-typo" if k == name else "") for k, v in roots.items()}
        # (SAST: the command is this test's own (a helper it built or the tree's launcher); no outside input reaches it)
        # bearer:disable python_lang_os_command_injection
        # (should the check ever be missing: HY4_SERVE_MOCK=1 and a build without the simulated mesh's descriptor, so
        # serve_engine_board.sh ends before anything starts)
        run = subprocess.run(
            ["bash", str(AGENTX / "serve_r30.sh"), "agentx_test", "18999"],
            env={**base, "HY4_HOST_ROOT": str(tmp_path), "HY4_SERVE_MOCK": "1", "HY4_KBUILD": str(tmp_path), **given},
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert run.returncode == 2 and f"[agentx] {given[name]} is missing" in run.stdout, run.stdout + run.stderr
    assert not (tmp_path / "hy4").exists()  # (no log, no record directory: nothing was started)


def test_no_path_of_a_host_in_the_directory():
    for path in AGENTX.iterdir():
        if path.suffix in (".sh", ".py", ".env", ".md"):
            text = path.read_text()
            assert "/mnt/" not in text and "/home/" not in text, path.name


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def get(base, path):
    with urllib.request.urlopen(f"{base}{path}", timeout=5) as r:
        return json.load(r)


@pytest.mark.skipif(not os.path.isdir(MODEL_DIR), reason="the tokenizer's directory is not here")
def test_a_run_finds_the_settings_in_force_from_the_start(tmp_path):
    pytest.importorskip(PLUGIN, exc_type=ImportError)  # (the server this test starts imports the serving loop)
    _, cmd = dry(tmp_path)
    port = free_port()
    args = [a for a in cmd[3:]]
    # bearer:disable python_lang_os_command_injection
    proc = subprocess.Popen(
        [sys.executable, "-c", DRIVER, "--port", str(port), "--engine", "board", "--model-dir", MODEL_DIR, *args]
        + ["--set", "time_scale=0.0"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    client = tmp_path / "client.sh"
    client.write_text(CLIENT)
    client.chmod(0o755)
    runs = tmp_path / "runs"
    env = {k: v for k, v in os.environ.items() if k not in CALLERS + ("SPIN", "MAX_CONTEXT", "CONCURRENCY", "DURATION")}
    env.update(AIPERF_PYTHON=str(client), RUNS=str(runs))
    try:
        base = f"http://127.0.0.1:{port}"
        for _ in range(300):
            try:
                with urllib.request.urlopen(f"{base}/health", timeout=1) as r:
                    if r.status == 200:
                        break
            except OSError:
                assert proc.poll() is None, proc.stdout.read()
                time.sleep(0.1)
        else:
            raise AssertionError("the server did not come up")
        stats = get(base, "/stats")
        assert stats["policy"].startswith(GUARD) and "at most 8 prefill passes in a row" in stats["policy"]
        assert (stats["queue"], stats["prefill_grid"], stats["block_max"]) == ("sjf", 512, 4)
        assert stats["park"] == {"rows": 5, "short": 256, "max_s": 2.0}

        # bearer:disable python_lang_os_command_injection
        run = subprocess.run(
            ["bash", str(AGENTX / "run_r30.sh"), "run_a", str(port)],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert run.returncode == 0, run.stdout + run.stderr
        assert "POST" not in run.stdout, f"a run of record sets nothing through /admin:\n{run.stdout}"
        assert "prefill grid 512, blocks up to 4, queue sjf" in run.stdout and GUARD in run.stdout
        argv = (runs / "run_a" / "agentx" / "argv.txt").read_text().split("\n")
        value = lambda flag: argv[argv.index(flag) + 1]
        assert argv[:3] == ["-m", "aiperf", "profile"] and value("--scenario") == "inferencex-agentx-mvp"
        assert (value("--max-context-length"), value("--concurrency"), value("--benchmark-duration")) == (
            "1048576",
            "8",
            "900",
        )
        assert value("--url") == base and value("--random-seed") == "42"
        assert json.loads((runs / "run_a" / "server" / "stats_at_start.json").read_text())["kv_conversations"] == 0

        # bearer:disable python_lang_os_command_injection
        run = subprocess.run(
            ["bash", str(AGENTX / "run_r30.sh"), "run_b", str(port)],
            env={**env, "PARK": "0"},
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert run.returncode == 0, run.stdout + run.stderr
        posts = [line.split("POST ", 1)[1].split(":")[0] for line in run.stdout.splitlines() if "POST " in line]
        assert posts == ["/admin/model?park_rows=0"], run.stdout
        for _ in range(100):
            if get(base, "/stats")["park"]["rows"] == 0:
                break
            time.sleep(0.05)
        stats = get(base, "/stats")
        assert stats["park"]["rows"] == 0 and stats["policy"].startswith(GUARD) and stats["prefill_grid"] == 512
    finally:
        proc.send_signal(signal.SIGTERM)
        out, _ = proc.communicate(timeout=60)
    assert proc.returncode == 0 and "STANDIN open" in out and "STANDIN closed" in out, out


# a stand-in for the host's family file (tools/hy4_family.sh): the directories of HY4_FAMILY=hy4 under the test's root,
# the MTP layer's variables and the pre-fetch table unset, as the real one does
FAMILY = """
[ "$HY4_FAMILY" = hy4 ] || { echo "[family] stand-in: hy4 only"; exit 2; }
export HY4_HF_MODEL=$HY4_HOST_ROOT/models/Hy4 HY4_MOE_STREAMS=$HY4_HOST_ROOT/w/moe HY4_SHARED_STREAMS=$HY4_HOST_ROOT/w/moe_shared
export HY4_DFLY_SHARD=$HY4_HOST_ROOT/models/Hy4/shard HY4_DFLY2_WEIGHTS=$HY4_HOST_ROOT/w/dfly2 HY4_ROPE_PAIRING=interleaved
export HY4_DM_SPLIT=tp8g4 PREFILL_TTNN_CACHE=$HY4_HOST_ROOT/prefill-cache-hy4
unset HY4_MTP_STREAMS HY4_MTP_SHARED_STREAMS HY4_MTP_TABLE_DIR HY4_MLP2_PRE HY4_MLP2_PRE_TABLE
"""
HY4_CALLERS = CALLERS + ("FORM", "HEAD", "LAYERS", "SHARED", "BLOCK_MAX", "MAX_POSITIONS", "ACCEPT", "HY4_FAMILY")
HY4_CALLERS += (
    "HY4_HF_MODEL",
    "HY4_FAMILY_KEEP",
    "PASS_BASE_MS",
    "PASS_ROW_MS",
    "DFLY_D0_S",
    "DFLY_STEP_S",
    "SWITCHES",
)


def dry_hy4(tmp_path, more=(), **env):
    family = tmp_path / "family.sh"
    family.write_text(FAMILY)
    hy4_sw = set(switch_file("hy4.env"))
    base = {
        k: v for k, v in os.environ.items() if k not in HY4_CALLERS and k not in hy4_sw and not k.startswith("HY4_DFLY")
    }
    # (SAST: the command is this test's own (a helper it built or the tree's launcher); no outside input reaches it)
    # bearer:disable python_lang_os_command_injection
    run = subprocess.run(
        ["bash", str(AGENTX / "serve_hy4.sh"), "hy4_test", "18998", *more],
        env={
            **base,
            "HY4_HOST_ROOT": str(tmp_path),
            "HY4_FAMILY_FILE": str(family),
            "DRY": "1",
            "HY4_MTP_SHARED_STREAMS": "/elsewhere/moe_mtp_shared",
            "HY4_PROMPT_ENTRIES": "1",
            **env,
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    lines = run.stdout.splitlines()
    envs = dict(line[4:].split("=", 1) for line in lines if line.startswith("env "))
    (cmd,) = [line[4:].split() for line in lines if line.startswith("cmd ")]
    pairs = list(zip(cmd[3::2], cmd[4::2]))
    engine = dict(v.split("=", 1) for k, v in pairs if k == "--engine-arg")
    cfg = dict(v.split("=", 1) for k, v in pairs if k == "--set")
    return envs, cmd, engine, cfg


def test_the_hy4_serve_script(tmp_path):
    """serve_hy4.sh with DRY=1: the family file's directories (HY4_FAMILY=hy4), no variable of the MTP form, the same
    server as serve_r30.sh's; the DFly2 form (the drafter on the device, blocks of up to 7 rows, the walk and the
    packs) by default, the plain form without drafts; 6 layers without shared layers."""
    envs, cmd, engine, cfg = dry_hy4(tmp_path)
    hy4_switches = switch_file("hy4.env")
    assert len(hy4_switches) == 16 and all(envs[k] == v for k, v in hy4_switches.items())
    assert envs["HY4_FAMILY"] == "hy4" and envs["HY4_HF_MODEL"] == f"{tmp_path}/models/Hy4"
    assert envs["HY4_MOE_STREAMS"] == f"{tmp_path}/w/moe" and envs["HY4_SHARED_STREAMS"] == f"{tmp_path}/w/moe_shared"
    assert (
        envs["HY4_DM_WALK"] == "1" and envs["HY4_DM_PACK"] == "1" and envs["HY4_DFLY2_WEIGHTS"] == f"{tmp_path}/w/dfly2"
    )
    assert not {
        "HY4_MTP_SHARED_STREAMS",
        "HY4_MTP_TABLE_DIR",
        "HY4_MLP2_PRE_TABLE",
        "HY4_PROMPT_ENTRIES",
        "HY4_SITE_SPLIT",
        "HY4_MLP2_PRE",
    } & set(envs)
    assert cmd[0].endswith("/serve_engine_board.sh") and cmd[1:3] == ["hy4_test", "18998"]
    assert "draft_steps" not in engine and engine["dfly2"] == "bf16" and engine["block_max"] == "7"
    assert engine["layers"] == "78" and engine["max_positions"] == "1048576"
    assert engine["pass_base_ms"] == "27.2" and engine["pass_row_ms"] == "0.5"
    assert engine["shared_layers"] == "[" + ",".join(str(n) for n in range(1, 46)) + "]"
    assert (cfg["dfly2"], cfg["block_max"], cfg["block_rule"], cfg["policy"]) == ("true", "7", "short", "guard")
    assert (cfg["accept"], cfg["dfly_d0_s"], cfg["dfly_step_s"]) == ("hy4_s4", "0.0031", "0")
    assert dict(pairs_of(cmd))["--out"] == f"{tmp_path}/hy4/serve_runs/hy4_test/server"
    _, _, ov_engine, ov_cfg = dry_hy4(
        tmp_path,
        PASS_BASE_MS="25.2",
        PASS_ROW_MS="0.501",
        ACCEPT="hy4_s123",
        DFLY_D0_S="0.0023",
        DFLY_STEP_S="0.00035",
    )
    assert (ov_engine["pass_base_ms"], ov_engine["pass_row_ms"]) == ("25.2", "0.501")
    assert (ov_cfg["accept"], ov_cfg["dfly_d0_s"], ov_cfg["dfly_step_s"]) == ("hy4_s123", "0.0023", "0.00035")
    envs, cmd, engine, cfg = dry_hy4(tmp_path, FORM="plain", LAYERS="6", HEAD="bfp8")
    assert all(envs[k] == v for k, v in hy4_switches.items())
    assert "HY4_DM_WALK" not in envs and not {"dfly2", "block_max", "draft_steps", "shared_layers"} & set(engine)
    assert engine["layers"] == "6" and (engine["pass_base_ms"], engine["pass_row_ms"]) == ("27.2", "0.5")
    assert cfg["block_max"] == "1" and not {"dfly2", "accept", "dfly_d0_s", "dfly_step_s"} & set(cfg)
    none_envs, _, _, _ = dry_hy4(tmp_path, SWITCHES="none")
    assert not (set(hy4_switches) & set(none_envs))
    assert none_envs["HY4_DM_WALK"] == "1" and none_envs["HY4_DM_PACK"] == "1"
    ov_envs, _, _, _ = dry_hy4(tmp_path, EXTRA_ENV="HY4_LINK2=2 HY4_PREFILL_SHORT=512")
    assert ov_envs["HY4_LINK2"] == "2" and ov_envs["HY4_PREFILL_SHORT"] == "512"
    assert all(ov_envs[k] == v for k, v in hy4_switches.items() if k not in ("HY4_LINK2", "HY4_PREFILL_SHORT"))
    _, cmd, engine, _ = dry_hy4(tmp_path, more=("--engine-arg", "layers=6"), LAYERS="6", HEAD="bfp8", SHARED="1,2")
    assert engine["dfly2"] == "bfp8" and engine["shared_layers"] == "[1,2]" and cmd[-2:] == ["--engine-arg", "layers=6"]


def pairs_of(cmd):
    return list(zip(cmd[3::2], cmd[4::2]))


def test_the_hy4_serve_script_refuses_what_it_does_not_know(tmp_path):
    family = tmp_path / "family.sh"
    family.write_text(FAMILY)
    base = {k: v for k, v in os.environ.items() if k not in HY4_CALLERS}
    for env, text in (
        ({"FORM": "mtp"}, "FORM=mtp: dfly2 or plain"),
        ({"HEAD": "fp8"}, "HEAD=fp8: bf16 or bfp8"),
        ({"SWITCHES": str(tmp_path / "missing.env")}, "no switch file"),
    ):
        # bearer:disable python_lang_os_command_injection
        run = subprocess.run(
            ["bash", str(AGENTX / "serve_hy4.sh"), "hy4_test", "18998"],
            env={**base, "HY4_HOST_ROOT": str(tmp_path), "HY4_FAMILY_FILE": str(family), "DRY": "1", **env},
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert run.returncode == 2 and text in run.stdout, run.stdout + run.stderr
    # without DRY: the expert roots must be directories (nothing is started, no log written)
    # bearer:disable python_lang_os_command_injection
    run = subprocess.run(
        ["bash", str(AGENTX / "serve_hy4.sh"), "hy4_test", "18998"],
        env={**base, "HY4_HOST_ROOT": str(tmp_path), "HY4_FAMILY_FILE": str(family)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run.returncode == 2 and f"[hy4] {tmp_path}/w/moe is missing" in run.stdout, run.stdout + run.stderr
    assert not (tmp_path / "hy4").exists()


# the host family file's rule for an owned variable (its quoting: HY4_FAMILY_KEEP read without a default)
FAMILY_STRICT = """
own() {
    local cur; eval "cur=\\${$1-}"
    if [ -z "$cur" ]; then export "$1=$2"
    elif [ "$cur" != "$2" ]; then
        case " ${HY4_FAMILY_KEEP//,/ } " in
        *" $1 "*) echo "[family] hy4: keeping $1=$cur (HY4_FAMILY_KEEP)";;
        *) echo "[family] HY4_FAMILY=hy4 but $1=$cur, expected $2; unset it or name it in HY4_FAMILY_KEEP"; return 1;;
        esac
    fi
}
own HY4_HF_MODEL "$HY4_HOST_ROOT/models/Hy4" && own HY4_MOE_STREAMS "$HY4_HOST_ROOT/w/moe" || { echo "[family] not running"; exit 2; }
export HY4_SHARED_STREAMS=$HY4_HOST_ROOT/w/moe_shared HY4_DFLY_SHARD=$HY4_HOST_ROOT/models/Hy4/shard
export HY4_DFLY2_WEIGHTS=$HY4_HOST_ROOT/w/dfly2 HY4_ROPE_PAIRING=interleaved HY4_DM_SPLIT=tp8g4
export PREFILL_TTNN_CACHE=$HY4_HOST_ROOT/prefill-cache-hy4
"""


def test_the_hy4_serve_script_and_the_callers_shell(tmp_path):
    """A family variable the caller set to another value: the family file's own message (status 2), not an unbound
    variable of the script's set -u; HY4_FAMILY_KEEP keeps it. Other HY4_* switches of the caller's shell are
    listed ("inherited"); HY4_MLP2_PRE without a table of its own is refused."""
    family = tmp_path / "family.sh"
    family.write_text(FAMILY_STRICT)
    hy4_sw = set(switch_file("hy4.env"))
    base = {
        k: v
        for k, v in os.environ.items()
        if k not in HY4_CALLERS and k not in hy4_sw and k != "HY4_SITE_SPLIT" and not k.startswith("HY4_DFLY")
    }

    def run(**env):
        # bearer:disable python_lang_os_command_injection
        return subprocess.run(
            ["bash", str(AGENTX / "serve_hy4.sh"), "hy4_test", "18998"],
            env={**base, "HY4_HOST_ROOT": str(tmp_path), "HY4_FAMILY_FILE": str(family), "DRY": "1", **env},
            capture_output=True,
            text=True,
            timeout=60,
        )

    other = run(HY4_HF_MODEL="/elsewhere/Hy4-preview")
    assert other.returncode == 2 and "unbound" not in other.stderr, other.stdout + other.stderr
    assert "[family] HY4_FAMILY=hy4 but HY4_HF_MODEL=/elsewhere/Hy4-preview" in other.stdout
    kept = run(HY4_HF_MODEL="/elsewhere/Hy4-preview", HY4_FAMILY_KEEP="HY4_HF_MODEL", HY4_SITE_SPLIT="1", HY4_LINK2="1")
    assert kept.returncode == 0, kept.stdout + kept.stderr
    assert "env HY4_HF_MODEL=/elsewhere/Hy4-preview" in kept.stdout and "inherited HY4_SITE_SPLIT=1" in kept.stdout
    assert "env HY4_LINK2=4" in kept.stdout and "inherited HY4_LINK2" not in kept.stdout
    assert "overrode the caller's shell" in kept.stdout and "HY4_LINK2:1->4" in kept.stdout
    assert "inherited HY4_HF_MODEL" not in kept.stdout and "inherited HY4_FAMILY_KEEP" not in kept.stdout
    same = run(HY4_LINK2="4")
    assert same.returncode == 0 and "env HY4_LINK2=4" in same.stdout
    assert "inherited HY4_LINK2" not in same.stdout and "overrode the caller's shell" not in same.stdout
    no_sw = run(SWITCHES="none", HY4_LINK2="1")
    assert no_sw.returncode == 0 and "inherited HY4_LINK2=1" in no_sw.stdout and "env HY4_LINK2=" not in no_sw.stdout
    pre = run(EXTRA_ENV="HY4_MLP2_PRE=6")
    assert pre.returncode == 2 and "HY4_MLP2_PRE=6 without HY4_MLP2_PRE_TABLE" in pre.stdout, pre.stdout
    table = run(EXTRA_ENV=f"HY4_MLP2_PRE=6 HY4_MLP2_PRE_TABLE={tmp_path}/t.pt")
    assert table.returncode == 0 and f"env HY4_MLP2_PRE_TABLE={tmp_path}/t.pt" in table.stdout, table.stdout


# ---- fake serving server for host-only AgentX client / runner / draft-stats tests --------------------------------
class FakeServeServer:
    """Minimal stdlib HTTP server implementing /health, /v1/models, /stats and /admin/* for AgentX runner tests."""

    def __init__(self, served_name: str, stats_before: dict, stats_after: dict | None = None):
        self.served_name = served_name
        self.stats_before = dict(stats_before)
        self.stats_after = dict(stats_after if stats_after is not None else stats_before)
        self.posts = []
        self.stats_hits = 0
        self.use_after = False
        self._lock = threading.Lock()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def _send(self, code: int, payload: dict):
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path == "/health":
                    self._send(200, {"status": "ok"})
                    return
                if self.path == "/v1/models":
                    self._send(
                        200,
                        {"object": "list", "data": [{"id": owner.served_name, "object": "model"}]},
                    )
                    return
                if self.path == "/stats":
                    with owner._lock:
                        owner.stats_hits += 1
                        cur = dict(owner.stats_after if owner.use_after else owner.stats_before)
                    self._send(200, cur)
                    return
                self._send(404, {"error": self.path})

            def do_POST(self):
                parsed = urllib.parse.urlsplit(self.path)
                query = dict(urllib.parse.parse_qsl(parsed.query))
                with owner._lock:
                    owner.posts.append(self.path)
                    if parsed.path == "/admin/clear_store":
                        owner.stats_before["kv_conversations"] = 0
                        owner.stats_after["kv_conversations"] = 0
                    elif parsed.path == "/admin/block_max" and "value" in query:
                        v = int(query["value"])
                        owner.stats_before["block_max"] = v
                        owner.stats_after["block_max"] = v
                    elif parsed.path == "/admin/model" and "park_rows" in query:
                        for st in (owner.stats_before, owner.stats_after):
                            p = dict(st.get("park") or {})
                            p["rows"] = int(query["park_rows"])
                            st["park"] = p
                    elif parsed.path == "/admin/advance":
                        owner.use_after = True
                self._send(200, {"ok": True})

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._httpd.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(10)


ADVANCING_CLIENT = """#!/usr/bin/env bash
# (stub aiperf: saves argv, advances fake server stats, writes console table)
out=""; url=""; prev=""
for a in "$@"; do
    [ "$prev" = "--output-artifact-dir" ] && out=$a
    [ "$prev" = "--url" ] && url=$a
    prev=$a
done
mkdir -p "$out"
printf '%s\\n' "$@" > "$out/argv.txt"
[ -n "$url" ] && curl -sf -X POST "$url/admin/advance" > /dev/null || true
cat > "$out/profile_export_console.txt" <<'EOF'
Output Token Throughput Per User (tokens/sec/user) | 91.50
E2E Output Token Throughput (tokens/sec/user)      | 64.20
Time to First Token (ms)                           | 720.0
Request Count                                      | 180
EOF
"""


def _base_stats(
    block_max: int, walk: dict | None, draft_rows: int = 0, drafts_accepted: int = 0, bda: dict | None = None
):
    s = {
        "kv_conversations": 0,
        "prefill_grid": 512,
        "block_max": block_max,
        "policy": GUARD + "; at most 8 prefill passes in a row",
        "queue": "sjf",
        "park": {"rows": 5, "short": 256, "max_s": 2.0},
        "decode_passes": 100,
        "draft_rows": draft_rows,
        "drafts_accepted": drafts_accepted,
        "blocks_by_rows": {"1": 100} if block_max == 1 else {"1": 20, str(block_max): 80},
        "blocks_drafts_accepted": bda or {},
    }
    if walk is not None:
        s["walk"] = dict(walk)
    return s


@pytest.mark.parametrize("model_name", ("tencent/Hy4-preview", "tencent/Hy4"))
def test_agentx_client_discovers_model_from_server(tmp_path, model_name):
    """agentx_client.sh queries /v1/models when MODEL is unset, sets TOKENIZER=MODEL, and honors overrides."""
    client = tmp_path / "client.sh"
    client.write_text(ADVANCING_CLIENT)
    client.chmod(0o755)
    runs = tmp_path / "runs"
    clean = {k: v for k, v in os.environ.items() if k not in ("MODEL", "TOKENIZER", "CPUS", "CONCURRENCY", "DURATION")}
    clean.update(AIPERF_PYTHON=str(client), RUNS=str(runs))

    with FakeServeServer(model_name, _base_stats(1, None)) as srv:
        # bearer:disable python_lang_os_command_injection
        res = subprocess.run(
            ["bash", str(AGENTX / "agentx_client.sh"), "auto_run", str(srv.port)],
            env=clean,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert res.returncode == 0, res.stdout + res.stderr
        argv = (runs / "auto_run" / "agentx" / "argv.txt").read_text().splitlines()
        val = lambda flag: argv[argv.index(flag) + 1]
        assert val("--model") == model_name and val("--tokenizer") == model_name

        # explicit MODEL and TOKENIZER override /v1/models
        # bearer:disable python_lang_os_command_injection
        res2 = subprocess.run(
            ["bash", str(AGENTX / "agentx_client.sh"), "override_run", str(srv.port)],
            env={**clean, "MODEL": "custom/model", "TOKENIZER": "custom/tok"},
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert res2.returncode == 0, res2.stdout + res2.stderr
        argv2 = (runs / "override_run" / "agentx" / "argv.txt").read_text().splitlines()
        val2 = lambda flag: argv2[argv2.index(flag) + 1]
        assert val2("--model") == "custom/model" and val2("--tokenizer") == "custom/tok"


def test_run_hy4_and_run_r30_handle_dfly2_plain_and_mtp(tmp_path):
    """run_hy4.sh and run_r30.sh against fake DFly2, plain, and MTP servers: model discovery, block_max preservation,
    and DFly2 / MTP / plain walk & draft statistics."""
    client = tmp_path / "client.sh"
    client.write_text(ADVANCING_CLIENT)
    client.chmod(0o755)
    runs = tmp_path / "runs"
    clean = {
        k: v
        for k, v in os.environ.items()
        if k
        not in CALLERS + ("MODEL", "TOKENIZER", "BLOCK_MAX", "RUN_BLOCK_MAX", "SPIN", "CPUS", "CONCURRENCY", "DURATION")
    }
    clean.update(AIPERF_PYTHON=str(client), RUNS=str(runs))

    # 1. Official tencent/Hy4 in DFly2 form (block_max=7, DflyWalkDriver counters)
    dfly_start = _base_stats(
        block_max=7,
        walk={
            "host": 10,
            "device": 90,
            "ahead": 90,
            "mismatch": 0,
            "fallback": 0,
            "stale_rows": 0,
            "stale_passes": 0,
            "dropped": 0,
            "faults": 0,
            "draft_rows": 200,
            "host_draft": 4,
            "section": 80,
        },
        draft_rows=200,
        drafts_accepted=120,
        bda={"6:4": 20, "6:2": 10},
    )
    dfly_end = _base_stats(
        block_max=7,
        walk={
            "host": 15,
            "device": 290,
            "ahead": 290,
            "mismatch": 0,
            "fallback": 0,
            "stale_rows": 3,
            "stale_passes": 1,
            "dropped": 0,
            "faults": 0,
            "draft_rows": 800,
            "host_draft": 6,
            "section": 260,
        },
        draft_rows=800,
        drafts_accepted=540,
        bda={"6:4": 120, "6:2": 20},
    )
    dfly_end["decode_passes"] = 305
    with FakeServeServer("tencent/Hy4", dfly_start, dfly_end) as srv:
        # Exported BLOCK_MAX (serve_hy4.sh's launch variable) must NOT override the server's block_max=7
        # bearer:disable python_lang_os_command_injection
        r_hy4 = subprocess.run(
            ["bash", str(AGENTX / "run_hy4.sh"), "hy4_dfly2", str(srv.port)],
            env={**clean, "BLOCK_MAX": "4"},
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert r_hy4.returncode == 0, r_hy4.stdout + r_hy4.stderr
        assert "POST" not in r_hy4.stdout, r_hy4.stdout
        assert not any(p.startswith("/admin/block_max") for p in srv.posts), srv.posts
        assert "form=dfly2 block_max=7 draft_rows=600 drafts_accepted=420 (70.0%)" in r_hy4.stdout, r_hy4.stdout
        assert (
            "host=5 host_draft=2 device=200 ahead=200 section=180 draft_rows=600 mismatch=0 fallback=0" in r_hy4.stdout
        )
        argv = (runs / "hy4_dfly2" / "agentx" / "argv.txt").read_text().splitlines()
        assert argv[argv.index("--model") + 1] == "tencent/Hy4"
        assert argv[argv.index("--tokenizer") + 1] == "tencent/Hy4"

    # 2. Official tencent/Hy4 in plain form (block_max=1, no walk)
    plain_start = _base_stats(block_max=1, walk=None)
    plain_end = _base_stats(block_max=1, walk=None)
    plain_end["decode_passes"] = 250
    with FakeServeServer("tencent/Hy4", plain_start, plain_end) as srv:
        # bearer:disable python_lang_os_command_injection
        r_plain = subprocess.run(
            ["bash", str(AGENTX / "run_hy4.sh"), "hy4_plain", str(srv.port)],
            env=clean,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert r_plain.returncode == 0, r_plain.stdout + r_plain.stderr
        assert "POST" not in r_plain.stdout, r_plain.stdout
        assert "form=plain block_max=1 decode_passes=150 (no drafts)" in r_plain.stdout

    # 3. Preview tencent/Hy4-preview in MTP form (block_max drifted to 2 -> run_r30.sh restores 4)
    mtp_start = _base_stats(
        block_max=2,
        walk={
            "host": 5,
            "device": 45,
            "ahead": 45,
            "mismatch": 0,
            "fallback": 0,
            "stale_rows": 0,
            "stale_passes": 0,
            "dropped": 0,
            "faults": 0,
        },
        draft_rows=50,
        drafts_accepted=30,
    )
    mtp_end = _base_stats(
        block_max=2,
        walk={
            "host": 8,
            "device": 145,
            "ahead": 145,
            "mismatch": 0,
            "fallback": 0,
            "stale_rows": 0,
            "stale_passes": 0,
            "dropped": 0,
            "faults": 0,
        },
        draft_rows=350,
        drafts_accepted=240,
    )
    mtp_end["decode_passes"] = 203
    with FakeServeServer("tencent/Hy4-preview", mtp_start, mtp_end) as srv:
        # bearer:disable python_lang_os_command_injection
        r_mtp = subprocess.run(
            ["bash", str(AGENTX / "run_r30.sh"), "preview_mtp", str(srv.port)],
            env=clean,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert r_mtp.returncode == 0, r_mtp.stdout + r_mtp.stderr
        assert "/admin/block_max?value=4" in srv.posts, srv.posts
        assert "drafts:" not in r_mtp.stdout
        argv = (runs / "preview_mtp" / "agentx" / "argv.txt").read_text().splitlines()
        assert argv[argv.index("--model") + 1] == "tencent/Hy4-preview"
        assert argv[argv.index("--tokenizer") + 1] == "tencent/Hy4-preview"

    # 4. Result-table CLI over the three completed run directories
    # bearer:disable python_lang_os_command_injection
    tbl = subprocess.run(
        [
            sys.executable,
            str(AGENTX / "draft_stats.py"),
            "--table",
            str(runs / "preview_mtp"),
            str(runs / "hy4_dfly2"),
            str(runs / "hy4_plain"),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert tbl.returncode == 0, tbl.stderr
    assert "TTFT avg (ms)" in tbl.stdout
    assert "`preview_mtp` | mtp | 4 | 91.50 | 64.20 | 720.0 | 180 | 210/300 (70.0%) | 3 / 100 / - / 0" in tbl.stdout
    assert (
        "`hy4_dfly2` | dfly2 | 7 | 91.50 | 64.20 | 720.0 | 180 | 420/600 (70.0%) | 5 (2 draft) / 200 / 180 / 0"
        in tbl.stdout
    )
    assert "`hy4_plain` | plain | 1 | 91.50 | 64.20 | 720.0 | 180 | - | -" in tbl.stdout


def test_draft_stats_fallback_from_histogram(tmp_path):
    """When top-level draft_rows/drafts_accepted are absent, draft_stats derives them from walk / blocks_drafts_accepted;
    console parsing matches exact first-cell metric names and records ttft_avg."""
    spec = importlib.util.spec_from_file_location("draft_stats_mod", AGENTX / "draft_stats.py")
    ds = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ds)
    snap = {
        "block_max": 7,
        "engine_count": {"decode": 50},
        "blocks_drafts_accepted": {"6:3": 10, "6:6": 5},
        "walk": {
            "host": 2,
            "host_draft": 1,
            "device": 48,
            "section": 45,
            "draft_rows": 90,
            "mismatch": 0,
            "fallback": 0,
        },
    }
    assert ds.detect_form(snap) == "dfly2"
    got = ds.delta_stats(None, snap)
    assert got["draft_rows"] == 90 and got["drafts_accepted"] == 60 and got["accept_rate"] == pytest.approx(2 / 3)
    assert "section=45" in ds.format_line(got) and "host_draft=1" in ds.format_line(got)

    console = tmp_path / "profile_export_console.txt"
    console.write_text(
        "│ Full-Response Output Token Throughput Per User │ 69.35 │ 1.41 │\n"
        "│ Output Token Throughput Per User │ 69.88 │ 1.41 │\n"
        "│ E2E Output Token Throughput (tokens/sec/user) │ 47.88 │ 0.13 │\n"
        "│ Time to First Token (ms) │ 2,809.15 │ 335.31 │ 906.12 │\n"
        "│ Request Count (requests) │ 800.00 │ N/A │\n"
    )
    parsed = ds.parse_console_metrics(console)
    assert parsed == {"per_user": "69.88", "e2e": "47.88", "ttft_avg": "2,809.15", "requests": "800.00"}
