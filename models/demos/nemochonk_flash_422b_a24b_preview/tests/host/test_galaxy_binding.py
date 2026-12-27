# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Check the binding that tt-run receives, without probing or opening a Galaxy."""

import json
import os
import shutil
import socket
import subprocess
from pathlib import Path

import pytest
import yaml

from models.demos.nemochonk_flash_422b_a24b_preview.tt.model_config import FlashConfig

SLOTS = FlashConfig.MAX_USERS


@pytest.mark.parametrize(
    ("trace", "tokens", "users"),
    [
        (None, "2560", SLOTS),
        (None, "10240", SLOTS),
        ("0", "2560", SLOTS),
        ("0", "10240", SLOTS),
        ("1", "10240", SLOTS + 1),
    ],
)
def test_galaxy_binding(tmp_path, trace, tokens, users):
    pkg = Path(__file__).resolve().parents[2]
    demos = tmp_path / "models/demos"
    launcher = demos / pkg.name / "scripts/galaxy.sh"
    variant = "_packed" if tokens == "10240" else ""
    manifest = Path(f"deepseek_v3_d_p/tt/runners/manifests/mistral_5_flash_4x4{variant}.json")
    topology = demos / "common/prefill/runners/topology_configuration"
    for d in (launcher.parent, demos / manifest.parent, topology):
        d.mkdir(parents=True)
    shutil.copyfile(pkg / "scripts/galaxy.sh", launcher)
    profile = json.loads((pkg.parent / manifest).read_text())
    assert profile["env"]["PREFILL_NUM_USERS"] == str(SLOTS)
    profile["env"]["PREFILL_NUM_USERS"] = str(users)
    (demos / manifest).write_text(json.dumps(profile))
    binding = topology / f"pipeline_prefill_request_intragalaxy_2rank_4x4.{socket.gethostname()}.yaml"
    binding.write_text("global_env: {FROM_TOPOLOGY: yes}\n")
    # Source the stand-in even on noexec mounts. A skipped PATH entry could start real tt-run.
    fake_tt_run = tmp_path / "binding.sh"
    fake_tt_run.write_text('tt-run() { test "$1" = --rank-binding && cat "$2"; }\n')
    worker = {
        "PREFILL_FORWARD_TOKENS_BUDGET": tokens,
        "PREFILL_H2D_SERVICE_ID": "flash_test",
        "PREFILL_LAYER_COMPLETION_RING": "/flash_test_ring",
        "PREFILL_MIGRATION_EXPORT_TO_FILE": "1",
        "PREFILL_CHECK_OUTPUT_FINITE": "1" if tokens == "2560" else "0",
        "PREFILL_MODEL_DESCRIPTOR_PATH": "/shared/descriptor.json",
        "PREFILL_MIGRATION_DEVICE_MAP_PATH": "/shared/mesh.json",
        "PREFILL_MIGRATION_TABLE_PATH": "/shared/kv.pb",
        "TT_D_GEN_HOME": "/opt/dgen",
        "TT_METAL_FABRIC_DISABLE_INTERMESH_VC": "1" if tokens == "2560" else "0",
        "M5_MOE_PAIR": "12,33",
        "PREFILL_TTNN_CACHE": "/shared/flash weights",
        "M5_REPLAY_TAIL_CHUNKS": "1",
        "M5_REPLAY_ALL_POSITIONS": "1",
        "M5_REFERENCE_TOP1": "/shared/reference-top1",
        "M5_HELD_OUT_REPLAY": "/shared/long",
        "M5_HELD_OUT_STORED_REPLAY": "/shared/long-stored",
        "MALLOC_ARENA_MAX": "2",
        "MALLOC_MMAP_THRESHOLD_": "1048576",
        "MALLOC_TRIM_THRESHOLD_": "1048576",
    }
    if trace is not None:
        worker["PREFILL_USE_TRACE"] = trace
    result = subprocess.run(
        ["bash", str(launcher), "true"],
        env={**worker, "PATH": os.environ["PATH"], "BASH_ENV": str(fake_tt_run), "PREFILL_NUM_USERS": "2"},
        text=True,
        capture_output=True,
    )
    if users != SLOTS:
        assert result.returncode and f"exactly {SLOTS} users" in result.stderr
        return
    result.check_returncode()
    env = yaml.safe_load(result.stdout)["global_env"]
    assert env["FROM_TOPOLOGY"]
    assert env["PREFILL_USE_TRACE"] == (trace if trace is not None else "1")
    assert env["PREFILL_NUM_USERS"] == str(SLOTS)
    assert env["PREFILL_LAYER_ACK_D2H"] == "1"
    # KV Manager uses the DRISC service while both worker ranks are still live.
    assert env["TT_METAL_ENABLE_BLACKHOLE_DRAM_PROGRAMMABLE_CORES"] == "0"
    assert env["PREFILL_FABRIC_MODE"] == "2d_torus_x"
    assert env["PREFILL_PP_LAYER_COUNTS"] == "26,26"
    assert env["PREFILL_MANIFEST"] == str(demos / manifest)
    assert {key: env[key] for key in worker} == worker


def test_packed_worker_only_changes_the_forward_budget():
    manifests = Path(__file__).resolve().parents[3] / "deepseek_v3_d_p/tt/runners/manifests"
    serial = json.loads((manifests / "mistral_5_flash_4x4.json").read_text())["env"]
    packed = json.loads((manifests / "mistral_5_flash_4x4_packed.json").read_text())["env"]
    assert packed == {**serial, "PREFILL_FORWARD_TOKENS_BUDGET": "10240"}
    assert serial["PREFILL_CHUNK_SIZE"] == "2560"
    assert serial["PREFILL_USE_TRACE"] == "1"
    assert serial["TT_METAL_ENABLE_BLACKHOLE_DRAM_PROGRAMMABLE_CORES"] == "0"


def test_bad_budget_fails_before_device_discovery(tmp_path):
    launcher = tmp_path / "models/demos/flash/scripts/galaxy.sh"
    launcher.parent.mkdir(parents=True)
    shutil.copyfile(Path(__file__).resolve().parents[2] / "scripts/galaxy.sh", launcher)
    result = subprocess.run(
        ["bash", str(launcher), "true"],
        env={"PATH": os.environ["PATH"], "PREFILL_FORWARD_TOKENS_BUDGET": "5120"},
        text=True,
        capture_output=True,
    )
    assert result.returncode == 2 and "Expected F1 or F4" in result.stderr
