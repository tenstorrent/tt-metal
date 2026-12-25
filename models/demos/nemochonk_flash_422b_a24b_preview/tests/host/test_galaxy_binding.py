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


@pytest.mark.parametrize(("trace", "tokens", "users"), [("1", "2560", 16), ("0", "10240", 16), ("1", "10240", 17)])
def test_galaxy_binding(tmp_path, trace, tokens, users):
    pkg = Path(__file__).resolve().parents[2]
    demos = tmp_path / "models/demos"
    launcher = demos / pkg.name / "scripts/galaxy.sh"
    manifest = Path("deepseek_v3_d_p/tt/runners/manifests/mistral_5_flash_4x4.json")
    topology = demos / "common/prefill/runners/topology_configuration"
    for d in (launcher.parent, demos / manifest.parent, topology):
        d.mkdir(parents=True)
    shutil.copyfile(pkg / "scripts/galaxy.sh", launcher)
    profile = json.loads((pkg.parent / manifest).read_text())
    assert profile["env"]["PREFILL_NUM_USERS"] == "16"
    profile["env"]["PREFILL_NUM_USERS"] = str(users)
    (demos / manifest).write_text(json.dumps(profile))
    binding = topology / f"pipeline_prefill_request_intragalaxy_2rank_4x4.{socket.gethostname()}.yaml"
    binding.write_text("global_env: {FROM_TOPOLOGY: yes}\n")
    fake_tt_run = tmp_path / "tt-run"
    fake_tt_run.write_text('#!/bin/sh\nset -e\ntest "$1" = --rank-binding\ncat "$2"\n')
    fake_tt_run.chmod(0o700)
    worker = {
        "PREFILL_USE_TRACE": trace,
        "PREFILL_FORWARD_TOKENS_BUDGET": tokens,
        "PREFILL_H2D_SERVICE_ID": "flash_test",
        "PREFILL_LAYER_COMPLETION_RING": "/flash_test_ring",
        "PREFILL_MIGRATION_EXPORT_TO_FILE": "1",
        "PREFILL_MODEL_DESCRIPTOR_PATH": "/shared/descriptor.json",
        "PREFILL_MIGRATION_DEVICE_MAP_PATH": "/shared/mesh.json",
        "PREFILL_MIGRATION_TABLE_PATH": "/shared/kv.pb",
        "TT_D_GEN_HOME": "/opt/dgen",
        "TT_METAL_FABRIC_DISABLE_INTERMESH_VC": "1" if tokens == "2560" else "0",
        "M5_REPLAY_TAIL_CHUNKS": "1",
        "M5_REPLAY_ALL_POSITIONS": "1",
        "M5_REFERENCE_TOP1": "/shared/reference-top1",
        "M5_HELD_OUT_REPLAY": "/shared/long",
        "M5_HELD_OUT_STORED_REPLAY": "/shared/long-stored",
        "M5_MOE_CONVERSION": "full-both" if tokens == "2560" else "plain",
        "PREFILL_FLASH_ROUTED_CONVERSION": "plain" if tokens == "2560" else "projected",
        "MALLOC_ARENA_MAX": "2",
        "MALLOC_MMAP_THRESHOLD_": "1048576",
        "MALLOC_TRIM_THRESHOLD_": "1048576",
    }
    result = subprocess.run(
        ["bash", str(launcher), "true"],
        env={**worker, "PATH": f"{tmp_path}:{os.environ['PATH']}", "PREFILL_NUM_USERS": "2"},
        text=True,
        capture_output=True,
    )
    if users != 16:
        assert result.returncode and "exactly 16 users" in result.stderr
        return
    result.check_returncode()
    env = yaml.safe_load(result.stdout)["global_env"]
    assert env["FROM_TOPOLOGY"]
    assert env["PREFILL_NUM_USERS"] == "16"
    assert env["PREFILL_LAYER_ACK_D2H"] == "1"
    # KV Manager uses the DRISC service while both worker ranks are still live.
    assert env["TT_METAL_ENABLE_BLACKHOLE_DRAM_PROGRAMMABLE_CORES"] == "0"
    assert env["PREFILL_FABRIC_MODE"] == "2d_torus_x"
    assert env["PREFILL_PP_LAYER_COUNTS"] == "26,26"
    assert env["PREFILL_MANIFEST"] == str(demos / manifest)
    assert {key: env[key] for key in worker} == worker


def test_packed_worker_also_leaves_dram_cores_for_migration():
    manifests = Path(__file__).resolve().parents[3] / "deepseek_v3_d_p/tt/runners/manifests"
    env = yaml.safe_load((manifests / "mistral_5_flash_4x4_packed.json").read_text())["env"]
    assert env["TT_METAL_ENABLE_BLACKHOLE_DRAM_PROGRAMMABLE_CORES"] == "0"
