#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

# From a built DJ checkout (554541d6bae), run bash repro_kv.sh [--collect-only].
set -eo pipefail
j=models/demos/deepseek_v41_flash_d_p
test -x scripts/run_safe_pytest.sh && test -d "$j" || { echo "Run from the tt-metal root" >&2; exit 2; }
if [[ -z ${VIRTUAL_ENV:-} && -f python_env/bin/activate ]]; then source python_env/bin/activate; fi
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export BRINGUP_ART=${BRINGUP_ART:-/scratch/$USER/bringup}
export BRINGUP_HF=${BRINGUP_HF:-$BRINGUP_ART/deepseek_v41_flash_d_p/hf_local}
export BRINGUP_SERVER_REPO=${BRINGUP_SERVER_REPO:-$HOME/repos/ds41-dgen}
export BRINGUP_SPEC=${BRINGUP_SPEC:-$PWD/$j/bringup/ledgers/galaxy_8x4-full/spec.yaml}
export DS41_AGENTIC_IDS=${DS41_AGENTIC_IDS:-$BRINGUP_ART/deepseek_v41_flash_d_p/input/texts/agentic_cc.json}
export BRINGUP_DGEN=0 BRINGUP_IMPL=device DS41_PREFILL_END=cap DS41_SERVING_LOAD=prefill
export DS41_DECODER_SKIP=decode DS41_ENGRAM_TABLE=resident

file=$(mktemp --suffix=.py "$j/tests/bringup/contract/test_repeat_kv_XXXXXXXX")
trap 'rm -f -- "$file"' EXIT
cat >"$file" <<'PY'
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import ttnn
from models.demos.common.bringup.testing.harness import device_timeout, mesh_parametrize, spec
from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import caches as C, server_rules as R

pytestmark = device_timeout(spec())


def sample(reader, layers):
    records = {}
    for cfg in C.served_configs(layers):
        snap = cfg.get("snapshot")
        for layer in cfg["layers"]:
            if (snap and layer >= 20) or layer in cfg.get("of", {}):
                continue
            for pos in range(0, 128, 32) if snap else (0, R.MAX_SEQ // 2, R.MAX_SEQ - 32):
                data = reader.record(cfg["name"], 0, layer, pos)
                assert len(data) == cfg["record_bytes"]
                records[layer, cfg["name"], pos] = data
    assert not reader.replica_mismatch and len(records) == 104
    return records


@mesh_parametrize
def test_repeat_kv(mesh_device, monkeypatch, tmp_path):
    ids = json.loads(Path(os.environ["DS41_AGENTIC_IDS"]).read_bytes())["token_ids"]
    assert hashlib.sha256(json.dumps(ids).encode()).hexdigest() == "bffdee742ae2d1dffe91f6fde8388d87fc2d47c0cbbbff48a9e4d82d90340eaa"
    c = R.CHUNK
    assert (R.SP, R.TP, c) == (8, 4, 5120)
    monkeypatch.setattr(R, "MAX_SEQ", 204 * c)
    layers = C.served_prefix()
    assert layers == list(range(40))
    _, runtime, kv = C.build(mesh_device, layers, 2)
    assert not runtime.config.use_trace and runtime._d2h is None
    runtime.set_layer_completion_sink(None)
    ids = np.asarray(ids)
    for run in (1, 2):
        print(f"Slot 0 pass {run}: 10 warmup + 204 continuous chunks")
        ttnn.synchronize_device(mesh_device)
        staged = [C.payload_tensor(mesh_device, R.server_payload(ids[a:a+c], a, a+c)) for a in range(0, R.MAX_SEQ, c)]
        ttnn.synchronize_device(mesh_device)
        for offset, count in ((0, 10), (10, 204)):
            for i in range(count):
                runtime.prefill_chunk(staged[i], kv, slot_id=0, actual_start=i*c, actual_end=(i+1)*c,
                                      request_id=offset+i, last=False, global_write_start=i*c)
                if (i+1) % 3 == 0 or i+1 == count:
                    ttnn.synchronize_device(mesh_device)
        for tensor in staged:
            ttnn.deallocate(tensor)
        if run == 1:
            table = C.export_table(runtime, kv, mesh_device, str(tmp_path / "kv.pb"), 40)
            reader = C.TableReader(table, C.device_map(mesh_device, str(tmp_path / "devices.json")))
            first = sample(reader, layers)
    second = sample(reader, layers)
    changed = {}
    for key, data in sorted(first.items()):
        n = sum(a != b for a, b in zip(data, second[key]))
        if n:
            layer, name, pos = key
            tag = "FIRST DIFFERENCE" if not changed else "DIFFERENCE"
            print(f"{tag} layer={layer} config={name} pos={pos} changed_bytes={n}/{len(data)}")
            changed[key] = n
    groups = len({key[:2] for key in changed})
    print(f"KV summary: {groups}/28 groups, {len(changed)}/104 records, {sum(changed.values())}/{sum(map(len, first.values()))} bytes changed")
    assert not changed, "Consecutive agentic_cc passes produced different sampled KV bytes"
PY

node="$file::test_repeat_kv[blackhole-box-8x4]"
if [[ $# == 1 && $1 == --collect-only ]]; then
    export TT_METAL_MOCK_CLUSTER_DESC_PATH=$PWD/tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_galaxy.yaml
    python -m pytest --collect-only -q "$node"
elif [[ $# == 0 ]]; then
    unset TT_METAL_MOCK_CLUSTER_DESC_PATH
    scripts/run_safe_pytest.sh --mesh --run-all --no-precompile "$node" -vv -s --tb=short --durations=0
else
    echo "Usage: bash repro_kv.sh [--collect-only]" >&2
    exit 2
fi
