"""pf2P: DRAM per resident slot. build with P_SLOTS slots at P_MAXSEQ, report DRAM (per bank) after build, after creating every slot's state, and run one short request in the last slot."""
import os
import time

import ttnn
from models.demos.common.bringup.testing.harness import mesh_parametrize, spec
from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import caches as C
from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import server_rules as R
from pf_two_node.test_p_export2 import build
import numpy as np, json

S = spec()


def dram(mesh, tag):
    mv = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
    print(f"SL DRAM {tag}: allocated/bank {mv.total_bytes_allocated_per_bank/2**20:.1f} MiB free/bank {mv.total_bytes_free_per_bank/2**20:.1f} MiB", flush=True)
    return mv.total_bytes_allocated_per_bank / 2**20


@mesh_parametrize(timeout_s=6 * 3600)
def test_p_slots(mesh_device, monkeypatch):
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    if os.environ.get(settings.env_name("ENGRAM_TABLE")) is None:
        monkeypatch.setenv(settings.env_name("ENGRAM_TABLE"), str(settings.table["ENGRAM_TABLE"].default))
    maxseq, nslot = int(os.environ["P_MAXSEQ"]), int(os.environ["P_SLOTS"])
    chunk = int(S.get("target.chunk"))
    monkeypatch.setitem(S.data["target"], "seq", maxseq)
    sp = int(tuple(mesh_device.shape)[0])
    a0 = dram(mesh_device, "before build")
    runtime, kv = build(mesh_device, nslot, maxseq, chunk)
    a1 = dram(mesh_device, f"after build ({nslot} slots at max_seq {maxseq})")
    for s in range(nslot):
        runtime.state(kv, s)
    a2 = dram(mesh_device, "after creating every slot's state")
    ids = np.asarray(json.load(open(os.environ["P_IDS"]))["token_ids"], dtype=np.int64)
    s = nslot - 1
    inp = C.payload_tensor(mesh_device, R.server_payload(ids[:5120], 0, 5120, chunk=chunk, sp=sp))
    runtime.prefill_chunk(inp, kv, slot_id=s, actual_start=0, actual_end=5120, request_id=0, last=False, global_write_start=0)
    ttnn.synchronize_device(mesh_device)
    a3 = dram(mesh_device, "after one chunk in the last slot")
    print(f"SL SUMMARY max_seq={maxseq} slots={nslot}: allocated {a1:.0f} MiB/bank after build, {a2:.0f} after states, {a3:.0f} after a chunk; KV slab+state cost over weights = see two runs with different P_SLOTS", flush=True)
    print("SL DONE", flush=True)
