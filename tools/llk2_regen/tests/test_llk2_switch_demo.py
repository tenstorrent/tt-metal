# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Usage: TT_LLK2_TRACE_DIR=<dir> pytest tools/llk2_regen/tests/test_llk2_switch_demo.py

LLK 2.0 switch demo (drop with its commit): the example op (ttnn.composite_example, two launches of
ExampleDeviceOperation) stores llk2::Switch in its operation_attributes and selects the test-only twin
tt_metal/tt-llk/llk2/kernels/eltwise_sfpu_switch_demo.cpp when the switch is on. In ONE process it checks:
  1. switch off: the 1.0 kernel compiles, nothing is printed;
  2. TT_LLK2=1: the 2.0 file compiles, LLK2_SWITCH_ACTIVE is printed, no miss for the example op;
  3. TT_LLK2=1 TT_LLK2_KEEP_1_0=<its id>: the 1.0 kernel compiles again for the new cache entry and its miss is printed;
  4. back to TT_LLK2=1 and then off: program-cache hits (no new entries, nothing compiles), results unchanged;
and that LLK2_SWITCH_ACTIVE appeared exactly once. TT_LLK2_TRACE_DIR is needed to see which source each launch
compiled (and the id).
"""
import glob
import json
import os
import re

import pytest
import torch

import ttnn

DEMO_SRC = "tt_metal/tt-llk/llk2/kernels/eltwise_sfpu_switch_demo.cpp"
V1_SRC = "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/compute/eltwise_sfpu.cpp"
OP = "ExampleDeviceOperation"


def _kernel_lines():
    out = []
    for p in glob.glob(os.path.join(os.environ["TT_LLK2_TRACE_DIR"], f"kernels-{os.getpid()}.jsonl")):
        with open(p) as f:
            out += [json.loads(l) for l in f if l.strip()]
    return [r for r in out if r.get("op") == OP]


def _run(device, x):
    y = ttnn.composite_example(ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=device))
    return ttnn.to_torch(y)


@pytest.mark.skipif(not os.environ.get("TT_LLK2_TRACE_DIR"), reason="needs TT_LLK2_TRACE_DIR")
def test_llk2_switch_demo(device, monkeypatch, capfd):
    monkeypatch.delenv("TT_LLK2", raising=False)
    monkeypatch.delenv("TT_LLK2_KEEP_1_0", raising=False)
    torch.manual_seed(0)
    x = torch.rand((64, 128), dtype=torch.bfloat16)
    err = ""

    # 1. off
    seen = len(_kernel_lines())
    assert torch.equal(_run(device, x), x)
    new = _kernel_lines()[seen:]
    assert {r["source"] for r in new} == {V1_SRC}, new
    v1_id = new[0]["id"]
    entries_off = device.num_program_cache_entries()
    err += capfd.readouterr().err
    assert "LLK2_SWITCH" not in err

    # 2. on
    monkeypatch.setenv("TT_LLK2", "1")
    seen = len(_kernel_lines())
    assert torch.equal(_run(device, x), x)
    new = _kernel_lines()[seen:]
    assert {r["source"] for r in new} == {DEMO_SRC}, new
    entries_on = device.num_program_cache_entries()
    assert entries_on == entries_off + 1
    out = capfd.readouterr().err
    err += out
    assert "LLK2_SWITCH_ACTIVE" in out
    assert not re.search(rf"LLK2_SWITCH_MISS op={OP} ", out), out

    # 3. on, kept on 1.0
    monkeypatch.setenv("TT_LLK2_KEEP_1_0", v1_id)
    seen = len(_kernel_lines())
    assert torch.equal(_run(device, x), x)
    new = _kernel_lines()[seen:]
    assert {r["source"] for r in new} == {V1_SRC}, new
    assert device.num_program_cache_entries() == entries_on + 1
    out = capfd.readouterr().err
    err += out
    miss = re.findall(rf"LLK2_SWITCH_MISS op={OP} src=(\S+) hash=(\S+)", out)
    assert miss and miss[0][0] == V1_SRC, out

    # 4. toggling back hits the program cache: nothing compiles, no new entries
    entries = device.num_program_cache_entries()
    monkeypatch.delenv("TT_LLK2_KEEP_1_0")
    seen = len(_kernel_lines())
    assert torch.equal(_run(device, x), x)
    monkeypatch.delenv("TT_LLK2")
    assert torch.equal(_run(device, x), x)
    assert len(_kernel_lines()) == seen
    assert device.num_program_cache_entries() == entries
    err += capfd.readouterr().err

    assert err.count("LLK2_SWITCH_ACTIVE") == 1, err
    print(f"LLK2_DEMO kernel_id={v1_id} entries off/on/kept={entries_off}/{entries_on}/{entries}")
    # Re-emit the captured hook lines so the run log keeps them.
    for line in err.splitlines():
        if line.startswith("LLK2_SWITCH"):
            print(line)
