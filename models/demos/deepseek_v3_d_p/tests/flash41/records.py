# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Read published Flash cache records and compare with calibrated references."""

import hashlib
import json

import pytest
import torch
from safetensors import safe_open

import ttnn
from models.demos.common.prefill.runners.migration import serialize_device_map
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import measure_accuracy, nrmse
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.schedule import RECORDS


def decode_record(raw, index):
    data = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    if not index:
        return data.view(torch.bfloat16).float().reshape(-1, 512)
    rows = data.reshape(-1, 192)
    assert not rows[:, 132:].count_nonzero()
    scales = rows[:, 128:132].contiguous().view(torch.float32)
    assert torch.isfinite(scales).all() and (scales > 0).all()
    return rows[:, :128].view(torch.float8_e4m3fn).float() * scales


def comparison_errors(golden, drift, layer, kind, got, start, end):
    # Match the host comparison's s56320 calibration (multiplier 2) and
    # the prefill server floor. Check rotary and non-rotary channels separately.
    d = drift[f"state_{kind}_L{layer:02d}"]
    residual = 1.0 if d.get("zero_target") or d.get("rel_res", 0) > 1 else d["pcc_res"]
    limit = max(0.93, 1 - 4 * max(1 - d["pcc"], 1 - residual))
    suffix = "_at_51200" if kind == "window_kv" and end == 51200 else ""
    with safe_open(golden / "kv_cache" / f"layer_{layer}{suffix}.safetensors", framework="pt") as f:
        target = f.get_slice(f"{kind}_cache_layer_{layer}")
        want = target[:] if kind == "window_kv" else target[start:end]
    assert want.shape == got.shape
    for channels, interval in (("nonrotary", slice(None, -64)), ("rotary", slice(-64, None))):
        name = f"{kind} layer {layer} rows {start}-{end} {channels}"
        expected, actual = want[:, interval].float(), got[:, interval]
        result = measure_accuracy(expected, actual, name=name, pcc_threshold=limit, nrmse_threshold=None)
        if result.failures:
            yield "; ".join(result.failures)
            continue
        rows = nrmse(expected, actual, slice_dim=0)
        print(
            f"[SC1 calibration] {name} group={result.nrmse:.8f} worst={rows.max().item():.8f} row={rows.argmax().item()}",
            flush=True,
        )


def final_digest(raw: bytes, index: bool, label: str) -> bytes:
    """Only finite, nonempty published output can certify a completed workload."""
    values = decode_record(raw, index)
    assert torch.isfinite(values).all(), f"Nonfinite final output in {label}"
    assert values.count_nonzero(), f"All-zero final output in {label}"
    return hashlib.sha256(raw).digest()


class RecordReader:
    def __init__(self, kv, tmp):
        self.table = kv.address_table()
        path = tmp / "devices.json"
        serialize_device_map(kv.mesh, str(path))
        self.devices = json.loads(path.read_text())

    def read(self, cid, layer, slot, lo, hi):
        for pos in range(lo, hi, 32):
            loc = self.table.lookup(layer, pos, slot, cid)
            nodes = self.table.get_device_group(loc.device_group_index).fabric_node_ids
            first = None
            for node in nodes:
                device = self.devices[f"{int(node.mesh_id)}:{int(node.chip_id)}"]
                data = bytes(ttnn.experimental.disaggregation.read_dram_umd(device, loc.noc_addr, loc.size_bytes))
                if first is None:
                    first = data
                elif first != data:
                    pytest.fail(f"Replica mismatch at {cid}, layer {layer}, slot {slot}, position {pos}")
            assert first is not None
            yield first

    def final_records(self, slot, start, end):
        states = {}
        for cid, r in enumerate(RECORDS):
            for layer in r.layers:
                if r.snapshot and layer >= 20:
                    continue
                lo, hi = (0, 128) if r.snapshot else (start, end)
                raw = b"".join(self.read(cid, layer, slot, lo, hi))
                label = f"{r.name} layer {layer} slot {slot} [{lo}, {hi})"
                states[cid, layer] = final_digest(raw, r.row_bytes == 192, label)
        return states
