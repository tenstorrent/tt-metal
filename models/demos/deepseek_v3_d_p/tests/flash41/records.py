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


# s56320, in (whole group, worst row) NRMSE order for non-rotary then rotary
# channels. Window error rises sharply from block 9. Compressed records
# have four distinct projections, with the final one at full token rate.
_NRMSE = {
    "window_kv": {
        0: ((0.14, 0.45), (0.07, 0.30)),
        9: ((0.30, 1.60), (0.19, 1.35)),
    },
    "compress_kv": {
        2: ((0.14, 0.24), (0.13, 0.23)),
        8: ((0.18, 1.02), (0.18, 0.54)),
        14: ((0.28, 1.76), (0.21, 2.12)),
        20: ((0.26, 4.60), (0.22, 2.62)),
    },
    "index_k": {
        2: ((0.04, 0.11), (0.035, 0.12)),
        8: ((0.08, 0.90), (0.067, 0.52)),
        14: ((0.19, 1.61), (0.17, 1.90)),
        20: ((0.18, 2.06), (0.17, 2.64)),
    },
}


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
    band = (0 if layer < 9 else 9) if kind == "window_kv" else layer
    limits = _NRMSE[kind][band]
    for channels, interval, (group_limit, row_limit) in (
        ("nonrotary", slice(None, -64), limits[0]),
        ("rotary", slice(-64, None), limits[1]),
    ):
        name = f"{kind} layer {layer} rows {start}-{end} {channels}"
        expected, actual = want[:, interval].float(), got[:, interval]
        result = measure_accuracy(expected, actual, name=name, pcc_threshold=limit, nrmse_threshold=group_limit)
        if result.failures:
            yield "; ".join(result.failures)
            continue
        # A zeroed row scores 1, inside some deep-layer error envelopes.
        missing = (expected != 0).any(dim=1) & (actual == 0).all(dim=1)
        if missing.any():
            yield f"{name} zeroed row {missing.nonzero()[0].item()}"
            continue
        worst, row = nrmse(expected, actual, slice_dim=0).max(dim=0)
        if not worst <= row_limit:
            yield f"{name} row {row.item()} NRMSE {worst.item():.6f} exceeds {row_limit}"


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
