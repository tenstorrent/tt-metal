# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Read published Flash cache records and compare with calibrated references."""

import json

import pytest
import torch
from safetensors import safe_open

import ttnn
from models.demos.common.prefill.runners.migration import serialize_device_map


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
    for interval in (slice(None, -64), slice(-64, None)):
        x, y = got[:, interval].flatten(), want[:, interval].float().flatten()
        score = torch.corrcoef(torch.stack((x, y)))[0, 1].item()
        if not score >= limit:
            yield f"{kind} layer {layer} rows {start}-{end} {interval} PCC {score} below {limit}"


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
