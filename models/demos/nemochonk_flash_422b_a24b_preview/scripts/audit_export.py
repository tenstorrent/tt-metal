# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Audit a saved Flash worker export without connecting to chips or reading user data."""

import argparse
import json
from collections import Counter
from pathlib import Path

import ttnn
from models.demos.common.prefill.runners.migration import device_map_rank_sidecar_path

from ..reference.config import load_config
from ..tt.kv_layout import CONFIGS, KINDS, KvLayout
from ..tt.migration import STAGE_COUNTS, validate_slab_ranges
from ..tt.stage import CHUNK, DEPTH


def _read_map(path, count):
    rows = [tuple(map(int, line.split())) for line in Path(path).read_text().splitlines() if line.strip()]
    devices = {(mesh, chip): uid for mesh, chip, uid in rows}
    if len(rows) != count or len(devices) != count or len(set(devices.values())) != count:
        raise ValueError(f"Expected {count} distinct chips in {path}")
    return devices


def exported_nodes(path):
    # Preserve the row-major order of each rank sidecar. The shared file sorts by fabric ID.
    ranks = [_read_map(device_map_rank_sidecar_path(str(path), r), 16) for r in range(2)]
    if ranks[0] | ranks[1] != _read_map(path, 32):
        raise ValueError("Merged device map differs from the stage maps")
    return [list(m) for m in ranks]


def _pattern(lay, cid):
    """Owner and page of each record for layer zero of a compact slab, slot zero."""
    if cid < 2:
        for i in range(lay.segments(cid)):
            r, c, bank, page = lay.kv_record(0, 32 * i)
            yield r * 4 + c, page * 8 + bank
    else:
        # Reconstruct physical rows independently of the KDA table writer. The last
        # two SP rows each store two live head lanes and one inactive lane per column.
        width = 2 if cid == 2 else 11
        for i in range(lay.segments(cid)):
            head, part = divmod(i, width)
            col, local = divmod(head, 10)
            row = 0 if local < 3 else 1 if local < 6 else 2 if local < 8 else 3
            yield row * 4 + col, (local - (0, 3, 6, 8)[row]) * width + part


def audit_table(table, lay, nodes, *, forward_chunks=1, bases=None):
    """Check all live records and require zero bytes in the unused layer/config pairs."""
    d = ttnn.experimental.disaggregation
    if forward_chunks not in (1, 4) or table.num_configs() != 4:
        raise ValueError("Expected Flash F1 or F4 with four configs")
    if [len(row) for row in nodes] != [16, 16] or len(set(nodes[0] + nodes[1])) != 32:
        raise ValueError("Expected two disjoint 4x4 stages")
    by_chip = {chip: i for i, chip in enumerate(nodes[0] + nodes[1])}
    groups = {}

    def owner(group):
        if group not in groups:
            ids = list(table.get_device_group(group).fabric_node_ids)
            if len(ids) != 1:
                raise ValueError("State records must have one physical owner")
            groups[group] = by_chip[(int(ids[0].mesh_id), int(ids[0].chip_id))]
        return groups[group]

    result = []
    for rank in range(2):
        layers = range(26 * rank, 26 * (rank + 1))
        live = [[i for i in layers if i in lay.config_layers(cid)] for cid in range(4)]
        if tuple(map(len, live)) != STAGE_COUNTS:
            raise ValueError("Unexpected model layout")
        origins = [table.lookup(ids[0], 0, 0, cid).noc_addr for cid, ids in enumerate(live)]
        if bases is not None and list(bases[rank]) != origins:
            raise ValueError("Table addresses differ from the supplied stage allocation")
        bounds = validate_slab_ranges(lay, origins, token_slots=lay.slots + (forward_chunks == 4))
        for cid, name in enumerate(CONFIGS):
            c, size = table.config(cid), lay.record_bytes(cid)
            kind = d.KvChunkTensorType.Kv if cid < 2 else d.KvChunkTensorType.Snapshot
            actual = (
                table.config_name(cid),
                c.num_layers,
                c.num_slots,
                c.tensor_type,
                c.chunk_n_tokens,
                c.chunk_size_bytes,
                c.max_sequence_length,
            )
            if actual != (name, 52, lay.slots, kind, lay.tokens(cid), size, lay.extent(cid)):
                raise ValueError(f"Wrong table configuration for {KINDS[cid]}")
            pattern = list(_pattern(lay, cid))
            stride = lay.rows // 32 if cid < 2 else (6 if cid == 2 else 33)
            hits = Counter()
            for layer in layers:
                for slot in range(lay.slots):
                    rows = table.lookup_range(layer, 0, lay.extent(cid), slot, cid)
                    if layer not in live[cid]:
                        if any(x.size_bytes for x in rows):
                            raise ValueError(f"Unexpected bytes for inactive layer {layer} config {name}")
                        continue
                    offset = (slot * len(live[cid]) + live[cid].index(layer)) * stride
                    for i, (row, (chip, page)) in enumerate(zip(rows, pattern, strict=True)):
                        address, bank = divmod(offset + page, 8)
                        address = (bank << 32) + origins[cid] + address * size
                        if (
                            row.noc_addr != address
                            or row.size_bytes != size
                            or owner(row.device_group_index) != 16 * rank + chip
                        ):
                            raise ValueError(f"Wrong owner or address at {rank=} {cid=} {layer=} {slot=} record={i}")
                        hits[chip] += 1
            lo, hi = bounds[cid]
            result.append(
                dict(
                    rank=rank,
                    config=KINDS[cid],
                    entries=sum(hits.values()),
                    owners=len(hits),
                    bytes_per_record=size,
                    bank_bytes=hi - lo,
                )
            )
    return result


def audit_export(checkpoint, descriptor, table_path, device_map):
    doc = json.loads(Path(descriptor).read_text())
    n = doc["capacity"]["max_slots"]
    lay = KvLayout(load_config(checkpoint), (4, 4), range(52), CHUNK, DEPTH, n)
    p, kv = doc["prefill"], doc["kv"]
    if (
        doc["role"],
        doc["capacity"]["kv_depth"],
        p["chunk_size"],
        p["sp_factor"],
        kv["num_layers"],
        kv["layer_begin"],
        kv["layer_end"],
        kv["page_tokens"],
    ) != ("prefill", lay.padded_extent, CHUNK, 4, 52, 0, 52, 32):
        raise ValueError("Descriptor mismatch for 1M Flash prefill")
    nodes = exported_nodes(device_map)
    table = ttnn.experimental.disaggregation.import_from_protobuf_file(str(table_path))
    return audit_table(table, lay, nodes, forward_chunks=p["max_chunks_per_batch"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("checkpoint", "descriptor", "table_path", "device_map"):
        parser.add_argument(arg, type=Path)
    print(json.dumps(audit_export(**vars(parser.parse_args())), indent=2))
