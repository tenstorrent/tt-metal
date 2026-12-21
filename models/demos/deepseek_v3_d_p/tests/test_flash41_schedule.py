# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.deepseek_v3_d_p.reference.deepseek_v41.schedule import SlotState
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.records import RECORDS


@pytest.mark.parametrize("records", RECORDS, ids=lambda r: r.name)
def test_address_coverage(records):
    length = 61440
    seen = set()
    for slot in range(2):
        for layer in records.layers:
            for pos in range(0, 128 if records.snapshot else length, 32):
                chip, page = records.locate(slot, layer, pos, length)
                assert chip == (None if records.snapshot else (pos % 5120) // 160)
                assert (chip, page) not in seen
                assert 0 <= page < 2 * len(records.layers) * records.pages(length)
                seen.add((chip, page))
                for alias in records.aliases:
                    assert (chip, page) == records.locate(slot, alias, pos, length)
    assert len(seen) == (1 if records.snapshot else 32) * 2 * len(records.layers) * records.pages(length)


def test_served_shapes():
    assert [r.page_bytes for r in RECORDS] == [32768, 16384, 3072, 32768, 6144]
    assert RECORDS[4].aliases == (24, 28, 32, 36)
    assert RECORDS[1].layers == RECORDS[2].layers == (2, 8, 14)
    assert RECORDS[0].layers == tuple(range(40))


def test_interleaved_continuations(expect_error):
    slots = SlotState(2, 61440)

    def serve(*args):
        chunk = PrefillChunk(*args)
        slots.validate(chunk)
        slots.commit(chunk)

    serve(0, 0, 5120)
    serve(1, 0, 2536)
    serve(0, 5120, 10240)
    with expect_error(ValueError, "Missing window"):
        serve(1, 2560, 6000)
    serve(1, 2496, 6072)
    assert slots.ends == [10240, 6016]
    serve(0, 5120, 10240)
    serve(0, 5120, 5400)
    with expect_error(ValueError, "Missing window"):
        serve(0, 5088, 10208)
    serve(1, 0, 31)
    assert slots.ends == [5376, 0]
    with expect_error(ValueError, "Missing window"):
        serve(1, 32, 64)
    serve(1, 0, 32)
    assert slots.ends[1] == 0 and slots.retained[1] == 32
    serve(1, 32, 79)
    assert slots.ends[1] == 64 and slots.retained[1] == 64


def test_ttnn_address_table():
    import ttnn
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41.serving import address_table

    class Mesh:
        def get_fabric_node_id(self, coord):
            return ttnn.FabricNodeId(ttnn.MeshId(0), coord[0] * 4 + coord[1])

    bases = [(i + 1) << 24 for i in range(5)]
    length = 10240
    table = address_table(Mesh(), bases, 8, 2, length)
    for cid, r in enumerate(RECORDS):
        for slot in range(2):
            for layer in r.layers + r.aliases:
                for pos in range(0, 128 if r.snapshot else length, 32):
                    chip, page = r.locate(slot, layer, pos, length)
                    loc = table.lookup(layer, pos, slot, cid)
                    assert loc.size_bytes == r.page_bytes
                    assert loc.noc_addr == ((page % 8) << 32) + bases[cid] + (page // 8) * r.page_bytes
                    group = table.get_device_group(loc.device_group_index)
                    assert {int(n.chip_id) for n in group.fabric_node_ids} == (
                        set(range(32)) if chip is None else {chip}
                    )
