# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""The fabric destination check (ttnn/cpp/ttnn/operations/ccl/common/kernels/hy4_fabric_dest_check.hpp) on ONE chip,
with no fabric: a core publishes a word in a program semaphore as a mux in program-local L1 does, another polls it
through the checked poll built OBSERVING (it records a bad value and goes on; nothing is ever written through the
value), and the host reads the client's record. Shown: a real L1 buffer address passes; a value below the
allocatable L1, at or past the end of L1 (a register address among them) or unaligned is recorded with its reason,
the mux core and the word's address; the first violation is the one kept.

    HY4_MOCK=1 .../run.sh <log> models/demos/deepseek_v3_d_p/tests/hy4/test_hy4_dest_check.py   (compiles)
    .../run.sh <log> models/demos/deepseek_v3_d_p/tests/hy4/test_hy4_dest_check.py              (one chip)

The stop itself (a value that fails, not observing: the client never returns from the check) is NOT run here: it is
a hung program by design.
"""

from __future__ import annotations

from loguru import logger

from models.demos.deepseek_v3_d_p.tt.hy4 import dest_check as dc

PUBLISHER, CLIENT = (0, 0), (1, 0)


def client_record(device):
    chips = dc.report(device, clear=True)
    if dc.MOCK:
        return None, None
    assert len(chips) == 1
    row = next(r for r in chips[0] if r["core"] == CLIENT)
    others = [r["core"] for r in chips[0] if r["core"] != CLIENT and any(r["records"])]
    assert not others, f"records on cores that polled nothing: {others}"
    assert row["records"][1] is None, "the client's NCRISC ran nothing"
    return row, row["records"][0]


def test_dest_check_probe(device):
    dc.report(device, clear=True)  # (whatever an earlier process left)

    # 1. a real L1 buffer address: silent
    at = dc.probe(device, 0, PUBLISHER, CLIENT)
    row, good = client_record(device)
    if dc.MOCK:
        for value in (1, 0x180000):
            dc.probe(device, value, PUBLISHER, CLIENT)
        logger.info("HY4_DEST_CHECK probe: compiled (mock)")
        return
    assert good is not None, "the client left no record: the check is not in its kernel"
    floor = good["floor"]
    logger.info(
        f"HY4_DEST_CHECK probe: a real buffer address 0x{good['last']:x}: {good}; the records at L1 "
        f"0x{row['mailbox']:x}, l1_unreserved_start 0x{row['l1_unreserved_start']:x}, reserved map end "
        f"0x{row['map_end']:x}; publisher at NoC {at}"
    )
    assert good["polls"] == 1 and good["violations"] == 0 and good["observe"] == 1, good
    assert floor <= good["last"] < dc.L1_END and good["last"] % 16 == 0, good
    assert floor == max(row["l1_unreserved_start"], row["map_end"]), (floor, row)
    assert good["lowest"] == good["highest"] == good["last"], good

    # 2. values a client must not write through: recorded, with the reason
    bad = [
        (1, 1),
        (0x60, 1),  # the mailbox
        (row["map_end"], 1) if row["map_end"] < floor else (floor - 16, 1),  # the kernel config ring
        (floor - 16, 1),
        (floor + 4, 3),
        (floor + 0x1008, 3),
        (dc.L1_END, 2),
        (0x40000000, 2),
        (0xFFB20000, 2),  # a core's NoC interface registers
        (0xFFFFFFF0, 2),
    ]
    for value, reason in bad:
        dc.probe(device, value, PUBLISHER, CLIENT)
        _, r = client_record(device)
        assert r is not None and r["polls"] == 1 and r["violations"] == 1, (hex(value), r)
        assert r["value"] == value and r["where"] >> 24 == reason, (hex(value), reason, r)
        assert ((r["where"] >> 16) & 0xFF, (r["where"] >> 8) & 0xFF) == at, (r, at)
        assert row["map_end"] <= r["semaphore"] < floor, r  # (a word of the kernel config ring)
        logger.info(f"HY4_DEST_CHECK probe: 0x{value:08x} -> {dc.violation_text(r)}")

    # 3. the edges that pass
    for value in (floor, dc.L1_END - 16):
        dc.probe(device, value, PUBLISHER, CLIENT)
        _, r = client_record(device)
        assert r["polls"] == 1 and r["violations"] == 0 and r["last"] == value, (hex(value), r)

    # 4. a sequence without a clear: the counts add up and the FIRST violation is kept
    for value in (0, 0xFFB20000, 0, 1):
        dc.probe(device, value, PUBLISHER, CLIENT)
    _, r = client_record(device)
    assert r["polls"] == 4 and r["violations"] == 2 and r["value"] == 0xFFB20000 and r["where"] >> 24 == 2, r
    assert r["lowest"] == 1 and r["highest"] == 0xFFB20000 and r["last"] == 1, r
    _, r = client_record(device)
    assert r is None, "the clear left a record"
    logger.info(f"HY4_DEST_CHECK probe: passed; {len(bad)} bad values recorded, 3 good values silent")
