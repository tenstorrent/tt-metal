#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The firmware check on a fake GALAXY_DIR and /sys: no device is opened; the reads and the judge are real."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
SUITE_DIR = TESTS_DIR.parent / "health_check_test_suite"
sys.path.insert(0, str(SUITE_DIR))
sys.path.insert(0, str(TESTS_DIR))
sys.path.insert(0, str(SUITE_DIR / "diag"))
sys.path.insert(0, str(SUITE_DIR / "galaxy"))

from diag import firmware  # noqa: E402
from diag.model import FAIL, PASS, SKIP, WARN, Phase  # noqa: E402
from diag.verdict import DO_BY_IP, verdict_lines  # noqa: E402
import fw_reads  # noqa: E402


# two chips, one with a real boot-fs layout: table descriptor + one image; the other reads nothing
def _fd(tag: bytes, size: int) -> bytes:
    d = (
        (16).to_bytes(4, "little")
        + (0).to_bytes(4, "little")
        + size.to_bytes(4, "little")
        + (0x99887766).to_bytes(4, "little")
    )
    d += (0).to_bytes(4, "little") + tag + b"\0" * (8 - len(tag))
    return d + fw_reads.cksum(d).to_bytes(4, "little")


TABLE = _fd(b"one", 4) + bytes(8) + (1 << 24 | 4).to_bytes(4, "little") + bytes(20)  # flags: invalid | size 4
REC_OK = {"bdf": "46:00.0", "table": TABLE.hex(), "sums": {"one": 0x99887766 & 0xFFFFFFFF}}
REC_ERR = {"bdf": "47:00.0", "err": "OSError: boom"}


class FirmwareTest(unittest.TestCase):
    def test_parse_table_and_judge_spi(self):
        fds = fw_reads.parse_table(TABLE * 16)
        self.assertEqual([fd["tag"] for fd in fds], ["one"])
        out, summary = fw_reads.judge_spi([REC_OK, REC_ERR], lambda b: f"{b} tray 1")
        self.assertIn("SPI images not checked", " ".join(out))  # the err record became an INFO line
        self.assertIn("on 47:00.0 tray 1", " ".join(out))

    def test_judge_eth_warns_on_stale_heartbeat(self):
        hb = lambda v: (0xABCD << 16) | v  # the signature in the upper 16 bits of each heartbeat read
        two = [  # two cores: one advancing, one stuck: the stuck one is named
            [9, 8, (0xABCD << 16) | 10, hb(5), hb(6), 1],
            [10, 8, (0xABCD << 16) | 10, hb(5), hb(5), 1],
        ]
        out, es, tl = fw_reads.judge_eth([{"bdf": "46:00.0", "eth": two}], lambda b: f"{b} tray 1")
        self.assertTrue(any("heartbeat not advancing" in ln and "10-8" in ln for ln in out))
        self.assertIn("TLB not checked", tl)  # no tlb records

    def test_judge_majority_version_split(self):
        hb = lambda v: (0xABCD << 16) | v
        mk = lambda bdf, v: {"bdf": bdf, "eth": [[9, 8, (0xABCD << 16) | v, hb(1), hb(2), 1]]}
        out, es, tl = fw_reads.judge_eth(
            [mk("46:00.0", 10), mk("47:00.0", 11), mk("48:00.0", 10)], lambda b: f"{b} tray 1"
        )
        self.assertTrue(any("ETH firmware" in ln and "47:00.0" in ln for ln in out))

    def test_judge_eth_info_lines_on_a_single_chip(self):
        hb = lambda v: (0xABCD << 16) | v
        rec = {"bdf": "46:00.0", "eth": [[9, 8, (0xABCD << 16) | 10, hb(5), hb(5), 1]]}
        out, es, tl = fw_reads.judge_eth([rec], lambda b: f"{b} tray 1")
        self.assertTrue(any("heartbeat did not advance" in ln or "heartbeat not advancing" in ln for ln in out))

    def test_firmware_check_end_to_end(self):
        """Two chips in a fake sysfs, one with a boot-fs checksum that differs from the stored one: FAIL with the fw repair."""
        bad = {**REC_OK, "bdf": "47:00.0", "sums": {"one": 1}}

        def fake_step(argv, out):  # the reader's own output, one record per chip
            recs = [REC_OK, bad] if argv[2] == "spi" else []
            out.write_text("".join(json.dumps(r) + "\n" for r in recs))

        with tempfile.TemporaryDirectory() as td:
            sysfs = Path(td) / "sys"
            for n, bdf in enumerate(("0000:46:00.0", "0000:47:00.0")):
                dev = sysfs / "devices" / bdf
                dev.mkdir(parents=True)
                node = sysfs / "class/tenstorrent" / f"tenstorrent!{n}!x"
                node.mkdir(parents=True)
                (node / "device").symlink_to(dev)
            gdir = Path(td) / "galaxy"
            gdir.mkdir()
            (gdir / "fw_reads.py").write_text((SUITE_DIR / "galaxy" / "fw_reads.py").read_text())
            with mock.patch.object(firmware, "SYS", sysfs), mock.patch.object(
                firmware, "GALAXY_DIR", gdir
            ), mock.patch.object(firmware, "_step", fake_step):
                c = firmware.firmware_check(Path(td) / "out")
        self.assertEqual((c.name, c.ip, c.status), ("firmware_reads", "fw", FAIL))
        self.assertIn("SPI FAIL", c.details)
        p = Phase(name="tests")
        p.add(c)
        p.rollup()
        lines = verdict_lines({"phases": {"tests": asdict(p)}})
        self.assertTrue(any(DO_BY_IP["fw"] in ln for ln in lines), lines)

    def test_firmware_check_fails_on_a_fail_line(self):
        lines = ["firmware SPI FAIL 46:00.0 tray 1 image one: crc read 0x12345678 stored 0x9abcdef0"]
        with mock.patch.object(firmware, "_step", lambda *a: None), mock.patch.object(
            firmware.subprocess, "run", return_value=mock.Mock(stdout="\n".join(lines + ["firmware reads: x"]))
        ):
            c = firmware.firmware_check(Path(tempfile.mkdtemp()))
        self.assertEqual(c.status, FAIL)
        self.assertIn("crc read", c.details)

    def test_each_chip_imports_only_its_two_read_libraries(self):
        with self.assertRaises(ValueError):
            fw_reads.each_chip("/dev/null", "os", lambda *a: None)


if __name__ == "__main__":
    unittest.main()
