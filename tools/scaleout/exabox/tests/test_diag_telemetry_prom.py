#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for reading tt-telemetry's Prometheus endpoint: how a series'
path is rebuilt from its labels, and what changed between two bodies."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
SUITE_DIR = TESTS_DIR.parent / "health_check_test_suite"
for _path in (SUITE_DIR, TESTS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from diag.telemetry_prom import Differ, collector_path  # noqa: E402
from telemetry_fakes import CLOCK, INFO, TEMP, body  # noqa: E402


class PathTest(unittest.TestCase):
    def test_paths_follow_the_collector_layout(self) -> None:
        chip = {"hostname": "h", "tray": "1", "chip": "3", "aisle": "", "hall": "", "rack": "", "shelf_u": ""}
        cases = [
            ("tt_asic_temperature_celsius", {**chip, "unit": "C"}, "h/tray1/chip3/tt_asic_temperature_celsius"),
            ("tt_ethernet_retrain_count", {**chip, "channel": "2"}, "h/tray1/chip3/channel2/tt_ethernet_retrain_count"),
            ("tt_fabric_config", {**chip, "channel": "2"}, "h/tray1/chip3/channel2/fabric/tt_fabric_config"),
            (
                "tt_fabric_router_state",
                {**chip, "channel": "2", "erisc_core": "1"},
                "h/tray1/chip3/channel2/fabric/erisc1/tt_fabric_router_state",
            ),
            (
                "tt_ethernet_txq_resend_count",
                {**chip, "channel": "2", "queue": "0"},
                "h/tray1/chip3/channel2/queue0/tt_ethernet_txq_resend_count",
            ),
            ("tt_dram_trained", {**chip, "module": "5"}, "h/tray1/chip3/dram/module5/tt_dram_trained"),
            (
                "tt_device_dram_used_megabytes",
                {**chip, "unit": "MB"},
                "h/tray1/chip3/dram/tt_device_dram_used_megabytes",
            ),
            ("tt_gddr_max_temperature_celsius", chip, "h/tray1/chip3/dram/tt_gddr_max_temperature_celsius"),
            ("tt_dispatch_program_count", {**chip, "cq": "1"}, "h/tray1/chip3/cq1/tt_dispatch_program_count"),
            ("tt_noc_alive", {**chip, "noc": "0"}, "h/tray1/chip3/noc0/tt_noc_alive"),
            ("tt_l2cpu_clock_mhz", {**chip, "l2cpu": "2"}, "h/tray1/chip3/l2cpu2/tt_l2cpu_clock_mhz"),
            ("tt_throttle_ms", {**chip, "limiter": "board_power"}, "h/tray1/chip3/throttle/board_power/tt_throttle_ms"),
            ("tt_dvfs_max_pass_us", chip, "h/tray1/chip3/dvfs/tt_dvfs_max_pass_us"),
            ("tt_pcie_link_alive", chip, "h/tray1/chip3/pcie/tt_pcie_link_alive"),
            ("tt_dram_total_megabytes", {"hostname": "h", "unit": "MB"}, "h/dram/tt_dram_total_megabytes"),
            (
                "tt_process",
                {"hostname": "h", "pid": "7", "command_line": "tt-smi -f /tmp/x"},
                "h/processes/7/tt_process",
            ),
            ("tt_process_count", {"hostname": "h"}, "h/processes/tt_process_count"),
            (
                "tt_is_connected",
                {"hostname": "h", "endpoint": "ws://127.0.0.1:18097/ws", "endpoint_name": "127.0.0.1:18097_ws"},
                "h/telemetry/connections/127.0.0.1:18097_ws/tt_is_connected",
            ),
            ("tt_reset_count", {"hostname": "h"}, "h/telemetry/tt_reset_count"),
            (
                "tt_telemetry_collection_interval_ms",
                {"hostname": "h"},
                "h/telemetry/tt_telemetry_collection_interval_ms",
            ),
            ("tt_machine_type_info", {"hostname": "h", "board_name": "S7T-MB"}, "h/tt_machine_type_info"),
            # The deployed build labels a link's port and far end; neither is part of the path.
            (
                "tt_fabric_router_state",
                {**chip, "channel": "0", "erisc_core": "0", "port_id": "3", "port_type": "QSFP_DD"},
                "h/tray1/chip3/channel0/fabric/erisc0/tt_fabric_router_state",
            ),
            (
                "tt_ethernet_link_up",
                {**chip, "channel": "4", "remote_hostname": "g", "remote_tray": "2", "remote_chip": "1"},
                "h/tray1/chip3/channel4/tt_ethernet_link_up",
            ),
            # A label the rules do not know still keeps series apart.
            ("tt_fan_rpm", {**chip, "fan": "1"}, "h/tray1/chip3/fan1/tt_fan_rpm"),
        ]
        for name, labels, path in cases:
            with self.subTest(name=name, path=path):
                self.assertEqual(collector_path(name, labels), path)


class DifferTest(unittest.TestCase):
    def test_first_body_is_every_series_with_its_type(self) -> None:
        diff = Differ().diff(body(1000))
        self.assertTrue(diff.first)
        got = {s.path: (s.kind, s.unit, v) for s, v in diff.new}
        self.assertEqual(
            got,
            {
                "h/telemetry/tt_driver_initialized": ("bool", "", True),
                CLOCK: ("uint", "", 1000),
                "h/telemetry/tt_telemetry_collection_interval_ms": ("uint", "", 50),
                "h/telemetry/tt_reset_count": ("uint", "", 0),
                TEMP: ("double", "C", 41.5),
                INFO: ("string", "", "0.7.6"),
            },
        )
        info = next(s for s, _ in diff.new if s.path == INFO)
        self.assertEqual(info.labels, {"hostname": "h"})

    def test_later_bodies_are_what_changed(self) -> None:
        d = Differ()
        d.diff(body(1000))
        self.assertEqual(d.diff(body(1000)).changed, [])
        diff = d.diff(body(1050, temp=42.0))
        self.assertEqual({s.path: v for s, v in diff.changed}, {CLOCK: 1050, TEMP: 42.0})
        self.assertEqual((diff.new, diff.removed), ([], []))

    def test_a_string_that_changes_is_an_update_not_a_new_series(self) -> None:
        d = Differ()
        d.diff(body(1000))
        diff = d.diff(body(1000, version="0.7.7"))
        self.assertEqual([(s.path, v) for s, v in diff.changed], [(INFO, "0.7.7")])
        self.assertEqual((diff.new, diff.removed), ([], []))

    def test_a_label_that_changes_alone_is_an_update(self) -> None:
        def link(remote_chip: bytes) -> bytes:
            return (
                b"# HELP tt_ethernet_link_up Boolean metric from Tenstorrent\n# TYPE tt_ethernet_link_up gauge\n"
                b'tt_ethernet_link_up{hostname="h",tray="1",chip="3",channel="4",remote_chip="%s"} 1\n'
            ) % remote_chip

        d = Differ()
        d.diff(link(b"1"))
        self.assertEqual(d.diff(link(b"1")).changed, [])
        diff = d.diff(link(b"2"))
        self.assertEqual(
            [(s.path, s.labels["remote_chip"], v) for s, v in diff.changed],
            [("h/tray1/chip3/channel4/tt_ethernet_link_up", "2", True)],
        )
        self.assertEqual((diff.new, diff.removed), ([], []))

    def test_series_that_go_are_removed_and_come_back_new(self) -> None:
        d = Differ()
        d.diff(body(1000))
        gone = d.diff(body(1050, chip=False))
        self.assertEqual(gone.removed, [TEMP])
        back = d.diff(body(1100, temp=40.0))
        self.assertEqual([(s.path, v) for s, v in back.new], [(TEMP, 40.0)])
        self.assertNotIn(TEMP, [s.path for s, _ in back.changed])

    def test_labels_are_unescaped_and_values_may_hold_spaces(self) -> None:
        text = (
            b"# HELP tt_process String metric from Tenstorrent (value stored in label)\n# TYPE tt_process gauge\n"
            b'tt_process{command_line="sh -c \\"echo a\\\\b\\"\\nls",hostname="h",pid="9",value="sh"} 1\n\n'
            b"# HELP tt_x Floating-point metric from Tenstorrent\n# TYPE tt_x gauge\n"
            b'tt_x{hostname="h",tray="1",chip="0"} NaN\n\n'
            b'tt_y{hostname="h"} 7\n\n'
        )
        diff = Differ().diff(text)
        got = {s.path: (s, v) for s, v in diff.new}
        process, name = got["h/processes/9/tt_process"]
        self.assertEqual(name, "sh")
        self.assertEqual(process.labels["command_line"], 'sh -c "echo a\\b"\nls')
        self.assertIsNone(got["h/tray1/chip0/tt_x"][1])
        # No HELP line: the value still reads as a number.
        self.assertEqual(got["h/tt_y"][1], 7)
        self.assertEqual(diff.unparsed, 0)

    def test_reset_brings_the_next_body_back_whole(self) -> None:
        d = Differ()
        d.diff(body(1000))
        d.reset()
        diff = d.diff(body(1050))
        self.assertTrue(diff.first)
        self.assertEqual(len(diff.new), 6)


if __name__ == "__main__":
    unittest.main()
