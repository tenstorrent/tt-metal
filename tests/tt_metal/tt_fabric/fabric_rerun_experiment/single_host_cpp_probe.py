# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Run a checked native fabric workload and sample its routers after the gtest process exits."""

import argparse
import json
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from ttexalens.coordinate import OnChipCoordinate
from ttexalens.tt_exalens_init import init_ttexalens
from ttexalens.tt_exalens_lib import read_word_from_device

TESTS = ("GlobalSemaphoreMetal2ReceiverWriteAndUpOverFabric", "RecordRouterCensusMap")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    report = args.result.with_suffix(".xml")
    filters = ":".join(f"Fabric2DFixture.{name}" for name in TESTS)
    start = time.monotonic()
    subprocess.run(
        [
            "build/test/tt_metal/tt_fabric/fabric_unit_tests",
            f"--gtest_filter={filters}",
            f"--gtest_output=xml:{report}",
        ],
        check=True,
        timeout=840,
    )
    elapsed = time.monotonic() - start
    cases = ET.parse(report).findall(".//testcase")
    if {c.get("name") for c in cases if c.get("result") == "completed"} != set(TESTS):
        raise RuntimeError("Both native cases must execute successfully")
    case = next(c for c in cases if c.get("name") == "RecordRouterCensusMap")
    props = {p.attrib["name"]: p.attrib["value"] for p in case.findall("./properties/property")}
    context = init_ttexalens()
    routers = {}
    for line in props["routers"].splitlines():
        chip, xy = line.split()
        loc = OnChipCoordinate.create(xy, context.devices[int(chip)], coord_type="translated")
        routers[line] = {
            field: read_word_from_device(loc, int(props[address]), context=context)
            for field, address in (("status", "status_address"), ("termination", "termination_address"))
        }
    if not routers:
        raise RuntimeError("No active routers in the native workload")
    result = {
        "open_s": None,
        "process_s": elapsed,
        "routers": routers,
        "status_address": int(props["status_address"]),
        "termination_address": int(props["termination_address"]),
        "terminated_value": int(props["terminated"]),
    }
    args.result.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
