# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""perf/analyze_profile_zones.py on a synthetic device-profiler log (host only)."""

from models.demos.qwen38_flash_next.perf import analyze_profile_zones as az

HEADER = (
    "ARCH: blackhole, CHIP_FREQ[MHz]: 1000, Max Compute Cores: 130\n"
    "PCIe slot, core_x, core_y, RISC processor type, timer_id, time[cycles since reset], data, run host ID, trace id, "
    "trace id counter, zone name, type, source line, source file, meta data\n"
)


def _row(chip, x, run, zone, kind, cycles):
    return f"{chip},{x},2,BRISC,1,{cycles},0,{run},,,{zone},{kind},1,f.cpp,\n"


def test_zones_take_the_slowest_core_per_run_then_median_over_runs(tmp_path):
    rows = []
    # run 1: A-read-wdi 10 us on core 1, 30 us on core 2 -> 30; run 2: 20 and 12 -> 20. Firmware zone left out.
    for run, durations in ((1, (10_000, 30_000)), (2, (20_000, 12_000))):
        for x, cycles in zip((1, 2), durations):
            base = run * 1_000_000 + x * 100_000
            rows += [
                _row(0, x, run, "A-read-wdi", "ZONE_START", base),
                _row(0, x, run, "A-read-wdi", "ZONE_END", base + cycles),
            ]
            rows += [
                _row(0, x, run, "BRISC-FW", "ZONE_START", base),
                _row(0, x, run, "BRISC-FW", "ZONE_END", base + 90_000),
            ]
    # A zone that runs twice inside one program run on one core: two instances, slowest counts.
    rows += [_row(1, 3, 3, "A-recv-sum", "ZONE_START", 5_000_000), _row(1, 3, 3, "A-recv-sum", "ZONE_END", 5_004_000)]
    rows += [_row(1, 3, 3, "A-recv-sum", "ZONE_START", 5_010_000), _row(1, 3, 3, "A-recv-sum", "ZONE_END", 5_016_000)]
    rows.append(_row(0, 1, 1, "ignored", "TS_DATA", 1))
    log = tmp_path / "profile_log_device.csv"
    log.write_text(HEADER + "".join(rows))

    frame, mhz = az.read_log(tmp_path)  # the directory form
    assert mhz == 1000
    table = az.summarize(az.zone_durations(frame, mhz)).set_index("zone name")
    assert list(table.index) == ["A-read-wdi", "A-recv-sum"]
    assert table.loc["A-read-wdi"].tolist() == [2, 25.0, 30.0]
    assert table.loc["A-recv-sum"].tolist() == [1, 6.0, 6.0]
    assert "BRISC-FW" in az.summarize(az.zone_durations(frame, mhz), include_whole_program=True)["zone name"].tolist()
    assert az.summarize(az.zone_durations(frame, mhz), match="recv")["zone name"].tolist() == ["A-recv-sum"]
