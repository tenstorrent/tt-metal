# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Hardware-free checks of the NoC interface counter tables, decoder and metrics in tt_llk_perf."""

import pandas as pd
import pytest
from helpers.perf.marker_rows import marker_row, tracy_analysis, write_device_log
from tt_llk_perf import headers, noc_counters, noc_metrics

ARCHES = ("blackhole", "wormhole", "quasar")
GROUP_COUNTS = {"MASTER": 6, "SLAVE": 6, "ATOMIC": 4}


@pytest.fixture(scope="module")
def counter_names():
    return headers.noc_counter_names()


def test_enum_names_are_unique_and_start_with_undef(counter_names):
    assert counter_names[0] == "UNDEF"
    assert len(set(counter_names)) == len(counter_names)


@pytest.mark.parametrize("arch", ARCHES)
def test_table_shape(arch, counter_names):
    table = headers.noc_counter_table(arch)
    assert table.word_bytes > 0 and table.num_nocs > 0
    names = [e.name for e in table.entries]
    assert set(names) <= set(counter_names) and len(set(names)) == len(names)
    assert len({e.reg for e in table.entries}) == len(table.entries)
    for group, count in GROUP_COUNTS.items():
        assert sum(e.group == group for e in table.entries) == count


@pytest.mark.parametrize("arch", ARCHES)
def test_every_group_has_an_even_counter_count(arch):
    num_nocs = headers.noc_counter_table(arch).num_nocs
    for mask in range(1, 8):
        per_noc = len(headers.noc_selected_counters(arch, mask))
        assert per_noc * num_nocs % 2 == 0
        assert per_noc * num_nocs // 2 <= noc_counters.MAX_PAIRS


def test_tables_are_parsed_once():
    assert headers.noc_counter_table("blackhole") is headers.noc_counter_table(
        "blackhole"
    )


def test_selected_counters_follow_the_group_mask():
    assert [e.name for e in headers.noc_selected_counters("blackhole", 1)] == [
        "MST_RD_REQ_SENT",
        "MST_RD_DATA_WORD_RECEIVED",
        "MST_NONPOSTED_WR_REQ_SENT",
        "MST_NONPOSTED_WR_DATA_WORD_SENT",
        "MST_POSTED_WR_REQ_SENT",
        "MST_POSTED_WR_DATA_WORD_SENT",
    ]
    assert len(headers.noc_selected_counters("blackhole", 7)) == 16
    assert headers.noc_selected_counters("blackhole", 0) == []


def test_marker_ids_do_not_overlap_other_profiler_ids():
    ids = set(noc_counters.MARKER_IDS)
    assert (
        min(ids) == noc_counters.HEADER_MARKER_ID
        and len(ids) == noc_counters.MAX_PAIRS + 1
    )
    assert not ids & {9090, 9091, 9092, 9093, 9094, 9095, 9096}


def test_capture_core():
    assert noc_counters.capture_core("blackhole", "BRISC")
    assert noc_counters.capture_core("wormhole", "BRISC")
    assert noc_counters.capture_core("quasar", "QUASAR_DM0")
    assert not noc_counters.capture_core("blackhole", "NCRISC")
    assert not noc_counters.capture_core("blackhole", "ERISC")
    assert not noc_counters.capture_core("quasar", "QUASAR_DM1")


def _pairs(flat):
    return {k: (flat[2 * k + 1] << 32) | flat[2 * k] for k in range(len(flat) // 2)}


def _eltwise_binary_launch():
    """The silicon capture of metal_example_eltwise_binary (64 tiles of 2 KiB per buffer) on Blackhole, group mask 3."""
    names = [e.name for e in headers.noc_selected_counters("blackhole", 3)]
    noc0 = dict.fromkeys(names, 0)
    noc1 = dict.fromkeys(names, 0)
    noc0["MST_RD_REQ_SENT"] = 128
    noc0["MST_RD_DATA_WORD_RECEIVED"] = 4096
    noc1["MST_NONPOSTED_WR_REQ_SENT"] = 64
    noc1["MST_NONPOSTED_WR_DATA_WORD_SENT"] = 2048
    return [noc0[n] for n in names] + [noc1[n] for n in names]


def test_decode_launch_matches_the_silicon_capture():
    flat = _eltwise_binary_launch()
    launch = noc_counters.unpack_launch((2 << 32) | 3, _pairs(flat))
    decoded = noc_counters.decode_noc_launch("blackhole", launch)
    m0, m1 = decoded["metrics"][0], decoded["metrics"][1]
    assert m0["noc_issued_read_bytes"] == 2 * 128 * 1024
    assert m0["noc_bytes_in"] == 2 * 128 * 1024 and m0["noc_bytes_out"] == 0
    assert m0["noc_issued_read_reqs"] == 128
    assert m0["noc_bytes_per_issued_read_req_ratio"] == 2048.0
    assert m1["noc_issued_write_bytes"] == 128 * 1024
    assert m1["noc_bytes_out"] == 128 * 1024
    assert m1["noc_bytes_per_issued_write_req_ratio"] == 2048.0
    assert decoded["counts"][1]["MST_NONPOSTED_WR_REQ_SENT"] == 64


def test_pairs_unpack_low_counter_first():
    launch = noc_counters.unpack_launch((1 << 32) | 1, {0: (7 << 32) | 5, 1: 9})
    assert launch.counters == [5, 7, 9, 0]


def test_missing_pair_and_wrong_length_raise():
    with pytest.raises(ValueError):  # allow-pytest.raises: no expect_error in LLK suite
        noc_counters.unpack_launch((1 << 32) | 1, {1: 5})
    short = noc_counters.unpack_launch(
        (2 << 32) | 3, _pairs(_eltwise_binary_launch()[:-2])
    )
    with pytest.raises(ValueError):  # allow-pytest.raises: no expect_error in LLK suite
        noc_counters.decode_launch("blackhole", short)
    one_noc = noc_counters.unpack_launch(
        (1 << 32) | 3, _pairs(_eltwise_binary_launch())
    )
    with pytest.raises(ValueError):  # allow-pytest.raises: no expect_error in LLK suite
        noc_counters.decode_launch("blackhole", one_noc)


def test_metrics_of_a_group_that_was_off_read_none():
    m = noc_metrics.compute_noc_metrics({"MST_RD_DATA_WORD_RECEIVED": 10}, 64)
    assert m["noc_issued_read_bytes"] == 640
    assert m["noc_issued_write_bytes"] is None
    assert m["noc_bytes_in"] is None
    assert m["noc_bytes_per_issued_read_req_ratio"] is None


def test_metrics_split_posted_and_nonposted_and_both_sides():
    counts = {
        "MST_NONPOSTED_WR_DATA_WORD_SENT": 3,
        "MST_POSTED_WR_DATA_WORD_SENT": 5,
        "MST_RD_DATA_WORD_RECEIVED": 7,
        "SLV_RD_DATA_WORD_SENT": 11,
        "SLV_NONPOSTED_WR_DATA_WORD_RECEIVED": 13,
        "SLV_POSTED_WR_DATA_WORD_RECEIVED": 17,
    }
    m = noc_metrics.compute_noc_metrics(counts, 32)
    assert m["noc_bytes_in"] == (7 + 13 + 17) * 32
    assert m["noc_bytes_out"] == (3 + 5 + 11) * 32


def test_metric_labels():
    assert noc_metrics.noc_metric_label("noc_bytes_in") == "NoC Bytes In"
    assert noc_metrics.noc_is_ratio_key("noc_bytes_per_issued_read_req_ratio")
    assert not noc_metrics.noc_is_ratio_key("noc_bytes_in")


def _launch_rows(run, risc, time, flat, mask=3, nocs=2, core=(1, 2), device=0):
    rows = [marker_row(run, risc, 9100, time, (nocs << 32) | mask, core, device)]
    rows += [
        marker_row(run, risc, 9101 + k, time, v, core, device)
        for k, v in _pairs(flat).items()
    ]
    return rows


def test_tracy_decoder_makes_one_row_per_launch_and_noc():
    analysis = tracy_analysis()
    rows = _launch_rows(7, "BRISC", 1000, _eltwise_binary_launch())
    rows += _launch_rows(8, "BRISC", 2000, [0] * 24)
    rows.append(marker_row(7, "NCRISC", 38106, 5, 0))
    df = analysis.decode_noc_counter_markers(rows, "blackhole")
    assert len(df) == 4
    first = df[(df["run_host_id"] == 7) & (df["noc"] == 0)].iloc[0]
    assert first["MST_RD_DATA_WORD_RECEIVED"] == 4096
    assert first["noc_issued_read_bytes"] == 2 * 128 * 1024
    assert first["word_bytes"] == 64
    second = df[(df["run_host_id"] == 7) & (df["noc"] == 1)].iloc[0]
    assert second["noc_issued_write_bytes"] == 128 * 1024


def test_tracy_decoder_keeps_the_rounds_of_one_launch_apart():
    analysis = tracy_analysis()
    rows = _launch_rows(7, "BRISC", 1000, _eltwise_binary_launch())
    rows += _launch_rows(7, "BRISC", 5000, [0] * 24)
    df = analysis.decode_noc_counter_markers(rows, "blackhole")
    noc0 = df[df["noc"] == 0].sort_values("record time")
    assert list(noc0["record time"]) == [1000, 5000]
    assert list(noc0["MST_RD_DATA_WORD_RECEIVED"]) == [4096, 0]


def test_tracy_decoder_keeps_chips_apart():
    analysis = tracy_analysis()
    rows = _launch_rows(7, "BRISC", 1000, _eltwise_binary_launch(), device=0)
    rows += _launch_rows(7, "BRISC", 1000, [0] * 24, device=1)
    df = analysis.decode_noc_counter_markers(rows, "blackhole")
    assert sorted(set(df["device_id"])) == [0, 1] and len(df) == 4
    chip1 = df[(df["device_id"] == 1) & (df["noc"] == 0)].iloc[0]
    assert chip1["MST_RD_DATA_WORD_RECEIVED"] == 0


def test_tracy_decoder_skips_other_cores_and_broken_launches():
    analysis = tracy_analysis()
    other_core = _launch_rows(1, "NCRISC", 10, _eltwise_binary_launch())
    assert analysis.decode_noc_counter_markers(other_core, "blackhole") is None
    broken = _launch_rows(1, "BRISC", 10, _eltwise_binary_launch())[:-1]
    assert analysis.decode_noc_counter_markers(broken, "blackhole") is None


def test_tracy_decoder_quasar_has_one_noc():
    analysis = tracy_analysis()
    names = [e.name for e in headers.noc_selected_counters("quasar", 1)]
    flat = [0] * len(names)
    flat[names.index("MST_RD_DATA_WORD_RECEIVED")] = 4
    df = analysis.decode_noc_counter_markers(
        _launch_rows(1, "QUASAR_DM0", 10, flat, mask=1, nocs=1), "quasar"
    )
    assert len(df) == 1 and df["noc_issued_read_bytes"][0] == 4 * 256


def _log_line(row):
    return (
        f"{row['device_id']},{row['core_x']},{row['core_y']},{row['risc_type']},{row['marker_id']},"
        f"{row['record_time']},{row['data']},{row['run_host_id']},,,,TS_DATA,0,,"
    )


def test_ops_report_has_one_row_per_launch_core_and_noc(tmp_path):
    analysis = tracy_analysis()
    log = tmp_path / "profile_log_device.csv"
    rows = _launch_rows(7, "BRISC", 1000, _eltwise_binary_launch())
    write_device_log(
        log,
        "blackhole",
        ["0,1,2,BRISC,1,900,0,7,,,BRISC-FW,ZONE_START,0,,"]
        + [_log_line(r) for r in rows],
    )
    assert (
        analysis.write_noc_counters_report(log, tmp_path)
        == tmp_path / analysis.NOC_COUNTERS_REPORT_NAME
    )
    df = pd.read_csv(tmp_path / "noc_counters_report.csv")
    assert (
        list(df["noc"]) == [0, 1]
        and set(df["run host id"]) == {7}
        and set(df["RISC"]) == {"BRISC"}
    )
    assert (df["core x"][0], df["core y"][0], df["device"][0]) == (1, 2, 0)
    assert (
        df["MST_RD_DATA_WORD_RECEIVED"][0] == 4096
        and df["noc_issued_write_bytes"][1] == 128 * 1024
    )


def test_ops_report_is_not_written_without_noc_markers(tmp_path):
    analysis = tracy_analysis()
    log = tmp_path / "profile_log_device.csv"
    write_device_log(
        log, "blackhole", ["0,1,2,BRISC,1,1000,0,7,,,BRISC-FW,ZONE_START,0,,"]
    )
    assert analysis.write_noc_counters_report(log, tmp_path) is None
    assert (
        analysis.write_noc_counters_report(tmp_path / "missing.csv", tmp_path) is None
    )
    assert not (tmp_path / "noc_counters_report.csv").exists()
