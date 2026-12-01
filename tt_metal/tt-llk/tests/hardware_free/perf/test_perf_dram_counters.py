# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Hardware-free checks of the DRAM tile counter tables and the DRAM traffic decoder in tt_llk_perf."""

import re

import pytest
from tt_llk_perf import dram_counters, headers


def test_capture_constants_match_the_decoder():
    c = headers.dram_capture_constants()
    assert c["TRAFFIC_LOG"] == dram_counters.TRAFFIC_LOG
    flags = [v for k, v in c.items() if k.startswith("FLAG_")]
    assert len(flags) == len(set(flags)) and all(f & (f - 1) == 0 for f in flags)
    assert c["TRAFFIC_HEADER"].split(",")[:3] == [
        "device_id",
        "program_id",
        "launch_seq",
    ]


def test_captured_counters_are_noc_slave_counters_with_a_read_class():
    slave = {
        e.name
        for e in headers.noc_counter_table("blackhole").entries
        if e.group == "SLAVE"
    }
    captured = headers.dram_captured_counters()
    assert {n for n, _ in captured} <= slave
    assert dram_counters.READ_WORDS and dram_counters.WRITE_WORDS
    assert all(n.startswith("SLV_RD") for n in dram_counters.READ_WORDS)


def _noc_constant(arch, name):
    text = (headers.find_include_dir() / f"noc_counters_{arch}.h").read_text()
    return int(re.search(rf"{name}\s*=\s*(0[xX][0-9a-fA-F]+|\d+)", text).group(1), 0)


@pytest.mark.parametrize("arch", ["blackhole", "wormhole"])
def test_layout_word_size_and_nocs_are_the_noc_family_ones(arch):
    layout = headers.dram_layout(arch)
    assert layout.word_bytes == _noc_constant(arch, "NIU_DATA_WORD_BYTES")
    assert layout.num_nocs == _noc_constant(arch, "NIU_NOCS")


def test_blackhole_tile_registers_are_where_a_worker_reads_its_own():
    layout = headers.dram_layout("blackhole")
    assert layout.niu_base == _noc_constant("blackhole", "NIU_STATUS_BASE")
    assert layout.noc_instance_stride == _noc_constant("blackhole", "NIU_NOC_STRIDE")


def test_quasar_has_no_layout():
    assert headers.dram_layout("quasar").word_bytes == 0


def _rows(*items, device=0, program=7, seq=0, flags=0, elapsed=1_000_000):
    # tile (0, y) belongs to channel y - 1; the NONE marker tile (-1, -1) to channel -1
    return [
        dram_counters.Row(
            device, program, seq, flags, elapsed, tile[1] - 1, tile, noc, counter, w, 0
        )
        for tile, noc, counter, w in items
    ]


def test_per_program_sums_words_to_bytes_over_nocs_and_tiles():
    rows = _rows(
        ((0, 1), 0, "SLV_RD_DATA_WORD_SENT", 100),
        ((0, 1), 1, "SLV_RD_DATA_WORD_SENT", 20),
        ((0, 1), 1, "SLV_NONPOSTED_WR_DATA_WORD_RECEIVED", 8),
        ((0, 1), 1, "SLV_POSTED_WR_DATA_WORD_RECEIVED", 2),
        ((0, 2), 0, "SLV_RD_DATA_WORD_SENT", 30),
    )
    (p,) = dram_counters.per_program(rows, "blackhole")
    assert p.read_bytes == 150 * 64 and p.write_bytes == 10 * 64
    assert p.tiles[(0, 1)].read_words == 120 and p.tiles[(0, 1)].write_words == 10
    assert p.channels[0].read_bytes == 120 * 64 and p.channels[0].write_bytes == 10 * 64
    assert p.channels[1].read_bytes == 30 * 64 and p.channels[1].write_bytes == 0
    assert p.read_gbps == pytest.approx(150 * 64 / 1_000_000)


def test_channel_adds_the_tiles_that_reach_it():
    rows = [
        dram_counters.Row(
            0, 7, 0, 0, 1000, 2, (20, 5), 0, "SLV_RD_DATA_WORD_SENT", 3, 0
        ),
        dram_counters.Row(
            0, 7, 0, 0, 1000, 2, (20, 6), 1, "SLV_RD_DATA_WORD_SENT", 4, 0
        ),
        dram_counters.Row(
            0, 7, 0, 0, 1000, 5, (30, 5), 0, "SLV_RD_DATA_WORD_SENT", 1, 0
        ),
    ]
    (p,) = dram_counters.per_program(rows, "blackhole")
    assert set(p.channels) == {2, 5}
    assert p.channels[2].read_words == 7 and p.channels[5].read_words == 1


def test_wormhole_word_is_32_bytes():
    rows = _rows(((0, 1), 0, "SLV_RD_DATA_WORD_SENT", 10))
    assert dram_counters.per_program(rows, "wormhole")[0].read_bytes == 320


def test_idle_drift_is_subtracted_and_clamped():
    rows = _rows(
        ((0, 1), 0, "SLV_RD_DATA_WORD_SENT", 1000),
        ((0, 2), 0, "SLV_RD_DATA_WORD_SENT", 5),
        elapsed=2_000_000_000,
    )
    idle = {
        (0, (0, 1), 0, "SLV_RD_DATA_WORD_SENT"): dram_counters.Idle(100.0, 200.0),
        (0, (0, 2), 0, "SLV_RD_DATA_WORD_SENT"): dram_counters.Idle(100.0, 0.0),
    }
    (p,) = dram_counters.per_program(rows, "blackhole", idle)
    assert p.tiles[(0, 1)].read_words == 1000 - 100 - 400
    assert p.tiles[(0, 2)].read_words == 0


def test_idle_estimate_rounds_to_the_nearest_word():
    rows = _rows(((0, 1), 0, "SLV_RD_DATA_WORD_SENT", 1000), elapsed=1_000_000_000)
    idle = {
        (0, (0, 1), 0, "SLV_RD_DATA_WORD_SENT"): dram_counters.Idle(0.0, 1.4),
    }
    (p,) = dram_counters.per_program(rows, "blackhole", idle)
    assert p.tiles[(0, 1)].read_words == 999


def test_launches_stay_separate_and_none_row_is_empty_program():
    rows = _rows(((0, 1), 0, "SLV_RD_DATA_WORD_SENT", 4), seq=0, program=1) + _rows(
        ((-1, -1), -1, "NONE", 0), seq=1, program=1
    )
    first, second = dram_counters.per_program(rows, "blackhole")
    assert first.read_bytes == 256
    assert second.read_bytes == 0 and second.tiles == {}


def test_flags_decode():
    rows = _rows(
        ((0, 1), 0, "SLV_RD_DATA_WORD_SENT", 1),
        flags=dram_counters.FLAG_OVERLAPPED,
    )
    (p,) = dram_counters.per_program(rows, "blackhole")
    assert p.overlapped and not p.unsettled and not p.words_may_have_wrapped
    rows = _rows(
        ((0, 1), 0, "SLV_RD_DATA_WORD_SENT", 1),
        flags=dram_counters.FLAG_WORDS_MAY_HAVE_WRAPPED,
    )
    (p,) = dram_counters.per_program(rows, "blackhole")
    assert p.words_may_have_wrapped and not p.overlapped


def test_quasar_has_no_word_size():
    with pytest.raises(ValueError):  # allow-pytest.raises: no expect_error in LLK suite
        dram_counters.per_program(
            _rows(((0, 1), 0, "SLV_RD_DATA_WORD_SENT", 1)), "quasar"
        )


def test_csv_round_trip(tmp_path):
    (tmp_path / "dram_traffic.csv").write_text(
        headers.dram_capture_constants()["TRAFFIC_HEADER"] + "\n"
        "0,9,0,0,5000,3,17,12,0,SLV_RD_DATA_WORD_SENT,64,42\n"
        "0,9,0,0,5000,-1,-1,-1,-1,NONE,0,0\n"
    )
    (tmp_path / "dram_idle.csv").write_text(
        "device_id,dram_x,dram_y,noc,counter,words_per_snapshot_pair,words_per_second\n"
        "0,17,12,0,SLV_RD_DATA_WORD_SENT,4,0\n"
    )
    rows = dram_counters.read_traffic(tmp_path / "dram_traffic.csv")
    idle = dram_counters.read_idle(tmp_path / "dram_idle.csv")
    (p,) = dram_counters.per_program(rows, "blackhole", idle)
    assert p.read_bytes == 60 * 64
    assert dram_counters.main([str(tmp_path)]) == 0


CONTROLLER_HEADER = "device_id,program_id,launch_seq,flags,elapsed_ns,channel,dram_x,dram_y,counter,value\n"


def test_controller_commands_add_over_channels(tmp_path):
    (tmp_path / "dram_controller.csv").write_text(
        CONTROLLER_HEADER + "0,9,0,0,5000,0,17,12,RD_CMD,553\n"
        "0,9,0,0,5000,0,17,12,RD_AP_CMD,613\n"
        "0,9,0,0,5000,0,17,12,WR_CMD,708\n"
        "0,9,0,0,5000,0,17,12,ACT_CMD,783\n"
        "0,9,0,4,5000,3,26,2,WR_AP_CMD,170\n"
        "0,9,0,4,5000,3,26,2,ACT_CMD,10\n"
        "0,9,1,0,700,0,17,12,RD_AP_CMD,8\n"
    )
    first, second = dram_counters.per_program_controller(
        dram_counters.read_controller(tmp_path / "dram_controller.csv")
    )
    assert (first.read_commands, first.write_commands, first.activates) == (
        1166,
        878,
        793,
    )
    assert first.channels[3] == {"WR_AP_CMD": 170, "ACT_CMD": 10}
    assert first.wrapped and not second.wrapped
    assert not first.preempted and not second.preempted
    assert first.command_bytes == (1166 + 878) * first.bytes_per_command
    assert first.row_hit_rate == pytest.approx(1 - 793 / 2044)
    assert second.read_commands == 8 and second.row_hit_rate == 1.0


def test_controller_log_is_printed_when_present(tmp_path, capsys):
    (tmp_path / "dram_traffic.csv").write_text(
        headers.dram_capture_constants()["TRAFFIC_HEADER"] + "\n"
        "0,9,0,0,5000,-1,-1,-1,-1,NONE,0,0\n"
    )
    (tmp_path / "dram_controller.csv").write_text(
        CONTROLLER_HEADER + "0,9,0,0,5000,0,17,12,RD_CMD,5\n"
    )
    assert dram_counters.main([str(tmp_path), "--no-idle"]) == 0
    assert "rd_cmds" in capsys.readouterr().out


def test_a_preempted_controller_window_is_flagged(tmp_path):
    (tmp_path / "dram_controller.csv").write_text(
        CONTROLLER_HEADER + "0,9,0,64,5000,0,17,12,RD_CMD,5\n"
    )
    (p,) = dram_counters.per_program_controller(
        dram_counters.read_controller(tmp_path / "dram_controller.csv")
    )
    assert p.preempted and not p.wrapped
