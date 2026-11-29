# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The decode block boundary (Task 113, tt/fused/boundary.py) on the host: its torch reference against HF, the
reduction choices it makes, the compact row form its fabric packets carry and the fused program's layout."""

import pandas as pd
import pytest
import torch
from transformers.models.qwen4_exp import configuration_qwen4_exp, modeling_qwen4_exp

import ttnn
from models.demos.qwen38_flash_next.perf import analyze_profile_boundary as ap
from models.demos.qwen38_flash_next.perf.analyze_profile_moe import FW, KERNEL, profiled_ops
from models.demos.qwen38_flash_next.tests import boundary_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import pcc
from models.demos.qwen38_flash_next.tt.fused import boundary as bd
from models.demos.qwen38_flash_next.tt.fused import hc_read

# Flash-Next (config.json): 4 streams of 2560, rank 320, eps 1e-6; a mesh row holds 4 users (one per chip, TP4).
HIDDEN, STREAMS, LOWRANK, EPS = 2560, 4, 320, 1e-6
USERS = TP = 4
STREAM_SCALES = (0.5, 1.0, 2.0, 4.0)  # different stream magnitudes: a norm over the wrong group cannot pass
HIDDEN_TILES = HIDDEN // ttnn.TILE_SIZE
DI_TILES = (LOWRANK + ttnn.TILE_SIZE) // ttnn.TILE_SIZE  # W_down plus one inject tile
BLACKHOLE_GRID = ttnn.CoreCoord(12, 10)  # the Galaxy's compute_with_storage_grid_size (research/HW.md)
DEFAULT_FABRIC_PAYLOAD_BYTES = 4352  # FabricEriscDatamoverBuilder::default_packet_payload_size_bytes


def _hc(seed, combine=True):
    cfg = configuration_qwen4_exp.Qwen4ExpTextConfig(
        hidden_size=HIDDEN, hc_count=STREAMS, hc_lowrank=LOWRANK, rms_norm_eps=EPS
    )
    torch.manual_seed(seed)
    m = modeling_qwen4_exp.Qwen4ExpTextGatedResidual(cfg, use_combine=combine)
    with torch.no_grad():
        m.hc_norm.weight.normal_(0, 0.1)  # the zero-centred (1 + w) weight starts at 0: perturb it
        for p in m.parameters():
            p.copy_(ref.bf16(p))
    return m.eval()


def _inputs(seed, partial_dtype=torch.bfloat16):
    g = torch.Generator().manual_seed(seed)
    scales = torch.tensor(STREAM_SCALES).repeat_interleave(HIDDEN)
    h = ref.bf16(torch.randn(USERS, STREAMS * HIDDEN, generator=g) * scales)
    partials = torch.randn(TP, USERS, HIDDEN, generator=g).to(partial_dtype).float()
    return h, partials


@torch.no_grad()
@pytest.mark.parametrize("read_combine", [True, False], ids=["next_block", "final_mixer"])
@pytest.mark.parametrize("accumulate", ["fp32", "bf16"])
def test_reference_is_hf_at_the_device_rounding_points(read_combine, accumulate):
    """The boundary's math (the write of one hyper-connection, then the read of the next one, in the device form of
    tt/hyper_connection.py) matches the HF modules run back to back, with either accumulation of the partials."""
    write_m, read_m = _hc(seed=1), _hc(seed=2, combine=read_combine)
    h, partials = _inputs(seed=3)
    _, gains, _ = ref.hc_read(h, *ref.device_weights(write_m)[:3], STREAMS, EPS, LOWRANK)
    y = ref.reduce_partials(partials, accumulate)
    h_hf, x_hf, g_hf = ref.hf_boundary(write_m, read_m, h, y)

    h_new, x, g = ref.boundary(partials, h, gains, ref.device_weights(read_m), STREAMS, EPS, accumulate)
    assert pcc(h_new, h_hf) > 0.99999
    assert pcc(x, x_hf) > 0.999
    if read_combine:
        torch.testing.assert_close(g, g_hf, atol=2**-7, rtol=0)  # 2 bf16 ulps of a sigmoid near 0.5
    else:
        assert g is None and g_hf is None


def test_gather_is_a_sum_of_row_placed_partials():
    """The attention boundary is a gather (each chip holds its own user's output); placed in its row of zeros, it is a
    reduction like the GDN / MoE ones, exactly, so one fused program serves both kinds."""
    per_chip = torch.randn(TP, HIDDEN).to(torch.bfloat16).float()
    for accumulate in ("fp32", "bf16"):
        torch.testing.assert_close(ref.reduce_partials(ref.row_placed(per_chip), accumulate), per_chip, rtol=0, atol=0)


def test_fp32_accumulation_rounds_once():
    """The fused boundary sums the bf16 MoE partials in an fp32 dest and rounds once: the exact sum rounded (4 bf16
    values add exactly in fp32 here), where a bf16 reduction rounds every running sum."""
    _, partials = _inputs(seed=4)
    exact = ref.bf16(partials.double().sum(0).float())
    fused = ref.reduce_partials(partials, "fp32")
    chain = ref.reduce_partials(partials, "bf16")
    torch.testing.assert_close(fused, exact, rtol=0, atol=0)
    truth = partials.double().sum(0)
    assert (fused - truth).abs().mean() < (chain - truth).abs().mean()


def _tile_bytes(tile):
    """[32, 32] -> its TILE-layout memory order: 4 row-major 16x16 faces (rows 0-15 / 16-31 x cols 0-15 / 16-31)."""
    f = bd.FACE
    return torch.cat([tile[r : r + f, c : c + f].reshape(-1) for r in (0, f) for c in (0, f)])


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("rows", [1, 4, 16, 17, 32])
def test_row_segments_carry_exactly_the_rows(rows, dtype):
    """A sender copies row_segments(compact_rows) of each partial tile back to back; written back at the same offsets
    into a zero tile, they restore the tile's first rows (at least `rows`) and nothing else. Every run is whole DRAM read
    alignments and starts L1-aligned, so the kernels can move them with plain NoC reads."""
    elem = bd.ELEMENT_BYTES[dtype]
    kept = bd.compact_rows(rows, dtype)
    assert rows <= kept <= ttnn.TILE_SIZE
    tile = torch.arange(1, 1025, dtype=torch.float64).view(32, 32)
    flat = _tile_bytes(tile)
    restored = torch.zeros_like(flat)
    compact = []
    for offset, n in bd.row_segments(kept, dtype):
        assert offset % bd.L1_ALIGNMENT_BYTES == 0 and n % bd.DRAM_READ_ALIGNMENT_BYTES == 0
        start, count = offset // elem, n // elem
        compact.append(flat[start : start + count])
        restored[start : start + count] = flat[start : start + count]
    assert sum(t.numel() for t in compact) == kept * ttnn.TILE_SIZE
    expected = tile.clone()
    expected[kept:] = 0
    torch.testing.assert_close(restored, _tile_bytes(expected), rtol=0, atol=0)


def test_compact_rows_takes_one_tile_row(expect_error):
    with expect_error(ValueError, "one tile row"):
        bd.compact_rows(33, ttnn.bfloat16)
    assert bd.compact_rows(3, ttnn.bfloat16) == 4 and bd.compact_rows(3, ttnn.float32) == 3


@pytest.mark.parametrize(
    "dtype, slot_bytes", [(ttnn.bfloat16, 4 * 2 * 4 * 32), (ttnn.float32, 4 * 4 * 4 * 32)], ids=["moe_bf16", "gdn_fp32"]
)
def test_plan_for_flash_next_decode(dtype, slot_bytes):
    """The fused boundary of a Flash-Next decode step: hc_read_a's 80 workers (4 tiles each), the 20 stream-0 workers
    receive one column group each, one fabric packet per group and chip (4 users x 32 columns x 4 tiles), well inside the
    default payload, and the workers' CBs fit L1."""
    p = bd.plan(STREAMS, HIDDEN_TILES, USERS, TP, dtype, DI_TILES, BLACKHOLE_GRID, DEFAULT_FABRIC_PAYLOAD_BYTES)
    workers, _, cps = hc_read.layout(STREAMS, HIDDEN_TILES, DI_TILES, BLACKHOLE_GRID)
    assert p.workers == tuple(workers) and len(p.workers) == 80 and p.cps == cps == 20
    assert p.receivers == tuple(workers[:20])
    assert p.compact_rows == USERS and p.slot_bytes == slot_bytes and p.packets_per_chip == 20
    assert p.payload_bytes == 20 * slot_bytes  # 20 KB (bf16) / 40 KB (fp32), vs 160 / 320 KB as full tiles
    assert p.worker_cb_bytes < bd.WORKER_L1_BYTES // 2


def test_plan_refuses_what_does_not_fit(expect_error):
    with expect_error(ValueError, "fabric packet"):
        bd.plan(STREAMS, HIDDEN_TILES, 32, TP, ttnn.float32, DI_TILES, BLACKHOLE_GRID, DEFAULT_FABRIC_PAYLOAD_BYTES)
    with expect_error(ValueError, "grid"):
        bd.plan(STREAMS, HIDDEN_TILES, USERS, TP, ttnn.bfloat16, DI_TILES, ttnn.CoreCoord(8, 10), 4352)
    with expect_error(ValueError, "bf16 or fp32"):
        bd.plan(STREAMS, HIDDEN_TILES, USERS, TP, ttnn.bfloat8_b, DI_TILES, BLACKHOLE_GRID, 4352)


class _StubHC:
    def __init__(self, combine=True, fused=True):
        self.fused, self.combine = fused, combine
        self.calls = []

    def forward_post(self, h, y, gains):
        self.calls.append(("post", h, y, gains))
        return "h_new"

    def forward_pre(self, h):
        self.calls.append(("pre", h))
        return "x", "gains_next"

    def mix(self, h):
        self.calls.append(("mix", h))
        return "x_final"


def test_staged_boundary_is_the_write_then_the_read():
    """The staged mode is the hyper-connections' own write and read (the same programs as without the boundary); with
    a final mixer it returns no gains."""
    boundary = bd.DecodeBoundary(mesh=None, kind=bd.REDUCE, mode=bd.STAGED)
    write, read = _StubHC(), _StubHC()
    assert boundary(h="h", gains="g", write_hc=write, read_hc=read, y="y") == ("h_new", "x", "gains_next")
    assert write.calls == [("post", "h", "y", "g")] and read.calls == [("pre", "h_new")]
    mixer = _StubHC(combine=False)
    assert boundary("h", "g", _StubHC(), mixer, y="y") == ("h_new", "x_final", None)
    assert boundary.mode == bd.STAGED


def test_boundary_takes_the_block_output_once(expect_error):
    boundary = bd.DecodeBoundary(mesh=None, kind=bd.GATHER)
    with expect_error(ValueError, "exactly one of y"):
        boundary("h", "g", _StubHC(), _StubHC())
    with expect_error(ValueError, "exactly one of y"):
        boundary("h", "g", _StubHC(), _StubHC(), y="y", partial="p")
    with expect_error(ValueError, "boundary kind"):
        bd.DecodeBoundary(mesh=None, kind="scatter")


# ------------------------------------------------------------------------- profile analysis (perf/analyze_profile_boundary)


def _ops_report(calls, chips, ops_per_call):
    """A Tracy ops report as profiled_ops reads it: signposts around `calls` calls of ops_per_call ((code, kernel us)
    per op) on each chip; chip c's kernel times scaled by (1 + c) so the slowest chip is the last."""
    rows = [{"DEVICE ID": 0, "OP CODE": "PROFILE_START", "OP TYPE": "signpost", KERNEL: 0, FW: 0}]
    for _ in range(calls):
        for chip in range(chips):
            for code, us in ops_per_call:
                rows.append(
                    {
                        "DEVICE ID": chip,
                        "OP CODE": code,
                        "OP TYPE": "tt_dnn_device",
                        KERNEL: us * 1e3 * (1 + chip),
                        FW: 0,
                    }
                )
    rows.append({"DEVICE ID": 0, "OP CODE": "PROFILE_END", "OP TYPE": "signpost", KERNEL: 0, FW: 0})
    return pd.DataFrame(rows)


STAGED_OPS = (
    "ReduceScatterDeviceOperation",
    "AllGatherDeviceOperation",
    "TypecastDeviceOperation",
    ap.GENERIC_OP,
    ap.GENERIC_OP,
    ap.GENERIC_OP,
)


def test_profile_parts_are_told_apart_by_position(expect_error):
    """The generic_op programs carry one name: the analyzer names them by their order in the boundary's mode, and sums
    the TP reduce's ops; the slowest chip's time per part."""
    staged = list(zip(STAGED_OPS, (30, 10, 2, 8, 60, 40)))
    times = ap.boundary_times(profiled_ops(_ops_report(3, 2, staged)), 3, "staged")
    assert times.parts == {"tp_reduce": 80.0, "typecast": 4.0, "hc_write": 16.0, "hc_read_a": 120.0, "hc_read_b": 80.0}
    with expect_error(SystemExit, "fused_write boundary"):
        ap.boundary_times(profiled_ops(_ops_report(3, 2, staged)), 3, "fused_write")
    with expect_error(SystemExit, "runs .* as well"):
        ap.boundary_times(profiled_ops(_ops_report(3, 2, staged[:4])), 3, "staged")


def test_the_merged_read_is_one_program_per_boundary(expect_error):
    """With the merged read (fused_write_v2) the write and the read are one generic_op: the TP reduce, then it."""
    fused_v2 = list(zip(("ReduceScatterDeviceOperation", "AllGatherDeviceOperation", ap.GENERIC_OP), (30, 10, 70)))
    times = ap.boundary_times(profiled_ops(_ops_report(3, 2, fused_v2)), 3, "fused_write_v2")
    assert times.parts == {"tp_reduce": 80.0, "hc_read_v2+write": 140.0}
    with expect_error(SystemExit, "fused_write_v2 boundary"):
        ap.boundary_times(profiled_ops(_ops_report(3, 2, fused_v2 + [(ap.GENERIC_OP, 5)])), 3, "fused_write_v2")


def _chip_report(per_chip_us, call_scale):
    """A Tracy ops report of len(call_scale) staged calls: chip c runs STAGED_OPS in per_chip_us[c] us, scaled by
    call_scale[k] in call k (so the median call is told apart from the others)."""
    rows = [{"DEVICE ID": 0, "OP CODE": "PROFILE_START", "OP TYPE": "signpost", KERNEL: 0, FW: 0}]
    for scale in call_scale:
        for chip, times in enumerate(per_chip_us):
            rows += [
                {"DEVICE ID": chip, "OP CODE": code, "OP TYPE": "tt_dnn_device", KERNEL: us * scale * 1e3, FW: 0}
                for code, us in zip(STAGED_OPS, times)
            ]
    rows.append({"DEVICE ID": 0, "OP CODE": "PROFILE_END", "OP TYPE": "signpost", KERNEL: 0, FW: 0})
    return pd.DataFrame(rows)


def test_profile_total_is_the_slowest_chip_of_each_call():
    """The boundary's time is each chip's total per call, the slowest chip per call, median over the calls, not the sum
    of the parts' slowest chips: here chip 0 is the slower in the read, chip 1 in the TP reduce, so the parts' maxima
    add up to more than any chip took. Without the TP reduce: the same per-chip rule on the other ops."""
    chip0 = (10, 10, 2, 8, 60, 40)  # 130 us, 110 without the TP reduce
    chip1 = (30, 10, 2, 8, 50, 40)  # 140 us, 100 without the TP reduce
    times = ap.boundary_times(profiled_ops(_chip_report((chip0, chip1), (1.0, 3.0, 2.0))), 3, "staged")
    assert times.total == 2.0 * 140  # median call (scale 2), its slowest chip (chip 1)
    assert times.write_read == 2.0 * 110  # chip 0 is the slower one without the TP reduce
    assert times.parts == {"tp_reduce": 80.0, "typecast": 4.0, "hc_write": 16.0, "hc_read_a": 120.0, "hc_read_b": 80.0}
    assert sum(times.parts.values()) == 2.0 * 150 > times.total  # the old per-part sum overstated it
