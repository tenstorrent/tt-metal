# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU tests of the case runner's host side (no device):
python -m pytest --noconftest models/demos/deepseek_v3_d_p/tests/staging_tuning/test_runner.py"""

import json

import numpy as np

from models.demos.deepseek_v3_d_p.tests.staging_tuning import cases as C
from models.demos.deepseek_v3_d_p.tests.staging_tuning import replica as R
from models.demos.deepseek_v3_d_p.tests.staging_tuning import runner as X
from models.demos.deepseek_v3_d_p.tests.staging_tuning.expect import expect_error  # noqa: F401

# The device profiler's log header (profiler.cpp writeCSVHeader).
HEADER = (
    "ARCH: blackhole, CHIP_FREQ[MHz]: 1350, Max Compute Cores: 120\n"
    "PCIe slot, core_x, core_y, RISC processor type, timer_id, time[cycles since reset], data, run host ID, "
    "trace id, trace id counter, zone name, type, source line, source file, meta data\n"
)


def marker(core_xy, risc, name, data, t=100):
    x, y = core_xy
    return f"0,{x},{y},{risc},1,{t},{data},7,,,{name},TS_DATA,10,reader.cpp,\n"


def call_rows(per_core, core0):
    """Markers of one stats call: per_core {core: ((reader picks, hits), (writer picks, hits))}."""
    rows = []
    for core, halves in per_core.items():
        xy = (core + 1, 2)
        for risc, (picks, hits) in zip(("NCRISC", "BRISC"), halves):
            rows += [
                marker(xy, risc, "STAGE_CORE", core),
                marker(xy, risc, "STAGE_PICKS", picks),
                marker(xy, risc, "STAGE_HITS", hits),
            ]
            if core == 0 and risc == "NCRISC":
                rows += [marker(xy, risc, name, v) for name, v in core0.items()]
    rows.append("0,1,2,BRISC,5,90,0,7,,,BRISC-KERNEL,ZONE_START,1,k.cpp,\n")  # other markers are ignored
    return rows


def test_profiler_log_reads_only_new_rows(tmp_path):
    path = tmp_path / "profile_log_device.csv"
    path.write_text(HEADER + "".join(call_rows({0: ((1, 1), (1, 1))}, {"STAGE_N": 9})))
    log = X.ProfilerLog(path)
    log.mark()
    with open(path, "a") as f:
        f.write("".join(call_rows({0: ((5, 2), (3, 1)), 1: ((4, 0), (4, 4))}, {"STAGE_N": 3, "STAGE_CAP": 7})))
    stats = X.stage_stats(log.new_rows())
    assert stats.picks == {0: 8, 1: 8} and stats.hits == {0: 3, 1: 4}
    assert stats.n == 3 and stats.core0 == {"STAGE_N": 3, "STAGE_CAP": 7}


def test_profiler_log_from_an_empty_mark(tmp_path):
    path = tmp_path / "profile_log_device.csv"
    log = X.ProfilerLog(path)
    log.mark()  # no log yet: the next read takes everything
    path.write_text(HEADER + "".join(call_rows({0: ((2, 1), (2, 0))}, {})))
    assert X.stage_stats(log.new_rows()).hits == {0: 1}


def test_stage_stats_rejects_two_calls(expect_error):
    from csv import DictReader
    from io import StringIO

    text = HEADER.split("\n", 1)[1] + "".join(call_rows({0: ((1, 0), (1, 0))}, {}) * 2)
    rows = [{k.strip(): v.strip() for k, v in r.items()} for r in DictReader(StringIO(text))]
    with expect_error(AssertionError, "more than one stats call"):
        X.stage_stats(rows)


def test_compare_flags_each_mismatch():
    shape = R.OpShape(H=32, S=2, topk=64, k_chunk=32, num_cores=2, kv_rows=8 << 10)
    plan = R.HostPlan(split_k=False, num_used=2, k_slabs=2, stage_pages=64, block_shift=10, cap=4)
    rep = R.CallReplica(
        plan=plan, mode="auto", staged=[3, 4], picks=np.array([40, 64]), hits=np.array([9, 64]), nblocks=8
    )
    core0 = {"STAGE_N": 2, "STAGE_PAGES": 64, "STAGE_CAP": 4, "STAGE_SHIFT": 10, "STAGE_NBLOCKS": 8}
    dev = X.DeviceStats(picks={0: 40, 1: 64}, hits={0: 9, 1: 64}, core0=dict(core0))
    assert all(X.compare(dev, rep, shape.num_cores).values())
    dev.hits[1] = 63
    dev.core0["STAGE_N"] = 3
    bad = [k for k, ok in X.compare(dev, rep, shape.num_cores).items() if not ok]
    assert bad == ["hits", "n"]


def test_parse_modes(expect_error):
    assert C.parse_modes("off, auto,0,12") == ["off", "auto", "0", "12"]
    assert C.parse_modes(str(R.MAX_STAGED_BLOCKS)) == [str(R.MAX_STAGED_BLOCKS)]
    for bad in ("off,off", "-1", "max", str(R.MAX_STAGED_BLOCKS + 1)):
        with expect_error(AssertionError, "mode|repeated"):
            C.parse_modes(bad)


def test_load_cases_forms(tmp_path, expect_error):
    case = {"name": "a", "model": "k31", "dump": "/x/p/topk/layer_19_S1.safetensors", "chip": 3}
    for form in ({"cases": [case]}, [case], case):
        path = tmp_path / "c.json"
        path.write_text(json.dumps(form))
        assert C.load_cases(path) == [case]
    path.write_text(json.dumps(dict(case, model="k3")))
    with expect_error(AssertionError, "unknown model"):
        C.load_cases(path)


def test_chip_indices_and_shape(tmp_path, expect_error):
    from safetensors.numpy import save_file

    prompt = tmp_path / "prompt"
    (prompt / "topk").mkdir(parents=True)
    (prompt / "manifest.json").write_text(json.dumps({"max_seq_len": 1_064_960}))
    topk = np.arange(5120 * 2048, dtype=np.uint32).reshape(5120, 2048)
    dump = prompt / "topk/layer_19_S66560.safetensors"
    save_file({"topk": topk}, str(dump))
    rows = C.chip_indices(dump, 2)
    assert rows.shape == (160, 2048) and rows[0, 0] == 320 * 2048
    shape = C.op_shape({"name": "a", "model": "glm53", "dump": str(dump), "chip": 2})
    assert (shape.H, shape.num_cores, shape.kv_rows, shape.k_chunk) == (64, 80, 1_064_960, 256)
    with expect_error(AssertionError, "no chip"):
        C.chip_indices(dump, 32)
