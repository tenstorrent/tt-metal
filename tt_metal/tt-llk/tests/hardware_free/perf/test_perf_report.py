# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Hardware-free test of PerfConfig report generation (#51244).

Runs the real report code with no chip and checks the produced columns against
helpers.perf.wide_schema.OUTPUT_SCHEMA. Two levels:
  - build_report_frame directly, with synthetic per-run-type stat frames;
  - the full PerfConfig.run(), with the device/build seams stubbed and
    Profiler.get_data returning synthetic events (so the real stat aggregation
    runs too).

Unlike the static gate, the columns come from the real code path, so this catches
the optional-None and dynamic-param cases static reading can't. Needs the LLK env
(pandas, ttexalens importable) but no hardware.
"""

import os
from pathlib import Path
from types import SimpleNamespace

import helpers.chip_architecture as chip
import pandas as pd
import pytest
from helpers.chip_architecture import ChipArchitecture
from helpers.counters import LLK_COUNTERS_HEADER, _parse_perf_cfg
from helpers.llk_params import (
    ApproximationMode,
    DestAccumulation,
    PerfRunType,
    StochasticRounding,
)
from helpers.perf.blaze import compile_only
from helpers.perf.core import (
    PerfConfig,
    PerfReport,
    _assert_matches_catalog,
    _ci_provenance,
    _prune_runs,
    _refresh_latest,
    _reject_duplicate_keys,
    assert_zones_dont_overlap,
    combine_perf_reports,
    postprocess_tile_loop,
)
from helpers.perf.schema import (
    MARKER,
    MEAN,
    STD,
    PerfSchemaError,
    assert_unique_columns,
    stat_column,
)
from helpers.perf.test_schemas import (
    PERF_TEST_SCHEMAS,
    PERF_TEST_SCHEMAS_QSR,
)
from helpers.perf.wide_schema import DB_SCHEMA, DROPPED_COLUMNS, OUTPUT_SCHEMA
from helpers.perf.wide_schema_quasar import DB_SCHEMA as QSR_DB_SCHEMA
from helpers.profiler import (
    QUASAR_ACCOUNTING_VERSION,
    Profiler,
    ProfilerData,
    _stats_l1_to_l1,
)
from helpers.test_config import BuildMode, TestConfig
from helpers.test_variant_parameters import (
    APPROX_MODE,
    LOOP_FACTOR,
    STOCHASTIC_ROUNDING,
    TILE_COUNT,
)

_WH_BH_NAMES = {c.name for c in OUTPUT_SCHEMA}


def _schema_names():
    # A Quasar run is validated against its own table, which adds the accounting version.
    if getattr(TestConfig, "CHIP_ARCH", None) == ChipArchitecture.QUASAR:
        return _WH_BH_NAMES | {c.name for c in QSR_DB_SCHEMA if c.origin == "test"}
    return _WH_BH_NAMES


def _fake_formats():
    """A stand-in for a formats_config entry: only the attributes the assembly reads."""
    fmt = SimpleNamespace(
        unpack_A_src="Float16_b",
        unpack_B_src="Float16_b",
        unpack_A_dst="Float16_b",
        unpack_B_dst="Float16_b",
        output_format="Float16_b",
        sfpu_src="Float16_b",
        sfpu_dst="Float16_b",
    )
    return [fmt]


def _timing_result(run_type: PerfRunType) -> pd.DataFrame:
    """What get_stats would emit for one run type: marker + mean/std timing columns."""
    rt = run_type.name
    return pd.DataFrame(
        {
            "marker": ["INIT", "TILE_LOOP"],
            stat_column(rt, MEAN): [10.0, 20.0],
            stat_column(rt, STD): [1.0, 2.0],
        }
    )


def test_perf_config_forwards_variant_include_dirs(tmp_path):
    cfg = PerfConfig(
        test_name="perf_include_dirs",
        formats=None,
        run_types=[PerfRunType.L1_TO_L1],
        include_dirs=[tmp_path],
    )

    assert cfg.include_dirs == [tmp_path.resolve()]


def _build(formats_config):
    results = [
        _timing_result(PerfRunType.L1_TO_L1),
        _timing_result(PerfRunType.MATH_ISOLATE),
    ]
    code_sizes = {PerfRunType.L1_TO_L1: 4096, PerfRunType.MATH_ISOLATE: 2048}
    templates = [LOOP_FACTOR(loop_factor=1), APPROX_MODE(ApproximationMode.No)]
    runtimes = [
        TILE_COUNT(tile_cnt=4),
    ]
    return PerfConfig.build_report_frame(
        results,
        code_sizes,
        formats_config,
        False,  # unpack_to_dest
        DestAccumulation.No,  # dest_acc
        templates,
        runtimes,
    )


def test_only_quasar_reports_carry_the_accounting_version(monkeypatch):
    monkeypatch.setattr(TestConfig, "CHIP_ARCH", ChipArchitecture.QUASAR, raising=False)
    assert set(_build(_fake_formats())["accounting_version"]) == {
        QUASAR_ACCOUNTING_VERSION
    }

    monkeypatch.setattr(
        TestConfig, "CHIP_ARCH", ChipArchitecture.BLACKHOLE, raising=False
    )
    assert "accounting_version" not in _build(_fake_formats()).columns


def test_report_columns_conform_to_output_schema():
    combined = _build(_fake_formats())

    # Every produced column must be a known output-schema column.
    unknown = sorted(set(combined.columns) - _schema_names() - DROPPED_COLUMNS)
    assert not unknown, (
        f"PerfConfig produced columns not in helpers.perf.wide_schema.OUTPUT_SCHEMA: "
        f"{unknown}. Either the report changed (add them to OUTPUT_SCHEMA as "
        f"nullable) or a column is malformed."
    )

    # No duplicate headers, and the expected columns are present.
    assert_unique_columns(combined.columns, context="hw-free report")
    for expected in [
        "marker",
        "tile_cnt",
        "loop_factor",
        "approx_mode",
        "formats.input_A",
        "unpack_to_dest",
        "dest_acc",
        "TEXT_SIZE(L1_TO_L1)",
        stat_column("L1_TO_L1", MEAN),
        stat_column("MATH_ISOLATE", STD),
    ]:
        assert expected in combined.columns, f"missing expected column {expected!r}"


def test_compile_only_template_is_omitted_from_report():
    param = compile_only(STOCHASTIC_ROUNDING(StochasticRounding.No))

    assert "STOCHASTIC_RND" in param.convert_to_cpp()
    assert PerfConfig._dataclass_name_and_values(param) == []


def test_report_without_formats_still_conforms():
    # formats_config=None → no format columns; the rest must still be schema-clean.
    combined = _build(None)
    unknown = sorted(set(combined.columns) - _schema_names() - DROPPED_COLUMNS)
    assert not unknown, f"columns not in OUTPUT_SCHEMA: {unknown}"
    assert not any(c.startswith("formats.") for c in combined.columns)


def test_single_row_per_config():
    # One test configuration -> exactly one sweep row cross-joined onto the markers.
    combined = _build(_fake_formats())
    assert len(combined) == 2  # INIT + TILE_LOOP markers


# End-to-end: run the real PerfConfig.run() with the device/build seams stubbed
# and Profiler.get_data returning synthetic events. The tests above hand-build
# stat frames; these also run the real stat aggregation (Profiler.STATS_FUNCTION,
# i.e. the profiler-events -> mean/std math), still with no chip.

_MARKERS = (("INIT", 0), ("TILE_LOOP", 1))
_THREADS = ("unpack", "math", "pack")


def _parallel_events(zones) -> pd.DataFrame:
    rows = []
    for thread, start, end in zones:
        for event_type, timestamp in (("ZONE_START", start), ("ZONE_END", end)):
            rows.append(
                {
                    "thread": thread,
                    "type": event_type,
                    MARKER: "TILE_LOOP",
                    "timestamp": timestamp,
                    "data": 0,
                    "marker_id": 1,
                    "file": "perf.cpp",
                    "line": 1,
                    "run_index": 0,
                }
            )
    return pd.DataFrame(rows)


def test_l1_to_l1_four_trisc_aggregates_component_and_envelope_durations():
    data = ProfilerData(
        _parallel_events(
            [
                ("unpack", 100, 105),
                ("pack", 155, 160),
                ("sfpu", 110, 150),
            ]
        )
    )

    result = _stats_l1_to_l1(data)
    prefix = PerfRunType.L1_TO_L1.name
    fpu = result.loc[0, stat_column(f"{prefix}[FPU]", MEAN)]
    sfpu = result.loc[0, stat_column(f"{prefix}[SFPU]", MEAN)]
    overall = result.loc[0, stat_column(prefix, MEAN)]

    assert fpu == 60
    assert sfpu == 40
    assert overall == 60


def test_l1_to_l1_three_trisc_keeps_unpack_to_pack_duration():
    # A stub SFPU KERNEL zone must not switch L1_TO_L1 onto the 4-TRISC path.
    data = ProfilerData(
        pd.concat(
            [
                _parallel_events(
                    [
                        ("unpack", 100, 105),
                        ("pack", 155, 160),
                    ]
                ),
                # Envelope-shaped, as on hardware: KERNEL wraps each thread's whole kernel.
                _parallel_events(
                    [
                        ("unpack", 10, 300),
                        ("pack", 10, 300),
                        ("sfpu", 90, 200),
                    ]
                ).assign(**{MARKER: "KERNEL", "marker_id": 99}),
            ],
            ignore_index=True,
        )
    )

    result = _stats_l1_to_l1(data)
    prefix = PerfRunType.L1_TO_L1.name
    tile_loop = result[result[MARKER] == "TILE_LOOP"].iloc[0]
    assert tile_loop[stat_column(prefix, MEAN)] == 60
    assert stat_column(f"{prefix}[FPU]", MEAN) not in result.columns


@pytest.fixture
def quasar(monkeypatch):
    monkeypatch.setattr(chip, "_cached_chip_architecture", ChipArchitecture.QUASAR)


def test_l1_to_l1_three_trisc_window_ends_at_the_last_thread(quasar):
    # Math can close a zone after pack (INIT does on hardware); the zone lasts until it does.
    data = ProfilerData(
        _parallel_events(
            [
                ("unpack", 100, 140),
                ("math", 102, 190),
                ("pack", 104, 160),
            ]
        )
    )

    result = _stats_l1_to_l1(data)
    assert result.loc[0, stat_column(PerfRunType.L1_TO_L1.name, MEAN)] == 90


def test_l1_to_l1_stub_sfpu_zones_stay_out_of_the_window():
    # sfpu_stub.h opens the zone too (4-TRISC path), but its thread does no work.
    data = ProfilerData(
        _parallel_events(
            [
                ("unpack", 100, 105),
                ("math", 101, 165),
                ("pack", 155, 160),
                ("sfpu", 90, 170),
            ]
        ).assign(file=["perf.cpp"] * 6 + ["helpers/include/sfpu_stub.h"] * 2)
    )

    result = _stats_l1_to_l1(data)
    prefix = PerfRunType.L1_TO_L1.name
    assert result.loc[0, stat_column(prefix, MEAN)] == 65
    assert result.loc[0, stat_column(f"{prefix}[SFPU]", MEAN)] == 80


def test_l1_to_l1_four_trisc_window_spans_every_thread():
    data = ProfilerData(
        _parallel_events(
            [
                ("unpack", 100, 105),
                ("math", 95, 150),
                ("pack", 155, 160),
                ("sfpu", 110, 170),
            ]
        )
    )

    result = _stats_l1_to_l1(data)
    prefix = PerfRunType.L1_TO_L1.name
    assert result.loc[0, stat_column(f"{prefix}[FPU]", MEAN)] == 60
    assert result.loc[0, stat_column(prefix, MEAN)] == 75


def test_l1_to_l1_rejects_a_thread_with_unpaired_zones(quasar):
    data = ProfilerData(
        _parallel_events(
            [
                ("unpack", 100, 105),
                ("math", 101, 150),
                ("math", 151, 152),
                ("pack", 155, 160),
            ]
        )
    )

    with pytest.raises(  # allow-pytest.raises: no expect_error fixture in LLK suite
        ValueError, match="as often as unpack"
    ):
        _stats_l1_to_l1(data)


# perf_bcast unpack_A_bcast Int32 128x32, Blackhole P150b, run 0, timestamps minus 1554088408000.
RECORDED_BH_ZONES = [
    ("unpack", "INIT", 217, 518),
    ("unpack", "TILE_LOOP", 727, 15726),
    ("unpack", "KERNEL", 75, 16032),
    ("math", "INIT", 220, 375),
    ("math", "TILE_LOOP", 731, 15734),
    ("math", "KERNEL", 74, 16037),
    ("pack", "INIT", 216, 517),
    ("pack", "TILE_LOOP", 721, 15918),
    ("pack", "KERNEL", 59, 16019),
]


@pytest.mark.parametrize(
    "arch", [ChipArchitecture.BLACKHOLE, ChipArchitecture.WORMHOLE]
)
def test_l1_to_l1_blackhole_and_wormhole_keep_unpack_to_pack(monkeypatch, arch):
    # Pack opens each zone before unpack and math closes KERNEL after pack: the window stays unpack to pack.
    monkeypatch.setattr(chip, "_cached_chip_architecture", arch)
    data = ProfilerData(
        pd.concat(
            [
                _parallel_events([(thread, start, end)]).assign(**{MARKER: marker})
                for thread, marker, start, end in RECORDED_BH_ZONES
            ],
            ignore_index=True,
        )
    )

    result = _stats_l1_to_l1(data).set_index(MARKER)
    column = stat_column(PerfRunType.L1_TO_L1.name, MEAN)
    assert result[column].to_dict() == {
        "INIT": 300,
        "KERNEL": 15944,
        "TILE_LOOP": 15191,
    }


def test_l1_to_l1_four_trisc_rejects_mismatched_zone_counts():
    data = ProfilerData(
        _parallel_events(
            [
                ("unpack", 100, 105),
                ("unpack", 200, 205),
                ("pack", 155, 160),
                ("sfpu", 110, 150),
            ]
        )
    )

    with pytest.raises(  # allow-pytest.raises: no expect_error fixture in LLK suite
        ValueError, match="must be present and paired"
    ):
        _stats_l1_to_l1(data)


def _hw_startup_events(sfpu_has_zone=True):
    """HW_STARTUP then TILE_LOOP on the four threads, as a kernel that times its hw startup records them."""
    startup = [("unpack", 100, 130), ("math", 102, 118), ("pack", 101, 150)]
    if sfpu_has_zone:
        startup.append(("sfpu", 100, 100))
    loop = [("unpack", 200, 205), ("pack", 255, 260), ("sfpu", 210, 250)]
    return pd.concat(
        [
            _parallel_events(startup).assign(**{MARKER: "HW_STARTUP", "marker_id": 3}),
            _parallel_events(loop),
        ],
        ignore_index=True,
    )


def test_l1_to_l1_four_trisc_reports_hw_startup_beside_the_phases():
    result = _stats_l1_to_l1(ProfilerData(_hw_startup_events()))
    prefix = PerfRunType.L1_TO_L1.name

    assert set(result[MARKER]) == {"HW_STARTUP", "TILE_LOOP"}
    startup = result[result[MARKER] == "HW_STARTUP"].iloc[0]
    # unpack's zone start (100) to pack's zone end (150); the sfpu thread's empty zone adds no time.
    assert startup[stat_column(prefix, MEAN)] == 50
    assert startup[stat_column(f"{prefix}[FPU]", MEAN)] == 50
    assert startup[stat_column(f"{prefix}[SFPU]", MEAN)] == 0


def test_l1_to_l1_four_trisc_reports_hw_startup_recorded_on_the_fpu_threads_only():
    # HW_STARTUP is a non-rendezvous marker, like UNINIT: when the SFPU thread records no zone, its column reads empty.
    result = _stats_l1_to_l1(ProfilerData(_hw_startup_events(sfpu_has_zone=False)))
    prefix = PerfRunType.L1_TO_L1.name

    startup = result[result[MARKER] == "HW_STARTUP"].iloc[0]
    assert startup[stat_column(prefix, MEAN)] == 50
    assert startup[stat_column(f"{prefix}[FPU]", MEAN)] == 50
    assert pd.isna(startup[stat_column(f"{prefix}[SFPU]", MEAN)])


def _uninit_events(zones) -> pd.DataFrame:
    return _parallel_events(zones).assign(**{MARKER: "UNINIT", "marker_id": 2})


def test_l1_to_l1_uninit_on_unpack_alone_four_trisc():
    # UNINIT exists only on the threads that have an uninit to measure; here just unpack.
    data = ProfilerData(
        pd.concat(
            [
                _parallel_events(
                    [("unpack", 100, 105), ("pack", 155, 160), ("sfpu", 110, 150)]
                ),
                _uninit_events([("unpack", 170, 200)]),
            ],
            ignore_index=True,
        )
    )

    result = _stats_l1_to_l1(data)
    prefix = PerfRunType.L1_TO_L1.name
    uninit = result[result[MARKER] == "UNINIT"].iloc[0]
    assert uninit[stat_column(prefix, MEAN)] == 30
    assert uninit[stat_column(f"{prefix}[FPU]", MEAN)] == 30
    assert pd.isna(uninit[stat_column(f"{prefix}[SFPU]", MEAN)])
    tile_loop = result[result[MARKER] == "TILE_LOOP"].iloc[0]
    assert tile_loop[stat_column(prefix, MEAN)] == 60


def test_l1_to_l1_uninit_on_pack_alone_four_trisc():
    data = ProfilerData(
        pd.concat(
            [
                _parallel_events(
                    [("unpack", 100, 105), ("pack", 155, 160), ("sfpu", 110, 150)]
                ),
                _uninit_events([("pack", 170, 200)]),
            ],
            ignore_index=True,
        )
    )

    result = _stats_l1_to_l1(data)
    prefix = PerfRunType.L1_TO_L1.name
    uninit = result[result[MARKER] == "UNINIT"].iloc[0]
    assert uninit[stat_column(prefix, MEAN)] == 30
    assert uninit[stat_column(f"{prefix}[FPU]", MEAN)] == 30
    assert pd.isna(uninit[stat_column(f"{prefix}[SFPU]", MEAN)])


def test_l1_to_l1_uninit_on_unpack_alone_three_trisc():
    data = ProfilerData(
        pd.concat(
            [
                _parallel_events([("unpack", 100, 105), ("pack", 155, 160)]),
                _uninit_events([("unpack", 170, 200)]),
            ],
            ignore_index=True,
        )
    )

    result = _stats_l1_to_l1(data)
    prefix = PerfRunType.L1_TO_L1.name
    assert result[result[MARKER] == "UNINIT"].iloc[0][stat_column(prefix, MEAN)] == 30
    assert (
        result[result[MARKER] == "TILE_LOOP"].iloc[0][stat_column(prefix, MEAN)] == 60
    )


def test_l1_to_l1_uninit_on_every_thread_keeps_unpack_to_pack_duration():
    data = ProfilerData(
        pd.concat(
            [
                _parallel_events([("unpack", 100, 105), ("pack", 155, 160)]),
                _uninit_events([("unpack", 170, 180), ("pack", 185, 200)]),
            ],
            ignore_index=True,
        )
    )

    result = _stats_l1_to_l1(data)
    uninit = result[result[MARKER] == "UNINIT"].iloc[0]
    assert uninit[stat_column(PerfRunType.L1_TO_L1.name, MEAN)] == 30


def test_l1_to_l1_rendezvous_zone_missing_on_pack_is_still_rejected():
    data = ProfilerData(_parallel_events([("unpack", 100, 105)]))

    with pytest.raises(  # allow-pytest.raises: no expect_error fixture in LLK suite
        ValueError, match="must be captured on both unpack and pack"
    ):
        _stats_l1_to_l1(data)


def test_l1_to_l1_uninit_rejects_unmatched_zone_counts():
    data = ProfilerData(
        pd.concat(
            [
                _parallel_events([("unpack", 100, 105), ("pack", 155, 160)]),
                _uninit_events(
                    [("unpack", 170, 200), ("unpack", 210, 220), ("math", 175, 190)]
                ),
            ],
            ignore_index=True,
        )
    )

    with pytest.raises(  # allow-pytest.raises: no expect_error fixture in LLK suite
        ValueError, match="counts must match"
    ):
        _stats_l1_to_l1(data)


def _one_run_events(seed: int, markers=_MARKERS) -> pd.DataFrame:
    """One run's raw profiler events: a ZONE_START/ZONE_END pair per (thread,
    marker), in the raw-event shape Profiler.get_data returns on hardware.
    Durations vary with ``seed`` so repeated runs give real (non-NaN) mean/std.
    """
    rows = []
    ts = 100
    # Marker-major, as on hardware: the entry rendezvous means every thread closes INIT before any
    # opens TILE_LOOP, and assert_zones_dont_overlap enforces exactly that.
    for marker, mid in markers:
        for thread in _THREADS:
            dur = 10 + mid * 5 + seed  # distinct per marker, varies per run
            for etype, offset in (("ZONE_START", 0), ("ZONE_END", dur)):
                rows.append(
                    {
                        "thread": thread,
                        "type": etype,
                        MARKER: marker,
                        "timestamp": ts + offset,
                        "data": 0,
                        "marker_id": mid,
                        "file": "perf.cpp",
                        "line": 1,
                    }
                )
            ts += dur + 5
    return pd.DataFrame(rows)


def _run_hw_free(monkeypatch, run_types, run_count, markers=_MARKERS):
    """Run PerfConfig.run() end-to-end with no chip; return the produced frame."""
    # Class-level execution config: execute-only (skip build, don't pytest.skip),
    # counters off, artefacts dir unused (get_elf_text_size is stubbed).
    monkeypatch.setattr(TestConfig, "BUILD_MODE", BuildMode.CONSUME)
    monkeypatch.setattr(TestConfig, "SPEED_OF_LIGHT", False)
    monkeypatch.setattr(TestConfig, "ENABLE_PERF_COUNTERS", False)
    monkeypatch.setattr(TestConfig, "ARTEFACTS_DIR", Path("/tmp/hwfree"), raising=False)
    monkeypatch.setattr(TestConfig, "TENSIX_LOCATION", None, raising=False)
    monkeypatch.setattr(
        TestConfig, "get_elf_text_size", staticmethod(lambda path: 4096)
    )
    # run() bumps the PerfConfig.TEST_COUNTER ClassVar, which the autouse
    # perf_report fixture reads to decide whether to write a CSV. This module
    # carries no perf marker and runs in the host-only session started by
    # tests/run_hardware_free.sh; restore the counter on teardown so we do not
    # leave empty perf_data artefacts for every later module on the worker
    # (register it with monkeypatch to auto-restore).
    monkeypatch.setattr(PerfConfig, "TEST_COUNTER", PerfConfig.TEST_COUNTER)

    # Profiler read seam: synthetic events, a fresh seed per call (call = run).
    calls = {"n": 0}

    def fake_get_data(test_name, variant_id, location):
        df = _one_run_events(calls["n"], markers)
        calls["n"] += 1
        return ProfilerData(df)

    monkeypatch.setattr(Profiler, "get_data", staticmethod(fake_get_data))

    cfg = PerfConfig(
        test_name="perf_hwfree",
        formats=None,  # no format inference; formats path covered by _build tests
        run_types=run_types,
        templates=[APPROX_MODE(ApproximationMode.No), LOOP_FACTOR(loop_factor=1)],
        runtimes=[TILE_COUNT(tile_cnt=4)],
    )
    # Device seams on the instance: no-ops.
    for seam in (
        "write_runtimes_to_L1",
        "run_elf_files",
        "wait_for_tensix_operations_finished",
    ):
        monkeypatch.setattr(cfg, seam, lambda *a, **k: None)

    report = PerfReport()
    cfg.run(report, run_count=run_count)
    return report._frames[-1]


def test_run_end_to_end_conforms_to_output_schema(monkeypatch):
    frame = _run_hw_free(
        monkeypatch,
        [PerfRunType.MATH_ISOLATE, PerfRunType.UNPACK_ISOLATE],
        run_count=2,
    )

    unknown = sorted(set(frame.columns) - _schema_names() - DROPPED_COLUMNS)
    assert not unknown, f"run() produced columns not in OUTPUT_SCHEMA: {unknown}"

    assert_unique_columns(frame.columns, context="hw-free run()")
    for expected in [
        MARKER,
        "approx_mode",
        "tile_cnt",
        "loop_factor",
        stat_column("MATH_ISOLATE", MEAN),
        stat_column("UNPACK_ISOLATE", MEAN),
    ]:
        assert expected in frame.columns, f"missing expected column {expected!r}"


def test_run_multi_run_populates_std_columns(monkeypatch):
    # run_count>=2 -> std is defined per marker, so the std column is kept AND full.
    frame = _run_hw_free(monkeypatch, [PerfRunType.MATH_ISOLATE], run_count=2)
    std_col = stat_column("MATH_ISOLATE", STD)
    assert std_col in frame.columns, "multi-run should emit the std column"
    assert frame[std_col].notna().all(), "std must be populated with >=2 samples"


def test_run_single_run_drops_empty_std(monkeypatch):
    # run_count==1 -> std is NaN for every marker, so the std column is dropped.
    frame = _run_hw_free(monkeypatch, [PerfRunType.MATH_ISOLATE], run_count=1)
    assert stat_column("MATH_ISOLATE", MEAN) in frame.columns
    assert stat_column("MATH_ISOLATE", STD) not in frame.columns


def test_run_reports_a_hw_startup_row_for_every_run_type(monkeypatch):
    markers = (("HW_STARTUP", 2), *_MARKERS)
    frame = _run_hw_free(
        monkeypatch,
        [PerfRunType.MATH_ISOLATE, PerfRunType.UNPACK_ISOLATE],
        run_count=2,
        markers=markers,
    )

    assert set(frame[MARKER]) == {"HW_STARTUP", "INIT", "TILE_LOOP"}
    startup = frame[frame[MARKER] == "HW_STARTUP"]
    for run_type in ("MATH_ISOLATE", "UNPACK_ISOLATE"):
        assert startup[stat_column(run_type, MEAN)].notna().all()
    unknown = sorted(set(frame.columns) - _schema_names() - DROPPED_COLUMNS)
    assert not unknown, f"run() produced columns not in OUTPUT_SCHEMA: {unknown}"


def test_run_rejects_empty_stats_for_requested_run_type(monkeypatch):
    monkeypatch.setitem(
        Profiler.STATS_FUNCTION,
        PerfRunType.MATH_ISOLATE,
        lambda data: pd.DataFrame(),
    )

    with pytest.raises(  # allow-pytest.raises: no expect_error fixture in LLK suite
        ValueError,
        match="no timing statistics for requested run type MATH_ISOLATE",
    ):
        _run_hw_free(monkeypatch, [PerfRunType.MATH_ISOLATE], run_count=1)


def test_run_rejects_negative_mean_timing(monkeypatch):
    mean_column = stat_column("MATH_ISOLATE", MEAN)
    monkeypatch.setitem(
        Profiler.STATS_FUNCTION,
        PerfRunType.MATH_ISOLATE,
        lambda data: pd.DataFrame(
            {
                MARKER: ["INIT", "TILE_LOOP"],
                mean_column: [-1.0, -2.0],
            }
        ),
    )

    with pytest.raises(  # allow-pytest.raises: no expect_error fixture in LLK suite
        ValueError,
        match="negative mean timing values.*MATH_ISOLATE",
    ):
        _run_hw_free(monkeypatch, [PerfRunType.MATH_ISOLATE], run_count=1)


def test_postprocess_tile_loop_derives_per_tile_from_raw():
    # Public per-tile derivation used downstream on the RAW (Parquet/CSV) table.
    raw = pd.DataFrame(
        {
            MARKER: ["INIT", "TILE_LOOP"],
            "loop_factor": [1, 2],
            "tile_cnt": [4, 4],
            stat_column("MATH_ISOLATE", MEAN): [100.0, 80.0],  # TILE_LOOP total = 80
            # a run-type-prefixed bounded %-metric — must NOT be divided
            "L1_TO_L1_mean(fpu_utilization_pct)": [50.0, 60.0],
        }
    )

    out = postprocess_tile_loop(raw.copy())

    tl = out[out[MARKER] == "TILE_LOOP"].iloc[0]
    init = out[out[MARKER] == "INIT"].iloc[0]
    # TILE_LOOP wall-clock divided by loop_factor(2) * tile_cnt(4): 80 / 8 = 10
    assert tl[stat_column("MATH_ISOLATE", MEAN)] == 10.0
    # non-TILE_LOOP row untouched
    assert init[stat_column("MATH_ISOLATE", MEAN)] == 100.0
    # the prefixed %-metric column is left alone even on the TILE_LOOP row
    assert tl["L1_TO_L1_mean(fpu_utilization_pct)"] == 60.0


def test_combine_perf_reports_emits_parquet_alongside_csv(tmp_path, monkeypatch):
    # A run publishes both CSV and a run-level Parquet batch (raw frames), with
    # provenance stamped from the CI environment.
    import pyarrow.parquet as pq

    workers = tmp_path / "workers"
    workers.mkdir()
    root = tmp_path / "root"
    monkeypatch.setattr(TestConfig, "PERF_DATA_DIR", workers)
    monkeypatch.setattr(TestConfig, "LLK_ROOT", root)
    monkeypatch.setenv("CHIP_ARCH", "wormhole")
    monkeypatch.setenv("GITHUB_SHA", "testsha")
    monkeypatch.setenv("GITHUB_RUN_ID", "testrun")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    monkeypatch.delenv("GITHUB_EVENT_NAME", raising=False)  # -> pipeline "nightly"

    # one raw per-worker CSV (the .gw* pattern combine globs for)
    pd.DataFrame(
        {
            "marker": ["INIT", "TILE_LOOP"],
            "tile_cnt": [4, 4],
            "loop_factor": [1, 1],
            stat_column("MATH_ISOLATE", MEAN): [10.0, 20.0],
        }
    ).to_csv(workers / "perf_x.gw0.csv", index=False)

    monkeypatch.setenv("PERF_RUN_TAG", "testrun-wormhole-0")

    combine_perf_reports()

    run_dir = root / "perf_data" / "runs" / "testrun-wormhole-0"
    # CSV still produced, inside this run's own directory...
    assert (run_dir / "perf_x" / "perf_x.csv").exists()
    # ...reachable through the stable `latest` path...
    assert (root / "perf_data" / "latest" / "perf_x" / "perf_x.csv").exists()
    # ...and a run-level Parquet batch alongside it, named from the run tag.
    parquet = run_dir / "testrun-wormhole-0.parquet"
    assert parquet.exists()
    table = pq.read_table(parquet)
    assert table.schema.names == [c.name for c in DB_SCHEMA]
    df = table.to_pandas()
    assert set(df["test_name"]) == {"perf_x"}
    assert set(df["arch"]) == {"wormhole"}
    assert set(df["commit_sha"]) == {"testsha"}
    assert set(df["pipeline"]) == {"nightly"}
    assert set(df["run_id"]) == {"testrun-wormhole-0"}


def test_combine_perf_reports_raises_on_unknown_parquet_columns(tmp_path, monkeypatch):
    # Schema drift must fail the session, not drop columns and continue. CSV is
    # already written by the time Parquet conversion runs.
    workers = tmp_path / "workers"
    workers.mkdir()
    root = tmp_path / "root"
    monkeypatch.setattr(TestConfig, "PERF_DATA_DIR", workers)
    monkeypatch.setattr(TestConfig, "LLK_ROOT", root)
    monkeypatch.setenv("CHIP_ARCH", "wormhole")
    monkeypatch.setenv("GITHUB_SHA", "testsha")
    monkeypatch.setenv("GITHUB_RUN_ID", "testrun")
    monkeypatch.setenv("PERF_RUN_TAG", "testrun-wormhole-0")

    pd.DataFrame(
        {
            "marker": ["INIT", "TILE_LOOP"],
            "tile_cnt": [4, 4],
            "loop_factor": [1, 1],
            stat_column("MATH_ISOLATE", MEAN): [10.0, 20.0],
            "made_up_col": [1, 2],
        }
    ).to_csv(workers / "perf_x.gw0.csv", index=False)

    with pytest.raises(  # allow-pytest.raises: no expect_error fixture in LLK suite
        PerfSchemaError, match="made_up_col"
    ):
        combine_perf_reports()

    run_dir = root / "perf_data" / "runs" / "testrun-wormhole-0"
    assert (run_dir / "perf_x" / "perf_x.csv").exists()
    # Glob rather than a literal name: the batch is named from the run tag.
    assert not list(run_dir.glob("*.parquet"))


def _seed_worker_csv(workers, base, mean):
    """One raw per-worker CSV, the `.gw*` pattern combine_perf_reports globs for."""
    pd.DataFrame(
        {
            "marker": ["INIT", "TILE_LOOP"],
            "tile_cnt": [4, 4],
            "loop_factor": [1, 1],
            stat_column("MATH_ISOLATE", MEAN): [mean, mean * 2],
        }
    ).to_csv(workers / f"{base}.gw0.csv", index=False)


def _perf_run(tmp_path, monkeypatch, tag, bases, mean=10.0):
    """Run combine_perf_reports once under `tag`, for the given test bases.

    A real run never names a tag: ``perf_run_tag()`` mints ``local-<UTC stamp>``
    on its own. These tests pin it because a directory named after the current
    second is not something an assertion can address.
    """
    workers = tmp_path / f"workers-{tag}"
    workers.mkdir()
    monkeypatch.setattr(TestConfig, "PERF_DATA_DIR", workers)
    monkeypatch.setenv("PERF_RUN_TAG", tag)
    for base in bases:
        _seed_worker_csv(workers, base, mean)
    combine_perf_reports()


def test_second_run_does_not_mix_into_the_first(tmp_path, monkeypatch):
    # The bug this layout exists to prevent: run 2 is narrower than run 1, so a
    # shared output directory kept run 1's perf_b/ alongside run 2's perf_a/ and
    # the tree read as one complete run.
    root = tmp_path / "root"
    monkeypatch.setattr(TestConfig, "LLK_ROOT", root)

    _perf_run(tmp_path, monkeypatch, "run-1", ["perf_a", "perf_b"])
    _perf_run(tmp_path, monkeypatch, "run-2", ["perf_a"])

    runs = root / "perf_data" / "runs"
    # Run 1 is intact -- history is preserved, not overwritten.
    assert (runs / "run-1" / "perf_a" / "perf_a.csv").exists()
    assert (runs / "run-1" / "perf_b" / "perf_b.csv").exists()
    # Run 2 holds only what run 2 measured. No perf_b leaking in from run 1.
    assert (runs / "run-2" / "perf_a" / "perf_a.csv").exists()
    assert not (runs / "run-2" / "perf_b").exists()


def test_latest_follows_the_most_recent_run(tmp_path, monkeypatch):
    root = tmp_path / "root"
    monkeypatch.setattr(TestConfig, "LLK_ROOT", root)

    _perf_run(tmp_path, monkeypatch, "run-1", ["perf_a"], mean=10.0)
    _perf_run(tmp_path, monkeypatch, "run-2", ["perf_a"], mean=99.0)

    latest = root / "perf_data" / "latest"
    assert latest.is_symlink()
    frame = pd.read_csv(latest / "perf_a" / "perf_a.csv")
    assert frame[stat_column("MATH_ISOLATE", MEAN)].min() == 99.0


def test_run_history_is_pruned_to_the_keep_limit(tmp_path, monkeypatch):
    root = tmp_path / "root"
    monkeypatch.setattr(TestConfig, "LLK_ROOT", root)
    monkeypatch.setenv("PERF_KEEP_RUNS", "2")

    for i in range(4):
        _perf_run(tmp_path, monkeypatch, f"run-{i}", ["perf_a"])

    kept = {d.name for d in (root / "perf_data" / "runs").iterdir() if d.is_dir()}
    assert len(kept) == 2
    assert "run-3" in kept  # the newest always survives


def test_local_run_id_is_unique_per_run(tmp_path, monkeypatch):
    # Off CI run_id used to be the constant "local", so two local runs of one
    # commit published colliding ROW_KEYs.
    monkeypatch.delenv("GITHUB_RUN_ID", raising=False)
    monkeypatch.delenv("PERF_RUN_TAG", raising=False)
    first = TestConfig.perf_run_tag()

    monkeypatch.delenv("PERF_RUN_TAG", raising=False)
    monkeypatch.setenv("PERF_RUN_TAG", "second-tag")

    assert first.startswith("local-")
    assert TestConfig.perf_run_tag() == "second-tag"


def test_run_tag_fallback_timestamps_instead_of_naming_the_arch(monkeypatch):
    # CHIP_ARCH was once part of the fallback tag, but it cannot disambiguate what
    # actually collides: every shard of one architecture shares GITHUB_RUN_ID, and
    # only the workflow can see the shard index -- which is why CI sets
    # PERF_RUN_TAG itself. Here a timestamp is what keeps invocations apart.
    monkeypatch.setenv("GITHUB_RUN_ID", "999")
    monkeypatch.setenv("CHIP_ARCH", "wormhole")
    monkeypatch.delenv("PERF_RUN_TAG", raising=False)

    tag = TestConfig.perf_run_tag()

    assert tag.startswith("999-")
    assert tag != "999"  # a bare run id is the collision this exists to avoid
    assert "wormhole" not in tag


def test_run_tag_is_stable_within_a_process(tmp_path, monkeypatch):
    # xdist workers inherit the environment; the tag must not be re-minted per
    # call, or one run would scatter across several directories.
    monkeypatch.delenv("GITHUB_RUN_ID", raising=False)
    monkeypatch.delenv("PERF_RUN_TAG", raising=False)

    assert TestConfig.perf_run_tag() == TestConfig.perf_run_tag()


def test_run_id_identifies_the_file_not_the_workflow(monkeypatch):
    # The warehouse replays by RUN_ID, so a run_id of "999" would make each of
    # the workflow's ten files erase the one loaded before it.
    monkeypatch.setenv("GITHUB_RUN_ID", "999")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    monkeypatch.setenv("PERF_RUN_TAG", "999-wormhole-3")

    assert _ci_provenance()["run_id"] == "999-wormhole-3"


def test_shards_of_one_workflow_get_different_run_ids(monkeypatch):
    monkeypatch.setenv("GITHUB_RUN_ID", "999")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")

    monkeypatch.setenv("PERF_RUN_TAG", "999-wormhole-3")
    wormhole_3 = _ci_provenance()["run_id"]
    monkeypatch.setenv("PERF_RUN_TAG", "999-wormhole-4")
    wormhole_4 = _ci_provenance()["run_id"]
    monkeypatch.setenv("PERF_RUN_TAG", "999-blackhole-3")
    blackhole_3 = _ci_provenance()["run_id"]

    assert len({wormhole_3, wormhole_4, blackhole_3}) == 3
    assert all(r.startswith("999-") for r in (wormhole_3, wormhole_4, blackhole_3))


def test_rerun_of_a_workflow_publishes_under_its_own_run_id(monkeypatch):
    # A re-run keeps GITHUB_RUN_ID and PERF_RUN_TAG and bumps the attempt, so
    # attempt 2 must not replay over attempt 1's rows.
    monkeypatch.setenv("GITHUB_RUN_ID", "999")
    monkeypatch.setenv("PERF_RUN_TAG", "999-wormhole-3")

    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    assert _ci_provenance()["run_id"] == "999-wormhole-3-2"

    # Attempt 1 stays bare, so rows already archived keep the identity they were
    # published with.
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    assert _ci_provenance()["run_id"] == "999-wormhole-3"


def test_pipeline_is_pr_for_a_pull_request(monkeypatch):
    monkeypatch.delenv("PIPELINE", raising=False)
    monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")

    assert _ci_provenance()["pipeline"] == "pr"


def test_pipeline_defaults_to_nightly_without_an_explicit_value(monkeypatch):
    monkeypatch.delenv("PIPELINE", raising=False)
    monkeypatch.setenv("GITHUB_EVENT_NAME", "schedule")

    assert _ci_provenance()["pipeline"] == "nightly"


@pytest.mark.parametrize("event", ["push", "schedule", "pull_request"])
@pytest.mark.parametrize("pipeline", ["pr", "nightly", "baseline", "merge_baseline"])
def test_explicit_pipeline_wins_over_the_event_guess(monkeypatch, event, pipeline):
    monkeypatch.setenv("GITHUB_EVENT_NAME", event)
    monkeypatch.setenv("PIPELINE", pipeline)

    assert _ci_provenance()["pipeline"] == pipeline


def test_an_unknown_pipeline_is_rejected(monkeypatch):
    monkeypatch.setenv("PIPELINE", "staging")
    with pytest.raises(  # allow-pytest.raises: no expect_error in LLK suite
        ValueError, match="PIPELINE"
    ):  # allow-pytest.raises: no expect_error in LLK suite
        _ci_provenance()


@pytest.mark.parametrize(
    "text, expected",
    [
        ("L1_TO_L1", {"L1_TO_L1"}),
        ("MATH_ISOLATE", {"MATH_ISOLATE"}),
        ("ALL_ISOLATION_MODES", {"UNPACK_ISOLATE", "MATH_ISOLATE", "PACK_ISOLATE"}),
        ("ALL_MODES", {"L1_TO_L1", "UNPACK_ISOLATE", "MATH_ISOLATE", "PACK_ISOLATE"}),
        (
            "L1_TO_L1, ALL_ISOLATION_MODES",
            {"L1_TO_L1", "UNPACK_ISOLATE", "MATH_ISOLATE", "PACK_ISOLATE"},
        ),
    ],
)
def test_run_type_presets_expand(text, expected):
    from helpers.perf.core import _expand_run_types

    assert _expand_run_types(text) == expected


def test_an_unknown_run_type_is_rejected():
    from helpers.perf.core import _expand_run_types

    with pytest.raises(  # allow-pytest.raises: no expect_error in LLK suite
        ValueError, match="L1_TO_L2"
    ):  # allow-pytest.raises: no expect_error in LLK suite
        _expand_run_types("L1_TO_L2")


def test_prune_keeps_the_current_run_however_old_it_looks(tmp_path):
    # The current run survives by name, not by being the newest: an mtime that is
    # older than its neighbours (a clock step, a filesystem that lies) must not be
    # able to delete the report this invocation just wrote.
    runs = tmp_path / "runs"
    runs.mkdir()
    current = runs / "run-current"
    for i, d in enumerate([current, runs / "run-a", runs / "run-b"]):
        d.mkdir()
        os.utime(d, (0, i))  # current is the OLDEST

    _prune_runs(runs, keep=1, current=current)

    survivors = {d.name for d in runs.iterdir()}
    assert survivors == {"run-current", "run-b"}


def test_prune_survives_a_directory_it_cannot_stat(tmp_path, monkeypatch):
    # One unreadable entry costs that entry, not the whole prune -- otherwise a
    # single bad directory means history grows without bound forever after.
    runs = tmp_path / "runs"
    runs.mkdir()
    current = runs / "run-current"
    bad = runs / "run-bad"
    stale = runs / "run-stale"
    for i, d in enumerate([stale, bad, current]):
        d.mkdir()
        os.utime(d, (0, i))

    real_stat = Path.stat

    def stat_that_fails_on_bad(self, *args, **kwargs):
        if self == bad:
            raise OSError("stat refused")
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", stat_that_fails_on_bad)
    _prune_runs(runs, keep=1, current=current)
    monkeypatch.undo()

    survivors = {d.name for d in runs.iterdir()}
    assert "run-current" in survivors  # protected
    assert "run-bad" in survivors  # skipped, never pruned blindly
    assert "run-stale" not in survivors  # the prune still did its job


def test_latest_swap_leaves_no_debris_when_it_fails(tmp_path, monkeypatch):
    # The swap goes through a temporary name. If it fails, neither the old link
    # nor a stray .latest.tmp.<pid> may be left behind for the next run to trip on.
    perf_data = tmp_path / "perf_data"
    (perf_data / "runs" / "run-1").mkdir(parents=True)
    (perf_data / "runs" / "run-2").mkdir()
    (perf_data / "latest").symlink_to(Path("runs") / "run-1", target_is_directory=True)

    def replace_that_fails(self, *args, **kwargs):
        raise OSError("rename refused")

    monkeypatch.setattr(Path, "replace", replace_that_fails)
    _refresh_latest(perf_data / "runs" / "run-2")
    monkeypatch.undo()

    assert (perf_data / "latest").readlink() == Path("runs") / "run-1"
    assert not list(perf_data.glob(".latest.tmp.*"))


def test_duplicate_sweep_key_is_rejected_not_averaged():
    # Two rows with the same (sweep-params, marker) key make the measurement
    # ambiguous, so the run must fail instead of averaging them into one row.
    frame = pd.DataFrame(
        {
            "dest_acc": ["Yes", "Yes"],
            "tile_cnt": [8, 8],
            MARKER: ["TILE_LOOP", "TILE_LOOP"],
            stat_column("L1_TO_L1", MEAN): [100.0, 140.0],
        }
    )
    with pytest.raises(  # allow-pytest.raises: no expect_error fixture in LLK suite
        PerfSchemaError
    ) as excinfo:
        _reject_duplicate_keys(frame, "perf_example.csv")
    message = str(excinfo.value)
    assert "perf_example.csv" in message
    assert "duplicate" in message


def test_distinct_sweep_keys_pass_through_unchanged():
    frame = pd.DataFrame(
        {
            "dest_acc": ["Yes", "No"],
            "tile_cnt": [8, 8],
            MARKER: ["TILE_LOOP", "TILE_LOOP"],
            stat_column("L1_TO_L1", MEAN): [100.0, 140.0],
        }
    )
    pd.testing.assert_frame_equal(
        _reject_duplicate_keys(frame, "perf_example.csv"), frame
    )


# ── Two-way catalog check: the CSV a run produced vs its recorded schema ──

_EXAMPLE = "perf_example"


def _register(monkeypatch, columns):
    """One throwaway entry in both catalogs, so the arch branch cannot matter."""
    entry = {
        "version": 7,
        "columns": columns,
        "aliases": {},
        "test_name_aliases": {_EXAMPLE: _EXAMPLE},
    }
    for catalog in (PERF_TEST_SCHEMAS, PERF_TEST_SCHEMAS_QSR):
        monkeypatch.setitem(catalog, _EXAMPLE, entry)


def _frame(**extra):
    """A report frame: sweep columns, then marker, then one metric column."""
    sweep = {"dest_acc": ["Yes"], "tile_cnt": [8], **{k: [v] for k, v in extra.items()}}
    return pd.DataFrame(
        {**sweep, MARKER: ["TILE_LOOP"], stat_column(MEAN, "L1_TO_L1"): [100.0]}
    )


def test_catalog_check_ignores_accounting_version(monkeypatch):
    _register(monkeypatch, ["dest_acc", "tile_cnt", MARKER])
    _assert_matches_catalog(_frame(accounting_version=2), _EXAMPLE, "perf_example.csv")


def test_catalog_check_passes_and_ignores_speed_of_light(monkeypatch):
    # speed_of_light is run mode: in the CSV, deliberately not in the catalog.
    _register(monkeypatch, ["dest_acc", "tile_cnt", MARKER])
    _assert_matches_catalog(_frame(speed_of_light=True), _EXAMPLE, "perf_example.csv")


def test_catalog_check_rejects_a_column_the_catalog_does_not_record(monkeypatch):
    # The exact failure the static source reader could not see.
    _register(monkeypatch, ["dest_acc", "tile_cnt", MARKER])
    with pytest.raises(  # allow-pytest.raises: no expect_error fixture in LLK suite
        PerfSchemaError
    ) as excinfo:
        _assert_matches_catalog(_frame(full_rt_dim=4), _EXAMPLE, "perf_example.csv")
    assert "full_rt_dim" in str(excinfo.value)
    assert "not the catalog" in str(excinfo.value)


def test_catalog_check_rejects_a_recorded_column_the_csv_lost(monkeypatch):
    _register(monkeypatch, ["dest_acc", "num_faces", "tile_cnt", MARKER])
    with pytest.raises(  # allow-pytest.raises: no expect_error fixture in LLK suite
        PerfSchemaError
    ) as excinfo:
        _assert_matches_catalog(_frame(), _EXAMPLE, "perf_example.csv")
    assert "num_faces" in str(excinfo.value)
    assert "not the CSV" in str(excinfo.value)


def test_catalog_check_skips_a_base_name_with_no_entry():
    # The static gate already fails a perf test missing from the catalog, and
    # combine globs whatever is on disk, so this must not fail a partial run.
    _assert_matches_catalog(_frame(), "perf_absent_from_catalog", "x.csv")


def _cfg_header(*lines):
    return "\n".join(f"constexpr std::uint32_t PERF_CFG_{line};" for line in lines)


def test_perf_cfg_matches_the_device_header():
    # Parity with the values counters.py used to hand-copy from counters.h.
    assert LLK_COUNTERS_HEADER.is_file(), LLK_COUNTERS_HEADER
    assert _parse_perf_cfg(LLK_COUNTERS_HEADER.read_text()) == {
        "VALID_BIT": 1 << 31,
        "L1_MUX_SHIFT": 17,
        "L1_MUX_MASK": 0x7,
        "COUNTER_SHIFT": 8,
        "COUNTER_MASK": 0x1FF,
        "BANK_MASK": 0xFF,
    }


def test_perf_cfg_accepts_every_literal_form():
    # Same value written four legal ways, including a hex shift operand.
    assert _parse_perf_cfg(
        _cfg_header(
            "A = 1u << 31",
            "B = 1 << 0x1Fu",
            "C = 0x80000000u",
            "D = 2147483648",
        )
    ) == {"A": 1 << 31, "B": 1 << 31, "C": 1 << 31, "D": 1 << 31}


def test_perf_cfg_rejects_anything_it_cannot_parse():
    # Silent mis-parsing is the failure this module exists to prevent, so a form
    # outside the documented grammar must raise rather than yield a wrong number.
    for expr in (
        "A = (1u << 31)",
        "A = 1u << 31 | 0x7u",
        "A = VALID_BIT",
        "A = 1u + 1u",
    ):
        with pytest.raises(  # allow-pytest.raises: no expect_error fixture in LLK suite
            RuntimeError, match="not a plain literal or shift"
        ):
            _parse_perf_cfg(_cfg_header(expr))


def test_perf_cfg_missing_constant_is_absent_not_zero():
    assert "VALID_BIT" not in _parse_perf_cfg(_cfg_header("BANK_MASK = 0xFFu"))


# The cross-thread overlap invariant, checked by PerfConfig.run() on every run's events.


def _zones(*zones):
    """Arbitrary (thread, marker, marker_id, start, end) zones in the raw event order."""
    rows = []
    for thread, marker, mid, start, end in zones:
        for etype, ts in (("ZONE_START", start), ("ZONE_END", end)):
            rows.append(
                {
                    "thread": thread,
                    "type": etype,
                    MARKER: marker,
                    "timestamp": ts,
                    "data": 0,
                    "marker_id": mid,
                    "file": "perf.cpp",
                    "line": 1,
                }
            )
    return pd.DataFrame(rows)


def _phase_events(overlap=True):
    """INIT/TILE_LOOP pairs on three threads; math's INIT closes late when overlap=True."""
    events = []
    for thread in _THREADS:
        init_end = 400 if (overlap and thread == "math") else 200
        events += [
            (thread, "INIT", 0, 100, init_end),
            (thread, "TILE_LOOP", 1, 250, 900),
        ]
    return _zones(*events)


def test_overlapping_zones_are_rejected():
    with pytest.raises(  # allow-pytest.raises: no expect_error fixture in LLK suite
        AssertionError, match="Zones overlap across threads"
    ):
        assert_zones_dont_overlap(ProfilerData(_phase_events()))
    # and the same trace without the overlap passes
    assert_zones_dont_overlap(ProfilerData(_phase_events(overlap=False)))


def test_overlap_check_is_not_part_of_the_profiler_views():
    # The invariant is about how perf kernels are written; a plain ProfilerData still serves
    # any trace, overlapping or not.
    ProfilerData(_phase_events()).raw()
    ProfilerData(_phase_events()).frame()


def test_overlap_check_is_zone_name_agnostic():
    # Three zones with kernel-chosen names; the second/third pair overlaps on one thread.
    healthy = [
        (t, m, i, 100 + 300 * i, 200 + 300 * i)
        for i in range(3)
        for t in _THREADS
        for m in [f"PHASE_{i}"]
    ]
    assert_zones_dont_overlap(ProfilerData(_zones(*healthy)))
    broken = [(t, "WARMUP", 0, 100, 200) for t in _THREADS]
    broken += [
        ("unpack", "COMPUTE", 1, 400, 500),
        ("math", "COMPUTE", 1, 400, 800),
        ("pack", "COMPUTE", 1, 400, 500),
    ]
    broken += [(t, "DRAIN", 2, 600, 900) for t in _THREADS]
    with pytest.raises(  # allow-pytest.raises: no expect_error fixture in LLK suite
        AssertionError,
        match="the last COMPUTE closed at 800 but the first DRAIN opened at 600",
    ):
        assert_zones_dont_overlap(ProfilerData(_zones(*broken)))


def test_non_rendezvous_zones_are_exempt():
    # UNINIT has no entry rendezvous, so it may overlap the zone before it.
    events = [(t, "INIT", 0, 100, 200) for t in _THREADS]
    events += [(t, "TILE_LOOP", 1, 300, 900 if t == "pack" else 500) for t in _THREADS]
    events += [(t, "UNINIT", 2, 550, 600) for t in ("unpack", "math")] + [
        ("pack", "UNINIT", 2, 950, 1000)
    ]
    assert_zones_dont_overlap(ProfilerData(_zones(*events)))


def test_hw_startup_before_the_phases_is_not_an_overlap():
    # HW_STARTUP has no entry rendezvous: each thread opens it as soon as it starts, and the slowest one closes it
    # before INIT's entry rendezvous releases any thread.
    events = [
        ("unpack", "HW_STARTUP", 3, 100, 130),
        ("math", "HW_STARTUP", 3, 102, 118),
        ("pack", "HW_STARTUP", 3, 101, 150),
    ]
    events += [(t, "INIT", 0, 160, 200) for t in _THREADS]
    events += [(t, "TILE_LOOP", 1, 210, 900) for t in _THREADS]
    assert_zones_dont_overlap(ProfilerData(_zones(*events)))


def test_init_opening_before_hw_startup_closes_is_an_overlap():
    events = [(t, "HW_STARTUP", 3, 100, 150 if t == "pack" else 120) for t in _THREADS]
    events += [(t, "INIT", 0, 130, 200) for t in _THREADS]
    events += [(t, "TILE_LOOP", 1, 210, 900) for t in _THREADS]
    with pytest.raises(  # allow-pytest.raises: no expect_error fixture in LLK suite
        AssertionError,
        match="the last HW_STARTUP closed at 150 but the first INIT opened at 130",
    ):
        assert_zones_dont_overlap(ProfilerData(_zones(*events)))


# trisc.cpp wraps every thread's kernel in ZONE_SCOPED("KERNEL"), so on hardware the phases
# are always nested inside a longer zone on their own thread.
def _wrapped_events(init_ends, loop_starts):
    events = [(t, "KERNEL", 9, 90, 1100) for t in _THREADS]
    events += [(t, "INIT", 0, 100, init_ends[t]) for t in _THREADS]
    events += [(t, "TILE_LOOP", 1, loop_starts[t], 1000) for t in _THREADS]
    return events


def test_zones_nested_in_a_wrapper_are_not_an_overlap():
    events = _wrapped_events(
        {t: 200 for t in _THREADS},
        {t: 210 for t in _THREADS},
    )
    assert_zones_dont_overlap(ProfilerData(_zones(*events)))


def test_a_wrapper_does_not_mask_an_overlap_inside_it():
    events = _wrapped_events(
        {"unpack": 200, "math": 400, "pack": 200},
        {"unpack": 210, "math": 410, "pack": 210},
    )
    with pytest.raises(  # allow-pytest.raises: no expect_error fixture in LLK suite
        AssertionError,
        match="the last INIT closed at 400 but the first TILE_LOOP opened at 210",
    ):
        assert_zones_dont_overlap(ProfilerData(_zones(*events)))


def test_wrapper_on_threads_without_phases_is_not_an_overlap():
    # ISOLATE run types: every thread emits KERNEL, only the measured one emits phases.
    events = [(t, "KERNEL", 9, 90, 1100) for t in _THREADS]
    events += [("math", "INIT", 0, 100, 200), ("math", "TILE_LOOP", 1, 210, 1000)]
    assert_zones_dont_overlap(ProfilerData(_zones(*events)))


# Quasar counters: names, l1_client decode, schema


def test_quasar_counter_names_come_from_the_quasar_header():
    from helpers.chip_architecture import ChipArchitecture
    from helpers.counters import _load_counter_names

    banks = _load_counter_names(ChipArchitecture.QUASAR)
    assert banks["INSTRN_THREAD"] and banks["FPU"]
    assert banks["TDMA_UNPACK"] and banks["TDMA_PACK"]
    # Quasar has no L1 counter bank; slot 3 is the l1_client CSR instead.
    assert banks["L1"] == {}
    assert banks["INSTRN_THREAD"][0] == "CFG_INSTRN_AVAILABLE_0"
    assert banks["TDMA_UNPACK"][9] == "UNPACK2_BUSY_THREAD0"


def test_table_parser_accepts_the_section_attribute():
    from tt_llk_perf.headers import CounterEntry, parse_tables

    text = (
        "constexpr std::array<Entry, 2> fpu_counters LLK_PERF_TABLE_SECTION = "
        "{{{PerfCounterType::FPU_COUNTER, 0}, {PerfCounterType::MATH_COUNTER, 257}}};"
    )
    assert parse_tables(text)["FPU"] == [
        CounterEntry("FPU_COUNTER", 0, None),
        CounterEntry("MATH_COUNTER", 257, None),
    ]


def test_quasar_l1_client_slot_decodes_to_the_selection_label(monkeypatch):
    import helpers.counters as counters
    from tt_llk_perf import metrics as mc

    monkeypatch.setitem(counters.COUNTER_BANK_NAMES, 3, "L1_CLIENT")
    sel = 1 * 8 + 1  # TRISC sub-port 1, SBANK_POP (per SBank event)
    word = counters.PERF_CFG_VALID_BIT | (sel << counters.PERF_CFG_COUNTER_SHIFT) | 3
    bank_id, bank, counter_id, name, l1_mux = counters.decode_config_word(word)
    assert (bank_id, bank, counter_id) == (3, "L1_CLIENT", sel)
    assert name == mc.quasar_l1_client_label(sel) == "L1_CLIENT_TRISC_SBANK1_SBANK_POP"
    assert l1_mux is None


def test_tt1xx_l1_slot_still_decodes_through_the_tables(monkeypatch):
    import helpers.counters as counters

    monkeypatch.setitem(counters.COUNTER_BANK_NAMES, 3, "L1")
    monkeypatch.setitem(counters.COUNTER_NAMES, "L1", {(2, 0): "L1_0_UNPACKER_0"})
    monkeypatch.setattr(counters.TestConfig, "PERF_L1_MUX_GROUP", 0)
    word = counters.PERF_CFG_VALID_BIT | (2 << counters.PERF_CFG_COUNTER_SHIFT) | 3
    assert counters.decode_config_word(word) == (3, "L1", 2, "L1_0_UNPACKER_0", 0)


def test_l1_client_rows_yield_their_own_metric():
    from helpers.metrics import compute_metrics
    from tt_llk_perf import metrics as mc

    name = mc.quasar_l1_client_label(5 * 8 + 1)  # UNPACK0_IF0_SBANK0 SBANK_POP
    df = pd.DataFrame(
        [
            {
                "zone": "ZONE_1",
                "bank": "L1_CLIENT",
                "counter_name": name,
                "counter_id": 41,
                "cycles": 200,
                "count": 50,
                "l1_mux": None,
            },
            {
                "zone": "ZONE_1",
                "bank": "INSTRN_THREAD",
                "counter_name": "THREAD_STALLS_0",
                "counter_id": 32,
                "cycles": 200,
                "count": 20,
                "l1_mux": None,
            },
        ]
    )
    (row,) = compute_metrics(df)
    assert row[mc.l1_client_metric_key(name)] == 25.0


def test_quasar_schema_drops_every_l1_client_metric_column():
    from helpers.perf.schema import metric_column
    from helpers.perf.wide_schema_quasar import DROPPED_COLUMNS as QSR_DROPPED
    from tt_llk_perf import metrics as mc

    pending = mc.QUASAR_L1_CLIENT_EVENT_NAMES.index("PENDING_REQS_CARRY")
    for sel in (1 * 8 + 1, 25 * 8 + pending):
        key = mc.l1_client_metric_key(mc.quasar_l1_client_label(sel))
        for base in (key, stat_column(key, MEAN), stat_column(key, STD)):
            assert metric_column("SFPU_ISOLATE", base) in QSR_DROPPED
    assert metric_column("L1_TO_L1", "l1_client_invalid_0_pct") not in QSR_DROPPED


def _chunk_report(xs, *extra_columns):
    """One chunk of a module: INIT rows with a sweep column x and, optionally, extra sweep columns."""
    frame = pd.DataFrame(
        {
            "x": xs,
            **{column: [0] * len(xs) for column in extra_columns},
            MARKER: ["INIT"] * len(xs),
            "cycles": [100] * len(xs),
        }
    )
    report = PerfReport()
    report.append(frame, label="chunk")
    return report


MODULE, WORKER = "perf_mod", "gw0"
WORKER_CSV = f"{MODULE}.{WORKER}.csv"


@pytest.fixture
def worker_plugin(tmp_path, monkeypatch):
    """The plugin writing a worker's CSVs into tmp_path, with no chunk of any module seen yet."""
    from helpers import llk_pytest_plugin as plugin

    monkeypatch.setattr(TestConfig, "PERF_DATA_DIR", tmp_path)
    monkeypatch.setattr(plugin, "_MODULE_REPORTS", {})
    return plugin


def test_worker_csv_keeps_every_chunk_of_a_module(tmp_path, worker_plugin):
    # worksteal can run a module in several chunks on one worker: its CSVs must keep the rows of all of them
    (tmp_path / WORKER_CSV).write_text("x\n99\n")  # left by an earlier session
    worker_plugin._dump_perf_report(MODULE, WORKER, _chunk_report([1, 2]))
    # every test of this chunk skipped
    worker_plugin._dump_perf_report(MODULE, WORKER, PerfReport())
    worker_plugin._dump_perf_report(MODULE, WORKER, _chunk_report([3]))

    for name in (WORKER_CSV, f"{MODULE}.{WORKER}.post.csv"):
        assert pd.read_csv(tmp_path / name)["x"].tolist() == [1, 2, 3]


def test_worker_csv_rejects_chunks_with_different_columns(tmp_path, worker_plugin):
    # the schema check covers every chunk of the module and fails before the CSV is rewritten
    worker_plugin._dump_perf_report(MODULE, WORKER, _chunk_report([1]))
    with pytest.raises(  # allow-pytest.raises: no expect_error in LLK suite
        PerfSchemaError
    ):
        worker_plugin._dump_perf_report(MODULE, WORKER, _chunk_report([2], "y"))

    assert pd.read_csv(tmp_path / WORKER_CSV)["x"].tolist() == [1]


def test_worker_csv_rejects_tests_with_different_columns_in_one_chunk(
    tmp_path, worker_plugin
):
    # a module usually runs as one chunk: its tests are checked against each other, by name, before any write
    report = PerfReport()
    report.append(_chunk_report([1], "m1").frame(), label="test_a")
    report.append(_chunk_report([2], "m2").frame(), label="test_b")
    with pytest.raises(  # allow-pytest.raises: no expect_error in LLK suite
        PerfSchemaError, match=r"test_a[\s\S]*test_b"
    ):
        worker_plugin._dump_perf_report(MODULE, WORKER, report)

    assert not (tmp_path / WORKER_CSV).exists()


def _zone_words(entries):
    """Profiler buffer words for (type, marker id, timestamp) entries, as profiler.h writes them."""
    from helpers.profiler import EntryType

    words = []
    for kind, marker_id, timestamp in entries:
        meta = (EntryType[kind].value << Profiler.ENTRY_TYPE_SHAMT) | (
            marker_id << Profiler.ENTRY_ID_SHAMT
        )
        words += [meta | (timestamp >> 32), timestamp & 0xFFFFFFFF]
    return words + [0]


_ZONE_META = {
    1: SimpleNamespace(marker="OUTER", file="t.cpp", line=1, id=1),
    2: SimpleNamespace(marker="INNER", file="t.cpp", line=2, id=2),
}


def test_nested_zones_keep_their_row_order():
    # both records of a zone are written at scope exit, so the inner zone's pair comes first, as its rows always did
    words = _zone_words(
        [
            ("ZONE_START", 2, 20),
            ("ZONE_END", 2, 30),
            ("ZONE_START", 1, 10),
            ("ZONE_END", 1, 40),
        ]
    )
    rows = Profiler._parse_thread("unpack", words, _ZONE_META)

    assert [(r[MARKER], r["type"], r["timestamp"]) for r in rows] == [
        ("INNER", "ZONE_START", 20),
        ("INNER", "ZONE_END", 30),
        ("OUTER", "ZONE_START", 10),
        ("OUTER", "ZONE_END", 40),
    ]


@pytest.mark.parametrize(
    "entries",
    [
        [("ZONE_START", 1, 10), ("ZONE_START", 2, 20), ("ZONE_END", 2, 30)],
        [("ZONE_END", 1, 10)],
        [("ZONE_START", 1, 10), ("ZONE_END", 2, 20)],
    ],
    ids=["start_after_start", "end_without_start", "end_of_another_zone"],
)
def test_unpaired_zone_records_are_rejected(entries):
    with pytest.raises(  # allow-pytest.raises: no expect_error in LLK suite
        ValueError, match="buffer corruption"
    ):
        Profiler._parse_thread("unpack", _zone_words(entries), _ZONE_META)


def test_each_code_position_dumps_only_its_own_rows(tmp_path, monkeypatch):
    from helpers import llk_pytest_plugin as plugin

    monkeypatch.setattr(plugin, "_MODULE_REPORTS", {})
    for position, tile_cnt in (("p0", 4), ("p4", 8)):
        monkeypatch.setattr(
            TestConfig, "PERF_DATA_DIR", tmp_path / position, raising=False
        )
        (tmp_path / position).mkdir()
        frame = _build(_fake_formats())
        frame["tile_cnt"] = tile_cnt
        report = PerfReport()
        report.append(frame)
        plugin._dump_perf_report("perf_x", "gw0", report)

    for position, tile_cnt in (("p0", 4), ("p4", 8)):
        rows = pd.read_csv(tmp_path / position / "perf_x.gw0.csv")
        assert rows["tile_cnt"].tolist() == [tile_cnt] * len(rows)
