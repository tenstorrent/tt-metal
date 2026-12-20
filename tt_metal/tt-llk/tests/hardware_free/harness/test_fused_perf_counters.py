# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Hardware-free tests: the Quasar fused perf runner captures perf counters like the non-fused one.

Codegen (counter scopes on every thread, one per INIT and TILE_LOOP, the same sequence on all four), the launch plan
(one ELF variant and one set of launches per stage), the CSV output and the variant hash. The device is mocked.
The fuser modules pick their parser by CHIP_ARCH at import, so this runs only in the CHIP_ARCH=quasar pass.
"""

import os
import re
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pandas as pd
import pytest
from helpers.chip_architecture import ChipArchitecture
from helpers.llk_params import (
    PERF_RUN_TYPES_QUASAR,
    PERF_RUN_TYPES_QUASAR_4_TRISC,
    PerfRunType,
)
from helpers.metrics import export_counters
from helpers.perf.core import COUNT_INIT, COUNT_TILE_LOOP, combine_perf_reports
from helpers.perf.schema import LOOP_FACTOR_COLUMN, MARKER, TEST_NAME_COLUMN
from helpers.profiler import Profiler, ProfilerData
from helpers.test_config import BuildMode, TestConfig

pytestmark = pytest.mark.skipif(
    os.environ.get("CHIP_ARCH") != "quasar",
    reason="the fuser modules bind to CHIP_ARCH at import; run under CHIP_ARCH=quasar",
)

# Quasar runs the SFPU on TRISC3, so its fused perf runs also measure SFPU_ISOLATE.
RUN_TYPES = PERF_RUN_TYPES_QUASAR_4_TRISC[0]
NON_QUASAR_RUN_TYPES = PERF_RUN_TYPES_QUASAR[0]
ZONE_NAMES = ["INIT", "TILE_LOOP"]
BANKS = ["INSTRN_THREAD", "FPU", "TDMA_UNPACK", "TDMA_PACK"]
SESSION = "fc-session"

# (case file, number of operations)
CASES = [("fpu_elwadd", 1), ("conv_two_stage", 2), ("reconfigure", 3)]

OTHER_STAGE_SCOPE = r"perf_counter_rendezvous<PERF_RUN_TYPE>\s+perf_counter_other_stage"
COUNTER_SCOPE = re.compile(
    r'MEASURE_PERF_COUNTERS\("(INIT|TILE_LOOP)"\)|' + OTHER_STAGE_SCOPE + ";"
)
SCOPE_THEN_ZONE = re.compile(
    r'(MEASURE_PERF_COUNTERS\("(?:INIT|TILE_LOOP)"\)|' + OTHER_STAGE_SCOPE + r");?\s*"
    r'ZONE_SCOPED\("(\w+)"\)'
)
FIXED_ZONE_ID = {"INIT": 0, "TILE_LOOP": 1}


def load_case(name):
    from fuser.config_parser import FUSER_CONFIG_DIR
    from fuser.sweep import collect_fuser_cases

    cases = collect_fuser_cases([FUSER_CONFIG_DIR / f"{name}.yaml"])
    return next(iter(cases.values()))


@pytest.fixture
def sandbox(monkeypatch, tmp_path):
    from fuser import kernel_generator

    monkeypatch.setattr(TestConfig, "ARTEFACTS_DIR", tmp_path / "art", raising=False)
    monkeypatch.setattr(
        TestConfig, "PERF_DATA_DIR", tmp_path / "perf_data", raising=False
    )
    monkeypatch.setattr(TestConfig, "TENSIX_LOCATION", "0,0", raising=False)
    monkeypatch.setattr(TestConfig, "BUILD_MODE", BuildMode.DEFAULT, raising=False)
    monkeypatch.setattr(TestConfig, "ENABLE_PERF_COUNTERS", False)
    monkeypatch.setattr(TestConfig, "DUMP_PERF_COUNTERS", False)
    monkeypatch.setattr(
        kernel_generator, "format_cpp", lambda source, source_dir, cache_dir: source
    )
    return tmp_path


def generate(sandbox, config, run_type, counted_stage=1, profiler=True, counters=True):
    """The four thread sources (common section included) of one stage variant, written under the sandbox.

    counters is what run_perf_test sets for a counters-on build; a counters-off build keeps main's zones.
    """
    from fuser.kernel_generator import FusedKernelGenerator

    global_config = config.global_config
    global_config.regenerate_cpp = True
    global_config.profiler_enabled = profiler
    global_config.counters_enabled = counters
    global_config.perf_run_type = run_type
    global_config.counted_stage = counted_stage
    with mock.patch.dict(os.environ, {"LLK_HOME": str(sandbox)}):
        return FusedKernelGenerator(config).write_kernel(
            f"sources/fused_tests/{global_config.test_name}_{run_type.name}.cpp"
        )


def scope_sequence(source):
    """(zone id) of every counter scope, in source order; None for a stage's rendezvous-only scope."""
    ids = []
    for zone in COUNTER_SCOPE.findall(source):
        ids.append(FIXED_ZONE_ID[zone] if zone else None)
    return ids


def expected_sequence(stage_count, counted_stage):
    ids = []
    for stage in range(1, stage_count + 1):
        counted = stage == counted_stage
        ids += [0, 1] if counted else [None, None]
    return ids


@pytest.mark.parametrize("run_type", RUN_TYPES, ids=lambda rt: rt.name)
@pytest.mark.parametrize("name,stage_count", CASES)
def test_counter_scopes_match_on_all_four_threads(sandbox, name, stage_count, run_type):
    config = load_case(name)
    config.operand_registry.allocate_l1_addresses()
    assert len(config.pipeline) == stage_count

    for counted_stage in range(1, stage_count + 1):
        sources = generate(sandbox, config, run_type, counted_stage)
        expected = expected_sequence(stage_count, counted_stage)
        for thread, source in sources.items():
            assert scope_sequence(source) == expected, (thread, counted_stage)

        for thread in ("unpack", "math", "pack", "sfpu"):
            source = sources[thread]
            zones = SCOPE_THEN_ZONE.findall(source)
            # the scope opens its own zone: same id, same name, right before ZONE_SCOPED
            assert len(zones) == 2 * stage_count, thread
            assert [zone for _, zone in zones] == ZONE_NAMES * stage_count, thread
            for scope, zone in zones:
                if "MEASURE" in scope:
                    assert f'("{zone}")' in scope, (thread, scope, zone)
            assert source.count('ZONE_SCOPED("INIT")') == stage_count
            assert source.count('ZONE_SCOPED("TILE_LOOP")') == stage_count
            # UNINIT stays a plain zone
            assert len(re.findall(r'\{\s*ZONE_SCOPED\("UNINIT"\)', source)) == (
                stage_count
            )
            assert source.count("MEASURE_PERF_COUNTERS") == 2
            assert source.count("perf_counter_other_stage") == 2 * (stage_count - 1)


@pytest.mark.parametrize("run_type", RUN_TYPES, ids=lambda rt: rt.name)
def test_uncounted_stages_open_only_the_rendezvous_object(sandbox, run_type):
    config = load_case("reconfigure")
    config.operand_registry.allocate_l1_addresses()
    stage_count = len(config.pipeline)
    assert stage_count == 3

    for counted_stage in range(1, stage_count + 1):
        for thread, source in generate(
            sandbox, config, run_type, counted_stage
        ).items():
            assert "perf_counter_scoped" not in source, (thread, counted_stage)
            assert not re.search(r"perf_counter_other_stage\(", source), thread
            declared = re.findall(
                r"const llk_perf::perf_counter_rendezvous<PERF_RUN_TYPE> "
                r"perf_counter_other_stage;",
                source,
            )
            assert len(declared) == 2 * (stage_count - 1), (thread, counted_stage)


def counters_header_struct(name):
    """The body of one struct in counters.h, from its declaration to its closing brace."""
    text = (
        Path(__file__).resolve().parents[2] / "helpers/include/counters.h"
    ).read_text()
    start = text.index(f"struct {name}\n")
    body = text[start : text.index("\n};\n", start)]
    assert body, name
    return body


def test_rendezvous_object_has_no_counter_work():
    body = counters_header_struct("perf_counter_rendezvous")
    assert body.count("llk_barrier::rendezvous(") == 2
    assert "exit_barrier_for(RUN_TYPE)" in body
    for counter_work in (
        "read_",
        "freeze",
        "arm_",
        "counts(",
        "pending",
        "reader_here",
        "riscv",
    ):
        assert counter_work not in body, counter_work


@pytest.mark.parametrize("run_type", RUN_TYPES, ids=lambda rt: rt.name)
def test_common_section_has_counters_header_and_run_type(sandbox, run_type):
    config = load_case("conv_two_stage")
    config.operand_registry.allocate_l1_addresses()
    for source in generate(sandbox, config, run_type).values():
        common = source.split("#ifdef LLK_TRISC_")[0]
        assert '#include "counters.h"' in common
        assert common.index('#include "perf.h"') < common.index('#include "counters.h"')
        assert f"constexpr auto PERF_RUN_TYPE = PerfRunType::{run_type.name};" in common


@pytest.mark.parametrize("run_type", RUN_TYPES, ids=lambda rt: rt.name)
@pytest.mark.parametrize("name,stage_count", CASES)
def test_counters_off_build_has_main_zones_and_no_barrier(
    sandbox, name, stage_count, run_type
):
    """No counter scope means no rendezvous barrier at INIT and TILE_LOOP entry and exit: the zones are main's."""
    config = load_case(name)
    config.operand_registry.allocate_l1_addresses()
    assert len(config.pipeline) == stage_count

    off = generate(sandbox, config, run_type, counters=False)
    for thread, source in off.items():
        assert "perf_counter_" not in source, thread
        assert "MEASURE_PERF_COUNTERS" not in source, thread
        assert "counters.h" not in source, thread
        assert "PERF_RUN_TYPE" not in source, thread
        assert source.count('ZONE_SCOPED("INIT")') == stage_count, thread
        assert source.count('ZONE_SCOPED("TILE_LOOP")') == stage_count, thread

    # Counters-on adds the scopes and the common-section lines, and nothing else.
    on = generate(sandbox, config, run_type, counters=True)
    scope = re.compile(
        r'(MEASURE_PERF_COUNTERS\("\w+"\)|(?:const llk_perf::)?'
        + OTHER_STAGE_SCOPE
        + r");?\n"
    )
    common = re.compile(
        r'#include "counters.h"\n|constexpr auto PERF_RUN_TYPE = [^\n]*\n'
    )
    for thread, source in on.items():
        assert common.sub("", scope.sub("", source)) == off[thread], thread


def test_counters_enabled_follows_the_run(sandbox, monkeypatch):
    config = load_case("conv_two_stage")
    Device(config, monkeypatch)
    config.run_perf_test(PerfRunType.L1_TO_L1, 1, session_id=SESSION)
    assert config.global_config.counters_enabled is False
    monkeypatch.setattr(TestConfig, "ENABLE_PERF_COUNTERS", True)
    config.run_perf_test(PerfRunType.L1_TO_L1, 1, session_id=SESSION)
    assert config.global_config.counters_enabled is True


def test_functional_build_has_no_counter_scopes(sandbox):
    config = load_case("conv_two_stage")
    config.operand_registry.allocate_l1_addresses()
    sources = generate(sandbox, config, PerfRunType.L1_TO_L1, profiler=False)
    for source in sources.values():
        assert "perf_counter" not in source
        assert "MEASURE_PERF_COUNTERS" not in source
        assert "counters.h" not in source
        assert "PERF_RUN_TYPE" not in source
        assert "ZONE_SCOPED" not in source


def test_other_architectures_open_no_counter_scope(sandbox, monkeypatch):
    from fuser.l1_operation import L1Operation

    monkeypatch.setattr(TestConfig, "ENABLE_PERF_COUNTERS", True)
    for architecture in (ChipArchitecture.WORMHOLE, ChipArchitecture.BLACKHOLE):
        config = load_case("conv_two_stage")
        config.global_config.architecture = architecture
        Device(config, monkeypatch)
        config.run_perf_test(PerfRunType.L1_TO_L1, 1, session_id=SESSION)
        global_config = config.global_config
        assert global_config.counters_enabled is False
        global_config.counted_stage = 1
        global_config.loop_factor = 4
        init = L1Operation._zone(
            SimpleNamespace(stage_id=1), global_config, "INIT", "b();\n"
        )
        loop = L1Operation._zone_loop(
            SimpleNamespace(stage_id=1), global_config, "TILE_LOOP", "b();\n"
        )
        assert init == '{\nZONE_SCOPED("INIT")\nb();\nPROFILER_SYNC();\n}\n'
        assert "perf_counter" not in loop and "MEASURE_PERF_COUNTERS" not in loop


# --- run_perf_test with a mocked device ---------------------------------------------------------------------


DEVICES = {}


class Device:
    """Records builds, launches and readouts, and fakes the readout frames of the four Quasar banks."""

    def __init__(self, config, monkeypatch, banks=BANKS):
        self.config = config
        self.banks = banks
        self.builds = []
        self.launches = []
        self.readouts = []
        self.frames = {}
        # On the class, with the config found by id: an instance attribute would enter the variant hash.
        from fuser.fuser_config import FuserConfig

        DEVICES[id(config)] = self
        for method, handler in (
            ("generate_and_build_test", lambda device, config: device.build()),
            ("run_elf_files", lambda device, config: device.launch()),
            ("wait_for_tensix_operations_finished", lambda device, config: None),
        ):
            monkeypatch.setattr(
                FuserConfig,
                method,
                lambda config, handler=handler: handler(DEVICES[id(config)], config),
            )
        from fuser import fuser_config

        monkeypatch.setattr(fuser_config, "read_words_from_device", lambda *a, **k: [0])
        monkeypatch.setattr(
            "fuser.operand.OperandRegistry.write_inputs_to_l1", lambda *a, **k: None
        )
        monkeypatch.setattr(Profiler, "_get_meta", staticmethod(lambda *a: None))
        monkeypatch.setattr(
            Profiler,
            "_parse_buffers",
            staticmethod(lambda *a: SimpleNamespace(df=pd.DataFrame({"x": [0]}))),
        )
        monkeypatch.setattr(
            ProfilerData, "concat", staticmethod(lambda runs: len(runs))
        )
        for run_type in RUN_TYPES:
            monkeypatch.setitem(
                Profiler.STATS_FUNCTION, run_type, self.stats_of(run_type)
            )
        monkeypatch.setattr(TestConfig, "counted_zones_address", lambda: 0x1000)
        monkeypatch.setattr(fuser_config, "read_launch_counters", self.read)

    @staticmethod
    def stats_of(run_type):
        return lambda _data: pd.DataFrame(
            {
                MARKER: ["INIT", "TILE_LOOP", "UNINIT"],
                f"mean({run_type.name})": [1.0, 2.0, 3.0],
            }
        )

    def build(self):
        global_config = self.config.global_config
        self.builds.append(
            SimpleNamespace(
                stage=global_config.counted_stage,
                test_name=str(self.config.test_name),
                variant_id=self.config.variant_id,
                run_type=global_config.perf_run_type,
            )
        )

    def launch(self):
        self.launches.append(
            SimpleNamespace(
                stage=self.config.global_config.counted_stage,
                counted_zones=self.config.counted_zones,
                test_name=str(self.config.test_name),
                variant_id=self.config.variant_id,
            )
        )
        self.config.launch_token = len(self.launches)

    def read(
        self, counted_zones, launch_token, run_type, run_index, counters, families
    ):
        self.readouts.append(
            SimpleNamespace(
                stage=self.config.global_config.counted_stage,
                counted_zones=counted_zones,
                run_index=run_index,
                launch_token=launch_token,
                run_type=run_type,
            )
        )
        rows = []
        for zone, bit in (("ZONE_0", COUNT_INIT), ("ZONE_1", COUNT_TILE_LOOP)):
            if not counted_zones & bit:
                continue
            for bank in self.banks:
                for counter_id, counter in enumerate(("CNT_A", "CNT_B")):
                    rows.append(
                        {
                            "zone": zone,
                            "bank": bank,
                            "counter_name": counter,
                            "counter_id": counter_id,
                            "cycles": 100 + run_index,
                            "count": 10 * (counter_id + 1) + run_index,
                            "l1_mux": 0,
                        }
                    )
        frame = pd.DataFrame(rows)
        frame["run_index"] = run_index
        counters.append(frame)
        self.frames.setdefault(run_type, []).append(frame)


def run_all_run_types(config, device, run_count=1, run_types=RUN_TYPES):
    for run_type in run_types:
        config.run_perf_test(run_type, run_count, session_id=SESSION)


def variant_dir_name(case, run_type, stage):
    return f"{case}_{run_type.name}" + ("" if stage == 1 else f"_stage{stage}")


def test_counters_off_builds_one_variant_and_never_counts(sandbox, monkeypatch):
    config = load_case("conv_two_stage")
    device = Device(config, monkeypatch)
    run_all_run_types(config, device, run_count=2)

    assert [b.stage for b in device.builds] == [1] * len(RUN_TYPES)
    assert not any(re.search(r"_stage\d+\.cpp$", b.test_name) for b in device.builds)
    assert len(device.launches) == len(RUN_TYPES) * 2
    assert {launch.counted_zones for launch in device.launches} == {0}
    assert device.readouts == []

    perf_dir = sandbox / "perf_data"
    assert sorted(p.name for p in perf_dir.glob("*.csv")) == [
        "conv_two_stage_fused_test.master.csv",
        "conv_two_stage_fused_test.master.post.csv",
    ]
    master = pd.read_csv(perf_dir / "conv_two_stage_fused_test.master.csv")
    assert not [c for c in master.columns if c.endswith("_pct")]


@pytest.mark.parametrize("name,stage_count", CASES)
def test_counters_on_launch_plan(sandbox, monkeypatch, name, stage_count):
    monkeypatch.setattr(TestConfig, "ENABLE_PERF_COUNTERS", True)
    config = load_case(name)
    case = config.global_config.test_name
    device = Device(config, monkeypatch)
    run_count = 2
    config.run_perf_test(PerfRunType.L1_TO_L1, run_count, session_id=SESSION)

    plan = []
    for stage in range(1, stage_count + 1):
        base = (stage - 1) * run_count
        plan += [(stage, COUNT_TILE_LOOP, base + r) for r in range(run_count)]
        plan += [(stage, COUNT_INIT, base + r) for r in range(run_count)]
    assert [(r.stage, r.counted_zones, r.run_index) for r in device.readouts] == plan
    assert [(x.stage, x.counted_zones) for x in device.launches] == [
        (stage, zones) for stage, zones, _ in plan
    ]
    assert all(r.run_type == PerfRunType.L1_TO_L1 for r in device.readouts)
    assert [r.launch_token for r in device.readouts] == list(range(1, len(plan) + 1))

    assert [b.stage for b in device.builds] == list(range(1, stage_count + 1))
    assert [b.test_name for b in device.builds] == [
        f"sources/fused_tests/{variant_dir_name(case, PerfRunType.L1_TO_L1, stage)}.cpp"
        for stage in range(1, stage_count + 1)
    ]
    assert len({b.variant_id for b in device.builds}) == stage_count
    # each launch runs the variant its stage built
    built = {b.stage: (b.test_name, b.variant_id) for b in device.builds}
    assert all((x.test_name, x.variant_id) == built[x.stage] for x in device.launches)

    # the config is left on the stage-1 variant, counting nothing
    assert config.global_config.counted_stage == 1
    assert str(config.test_name) == built[1][0]
    assert config.variant_id == built[1][1]
    assert config.counted_zones == 0


def test_counters_on_producer_builds_every_stage_and_stops(sandbox, monkeypatch):
    monkeypatch.setattr(TestConfig, "ENABLE_PERF_COUNTERS", True)
    monkeypatch.setattr(TestConfig, "BUILD_MODE", BuildMode.PRODUCE)
    config = load_case("reconfigure")
    device = Device(config, monkeypatch)
    config.run_perf_test(PerfRunType.PACK_ISOLATE, 2, session_id=SESSION)
    assert [b.stage for b in device.builds] == [1, 2, 3]
    assert device.launches == []
    assert device.readouts == []


def test_counters_on_consumer_runs_variants_the_producer_hashed(sandbox, monkeypatch):
    monkeypatch.setattr(TestConfig, "ENABLE_PERF_COUNTERS", True)
    monkeypatch.setattr(TestConfig, "BUILD_MODE", BuildMode.PRODUCE)
    producer = load_case("conv_two_stage")
    produced = Device(producer, monkeypatch)
    producer.run_perf_test(PerfRunType.L1_TO_L1, 2, session_id=SESSION)

    monkeypatch.setattr(TestConfig, "BUILD_MODE", BuildMode.CONSUME)
    consumer = load_case("conv_two_stage")
    consumed = Device(consumer, monkeypatch)
    consumer.run_perf_test(PerfRunType.L1_TO_L1, 2, session_id=SESSION)
    assert consumed.builds == []
    assert {x.variant_id for x in consumed.launches} == {
        b.variant_id for b in produced.builds
    }


def counters_of(device, run_type):
    return pd.concat(device.frames[run_type], ignore_index=True)


@pytest.mark.parametrize("name,stage_count", [CASES[0], CASES[2]])
def test_counters_csv_columns_match_the_non_fused_export(
    sandbox, monkeypatch, name, stage_count
):
    monkeypatch.setattr(TestConfig, "ENABLE_PERF_COUNTERS", True)
    monkeypatch.setattr(TestConfig, "DUMP_PERF_COUNTERS", True)
    config = load_case(name)
    case = config.global_config.test_name
    banks = BANKS + ["L1_CLIENT"] if stage_count > 1 else BANKS
    device = Device(config, monkeypatch, banks=banks)
    run_count = 1
    run_all_run_types(config, device, run_count)

    perf_dir = sandbox / "perf_data"
    prefix = f"{case}_fused_test"
    merged = pd.read_csv(perf_dir / f"{prefix}.master.counters.csv")
    assert list(merged.columns[:3]) == [TEST_NAME_COLUMN, LOOP_FACTOR_COLUMN, MARKER]
    assert merged[MARKER].tolist() == ZONE_NAMES
    assert (merged[TEST_NAME_COLUMN] == case).all()
    assert (merged[LOOP_FACTOR_COLUMN] == config.global_config.loop_factor).all()

    parts_dir = next((perf_dir / "fuser" / SESSION).iterdir())
    expected_columns = []
    for run_type in RUN_TYPES:
        expected = export_counters(
            counters_of(device, run_type), run_type.name, ZONE_NAMES
        )
        part = pd.read_csv(parts_dir / f"{run_type.name}.counters.csv")
        assert list(part.columns) == list(expected.columns)
        expected_columns += [c for c in expected.columns if c != MARKER]
        for bank in banks:
            assert [
                c
                for c in part.columns
                if c.startswith(f"{run_type.name}_") and f"{bank}.CNT_A" in c
            ]
            if run_count == 1 and stage_count == 1:
                assert f"{run_type.name}_{bank}.CNT_A" in part.columns
                assert f"{run_type.name}_{bank}.CNT_A.cycles" in part.columns
    assert list(merged.columns[3:]) == expected_columns
    assert len(set(merged.columns)) == len(merged.columns)

    master = pd.read_csv(perf_dir / f"{prefix}.master.csv")
    for run_type in RUN_TYPES:
        assert [
            c
            for c in master.columns
            if c.startswith(f"{run_type.name}_") and "fpu_utilization_pct" in c
        ]
        assert f"mean({run_type.name})" in master.columns
    assert set(master[MARKER]) == {"INIT", "TILE_LOOP", "UNINIT"}


def test_counters_csv_waits_for_every_run_type(sandbox, monkeypatch):
    monkeypatch.setattr(TestConfig, "ENABLE_PERF_COUNTERS", True)
    monkeypatch.setattr(TestConfig, "DUMP_PERF_COUNTERS", True)
    config = load_case("fpu_elwadd")
    Device(config, monkeypatch)
    for run_type in RUN_TYPES[:-1]:
        config.run_perf_test(run_type, 1, session_id=SESSION)
    assert not list((sandbox / "perf_data").glob("*.csv"))
    config.run_perf_test(RUN_TYPES[-1], 1, session_id=SESSION)
    names = sorted(p.name for p in (sandbox / "perf_data").glob("*.csv"))
    assert any(n.endswith(".counters.csv") for n in names)
    assert any(n.endswith(".master.csv") for n in names)


def test_combine_publishes_the_fused_counters_csv(sandbox, monkeypatch):
    """combine_perf_reports publishes only the *.gw* and *.master* CSVs."""
    monkeypatch.setattr(TestConfig, "ENABLE_PERF_COUNTERS", True)
    monkeypatch.setattr(TestConfig, "DUMP_PERF_COUNTERS", True)
    monkeypatch.setattr(TestConfig, "LLK_ROOT", sandbox / "root")
    monkeypatch.setenv("PERF_RUN_TAG", "fc-run")
    config = load_case("fpu_elwadd")
    Device(config, monkeypatch)
    run_all_run_types(config, None)
    combine_perf_reports()

    prefix = f"{config.global_config.test_name}_fused_test"
    published = sandbox / "root" / "perf_data" / "runs" / "fc-run" / prefix
    assert sorted(p.name for p in published.glob("*.csv")) == sorted(
        f"{prefix}{suffix}" for suffix in (".csv", ".post.csv", ".counters.csv")
    )
    assert not list((sandbox / "perf_data").glob("*.csv"))


def test_run_type_without_counters_part_still_writes_the_timing_master(
    sandbox, monkeypatch
):
    """A run type that writes no counters part must not take the timing master.csv with it, and says so."""
    from fuser import fuser_config
    from helpers.logger import logger

    monkeypatch.setattr(TestConfig, "ENABLE_PERF_COUNTERS", True)
    monkeypatch.setattr(TestConfig, "DUMP_PERF_COUNTERS", True)
    config = load_case("fpu_elwadd")
    device = Device(config, monkeypatch)
    silent = RUN_TYPES[-1]

    def read(counted_zones, launch_token, run_type, run_index, counters, families):
        if run_type != silent:
            device.read(
                counted_zones, launch_token, run_type, run_index, counters, families
            )

    monkeypatch.setattr(fuser_config, "read_launch_counters", read)
    messages = []
    sink = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    try:
        run_all_run_types(config, device)
    finally:
        logger.remove(sink)

    perf_dir = sandbox / "perf_data"
    prefix = f"{config.global_config.test_name}_fused_test"
    names = sorted(p.name for p in perf_dir.glob("*.csv"))
    assert names == [f"{prefix}.master.csv", f"{prefix}.master.post.csv"]
    master = pd.read_csv(perf_dir / f"{prefix}.master.csv")
    for run_type in RUN_TYPES:
        assert f"mean({run_type.name})" in master.columns
    assert any(f"{silent.name}.counters.csv" in message for message in messages)


def test_counters_without_dump_write_metrics_but_no_counters_csv(sandbox, monkeypatch):
    monkeypatch.setattr(TestConfig, "ENABLE_PERF_COUNTERS", True)
    config = load_case("fpu_elwadd")
    Device(config, monkeypatch)
    run_all_run_types(config, None)
    perf_dir = sandbox / "perf_data"
    assert not list(perf_dir.glob("*.counters.csv"))
    master = pd.read_csv(perf_dir / "fpu_elwadd__tiles_1x32_fused_test.master.csv")
    assert "L1_TO_L1_fpu_utilization_pct" in master.columns


# --- variant hash -------------------------------------------------------------------------------------------


def test_variant_hash_is_mains_and_counters_key_it(sandbox, monkeypatch):
    from fuser.fuser_config import FuserConfig

    # The counters reach the hash through main's TestConfig.generate_variant_hash, with no fuser override.
    assert FuserConfig.generate_variant_hash is TestConfig.generate_variant_hash

    config = load_case("conv_two_stage")
    config.test_name = "sources/fused_tests/conv_two_stage_L1_TO_L1.cpp"

    config.generate_variant_hash()
    off = config.variant_id

    monkeypatch.setattr(TestConfig, "ENABLE_PERF_COUNTERS", True)
    config.generate_variant_hash()
    on = config.variant_id
    assert on != off
    assert TestConfig._perf_counters_suffix()

    # the counters configuration itself is keyed, not just the flag
    with monkeypatch.context() as other:
        other.setattr(TestConfig, "_perf_counters_suffix", staticmethod(lambda: "x"))
        config.generate_variant_hash()
        assert config.variant_id not in (off, on)

    # the counted stage reaches the hash through the stage's test name
    monkeypatch.setattr(TestConfig, "ENABLE_PERF_COUNTERS", False)
    config.test_name = "sources/fused_tests/conv_two_stage_L1_TO_L1_stage2.cpp"
    config.generate_variant_hash()
    assert config.variant_id != off


def test_variant_hash_ignores_launch_state(sandbox, monkeypatch):
    config = load_case("conv_two_stage")
    config.test_name = "sources/fused_tests/conv_two_stage_L1_TO_L1.cpp"
    for counters in (False, True):
        monkeypatch.setattr(TestConfig, "ENABLE_PERF_COUNTERS", counters)
        for attribute in ("counted_zones", "launch_token"):
            if hasattr(config, attribute):
                delattr(config, attribute)
        config.generate_variant_hash()
        fresh = config.variant_id
        config.counted_zones = COUNT_INIT
        config.launch_token = 7
        config.generate_variant_hash()
        assert config.variant_id == fresh


# --- Quasar-only counters and the operand L1 bound -----------------------------------------------------------


@pytest.mark.parametrize(
    "architecture", [ChipArchitecture.WORMHOLE, ChipArchitecture.BLACKHOLE]
)
def test_counters_flag_changes_nothing_off_quasar(sandbox, monkeypatch, architecture):
    monkeypatch.setattr(TestConfig, "ENABLE_PERF_COUNTERS", True)
    monkeypatch.setattr(TestConfig, "DUMP_PERF_COUNTERS", True)
    config = load_case("conv_two_stage")
    config.global_config.architecture = architecture
    device = Device(config, monkeypatch)
    run_all_run_types(config, device, run_count=2, run_types=NON_QUASAR_RUN_TYPES)

    assert [b.stage for b in device.builds] == [1] * len(NON_QUASAR_RUN_TYPES)
    assert {x.counted_zones for x in device.launches} == {0}
    assert device.readouts == []
    # the timing report is still written: no counters part is waited for
    assert sorted(p.name for p in (sandbox / "perf_data").glob("*.csv")) == [
        "conv_two_stage_fused_test.master.csv",
        "conv_two_stage_fused_test.master.post.csv",
    ]


def size_operands(monkeypatch, config, last_end):
    """Every operand gets the same size, so the last one ends at last_end."""
    from fuser.operand import Operand, OperandRegistry

    size = (last_end - OperandRegistry.DEFAULT_L1_START_ADDRESS) // len(
        config.operand_registry.operands
    )
    monkeypatch.setattr(Operand, "calculate_l1_size", lambda operand: size)
    return OperandRegistry.DEFAULT_L1_START_ADDRESS + size * len(
        config.operand_registry.operands
    )


@pytest.mark.parametrize("counters", [False, True])
def test_operands_stay_below_the_counters_region(sandbox, monkeypatch, counters):
    monkeypatch.setattr(TestConfig, "ENABLE_PERF_COUNTERS", counters)
    config = load_case("conv_two_stage")
    Device(config, monkeypatch)
    # Inside the operand space the registry allows, but over the counters region.
    size_operands(monkeypatch, config, TestConfig.PERF_COUNTERS_BASE_ADDR + 0x400)
    with pytest.raises(  # allow-pytest.raises: no expect_error fixture in LLK suite
        ValueError, match="not enough space"
    ):
        config.run_perf_test(PerfRunType.L1_TO_L1, 1, session_id=SESSION)


def test_operands_ending_at_the_counters_region_fit(sandbox, monkeypatch):
    config = load_case("conv_two_stage")
    Device(config, monkeypatch)
    end = size_operands(monkeypatch, config, TestConfig.PERF_COUNTERS_BASE_ADDR)
    assert end <= TestConfig.PERF_COUNTERS_BASE_ADDR
    config.run_perf_test(PerfRunType.L1_TO_L1, 1, session_id=SESSION)
