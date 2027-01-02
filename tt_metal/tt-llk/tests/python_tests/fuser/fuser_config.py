# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import re
import shutil
from dataclasses import dataclass, field
from functools import reduce
from hashlib import sha256
from typing import List

import pandas as pd
import pytest
from filelock import FileLock
from helpers.chip_architecture import ChipArchitecture
from helpers.llk_params import (
    PERF_RUN_TYPES_QUASAR,
    PERF_RUN_TYPES_QUASAR_4_TRISC,
    DestAccumulation,
    PerfRunType,
)
from helpers.logger import logger
from helpers.metrics import compute_metrics, export_counters, export_metrics
from helpers.perf.core import (
    COUNT_INIT,
    COUNT_TILE_LOOP,
    INIT_MARKER,
    TILE_LOOP_MARKER,
    PerfReport,
    read_launch_counters,
)
from helpers.perf.schema import LOOP_FACTOR_COLUMN, MARKER, TEST_NAME_COLUMN
from helpers.profiler import Profiler, ProfilerData
from helpers.test_config import (
    BuildMode,
    CoverageBuild,
    ProfilerBuild,
    StimuliMode,
    TestConfig,
)
from ttexalens.tt_exalens_lib import read_words_from_device

from .l1_operation import L1Operation
from .operand import OperandRegistry
from .pipeline_plan import PlannedBlock


@dataclass
class GlobalConfig:
    test_name: str = "fused_test"
    architecture: ChipArchitecture = None
    dest_acc: DestAccumulation = DestAccumulation.No
    regenerate_cpp: bool = False
    profiler_enabled: bool = False
    perf_run_type: PerfRunType = None
    loop_factor: int = 16
    quasar_use_dvalid: bool = False
    quasar_unpack_to_dest: bool = field(default=False, init=False)
    skip_for_perf: bool = False
    counted_stage: int = 1
    # Set by run_perf_test: the build opens counter scopes. Counters-off builds are generated as on main.
    counters_enabled: bool = False

    @property
    def skip_unpack_init(self) -> bool:
        return self.perf_run_type in (
            PerfRunType.PACK_ISOLATE,
            PerfRunType.MATH_ISOLATE,
            PerfRunType.SFPU_ISOLATE,
        )

    @property
    def uses_unpack_to_dest_sync(self) -> bool:
        return self.quasar_unpack_to_dest and not self.skip_unpack_init

    @property
    def uses_unpack_to_dest_pack_sync(self) -> bool:
        return self.uses_unpack_to_dest_sync and not self.skip_sync

    @property
    def sfpu_on_trisc3(self) -> bool:
        return self.architecture == ChipArchitecture.QUASAR

    @property
    def skip_math_init(self) -> bool:
        return self.perf_run_type in (
            PerfRunType.UNPACK_ISOLATE,
            PerfRunType.PACK_ISOLATE,
            PerfRunType.SFPU_ISOLATE,
        )

    @property
    def skip_sfpu(self) -> bool:
        if self.sfpu_on_trisc3:
            return self.skip_sync and self.perf_run_type != PerfRunType.SFPU_ISOLATE
        return self.skip_math_init

    @property
    def skip_sync(self) -> bool:
        return self.perf_run_type in (
            PerfRunType.MATH_ISOLATE,
            PerfRunType.UNPACK_ISOLATE,
            PerfRunType.PACK_ISOLATE,
            PerfRunType.SFPU_ISOLATE,
        )


class FuserConfig(TestConfig):
    """Runtime configuration built from a validated, planned pipeline."""

    pipeline: List[L1Operation]
    pipeline_plans: List[List[PlannedBlock]]
    global_config: GlobalConfig
    operand_registry: OperandRegistry

    def __init__(
        self,
        pipeline: List[L1Operation],
        global_config: GlobalConfig,
        operand_registry: OperandRegistry,
        pipeline_plans: List[List[PlannedBlock]],
    ):
        super().__init__(test_name="", skip_build_header=True)

        self.pipeline = pipeline
        self.pipeline_plans = pipeline_plans
        self.global_config = global_config
        self.operand_registry = operand_registry
        self._kernel_sources = None

    # The test hash keys code shift, asserts, counters and search dirs; these fields are keyed below or not compiled.
    VARIANT_HASH_SKIP = (
        "runtime_arguments_struct",
        "pipeline",
        "pipeline_plans",
        "global_config",
        "operand_registry",
        "_kernel_sources",
    )

    def _variant_hash_inputs(self):
        from .kernel_generator import format_state

        # The perf kernel compiles the loop count in.
        inputs = [f"loop_factor={self.global_config.loop_factor}"]
        # The generated sources depend on the formatter, so a warm artifacts dir must not reuse the other state's variant.
        inputs.append(format_state())
        return inputs

    def generate_and_build_test(self):
        from .kernel_generator import FusedKernelGenerator

        code_generator = FusedKernelGenerator(self)
        self._kernel_sources = code_generator.write_kernel(self.test_name)
        self.build_elfs()

    def _path_free(self, options):
        """The compile options with the build and checkout roots replaced by placeholders."""
        tags = {root: tag for tag, roots in self.path_roots().items() for root in roots}
        # Longest first: the alternation takes the first root that matches, and one root can hold another.
        roots = re.compile(
            "|".join(map(re.escape, sorted(tags, key=len, reverse=True)))
        )
        return [roots.sub(lambda match: tags[match.group()], arg) for arg in options]

    def _compile_kernel_part(self, name, compile_command, source):
        if (
            self.global_config.architecture != ChipArchitecture.QUASAR
            or not self._kernel_sources
            or not self.skip_build_header
            or self.coverage_build == CoverageBuild.Yes
            or "-save-temps=obj" in self.OPTIONS_ALL
        ):
            return super()._compile_kernel_part(name, compile_command, source)

        variant_dir = self.ARTEFACTS_DIR / self.test_name / self.variant_id
        options = [arg for arg in compile_command[:-2] if arg != f"-I{variant_dir}"]
        kernel = self._kernel_sources[name]
        source_include = self._kernel_source_include()
        expanded_source = source.replace(source_include, kernel)
        key = sha256(
            repr((self._path_free(options), expanded_source)).encode()
        ).hexdigest()
        cache_dir = self.ARTEFACTS_DIR / "fused-kernels" / key
        # __FILE__ (profiler zone ids) and DWARF must not carry the build root or the key, which hashes host paths.
        file_maps = [
            f"-ffile-prefix-map={root}/=fused-kernels/"
            for root in sorted({str(cache_dir), str(cache_dir.resolve())})
        ]
        source_at = options.index("-x")
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached_elf = cache_dir / "kernel.elf"
        done = cache_dir / ".build_complete"

        with FileLock(cache_dir / "build.lock"):
            if not done.exists():
                kernel_path = cache_dir / "kernel.cpp"
                kernel_path.write_text(kernel)
                cached_source = source.replace(
                    source_include, f'#include "{kernel_path}"\n'
                )
                super()._compile_kernel_part(
                    name,
                    [*options[:source_at], *file_maps, *options[source_at:]]
                    + ["-o", str(cached_elf)],
                    cached_source,
                )
                done.touch()

        shutil.copyfile(cached_elf, compile_command[-1])

    def run_perf_test(
        self, run_type: PerfRunType, run_count: int = 2, *, session_id: str
    ):
        """Build or measure one perf mode and join its results into the session report."""

        from .kernel_generator import FUSED_TESTS_DIR

        if self.global_config.skip_for_perf:
            pytest.skip(f"'{self.global_config.test_name}' opts out of perf runs")

        self.global_config.profiler_enabled = True
        self.profiler_build = ProfilerBuild.Yes

        self.global_config.perf_run_type = run_type
        counters = (
            TestConfig.ENABLE_PERF_COUNTERS
            and self.global_config.architecture == ChipArchitecture.QUASAR
        )
        self.global_config.counters_enabled = bool(counters)
        stages = range(1, len(self.pipeline) + 1) if counters else [1]

        def select_stage(stage):
            suffix = "" if stage == 1 else f"_stage{stage}"
            self.global_config.counted_stage = stage
            self.test_name = (
                FUSED_TESTS_DIR
                / f"{self.global_config.test_name}_{run_type.name}{suffix}.cpp"
            )
            self.generate_variant_hash()

        # The counters region starts where the operand space ends.
        self.operand_registry.allocate_l1_addresses(
            end_address=TestConfig.PERF_COUNTERS_BASE_ADDR
        )

        if self.BUILD_MODE in [BuildMode.PRODUCE, BuildMode.DEFAULT]:
            for stage in stages:
                select_stage(stage)
                self.generate_and_build_test()
        if self.BUILD_MODE == BuildMode.PRODUCE:
            return

        # Once per case: the isolated runs that follow keep what L1_TO_L1 wrote and packed.
        if run_type == PerfRunType.L1_TO_L1:
            self.operand_registry.write_inputs_to_l1(self.TENSIX_LOCATION)

        logger.info("Running perf test for run type: {}", run_type.name)
        counter_results = []
        family_results = []

        def read_launch(run_index):
            read_launch_counters(
                self.counted_zones,
                self.launch_token,
                run_type,
                run_index,
                counter_results,
                family_results,
            )

        def count_launches(counted_zones, first_run_index):
            self.counted_zones = counted_zones
            for run in range(run_count):
                self.run_elf_files()
                self.wait_for_tensix_operations_finished()
                read_launch(first_run_index + run)

        select_stage(1)
        # INIT's readout would sit between INIT and TILE_LOOP, so the timing launches count TILE_LOOP only.
        self.counted_zones = COUNT_TILE_LOOP if counters else 0
        runs = []
        for run_index in range(run_count):
            self.run_elf_files()
            self.wait_for_tensix_operations_finished()

            meta = Profiler._get_meta(self.test_name, self.variant_id)
            buffer_data = [
                read_words_from_device(
                    self.TENSIX_LOCATION,
                    addr,
                    word_count=self.THREAD_PERFORMANCE_DATA_BUFFER_LENGTH,
                )
                for addr in self.THREAD_PERFORMANCE_DATA_BUFFER
            ]
            profiler_data = Profiler._parse_buffers(buffer_data, meta)
            profiler_data.df["run_index"] = run_index
            runs.append(profiler_data)
            if counters:
                read_launch(run_index)

        if counters:
            # INIT counts in launches of its own; their timing is not used.
            count_launches(COUNT_INIT, first_run_index=0)
            # One run index per stage occurrence: the metrics average over stages x runs like the timing.
            for stage in stages[1:]:
                select_stage(stage)
                first_run_index = (stage - 1) * run_count
                count_launches(COUNT_TILE_LOOP, first_run_index)
                count_launches(COUNT_INIT, first_run_index)
            select_stage(1)
        self.counted_zones = 0

        result = Profiler.STATS_FUNCTION[run_type](ProfilerData.concat(runs))
        zone_names = [INIT_MARKER, TILE_LOOP_MARKER]
        counters_df = None
        if counter_results:
            all_counters = pd.concat(counter_results, ignore_index=True)
            metrics = export_metrics(
                compute_metrics(all_counters), run_type.name, zone_names
            )
            if not metrics.empty:
                result = result.merge(metrics, on=MARKER, how="outer", validate="1:1")
            if TestConfig.DUMP_PERF_COUNTERS:
                counters_df = export_counters(
                    pd.concat([all_counters, *family_results], ignore_index=True),
                    run_type.name,
                    zone_names,
                )

        test_name = self.global_config.test_name
        case_key = sha256(test_name.encode()).hexdigest()
        parts_dir = self.PERF_DATA_DIR / "fuser" / session_id / case_key
        parts_dir.mkdir(parents=True, exist_ok=True)
        run_types = (
            PERF_RUN_TYPES_QUASAR_4_TRISC
            if self.global_config.sfpu_on_trisc3
            else PERF_RUN_TYPES_QUASAR
        )
        parts = [parts_dir / f"{mode.name}.csv" for mode in run_types[0]]
        counter_parts = [
            parts_dir / f"{mode.name}.counters.csv" for mode in run_types[0]
        ]
        # ttsim has no counter readout, so no run type writes a counters part there.
        dump_counters = (
            counters
            and TestConfig.DUMP_PERF_COUNTERS
            and TestConfig.counted_zones_address() is not None
        )
        report_lock = FileLock(parts_dir / "report.lock")

        with report_lock:
            result.to_csv(parts_dir / f"{run_type.name}.csv", index=False)
            if counters_df is not None and not counters_df.empty:
                counters_df.to_csv(
                    parts_dir / f"{run_type.name}.counters.csv", index=False
                )
            if not all(path.exists() for path in parts):
                return
            # Every run type writes its timing part and then its counters part under this lock, so once all timing parts
            # exist, a counters part that is missing is one a run type never writes. The timing master is written either way.
            missing_counters = [
                path.name
                for path in counter_parts
                if dump_counters and not path.exists()
            ]
            if missing_counters:
                logger.warning(
                    "No counters part from {}: writing the timing master.csv of '{}' without the counters master",
                    ", ".join(missing_counters),
                    test_name,
                )
            all_results = [
                pd.read_csv(path, float_precision="round_trip") for path in parts
            ]
            all_counter_results = (
                [
                    pd.read_csv(path, float_precision="round_trip")
                    for path in counter_parts
                ]
                if dump_counters and not missing_counters
                else []
            )

        def merge_on_marker(frames):
            return reduce(
                lambda left, right: pd.merge(
                    left, right, on=MARKER, how="outer", validate="1:1"
                ),
                frames,
            )

        results = merge_on_marker(all_results)
        results[TEST_NAME_COLUMN] = test_name
        results[LOOP_FACTOR_COLUMN] = self.global_config.loop_factor
        if all_counter_results:
            # The sweep columns precede the marker in every counters CSV.
            counter_results_merged = merge_on_marker(all_counter_results)
            counter_results_merged.insert(0, TEST_NAME_COLUMN, test_name)
            counter_results_merged.insert(
                1, LOOP_FACTOR_COLUMN, self.global_config.loop_factor
            )
        perf_report = PerfReport()
        perf_report.append(results)
        logger.info("Perf results:\n{}", results)

        # A stable shard name keeps the output independent of worker scheduling.
        csv_prefix = f"{test_name.replace('/', '_')}_fused_test"
        with report_lock:
            perf_report.dump_csv(f"{csv_prefix}.master.csv")
            perf_report.post_process()
            perf_report.dump_csv(f"{csv_prefix}.master.post.csv")
            if all_counter_results:
                counter_report = PerfReport()
                counter_report.append(counter_results_merged)
                counter_report.dump_csv(f"{csv_prefix}.master.counters.csv")

    def run_regular_test(self):
        """Run functional test: generate, build, write inputs to L1, execute kernel, read outputs and verify against golden."""

        from .golden_check import GoldenCheck
        from .kernel_generator import FUSED_TESTS_DIR

        if self.STIMULI_MODE == StimuliMode.GENERATE_ONLY:
            pytest.skip(self.SKIP_JUST_FOR_STIMULI_MARKER)

        self.test_name = FUSED_TESTS_DIR / f"{self.global_config.test_name}.cpp"

        self.generate_variant_hash()

        self.operand_registry.allocate_l1_addresses()

        if self.BUILD_MODE in [BuildMode.PRODUCE, BuildMode.DEFAULT]:
            self.generate_and_build_test()

        if self.BUILD_MODE == BuildMode.PRODUCE:
            pytest.skip(self.SKIP_JUST_FOR_COMPILE_MARKER)

        self.operand_registry.write_inputs_to_l1(self.TENSIX_LOCATION)

        self.run_elf_files()
        self.wait_for_tensix_operations_finished()
        self.operand_registry.read_outputs_from_l1(self.TENSIX_LOCATION)
        golden = GoldenCheck()
        assert golden.check_pipeline(self)
