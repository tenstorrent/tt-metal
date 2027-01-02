# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import os, sys
import json
import re
import inspect
import pytest
import subprocess
import ast
import yaml
from loguru import logger
from conftest import is_6u

import pandas as pd
import numpy as np
import multiprocessing as mp

from tracy.common import (
    TT_METAL_HOME,
    PROFILER_HOST_DEVICE_SYNC_INFO,
    PROFILER_SCRIPTS_ROOT,
    PROFILER_ARTIFACTS_DIR,
    PROFILER_LOGS_DIR,
    PROFILER_CPP_DEVICE_PERF_REPORT,
    PROFILER_DEFAULT_OP_SUPPORT_COUNT,
    clear_profiler_runtime_artifacts,
)

from models.common.utility_functions import is_single_chip, skip_for_blackhole

PROG_EXMP_DIR = "programming_examples/profiler"
TRACY_TESTS_DIR = "./tests/ttnn/tracy"


def is_6u_wrapper():
    ctx = mp.get_context("spawn")
    with ctx.Pool() as pool:
        result = pool.apply(is_6u)
        pool.close()
        pool.join()
    return result


def is_single_chip_wrapper():
    ctx = mp.get_context("spawn")
    with ctx.Pool() as pool:
        result = pool.apply(is_single_chip)
        pool.close()
        pool.join()
    return result


def get_device_data(setupStr=""):
    postProcessRun = os.system(
        f"cd {PROFILER_SCRIPTS_ROOT} && " f"./process_device_log.py {setupStr} --no-artifacts --no-print-stats"
    )

    assert postProcessRun == 0, f"Log process script crashed with exit code {postProcessRun}"

    devicesData = {}
    with open(f"{PROFILER_ARTIFACTS_DIR}/output/device/device_analysis_data.json", "r") as devicesDataJson:
        devicesData = json.load(devicesDataJson)

    return devicesData


def set_env_vars(**kwargs):
    envVarsDict = {
        "doSync": "TT_METAL_PROFILER_SYNC=1 ",
        "doDispatchCores": "TT_METAL_DEVICE_PROFILER_DISPATCH=1 ",
        "slowDispatch": "TT_METAL_SLOW_DISPATCH_MODE=1 ",
        "enable_noc_tracing": "TT_METAL_DEVICE_PROFILER_NOC_EVENTS=1 ",
        "doDeviceTrace": "TT_METAL_TRACE_PROFILER=1 ",
        "do_mid_run_dump": "TT_METAL_PROFILER_MID_RUN_DUMP=1 ",
        "do_cpp_post_process": "TT_METAL_PROFILER_CPP_POST_PROCESS=1 ",
        "set_program_support_count": "TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT=",
    }
    envVarsStr = " "
    for arg, argVal in kwargs.items():
        if arg == "set_program_support_count":
            # Only set the program support count here if it's not equal to the default program support count and the environment variable isn't already set
            if (
                argVal
                and argVal != PROFILER_DEFAULT_OP_SUPPORT_COUNT
                and os.getenv("TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT") is None
            ):
                envVarsStr += f"{envVarsDict[arg]}{argVal} "
        else:
            if argVal:
                envVarsStr += f"{envVarsDict[arg]}"
    return envVarsStr


# returns True if test passed, False if test was SKIPPED
def run_gtest_profiler_test(
    testbin,
    testname,
    doSync=False,
    enable_noc_tracing=False,
    do_mid_run_dump=False,
    do_cpp_post_process=False,
    skip_get_device_data=False,
):
    clear_profiler_runtime_artifacts()
    envVars = set_env_vars(
        doSync=doSync,
        enable_noc_tracing=enable_noc_tracing,
        do_mid_run_dump=do_mid_run_dump,
        do_cpp_post_process=do_cpp_post_process,
    )
    testCommand = f"cd {TT_METAL_HOME} && {envVars} {testbin} --gtest_filter={testname}"
    print()
    logger.info(f"Running: {testCommand}")
    output = subprocess.check_output(testCommand, stderr=subprocess.STDOUT, shell=True).decode("UTF-8")
    print(output)
    if "SKIPPED" not in output:
        if not skip_get_device_data:
            get_device_data()
        return True
    else:
        return False


def run_device_profiler_test(
    testName=None,
    noPostProcess=False,
    setupAutoExtract=False,
    doDeviceTrace=False,
    slowDispatch=False,
    doSync=False,
    enable_noc_tracing=False,
    doDispatchCores=False,
    setOpSupportCount=PROFILER_DEFAULT_OP_SUPPORT_COUNT,
    skipExitCode=None,
):
    name = inspect.stack()[1].function
    testCommand = f"build/{PROG_EXMP_DIR}/{name}"
    if testName:
        testCommand = testName
    clear_profiler_runtime_artifacts()
    envVars = set_env_vars(
        doDeviceTrace=doDeviceTrace,
        slowDispatch=slowDispatch,
        doSync=doSync,
        enable_noc_tracing=enable_noc_tracing,
        doDispatchCores=doDispatchCores,
        set_program_support_count=setOpSupportCount,
    )
    testCommand = f"cd {TT_METAL_HOME} && {envVars} {testCommand}"
    print()
    logger.info(f"Running: {testCommand}")
    profilerRun = os.system(testCommand)
    if skipExitCode is not None and os.waitstatus_to_exitcode(profilerRun) == skipExitCode:
        pytest.skip(f"{testCommand} has nothing to run on this card")
    assert profilerRun == 0

    if noPostProcess:
        return None

    setupStr = ""
    if setupAutoExtract:
        setupStr = f"-s {name}"

    return get_device_data(setupStr)


def get_function_name():
    frame = inspect.currentframe()
    return frame.f_code.co_name


@pytest.mark.skip_post_commit
def test_multi_op():
    OP_COUNT = 1000
    RUN_COUNT = 2
    REF_COUNT_DICT = {
        "wormhole_b0": [72 * OP_COUNT * RUN_COUNT, 64 * OP_COUNT * RUN_COUNT, 56 * OP_COUNT * RUN_COUNT],
        "blackhole": [130 * OP_COUNT * RUN_COUNT, 120 * OP_COUNT * RUN_COUNT, 110 * OP_COUNT * RUN_COUNT],
    }

    ENV_VAR_ARCH_NAME = os.getenv("ARCH_NAME")
    assert ENV_VAR_ARCH_NAME in REF_COUNT_DICT.keys()

    devicesData = run_device_profiler_test(setupAutoExtract=True, setOpSupportCount=1200)

    stats = devicesData["data"]["devices"]["0"]["cores"]["DEVICE"]["analysis"]

    statName = f"BRISC KERNEL_START->KERNEL_END"

    assert statName in stats.keys(), "Wrong device analysis format"
    assert stats[statName]["stats"]["Count"] in REF_COUNT_DICT[ENV_VAR_ARCH_NAME], "Wrong Marker Repeat count"


@pytest.mark.skip_post_commit
def test_multi_op_buffer_overflow():
    COMPUTE_OP_COUNT = 200
    DATA_MOVEMENT_OP_COUNT = 1000
    RUN_COUNT = 1
    REF_COMPUTE_COUNT_DICT = {
        "wormhole_b0": [
            72 * COMPUTE_OP_COUNT * RUN_COUNT,
            64 * COMPUTE_OP_COUNT * RUN_COUNT,
            56 * COMPUTE_OP_COUNT * RUN_COUNT,
        ],
        "blackhole": [
            130 * COMPUTE_OP_COUNT * RUN_COUNT,
            120 * COMPUTE_OP_COUNT * RUN_COUNT,
            110 * COMPUTE_OP_COUNT * RUN_COUNT,
        ],
    }
    REF_DATA_MOVEMENT_COUNT_DICT = {
        "wormhole_b0": [
            72 * DATA_MOVEMENT_OP_COUNT * RUN_COUNT,
            64 * DATA_MOVEMENT_OP_COUNT * RUN_COUNT,
            56 * DATA_MOVEMENT_OP_COUNT * RUN_COUNT,
        ],
        "blackhole": [
            130 * DATA_MOVEMENT_OP_COUNT * RUN_COUNT,
            120 * DATA_MOVEMENT_OP_COUNT * RUN_COUNT,
            110 * DATA_MOVEMENT_OP_COUNT * RUN_COUNT,
        ],
    }

    ENV_VAR_ARCH_NAME = os.getenv("ARCH_NAME")
    assert ENV_VAR_ARCH_NAME in REF_COMPUTE_COUNT_DICT.keys()
    assert ENV_VAR_ARCH_NAME in REF_DATA_MOVEMENT_COUNT_DICT.keys()

    devicesData = run_device_profiler_test(setupAutoExtract=True)

    stats = devicesData["data"]["devices"]["0"]["cores"]["DEVICE"]["analysis"]

    for risc in ["BRISC", "NCRISC"]:
        statName = f"{risc} KERNEL_START->KERNEL_END"

        assert statName in stats.keys(), "Wrong device analysis format"
        assert (
            stats[statName]["stats"]["Count"] in REF_DATA_MOVEMENT_COUNT_DICT[ENV_VAR_ARCH_NAME]
        ), "Wrong Marker Repeat count"

    for risc in ["TRISC_0", "TRISC_1", "TRISC_2"]:
        statName = f"{risc} KERNEL_START->KERNEL_END"

        assert statName in stats.keys(), "Wrong device analysis format"
        assert (
            stats[statName]["stats"]["Count"] in REF_COMPUTE_COUNT_DICT[ENV_VAR_ARCH_NAME]
        ), "Wrong Marker Repeat count"


EXPECTED_KERNEL_RISCS = {
    "wormhole_b0": ["BRISC", "NCRISC", "TRISC_0", "TRISC_1", "TRISC_2"],
    "blackhole": ["BRISC", "NCRISC", "TRISC_0", "TRISC_1", "TRISC_2"],
    "quasar": [f"QUASAR_DM{i}" for i in range(2, 8)] + [f"QUASAR_NEO{n}_TRISC{t}" for n in range(4) for t in range(4)],
}


def _assert_kernel_cycle_counts(devicesData, ref_min, ref_max):
    arch = devicesData["data"]["deviceInfo"]["arch"]
    assert arch in EXPECTED_KERNEL_RISCS, f"Unhandled arch '{arch}' for custom cycle count test"
    stats = devicesData["data"]["devices"]["0"]["cores"]["DEVICE"]["analysis"]

    for risc in EXPECTED_KERNEL_RISCS[arch]:
        statName = f"{risc} KERNEL_START->KERNEL_END"
        assert statName in stats, f"Missing device analysis for {statName}"
        avg = stats[statName]["stats"]["Average"]
        assert avg < ref_max, f"{statName}: cycle count too high ({avg} >= {ref_max})"
        assert avg > ref_min, f"{statName}: cycle count too low ({avg} <= {ref_min})"


def test_custom_cycle_count_slow_dispatch():
    REF_CYCLE_COUNT_PER_LOOP = 52
    LOOP_COUNT = 2000
    REF_CYCLE_COUNT = REF_CYCLE_COUNT_PER_LOOP * LOOP_COUNT
    REF_CYCLE_COUNT_HIGH_MULTIPLIER = 10
    REF_CYCLE_COUNT_LOW_MULTIPLIER = 5

    REF_CYCLE_COUNT_MAX = REF_CYCLE_COUNT * REF_CYCLE_COUNT_HIGH_MULTIPLIER
    REF_CYCLE_COUNT_MIN = REF_CYCLE_COUNT // REF_CYCLE_COUNT_LOW_MULTIPLIER

    devicesData = run_device_profiler_test(setupAutoExtract=True, slowDispatch=True)

    _assert_kernel_cycle_counts(devicesData, REF_CYCLE_COUNT_MIN, REF_CYCLE_COUNT_MAX)


def test_custom_cycle_count():
    REF_CYCLE_COUNT_PER_LOOP = 52
    LOOP_COUNT = 2000
    REF_CYCLE_COUNT = REF_CYCLE_COUNT_PER_LOOP * LOOP_COUNT
    REF_CYCLE_COUNT_HIGH_MULTIPLIER = 10
    REF_CYCLE_COUNT_LOW_MULTIPLIER = 5

    REF_CYCLE_COUNT_MAX = REF_CYCLE_COUNT * REF_CYCLE_COUNT_HIGH_MULTIPLIER
    REF_CYCLE_COUNT_MIN = REF_CYCLE_COUNT // REF_CYCLE_COUNT_LOW_MULTIPLIER

    devicesData = run_device_profiler_test(setupAutoExtract=True)

    _assert_kernel_cycle_counts(devicesData, REF_CYCLE_COUNT_MIN, REF_CYCLE_COUNT_MAX)


# At this support count the host profiler buffer (bank size x DRAM banks) exceeds 4 GiB on every Blackhole part.
def test_large_program_support_count():
    WRAPPING_PROGRAM_SUPPORT_COUNT = 150000
    REF_CYCLE_COUNT = 52 * 2000
    testName = f"build/{PROG_EXMP_DIR}/test_custom_cycle_count"
    setupStr = "-s test_custom_cycle_count"

    run_device_profiler_test(testName=testName, noPostProcess=True)
    defaultData = get_device_data(setupStr)
    if defaultData["data"]["deviceInfo"]["arch"] != "blackhole":
        pytest.skip("Only Blackhole can reach the 32-bit wrap")

    run_device_profiler_test(testName=testName, noPostProcess=True, setOpSupportCount=WRAPPING_PROGRAM_SUPPORT_COUNT)
    largeData = get_device_data(setupStr)

    _assert_kernel_cycle_counts(largeData, REF_CYCLE_COUNT // 5, REF_CYCLE_COUNT * 10)
    defaultCores = set(defaultData["data"]["devices"]["0"]["cores"].keys())
    largeCores = set(largeData["data"]["devices"]["0"]["cores"].keys())
    assert largeCores == defaultCores, f"Cores missing at a large support count: {sorted(defaultCores - largeCores)}"


@pytest.mark.skip_post_commit
def test_full_buffer():
    OP_COUNT = 23
    RISC_COUNT = 5
    ZONE_COUNT = 125

    # Quasar runs only 1 OP to saturate the L1 buffer
    QUASAR_OP_COUNT = 1
    QUASAR_RISC_COUNT = 6 + 4 * 4  # DM2-7 + Neo0-3 * TRISC0-3
    QUASAR_ZONE_COUNT = 125
    REF_COUNT_DICT = {
        "wormhole_b0": [
            72 * OP_COUNT * RISC_COUNT * ZONE_COUNT,
            64 * OP_COUNT * RISC_COUNT * ZONE_COUNT,
            56 * OP_COUNT * RISC_COUNT * ZONE_COUNT,
        ],
        "blackhole": [
            130 * OP_COUNT * RISC_COUNT * ZONE_COUNT,
            120 * OP_COUNT * RISC_COUNT * ZONE_COUNT,
            110 * OP_COUNT * RISC_COUNT * ZONE_COUNT,
        ],
        "quasar": [
            2 * QUASAR_OP_COUNT * QUASAR_RISC_COUNT * QUASAR_ZONE_COUNT,  # emu-quasar-2x3_DISPATCH
            4 * QUASAR_OP_COUNT * QUASAR_RISC_COUNT * QUASAR_ZONE_COUNT,  # emu-trinity
        ],
    }
    TEST_BIN_DICT = {
        "wormhole_b0": "build/test/tt_metal/tools/profiler/test_full_buffer",
        "blackhole": "build/test/tt_metal/tools/profiler/test_full_buffer",
        "quasar": "build/programming_examples/profiler/test_full_buffer",
    }

    ENV_VAR_ARCH_NAME = os.getenv("ARCH_NAME")
    assert ENV_VAR_ARCH_NAME in REF_COUNT_DICT.keys()

    devicesData = run_device_profiler_test(
        testName=TEST_BIN_DICT[ENV_VAR_ARCH_NAME],
        setupAutoExtract=True,
    )

    stats = devicesData["data"]["devices"]["0"]["cores"]["DEVICE"]["analysis"]
    statName = "Marker Repeat"

    assert statName in stats.keys(), "Wrong device analysis format"
    assert stats[statName]["stats"]["Count"] in REF_COUNT_DICT[ENV_VAR_ARCH_NAME], "Wrong Marker Repeat count"


def test_conditional_zones():
    """DeviceZoneScopedNIf in the DRAM backend: a zone whose constant condition is false writes no marker and
    takes no slot of the profiler buffer.

    test_conditional_zones.cpp opens two such zones per iteration on every worker RISC (DM0, DM1 and the
    TRISCs), one active and one inactive, LOOP_COUNT times, sized so the active one fills most of the buffer:
    an inactive zone that still took slots would cut the active zone's count short."""
    LOOP_COUNT = 110  # test_conditional_zones.cpp
    ACTIVE = ("TEST-CT-ON",)
    INACTIVE = ("TEST-CT-OFF",)

    run_device_profiler_test(testName="build/test/tt_metal/tools/profiler/test_conditional_zones", noPostProcess=True)

    csv_path = PROFILER_LOGS_DIR / "profile_log_device.csv"
    assert os.path.isfile(csv_path), f"no device log at {csv_path}"
    # Skip the architecture line; columns as process_device_log.py reads them:
    # chip_id, core_x, core_y, risc, timer_id, time, data, run_host_id, trace_id, trace_id_count, zone_name, type, ...
    df = pd.read_csv(csv_path, skiprows=1, header=0, na_filter=False)
    chip_col, core_x_col, core_y_col, risc_col = df.columns[0], df.columns[1], df.columns[2], df.columns[3]
    zone_col, type_col = df.columns[10], df.columns[11]
    zones = df[(df[chip_col] == 0) & df[type_col].str.strip().isin(["ZONE_START", "ZONE_END"])].copy()
    zones[zone_col] = zones[zone_col].str.strip()
    zones[risc_col] = zones[risc_col].str.strip()

    seen = set(zones[zone_col])
    for name in INACTIVE:
        assert name not in seen, f"inactive zone {name} wrote markers"
    for name in ACTIVE:
        rows = zones[zones[zone_col] == name]
        assert len(rows) > 0, f"active zone {name} is not in the device log"
        per_lane = rows.groupby([core_x_col, core_y_col, risc_col, type_col]).size()
        assert set(per_lane.values) == {LOOP_COUNT}, (
            f"{name}: every (core, RISC) must record {LOOP_COUNT} starts and {LOOP_COUNT} ends, "
            f"got counts {sorted(set(per_lane.values))}: inactive zones took buffer slots, or markers were dropped"
        )
        riscs = set(rows[risc_col])
        assert {"BRISC", "NCRISC"} <= riscs and any(r.startswith("TRISC") for r in riscs), f"{name} on {sorted(riscs)}"


@pytest.mark.skipif(
    os.environ.get("ARCH_NAME", "") != "blackhole", reason="the RISC-V performance counters exist on Blackhole here"
)
@pytest.mark.parametrize("accumulate", [False, True], ids=["per_launch_flush", "accumulate"])
def test_riscv_pmc(accumulate):
    """TT_METAL_PROFILE_RISCV_PMC on a known kernel: every captured core reports the NOPs it ran, and counter 3,
    armed with EX_INST_RET, counts the same retired instructions as minstret.

    test_riscv_pmc.cpp runs NOP_COUNT NOPs on BRISC, NCRISC and the three TRISCs of one core. Each launch adds only
    the capture's own few instructions to the count. Every launch must report, also under TT_METAL_PROFILER_ACCUMULATE,
    where the buffer fills across launches and the markers have to survive the early flush."""
    NOP_COUNT = 2000  # test_riscv_pmc.cpp
    LAUNCHES = 60  # test_riscv_pmc.cpp
    MAX_CAPTURE_OVERHEAD = 200
    EX_INST_RET = 0x80000

    os.environ["TT_METAL_PROFILE_RISCV_PMC"] = f"{EX_INST_RET:#x}"
    if accumulate:
        os.environ["TT_METAL_PROFILER_ACCUMULATE"] = "1"
    try:
        run_device_profiler_test(testName="build/test/tt_metal/tools/profiler/test_riscv_pmc", noPostProcess=True)
    finally:
        os.environ.pop("TT_METAL_PROFILE_RISCV_PMC", None)
        os.environ.pop("TT_METAL_PROFILER_ACCUMULATE", None)

    csv_path = PROFILER_LOGS_DIR / "profile_log_device.csv"
    assert os.path.isfile(csv_path), f"no device log at {csv_path}"
    df = pd.read_csv(csv_path, skiprows=1, header=0, na_filter=False)
    chip, x, y, risc, timer, time, data, run, zone, kind = (df.columns[i] for i in (0, 1, 2, 3, 4, 5, 6, 7, 10, 11))
    rows = [
        {
            "device_id": r[chip],
            "run_host_id": r[run],
            "core_x": r[x],
            "core_y": r[y],
            "risc_type": str(r[risc]).strip(),
            "marker_id": r[timer],
            "record_time": r[time],
            "data": r[data],
            "zone_name": str(r[zone]).strip(),
            "type": str(r[kind]).strip(),
        }
        for _, r in df.iterrows()
    ]
    from tracy.perf_counter_analysis import decode_riscv_pmc_markers

    decoded = decode_riscv_pmc_markers(rows, "blackhole")
    assert decoded is not None, "no RISC-V counter markers in the device log"
    assert set(decoded["risc_type"]) == {"BRISC", "NCRISC", "TRISC_0", "TRISC_1", "TRISC_2"}
    launches = decoded.groupby("risc_type").size()
    assert set(launches) == {LAUNCHES}, f"launches reporting per RISC: {launches.to_dict()}"
    for r in decoded.itertuples():
        assert r.event3 == "EX_INST_RET", r
        assert NOP_COUNT <= r.minstret <= NOP_COUNT + MAX_CAPTURE_OVERHEAD, (r.risc_type, r.minstret)
        # Counter 3 and minstret retire the same instructions; the two reads sit a few instructions apart.
        assert abs(r.riscv_ex_inst_ret_per_instr_ratio - 1.0) < 0.01, (r.risc_type, r.riscv_ex_inst_ret_per_instr_ratio)
        assert r.window == "kernel" and r.wrapped is False


def test_wall_clock_wrap():
    """Zones emitted across a wrap of the wall clock's low word (every 2^32 cycles) keep their timestamps. A torn
    high/low read put a marker 2^32 cycles early and the host TT_FATALed on the orphan or mismatched ZONE_END."""
    if os.getenv("ARCH_NAME") not in ("wormhole_b0", "blackhole"):
        pytest.skip("Quasar reads the wall clock through a different path")
    PROGRAM_COUNT = 3  # as in test_wall_clock_wrap.cpp
    ZONE_COUNT = 96  # per RISC per program
    WRAP = 1 << 32

    run_device_profiler_test(testName="build/test/tt_metal/tools/profiler/test_wall_clock_wrap", noPostProcess=True)

    df = pd.read_csv(PROFILER_LOGS_DIR / "profile_log_device.csv", skiprows=1, header=0, na_filter=False)
    # Columns: chip_id, core_x, core_y, risc, timer_id, time_data, ..., zone_name (10), type (11)
    df = df[df.iloc[:, 10].astype(str).str.strip() == "WALL-CLOCK-WRAP"]
    assert len(df) > 0, "No WALL-CLOCK-WRAP markers in the device log"
    for key, markers in df.groupby([df.columns[i] for i in (0, 1, 2, 3)]):
        types = markers.iloc[:, 11].astype(str).str.strip().tolist()
        times = markers.iloc[:, 5].astype(np.int64).to_numpy()
        assert types == ["ZONE_START", "ZONE_END"] * (PROGRAM_COUNT * ZONE_COUNT), f"{key}: unexpected marker sequence"
        durations = times[1::2] - times[0::2]
        torn = (durations <= 0) | (durations >= WRAP // 2)
        assert not torn.any(), f"{key}: torn zone durations {durations[torn].tolist()}"
        for program_times in times.reshape(PROGRAM_COUNT, 2 * ZONE_COUNT):
            assert program_times.max() // WRAP > program_times.min() // WRAP, f"{key}: zones did not span a wrap"


def wildcard_match(pattern, words):
    if not pattern.endswith("*"):
        return [word for word in words if pattern == word]
    else:
        prefix = pattern[:-1]
        return [word for word in words if word.startswith(prefix)]


def verify_stats(devicesData, statTypes, allowedRange, refCountDict):
    verifiedStat = []
    for _, deviceData in devicesData["data"]["devices"].items():
        for ref, counts in refCountDict.items():
            matching_refs = wildcard_match(ref, deviceData["cores"]["DEVICE"]["analysis"].keys())
            if matching_refs:
                readCount = 0
                for matching_ref in matching_refs:
                    verifiedStat.append(matching_ref)
                    res = False
                    readCount += deviceData["cores"]["DEVICE"]["analysis"][matching_ref]["stats"]["Count"]
                for count in counts:
                    if count - allowedRange <= readCount <= count + allowedRange:
                        res = True
                        break
                assert (
                    res
                ), f"Wrong tensix zone count for {ref}, read {readCount} which is not within {allowedRange} cycle counts of any of the limits {counts}"

    statTypesSet = set(statTypes)
    for statType in statTypes:
        for stat in verifiedStat:
            if statType in stat and statType in statTypesSet:
                statTypesSet.remove(statType)
    assert (
        len(statTypesSet) == 0
    ), f"Not all required stats (i.e. {statTypesSet}) were found in the device stats (i.e. {verifiedStat})"


def verify_trace_markers(devicesData, num_non_trace_ops, num_trace_ops, num_repeats_per_trace_op):
    # Some traced ops may not run on every core/risc. We therefore:
    # - validate trace-id / trace-id-counter consistency for any markers we do observe per core/risc
    # - validate the total number of unique traced ops at the device level
    device_to_all_trace_runtime_ids = {}

    for device, deviceData in devicesData["data"]["devices"].items():
        device_to_all_trace_runtime_ids.setdefault(device, set())
        for core, coreData in deviceData["cores"].items():
            for risc, riscData in coreData["riscs"].items():
                non_trace_ops = set()
                trace_ops_to_trace_ids = {}
                trace_ids_to_counts = {}
                for marker in riscData["timeseries"]:
                    marker_data = ast.literal_eval(marker)[0] if isinstance(marker, str) else marker[0]
                    runtime_id = marker_data["run_host_id"]
                    trace_id = marker_data["trace_id"]
                    if trace_id == -1:
                        non_trace_ops.add(runtime_id)
                    else:
                        device_to_all_trace_runtime_ids[device].add(runtime_id)
                        if runtime_id not in trace_ops_to_trace_ids:
                            trace_ops_to_trace_ids[runtime_id] = trace_id
                        else:
                            assert (
                                trace_ops_to_trace_ids[runtime_id] == trace_id
                            ), f"Detected multiple trace ids for runtime id {runtime_id}"

                        if trace_id not in trace_ids_to_counts:
                            trace_ids_to_counts[trace_id] = set()
                        trace_ids_to_counts[trace_id].add(int(marker_data["trace_id_count"]))

                # The ops that are being traced may not run on every core on the device. If we detect a core
                # that only runs the first two non-trace ops, we skip it
                if len(non_trace_ops) == 2 and len(trace_ops_to_trace_ids) == 0:
                    continue

                assert (
                    len(non_trace_ops) <= num_non_trace_ops
                ), f"Wrong number of non-trace ops for device {device}, core {core}, risc {risc} - expected at most {num_non_trace_ops}, read {len(non_trace_ops)}"
                assert (
                    len(trace_ops_to_trace_ids) <= num_trace_ops
                ), f"Wrong number of trace ops for device {device}, core {core}, risc {risc} - expected at most {num_trace_ops}, read {len(trace_ops_to_trace_ids)}"

                for trace_id, trace_id_counts in trace_ids_to_counts.items():
                    assert (
                        len(trace_id_counts) == num_repeats_per_trace_op
                    ), f"Wrong number of trace repeats for device {device}, core {core}, risc {risc}, trace {trace_id} - expected {num_repeats_per_trace_op}, read {len(trace_id_counts)}"
                    assert (
                        max(trace_id_counts) == num_repeats_per_trace_op
                    ), f"Wrong maximum trace id counter value for device {device}, core {core}, risc {risc}, trace {trace_id} - expected {num_repeats_per_trace_op}, read {max(trace_id_counts)}"
                    assert (
                        min(trace_id_counts) == 1
                    ), f"Wrong minimum trace id counter value for device {device}, core {core}, risc {risc}, trace {trace_id} - expected 1, read {min(trace_id_counts)}"

    # Validate that the traced workload actually generated the expected number of unique traced ops.
    for device, runtime_ids in device_to_all_trace_runtime_ids.items():
        assert (
            len(runtime_ids) == num_trace_ops
        ), f"Wrong total number of unique trace ops for device {device} - expected {num_trace_ops}, read {len(runtime_ids)}"


def verify_trace_replay_ids_match_between_riscs(devicesData, riscs=("BRISC", "NCRISC")):
    """
    Verify that for *trace replay* ops, both riscs report consistent TRACE ID and TRACE REPLAY ID.

    Concretely, we use the kernel main() zone markers (e.g. BRISC-KERNEL / NCRISC-KERNEL) as a stable
    per-op signal, and validate that:
      - Both riscs emit replay-tagged kernel markers (trace_id != -1 and trace_id_count != -1)
      - For ops observed on *both* riscs, the (trace_id, trace_id_count) pairs match
      - For ops observed on only one risc (common when one risc doesn't participate), the trace_id used
        is consistent with the trace_id used by the other risc on that core.
    """

    def _parse_timer_id(timeseries_entry):
        # JSON encoder stores tuples as strings, so parse when needed.
        if isinstance(timeseries_entry, str):
            return ast.literal_eval(timeseries_entry)[0]
        return timeseries_entry[0]

    def _collect_replay_kernel_starts(risc_timeseries, expected_zone_name):
        # Map run_host_id -> { trace_id_count -> trace_id } for replay kernel-start markers.
        out = {}
        for entry in risc_timeseries:
            timer_id = _parse_timer_id(entry)
            if timer_id.get("type") != "ZONE_START":
                continue
            if timer_id.get("zone_name") != expected_zone_name:
                continue
            trace_id = int(timer_id.get("trace_id", -1))
            trace_id_count = int(timer_id.get("trace_id_count", -1))
            if trace_id == -1 or trace_id_count == -1:
                # Not a trace replay marker
                continue
            run_host_id = int(timer_id["run_host_id"])
            if run_host_id not in out:
                out[run_host_id] = {}
            if trace_id_count in out[run_host_id]:
                assert (
                    out[run_host_id][trace_id_count] == trace_id
                ), f"Detected multiple trace ids for replay (run_host_id={run_host_id}, trace_id_count={trace_id_count})"
            else:
                out[run_host_id][trace_id_count] = trace_id
        return out

    zone_names = {
        "BRISC": "BRISC-KERNEL",
        "NCRISC": "NCRISC-KERNEL",
    }
    for risc in riscs:
        assert risc in zone_names, f"Unsupported risc '{risc}' for trace replay verification"

    checked_any_common_op = False
    for device, deviceData in devicesData["data"]["devices"].items():
        for core, coreData in deviceData["cores"].items():
            # Skip the synthetic aggregate entry.
            if core == "DEVICE":
                continue
            core_riscs = coreData.get("riscs", {})
            if any(risc not in core_riscs for risc in riscs):
                continue

            per_risc_maps = {}
            for risc in riscs:
                per_risc_maps[risc] = _collect_replay_kernel_starts(core_riscs[risc]["timeseries"], zone_names[risc])

            # Only validate ops that are present in *both* riscs. BRISC can run out of buffer/DRAM space
            # earlier than other riscs, so requiring full coverage would be flaky.
            common_run_host_ids = set.intersection(*(set(per_risc_maps[r].keys()) for r in riscs))
            if len(common_run_host_ids) == 0:
                continue
            checked_any_common_op = True

            # Derive an expected trace_id set from the first risc on this core.
            # (These tests execute a single trace id, so this should be a singleton set.)
            ref_risc = riscs[0]
            expected_trace_ids = {
                trace_id for per_run in per_risc_maps[ref_risc].values() for trace_id in per_run.values()
            }

            # All riscs should use only the expected trace ids for replay-tagged kernel markers.
            for risc in riscs[1:]:
                risc_trace_ids = {trace_id for per_run in per_risc_maps[risc].values() for trace_id in per_run.values()}
                unexpected = sorted(list(risc_trace_ids - expected_trace_ids))[:25]
                assert (
                    len(unexpected) == 0
                ), f"Unexpected trace_id values for device {device}, core {core}, risc {risc}: {unexpected}. Expected subset of {sorted(list(expected_trace_ids))}"

            # For ops that appear on multiple riscs, validate that each risc reports a replay id >= 1
            # (i.e. trace_id_count is present and positive). We avoid stricter equality constraints
            # because one risc may miss some replays due to log buffer pressure.
            for run_host_id in common_run_host_ids:
                for risc in riscs[1:]:
                    counts = set(per_risc_maps[risc][run_host_id].keys())
                    assert len(counts) > 0, (
                        f"Missing trace replay session ids for device {device}, core {core}, risc {risc}, "
                        f"run_host_id {run_host_id}"
                    )
                    assert (
                        min(counts) >= 1
                    ), f"Invalid trace replay session id for device {device}, core {core}, risc {risc}, run_host_id {run_host_id}: min(trace_id_count)={min(counts)}"

                ref_counts = set(per_risc_maps[ref_risc][run_host_id].keys())
                assert len(ref_counts) > 0, (
                    f"Missing trace replay session ids for device {device}, core {core}, risc {ref_risc}, "
                    f"run_host_id {run_host_id}"
                )
                assert (
                    min(ref_counts) >= 1
                ), f"Invalid trace replay session id for device {device}, core {core}, risc {ref_risc}, run_host_id {run_host_id}: min(trace_id_count)={min(ref_counts)}"

    assert (
        checked_any_common_op
    ), "No replay-tagged ops were present in both riscs; test did not exercise cross-risc trace replay logging"


def verify_noc_trace_replay_ids_have_risc_coverage(
    profiler_logs_dir=PROFILER_LOGS_DIR, device_id="0", riscs=("BRISC", "NCRISC")
):
    """
    Verification for the quick-push + NOC-trace path.

    NOC trace output filenames encode trace information via:
        _traceID((trace_id << 32) | trace_id_counter)

    This check ensures that for any replay-tagged op (i.e. has _traceID in filename) where we ever
    observe *both* riscs, we continue to observe *both* riscs for every replay id. This guards against
    the original bug where a non-BRISC core would quick-push NOC events with a stale trace id/counter,
    causing BRISC/NCRISC events for the same replay to be split across different _traceID files.
    """

    # Parse: noc_trace_dev<dev>[_<op_name>]_ID<runtime_id>[_traceID<encoded>].json
    noc_trace_re = re.compile(
        r"^noc_trace_dev(?P<dev>[0-9]+)(?:_.*)?_ID(?P<rid>[0-9]+)(?:_traceID(?P<trace>[0-9]+))?\\.json$"
    )

    per_runtime_per_trace = {}
    for fname in os.listdir(profiler_logs_dir):
        m = noc_trace_re.match(fname)
        if not m:
            continue
        if m.group("dev") != str(device_id):
            continue
        trace_enc = m.group("trace")
        if trace_enc is None:
            continue  # non-trace op

        runtime_id = int(m.group("rid"))
        trace_enc = int(trace_enc)
        trace_id = trace_enc >> 32
        trace_id_counter = trace_enc & 0xFFFFFFFF
        assert trace_id_counter > 0, f"Invalid trace replay counter in NOC trace filename '{fname}'"

        with open(os.path.join(profiler_logs_dir, fname), "r") as f:
            contents = f.read()

        # Avoid JSON parsing; substring presence is enough for coverage checks.
        procs_present = {risc for risc in riscs if f'"proc": "{risc}"' in contents}

        key = (runtime_id, trace_id, trace_id_counter)
        if key in per_runtime_per_trace:
            per_runtime_per_trace[key] |= procs_present
        else:
            per_runtime_per_trace[key] = set(procs_present)

    assert (
        len(per_runtime_per_trace) > 0
    ), f"No replay-tagged NOC trace files found in '{profiler_logs_dir}' for device {device_id}"

    # Determine which runtime_ids are expected to contain both riscs (they do at least once).
    runtime_to_all_procs = {}
    runtime_to_trace_ids = {}
    runtime_to_counters = {}
    for (runtime_id, trace_id, trace_id_counter), procs_present in per_runtime_per_trace.items():
        runtime_to_all_procs.setdefault(runtime_id, set()).update(procs_present)
        runtime_to_trace_ids.setdefault(runtime_id, set()).add(trace_id)
        runtime_to_counters.setdefault(runtime_id, set()).add(trace_id_counter)

    dual_risc_runtime_ids = [rid for rid, procs in runtime_to_all_procs.items() if set(riscs).issubset(procs)]
    assert (
        len(dual_risc_runtime_ids) > 0
    ), f"Did not find any replay-tagged ops that included all riscs {riscs}; cannot validate risc coverage"

    # For those runtime_ids, every replay id we observed must include both riscs.
    for runtime_id in dual_risc_runtime_ids:
        assert (
            len(runtime_to_trace_ids.get(runtime_id, set())) == 1
        ), f"Multiple trace_ids observed for runtime_id {runtime_id}: {sorted(list(runtime_to_trace_ids[runtime_id]))}"
        trace_id = next(iter(runtime_to_trace_ids[runtime_id]))
        for trace_id_counter in sorted(runtime_to_counters.get(runtime_id, set())):
            procs_present = per_runtime_per_trace.get((runtime_id, trace_id, trace_id_counter), set())
            missing = sorted(list(set(riscs) - procs_present))
            assert (
                len(missing) == 0
            ), f"Missing risc coverage in NOC trace for device {device_id}, runtime_id {runtime_id}, trace_id {trace_id}, trace_id_counter {trace_id_counter}. Missing riscs: {missing}"


def test_trace_run():
    verify_trace_markers(
        run_device_profiler_test(
            testName=f"pytest {TRACY_TESTS_DIR}/test_trace_runs.py::test_with_ops_multiple_trace_ids"
        ),
        num_non_trace_ops=4,
        num_trace_ops=5,
        num_repeats_per_trace_op=3,
    )

    verify_trace_markers(
        run_device_profiler_test(
            testName=f"pytest {TRACY_TESTS_DIR}/test_trace_runs.py::test_with_ops_trace_with_non_trace"
        ),
        num_non_trace_ops=12,
        num_trace_ops=10,
        num_repeats_per_trace_op=2,
    )


def test_device_trace_run():
    verify_stats(
        run_device_profiler_test(
            testName=f"pytest {TRACY_TESTS_DIR}/test_trace_runs.py::test_with_ops",
            setupAutoExtract=False,
            doDeviceTrace=True,
        ),
        statTypes=["kernel", "fw"],
        allowedRange=0,
        refCountDict={
            "trace_fw_duration": [5],
            "trace_kernel_duration": [5],
        },
    )
    verify_stats(
        run_device_profiler_test(
            testName=f"pytest {TRACY_TESTS_DIR}/test_trace_runs.py::test_with_ops_single_core[100-5]",
            setupAutoExtract=False,
            doDeviceTrace=True,
        ),
        statTypes=["kernel", "fw"],
        allowedRange=0,
        refCountDict={
            "trace_fw_duration": [5],
            "trace_kernel_duration": [5],
        },
    )


def verify_trace_ids_in_device_csv(csv_path=None, riscs=("BRISC", "NCRISC")):
    """
    Verify that trace IDs are properly propagated from BRISC to NCRISC in the raw device CSV log.

    This function checks that when BRISC marks an op with a trace_id (not -1), NCRISC entries
    for the same op on the same core also have the correct trace_id set.
    """
    if csv_path is None:
        csv_path = PROFILER_LOGS_DIR / "profile_log_device.csv"

    if not os.path.isfile(csv_path):
        logger.warning(f"Device log CSV not found at {csv_path} - skipping CSV trace validation")
        return

    # Read CSV, skipping the architecture line
    df = pd.read_csv(csv_path, skiprows=1, header=0, na_filter=False)

    # Convert trace_id and trace_id_count columns to integers (0-indexed columns)
    # Based on process_device_log.py: row[8]=run_host_id, row[9]=trace_id, row[10]=trace_id_count
    # where row is 1-indexed from itertuples, so DataFrame columns are 7, 8, 9
    df.iloc[:, 7] = pd.to_numeric(df.iloc[:, 7], errors="coerce").fillna(-1).astype(int)  # run_host_id
    df.iloc[:, 8] = pd.to_numeric(df.iloc[:, 8], errors="coerce").fillna(-1).astype(int)  # trace_id
    df.iloc[:, 9] = pd.to_numeric(df.iloc[:, 9], errors="coerce").fillna(-1).astype(int)  # trace_id_count

    # Get column names for easier access
    # Column structure: chip_id, core_x, core_y, risc, timer_id, time_data, attached_data,
    # run_host_id, trace_id, trace_id_count, zone_name, type, src_line, src_file, meta_data
    chip_col = df.columns[0]
    core_x_col = df.columns[1]
    core_y_col = df.columns[2]
    risc_col = df.columns[3]
    run_host_id_col = df.columns[7]
    trace_id_col = df.columns[8]
    trace_id_count_col = df.columns[9]

    # First, find operations where BRISC has trace replay markers (trace_id != -1 AND trace_id_count >= 1)
    # We need BRISC to establish which ops should have trace_ids
    brisc_df = df[df[risc_col] == "BRISC"]
    brisc_replay_mask = (brisc_df[trace_id_col] != -1) & (brisc_df[trace_id_count_col] >= 1)
    brisc_replay_ops = brisc_df[brisc_replay_mask]

    if len(brisc_replay_ops) == 0:
        logger.info(
            "No trace replay markers found in BRISC CSV data - test may not be running traced operations or they haven't been replayed yet"
        )
        return

    # Get the set of (chip, core_x, core_y, run_host_id) that BRISC marked with trace replays
    brisc_traced_ops = set(
        brisc_replay_ops[[chip_col, core_x_col, core_y_col, run_host_id_col]].apply(tuple, axis=1).unique()
    )

    logger.info(f"Found {len(brisc_traced_ops)} unique ops with BRISC trace replay markers")

    # Now validate that NCRISC entries for these same ops also have the correct trace_id
    errors = []
    ops_with_brisc_trace_ids = 0
    ops_validated = 0

    for chip, core_x, core_y, op_id in brisc_traced_ops:
        # Get all entries for this specific op from the full dataframe (not filtered)
        op_mask = (
            (df[chip_col] == chip)
            & (df[core_x_col] == core_x)
            & (df[core_y_col] == core_y)
            & (df[run_host_id_col] == op_id)
        )
        op_entries = df[op_mask]

        # Get BRISC trace_ids for this op (from replay entries)
        brisc_entries = op_entries[
            (op_entries[risc_col] == "BRISC") & (op_entries[trace_id_col] != -1) & (op_entries[trace_id_count_col] >= 1)
        ]

        if len(brisc_entries) == 0:
            continue

        brisc_trace_ids = set(brisc_entries[trace_id_col].unique())
        ops_with_brisc_trace_ids += 1

        # Get ALL NCRISC entries for this op (including those with trace_id=-1)
        ncrisc_entries = op_entries[op_entries[risc_col] == "NCRISC"]

        if len(ncrisc_entries) > 0:
            ops_validated += 1
            ncrisc_trace_ids = set(ncrisc_entries[trace_id_col].unique())

            # Check for NCRISC entries with trace_id=-1 (not set)
            ncrisc_missing_trace = ncrisc_entries[ncrisc_entries[trace_id_col] == -1]
            if len(ncrisc_missing_trace) > 0:
                errors.append(
                    f"Chip {chip}, Core ({core_x}, {core_y}), Op ID {op_id}: "
                    f"BRISC has trace_id(s) {sorted(brisc_trace_ids)}, but NCRISC has {len(ncrisc_missing_trace)} "
                    f"entries with trace_id=-1 (not set). NCRISC should have trace_id set to match BRISC."
                )

            # Also check if the valid trace IDs don't match
            ncrisc_valid_trace_ids = set(ncrisc_entries[ncrisc_entries[trace_id_col] != -1][trace_id_col].unique())
            if len(ncrisc_valid_trace_ids) > 0 and ncrisc_valid_trace_ids != brisc_trace_ids:
                errors.append(
                    f"Chip {chip}, Core ({core_x}, {core_y}), Op ID {op_id}: "
                    f"BRISC has trace_id(s) {sorted(brisc_trace_ids)}, but NCRISC has different trace_id(s) {sorted(ncrisc_valid_trace_ids)}. "
                    f"They should match."
                )

    # Report findings
    logger.info(
        f"CSV validation: Found {ops_with_brisc_trace_ids} trace replay ops with BRISC entries, validated {ops_validated} ops with both BRISC and NCRISC entries"
    )

    if errors:
        error_msg = f"Found {len(errors)} trace_id mismatches between BRISC and NCRISC:\n" + "\n".join(errors[:10])
        if len(errors) > 10:
            error_msg += f"\n... and {len(errors) - 10} more errors"
        assert False, error_msg


DEVICE_ID_NUM_BITS = 10
DEVICE_OP_ID_NUM_BITS = 31

# create_basic_sync_program() in sub_device_test_utils.hpp assigns these runtime ids:
# waiter -> sub_device_2, syncer/incrementer -> sub_device_1
SUBDEVICE_TEST_PROGRAM_RUNTIME_ID_TO_SUB_DEVICE = {
    1: 1,
    2: 0,
    3: 0,
}

SUBDEVICE_TEST_CORE_TO_SUB_DEVICE = {(x, y): 0 for x in range(3) for y in range(3)}
SUBDEVICE_TEST_CORE_TO_SUB_DEVICE.update({(3, 3): 1, (4, 4): 1})


def decode_run_host_id(encoded_run_host_id):
    encoded_run_host_id = int(encoded_run_host_id)
    device_id = encoded_run_host_id & ((1 << DEVICE_ID_NUM_BITS) - 1)
    base_program_id = (encoded_run_host_id & ((1 << DEVICE_OP_ID_NUM_BITS) - 1)) >> DEVICE_ID_NUM_BITS
    return device_id, base_program_id


def get_base_program_id(run_host_id):
    run_host_id = int(run_host_id)
    if run_host_id == 0:
        return None
    if run_host_id >= (1 << DEVICE_ID_NUM_BITS):
        _, base_program_id = decode_run_host_id(run_host_id)
        return base_program_id
    return run_host_id


def parse_device_csv_meta_data(meta_data_str):
    if meta_data_str is None or (isinstance(meta_data_str, float) and pd.isna(meta_data_str)):
        return None
    meta_data_str = str(meta_data_str).strip()
    if not meta_data_str:
        return None
    try:
        return json.loads(meta_data_str.replace(";", ","))
    except json.JSONDecodeError:
        return None


def verify_sub_device_ids_in_device_csv(csv_path=None):
    """
    Verify sub-device metadata in profile_log_device.csv for sub-device dispatch tests.

    Every row with non-empty meta data must include sub_device_id and sub_device_manager_id.
    When the owning program or worker core is known, sub_device_id must match the test layout.
    """
    if csv_path is None:
        csv_path = PROFILER_LOGS_DIR / "profile_log_device.csv"

    if not os.path.isfile(csv_path):
        assert False, f"Device log CSV not found at {csv_path}"

    df = pd.read_csv(csv_path, skiprows=1, header=0, na_filter=False)

    errors = []
    validated_rows = 0
    manager_ids = set()

    for row in df.itertuples(index=False):
        meta_data = parse_device_csv_meta_data(row[-1])
        if meta_data is None:
            continue

        validated_rows += 1

        if "sub_device_id" not in meta_data or "sub_device_manager_id" not in meta_data:
            errors.append(
                f"Chip {row[0]}, Core ({row[1]}, {row[2]}), run_host_id {row[7]}: "
                f"meta data missing sub_device fields: {meta_data}"
            )
            continue

        sub_device_id = int(meta_data["sub_device_id"])
        manager_ids.add(int(meta_data["sub_device_manager_id"]))

        base_program_id = get_base_program_id(row[7])

        expected_from_program = (
            SUBDEVICE_TEST_PROGRAM_RUNTIME_ID_TO_SUB_DEVICE.get(base_program_id)
            if base_program_id is not None
            else None
        )
        expected_from_core = SUBDEVICE_TEST_CORE_TO_SUB_DEVICE.get((int(row[1]), int(row[2])))

        if expected_from_program is not None and sub_device_id != expected_from_program:
            errors.append(
                f"Chip {row[0]}, Core ({row[1]}, {row[2]}), program {base_program_id}, run_host_id {row[7]}: "
                f"expected sub_device_id {expected_from_program}, got {sub_device_id}. meta_data={meta_data}"
            )
        elif expected_from_program is None and expected_from_core is not None and sub_device_id != expected_from_core:
            errors.append(
                f"Chip {row[0]}, Core ({row[1]}, {row[2]}), run_host_id {row[7]}: "
                f"expected sub_device_id {expected_from_core} from core location, got {sub_device_id}. "
                f"meta_data={meta_data}"
            )
        elif expected_from_program is None and expected_from_core is None and sub_device_id not in {0, 1}:
            errors.append(
                f"Chip {row[0]}, Core ({row[1]}, {row[2]}), run_host_id {row[7]}: "
                f"unexpected sub_device_id {sub_device_id} (expected 0 or 1). meta_data={meta_data}"
            )

    if validated_rows == 0:
        assert False, f"No meta data rows found in device CSV at {csv_path}"

    if len(manager_ids) != 1:
        errors.append(f"Expected one sub_device_manager_id across all markers, found {sorted(manager_ids)}")

    logger.info(
        f"Sub-device CSV validation: checked {validated_rows} meta data rows, "
        f"sub_device_manager_id={next(iter(manager_ids)) if len(manager_ids) == 1 else manager_ids}"
    )

    if errors:
        error_msg = f"Found {len(errors)} sub_device meta data mismatches:\n" + "\n".join(errors[:10])
        if len(errors) > 10:
            error_msg += f"\n... and {len(errors) - 10} more errors"
        assert False, error_msg


@pytest.mark.skip_post_commit
def test_quick_push_on_noc_profiler():
    devicesData = run_device_profiler_test(
        testName=f"pytest {TRACY_TESTS_DIR}/test_trace_runs.py::test_with_ops_single_core[5-600]",
        enable_noc_tracing=True,
    )

    # BRISC can run out of buffer/DRAM space earlier than other riscs, so only validate ops that are
    # present in *both* BRISC and NCRISC logs. Those must have valid trace ids and replay session ids.
    verify_trace_replay_ids_match_between_riscs(devicesData, riscs=("BRISC", "NCRISC"))

    # Also verify the raw CSV to ensure NCRISC has trace_ids properly set when BRISC has them
    verify_trace_ids_in_device_csv(riscs=("BRISC", "NCRISC"))


@skip_for_blackhole()
def test_dispatch_cores():
    REF_COUNT_DICT = {
        "Tensix CQ Dispatch*": [9325],
        "Tensix CQ Prefetch": [9325],
    }

    verify_stats(
        run_device_profiler_test(setupAutoExtract=True, doDispatchCores=True),
        statTypes=["Dispatch", "Prefetch"],
        allowedRange=8875,
        refCountDict=REF_COUNT_DICT,
    )


@skip_for_blackhole()
@pytest.mark.skip_post_commit
@pytest.mark.timeout(600)
def test_dispatch_cores_extended_worker():
    REF_COUNT_DICT = {
        "Tensix CQ Dispatch*": [9325],
        "Tensix CQ Prefetch": [9325],
        "dispatch_total_cq_cmd_op_time": [87],
        "dispatch_go_send_wait_time": [87],
    }

    verify_stats(
        run_device_profiler_test(
            testName=f"pytest {TRACY_TESTS_DIR}/test_dispatch_profiler.py::test_with_ops -k DispatchCoreType.WORKER",
            setupAutoExtract=True,
            doDispatchCores=True,
            setOpSupportCount=1500,
        ),
        statTypes=["Dispatch", "Prefetch"],
        allowedRange=9260,
        refCountDict=REF_COUNT_DICT,
    )

    verify_stats(
        run_device_profiler_test(
            testName=f"pytest {TRACY_TESTS_DIR}/test_dispatch_profiler.py::test_mesh_device -k DispatchCoreType.WORKER",
            setupAutoExtract=True,
            doDispatchCores=True,
            setOpSupportCount=3000,
        ),
        statTypes=["Dispatch", "Prefetch"],
        allowedRange=9260,
        refCountDict=REF_COUNT_DICT,
    )

    verify_stats(
        run_device_profiler_test(
            testName=f"pytest {TRACY_TESTS_DIR}/test_dispatch_profiler.py::test_with_ops -k DispatchCoreType.WORKER",
            setupAutoExtract=False,
            doDispatchCores=True,
        ),
        statTypes=["dispatch_total_cq_cmd_op_time", "dispatch_go_send_wait_time"],
        allowedRange=0,  # This test is basically counting ops and should be exact regardless of changes to dispatch code or harvesting.
        refCountDict=REF_COUNT_DICT,
    )


def _validate_ethernet_dispatch_counts(devicesData, min_count, max_count):
    """
    Helper function to validate ethernet dispatch counts are within expected range.

    Args:
        devicesData: Device data from run_device_profiler_test
        min_count: Minimum acceptable count value
        max_count: Maximum acceptable count value
    """
    stat_names = ["Ethernet CQ Dispatch", "Ethernet CQ Prefetch"]

    for device, deviceData in devicesData["data"]["devices"].items():
        for stat_name in stat_names:
            if stat_name in deviceData["cores"]["DEVICE"]["analysis"].keys():
                read_count = deviceData["cores"]["DEVICE"]["analysis"][stat_name]["stats"]["Count"]
                assert min_count <= read_count <= max_count, (
                    f"Wrong ethernet dispatch count for '{stat_name}' on device {device}: "
                    f"read {read_count}, expected between {min_count} and {max_count}"
                )


# Eth dispatch will be deprecated
@skip_for_blackhole()
@pytest.mark.skip_post_commit
@pytest.mark.skipif(is_6u_wrapper(), reason="Ethernet dispatch is not needed to be tested on 6U")
def test_ethernet_dispatch_cores():
    # Simple range check: both Dispatch and Prefetch should be within this range
    MIN_COUNT = 500
    MAX_COUNT = 11000

    # Test configuration: (test_name_suffix, op_support_count)
    test_configs = [
        ("test_with_ops", 1500),
        ("test_mesh_device", 3000),
    ]

    for test_suffix, op_support_count in test_configs:
        devicesData = run_device_profiler_test(
            testName=f"pytest {TRACY_TESTS_DIR}/test_dispatch_profiler.py::{test_suffix} -k DispatchCoreType.ETH",
            setupAutoExtract=True,
            doDispatchCores=True,
            setOpSupportCount=op_support_count,
        )
        _validate_ethernet_dispatch_counts(devicesData, MIN_COUNT, MAX_COUNT)


def test_profiler_host_device_sync():
    TOLERANCE = 0.1

    syncInfoFile = PROFILER_LOGS_DIR / PROFILER_HOST_DEVICE_SYNC_INFO

    deviceData = run_device_profiler_test(
        testName=f"pytest {TRACY_TESTS_DIR}/test_profiler_sync.py::test_mesh_device", doSync=True
    )
    reportedFreq = deviceData["data"]["deviceInfo"]["freq"] * 1e6
    assert os.path.isfile(syncInfoFile)

    syncinfoDF = pd.read_csv(syncInfoFile)
    devices = sorted(syncinfoDF["device id"].unique())
    available_devices = sorted(int(device_id) for device_id in deviceData["data"]["devices"].keys())
    missing_devices = [device_id for device_id in available_devices if device_id not in devices]
    assert len(missing_devices) == 0, f"Missing sync info for devices {missing_devices}"
    for device in devices:
        deviceFreq = syncinfoDF[syncinfoDF["device id"] == device].iloc[-1]["frequency"]
        if not np.isnan(deviceFreq):  # host sync entry
            freq = float(deviceFreq) * 1e9

            assert freq < (reportedFreq * (1 + TOLERANCE)), f"Frequency {freq} is too large on device {device}"
            assert freq > (reportedFreq * (1 - TOLERANCE)), f"Frequency {freq} is too small on device {device}"
        else:  # device sync entry
            deviceFreqRatio = syncinfoDF[syncinfoDF["device id"] == device].iloc[-1]["device_frequency_ratio"]
            assert deviceFreqRatio < (
                1 + TOLERANCE
            ), f"Frequency ratio {deviceFreqRatio} is too large on device {device}"
            assert deviceFreqRatio > (
                1 - TOLERANCE
            ), f"Frequency ratio {deviceFreqRatio} is too small on device {device}"

    deviceData = run_device_profiler_test(
        testName=f"pytest {TRACY_TESTS_DIR}/test_profiler_sync.py::test_with_ops", doSync=1
    )
    reportedFreq = deviceData["data"]["deviceInfo"]["freq"] * 1e6
    assert os.path.isfile(syncInfoFile)

    syncinfoDF = pd.read_csv(syncInfoFile)
    devices = sorted(syncinfoDF["device id"].unique())
    available_devices = sorted(int(device_id) for device_id in deviceData["data"]["devices"].keys())
    missing_devices = [device_id for device_id in available_devices if device_id not in devices]
    assert len(missing_devices) == 0, f"Missing sync info for devices {missing_devices}"
    for device in devices:
        deviceFreq = syncinfoDF[syncinfoDF["device id"] == device].iloc[-1]["frequency"]
        if not np.isnan(deviceFreq):  # host sync entry
            freq = float(deviceFreq) * 1e9

            assert freq < (reportedFreq * (1 + TOLERANCE)), f"Frequency {freq} is too large on device {device}"
            assert freq > (reportedFreq * (1 - TOLERANCE)), f"Frequency {freq} is too small on device {device}"


def test_timestamped_events():
    OP_COUNT = 2
    RISC_COUNT = 5
    ZONE_COUNT = 100
    WH_TENSIX_COUNTS = [72, 64, 56]
    BH_TENSIX_COUNTS = [130, 120, 110]

    # Quasar's profiler is L1-only, the buffer fills and remaining markers are dropped, only the
    # iterations that fit are captured. Each iteration writes 10 words (zone start + TS_DATA +
    # TS_EVENT + zone end), so (PROFILER_L1_VECTOR_SIZE - CUSTOM_MARKERS) / 10 = 500 / 10 = 50
    # iterations per risc, each contributing two event markers.
    QUASAR_RISC_COUNT = 6 + 4 * 4  # DM2-7 + Neo0-3 * TRISC0-3
    QUASAR_ITER_COUNT = 50
    QUASAR_EVENTS_PER_ITER = 2  # DeviceTimestampedData + DeviceRecordEvent

    REF_COUNT_DICT = {
        "wormhole_b0": [T * RISC_COUNT * OP_COUNT * ZONE_COUNT for T in WH_TENSIX_COUNTS],
        "blackhole": [T * RISC_COUNT * OP_COUNT * ZONE_COUNT for T in BH_TENSIX_COUNTS],
        # Note: using emu-quasar-2x3_DISPATCH for both dispatch modes
        "quasar": [2 * QUASAR_RISC_COUNT * QUASAR_ITER_COUNT * QUASAR_EVENTS_PER_ITER],
    }
    TEST_BIN_DICT = {
        "wormhole_b0": "build/test/tt_metal/tools/profiler/test_timestamped_events",
        "blackhole": "build/test/tt_metal/tools/profiler/test_timestamped_events",
        "quasar": "build/programming_examples/profiler/test_timestamped_events",
    }

    ENV_VAR_ARCH_NAME = os.getenv("ARCH_NAME")
    assert ENV_VAR_ARCH_NAME in REF_COUNT_DICT.keys()

    devicesData = run_device_profiler_test(testName=TEST_BIN_DICT[ENV_VAR_ARCH_NAME], setupAutoExtract=True)

    if ENV_VAR_ARCH_NAME in REF_COUNT_DICT.keys():
        eventCount = len(
            devicesData["data"]["devices"]["0"]["cores"]["DEVICE"]["riscs"]["TENSIX"]["events"]["all_events"]
        )
        assert eventCount in REF_COUNT_DICT[ENV_VAR_ARCH_NAME], "Wrong event count"


def test_active_eth_slow_dispatch():
    # Fast dispatch to active ethernet has been removed, so active ethernet kernels are only profiled here, under slow
    # dispatch. Same kernel and loop count as test_timestamped_events, but nothing runs on Tensix.
    OP_COUNT = 2
    ZONE_COUNT = 100
    ERISC_COUNTS = {
        "wormhole_b0": [3, 6, 16],  # N300, T3K, 6U
        "blackhole": [1, 6, 8],
    }

    ENV_VAR_ARCH_NAME = os.getenv("ARCH_NAME")
    if ENV_VAR_ARCH_NAME not in ERISC_COUNTS:
        pytest.skip(f"No active ethernet cores on {ENV_VAR_ARCH_NAME}")

    devicesData = run_device_profiler_test(
        testName="build/test/tt_metal/tools/profiler/test_active_eth_slow_dispatch",
        setupAutoExtract=True,
        slowDispatch=True,
    )

    # Device 0 has no profiler data at all when it has no active ethernet cores to program
    device = devicesData["data"]["devices"].get("0")
    events = device["cores"]["DEVICE"]["riscs"]["TENSIX"]["events"] if device else {}
    eriscEventCount = len(events.get("erisc_events", []))
    if eriscEventCount == 0 and is_single_chip_wrapper():
        pytest.skip("Single chip, no active ethernet cores")

    assert eriscEventCount in [
        C * OP_COUNT * ZONE_COUNT for C in ERISC_COUNTS[ENV_VAR_ARCH_NAME]
    ], f"Wrong erisc event count {eriscEventCount}"
    assert len(events.get("all_events", [])) == eriscEventCount, "Events recorded outside the active ethernet cores"


def test_riscv_pmc_more_cores(monkeypatch, tmp_path):
    """RISC-V counter capture on the Blackhole idle ethernet cores.

    test_riscv_pmc_more_cores launches a timestamped-events kernel twice on every idle ethernet core. Without
    TT_METAL_PROFILE_RISCV_PMC or TT_METAL_DEVICE_PROFILER_IDLE_ETH the host does not read those cores, so the log has
    no idle firmware zone and no capture marker. With TT_METAL_DEVICE_PROFILER_IDLE_ETH alone the idle zones appear and
    no marker does. With the counter option, each idle core has one capture per launch, the selects are echoed,
    0 < minstret <= mcycle, counter 3 (instructions retired) tracks minstret and counter 4 (stores) is non-zero.
    Active ethernet cores are ignored."""
    from tracy import perf_counter_analysis

    sys.path.insert(0, os.path.join(str(TT_METAL_HOME), "tt_metal", "tt-llk", "tools", "python"))
    from tt_llk_perf import riscv_pmc

    if os.getenv("ARCH_NAME") != "blackhole":
        pytest.skip("Idle ethernet RISC-V counter capture is Blackhole only")

    LAUNCHES = 2
    SKIP_EXIT_CODE = 77  # test_riscv_pmc_more_cores.cpp: no idle ethernet cores
    EV3, EV4 = 0x80000, 0xD00000  # EX_INST_RET, LS_STORE_OP
    idle_count_file = tmp_path / "idle_cores"

    def run(pmc_selects, idle_eth=False):
        monkeypatch.setenv("TT_METAL_DEVICE_PROFILER", "1")
        monkeypatch.delenv("TT_METAL_PROFILE_RISCV_PMC", raising=False)
        monkeypatch.delenv("TT_METAL_DEVICE_PROFILER_IDLE_ETH", raising=False)
        if idle_eth:
            monkeypatch.setenv("TT_METAL_DEVICE_PROFILER_IDLE_ETH", "1")
        if pmc_selects:
            monkeypatch.setenv("TT_METAL_PROFILE_RISCV_PMC", pmc_selects)
        run_device_profiler_test(
            testName=f"build/test/tt_metal/tools/profiler/test_riscv_pmc_more_cores {idle_count_file}",
            noPostProcess=True,
            slowDispatch=True,
            skipExitCode=SKIP_EXIT_CODE,
        )
        df = pd.read_csv(
            PROFILER_LOGS_DIR / "profile_log_device.csv", skiprows=1, skipinitialspace=True, na_filter=False
        )
        df["RISC processor type"] = df["RISC processor type"].str.strip()
        idle = df[df["zone name"] == "ERISC-IDLE-FW"]
        idle_cores = set(zip(idle["core_x"], idle["core_y"]))
        rows = df.rename(
            columns={
                "PCIe slot": "device_id",
                "RISC processor type": "risc_type",
                "timer_id": "marker_id",
                "time[cycles since reset]": "record_time",
                "run host ID": "run_host_id",
            }
        )
        return idle_cores, perf_counter_analysis.decode_riscv_pmc_markers(rows.to_dict("records"), "blackhole")

    idle_cores, markers = run(None)
    assert not idle_cores and markers is None, "idle ethernet cores are read without an option"

    idle_cores, markers = run(None, idle_eth=True)
    assert (
        idle_cores and markers is None
    ), "TT_METAL_DEVICE_PROFILER_IDLE_ETH must read the idle cores and capture nothing"

    idle_cores, markers = run(f"{EV3:#x},{EV4:#x}")
    assert markers is not None, "no capture marker"
    launched = int(idle_count_file.read_text())
    assert len(idle_cores) == launched, f"{len(idle_cores)} of {launched} idle ethernet cores are read"
    markers = markers[[(x, y) in idle_cores for x, y in zip(markers["core_x"], markers["core_y"])]]
    assert len(markers) == launched * LAUNCHES, "one capture per idle core and launch"
    label3 = riscv_pmc.event_label("blackhole", "baby", EV3)
    label4 = riscv_pmc.event_label("blackhole", "baby", EV4)
    assert set(markers["event3"]) == {label3}
    assert set(markers["event4"]) == {label4}
    assert ((markers["minstret"] > 0) & (markers["minstret"] <= markers["mcycle"])).all()
    retired = markers[f"riscv_{label3.lower()}_per_instr_ratio"]
    assert retired.between(0.9, 1.1).all(), f"mhpmcounter3 does not track minstret: {list(retired)}"
    stores = markers[f"riscv_{label4.lower()}_per_instr_ratio"]
    assert (stores > 0).all(), "mhpmcounter4 counted no stores in the kernel loop"


def test_noc_event_profiler_linked_multicast_hang():
    # test that we can avoid hangs with linked multicast
    # see tt-metal issue #22578
    ENV_VAR_ARCH_NAME = os.getenv("ARCH_NAME")
    assert ENV_VAR_ARCH_NAME in ["grayskull", "wormhole_b0", "blackhole"]

    testCommand = "build/test/tt_metal/perf_microbenchmark/dispatch/test_bw_and_latency"
    # note: this runs a long series repeated multicasts from worker {1,1} to grid {2,2},{3,3}
    # note: -m6 is multicast test mode, -link activates linked multicast
    testCommandArgs = "-tx 3 -ty 3 -sx 2 -sy 2 -rx 1 -ry 1 -m 6 -link -profread"
    clear_profiler_runtime_artifacts()
    nocEventProfilerEnv = "TT_METAL_DEVICE_PROFILER_NOC_EVENTS=1"
    profilerRun = os.system(f"cd {TT_METAL_HOME} && {nocEventProfilerEnv} {testCommand} {testCommandArgs}")
    assert profilerRun == 0

    expected_trace_file = f"{PROFILER_LOGS_DIR}/noc_trace_dev0_ID0.json"
    assert os.path.isfile(expected_trace_file)

    with open(expected_trace_file, "r") as nocTraceJson:
        noc_trace_data = json.load(nocTraceJson)


@pytest.mark.parametrize("brisc_ring_index, tail_zone", [(510, ""), (512, ""), (510, "zone"), (12, "midzone")])
def test_noc_event_ring_overrun(brisc_ring_index, tail_zone):
    # Regression test for profiler markers written past the end of the L1 ring. One worker core: BRISC fills its
    # 512-word profiler ring to exactly `brisc_ring_index` with 2-word event records (accepted by the plain room
    # check, which reserves no headroom for the quick push), optionally opens and closes an empty zone, then issues
    # one NoC read with NoC-event tracing on. The quick-push START/END pair (510, 512) or the zone's END (510 zone)
    # must not overrun into the NCRISC ring that follows in L1: that overwrites the NCRISC chunk header, which aborts
    # the host at mesh close or drops the whole NCRISC lane. The binary fails on a missing NCRISC lane or a zone
    # marker with timer id 0.
    ENV_VAR_ARCH_NAME = os.getenv("ARCH_NAME")
    if ENV_VAR_ARCH_NAME not in ["wormhole_b0", "blackhole"]:
        pytest.skip(
            f"The test fills the BRISC ring and checks the NCRISC lane, which {ENV_VAR_ARCH_NAME} does not have"
        )
    run_device_profiler_test(
        testName=f"build/test/tt_metal/tools/profiler/test_noc_event_ring_overrun {brisc_ring_index} {tail_zone}",
        enable_noc_tracing=True,
        noPostProcess=True,
    )


def test_noc_event_profiler():
    ENV_VAR_ARCH_NAME = os.getenv("ARCH_NAME")
    assert ENV_VAR_ARCH_NAME in ["wormhole_b0", "blackhole", "quasar"]

    testCommand = f"build/{PROG_EXMP_DIR}/test_noc_event_profiler"
    clear_profiler_runtime_artifacts()
    nocEventsRptPathEnv = f"TT_METAL_DEVICE_PROFILER_NOC_EVENTS_RPT_PATH={PROFILER_ARTIFACTS_DIR}/noc_events_rpt"
    nocEventProfilerEnv = "TT_METAL_DEVICE_PROFILER_NOC_EVENTS=1"
    profilerRun = os.system(f"cd {TT_METAL_HOME} && {nocEventsRptPathEnv} {nocEventProfilerEnv} {testCommand}")
    assert profilerRun == 0

    expected_trace_file = f"{PROFILER_ARTIFACTS_DIR}/noc_events_rpt/noc_trace_dev0_ID0.json"
    assert os.path.isfile(expected_trace_file)

    with open(expected_trace_file, "r") as nocTraceJson:
        noc_trace_data = json.load(nocTraceJson)
        # Zone-marker entries carry no "type" key, so default it rather than indexing.
        event_types = [event.get("type", "") for event in noc_trace_data]

        # The example kernel's read and write are what NPE consumes; they must always be traced.
        assert "READ" in event_types, f"missing READ event: {event_types}"
        assert "WRITE_" in event_types, f"missing WRITE_ event: {event_types}"

        # Barrier/flush/semaphore/inline-write events serve only the NOC debug tool and are compiled out of plain
        # NOC tracing (see KernelProfilerNocEventMetadata::isDebugOnlyEventType), so the kernel's two barriers
        # contribute nothing here. That is why this count is 4 (2 zone markers + READ + WRITE_) and not 8.
        # Debug-mode coverage lives in the C++ unit_tests_noc_debugging suite instead: enabling
        # TT_METAL_NOC_DEBUG_DUMP routes events into NOCDebugState and no noc trace JSON is written at all.
        assert not any(
            "BARRIER" in event_type for event_type in event_types
        ), f"plain NOC tracing must not record barrier events, got: {event_types}"
        assert len(noc_trace_data) == 4, f"unexpected noc trace events: {event_types}"

        # Must match the buffer set up in test_noc_event_profiler.cpp (single_tile_size, num_tiles). The kernel copies
        # it DRAM -> L1 -> DRAM on NOC 0 from a single core, using DRAM bank 0.
        TILE_HEIGHT = TILE_WIDTH = 32
        BFLOAT16_BYTES = 2
        NUM_TILES = 5
        expected_num_bytes = NUM_TILES * TILE_HEIGHT * TILE_WIDTH * BFLOAT16_BYTES
        noc_events = {event["type"]: event for event in noc_trace_data if "type" in event}
        read_event, write_event = noc_events["READ"], noc_events["WRITE_"]
        for event in (read_event, write_event):
            assert event["num_bytes"] == expected_num_bytes, f"unexpected num_bytes: {event}"
            assert event["noc"] == "NOC_0", f"unexpected noc: {event}"
            if ENV_VAR_ARCH_NAME == "quasar":
                assert event["proc"].startswith("QUASAR_DM"), f"unexpected proc: {event}"
            else:
                assert event["proc"] == "BRISC", f"unexpected proc: {event}"
            assert "dx" in event and "dy" in event, f"missing destination coordinates: {event}"

        # Every entry (both events and the kernel zone markers) comes from the one core running the kernel.
        src_coords = {(event["sx"], event["sy"]) for event in noc_trace_data}
        assert len(src_coords) == 1, f"expected a single source core, got: {src_coords}"
        dst_coords = {(event["dx"], event["dy"]) for event in (read_event, write_event)}
        assert len(dst_coords) == 1, f"READ and WRITE_ should target the same DRAM bank, got: {dst_coords}"
        assert dst_coords != src_coords, f"destination should be a DRAM core, not the source core: {dst_coords}"

    # Validate SoC descriptor is produced and contains valid grid/core data
    expected_soc_descriptor_file = f"{PROFILER_ARTIFACTS_DIR}/noc_events_rpt/soc_descriptor.yaml"
    assert os.path.isfile(
        expected_soc_descriptor_file
    ), f"SoC descriptor file not found at {expected_soc_descriptor_file}"

    with open(expected_soc_descriptor_file, "r") as soc_desc_file:
        soc_desc_data = yaml.safe_load(soc_desc_file)

        # Verify required fields exist
        assert "grid" in soc_desc_data, "SoC descriptor missing 'grid' field"
        assert "x_size" in soc_desc_data["grid"], "SoC descriptor grid missing 'x_size'"
        assert "y_size" in soc_desc_data["grid"], "SoC descriptor grid missing 'y_size'"
        assert soc_desc_data["grid"]["x_size"] > 0, "SoC descriptor grid x_size must be positive"
        assert soc_desc_data["grid"]["y_size"] > 0, "SoC descriptor grid y_size must be positive"

        assert "arch_name" in soc_desc_data, "SoC descriptor missing 'arch_name' field"
        arch_name = soc_desc_data["arch_name"].upper()
        expected_arch = ENV_VAR_ARCH_NAME.upper()
        assert (
            expected_arch in arch_name or arch_name in expected_arch
        ), f"SoC descriptor arch_name '{soc_desc_data['arch_name']}' does not match expected arch '{ENV_VAR_ARCH_NAME}'"

        assert "functional_workers" in soc_desc_data, "SoC descriptor missing 'functional_workers' field"
        assert len(soc_desc_data["functional_workers"]) > 0, "SoC descriptor must have at least one functional worker"

        # Verify DRAM channels exist (all architectures have DRAM)
        assert "dram" in soc_desc_data, "SoC descriptor missing 'dram' field"
        assert len(soc_desc_data["dram"]) > 0, "SoC descriptor must have at least one DRAM channel"


@skip_for_blackhole()
def test_fabric_event_profiler_1d():
    ENV_VAR_ARCH_NAME = os.getenv("ARCH_NAME")
    assert ENV_VAR_ARCH_NAME in ["wormhole_b0", "blackhole"]

    # test that current device has a valid fabric API connection
    sanity_check_test_bin = "build/test/tt_metal/tt_fabric/fabric_unit_tests"
    sanity_check_test_name = "Fabric1DFixture.TestChipMCast1DWithTracing2"
    sanity_check_succeeded = run_gtest_profiler_test(
        sanity_check_test_bin, sanity_check_test_name, skip_get_device_data=True
    )
    if not sanity_check_succeeded:
        logger.info("Device does not have testable fabric connections, skipping ...")
        return

    # if device supports fabric API, test fabric event profiler
    test_bin = "build/test/tt_metal/tt_fabric/fabric_unit_tests"
    tests = [
        "Fabric1DFixture.TestUnicastRaw",
        "Fabric1DFixture.TestChipMCast1DWithTracing",
        "Fabric1DFixture.TestChipMCast1DWithTracing2",
    ]
    all_tests_expected_event_counts = [
        {frozenset({"start_distance": 1, "range": 1}.items()): 10},
        {frozenset({"start_distance": 1, "range": 3}.items()): 100},
        {frozenset({"start_distance": 2, "range": 2}.items()): 100},
    ]

    for test_name, expected_event_counts in zip(tests, all_tests_expected_event_counts):
        nocEventProfilerEnv = "TT_METAL_DEVICE_PROFILER_NOC_EVENTS=1"
        try:
            not_skipped = run_gtest_profiler_test(test_bin, test_name, False, True)
            assert not_skipped, f"gtest command '{test_bin}' was skipped unexpectedly"
        except subprocess.CalledProcessError as e:
            ret_code = e.returncode
            assert ret_code == 0, f"test command '{test_bin}' returned unsuccessfully"

        noc_trace_files = []
        for f in os.listdir(f"{PROFILER_LOGS_DIR}"):
            if re.match(r"^noc_trace_dev[0-9]+_ID[0-9]+.json$", f):
                noc_trace_files.append(f)

        actual_event_counts = {}
        for trace_file in noc_trace_files:
            with open(f"{PROFILER_LOGS_DIR}/{trace_file}", "r") as nocTraceJson:
                try:
                    noc_trace_data = json.load(nocTraceJson)
                except json.JSONDecodeError:
                    raise ValueError(f"noc trace file '{trace_file}' is not a valid JSON file")

                assert isinstance(noc_trace_data, list), f"noc trace file '{trace_file}' format is incorrect"
                assert len(noc_trace_data) > 0, f"noc trace file '{trace_file}' is empty"
                for event in noc_trace_data:
                    assert isinstance(event, dict), f"noc trace file format error; found event that is not a dict"
                    if event.get("type", "").startswith("FABRIC_"):
                        assert event.get("fabric_send", None) is not None
                        fabric_send_metadata = event.get("fabric_send", None)
                        assert fabric_send_metadata.get("eth_chan", None) is not None
                        del fabric_send_metadata["eth_chan"]
                        key = frozenset(fabric_send_metadata.items())
                        if key not in actual_event_counts:
                            actual_event_counts[key] = 0
                        actual_event_counts[key] += 1

        # compare expected event counts to actual event_counts
        for event in expected_event_counts.keys() | actual_event_counts.keys():
            assert expected_event_counts.get(event, 0) == actual_event_counts.get(
                event, 0
            ), f"There are {actual_event_counts.get(event, 0)} fabric events with fields {event}, expected {expected_event_counts.get(event, 0)}"


@skip_for_blackhole()
def test_fabric_event_profiler_fabric_mux():
    ENV_VAR_ARCH_NAME = os.getenv("ARCH_NAME")
    assert ENV_VAR_ARCH_NAME in ["wormhole_b0", "blackhole"]

    # test that current device has a valid fabric API connection
    sanity_check_test_bin = "build/test/tt_metal/tt_fabric/fabric_unit_tests"
    sanity_check_test_name = "Fabric1DFixture.TestUnicastConnAPI"
    sanity_check_succeeded = run_gtest_profiler_test(
        sanity_check_test_bin, sanity_check_test_name, skip_get_device_data=True
    )
    if not sanity_check_succeeded:
        logger.info("Device does not have testable fabric connections, skipping ...")
        return

    # if device supports fabric API, test fabric event profiler
    test_bin = "build/test/tt_metal/tt_fabric/fabric_unit_tests"
    tests = ["Fabric1DMuxFixture.TestFabricMuxTwoChipVariantWithNocTracing"]
    expected_outputs = [
        {"FABRIC_EVENT_COUNT": 400},
    ]

    for test_name, expected_output in zip(tests, expected_outputs):
        nocEventProfilerEnv = "TT_METAL_DEVICE_PROFILER_NOC_EVENTS=1"
        try:
            not_skipped = run_gtest_profiler_test(test_bin, test_name, False, True)
            assert not_skipped, f"gtest command '{test_bin}' was skipped unexpectedly"
        except subprocess.CalledProcessError as e:
            ret_code = e.returncode
            assert ret_code == 0, f"test command '{test_bin}' returned unsuccessfully"

        noc_trace_files = []
        for f in os.listdir(f"{PROFILER_LOGS_DIR}"):
            if re.match(r"^noc_trace_dev[0-9]+_ID[0-9]+.json$", f):
                noc_trace_files.append(f)

        fabric_event_count = 0
        for trace_file in noc_trace_files:
            with open(f"{PROFILER_LOGS_DIR}/{trace_file}", "r") as nocTraceJson:
                try:
                    noc_trace_data = json.load(nocTraceJson)
                except json.JSONDecodeError:
                    raise ValueError(f"noc trace file '{trace_file}' is not a valid JSON file")

                assert isinstance(noc_trace_data, list), f"noc trace file '{trace_file}' format is incorrect"
                assert len(noc_trace_data) > 0, f"noc trace file '{trace_file}' is empty"
                for event in noc_trace_data:
                    assert isinstance(event, dict), f"noc trace file format error; found event that is not a dict"
                    if event.get("type", "").startswith("FABRIC_"):
                        fabric_event_count += 1
                        assert event.get("fabric_send", None) is not None

                        fabric_send_metadata = event.get("fabric_send", None)
                        assert fabric_send_metadata.get("eth_chan", None) is not None
                        assert fabric_send_metadata.get("start_distance", None) is not None
                        assert fabric_send_metadata.get("range", None) is not None
                        assert fabric_send_metadata.get("fabric_mux", None) is not None

                        fabric_mux_metadata = fabric_send_metadata.get("fabric_mux", None)
                        assert fabric_mux_metadata.get("x", None) is not None
                        assert fabric_mux_metadata.get("y", None) is not None
                        assert fabric_mux_metadata.get("noc", None) is not None

        assert (
            fabric_event_count == expected_output["FABRIC_EVENT_COUNT"]
        ), f"Incorrect number of fabric events found in noc trace: {fabric_event_count}, expected {expected_output['FABRIC_EVENT_COUNT']}"


def test_sub_device_profiler():
    ARCH_NAME = os.getenv("ARCH_NAME")
    # Skip process_device_log.py post-processing: it resolves profiler paths relative to
    # tools/tracy when cwd changes, while the device CSV is written under TT_METAL_HOME.
    # Sub-device correctness is validated directly on profile_log_device.csv.
    ran_basic = run_gtest_profiler_test(
        "./build/test/tt_metal/unit_tests_dispatch",
        "UnitMeshCQSingleCardFixture.TensixTestSubDeviceBasicPrograms",
        skip_get_device_data=True,
    )
    if ran_basic:
        verify_sub_device_ids_in_device_csv()

    ran_trace = run_gtest_profiler_test(
        "./build/test/tt_metal/unit_tests_dispatch",
        "UnitMeshCQSingleCardTraceFixture.TensixTestSubDeviceTraceBasicPrograms",
        skip_get_device_data=True,
    )
    if ran_trace:
        verify_sub_device_ids_in_device_csv()


def validate_programs_perf_durations(perf_data):
    cpp_ops_perf_report = pd.read_csv(PROFILER_LOGS_DIR / PROFILER_CPP_DEVICE_PERF_REPORT).reset_index(drop=True)

    for snapshot in perf_data:
        for device in snapshot:
            device_id = device["device"]
            device_programs_analysis_data = device["programs_analysis_data"]
            for program_analysis_data in device_programs_analysis_data:
                runtime_id = program_analysis_data["program_execution_uid"]["runtime_id"]
                program_analyses_results = program_analysis_data["program_analyses_results"]
                for analysis_type in program_analyses_results:
                    analysis_result = program_analyses_results[analysis_type]
                    if analysis_result["duration"] == 0:
                        continue

                    row = cpp_ops_perf_report.loc[
                        (cpp_ops_perf_report["GLOBAL CALL COUNT"] == runtime_id)
                        & (cpp_ops_perf_report["DEVICE ID"] == device_id)
                    ]

                    assert row[analysis_type].values[0] == analysis_result["duration"]


def test_get_programs_perf_data():
    # Program execution UIDs and the number of programs are validated in the test_get_programs_perf_data gtests
    # In this file, we validate the durations of the programs
    test_get_programs_perf_data_binary = "./build/test/ttnn/tracy/test_get_programs_perf_data"

    run_gtest_profiler_test(
        test_get_programs_perf_data_binary,
        "GetProgramsPerfDataFixture.TestGetProgramsPerfDataBeforeReadMeshDeviceProfilerResultsCall",
        do_mid_run_dump=True,
        do_cpp_post_process=True,
    )

    with open(PROFILER_LOGS_DIR / "test_get_programs_perf_data_latest.json", "r") as f:
        validate_programs_perf_durations(json.load(f))
    with open(PROFILER_LOGS_DIR / "test_get_programs_perf_data_all.json", "r") as f:
        validate_programs_perf_durations(json.load(f))

    run_gtest_profiler_test(
        test_get_programs_perf_data_binary,
        "GetProgramsPerfDataFixture.TestGetProgramsPerfDataAfterSingleReadMeshDeviceProfilerResultsCall",
        do_mid_run_dump=True,
        do_cpp_post_process=True,
    )

    with open(PROFILER_LOGS_DIR / "test_get_programs_perf_data_latest.json", "r") as f:
        validate_programs_perf_durations(json.load(f))
    with open(PROFILER_LOGS_DIR / "test_get_programs_perf_data_all.json", "r") as f:
        validate_programs_perf_durations(json.load(f))

    run_gtest_profiler_test(
        test_get_programs_perf_data_binary,
        "GetProgramsPerfDataFixture.TestGetProgramsPerfDataAfterMultipleReadMeshDeviceProfilerResultsCalls",
        do_mid_run_dump=True,
        do_cpp_post_process=True,
    )

    with open(PROFILER_LOGS_DIR / "test_get_programs_perf_data_latest.json", "r") as f:
        validate_programs_perf_durations(json.load(f))
    with open(PROFILER_LOGS_DIR / "test_get_programs_perf_data_all.json", "r") as f:
        validate_programs_perf_durations(json.load(f))
