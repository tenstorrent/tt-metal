# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import os
import json
import inspect
import pytest
import subprocess
import yaml
from loguru import logger

import pandas as pd

from tracy.common import (
    TT_METAL_HOME,
    PROFILER_SCRIPTS_ROOT,
    PROFILER_ARTIFACTS_DIR,
    PROFILER_LOGS_DIR,
    PROFILER_DEFAULT_OP_SUPPORT_COUNT,
    clear_profiler_runtime_artifacts,
)

PROG_EXMP_DIR = "programming_examples/profiler"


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
        "wormhole_b0": "build/programming_examples/profiler/test_full_buffer",
        "blackhole": "build/programming_examples/profiler/test_full_buffer",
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
        "wormhole_b0": "build/programming_examples/profiler/test_timestamped_events",
        "blackhole": "build/programming_examples/profiler/test_timestamped_events",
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


