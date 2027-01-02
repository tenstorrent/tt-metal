# SPDX-FileCopyrightText: © 2027 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""The python -m tracy options of the RISC-V PMC, NoC interface and NoC router counter captures. Each option is checked
before the workload starts and handed to the runtime in its environment variable. tracy/__main__.py only calls in here."""

import os
import re
import sys
from pathlib import Path
from typing import List, NamedTuple, Optional

from loguru import logger
from tracy.perf_counter_multipass import ARCH_ENV_VARS, detect_device_arch

# Same numbers as the runtime's parser (parse_u32_list in tt_metal/llrt/rtoptions.cpp), without its octal form.
_U32 = re.compile(r"0[xX][0-9a-fA-F]+|0|[1-9][0-9]*")


class CounterCapture(NamedTuple):
    option: str
    dest: str
    env_var: str
    help: str


RISCV_PMC = CounterCapture(
    "--profiler-capture-riscv-pmc",
    "riscv_pmc_events",
    "TT_METAL_PROFILE_RISCV_PMC",
    "Capture the RISC-V performance counters of each core: EV3[,EV4], the mhpmevent3 and mhpmevent4 event selects as "
    "32-bit numbers (hex accepted), for example 0x10110111,0xA0000000. One event pair per run. Blackhole and Quasar "
    "only. With -r writes riscv_pmc_report.csv",
)
RISCV_PMC_DM = CounterCapture(
    "--profiler-capture-riscv-pmc-dm",
    "riscv_pmc_dm_events",
    "TT_METAL_PROFILE_RISCV_PMC_DM",
    "Event selects of the Quasar data-movement cores for --profiler-capture-riscv-pmc, which it needs: one to four "
    "values EV3[,EV4[,EV5[,EV6]]], for example 0x201,0x801,0x202,0x402. Without it those cores report only cycles and "
    "retired instructions. Quasar only",
)
NOC_COUNTERS = CounterCapture(
    "--profiler-capture-noc-counters",
    "noc_counters",
    "TT_METAL_PROFILE_NOC_COUNTERS",
    "Capture the NoC interface counters of each Tensix tile: a mask of 1 (master, issued requests and data words), 2 "
    "(slave, served ones) and 4 (atomics), or on for master and slave. All three groups fit one run. Wormhole, "
    "Blackhole and Quasar. With -r writes noc_counters_report.csv",
)
ROUTER_COUNTERS = CounterCapture(
    "--profiler-capture-router-counters",
    "router_counters",
    "TT_METAL_PROFILE_ROUTER_COUNTERS",
    "Capture the NoC router counters of each Tensix tile: on (every port, its virtual channels added up) or a mask of "
    "virtual channel bits 0-15, port bits 16-23 and bit 24 to keep the channels apart, for example 0x30002. At most 32 "
    "values per launch. Blackhole and Quasar only. With -r writes router_counters_report.csv",
)
COUNTER_CAPTURES = (RISCV_PMC, RISCV_PMC_DM, NOC_COUNTERS, ROUTER_COUNTERS)


def add_counter_capture_options(parser):
    for capture in COUNTER_CAPTURES:
        parser.add_option(capture.option, dest=capture.dest, action="store", type="string", help=capture.help)


def _llk_headers():
    try:
        from tt_llk_perf import headers
    except ImportError:
        sys.path.append(str(Path(__file__).resolve().parents[2] / "tt_metal" / "tt-llk" / "tools" / "python"))
        from tt_llk_perf import headers
    return headers


def _numbers(capture, text, max_count) -> List[int]:
    parts = text.split(",")
    if len(parts) > max_count or not all(_U32.fullmatch(p) and int(p, 0) <= 0xFFFFFFFF for p in parts):
        expected = f"one to {max_count} comma separated 32-bit numbers" if max_count > 1 else "on or a 32-bit number"
        raise ValueError(f"{capture.option}={text}: expected {expected} (hex accepted)")
    return [int(p, 0) for p in parts]


def _check_distinct(capture, text, events):
    selected = [e for e in events if e != 0]
    if len(set(selected)) != len(selected):
        raise ValueError(f"{capture.option}={text} gives two counters the same event select")


def check_riscv_pmc_events(text, arch):
    if arch is not None and arch.startswith("wormhole"):
        raise ValueError(
            f"{RISCV_PMC.option} is only supported on Blackhole and Quasar: the Wormhole RISC-V cores have no "
            "performance counters"
        )
    events = _numbers(RISCV_PMC, text, 2)
    if not any(events):
        raise ValueError(f"{RISCV_PMC.option}={text} selects no event; give at least one select that is not 0")
    _check_distinct(RISCV_PMC, text, events)


def check_riscv_pmc_dm_events(text, arch):
    if arch is not None and arch != "quasar":
        raise ValueError(
            f"{RISCV_PMC_DM.option} is only supported on Quasar: the data-movement cores of {arch} take the selects of "
            f"{RISCV_PMC.option}"
        )
    _check_distinct(RISCV_PMC_DM, text, _numbers(RISCV_PMC_DM, text, 4))


def check_noc_counter_groups(text, arch):
    groups = 3 if text == "on" else _numbers(NOC_COUNTERS, text, 1)[0]
    if not 1 <= groups <= 7:
        raise ValueError(
            f"{NOC_COUNTERS.option}={text}: expected on or a mask of 1 (master), 2 (slave) and 4 (atomics)"
        )


def check_router_selection(text, arch):
    if arch is not None and arch.startswith("wormhole"):
        raise ValueError(
            f"{ROUTER_COUNTERS.option} is only supported on Blackhole and Quasar: Wormhole has no router counters"
        )
    headers = _llk_headers()
    consts = headers.router_constants()
    everything = consts["VC_MASK_ALL"] | consts["BANKS_ALL"]
    mask = everything if text == "on" else _numbers(ROUTER_COUNTERS, text, 1)[0]
    if mask & ~(everything | consts["PER_VC"]):
        raise ValueError(
            f"{ROUTER_COUNTERS.option}={text}: expected on or a mask of virtual channel bits 0-15, port bits 16-23 and "
            "the keep-apart bit 24"
        )
    if not mask & consts["VC_MASK_ALL"] or not mask & consts["BANKS_ALL"]:
        raise ValueError(
            f"{ROUTER_COUNTERS.option}={text} needs at least one virtual channel (bits 0-15) and one port (bits 16-23)"
        )
    if arch is None:
        return  # the number of ports depends on it; the runtime checks the rest
    table = headers.router_counter_table(arch)
    selected = headers.router_option(arch, mask)
    if not selected.banks:
        raise ValueError(
            f"{ROUTER_COUNTERS.option}={text} selects no port: {arch} has {len(table.banks)}, from bit 16 up"
        )
    values = table.num_nocs * len(selected.banks) * (len(selected.vcs) if selected.per_vc else 1)
    if values > consts["MAX_VALUES"]:
        raise ValueError(
            f"{ROUTER_COUNTERS.option}={text} captures {values} values per launch on {arch}, at most "
            f"{consts['MAX_VALUES']} fit; select fewer ports or virtual channels, or clear bit 24"
        )


_CHECKS = {
    RISCV_PMC: check_riscv_pmc_events,
    RISCV_PMC_DM: check_riscv_pmc_dm_events,
    NOC_COUNTERS: check_noc_counter_groups,
    ROUTER_COUNTERS: check_router_selection,
}


def _conflicting_profiler(options) -> Optional[str]:
    """The profiler in use that a counter capture cannot run with, None without one."""
    if options.device_trace_profiler:
        return "--device-trace-profiler"
    for env_var in ("TT_METAL_TRACE_PROFILER", "TT_METAL_STREAMING_PROFILER"):
        if os.environ.get(env_var, "").startswith("1"):
            return env_var
    return None


def apply_counter_captures(options):
    """Check the requested captures and export each one to the workload. ValueError names the option that cannot apply.
    A capture variable set without its option is dropped, as tracy does with TT_METAL_PROFILE_PERF_COUNTERS."""
    requested = {c: getattr(options, c.dest) for c in COUNTER_CAPTURES if getattr(options, c.dest) is not None}
    for capture in COUNTER_CAPTURES:
        if capture not in requested and capture.env_var in os.environ:
            logger.warning(
                f"Ignoring {capture.env_var} from the environment; pass {capture.option} to capture these counters."
            )
            del os.environ[capture.env_var]
    if not requested:
        return
    if RISCV_PMC_DM in requested and RISCV_PMC not in requested:
        raise ValueError(f"{RISCV_PMC_DM.option} needs {RISCV_PMC.option}")
    conflict = _conflicting_profiler(options)
    if conflict is not None:
        names = ", ".join(c.option for c in requested)
        raise ValueError(f"{names} cannot be combined with {conflict}")
    # The inner --no-capture-tool run inherits what the outer one checked.
    if options.noCapture and all(os.environ.get(c.env_var) == text for c, text in requested.items()):
        return

    for capture in COUNTER_CAPTURES:
        os.environ.pop(capture.env_var, None)  # the option's value replaces it, and architecture detection runs without
    arch = None if list(requested) == [NOC_COUNTERS] else detect_device_arch()
    if arch is None and list(requested) != [NOC_COUNTERS]:
        logger.warning(
            "Could not detect the device architecture, so a counter selection it does not support fails only when the "
            f"workload starts; set {' or '.join(ARCH_ENV_VARS)} to check it here."
        )
    for capture, text in requested.items():
        _CHECKS[capture](text, arch)
    for capture, text in requested.items():
        os.environ[capture.env_var] = text
        logger.info(f"Setting {capture.env_var}={text}")
