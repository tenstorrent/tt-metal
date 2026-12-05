# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The bus-bar stage: the tier's BUSBAR_STEPS (tiers.py), each a clock-checked quiet then one of metal's loads,
with the trays' HSCs polled throughout (HEALTH_CHECK.md, "Bus-bar stage"). A lost chip ends the loads; each leg
writes its name and boot_id to LEG_FILE, which a reboot keeps, so the next run can say the host rebooted during it."""
from __future__ import annotations

import functools
import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from . import sensors
from .captures import SEL_POWER_RE, _read, capture_events, poll_hsc
from .common import SUITE_DIR, call_hook, kill_process_group, log, run_group
from .device_tests import SLOW_DISPATCH, resolve_pytest
from .end_open import FAIL_LINE
from .eth_status import resolve_triage_python, sysfs_chip_bdfs
from .galaxy import format_bdf
from .model import FAIL, PASS, SKIP, WARN, Check, Phase, setup_error
from .resets import recount_chips

# Checks this stage emits; a step's own check is BUSBAR + its step name.
BUSBAR = "busbar_"
BUSBAR_BRICK_VOUT = "busbar_brick_vout"
BUSBAR_CHIP_LOST = "busbar_chip_lost"
BUSBAR_HANG = "busbar_hang"
BUSBAR_HSC_POLL = "busbar_hsc_poll"
BUSBAR_HSC_TRIP = "busbar_hsc_trip"
BUSBAR_LINK_FAULT = "busbar_link_fault"
BUSBAR_NUMERIC = "busbar_numeric"
BUSBAR_PCIE_LINK = "busbar_pcie_link"
BUSBAR_QUIET_CLOCK = "busbar_quiet_clock"
BUSBAR_REBOOT = "busbar_reboot"

QUIET_MHZ = 800  # a quiet counts only once every chip's AICLK is at or under this
VMIN_RAISED_MV = 760  # a stored vdd_min at or over this is already raised
QUIET_CAP_S = 300
BRINGUP_S = 600  # a load's bring-up and compile, on top of its step length
HANG_GRACE_S = 60  # past the load's own --timeout: only a chip that never answers is a hang
VOUT_LOW_V = 12.1  # a brick still at its 12.00 V default
LEG_FILE = Path(f"/var/tmp/health-check-{os.getuid()}/busbar_leg.json")
BOOT_S = 1800  # power loss to the next boot, on top of the leg's own end
STOP_GRACE_S = 5  # TERM then KILL, inside the wrapper's 10 s TERM-to-KILL
PCC_RE = re.compile(r"Device (\d+) PCC: (?!1\.0\b)(\S+)")
XCHIP_RE = re.compile(r"Device (\d+) output differs from the other chips")
SYNC_RE = re.compile(r"(Start|End) sync device id: (\d+)")
SYS = Path("/sys")
GALAXY_DIR = SUITE_DIR / "galaxy"  # the programs of a "part" step (tiers.parts_plan)
READBACKS = ("chunk_sched.py", "numeric_report.py")  # the readback programs a galaxy_dir needs too
READBACK_S = 60  # each readback report's own bound
PINPOINT_S = 300  # the numeric pinpoint's own time budget after a numeric FAIL
TAIL_LINES = 40  # the part's own last lines, where a CCL error shows
ETH_TIMEOUT = r"Timed out while waiting for active ethernet core"
CCL_ERR = re.compile(
    ETH_TIMEOUT + r"|\| *critical *\|.*erisc"
    r"|(Traceback|^\s*File \"|RuntimeError|TT_THROW).*(all_gather|reduce_scatter|fabric|erisc|ccl)"
    r"|(all_gather|reduce_scatter|fabric|erisc|ccl).*(Traceback|RuntimeError|TT_THROW)",
    re.I,
)
HANG_ERR = re.compile(r"device timeout|potential hang detected", re.I)
HARDWARE_ERR = re.compile(
    ETH_TIMEOUT + "|" + HANG_ERR.pattern, re.I
)  # errors a crash of the test itself cannot produce
# A step that could not run for want of a part of the install (an option or test the runtime lacks, a kernel build error).
SETUP_ERR = re.compile(
    r"unrecognized arguments: [^\n]*|ERROR: (?:file or directory )?not found: [^\n]*"
    r"|fatal error: [^\n]*No such file or directory|Failed to (?:build|compile)[^\n]*|No module named [^\n]*",
    re.I,
)
LOG_LEVEL = re.compile(r"\| *(info|warning|debug|trace) *\|", re.I)  # a logged line, not an error

_ALLGATHER = "tests/ttnn/unit_tests/operations/ccl/blackhole_CI/galaxy/galaxy_nightly/test_all_gather_minimal_matmul_fabric2d_bh.py"


DIDT_RUNNER_CONFIG = Path(
    "tests/didt/runner_configs/daily.json"
)  # the DIDT runner's config (device_tests DIDT_RUNNERS)
DIDT_NODE = "tests/didt/test_minimal_matmul.py::test_minimal_matmul[blackhole-bf16_HiFi2-galaxy]"


def _didt_node(tt_metal: Path) -> str:
    """The pytest node the DIDT runner's nd:minimal step runs (bf16_HiFi2 matmul on the whole galaxy), or DIDT_NODE."""
    try:
        steps = json.loads((tt_metal / DIDT_RUNNER_CONFIG).read_text())["steps"]
        return next(st["ids"][0] for st in steps if st["key"] == "nd:minimal")
    except (OSError, ValueError, KeyError, IndexError, StopIteration, TypeError):
        return DIDT_NODE


def _didt(tt_metal: Path, s: int) -> tuple[list[str], dict]:
    # The DIDT runner's matmul, sized to *s* seconds here (it resets the galaxy and runs its own iteration count, so
    # the runner itself is not run): about 14 iterations a second; one determinism check at each end keeps it a burst.
    n = max(51, s * 14)
    args = [_didt_node(tt_metal), "--didt-workload-iterations", str(n), "--determinism-check-interval", str(n - 1)]
    args += ["-s", "--timeout", str(s + BRINGUP_S)]
    path = os.pathsep.join(filter(None, [str(SUITE_DIR), os.environ.get("PYTHONPATH")]))
    return [resolve_pytest(tt_metal) or "pytest", *args, "-p", "diag.xchip"], {"PYTHONPATH": path}


def _max_util(tt_metal: Path, s: int) -> tuple[list[str], dict]:
    # 92 % FPU and DRAM, no duty cycle. Slow dispatch, as the DIDT runner's maxutil step runs it: fast dispatch refuses
    # the active-ETH kernels this test streams DRAM from. A slow-dispatch launch waits on every chip, so each one
    # carries about 70 ms of compute (50000 loops; 5000 took about 7 ms) to keep the gaps short: about 6 iterations a
    # second, an estimate from the runner's maxutil step (2000 short iterations in about 4 min) that errs towards
    # ending early, as an overrun is judged a hang.
    env = {"FPU_UTILIZATION_PCT": 92, "DRAM_UTILIZATION_PCT": 92, "DUTY_CYCLE_PCT": 100, "SUPER_SYNC": 0}
    env |= {"NUM_WL_LOOPS": 50000, "NUM_ITERATIONS": s * 6}
    binary = tt_metal / "build_Release" / "test" / "didt" / "unit_tests_didt_max_util"
    return [str(binary), "--gtest_filter=*MaxUtilWorkload_AllDevices"], SLOW_DISPATCH | {
        f"MAX_UTIL_{k}": str(v) for k, v in env.items()
    }


def _allgather(tt_metal: Path, s: int) -> tuple[list[str], dict]:
    k = "SP8xTP4-mesh and linear_tp and kda_input_projection"
    return [resolve_pytest(tt_metal) or "pytest", _ALLGATHER, "-k", k, "-s", "--timeout", str(s + BRINGUP_S)], {}


def _pcie_bw(tt_metal: Path, s: int) -> tuple[list[str], dict]:
    binary = tt_metal / "build_Release" / "test" / "tt_metal" / "unit_tests_data_movement"
    return [str(binary), "--gtest_filter=*PCIeReadBandwidth:*PCIeWriteBandwidthSweep"], {}


# Each load: (tt_metal, seconds) -> (command, extra env). "power_virus" and "hook:<name>" are the hook's; "part" is the
# step's own argv (part_cmd).
LOADS: dict[str, Callable[[Path, int], tuple[list[str], dict]] | None] = dict(
    didt=_didt, max_util=_max_util, allgather=_allgather, pcie_bw=_pcie_bw, power_virus=None, part=None
)
HOOK_LOAD_RE = re.compile(r"hook:([a-z0-9_]+)")


def hook_load(load: str) -> str | None:
    """The hook's name for a load the hook runs ("power_virus", "hook:<name>"), else None."""
    m = HOOK_LOAD_RE.fullmatch(load)
    return m.group(1) if m else ("power_virus" if load == "power_virus" else None)


IP_BY_LOAD = {"pcie_bw": "pcie", "allgather": "eth"}


def setup_gap(cmd: list[str], proc, text: str) -> str | None:
    """Why a step could not run for want of a part of the install (a binary not built, a program that did not start, a pytest
    option or test the runtime lacks, a kernel build error), else None."""
    exe = Path(cmd[0])
    if exe.is_absolute() and not exe.exists():
        return f"{exe.name} is not built ({exe})"
    if proc is None:
        return f"{exe.name} did not start: {(text.strip().splitlines() or ['no output'])[-1][:200]}"
    m = SETUP_ERR.search(text)
    return m.group(0)[:200] if m else None


def part_ok(argv, gdir: Path | None = None) -> bool:
    """A part's argv is empty or a program of ``gdir`` (galaxy/ unless the caller names its own) with string args."""
    return not argv or (
        all(isinstance(a, str) for a in argv)
        and Path(argv[0]).name == argv[0]
        and (Path(gdir or GALAXY_DIR) / argv[0]).is_file()
    )


def part_cmd(tt_metal: Path, argv: tuple[str, ...], out: Path, gdir: Path | None = None) -> tuple[list[str], dict]:
    """(command, extra env) of a part step: its ``gdir`` program under ttnn's python, {out} its output directory."""
    out.mkdir(parents=True, exist_ok=True)
    args = [a.replace("{out}", str(out)) for a in argv[1:]]
    return [resolve_triage_python(tt_metal), str(Path(gdir or GALAXY_DIR) / argv[0]), *args], {}


def readback_lines(argv: tuple[str, ...], out: Path, gdir: Path | None = None) -> list[str]:
    """The per-chip lines of a part's readbacks, which its log does not print: chunk_sched's report of its rows (NUMERIC,
    QUIET, CHUNK and L1 FAIL by BDF and tray) and, for a ub0_repro.py part, numeric_report's of its result."""
    cmds = []
    if (out / "rows.jsonl").is_file():
        cmds.append(["chunk_sched.py", "report", str(out / "rows.jsonl")])
    if argv[0] == "ub0_repro.py" and (out / "result.json").is_file():
        cmds.append(["numeric_report.py", str(out / "result.json")])
    lines: list[str] = []
    for c in cmds:
        try:
            r = subprocess.run(
                [sys.executable, str(Path(gdir or GALAXY_DIR) / c[0]), *c[1:]],
                capture_output=True,
                text=True,
                timeout=READBACK_S,
            )
            lines += r.stdout.splitlines()
        except (
            OSError,
            subprocess.SubprocessError,
        ) as e:  # an unreadable row file is no finding: the rc still judges it
            lines.append(f"readback report not read: {e!r}")
    return lines


def _chunk_sched(gdir: Path | None = None):
    """``gdir``'s chunk_sched, the module whose report judges these rows (it imports only the standard library)."""
    return _load_sched(Path(gdir or GALAXY_DIR) / "chunk_sched.py")


@functools.cache
def _load_sched(path: Path):
    """Loaded once per path: chunk_sched puts its own directory on sys.path each time it loads."""
    spec = importlib.util.spec_from_file_location(f"chunk_sched_{abs(hash(str(path)))}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rows(path: Path) -> list[dict]:
    """The JSON rows of a part's rows.jsonl (none when it is missing); a line that is not a row is skipped."""
    out = []
    for ln in path.read_text(errors="replace").splitlines() if path.is_file() else ():
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        if isinstance(r, dict):
            out.append(r)
    return out


def chunk_of(rows: Path, gdir: Path | None = None, numeric: bool = False) -> dict:
    """{"chunk": k, "chunks": n} (1-based) from chunk_sched's rows of the part: the first chunk whose verify read a chip
    wrong when ``numeric``, else the chunk the load was in when it stopped; {} for a step with no chunk rows."""
    sched, rs = _chunk_sched(gdir), _rows(rows)
    n = sched.nchunks(rs)
    firsts = [c["first_chunk"] for c in sched.numeric([r for r in rs if r.get("event") == "verify"]).values()]
    ks = [k for k in firsts if k is not None] if numeric else []
    ks = ks or [r["k"] for r in rs if r.get("event") == "chunk" and isinstance(r.get("k"), int)][-1:]
    return {"chunk": min(ks) + 1, "chunks": n} if ks and n else {}


def numeric_pinpoint(tt_metal: Path, bad: dict[str, str], out: Path, gdir: Path | None = None) -> list[str]:
    """After a numeric FAIL: numeric_pinpoint.py narrows each failing chip's fault to a unit, core and k/N
    (the load's step has ended, the devices are free); its NUMERIC-PINPOINT lines, [] when it cannot run."""
    g = Path(gdir or GALAXY_DIR)
    out.mkdir(parents=True, exist_ok=True)
    numeric, result = out / "numeric.txt", out / "pinpoint.json"
    numeric.write_text("".join(f"NUMERIC FAIL {b} (tray ?): {why}\n" for b, why in bad.items()))
    py = resolve_triage_python(tt_metal)
    try:
        subprocess.run(
            [py, str(g / "numeric_pinpoint.py"), "--numeric", str(numeric), "--result", str(result)],
            capture_output=True,
            text=True,
            timeout=PINPOINT_S + READBACK_S,
            cwd=g,
        )
        r = subprocess.run(
            [sys.executable, str(g / "pinpoint_verdict.py"), "report", str(numeric), "-", str(result)],
            capture_output=True,
            text=True,
            timeout=READBACK_S,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return [ln for ln in r.stdout.splitlines() if ln.startswith("NUMERIC-PINPOINT ")]


def ccl_error(lines: list[str]) -> bool:
    """True when a CCL or hang error (not a logged info line) is in *lines*."""
    return any((CCL_ERR.search(ln) or HANG_ERR.search(ln)) and not LOG_LEVEL.search(ln) for ln in lines)


def hardware_error(lines: list[str]) -> bool:
    """True when *lines* hold an ethernet timeout or a hang error (not a logged info line): evidence of a fault that a
    crash of the test does not produce, unlike a traceback or a TT_THROW line, which a setup error comes with too."""
    return any(HARDWARE_ERR.search(ln) and not LOG_LEVEL.search(ln) for ln in lines)


def rows_link_fault(rows: Path, gdir: Path | None = None) -> bool:
    """True when chunk_sched's per-chip numeric over a failed part step's rows names CCL parts alone on every chip that
    mismatched. A chip that fails a chip-local part, or mismatches with no part named, is a numeric fault and spreads h3
    to the others; a plain error is not a link fault."""
    sched = _chunk_sched(gdir)
    verifies = [r for r in _rows(rows) if r.get("event") == "verify"]
    bad = [c for c in sched.numeric(verifies).values() if c["parts"] or c["mismatched"]]
    return bool(bad) and all(c["parts"] and c["parts"] <= sched.CCL_PARTS for c in bad)


def _add(phase: Phase, name: str, status: str, details: str, **kw) -> None:
    phase.add(Check(name=name, status=status, details=details, **kw))


def _read_by_chip(sys_root: Path, read: Callable[[Path], str]) -> dict[str, str]:
    """read(the chip's PCI device dir) by formatted BDF; chips whose read fails are left out."""
    out = {}
    for n in sorted((sys_root / "class" / "tenstorrent").glob("tenstorrent!*")):
        try:
            out[format_bdf((n / "device").resolve().name)] = read(n)
        except (OSError, ValueError, IndexError):
            pass
    return out


def chip_clocks(sys_root: Path = SYS) -> dict[str, int]:
    """Each chip's AICLK in MHz."""
    return _read_by_chip(sys_root, lambda n: int((n / "tt_aiclk").read_text().split()[0]))


# Each chip's stored vdd_min (mV) from its SPI firmware table (cmfwcfg chip_limits); reads only.
_VDD_MIN_PY = """import pyluwen
for c in pyluwen.detect_chips():
    try:
        print(c.get_pci_bdf(), c.as_bh().decode_boot_fs_table("cmfwcfg")["chip_limits"]["vdd_min"])
    except Exception:
        pass
"""


def stored_vdd_min() -> dict[str, int]:
    """Each chip's stored vdd_min in mV by formatted BDF; {} where pyluwen cannot read it."""
    try:
        cp = subprocess.run([sys.executable, "-c", _VDD_MIN_PY], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return {}
    pairs = (ln.split() for ln in cp.stdout.splitlines())
    return {format_bdf(p[0]): int(p[1]) for p in pairs if len(p) == 2 and p[1].isdigit()}


def links(sys_root: Path = SYS) -> dict[str, str]:
    """Each chip's PCIe link as 'speed xwidth'."""
    rd = lambda n, f: (n / "device" / f).read_text().strip()
    return _read_by_chip(sys_root, lambda n: f"{rd(n, 'current_link_speed')} x{rd(n, 'current_link_width')}")


def boot_id() -> str:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return ""


def wait_quiet(stop: threading.Event, sys_root: Path = SYS, cap_s: float | None = None) -> list[str]:
    """Wait until every chip's AICLK is at or under QUIET_MHZ; the chips still over it at the cap."""
    deadline = time.monotonic() + (QUIET_CAP_S if cap_s is None else cap_s)
    while True:
        hot = sorted(b for b, mhz in chip_clocks(sys_root).items() if mhz > QUIET_MHZ)
        if not hot or time.monotonic() >= deadline or stop.is_set():
            return [] if stop.is_set() else hot
        stop.wait(2)


def numeric_faults(text: str, bdfs: dict[int, str]) -> dict[str, str]:
    """Chips a didt log names as wrong (a determinism mismatch or a cross-chip outlier): BDF -> first line."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        m = PCC_RE.search(line) or XCHIP_RE.search(line)
        if m:
            dev = int(m.group(1))
            out.setdefault(format_bdf(bdfs.get(dev, f"device {dev}")), line.strip()[-160:])
    return out


def hung_chip(text: str, bdfs: dict[int, str]) -> str:
    """The chip whose device sync started last and never ended, else ""."""
    open_ids: list[int] = []
    for kind, dev in SYNC_RE.findall(text):
        if kind == "Start":
            open_ids.append(int(dev))
        elif int(dev) in open_ids:
            open_ids.remove(int(dev))
    return format_bdf(bdfs.get(open_ids[-1], f"device {open_ids[-1]}")) if open_ids else ""


def sel_power_lines(dry_run: bool) -> list[str] | None:
    out, _ = _read(["ipmitool", "sel", "elist"], dry_run)
    return None if out is None else [ln.strip() for ln in out.splitlines() if SEL_POWER_RE.search(ln)]


def boot_time() -> float:
    return time.time() - float(Path("/proc/uptime").read_text().split()[0])


def check_last_boot(phase: Phase, logs_dir: Path) -> None:
    """A leg file left by another boot that started before the leg's end: the host rebooted during that leg. It is a FAIL
    only when this run (logs_dir) wrote the leg; a leg of an earlier run is reported as carried over (WARN). A later
    boot (a killed run left the file, or the host stayed off past the leg's end) is a WARN either way."""
    try:
        leg = json.loads(LEG_FILE.read_text())
    except (OSError, ValueError):
        return
    if leg.get("boot_id") and leg["boot_id"] != boot_id():
        name = leg.get("leg", "?")
        if boot_time() > leg.get("until", float("inf")):
            why = f"host booted after {name}'s window; see SEL"
            _add(phase, BUSBAR_REBOOT, WARN, why, data=leg, ip="other")
        elif leg.get("run") != str(logs_dir):
            why = f"host rebooted during {name} of an earlier run (carried over, not this run's power virus); see SEL"
            _add(phase, BUSBAR_REBOOT, WARN, why, data=leg, ip="other")
        else:
            why = f"host rebooted during {name} -> POWER: PSU/feed, see SEL"
            _add(phase, BUSBAR_REBOOT, FAIL, why, data=leg, ip="other", cause="POWER")
    LEG_FILE.unlink(missing_ok=True)


def run_busbar(
    tt_metal: Path,
    steps: tuple,
    phase: Phase,
    bmc: sensors.Bmc,
    hook: str | None,
    dry_run: bool,
    logs_dir: Path,
    sys_root: Path = SYS,
    period: float = sensors.POLL_S,
    gdir: Path | None = None,
    quiet_cap_s: float | None = None,
) -> None:
    """Run the bus-bar steps into ``phase``. The bricks are read once at idle; the poll reads only HSCs. A part step
    runs its program from ``gdir`` (the caller's stage config galaxy_dir, else galaxy/). *quiet_cap_s* (smoke) caps
    each step's clock-checked quiet in place of QUIET_CAP_S: a chip still over QUIET_MHZ then is logged, not a WARN."""
    if dry_run:
        for st in steps:
            data = {**({"argv": list(st.argv)} if st.argv else {}), **({"env": dict(st.env)} if st.env else {})}
            _add(phase, BUSBAR + st.name, SKIP, f"(dry) {st.load} {st.load_s} s", data=data)
        return
    check_last_boot(phase, logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    old = None
    if threading.current_thread() is threading.main_thread():
        # Set from a thread: Event.set inside the handler could deadlock on stop.wait's lock.
        old = signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=stop.set).start())
    poll, poll_stop = sensors.Poll(), threading.Event()
    poller = threading.Thread(target=poll_hsc, args=(bmc, poll, poll_stop, period), daemon=True)
    try:
        bricks = sensors.read_bricks(bmc) if not bmc.why else {}
        low = [f"{n} {v:.2f} V" for n, (v, _i) in sorted(bricks.items()) if v is not None and v < VOUT_LOW_V]
        if low:
            why = f"bricks {', '.join(low)} at idle -> POWER: set brick VOUT to 12.24/12.35 V"
            _add(phase, BUSBAR_BRICK_VOUT, WARN, why, ip="other")
        tp = sensors.read_power(bmc, bricks=False)  # trips already latched before the stage are not new
        pre = {k: set(h.flags) for k, h in tp.hsc.items() if h} if tp else {}
        poller.start()
        _run_steps(tt_metal, steps, phase, poll, hook, stop, logs_dir, sys_root, gdir, quiet_cap_s)
    finally:
        poll_stop.set()
        if poller.is_alive():
            poller.join(30)
        if old is not None:
            signal.signal(signal.SIGTERM, old)
        LEG_FILE.unlink(missing_ok=True)
    _judge_poll(phase, poll, bmc, pre)
    if stop.is_set() and old is not None:
        os.kill(os.getpid(), signal.SIGTERM)  # the run was asked to end: pass it on, no later stage starts


def _run_steps(tt_metal, steps, phase, poll, hook, stop, logs_dir, sys_root, gdir=None, quiet_cap_s=None) -> None:
    bdfs = sysfs_chip_bdfs(sys_root)
    _, missing0 = recount_chips(sys_root)
    links0, boot0 = links(sys_root), boot_id()
    sel0 = sel_power_lines(False)
    peak: dict[str, int] = {}  # each chip's highest AICLK during the step's load
    LEG_FILE.parent.mkdir(parents=True, exist_ok=True)
    for st in steps:
        if call_hook(hook, "before", st.name, "-", logs_dir, False, tt_metal) == 1:
            _add(phase, BUSBAR + st.name, SKIP, "skipped by the hook (before: rc 1)")
            call_hook(hook, "after", st.name, "skip", logs_dir, False, tt_metal)
            continue
        poll.step = f"{st.name} quiet"
        hot = wait_quiet(stop, sys_root, quiet_cap_s)
        if hot and quiet_cap_s is not None:
            log(
                f"busbar {st.name}: AICLK over {QUIET_MHZ} MHz at the {quiet_cap_s:g} s quiet cap (smoke): "
                + ", ".join(hot)
            )
        elif hot:
            why = f"AICLK still over {QUIET_MHZ} MHz after {QUIET_CAP_S} s before {st.name}: {', '.join(hot)}"
            _add(phase, BUSBAR_QUIET_CLOCK, WARN, why, parts=hot, ip="asic")
        stop.wait(st.quiet_s)
        if stop.is_set():
            call_hook(hook, "after", st.name, "stopped", logs_dir, False, tt_metal)
            break
        poll.step = st.name
        t0 = time.time()
        until = t0 + st.load_s + BRINGUP_S + HANG_GRACE_S + BOOT_S
        LEG_FILE.write_text(
            json.dumps({"leg": st.name, "run": str(logs_dir), "boot_id": boot0, "t": t0, "until": until})
        )
        log_path = logs_dir / f"busbar_{st.name}.log"
        peak.clear()
        name, proc = hook_load(st.load), None
        if name:
            if not hook:
                _add(phase, BUSBAR + st.name, SKIP, f"no --hook: the {st.load} load is the hook's")
                continue
            # The hook runs to its end (its step's length plus call_hook's timeout); a SIGTERM stops the steps after it.
            env = {"HC_HOOK_LOAD": name, **(st.env or {})}
            rc = call_hook(hook, "load", st.name, str(st.load_s), logs_dir, False, tt_metal, env, st.load_s)
            status = "ok" if rc == 0 else "fail"
        else:
            cmd, env = (
                part_cmd(tt_metal, st.argv, logs_dir / st.name, gdir)
                if st.argv
                else LOADS[st.load](tt_metal, st.load_s)
            )
            env = {**env, **(st.env or {})}
            log(f"busbar {st.name}: {st.load} {st.load_s} s")
            tick = lambda: peak.update({b: max(m, peak.get(b, 0)) for b, m in chip_clocks(sys_root).items()})
            # a part runs from its galaxy dir: from a tt-metal tree its JIT takes that tree's kernel sources over the runtime's
            cwd = Path(gdir or GALAXY_DIR) if st.argv else tt_metal
            status, proc = run_group(
                cmd, env, st.load_s + BRINGUP_S + HANG_GRACE_S, log_path, stop, cwd, STOP_GRACE_S, tick
            )
        text = log_path.read_text(errors="replace") if log_path.exists() else ""
        part_fails, tail = [], text.splitlines()[-TAIL_LINES:]  # the tail before the readbacks join the log
        if (
            st.argv and status != "stopped"
        ):  # the readbacks join the log, where numeric_faults and the judgment read them
            extra = readback_lines(st.argv, logs_dir / st.name, gdir)
            if extra and log_path.exists():
                with open(log_path, "a") as f:
                    f.writelines(ln + "\n" for ln in extra)
                text += "".join(ln + "\n" for ln in extra)
            part_fails = [ln.strip() for ln in text.splitlines() if FAIL_LINE.search(ln)]
        data = {"load": st.load, "seconds": round(time.time() - t0)}
        if proc is not None:
            data["rc"] = proc.returncode
        rec = poll.steps.get(st.name, sensors.PollStep())
        for (t, a), amps in sorted(rec.peak_a.items()):  # per HSC: peak current and lowest VIN
            vin = rec.vin_min.get((t, a))
            data[f"tray{t}/{a:#04x}"] = f"{amps:.0f} A" + ("" if vin is None else f", VIN min {vin:.2f} V")
        if status == "hang":
            capture_events(phase, False, logs_dir, datetime.fromtimestamp(t0, timezone.utc))
            chip = hung_chip(text, bdfs)
            data.update(chunk_of(logs_dir / st.name / "rows.jsonl", gdir))
            kill_process_group(proc, STOP_GRACE_S)
            why = f"{chip or 'a chip'} hung in {st.name}, access stopped -> CHIP/BOARD (log {log_path})"
            _add(phase, BUSBAR_HANG, FAIL, why, data=data, parts=[chip] if chip else [], ip="asic")
            part_verdict(st, logs_dir, data, why, hung=True)
            call_hook(hook, "after", st.name, "fail", logs_dir, False, tt_metal)
            break
        if status == "stopped":
            _add(phase, BUSBAR + st.name, WARN, f"stopped by SIGTERM at {st.name}")
            call_hook(hook, "after", st.name, "stopped", logs_dir, False, tt_metal)
            break
        bad, fault = numeric_faults(text, bdfs), False
        failed = bool(status != "ok" or part_fails)
        rows_fault = bool(st.argv) and failed and rows_link_fault(logs_dir / st.name / "rows.jsonl", gdir)
        # a hardware finding wins over a setup error; a hook's load has no command of ours
        hw = name or status == "ok" or bad or part_fails or hardware_error(tail) or rows_fault
        gap = None if hw else setup_gap(cmd, proc, text)
        if gap:
            why = f"{st.load} could not run: {gap}"
            phase.add(setup_error(BUSBAR + st.name, why, **data))
        elif bad:
            # The clock the load ran at and the stored vdd_min say whether a vdd_min raise can still fix it.
            vmin = stored_vdd_min()
            data["aiclk_mhz"] = {b: peak[b] for b in bad if b in peak}
            data["vdd_min_mv"] = {b: vmin[b] for b in bad if b in vmin}
            at = "; ".join(f"{b} AICLK {data['aiclk_mhz'].get(b, '?')} MHz, vdd_min {vmin.get(b, '?')} mV" for b in bad)
            why = f"{', '.join(bad)} wrong output in {st.name} ({at}): {next(iter(bad.values()))}"
            data.update(chunk_of(logs_dir / st.name / "rows.jsonl", gdir, numeric=True))
            data["pinpoint"] = [] if stop.is_set() else numeric_pinpoint(tt_metal, bad, logs_dir / st.name, gdir)
            _add(phase, BUSBAR_NUMERIC, FAIL, why, data=data, parts=sorted(bad), ip="asic")
        else:
            ok = status == "ok" and not part_fails
            why = f"{st.load} {data['seconds']} s" + ("" if ok else f", failed (log {log_path})")
            if part_fails:
                data["fails"], why = part_fails[:20], f"{st.name}: {part_fails[0]}"
            fault = not ok and (rows_fault or bool(st.argv) and ccl_error(tail))
            if fault:
                _add(
                    phase,
                    BUSBAR_LINK_FAULT,
                    FAIL,
                    f"CCL failure in {st.name}, not chip-local: {why}",
                    data=data,
                    ip="eth",
                )
            else:
                _add(phase, BUSBAR + st.name, PASS if ok else FAIL, why, data=data, ip=IP_BY_LOAD.get(st.load, "other"))
        passed = status == "ok" and not bad and not part_fails
        part_verdict(st, logs_dir, data, why, link=fault, fails=part_fails, ok=passed)
        call_hook(
            hook,
            "after",
            st.name,
            "pass" if passed else "fail",
            logs_dir,
            False,
            tt_metal,
        )
        lost, sel0 = _after_step(phase, st.name, missing0, links0, sel0, sys_root)
        if lost:
            break


def part_verdict(st, logs_dir: Path, data: dict, why: str, hung=False, link=False, fails=(), ok=False) -> None:
    """A part step's verdict, busbar_<step>.json in the logs directory, written before the hook's after event reads it:
    step, ok, hung, link_fault, fails (its FAIL lines), seconds, why and log. A step that is not a part writes none."""
    if st.argv:
        out = {"step": st.name, "ok": ok, "hung": hung, "link_fault": link, "fails": list(fails)[:20]}
        out |= {"seconds": data["seconds"], "why": why, "log": str(logs_dir / f"busbar_{st.name}.log")}
        (logs_dir / f"busbar_{st.name}.json").write_text(json.dumps(out) + "\n")


def _after_step(phase, step, missing0, links0, sel0, sys_root) -> tuple[bool, list | None]:
    """Recount, re-read links and SEL: (a chip is gone, so the loads end; the next SEL baseline)."""
    lost = [b for b in recount_chips(sys_root)[1] if b not in missing0]
    if lost:
        why = f"{len(lost)} chip(s) gone from PCIe after {step}: {', '.join(lost)}; the device loads end here"
        _add(phase, BUSBAR_CHIP_LOST, FAIL, why, parts=lost, ip="pcie")
    now = links(sys_root)
    down = sorted(b for b, l in links0.items() if b in now and now[b] != l)
    if down:
        why = f"link changed after {step}: " + ", ".join(f"{b} {links0[b]} -> {now[b]}" for b in down)
        _add(phase, BUSBAR_PCIE_LINK, WARN, why, parts=down, ip="pcie")
        links0.update(now)
    sel = sel_power_lines(False)
    if sel0 is not None and sel is not None and len(sel) > len(sel0):
        why = f"host power event during {step} -> POWER: PSU/feed, see SEL: {sel[-1][:160]}"
        _add(phase, BUSBAR_REBOOT, FAIL, why, ip="other", cause="POWER")
    return bool(lost), (sel0 if sel is None else sel)


def _judge_poll(phase: Phase, poll: sensors.Poll, bmc: sensors.Bmc, pre: dict) -> None:
    """An HSC trip in any step, not set before the stage, is a FAIL on its tray; poll gaps are a WARN; no reads is a SKIP."""
    if not any(rec.flags for rec in poll.steps.values()):
        _add(phase, BUSBAR_HSC_POLL, SKIP, f"no HSC reads: {bmc.why or 'none answered'}")
        return
    for step, rec in poll.steps.items():
        for (t, a), flags in sorted(rec.flags.items()):
            trips = sorted((flags - pre.get((t, a), set())) & sensors.TRIPS)
            if trips:
                amps = rec.peak_a.get((t, a))
                at = "" if amps is None else f" at {amps:.0f} A"
                why = f"tray {t} 12 V feed (HSC {a:#04x}) tripped{at} in {step} ({', '.join(trips)}) -> POWER"
                _add(phase, BUSBAR_HSC_TRIP, FAIL, why, parts=sensors.tray_parts(t), ip="other", cause="POWER")
    if poll.gaps:
        _add(phase, BUSBAR_HSC_POLL, WARN, f"{len(poll.gaps)} poll gap(s); {poll.gaps[-1]}", data={"gaps": poll.gaps})
