# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Shared by the teardown sanity rows: paths, the census, the launch, the deadline, the assertions.

Two launchers: tt-run with tt-metal ranks (``legacy_cmd``, ``solve_cmd``, the Python probe) and plain mpirun with
the probe (``mpi_cmd``, ``sanity_mpi_probe.cpp``). The MPI install is ``TT_SANITY_MPI_PREFIX`` when set (its
bin/mpirun and bin/mpicxx, the probe recompiled against it, so another OpenMPI version or build can be tried),
else the mpirun on PATH and the probe binary the build made (``build/test/tt_metal/distributed/teardown_mpi_probe``).
"""

from __future__ import annotations

import glob
import hashlib
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("TT_METAL_HOME", HERE.parents[4]))
RANK_PROGRAM: list[str] = []  # Set by the rank suite fixture.
# A mock Blackhole dual galaxy: two ranks, no device (CPU only). The suite targets Blackhole, so it uses a
# blackhole mock everywhere; the same descriptor + mapping pairing is already validated by the BH dual-galaxy rows
# of the fabric CPU-only lane. This is a mock topology for the control plane to parse — the teardown behaviour it
# exercises (MPI collectives, errhandler, timeout) is independent of the chip.
BINDING = ROOT / "tests/tt_metal/distributed/config/dual_bh_galaxy_rank_binding.yaml"
MAPPING = (
    ROOT
    / "tt_metal/third_party/tt-cluster-descriptors/blackhole/dual_glx_2.5d_torus/dual_glx_2.5d_torus_cluster_desc_mapping.yaml"
)
# a different Blackhole machine, dropped into one rank's slot to make the two ranks disagree (test_bad_descriptor)
MGD = ROOT / "tt_metal/fabric/mesh_graph_descriptors/dual_bh_galaxy_torus_xy_graph_descriptor.textproto"
PYTHON = os.environ.get("TT_SANITY_PYTHON", "python3")
TTRUN = shutil.which("tt-run") or "tt-run"

# a row that must end gets this long; a row expected to hang today is given up on sooner, it is the whole budget
DEADLINE_END = float(os.environ.get("TT_SANITY_DEADLINE", "90"))
DEADLINE_HANG = float(os.environ.get("TT_SANITY_DEADLINE_HANG", "60"))
SETTLE_S = 1.0  # after the launcher returns, before the census
# how long a job may take to start (the Python import alone takes minutes on a loaded host), on top of a row's deadline
STARTUP_S = float(os.environ.get("TT_SANITY_STARTUP_S", "600"))

RANK_MARK = re.compile(r"\[probe r=(\d+) pid=\d+ t=[\d.]+\] (.*)")


# ---------------------------------------------------------------------------------------------------------------
# census: what of THIS job is alive, and what it left in /dev/shm
# ---------------------------------------------------------------------------------------------------------------
def _procs(tag: str) -> dict:
    """pid -> (comm, args) of this user's processes that belong to THIS job: their environment carries the job's
    unique ``PROBE_PIDDIR`` tag. Every process in the launcher's tree inherits it (the launcher, its ranks, a
    prted, the solver), so the census and cleanup touch only this job — never a concurrent job on the same runner,
    even one PRRTE re-sessioned into its own session, and never this harness's own pytest process. Scoping by the
    tag (not by comm or by a before/after diff of all same-uid processes) is what makes the suite safe to run
    alongside other jobs and in ``--parallel``."""
    out = {}
    uid = os.getuid()
    needle = ("PROBE_PIDDIR=" + tag).encode()
    for p in glob.glob("/proc/[0-9]*"):
        try:
            if os.stat(p).st_uid != uid:
                continue
            if needle not in open(p + "/environ", "rb").read():
                continue
            comm = open(p + "/comm").read().strip()
            args = open(p + "/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        out[int(p.rsplit("/", 1)[1])] = (comm, args[:120])
    return out


def _shm() -> set:
    uid = os.getuid()
    return {f for f in glob.glob("/dev/shm/sm_segment.*") if re.search(rf"\.{uid}\.", f)}


def _session_dirs() -> set:
    """Launcher and rank session directories of this user under the temp root. Open MPI 5 / PRRTE 3 names the
    launcher's ``prterun.<host>.<pid>.<uid>`` (seen here: ``/tmp/prterun.sandbox-rsong-0.1565428.4010/hwloc.sm``);
    older layouts use ``prte.<host>.<uid>/dvm.<pid>`` and ``ompi.<host>.<uid>/...``; the DistributedContext's
    singleton redirect uses ``tt_mpi_singleton.*``. prterun removes its directory on its exit path; a launcher that
    is killed never runs it (P25)."""
    uid = os.getuid()
    tmp = tempfile.gettempdir()
    out = set()
    for pat in (
        f"{tmp}/prterun.*.{uid}",
        f"{tmp}/prte.*.{uid}*/*",
        f"{tmp}/ompi.*.{uid}*/*",
        f"{tmp}/tt_mpi_singleton.*",
    ):
        out.update(glob.glob(pat))
    return out


def _shm_mapped() -> set:
    """Shared-memory segments that some live process still maps — never remove these: they belong to a running
    job (possibly a concurrent one), not to a job that has gone."""
    mapped = set()
    for m in glob.glob("/proc/[0-9]*/maps"):
        try:
            for line in open(m):
                if "sm_segment." in line:
                    mapped.add(line.rsplit(" ", 1)[1].strip())
        except OSError:
            continue
    return mapped


@dataclass
class Result:
    name: str
    cmd: str
    exit: int | None
    wall_s: float
    timed_out: bool
    signal_sent: str
    alive_at_deadline: list
    leftovers: list  # processes still alive SETTLE_S after the launcher returned (or was killed)
    shm_leaked: list
    session_leaked: list = field(default_factory=list)  # launcher session dirs left under /tmp (P25)
    reached: dict = field(default_factory=dict)  # rank -> last marker
    rcs: dict = field(default_factory=dict)  # rank -> [non-success rc lines]
    log: str = ""

    def __str__(self) -> str:
        head = "HANG (killed at %.0f s)" % self.wall_s if self.timed_out else f"exit {self.exit} in {self.wall_s:.1f} s"
        # how the job ended: tt-run's own verdict, so a row that should end gracefully is seen not to have been forced
        if "job forced down" in self.log:
            head += " FORCED"
        elif "outcome=" in self.log:
            head += " graceful"
        bits = [head]
        if self.signal_sent:
            bits.append(self.signal_sent)
        bits.append("reached " + ", ".join(f"r{r}:{m}" for r, m in sorted(self.reached.items())))
        for r, lines in sorted(self.rcs.items()):
            bits.append(f"r{r}: " + "; ".join(lines))
        bits.append("left: " + (", ".join(self.leftovers) if self.leftovers else "nothing"))
        if self.shm_leaked:
            bits.append("shm leaked: %d" % len(self.shm_leaked))
        if self.session_leaked:
            bits.append("session dirs left: %d" % len(self.session_leaked))
        return " | ".join(bits)


def _parse(out: str) -> tuple:
    reached, rcs = {}, {}
    for line in out.splitlines():
        m = RANK_MARK.search(line)
        if not m:
            continue
        r, text = int(m.group(1)), m.group(2).strip()
        reached[r] = text.split(" ", 1)[0]
        if "_rc=" in text and "SUCCESS" not in text and "rc=MPI_SUCCESS" not in text:
            rcs.setdefault(r, []).append(text[:140])
    return reached, rcs


# ---------------------------------------------------------------------------------------------------------------
# launching
# ---------------------------------------------------------------------------------------------------------------
def legacy_cmd(mpi_extra: str = "", mapping: Path = MAPPING, ttrun_extra: tuple = (), *, rank_program=None) -> list:
    """tt-run in legacy mode: the rank binding and the mock descriptor per rank, no solve. ``ttrun_extra`` are tt-run's
    own options (``--job-timeout``, ...); ``mpi_extra`` goes to the launcher through ``--mpi-args``."""
    return [
        TTRUN,
        *ttrun_extra,
        "--rank-binding",
        str(BINDING),
        "--mock-cluster-rank-binding",
        str(mapping),
        "--mpi-args",
        ("--allow-run-as-root --oversubscribe --mca mpi_ft_enable 1 " + mpi_extra).strip(),
        *(RANK_PROGRAM if rank_program is None else rank_program),
    ]


MPI_PREFIX = os.environ.get("TT_SANITY_MPI_PREFIX", "")
MPI_PROBE_SRC = HERE / "sanity_mpi_probe.cpp"
MPI_PROBE_BUILT = ROOT / "build/test/tt_metal/distributed/teardown_mpi_probe"
_MPI_PROBE_CACHE: dict = {}


def mpirun_path() -> str:
    if MPI_PREFIX:
        return str(Path(MPI_PREFIX) / "bin" / "mpirun")
    return shutil.which("mpirun") or "mpirun"


def mpi_installs() -> list:
    """The MPI installs to run the per-install rows against: ``TT_SANITY_MPI_PREFIXES`` (comma-separated) when set,
    else ``TT_SANITY_MPI_PREFIX``, else every ``/opt/openmpi*`` install plus the system one (``/usr``) found on this
    host. The builds differ by machine (source build in the CI images, the openmpi-ulfm .deb on bare metal, the
    distribution's own on every host), so a lane run on each machine type covers each build."""
    listed = os.environ.get("TT_SANITY_MPI_PREFIXES") or MPI_PREFIX
    if listed:
        return [p for p in listed.split(",") if p]
    found = sorted(str(p.parent.parent) for p in Path("/opt").glob("openmpi*/bin/mpirun"))
    if Path("/usr/bin/mpirun").exists():
        found.append("/usr")
    return found or [""]


def mpi_install_id(prefix: str) -> tuple:
    """(one line naming the build, Open MPI major version) for an install, so a row says exactly which build it ran."""
    bindir = Path(prefix) / "bin" if prefix else None

    def first_line(tool: str) -> str:
        exe = str(bindir / tool) if bindir else (shutil.which(tool) or tool)
        try:
            r = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=30)
            return ((r.stdout or "") + (r.stderr or "")).strip().splitlines()[0]
        except (OSError, subprocess.TimeoutExpired, IndexError):
            return ""

    mpirun = first_line("mpirun")
    m = re.search(r"Open MPI[)\s]+v?(\d+)\.", mpirun)
    parts = [mpirun or "no mpirun"]
    prterun = first_line("prterun")
    if prterun:
        parts.append(prterun)
    libs = sorted((Path(prefix) / "lib").glob("libprrte.so.*.*.*")) if prefix else []
    if libs:
        parts.append(f"libprrte md5 {hashlib.md5(libs[0].read_bytes()).hexdigest()[:12]}")
    conf = Path(prefix) / "etc" / "openmpi-mca-params.conf" if prefix else None
    if conf and conf.exists():
        pml = [line.split("=", 1)[1].strip() for line in conf.read_text().splitlines() if re.match(r"\s*pml\s*=", line)]
        parts.append(f"default pml {pml[-1] if pml else 'unset'}")
    return ", ".join(parts), int(m.group(1)) if m else 0


def mpi_probe_path(prefix: str | None = None) -> str:
    """The probe: the build's binary, or one compiled now with the chosen install's mpicxx; skips if neither.
    ``prefix`` picks an install for this call (default: ``TT_SANITY_MPI_PREFIX``)."""
    prefix = MPI_PREFIX if prefix is None else prefix
    key = f"path:{prefix}"
    if key in _MPI_PROBE_CACHE:
        return _MPI_PROBE_CACHE[key]
    if not prefix and MPI_PROBE_BUILT.exists():
        _MPI_PROBE_CACHE[key] = str(MPI_PROBE_BUILT)
        return _MPI_PROBE_CACHE[key]
    mpicxx = os.environ.get("TT_SANITY_MPICXX") or (
        str(Path(prefix) / "bin" / "mpicxx") if prefix else shutil.which("mpicxx")
    )
    if not mpicxx or not Path(mpicxx).exists():
        pytest.skip(
            "no teardown_mpi_probe binary in the build and no mpicxx to compile sanity_mpi_probe.cpp (set TT_SANITY_MPI_PREFIX or TT_SANITY_MPICXX)"
        )
    out = Path(tempfile.mkdtemp(prefix="sanity_mpi_")) / "teardown_mpi_probe"
    subprocess.run([mpicxx, "-O2", "-o", str(out), str(MPI_PROBE_SRC)], check=True)
    _MPI_PROBE_CACHE[key] = str(out)
    return _MPI_PROBE_CACHE[key]


def primary_nic() -> str | None:
    """This host's first real interface (not loopback, a container bridge or an overlay), or None."""
    import socket

    for _, name in sorted(socket.if_nameindex()):  # no ip command needed (CI containers lack it)
        if name.startswith(("lo", "docker", "flannel", "veth", "br-", "cni", "virbr")):
            continue
        try:
            if Path(f"/sys/class/net/{name}/operstate").read_text().strip() in ("up", "unknown"):
                return name
        except OSError:
            continue
    return None


def pinned_tcp_interface() -> list:
    """The interface choice a production line carries: the site's (OMPI_MCA_btl_tcp_if_*) if it made one, else this
    host's real NIC. Unpinned, TCP also tries docker0 / flannel.1 and the ranks may never connect."""
    if os.environ.get("OMPI_MCA_btl_tcp_if_include") or os.environ.get("OMPI_MCA_btl_tcp_if_exclude"):
        return []
    nic = primary_nic()
    return ["--mca", "btl_tcp_if_include", nic] if nic else []


def mpi_cmd(ulfm: bool = True, extra: str = "", btl: str = "self,tcp", np: int = 3) -> list:
    """Direct mpirun with the C probe: the production transport line (btl self,tcp) unless told otherwise."""
    cmd = [mpirun_path()]
    if ulfm:
        cmd += ["--with-ft", "ulfm"]
    cmd += ["-np", str(np), "--oversubscribe", "--bind-to", "none", "--allow-run-as-root", "--tag-output"]
    if btl:
        cmd += ["--mca", "btl", btl]
    cmd += extra.split()
    for v in ("PROBE_SCENARIO", "PROBE_VICTIM", "PROBE_DELAY_MS", "PROBE_SURVIVOR_ACTION", "PROBE_PIDDIR", "PROBE_NP"):
        cmd += ["-x", v]
    return cmd + [mpi_probe_path()]


MPI_BINDING = HERE / "sanity_mpi_binding.yaml"


def ttrun_mpi_cmd(mpi_extra: str = "", np: int = 3, mpi_prefix: str | None = None, ttrun_extra: tuple = ()) -> list:
    """Launch the raw C++ probe THROUGH tt-run (legacy mode, np local ranks), so the row tests tt-run's own teardown:
    its exit code, signal handling and cleanup. tt-run picks the plain launcher and adds --mca btl self,tcp; extra
    group-E settings (a transport, a component, an interface) go through --mpi-args."""
    return [
        TTRUN,
        *ttrun_extra,
        "--rank-binding",
        str(MPI_BINDING),
        "--mpi-args",
        ("--allow-run-as-root --oversubscribe --mca mpi_ft_enable 1 " + mpi_extra).strip(),
        mpi_probe_path(mpi_prefix),
    ]


TT_RUN_RANK = ROOT / "build/tools/scaleout/tt-run-rank"
ULFM_DETECTOR = "--mca mpi_ft_detector true --mca mpi_ft_detector_period 0.2 --mca mpi_ft_detector_timeout 1"


def launcher_cmd(launcher: str, env: dict, np=3, wrapper_args=(), ttrun_extra=(), mpi_extra="") -> list:
    """The probe under tt-run, or under ``mpirun --mca mpi_ft_enable 1 ... tt-run-rank -- <probe>`` (no tt-run)."""
    if launcher == "tt-run":
        return ttrun_mpi_cmd(mpi_extra, ttrun_extra=ttrun_extra)
    if not os.access(TT_RUN_RANK, os.X_OK):
        pytest.skip("tt-run-rank is not built")
    cmd = [mpirun_path(), "--mca", "mpi_ft_enable", "1", "--mca", "btl", "self,tcp", "-np", str(np), "--oversubscribe"]
    cmd += ["--bind-to", "none", "--allow-run-as-root", "--tag-output", *mpi_extra.split()]
    for v in sorted({*env, "PROBE_PIDDIR"}):
        cmd += ["-x", v] if v.startswith(("PROBE_", "TT_RUN_RANK_")) or v == "TT_RUN_LAUNCH_MPI" else []
    return cmd + [str(TT_RUN_RANK), *wrapper_args, "--", mpi_probe_path()]


STOP_LINE = re.compile(
    r"\[rank (\d+)\] (.*?) \(on (\S+), pid (\d+)\); (stopping the job|the job goes on) \(exit (\d+)\)"
)


def stop_lines(r: "Result") -> list:
    """(rank, reason, what follows, code) of each wrapper stop line."""
    return [(int(m[1]), m[2], m[5], int(m[6])) for m in STOP_LINE.finditer(r.log)]


def marked(r: "Result", marker: str) -> set:
    return {int(m[1]) for m in re.finditer(rf"\[probe r=(\d+) [^\]]*\] {re.escape(marker)}", r.log)}


def forced(r: "Result") -> set:
    return {int(m[1]) for m in re.finditer(r"\[rank (\d+)\] did not exit within its stop grace", r.log)}


def run_case(
    name: str,
    env_over: dict,
    deadline: float,
    cmd: list | None = None,
    launcher_signal: int | None = None,
    signal_after: float = 0.0,
    launcher_ready: tuple | None = None,  # (rank, marker): wait for this rank's phase marker before the launcher signal
    then_signals: list | None = None,  # [(signal, seconds after the previous one)] to tt-run after launcher_signal
    launcher_too: bool = False,  # send launcher_signal to this job's prterun at the same instant (scancel of a step)
    rank_signal: tuple | None = None,  # (rank, signal, seconds after the rank is ready)
    signal_on_marker: str | None = None,  # gate rank_signal on this phase marker file (e.g. "open_enter") not the pid
    phase1_kill: bool = False,  # SIGKILL the first generate_rank_bindings process that appears (new mode)
    mpi_prefix: str | None = None,  # the MPI install for this run (default: TT_SANITY_MPI_PREFIX)
    cwd: Path | None = None,  # where tt-run starts (default: the repo root)
    deadline_from: tuple | None = None,  # (marker, ranks): the deadline counts from when every rank dropped it
    kill_launcher: bool = False,  # SIGKILL the job's prterun once launcher_ready is reached: the launcher dies, not tt-run (P25)
    second_launcher_signal_after: float | None = None,  # send launcher_signal again this long after the first
) -> Result:
    cmd = cmd or legacy_cmd()
    piddir = tempfile.mkdtemp(prefix="sanity_pids_")
    env = dict(os.environ, PROBE_PIDDIR=piddir, **env_over)
    prefix = MPI_PREFIX if mpi_prefix is None else mpi_prefix
    if prefix:
        # Keep the whole stack on the one MPI install TT_SANITY_MPI_PREFIX selects: the probe is compiled with
        # MPI_PREFIX/bin/mpicxx and the direct mpirun is MPI_PREFIX/bin/mpirun, so tt-run must resolve its own
        # launcher (get_mpi_launcher, which looks on PATH) from there too. Prepend its bin so the probe is not
        # compiled against one install and then run through another.
        env["PATH"] = f"{Path(prefix) / 'bin'}:{env.get('PATH', '')}"
    before_shm = _shm()
    before_sessions = _session_dirs()
    t0 = time.time()
    proc = subprocess.Popen(
        cmd,
        env=env,
        cwd=str(cwd or ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    sent = []

    def kill_job():
        """SIGKILL every process of THIS job (matched by the unique tag), its ranks included, whatever session or
        process group PRRTE put them in. Scoped by the tag, so it never reaches another job on the runner."""
        for p in _procs(piddir):
            try:
                os.kill(p, signal.SIGKILL)
            except OSError:
                pass

    def pid_of(rank: int) -> int:
        f = Path(piddir) / f"rank_{rank}.pid"
        end = time.time() + deadline + STARTUP_S
        while time.time() < end:
            if f.exists() and f.read_text().strip():
                return int(f.read_text().strip())
            time.sleep(0.2)
        raise RuntimeError(f"no pid file for rank {rank}")

    def wait_marker(rank: int, name: str) -> None:
        """Block until the rank drops this phase marker (e.g. ``open_enter``), so a parent-sent signal lands at the
        tested point. If the marker never arrives within the deadline the fault was not delivered — a harness error."""
        f = Path(piddir) / f"rank_{rank}.{name}"
        end = time.time() + deadline + STARTUP_S
        while time.time() < end:
            if f.exists():
                return
            time.sleep(0.05)
        raise RuntimeError(f"rank {rank} never reached marker {name!r}")

    def rank_states() -> str:
        """Each rank's process state (R/S/T/Z, gone) from its pid file: T is a rank paused by SIGTSTP."""
        out = []
        for f in sorted(Path(piddir).glob("rank_*.pid")):
            try:
                pid = int(f.read_text().strip())
                with open(f"/proc/{pid}/stat") as fh:
                    out.append(f"{f.stem}={fh.read().rsplit(')', 1)[1].split()[0]}")
            except (OSError, ValueError, IndexError):
                out.append(f"{f.stem}=gone")
        return " ".join(out)

    def worker():
        try:
            if launcher_signal is not None:
                where = "immediately"
                if launcher_ready is not None:
                    gr, gm = launcher_ready
                    wait_marker(gr, gm)  # the ranks are at the tested phase before we signal, not a wall-clock guess
                    where = f"{signal_after:.0f} s after rank {gr} reached {gm}"
                time.sleep(signal_after)
                launchers = [p for p, (c, a) in _procs(piddir).items() if c == "prterun"] if launcher_too else []
                os.kill(proc.pid, launcher_signal)
                for p in launchers:
                    os.kill(p, launcher_signal)
                sent.append(
                    f"{signal.Signals(launcher_signal).name} to tt-run{' and prterun' if launchers else ''} {where}"
                )
                if launcher_too and not launchers:
                    sent.append("FAULT NOT DELIVERED: no prterun of this job to signal")
                for sig, after in then_signals or []:
                    time.sleep(1.0)  # let the signal reach the ranks before reading their state
                    sent.append(f"ranks: {rank_states()}")
                    time.sleep(after)
                    os.kill(proc.pid, sig)
                    sent.append(f"{signal.Signals(sig).name} to tt-run")
                if second_launcher_signal_after is not None:
                    time.sleep(second_launcher_signal_after)
                    os.kill(proc.pid, launcher_signal)
                    sent.append(
                        f"{signal.Signals(launcher_signal).name} again {second_launcher_signal_after:.0f} s later"
                    )
            if rank_signal is not None:
                r, sig, after = rank_signal
                pid = pid_of(r)
                if signal_on_marker:
                    wait_marker(r, signal_on_marker)  # send it at the tested phase, not just "after it started"
                time.sleep(after)
                os.kill(pid, sig)
                where = f"at {signal_on_marker}" if signal_on_marker else f"{after:.0f} s after it started"
                sent.append(f"{signal.Signals(sig).name} to rank {r} (pid {pid}) {where}")
            if kill_launcher:
                if launcher_ready is not None:
                    gr, gm = launcher_ready
                    wait_marker(gr, gm)
                time.sleep(signal_after)
                launchers = [p for p, (c, a) in _procs(piddir).items() if c in ("prterun", "mpirun")]
                if not launchers:
                    sent.append("FAULT NOT DELIVERED: no prterun/mpirun of this job found")
                    return
                os.kill(launchers[0], signal.SIGKILL)
                sent.append(f"SIGKILL to the launcher prterun (pid {launchers[0]})")
            if phase1_kill:
                end = time.time() + deadline
                while time.time() < end:
                    new = [p for p, (c, a) in _procs(piddir).items() if c.startswith("generate_rank_b")]
                    if new:
                        os.kill(new[0], signal.SIGKILL)
                        sent.append(f"SIGKILL to phase-1 rank (pid {new[0]})")
                        return
                    time.sleep(0.2)
                sent.append("FAULT NOT DELIVERED: no phase-1 (generate_rank_bindings) process appeared")
        except Exception as e:  # noqa: BLE001
            # a fault that could not be delivered is a harness error, not a teardown outcome: mark it loudly so a
            # row cannot quietly "pass" (or xfail) without the fault it was supposed to inject (review: P9/P4 ack).
            sent.append(f"FAULT NOT DELIVERED: {e!r}")

    if launcher_signal is not None or rank_signal is not None or phase1_kill or kill_launcher:
        threading.Thread(target=worker, daemon=True).start()
    timed_out, alive, rc, out = False, [], None, ""
    lines: list = []  # read all along, so a chatty start-up cannot fill the pipe and stall the ranks
    reader = threading.Thread(target=lambda: lines.extend(iter(proc.stdout.readline, "")), daemon=True)
    reader.start()
    try:
        budget = deadline
        if deadline_from is not None:
            # A slow start (the Python import takes minutes on a loaded host) must not use up the row's deadline: count
            # it from when every rank has reached the marker, within STARTUP_S.
            marker, ranks = deadline_from
            end = time.time() + STARTUP_S
            while proc.poll() is None and time.time() < end:
                if all((Path(piddir) / f"rank_{r}.{marker}").exists() for r in ranks):
                    break
                time.sleep(0.1)
            budget = deadline + (time.time() - t0)
        try:
            # The job is over when its output ends (every writer closed it: tt-run, and the launcher and the guard,
            # which outlive a killed tt-run), as communicate() saw it, not when tt-run alone exits.
            reader.join(timeout=max(budget - (time.time() - t0), 0.1))
            if reader.is_alive():
                raise subprocess.TimeoutExpired(cmd, budget)
            proc.wait(timeout=max(budget - (time.time() - t0), SETTLE_S))
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            alive = [f"{c}({p})" for p, (c, a) in _procs(piddir).items()]
            kill_job()  # the whole job tree, not just the launcher's process group, so the stdout pipe is released
            try:
                proc.wait(timeout=SETTLE_S)  # bounded: the writers are dead, so this ends at once
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=SETTLE_S)
            rc = proc.returncode
        reader.join(timeout=SETTLE_S)
        out = "".join(lines)
        wall = time.time() - t0
        time.sleep(SETTLE_S)
        left = [f"{c}({p})" for p, (c, a) in _procs(piddir).items()]
        mapped = _shm_mapped()
        shm = sorted(s for s in (_shm() - before_shm) if s not in mapped)  # our dead leftovers, not a live job's
        sessions = sorted(_session_dirs() - before_sessions)  # launcher session dirs this job left (P25)
        if sessions:  # a directory still being removed by its launcher's exit path is not a leak: look once more
            time.sleep(SETTLE_S)
            sessions = sorted(_session_dirs() - before_sessions)
    finally:
        # leave the host as we found it for the next row, whatever this one left — always, even on an assertion or
        # an error above. Scoped to this job (tag). A shared-memory segment is left alone: nothing proves it is this
        # job's (a concurrent job's may not be mapped yet), and tt-run's next launch sweeps one that stays unmapped.
        kill_job()
        shutil.rmtree(piddir, ignore_errors=True)
    reached, rcs = _parse(out)
    res = Result(
        name, " ".join(cmd), rc, wall, timed_out, "; ".join(sent), alive, left, shm, reached=reached, rcs=rcs, log=out
    )
    res.session_leaked = sessions
    print(f"\n[sanity] {name}: {res}")
    return res


# ---------------------------------------------------------------------------------------------------------------
# the assertions a row can make
# ---------------------------------------------------------------------------------------------------------------


def ended(r: Result) -> None:
    assert (
        not r.timed_out
    ), f"R1/R2: the job did not end within the deadline; alive: {r.alive_at_deadline}\n{r.log[-3000:]}"


def clean(r: Result) -> None:
    assert not r.leftovers, f"R3: left running after the launcher returned: {r.leftovers}"
    assert not r.shm_leaked, f"R3: /dev/shm segments leaked: {r.shm_leaked}"
    assert not r.session_leaked, f"R3: launcher session directories left under /tmp: {r.session_leaked}"


def nonzero(r: Result) -> None:
    assert r.exit not in (0, None), f"R4: the launcher returned {r.exit} although a rank failed\n{r.log[-3000:]}"


def fault_delivered(r: Result) -> None:
    """The fault this row injects from the harness (a signal to the launcher or a rank, a phase-1 kill) really
    happened. Without this a row can pass for the wrong reason — a job that ends non-zero on its own, or a signal
    that arrived during a clean early exit — so a missed injection must fail the row, not slip through."""
    assert "FAULT NOT DELIVERED" not in r.signal_sent, f"the fault was not injected: {r}"
    assert r.signal_sent, f"no fault was injected (nothing sent): {r}"


# a one-galaxy Blackhole descriptor: as rank 1's descriptor it disagrees with rank 0's; alone it is a mock with no device
CONFLICT_DESC = (
    "tt_metal/third_party/tt-cluster-descriptors/blackhole/single_bh_galaxy_clus_desc/single_bh_galaxy_clus_desc.yaml"
)


def conflict_mapping(tmp: Path) -> Path:
    """The dual-galaxy mapping with rank 1's descriptor replaced by a different Blackhole machine: two ranks that
    disagree."""
    text = MAPPING.read_text()
    lines = [(f'  1: "{CONFLICT_DESC}"' if line.strip().startswith('1: "') else line) for line in text.splitlines()]
    p = tmp / "conflict_mapping.yaml"
    p.write_text("\n".join(lines) + "\n")
    return p


def rc_contains(r: Result, rank: int, needle: str) -> None:
    """Rank ``rank`` reported an error line containing ``needle`` (the harness keeps each rank's non-success lines)."""
    lines = r.rcs.get(rank, [])
    assert any(
        needle in x for x in lines
    ), f"rank {rank} did not report {needle!r}; it reported {lines}\n{r.log[-3000:]}"


def probe_fixture(path: Path, *args: str):
    """An autouse fixture that points the harness at this suite's rank program before every row (two suites may
    share one pytest session)."""

    @pytest.fixture(autouse=True)
    def _probe(monkeypatch):
        if path.suffix == ".py":
            command = [PYTHON, str(path), *args]
        elif os.access(path, os.X_OK):
            command = [str(path), *args]
        else:
            pytest.skip(f"{path} is not built (BUILD_TESTS)")
        monkeypatch.setattr(__name__ + ".RANK_PROGRAM", command)

    return _probe


def rank_checkpoints(log, code):
    from ttnn.distributed.ttrun import RankReport

    for line in log.splitlines():
        frame = re.search(r"\[tt-run-rank\] (?:PMIx )?report (.*)", line)
        if frame:
            report = RankReport.from_json(frame[1])
            if report is not None and report.code == code:
                yield report


def reached(r, rank: int, marker: str) -> None:
    """The row got as far as it means to test: the rank reached the marker. Raised as a harness error, not an
    AssertionError, so a strict xfail (raises=AssertionError) fails loudly instead of passing as the known gap."""
    if not any(f"[probe r={rank} " in line and marker in line for line in r.log.splitlines()):
        raise RuntimeError(f"harness: rank {rank} never reached {marker!r}; the row tested nothing\n{r.log[-3000:]}")


def closed(r, ranks=(0, 1)) -> None:
    """Every listed rank closed its mesh on the way out (the close_done marker): a graceful end, not a kill."""
    for rank in ranks:
        assert any(
            f"[probe r={rank} " in line and "close_done" in line for line in r.log.splitlines()
        ), f"rank {rank} did not close its mesh; it ended at {r.reached.get(rank)!r}\n{r.log[-3000:]}"


def tore_down(r, ranks=(0, 1), reason: str = "SIGTERM") -> None:
    """Every listed rank went through teardown on the way out (the rank's own line): for now it says so and exits
    without closing its mesh; the close comes with the later teardown step."""
    for rank in ranks:
        m = re.search(rf"\[rank {rank}\] teardown initiated: (.*?); exiting with code (\d+)", r.log)
        assert m, f"rank {rank} did not go through teardown; it ended at {r.reached.get(rank)!r}\n{r.log[-3000:]}"
        assert reason in m.group(1), f"rank {rank} tore down for {m.group(1)!r}, expected {reason!r}"


def stopped_by(r, rank: int, reason: str, code: int) -> None:
    """Rank ``rank`` stopped the job for ``reason``: its wrapper printed the stop line, every other rank was sent SIGTERM
    and exited within the grace (nothing forced), and tt-run names the rank and returns its code."""
    m = re.search(rf"\[rank {rank}\] (.*?) \(on \S+, pid \d+\); stopping the job \(exit {code}\)", r.log)
    assert m, f"no stop line from rank {rank} with exit {code}\n{r.log[-3000:]}"
    assert reason in m.group(1), f"rank {rank} stopped the job for {m.group(1)!r}, expected {reason!r}"
    assert r.exit == code, f"tt-run returned {r.exit}, expected the stopping rank's {code}: {r}"
    assert "the other ranks were sent SIGTERM and exited" in r.log, r.log[-3000:]
    assert f"origin=rank {rank} on" in r.log and "outcome=failed" in r.log, r.log[-3000:]
    assert "job forced down" not in r.log, f"the stop was forced, not graceful\n{r.log[-3000:]}"


def stopped_at_ttrun(r, sig: int) -> None:
    """A stop at tt-run: every rank was sent SIGTERM, closed its mesh and exited within the grace; 128 + the signal."""
    assert r.exit == 128 + sig, f"expected {128 + sig}: {r}"
    assert "sent SIGTERM to all ranks" in r.log and f"outcome=stopped exit={128 + sig}" in r.log, r.log[-3000:]
    assert "job forced down" not in r.log, r.log[-3000:]
    tore_down(r)


def _both_ranks_were_in_the_collective(r) -> None:
    """Positive evidence that the wall clock ended the intended deadlock, not a slow start-up: both ranks entered the
    collective section (a ``coll_*`` marker), past open. The last marker is not the collective itself: the SIGTERM
    makes the collective return and the rank close its device (``close_done``) on the way out."""
    for rank in (0, 1):
        assert f"[probe r={rank} " in r.log and any(
            f"[probe r={rank} " in line and "] coll_" in line for line in r.log.splitlines()
        ), f"rank {rank} had not reached the collective when the wall clock fired: {r}"


def rank_saw(r, rank: int, marker: str) -> None:
    """The rank printed this marker at some point (not necessarily its last one)."""
    assert any(
        f"[probe r={rank} " in line and marker in line for line in r.log.splitlines()
    ), f"rank {rank} never printed {marker!r}; it ended at {r.reached.get(rank)!r}\n{r.log[-3000:]}"


def _singleton(name: str, code: str, tmp_path, deadline=DEADLINE_END, env=None):
    """Run one unlaunched tt-metal process with TMPDIR scoped to the row; return the result and what it left there."""
    sess = tmp_path / "mpi"
    sess.mkdir()
    r = run_case(name, {"TMPDIR": str(sess), **(env or {})}, deadline, cmd=[PYTHON, "-c", code])
    left = sorted(p.name for p in sess.iterdir() if p.name.startswith(("tt_mpi_singleton", "ompi.")))
    return r, left
