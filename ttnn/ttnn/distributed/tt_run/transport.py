# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""TCP and RoCE transport selection and configuration for tt-run."""

import functools
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from loguru import logger

from . import TT_RUN_PREFIX, log_once, prrte


class TransportUnavailable(Exception):
    """An explicit --transport cannot run the job as asked (its message says why): tt-run stops before it launches
    anything. Only auto falls back."""


@dataclass(frozen=True)
class Transport:
    """The MPI transport between the ranks (tt-run --transport), chosen once by main() and made TRANSPORT by run_flow.
    Each kind owns what it needs: the launch line's MCA arguments, each rank's environment, the launcher and its
    libraries, and whether ULFM runs over it. The choice goes on the launch line, where the environment cannot change
    it (launch_env)."""

    pml = ""
    ulfm = True  # --mca mpi_ft_enable 1 runs over it

    def launcher(self) -> Optional[str]:
        """Its own mpirun, or None for the installed one."""
        return None

    def library_path(self, ld_library_path: str) -> str:
        """LD_LIBRARY_PATH for the launcher and every rank."""
        return ld_library_path

    def rank_env(self, ld_library_path: str) -> Dict[str, str]:
        """What every rank needs (get_rank_environment)."""
        return {}

    def cli_args(self) -> List[str]:
        """tt-run's own options that choose this transport again (a printed re-run line)."""
        return []

    def mpi_args(self, tcp_interface: Optional[str], user: List[str]) -> List[str]:
        """The MCA arguments for the launch line, before --mpi-args (user), which wins."""
        return [] if prrte.has_mca_param(user, "pml") else ["--mca", "pml", self.pml]

    @staticmethod
    def resolve(
        choice: str,
        roce_home: Optional[Path] = None,
        mpi_args: Optional[List[str]] = None,
        *,
        preflight_problem: Optional[str] = None,
        this_host_runs_ranks: bool = True,
    ) -> "Transport":
        """--transport auto|roce|tcp.

        auto: launch as RoCE whenever tt-run can, and let every rank's host check decide: a host that fails it makes
        the whole job run again over TCP (run_flow). This host's own RDMA port and Open MPI component are checked first
        only when this host runs ranks too (this_host_runs_ranks: the hosts --mpi-args names include it, or none are
        named), since that attempt would fail anyway; a launch host that only launches (a CI runner, a login node) does
        not decide for the workers. Falling back is logged at WARNING when RoCE was within reach (a pml/btl in
        --mpi-args, a missing or PMIx-less tt-run-rank or --debug-gdbserver disables it) and at INFO when this host
        runs ranks and simply has no RDMA port or component. A pml or btl in --mpi-args is left alone.

        roce and tcp are strict: the job runs on that transport or not at all (TransportUnavailable), and a pml in
        --mpi-args that contradicts the choice is an error, so a line that asks for RoCE never runs over TCP."""
        user = list(mpi_args or [])
        pml = mca_param_value(user, "pml")
        ucx_pml = RoceTransport.ulfm_disabled(user)  # fault tolerance off: the UCX PML; on (the default): ob1 + UCT
        if choice == "tcp":
            if pml not in (None, TcpTransport.pml):
                raise TransportUnavailable(f"--transport tcp contradicts --mpi-args' pml {pml}: drop one of the two")
            logger.info(f"{TT_RUN_PREFIX} MPI transport: tcp (--transport tcp)")
            return TcpTransport()
        if choice == "roce":
            overrides = [k for k in ("pml", "btl") if prrte.has_mca_param(user, k)]
            if overrides:
                raise TransportUnavailable(
                    f"--transport roce sets the PML itself: drop {' and '.join(overrides)} from --mpi-args, or use "
                    "--transport auto, which leaves them to --mpi-args"
                )
            roce = RoceTransport(roce_home, explicit=True, ucx_pml=ucx_pml)
            problems = [preflight_problem] if preflight_problem else roce.problems(this_host=False)
            if problems:
                raise TransportUnavailable(
                    f"--transport roce cannot run this job: {'; '.join(problems)}. Resolve that, or pass --transport "
                    "tcp (or auto, which takes TCP by itself)"
                )
            logger.info(f"{TT_RUN_PREFIX} MPI transport: roce ({roce.describe()}; {roce_home or 'installed Open MPI'})")
            return roce
        overrides = [k for k in ("pml", "btl") if prrte.has_mca_param(user, k)]
        if overrides:
            # The job picks its own PML or BTL (--mpi-args wins): tt-run neither switches to RoCE nor reruns it.
            names = " and ".join(f"--mca {k} {mca_param_value(user, k)}" for k in overrides)
            logger.warning(
                f"{TT_RUN_PREFIX} WARNING: RoCE is disabled for this job: --mpi-args sets {names}, so tt-run adds no "
                "transport of its own and the job runs as written (no fallback either). Drop it from --mpi-args to let "
                "--transport auto choose RoCE, or pass --transport roce."
            )
            return TcpTransport()
        roce = RoceTransport(roce_home, ucx_pml=ucx_pml)
        problems = [preflight_problem] if preflight_problem else roce.problems(this_host=this_host_runs_ranks)
        if problems:
            if this_host_runs_ranks and (roce.detect_nic() is None or not roce.has_component(roce.launcher_path())):
                logger.info(f"{TT_RUN_PREFIX} MPI transport: tcp (RoCE not available: {'; '.join(problems)})")
            else:  # this host could carry RoCE: something on the tt-run side disables it, which deserves attention
                logger.warning(
                    f"{TT_RUN_PREFIX} WARNING: RoCE is disabled for this job and it runs over TCP: "
                    f"{'; '.join(problems)}. Resolve that to run over RoCE."
                )
            return TcpTransport()
        port = roce.detect_nic() if this_host_runs_ranks else None
        logger.info(
            f"{TT_RUN_PREFIX} MPI transport: roce ({roce.describe()}; "
            f"{f'port {port}' if port else 'each rank checks its host before any program starts'}, "
            f"{roce_home or 'installed Open MPI'})"
        )
        return roce


def mca_param_value(mpi_args: List[str], name: str) -> Optional[str]:
    """The value --mca <name> <value> sets on the line (the last one), else None."""
    value = None
    for i, a in enumerate(mpi_args):
        if a in ("--mca", "-mca") and i + 2 < len(mpi_args) and mpi_args[i + 1] == name:
            value = mpi_args[i + 2]
    return value


@dataclass(frozen=True)
class TcpTransport(Transport):
    """Open MPI's ob1 PML over the TCP BTL, with the TCP interface chosen once (see mpi_args)."""

    pml = "ob1"

    def cli_args(self) -> List[str]:
        return ["--transport", "tcp"]

    def mpi_args(self, tcp_interface: Optional[str], user: List[str]) -> List[str]:
        """ob1 over the TCP BTL and its interface, each added only when nothing else already chose it, in this order
        of precedence: --mpi-args, then --tcp-interface, then the environment (a site profile exporting
        OMPI_MCA_btl_tcp_if_include, as the exabox hosts do), then the default: exclude docker0 and lo. Warns when one
        choice replaces another."""
        args = super().mpi_args(tcp_interface, user) + (
            [] if prrte.has_mca_param(user, "btl") else ["--mca", "btl", "self,tcp"]
        )
        if not prrte.has_mca_param(user, "btl_tcp_eager_limit"):
            args += ["--mca", "btl_tcp_eager_limit", "262144"]  # #67692: the 64 KiB default costs multi-host bandwidth
        user_chose = [k for k in ("btl_tcp_if_include", "btl_tcp_if_exclude") if prrte.has_mca_param(user, k)]
        env_chose = {
            k: os.environ[f"OMPI_MCA_{k}"]
            for k in ("btl_tcp_if_include", "btl_tcp_if_exclude")
            if os.environ.get(f"OMPI_MCA_{k}")
        }
        if user_chose and tcp_interface:
            log_once(
                logger.warning,
                f"{TT_RUN_PREFIX} Ignoring --tcp-interface={tcp_interface} because --mpi-args already "
                "specifies btl_tcp_if_include or btl_tcp_if_exclude.",
            )
        if not user_chose and tcp_interface:
            args += ["--mca", "btl_tcp_if_include", tcp_interface]
        line_sets = user_chose or (["btl_tcp_if_include"] if tcp_interface else [])

        def line_value(k: str) -> Optional[str]:
            if not user_chose:
                return tcp_interface
            for i, a in enumerate(user):
                if a in ("--mca", "-mca") and i + 2 < len(user) and user[i + 1] == k:
                    return user[i + 2]
            return None

        for k in line_sets:  # the same parameter on the line silently wins; the opposite one is dropped by launch_env
            if k in env_chose and line_value(k) != env_chose[k]:  # the same value replaces nothing
                log_once(
                    logger.warning,
                    f"{TT_RUN_PREFIX} the launch line's {k} replaces the environment's OMPI_MCA_{k}={env_chose[k]}",
                )
        if not line_sets:
            if env_chose:
                env_text = ", ".join(f"OMPI_MCA_{k}" for k in env_chose)
                log_once(logger.info, f"{TT_RUN_PREFIX} TCP interface selection left to the environment ({env_text})")
            else:
                args += ["--mca", "btl_tcp_if_exclude", "docker0,lo"]
        return args


@dataclass(frozen=True)
class RoceTransport(Transport):
    """RDMA between the hosts, one of two ways, from the installed Open MPI when it was built with UCX
    (dockerfile/scripts/install-openmpi.sh) or from a separate install (home: --roce-home / TT_RUN_ROCE_HOME, holding
    ompi-ucx/ and ucx/):

    - ob1 over the UCT BTL (the default): Open MPI's fault-tolerant PML with UCX's transport layer under it, so ULFM,
      which tt-run turns on for wrapped ranks (peer_failure_mca_args), keeps working over RoCE. The line carries the PML
      and the BTL list; each rank's tt-run-rank names its own RDMA device as the BTL's memory domain
      (OMPI_MCA_btl_uct_memory_domains) unless the line already does, since the devices differ between hosts.
    - the UCX PML (ucx_pml): when the job turns fault tolerance off (mpi_ft_enable 0, --with-ft no). ULFM crashes the
      UCX PML (a segfault in MPI_Init; Open MPI disables pml/ucx under --with-ft ulfm), so this one never gets
      mpi_ft_enable. UCX picks its transports from UCX_TLS, set per rank."""

    home: Optional[Path] = None
    explicit: bool = False  # --transport roce: no fallback to TCP, at selection or at the ranks' host checks
    ucx_pml: bool = False  # the UCX PML without fault tolerance, instead of ob1 over the UCT BTL with it
    UCX_TLS = "rc,sm,self"  # RC verbs between hosts, shared memory within one
    UCT_BTLS = "self,sm,uct"  # shared memory within a host, UCT (RDMA) between hosts

    @property
    def pml(self) -> str:  # type: ignore[override]
        return "ucx" if self.ucx_pml else "ob1"

    @property
    def ulfm(self) -> bool:  # type: ignore[override]
        return not self.ucx_pml

    def describe(self) -> str:
        return "UCX PML, fault tolerance off as asked" if self.ucx_pml else "ob1 over the UCT BTL, ULFM on"

    def mpi_args(self, tcp_interface: Optional[str], user: List[str]) -> List[str]:
        args = super().mpi_args(tcp_interface, user)
        if not self.ucx_pml and not prrte.has_mca_param(user, "btl"):
            args += ["--mca", "btl", self.UCT_BTLS]
        return args

    @staticmethod
    def preflight_problem(wrapper: Optional[str], debug_gdbserver: bool) -> Optional[str]:
        """Why the ranks could not run and cross-check the RoCE host checks (None when they can): no wrapper, a
        wrapper without PMIx (every multi-rank job would stop with E601 instead), or the debugger in its place."""
        if debug_gdbserver:
            return "--debug-gdbserver bypasses the tt-run-rank RoCE host checks"
        if wrapper is None:
            return "tt-run-rank was not found, so ranks cannot run the RoCE host checks"
        if not RoceTransport.wrapper_has_pmix(wrapper):
            return "tt-run-rank was built without PMIx, so ranks cannot cross-check the RoCE host checks"
        return None

    @staticmethod
    @functools.lru_cache(maxsize=8)
    def wrapper_has_pmix(wrapper: str) -> bool:
        """Whether this tt-run-rank links PMIx (ldd lists libpmix); True when ldd cannot tell or there is no file to ask
        about (a bare name on a --dry-run line)."""
        ldd = shutil.which("ldd")
        wrapper = os.path.realpath(wrapper)  # a path tt-run resolved itself, not a user string
        if ldd is None or not os.path.isfile(wrapper) or not os.access(wrapper, os.X_OK):
            return True
        try:
            out = subprocess.run([ldd, wrapper], capture_output=True, text=True, timeout=30)  # nosec B603
        except (OSError, subprocess.SubprocessError):
            return True
        return out.returncode != 0 or "libpmix" in out.stdout

    class Unusable(Exception):
        """A host of the job cannot carry RoCE ("<host>: <why>"): run_launcher raises it from that rank's stop line."""

    @staticmethod
    def warn_fallback(why: str) -> None:
        logger.warning(
            f"{TT_RUN_PREFIX} WARNING: RoCE is not usable for this job, so the WHOLE job runs over TCP instead. {why}. "
            "Resolve the reported problem, or pass --transport tcp to choose TCP explicitly."
        )

    def cli_args(self) -> List[str]:
        return ["--transport", "roce", *(["--roce-home", str(self.home)] if self.home else [])]

    def __eq__(self, other: object) -> bool:  # the same transport whether chosen by auto or asked for
        return isinstance(other, RoceTransport) and (other.home, other.ucx_pml) == (self.home, self.ucx_pml)

    def __hash__(self) -> int:
        return hash((RoceTransport, self.home, self.ucx_pml))

    def launcher(self) -> Optional[str]:
        return str(self.home / "ompi-ucx" / "bin" / "mpirun") if self.home else None

    def library_path(self, ld_library_path: str) -> str:
        """A separate install's libraries first: its binaries would otherwise load the host's Open MPI (they use
        RUNPATH, which LD_LIBRARY_PATH overrides)."""
        return f"{self.home}/ucx/lib:{self.home}/ompi-ucx/lib:{ld_library_path}" if self.home else ld_library_path

    def rank_env(self, ld_library_path: str) -> Dict[str, str]:
        env = {"UCX_TLS": self.UCX_TLS} if self.ucx_pml else {}
        if self.home:
            env["LD_LIBRARY_PATH"] = self.library_path(ld_library_path)
        return env

    @staticmethod
    def detect_nic(
        sysfs: Path = Path("/sys/class/infiniband"),
        dev: Path = Path("/dev/infiniband"),
        verbs: Path = Path("/sys/class/infiniband_verbs"),
    ) -> Optional[str]:
        """``"<device>:<port> (<link layer>)"`` for the first ACTIVE RDMA port this host can use, else None. The port's
        own verbs device has to be in /dev/infiniband: a container may expose none of them, or only another NIC's."""
        exposed = set()
        for node in dev.glob("uverbs*"):
            try:
                exposed.add((verbs / node.name / "ibdev").read_text().strip())
            except OSError:
                continue
        try:
            for state in sorted(sysfs.glob("*/ports/*/state")):
                device = state.parent.parent.parent.name
                if device in exposed and "ACTIVE" in state.read_text():
                    layer = state.parent / "link_layer"
                    kind = layer.read_text().strip() if layer.exists() else "?"
                    return f"{device}:{state.parent.name} ({kind})"
        except OSError:
            pass
        return None

    def launcher_path(self) -> str:
        return self.launcher() or prrte.default_mpi_launcher()

    def component(self) -> str:
        """The Open MPI component this flavour needs: pml/ucx, or btl/uct."""
        return "UCX PML" if self.ucx_pml else "UCT BTL"

    def has_component(self, launcher: str) -> bool:
        """Whether this launcher's Open MPI was built with the component this flavour needs (its ompi_info lists
        pml/ucx or btl/uct; both come with --with-ucx), with the libraries the launcher will run with."""
        ompi_info = Path(shutil.which(launcher) or launcher).resolve().parent / "ompi_info"
        env = {**os.environ, "LD_LIBRARY_PATH": self.library_path(os.environ.get("LD_LIBRARY_PATH", ""))}
        try:
            out = subprocess.run([str(ompi_info), "--parsable"], capture_output=True, text=True, timeout=30, env=env)
        except (OSError, subprocess.SubprocessError):
            return False
        return ("mca:pml:ucx:" if self.ucx_pml else "mca:btl:uct:") in out.stdout

    @staticmethod
    def ulfm_requested(mpi_args: List[str]) -> bool:
        """Whether the job asks for ULFM: --with-ft, or mpi_ft_enable on the line (which wins), else in the
        environment (OMPI_MCA_mpi_ft_enable). An explicit 0/false/no/off is no request."""
        if any(a == "--with-ft" or a.startswith("--with-ft=") for a in mpi_args):
            return True
        value = os.environ.get("OMPI_MCA_mpi_ft_enable")
        for i, a in enumerate(mpi_args):
            if a in ("--mca", "-mca") and i + 2 < len(mpi_args) and mpi_args[i + 1] == "mpi_ft_enable":
                value = mpi_args[i + 2]
        return value is not None and value.strip().lower() not in ("0", "false", "no", "off")

    @staticmethod
    def ulfm_disabled(mpi_args: List[str]) -> bool:
        """Whether the job turns fault tolerance off: mpi_ft_enable 0/false/no/off on the line (which wins) or in the
        environment, or --with-ft no/none/off. Unsaid means on: tt-run enables ULFM for wrapped ob1 ranks."""
        off = ("0", "false", "no", "off", "none")
        value = os.environ.get("OMPI_MCA_mpi_ft_enable")
        for i, a in enumerate(mpi_args):
            if a in ("--mca", "-mca") and i + 2 < len(mpi_args) and mpi_args[i + 1] == "mpi_ft_enable":
                value = mpi_args[i + 2]
            elif a == "--with-ft" and i + 1 < len(mpi_args):
                value = "0" if mpi_args[i + 1].strip().lower() in off else "1"
            elif a.startswith("--with-ft="):
                value = "0" if a.partition("=")[2].strip().lower() in off else "1"
        return value is not None and value.strip().lower() in off

    def problems(self, this_host: bool = True) -> List[str]:
        """Why the job cannot run it (none when it can). this_host: this host's RDMA port and the launcher's UCX
        component; an explicit --transport roce leaves both to every rank's own check (the ranks' Open MPI is what
        counts: on SC4 the launcher runs its own)."""
        problems = []
        if this_host and self.detect_nic() is None:
            problems.append("no ACTIVE RDMA port with a verbs device (/dev/infiniband) on this host")
        if this_host and not problems:  # explicit roce: the ranks check their own Open MPI (E103)
            launcher = self.launcher_path()
            if not self.has_component(launcher):
                problems.append(f"{launcher} has no {self.component()} (install-openmpi.sh builds one; or --roce-home)")
        return problems


# One selection for both launch phases and the job-wide TCP retry.
active = TcpTransport()
