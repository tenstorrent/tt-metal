# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""TCP and RoCE transport selection and configuration for tt-run."""

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from loguru import logger

from . import TT_RUN_PREFIX, log_once, prrte


def has_mca_param(mpi_args: List[str], param_name: str) -> bool:
    """Return True if --mca/-mca specifies a given MCA parameter."""
    i = 0
    while i < len(mpi_args):
        arg = mpi_args[i]

        if arg in ("--mca", "-mca"):
            if i + 1 < len(mpi_args):
                mca_key = mpi_args[i + 1]
                if mca_key == param_name or mca_key.startswith(f"{param_name}="):
                    return True
                i += 3
                continue
            i += 1
            continue

        if arg.startswith("--mca=") or arg.startswith("-mca="):
            mca_key = arg.split("=", 1)[1]
            if mca_key == param_name or mca_key.startswith(f"{param_name}="):
                return True

        i += 1

    return False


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
        return [] if has_mca_param(user, "pml") else ["--mca", "pml", self.pml]

    @staticmethod
    def resolve(
        choice: str,
        roce_home: Optional[Path] = None,
        mpi_args: Optional[List[str]] = None,
        *,
        on_peer_exit: str = "stop",
    ) -> "Transport":
        """--transport auto|roce|tcp: RoCE when it can run, else TCP, never an error. auto checks this host's RDMA port
        and says at INFO when it takes TCP; an explicit roce leaves the hosts to their ranks' checks (run_flow) and
        warns when the job cannot run it (ULFM, notify, no UCX PML)."""
        if choice == "tcp":
            logger.info(f"{TT_RUN_PREFIX} MPI transport: tcp (--transport tcp)")
            return TcpTransport()
        if has_mca_param(mpi_args or [], "pml") or has_mca_param(mpi_args or [], "btl"):
            # The job picks its own PML or BTL (--mpi-args wins): tt-run neither switches to RoCE nor reruns it.
            logger.info(
                f"{TT_RUN_PREFIX} MPI transport: as --mpi-args sets it (its pml/btl); --transport {choice} not applied"
            )
            return TcpTransport()
        roce = RoceTransport(roce_home)
        problems = roce.problems(mpi_args, this_host=choice == "auto", on_peer_exit=on_peer_exit)
        if problems and choice == "roce":
            RoceTransport.warn_fallback("; ".join(problems))
            return TcpTransport()
        if problems:
            logger.info(f"{TT_RUN_PREFIX} MPI transport: tcp (RoCE not available: {'; '.join(problems)})")
            return TcpTransport()
        logger.info(
            f"{TT_RUN_PREFIX} MPI transport: roce (port {roce.detect_nic() or 'checked on each host'}, {roce_home or 'installed Open MPI'})"
        )
        return roce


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
            [] if has_mca_param(user, "btl") else ["--mca", "btl", "self,tcp"]
        )
        if not has_mca_param(user, "btl_tcp_eager_limit"):
            args += ["--mca", "btl_tcp_eager_limit", "262144"]  # #67692: the 64 KiB default costs multi-host bandwidth
        user_chose = [k for k in ("btl_tcp_if_include", "btl_tcp_if_exclude") if has_mca_param(user, k)]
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
    """The UCX PML over RC verbs, from the installed Open MPI when it was built with UCX
    (dockerfile/scripts/install-openmpi.sh), or from a separate install (home: --roce-home / TT_RUN_ROCE_HOME, holding
    ompi-ucx/ and ucx/). The line carries only the PML: UCX picks its transports from UCX_TLS, set per rank. ULFM
    crashes the UCX PML (a segfault in MPI_Init), so it never gets mpi_ft_enable."""

    home: Optional[Path] = None
    pml = "ucx"
    ulfm = False
    UCX_TLS = "rc,sm,self"  # RC verbs between hosts, shared memory within one

    class Unusable(Exception):
        """A host of the job cannot carry RoCE ("<host>: <why>"): run_launcher raises it from that rank's stop line."""

    @staticmethod
    def warn_fallback(why: str) -> None:
        logger.warning(
            f"{TT_RUN_PREFIX} WARNING: RoCE is not usable for this job, so the WHOLE job runs over TCP instead. {why}. "
            "Fix RDMA/UCX there, or pass --transport tcp to choose TCP explicitly."
        )

    def cli_args(self) -> List[str]:
        return ["--transport", "roce", *(["--roce-home", str(self.home)] if self.home else [])]

    def launcher(self) -> Optional[str]:
        return str(self.home / "ompi-ucx" / "bin" / "mpirun") if self.home else None

    def library_path(self, ld_library_path: str) -> str:
        """A separate install's libraries first: its binaries would otherwise load the host's Open MPI (they use
        RUNPATH, which LD_LIBRARY_PATH overrides)."""
        return f"{self.home}/ucx/lib:{self.home}/ompi-ucx/lib:{ld_library_path}" if self.home else ld_library_path

    def rank_env(self, ld_library_path: str) -> Dict[str, str]:
        env = {"UCX_TLS": self.UCX_TLS}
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

    def has_ucx_pml(self, launcher: str) -> bool:
        """Whether this launcher's Open MPI was built with the UCX PML (its ompi_info lists pml/ucx), with the
        libraries the launcher will run with."""
        ompi_info = Path(shutil.which(launcher) or launcher).resolve().parent / "ompi_info"
        env = {**os.environ, "LD_LIBRARY_PATH": self.library_path(os.environ.get("LD_LIBRARY_PATH", ""))}
        try:
            out = subprocess.run([str(ompi_info), "--parsable"], capture_output=True, text=True, timeout=30, env=env)
        except (OSError, subprocess.SubprocessError):
            return False
        return "mca:pml:ucx:" in out.stdout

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

    def problems(
        self, mpi_args: Optional[List[str]] = None, this_host: bool = True, *, on_peer_exit: str = "stop"
    ) -> List[str]:
        """Why the job cannot run it (none when it can). this_host: also this host's RDMA port and the launcher's UCX
        PML; an explicit --transport roce leaves both to every rank's own check (the ranks' Open MPI is what counts:
        on SC4 the launcher runs its own)."""
        problems = []
        if this_host and self.detect_nic() is None:
            problems.append("no ACTIVE RDMA port with a verbs device (/dev/infiniband) on this host")
        if self.ulfm_requested(mpi_args or []):
            problems.append("ULFM (--with-ft or mpi_ft_enable) does not run over the UCX PML")
        if on_peer_exit == "notify":
            problems.append("--on-peer-exit notify needs ULFM's failure detector, which does not run over the UCX PML")
        if this_host and not problems:  # explicit roce: the ranks check their own Open MPI (E103)
            launcher = self.launcher() or prrte.default_mpi_launcher()
            if not self.has_ucx_pml(launcher):
                problems.append(f"{launcher} has no UCX PML (install-openmpi.sh builds one; or --roce-home)")
        return problems
