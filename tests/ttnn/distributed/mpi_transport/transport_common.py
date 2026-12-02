# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Shared by the MPI transport tests: which transports this host can run, the raw probe and its mpirun line, the
tt-run line, and running a job under a deadline."""

from __future__ import annotations

import glob
import os
import re
import shutil
import signal
import socket
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("TT_METAL_HOME", HERE.parents[3]))
# tt-run's own --roce-home default: a separate UCX-capable Open MPI (ompi-ucx/, ucx/), for both layers
ROCE_HOME = os.environ.get("TT_RUN_ROCE_HOME", "")
# two tt-metal ranks; the probe opens no device, so no cluster (real or mock) is needed
BINDING = ROOT / "tests/tt_metal/distributed/config/dual_bh_galaxy_rank_binding.yaml"


def local_host(np: int) -> list:
    """Every rank on this host, also inside a multi-node Slurm allocation (where mpirun would spread them)."""
    return ["--host", f"{socket.gethostname()}:{np}", "--oversubscribe"]


def raw_line(transport: str) -> list:
    """A plain mpirun's transport options. roce allows only RC verbs (no shared memory, no TCP), so a pass means the
    data crossed RDMA; ucx is the UCX PML over shared memory (the UCX path without RDMA)."""
    if transport == "tcp":
        line = ["--mca", "pml", "ob1", "--mca", "btl", "self,tcp"]
        if not any(k.startswith("OMPI_MCA_btl_tcp_if_") for k in os.environ):  # docker0 never connects
            line += ["--mca", "btl_tcp_if_exclude", "docker0,lo"]
        return line
    if transport == "ucx":
        return [
            "--mca",
            "pml",
            "ucx",
            "--mca",
            "pml_ucx_tls",
            "any",
            "--mca",
            "pml_ucx_devices",
            "any",
            "-x",
            "UCX_TLS=sm,self",
        ]
    return ["--mca", "pml", "ucx", "-x", "UCX_TLS=rc,self"]


def mpi_bin(transport: str, name: str) -> str:
    """mpirun / mpicxx / ompi_info of the Open MPI this transport runs on, all from one directory: TT_RUN_ROCE_HOME's
    for roce, else tt-run's own (the install mpirun-ulfm resolves into, as get_mpi_launcher finds it), else the mpirun
    on PATH's."""
    if transport == "roce" and ROCE_HOME:
        return f"{ROCE_HOME}/ompi-ucx/bin/{name}"
    launcher = shutil.which("mpirun-ulfm") or shutil.which("mpirun") or "mpirun"
    return str(Path(launcher).resolve().parent / name)


@lru_cache(maxsize=None)
def mpi_libdir(transport: str) -> str:
    """That Open MPI's library directory (TT_RUN_ROCE_HOME's is known; asking its ompi_info would load the host's)."""
    if transport == "roce" and ROCE_HOME:
        return f"{ROCE_HOME}/ompi-ucx/lib"
    out = subprocess.run(
        [mpi_bin(transport, "ompi_info"), "--parsable", "--path", "libdir"], capture_output=True, text=True
    )
    return next((l.split(":", 2)[2] for l in out.stdout.splitlines() if l.startswith("path:libdir:")), "")


def mpi_env(transport: str) -> dict:
    """The environment for that Open MPI: its libraries first. An Open MPI 4 and 5 both name their library
    libmpi.so.40, so a rank that loads the other one dies in MPI_Init."""
    env = dict(os.environ)
    first = [f"{ROCE_HOME}/ucx/lib"] if transport == "roce" and ROCE_HOME else []
    env["LD_LIBRARY_PATH"] = ":".join([*first, mpi_libdir(transport), env.get("LD_LIBRARY_PATH", "")])
    return env


def unavailable(transport: str) -> str:
    """Why this host cannot run the transport ("" when it can)."""
    if transport == "roce":
        if not glob.glob("/dev/infiniband/uverbs*"):
            return "no RDMA verbs device (/dev/infiniband)"
        if not any("ACTIVE" in Path(f).read_text() for f in glob.glob("/sys/class/infiniband/*/ports/*/state")):
            return "no ACTIVE RDMA port"
    if transport in ("roce", "ucx"):
        info = subprocess.run(
            [mpi_bin(transport, "ompi_info"), "--parsable"], capture_output=True, text=True, env=mpi_env(transport)
        )
        if "mca:pml:ucx:" not in info.stdout:
            return f"{mpi_bin(transport, 'mpirun')} has no UCX PML (set TT_RUN_ROCE_HOME to one that has)"
    return ""


@lru_cache(maxsize=None)
def raw_probe(transport: str) -> str:
    """mpi_transport_probe.cpp compiled with that Open MPI's mpicxx."""
    out = Path(tempfile.mkdtemp(prefix="mpi_transport_")) / "mpi_transport_probe"
    subprocess.run(
        [
            mpi_bin(transport, "mpicxx"),
            "-O2",
            f"-Wl,-rpath,{mpi_libdir(transport)}",
            "-o",
            str(out),
            str(HERE / "mpi_transport_probe.cpp"),
        ],
        check=True,
        env=mpi_env(transport),
    )
    return str(out)


def raw_cmd(transport: str, np: int = 3) -> list:
    """mpirun <transport line> -np N <probe>: the raw layer, no tt-run and no rank wrapper."""
    cmd = [mpi_bin(transport, "mpirun"), *raw_line(transport), "-np", str(np), *local_host(np), "--bind-to", "none"]
    return cmd + ["-x", "LD_LIBRARY_PATH", "--allow-run-as-root", "--tag-output", raw_probe(transport)]


def ttrun_cmd(transport: str) -> list:
    """tt-run --transport <t> with two tt-metal ranks running ttrun_transport_probe.py."""
    ttrun = [shutil.which("tt-run")] if shutil.which("tt-run") else ["python3", "-m", "ttnn.distributed.ttrun"]
    return ttrun + [
        "--transport",
        transport,
        "--rank-binding",
        str(BINDING),
        "--mpi-args",
        " ".join(["--allow-run-as-root", *local_host(2)]),
        "python3",
        str(HERE / "ttrun_transport_probe.py"),
    ]


def run(cmd: list, timeout: float, env: dict | None = None) -> tuple:
    """(exit code, output) of a job; at the deadline its whole session is killed and the code is 124."""
    proc = subprocess.Popen(
        cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True
    )
    try:
        out, _ = proc.communicate(timeout=timeout)
        return proc.returncode, out
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        out, _ = proc.communicate()
        return 124, out


def ok_ranks(log: str, tag: str) -> set:
    return {int(r) for r in re.findall(rf"\[{tag} r=(\d+)[^\]]*\] ok", log)}
