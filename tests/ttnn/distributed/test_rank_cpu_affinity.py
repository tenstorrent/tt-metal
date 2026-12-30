# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""tt-run binds each rank to its own cores, checked from inside the ranks of a full tt-run launch.

Every case runs tt-run in mock mode with two ranks on this host, with the C++ probe ``rank_cpu_affinity_probe`` as the
rank program. The probe reports the CPUs its process and its threads may run on, and the CPUs its threads ran on while
busy. Two mock setups: one descriptor that a T3K split 2x2 shares (one Phase 1 process), and a two-host mapping (two
Phase 1 processes on this host, each reporting its cores). A run that cannot give each rank its own cores warns and runs
the ranks unbound, or with ``--rank-cpu-binding cores`` fails before any rank runs.
"""

from __future__ import annotations

import functools
import importlib
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
TTRUN = ROOT / "ttnn" / "ttnn" / "distributed" / "ttrun.py"
PROBE = ROOT / "build" / "test" / "tt_metal" / "distributed" / "rank_cpu_affinity_probe"
MGDS = ROOT / "tests/tt_metal/tt_fabric/custom_mesh_descriptors"
MOCK_CLUSTERS = ROOT / "tt_metal/third_party/tt-cluster-descriptors/wormhole"
# (mesh graph descriptor, mock cluster descriptor or mapping)
SPLIT_T3K = (MGDS / "t3k_2x2_mesh_graph_descriptor.textproto", MOCK_CLUSTERS / "t3k_cluster_desc/t3k_cluster_desc.yaml")
DUAL_HOST = (
    MGDS / "dual_t3k_mesh_graph_descriptor.textproto",
    MOCK_CLUSTERS / "t3k_dual_host/t3k_dual_host_cluster_desc_mapping.yaml",
)
RANKS = 2
MIN_CORES_PER_RANK = 2
PROBE_LINE = re.compile(r"rank-cpu-affinity rank=(\d+) allowed=(\S+) threads=(\w+) ran_on=(\S+)")

pytestmark = pytest.mark.skipif(not PROBE.is_file(), reason=f"needs the {PROBE.name} build target")


@functools.cache
def on_open_mpi_4() -> bool:
    """Whether tt-run launches with Open MPI 4.x, which ignores --bind-to none with a rankfile: tt-run binds the ranks
    by default there and refuses to run them unbound."""
    ttrun = importlib.import_module("ttnn.distributed.ttrun")
    version = ttrun._get_openmpi_runtime_version(ttrun.get_mpi_launcher())
    return version is not None and version < (5, 0)


UNBOUND_FAILS_ON_OPEN_MPI_4 = "ignores --bind-to none"


def parse_cpus(text: str) -> set[int]:
    cpus = set()
    for part in text.split(","):
        low, _, high = part.partition("-")
        cpus.update(range(int(low), int(high or low) + 1))
    return cpus


def physical_cores(cpus: set[int]) -> set[frozenset[int]]:
    """The physical cores these CPUs belong to, each as all of its CPUs."""
    cores = set()
    for cpu in cpus:
        siblings = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text().strip()
        cores.add(frozenset(parse_cpus(siblings)))
    return cores


def usable_cores(exclude: set[int] = frozenset()) -> set[frozenset[int]]:
    """Cores this process may use whole, minus any core holding an excluded CPU. Phase 1 counts the cgroup's cores,
    which are the same unless the test itself runs under taskset."""
    allowed = os.sched_getaffinity(0)
    return {core for core in physical_cores(allowed) if core <= allowed and not core & exclude}


def launch(setup: tuple[Path, Path], *ttrun_args: str, prefix: tuple[str, ...] = ()) -> tuple[int, str]:
    """Launch the probe through tt-run, started under `prefix` if given, and return its exit code and output."""
    mgd, mock_cluster = setup
    cmd = [
        *prefix,
        sys.executable,
        str(TTRUN),
        "--force-rediscovery",
        *ttrun_args,
        "--mesh-graph-descriptor",
        str(mgd),
        "--mock-cluster-rank-binding",
        str(mock_cluster),
        "--mpi-args",
        "--allow-run-as-root",
        str(PROBE),
    ]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)
    return result.returncode, result.stdout + result.stderr


def run_ranks(setup: tuple[Path, Path], *ttrun_args: str, prefix: tuple[str, ...] = ()) -> tuple[list[set[int]], str]:
    """Launch the probe through tt-run and return each rank's allowed CPUs, by rank, and tt-run's output."""
    returncode, output = launch(setup, *ttrun_args, prefix=prefix)
    assert returncode == 0, output[-6000:]
    reports = {int(m[1]): m for m in PROBE_LINE.finditer(output)}
    assert sorted(reports) == list(range(RANKS)), output[-6000:]
    allowed = []
    for rank in range(RANKS):
        _, cpus, threads, ran_on = reports[rank].groups()
        assert threads == "inherit", f"rank {rank}: its threads may run on other CPUs than the process"
        assert parse_cpus(ran_on) <= parse_cpus(cpus), f"rank {rank} ran on {ran_on}, outside {cpus}"
        allowed.append(parse_cpus(cpus))
    return allowed, output


def assert_split(allowed: list[set[int]], cores: set[frozenset[int]]) -> None:
    """Each rank holds whole cores of its own, at least MIN_CORES_PER_RANK, within one core of the others, and
    together the ranks hold every usable core."""
    shares = [{core for core in cores if core <= cpus} for cpus in allowed]
    for rank, (cpus, share) in enumerate(zip(allowed, shares)):
        assert cpus == set().union(*share), f"rank {rank}: {sorted(cpus)} is not whole cores"
        assert len(share) >= MIN_CORES_PER_RANK
    assert all(not a & b for i, a in enumerate(allowed) for b in allowed[i + 1 :]), "ranks share CPUs"
    assert max(map(len, shares)) - min(map(len, shares)) <= 1
    assert set().union(*shares) == cores


def assert_fails(message: str, setup: tuple[Path, Path], *ttrun_args: str) -> str:
    returncode, output = launch(setup, *ttrun_args)
    assert returncode != 0 and message in output, output[-6000:]
    assert PROBE_LINE.search(output) is None, "a rank ran"
    return output


def assert_unbound(allowed: list[set[int]], output: str) -> None:
    assert all(cpus == os.sched_getaffinity(0) for cpus in allowed)
    assert "Running the ranks unbound" in output


# Ranks run unbound unless asked, so the tests of the binding ask for it.
BIND = ("--rank-cpu-binding", "auto")


@pytest.mark.parametrize("setup", [SPLIT_T3K, DUAL_HOST], ids=["one_phase1_process", "two_phase1_processes"])
def test_ranks_get_their_own_cores(setup):
    cores = usable_cores()
    allowed, output = run_ranks(setup, *BIND)
    if len(cores) < RANKS * MIN_CORES_PER_RANK:
        assert_unbound(allowed, output)
    else:
        assert_split(allowed, cores)


def test_excluded_cpus_are_left_out():
    excluded = {min(os.sched_getaffinity(0))}
    cores = usable_cores(excluded)
    if len(cores) < RANKS * MIN_CORES_PER_RANK:
        pytest.skip("too few cores to split after the exclusion")
    allowed, _ = run_ranks(DUAL_HOST, *BIND, "--rank-cpu-exclude", ",".join(map(str, sorted(excluded))))
    assert_split(allowed, cores)


@pytest.mark.parametrize("binding", ["auto", "cores"])
def test_too_few_cores_after_the_exclusion(binding):
    """Keeping one core fewer than the ranks need leaves a rank short, and the Phase 1 log names the host. auto warns
    and runs the ranks unbound, or on Open MPI 4.x fails; cores fails before any rank runs."""
    cores = sorted(usable_cores(), key=min)
    kept = RANKS * MIN_CORES_PER_RANK - 1
    if len(cores) <= kept:
        pytest.skip("this host already has too few cores")
    excluded = ",".join(map(str, sorted(cpu for core in cores[kept:] for cpu in core)))
    args = ("--rank-cpu-binding", binding, "--rank-cpu-exclude", excluded)
    if binding == "cores":
        output = assert_fails("could not give every rank", DUAL_HOST, *args)
    elif on_open_mpi_4():
        output = assert_fails(UNBOUND_FAILS_ON_OPEN_MPI_4, DUAL_HOST, *args)
    else:
        allowed, output = run_ranks(DUAL_HOST, *args)
        assert_unbound(allowed, output)
    assert f"has {kept} usable cores for {RANKS} ranks" in output


def test_launcher_affinity_does_not_limit_the_ranks():
    """tt-run started under taskset on just enough cores still splits every usable core, because Phase 1 caches the
    split and a one-off taskset must not carry over to later runs."""
    cores = sorted(usable_cores(), key=min)
    pinned = cores[: RANKS * MIN_CORES_PER_RANK]
    if len(cores) == len(pinned):
        pytest.skip("this host has no cores beyond the ones the launcher would be pinned to")
    cpus = ",".join(map(str, sorted(cpu for core in pinned for cpu in core)))
    allowed, _ = run_ranks(DUAL_HOST, *BIND, prefix=("taskset", "-c", cpus))
    assert_split(allowed, set(cores))


def test_excluding_a_cpu_the_host_lacks_fails():
    missing = max(os.sched_getaffinity(0)) + 4096
    assert_fails("does not have", DUAL_HOST, *BIND, "--rank-cpu-exclude", str(missing))


@pytest.mark.parametrize("ttrun_args", [(), ("--rank-cpu-binding", "none")], ids=["default", "none"])
def test_ranks_run_unbound_unless_asked(ttrun_args):
    """Open MPI 5 runs the ranks unbound. Open MPI 4.x binds them by default and refuses an explicit none."""
    if on_open_mpi_4() and ttrun_args:
        assert_fails(UNBOUND_FAILS_ON_OPEN_MPI_4, DUAL_HOST, *ttrun_args)
        return
    allowed, _ = run_ranks(DUAL_HOST, *ttrun_args)
    if on_open_mpi_4():
        cores = usable_cores()
        if len(cores) < RANKS * MIN_CORES_PER_RANK:
            pytest.skip("too few cores to split")
        assert_split(allowed, cores)
    else:
        assert all(cpus == os.sched_getaffinity(0) for cpus in allowed)
