# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""tt-run binds each rank to its own cores, checked from inside the ranks of a full tt-run launch.

Every case runs tt-run in mock mode with two ranks on this host, with the C++ probe ``rank_cpu_affinity_probe`` as the
rank program. The probe reports the CPUs its process and its threads may run on, and the CPUs its threads ran on while
busy. Two mock setups: one descriptor that a T3K split 2x2 shares (one Phase 1 process), and a two-host mapping (two
Phase 1 processes on this host, each reporting its cores).
"""

from __future__ import annotations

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
    """Cores this process may use whole, minus any core holding an excluded CPU, as Phase 1 counts them."""
    allowed = os.sched_getaffinity(0)
    return {core for core in physical_cores(allowed) if core <= allowed and not core & exclude}


def run_ranks(setup: tuple[Path, Path], *ttrun_args: str) -> list[set[int]]:
    """Launch the probe through tt-run and return each rank's allowed CPUs, by rank."""
    mgd, mock_cluster = setup
    cmd = [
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
    output = result.stdout + result.stderr
    assert result.returncode == 0, output[-6000:]
    reports = {int(m[1]): m for m in PROBE_LINE.finditer(output)}
    assert sorted(reports) == list(range(RANKS)), output[-6000:]
    allowed = []
    for rank in range(RANKS):
        _, cpus, threads, ran_on = reports[rank].groups()
        assert threads == "inherit", f"rank {rank}: its threads may run on other CPUs than the process"
        assert parse_cpus(ran_on) <= parse_cpus(cpus), f"rank {rank} ran on {ran_on}, outside {cpus}"
        allowed.append(parse_cpus(cpus))
    return allowed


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


@pytest.mark.parametrize("setup", [SPLIT_T3K, DUAL_HOST], ids=["one_phase1_process", "two_phase1_processes"])
def test_ranks_get_their_own_cores(setup):
    cores = usable_cores()
    allowed = run_ranks(setup)
    if len(cores) < RANKS * MIN_CORES_PER_RANK:
        assert all(cpus == os.sched_getaffinity(0) for cpus in allowed), "too few cores to split: ranks run unbound"
    else:
        assert_split(allowed, cores)


def test_excluded_cpus_are_left_out():
    excluded = {min(os.sched_getaffinity(0))}
    cores = usable_cores(excluded)
    if len(cores) < RANKS * MIN_CORES_PER_RANK:
        pytest.skip("too few cores to split after the exclusion")
    allowed = run_ranks(DUAL_HOST, "--rank-cpu-exclude", ",".join(map(str, sorted(excluded))))
    assert_split(allowed, cores)


def test_binding_none_leaves_ranks_unbound():
    allowed = run_ranks(DUAL_HOST, "--rank-cpu-binding", "none")
    assert all(cpus == os.sched_getaffinity(0) for cpus in allowed)
