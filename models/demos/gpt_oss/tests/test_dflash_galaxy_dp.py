# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Batched DFlash, data parallel on a Blackhole Galaxy: one QuietBox 2 replica of gpt-oss-20b (1 x 4 tensor parallel)
per 2 x 2 ring of chips (demo/galaxy_dp.py), 8 on a Galaxy, each running tests/test_dflash_batched.py for its 32 - 256
users in its own process, all at once. Checks that every replica passes that test (its acceptance and its agreement
with the batch-32 decode), that the replicas, which serve the same prompts, decode the same tokens (they run the same
programs on identical rings, so any difference is a device-side race), and logs the aggregate tokens / s.

The replicas share the kernel cache. The first replica runs alone first, so that the programs are compiled once
(GALAXY_DP_WARM=0 skips it); GALAXY_DP_REPLICAS limits the number of replicas.

Run by hand on a Galaxy: no CI workflow runs it (CI has no Blackhole Galaxy gpt-oss job; tests/test_dflash_batched.py
runs on QuietBox 2 there). Off a Galaxy it skips.

    pytest models/demos/gpt_oss/tests/test_dflash_galaxy_dp.py -k users_32
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from loguru import logger

from models.demos.gpt_oss.demo import galaxy_dp

BATCHED_TEST = Path(__file__).parent / "test_dflash_batched.py"
RESULT_ENV, BARRIER_ENV = galaxy_dp.RESULT_ENV, galaxy_dp.BARRIER_ENV  # (shared with test_dflash_batched)
MIN_OVERLAP = 0.9  # the replicas' common timed interval / their longest timed window (else a warning)


def galaxy_rings():
    """(The Galaxy's 2 x 2 rings, {chip: PCI address}); skips when this is not a Blackhole Galaxy (no tt_umd / no
    devices / not 32 Blackhole chips) and fails when a Blackhole Galaxy does not tile into rings (a dead link, say)."""
    try:
        cluster = galaxy_dp.discover_cluster()
    except (ImportError, RuntimeError) as e:  # (no tt_umd bindings / no devices; any other error fails the test)
        pytest.skip(f"no cluster descriptor: {e}")
    chips = cluster.get_all_chips()
    if len(chips) != 32 or str(cluster.get_arch(next(iter(chips)))).split(".")[-1].upper() != "BLACKHOLE":
        pytest.skip("data-parallel DFlash runs on a Blackhole Galaxy (32 chips)")
    rings = galaxy_dp.find_rings(galaxy_dp.chip_links(cluster))
    assert rings, "the Galaxy's chips do not tile into 2 x 2 rings with 2 links per edge (a dead Ethernet link?)"
    bdfs = galaxy_dp.chip_bdfs(cluster)
    assert all(c in bdfs for r in rings for c in r), "not every chip has a PCI address (TT_VISIBLE_DEVICES needs one)"
    return rings, bdfs


def run_replicas(rings, cpus, bdfs, users, out_dir):
    """Run test_dflash_batched (users_<users>) on each ring at once, their timed rounds started together (a barrier);
    returns [(returncode, result or None, log)]. On any failure the replicas still running are terminated (then
    killed), so that none keeps its ring's chips."""
    procs = []
    try:
        for i, (ring, share) in enumerate(zip(rings, cpus)):
            env = galaxy_dp.replica_env(ring, share, bdfs)
            env[RESULT_ENV] = str(out_dir / f"replica{i}.json")
            env[BARRIER_ENV] = f"{len(rings)}:{out_dir / 'barrier'}"
            log = out_dir / f"replica{i}.log"
            # its own JUnit report: the replicas would otherwise share pytest.ini's path (and its per-second CI suffix)
            cmd = [sys.executable, "-m", "pytest", str(BATCHED_TEST), "-k", f"users_{users}", "-s",
                   "-p", "no:cacheprovider", f"--junitxml={out_dir / f'replica{i}.xml'}"]  # fmt: skip
            with open(log, "w") as f:
                procs.append((subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT,
                                               preexec_fn=galaxy_dp.pin(share)), log))  # fmt: skip
        # all replicas at once: a failed one stops the rest (finally below) instead of leaving them at the barrier; so
        # does one that exits 0 without a result (it skipped, so it never reaches the barrier)
        while True:
            rcs = [p.poll() for p, _ in procs]
            for i, rc in enumerate(rcs):
                if rc not in (None, 0) or (rc == 0 and not (out_dir / f"replica{i}.json").exists()):
                    tail = procs[i][1].read_text()[-4000:]
                    raise RuntimeError(
                        f"replica {i} on {rings[i]} exited with {rc}{'' if rc else ' without a result'}:\n{tail}"
                    )
            if all(rc is not None for rc in rcs):
                break
            time.sleep(0.5)
        out = []
        for i, (rc, (_, log)) in enumerate(zip(rcs, procs)):
            path = out_dir / f"replica{i}.json"
            out.append((rc, json.loads(path.read_text()) if path.exists() else None, log))
        return out
    finally:
        live = [p for p, _ in procs if p.poll() is None]
        for p in live:
            p.terminate()
        for p in live:
            try:
                p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


def common_interval(windows):
    """The timed windows [(start, end)]: (their common interval, the longest window, their span: first start to last
    end), in seconds (the common interval <= 0: they do not all overlap)."""
    common = min(e for _, e in windows) - max(s for s, _ in windows)
    return common, max(e - s for s, e in windows), max(e for _, e in windows) - min(s for s, _ in windows)


@pytest.mark.timeout(7200)
@pytest.mark.parametrize("users", [32, 64, 128, 256], ids=["users_32", "users_64", "users_128", "users_256"])
def test_dflash_galaxy_dp(users, tmp_path):
    rings, bdfs = galaxy_rings()
    n = min(len(rings), int(os.getenv("GALAXY_DP_REPLICAS", len(rings))))
    rings = rings[:n]
    cpus = galaxy_dp.cpu_shares(n)
    logger.info(f"{n} replicas on rings {rings}, {len(cpus[0])} host cores each")

    if os.getenv("GALAXY_DP_WARM", "1") == "1":  # compile the programs once
        warm = tmp_path / "warm"
        warm.mkdir()
        ((rc, _, log),) = run_replicas(rings[:1], [cpus[0]], bdfs, users, warm)
        assert rc == 0, f"warm-up replica failed:\n{log.read_text()[-4000:]}"

    t = time.perf_counter()
    results = run_replicas(rings, cpus, bdfs, users, tmp_path)
    wall = time.perf_counter() - t
    for i, (rc, res, log) in enumerate(results):
        assert rc == 0 and res is not None, f"replica {i} on {rings[i]} failed:\n{log.read_text()[-4000:]}"
        logger.info(
            f"replica {i} {rings[i]}: {res['rounds']} rounds of {res['round_ms']:.1f} ms, "
            f"{res['tokens_per_round']:.2f} tokens per round, {res['tok_s_user']:.1f} tok/s/user, "
            f"agreement {res['agreement']}"
        )
    res = [r for _, r, _ in results]
    total_users = sum(r["users"] for r in res)
    # the aggregate rate: the tokens every replica's users kept, over the span of the timed windows (the first start
    # to the last end)
    common, longest, span = common_interval([(r["t_start"], r["t_end"]) for r in res])
    total = sum(r["tokens_emitted"] for r in res) / span
    logger.info(
        f"data-parallel DFlash: {n} replicas x {users} users = {total_users} users, "
        f"{total / total_users:.1f} tok/s/user, {total:.0f} tok/s in all (timed windows: {common:.1f} s in common, "
        f"{longest:.1f} s longest, {span:.1f} s span; {wall:.0f} s wall)"
    )
    if common < MIN_OVERLAP * longest:
        logger.warning(f"the replicas' timed windows overlap for {common:.1f} s of {longest:.1f} s: not all concurrent")
    hashes = {r["tokens_sha256"] for r in res}
    assert len(hashes) == 1, f"the replicas decoded different tokens: {[r['tokens_sha256'][:12] for r in res]}"
