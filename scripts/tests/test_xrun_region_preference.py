# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the login dispatcher with local locks, stubbed reservations and no Slurm calls."""

import fcntl
import hashlib
import os
from pathlib import Path
import subprocess

import pytest


XRUN = Path(__file__).resolve().parents[1] / "exabox/xrun"


@pytest.fixture
def dispatch(tmp_path):
    regions = tmp_path / "regions.json"
    regions.touch()
    # xrun hashes the output of readlink -f, including its newline.
    key = hashlib.sha1(f"{regions.resolve()}\n".encode()).hexdigest()[:12]
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/tt_regions.py").write_text(
        """import sys
if sys.argv[1] == 'hosts':
    print('bh-lb-a', 'bh-glx-b', sep='\\n')
elif sys.argv[1] == 'available':
    for name,host,job in [('row0','bh-glx-b',21),('lb0','bh-lb-a',10),('row1','bh-glx-b',21),('lb1','bh-lb-a',10)]:
        if not sys.argv[3] or name in sys.argv[3].split(','):
            print(name,host,job,sep='\\t')
else:
    sys.exit(2)
"""
    )

    def run(prefix, held, pins=""):
        env = dict(
            PATH=os.environ["PATH"],
            XRUN_MODE="login",
            XRUN_DRY_RUN="1",
            XRUN_REPO_OVERRIDE=str(tmp_path),
            XRUN_DATA=str(tmp_path),
            XRUN_REGION_LOCK_DIR=str(tmp_path),
            TT_DEVICE_REGIONS=str(regions),
            TT_DEVICE_REGION=pins,
            XRUN_PREFERRED_HOST_PREFIX=prefix,
            XRUN_REGION_WAIT_S="1",
            XRUN_REGION_POLL_S="1",
        )
        locks = [(tmp_path / f"{key}.{name}.lock").open("a") for name in held]
        try:
            for lock in locks:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return subprocess.run(
                [XRUN, "test", "sample.py"], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=10
            )
        finally:
            for lock in locks:
                lock.close()

    return run


@pytest.mark.parametrize("prefix,preferred,other", [("bh-lb-", "lb", "row"), ("bh-glx-", "row", "lb")])
def test_preference_and_fallback(dispatch, prefix, preferred, other):
    result = dispatch(prefix, [preferred + "0"])
    assert result.returncode == 0 and f"TT_DEVICE_REGION={preferred}1 " in result.stdout
    result = dispatch(prefix, [preferred + "0", preferred + "1", other + "0"])
    assert result.returncode == 0 and f"TT_DEVICE_REGION={other}1 " in result.stdout


def test_explicit_region_still_wins(dispatch):
    result = dispatch("bh-lb-", [], "row0")
    assert result.returncode == 0 and "NODE_JOB=21 TT_DEVICE_REGION=row0 " in result.stdout
    result = dispatch("bh-lb-", ["row0"], "row0")
    assert result.returncode == 3 and "every usable region" in result.stderr


@pytest.mark.parametrize("prefix", ["", "unknown"])
def test_no_match_still_uses_an_eligible_region(dispatch, prefix):
    result = dispatch(prefix, ["lb0", "lb1", "row1"])
    assert result.returncode == 0 and "TT_DEVICE_REGION=row0 " in result.stdout
