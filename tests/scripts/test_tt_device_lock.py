# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Tests for the machine reset and the repeat-hang guard of scripts/tt-device-lock.sh. No device needed.

Every test runs bash in its own user + mount namespace with a fresh tmpfs on /tmp, so the lock, marker, flag and log
files are private to the test (the machine's own /tmp/tt-device.* files are never touched). Jobs lease regions of a
three-region pool the way run_safe_pytest.sh does (host lock shared on fd 9, then a region's chip locks); the
machine_reset command only appends its start time to /tmp/resets.log.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

LOCK = Path(__file__).resolve().parents[2] / "scripts" / "tt-device-lock.sh"


def _namespaces_work() -> bool:
    if not shutil.which("unshare"):
        return False
    r = subprocess.run(["unshare", "-rm", "bash", "-c", "mount -t tmpfs none /tmp"], capture_output=True)
    return r.returncode == 0


pytestmark = pytest.mark.skipif(not _namespaces_work(), reason="needs unprivileged user + mount namespaces")

RESET_OK = "date +%s.%N >> /tmp/resets.log; sleep 1"
RESET_FAILS = "date +%s.%N >> /tmp/resets.log; false"

# job.sh <name> <hold seconds> <clean|lost> [hung]: lease a region, mark it dirty as a run does, hold it, then end clean
# (flag removed) or lost (flag kept, then tt_device_recover_lost_region, as a run's exit handler does). hung: the run's
# dispatch-timeout triage log is written right after the lease, as run_safe_pytest.sh's would be. Events go to
# /tmp/events as "<name> <what> <epoch>"; its exit code is the lease's (3 = no region).
JOB = r"""
. "$LOCK"
tt_device_lock_setup
exec 9>"$TT_DEVICE_LOCK_FILE"
flock -s 9
tt_device_lock_chips || { echo "$1 nolease $(date +%s.%N)" >> /tmp/events; exit 3; }
echo "$1 leased $(date +%s.%N) $TT_DEVICE_REGION_NAME" >> /tmp/events
touch "$TT_DEVICE_DIRTY_FLAG"
[[ "${4:-}" == hung ]] && echo "dispatch timeout triage" > "/tmp/safe-pytest-triage-$$.log"
sleep "$2"
[[ "$3" == clean ]] && rm -f "$TT_DEVICE_DIRTY_FLAG"
echo "$1 done $(date +%s.%N)" >> /tmp/events
[[ "$3" == lost ]] && tt_device_recover_lost_region "test: $1 lost its region"
echo "$1 exit $(date +%s.%N)" >> /tmp/events
"""


def _run(body: str, *, machine_reset: str | None = RESET_OK, reset: str = "none", env: str = "") -> dict:
    regions = ", ".join(f'{{"name": "r{i}", "devices": [{i}], "mesh_shape": [1, 1]}}' for i in range(3))
    mr = f'"machine_reset": "{machine_reset}", ' if machine_reset else ""
    script = f"""
set -u
mount -t tmpfs none /tmp || exit 99
cat > /tmp/regions.json <<'JSON'
{{{mr}"reset": "{reset}", "regions": [{regions}]}}
JSON
export TT_DEVICE_REGIONS=/tmp/regions.json LOCK={LOCK}
{env}
cat > /tmp/job.sh <<'SH'
{JOB}
SH
touch /tmp/events /tmp/resets.log
{body}
wait
echo "=== events"; cat /tmp/events
echo "=== resets"; cat /tmp/resets.log
echo "=== flags"; ls /tmp | grep '^tt-device.dirty' || true
echo "=== marker"; cat /tmp/tt-device.reset-pending 2>/dev/null || true
echo "=== failed"; cat /tmp/tt-device.reset-failed 2>/dev/null || true
"""
    r = subprocess.run(["unshare", "-rm", "bash", "-c", script], capture_output=True, text=True, timeout=120)
    assert r.returncode != 99, r.stderr
    sections, cur = {}, None
    for line in r.stdout.splitlines():
        if line.startswith("=== "):
            cur = line[4:]
            sections[cur] = []
        elif cur:
            sections[cur].append(line)
    events = {}
    for line in sections.get("events", []):
        name, what, t, *rest = line.split()
        events[(name, what)] = (float(t), rest[0] if rest else None)
    return {
        "events": events,
        "resets": [float(x) for x in sections.get("resets", [])],
        "flags": sections.get("flags", []),
        "marker": sections.get("marker", []),
        "failed": sections.get("failed", []),
        "stdout": r.stdout,
        "stderr": r.stderr,
        "returncode": r.returncode,
    }


def test_a_lost_region_resets_the_machine_after_the_running_jobs():
    r = _run(
        """
bash /tmp/job.sh A 3 clean &
sleep 0.5
bash /tmp/job.sh B 0.2 lost &
sleep 1
bash /tmp/job.sh C 0.2 clean &
"""
    )
    ev = r["events"]
    assert len(r["resets"]) == 1, r["stderr"]
    reset_at = r["resets"][0]
    assert reset_at >= ev[("A", "done")][0]  # waited for the running neighbour
    assert ev[("C", "leased")][0] >= reset_at + 1  # a lease asked for while the reset was pending waited for it
    assert ev[("B", "exit")][0] >= reset_at + 1  # the run that lost its region returns once the reset is done
    assert r["flags"] == [] and r["marker"] == [] and r["failed"] == []
    assert "machine reset done" in r["stderr"]


def test_a_reset_only_hung_runs_hold_up_waits_for_them_without_stopping_healthy_regions():
    """A hung run (triage written) that goes on holding its region must not hold every other region's leases off:
    the reset another lost region asks for is deferred to the hung run's end, and its own exit runs it."""
    r = _run(
        """
bash /tmp/job.sh A 6 lost hung &
sleep 0.5
bash /tmp/job.sh B 0.2 lost &
sleep 2.5
bash /tmp/job.sh C 0.2 clean &
""",
        env="export TT_DEVICE_RESET_POLL_S=1",
    )
    ev = r["events"]
    assert len(r["resets"]) == 1, r["stderr"]
    assert "machine reset deferred" in r["stderr"]
    assert ev[("B", "exit")][0] < ev[("A", "done")][0]  # the lost run did not wait for the hung one
    assert ev[("C", "leased")][0] < ev[("A", "done")][0]  # a healthy region was leased meanwhile
    assert r["resets"][0] >= ev[("A", "done")][0]  # the reset ran when the hung run ended
    assert r["flags"] == [] and r["marker"] == [] and r["failed"] == []


def test_a_quarantine_found_while_leasing_is_reset_before_the_lease():
    r = _run("touch /tmp/tt-device.dirty.1\nbash /tmp/job.sh D 0.1 clean &")
    assert len(r["resets"]) == 1, r["stderr"]
    assert r["events"][("D", "leased")][0] >= r["resets"][0] + 1
    assert r["flags"] == [] and r["marker"] == []
    assert "found while leasing" in r["stderr"]


def test_two_regions_lost_together_take_one_reset():
    r = _run("bash /tmp/job.sh B1 0.5 lost &\nbash /tmp/job.sh B2 0.5 lost &")
    assert len(r["resets"]) == 1, r["stderr"]
    assert r["flags"] == [] and r["marker"] == []


def test_a_failed_reset_keeps_the_quarantine_and_is_not_retried_at_once():
    r = _run(
        """
touch /tmp/tt-device.dirty.1
bash /tmp/job.sh E 0.1 clean
bash /tmp/job.sh F 0.1 clean
touch /tmp/tt-device.dirty.0 /tmp/tt-device.dirty.2
bash /tmp/job.sh G 0.1 clean &
""",
        machine_reset=RESET_FAILS,
    )
    ev = r["events"]
    assert len(r["resets"]) == 1, r["stderr"]  # E tried once; F and G did not try again
    assert ev[("E", "leased")][1] in ("r0", "r2") and ev[("F", "leased")][1] in ("r0", "r2")
    assert ("G", "nolease") in ev  # every region quarantined and no reset allowed: the lease fails
    assert "tt-device.dirty.1" in r["flags"] and r["failed"] and r["marker"] == []
    assert "machine reset FAILED" in r["stderr"]


def test_a_drain_that_never_ends_gives_up():
    r = _run(
        "bash /tmp/job.sh A 6 clean &\nsleep 0.5\nbash /tmp/job.sh B 0.1 lost &",
        env="export TT_DEVICE_RESET_DRAIN_MAX_S=2 TT_DEVICE_RESET_POLL_S=1",
    )
    ev = r["events"]
    assert r["resets"] == []
    assert ev[("B", "exit")][0] < ev[("A", "done")][0]  # gave up, A still running
    assert r["failed"] and "still running" in r["failed"][0] and r["marker"] == []
    assert "tt-device.dirty.1" in r["flags"] or "tt-device.dirty.0" in r["flags"] or "tt-device.dirty.2" in r["flags"]


def test_without_machine_reset_a_lost_region_stays_quarantined():
    r = _run(
        """
bash /tmp/job.sh B 0.1 lost
touch /tmp/tt-device.dirty.0 /tmp/tt-device.dirty.1 /tmp/tt-device.dirty.2
bash /tmp/job.sh C 0.1 clean &
""",
        machine_reset=None,
    )
    assert r["resets"] == [] and ("C", "nolease") in r["events"]
    assert "recover the machine" in r["stderr"]


def test_the_reset_marker_has_one_owner():
    r = _run(
        """
. "$LOCK"
bash -c '. "$LOCK"; _tt_device_reset_marker claim && echo owner-claimed; sleep 2; _tt_device_reset_marker release' &
sleep 0.5
_tt_device_reset_marker claim && echo second-claimed || echo second-refused
_tt_device_reset_marker release
cat /tmp/tt-device.reset-pending >/dev/null 2>&1 && echo marker-kept-after-foreign-release
wait
cat /tmp/tt-device.reset-pending >/dev/null 2>&1 || echo marker-gone-after-owner-release
echo 999999 > /tmp/tt-device.reset-pending
_tt_device_reset_marker claim && echo stale-claimed
""",
    )
    out = r["stdout"]
    for word in (
        "owner-claimed",
        "second-refused",
        "marker-kept-after-foreign-release",
        "marker-gone-after-owner-release",
        "stale-claimed",
    ):
        assert word in out, out + r["stderr"]
    assert "second-claimed" not in out


def test_the_hang_guard_refuses_a_test_that_hung_twice():
    r = _run(
        """
. "$LOCK"
tt_device_lock_setup
k=$(tt_device_hang_key /repo tests/a.py::t)
tt_device_hang_guard "$k" A && echo first-ok
tt_device_record_hang "$k" "a"
tt_device_hang_guard "$k" A && echo after-one-ok
tt_device_record_hang "$k" "a"
tt_device_hang_guard "$k" "this test selection (tests/a.py::t)" || echo after-two-refused
tt_device_hang_guard "$(tt_device_hang_key /repo tests/b.py)" B && echo other-ok
sleep 3.1  # the log keeps whole seconds
TT_DEVICE_HANG_WINDOW_S=2 tt_device_hang_guard "$k" A && echo window-passed-ok
""",
    )
    out = r["stdout"]
    for word in ("first-ok", "after-one-ok", "after-two-refused", "other-ok", "window-passed-ok"):
        assert word in out, out + r["stderr"]
    assert "REFUSED: this test selection (tests/a.py::t) hung 2 times" in r["stderr"]


def test_the_hang_guard_is_off_where_regions_reset_themselves():
    r = _run(
        """
. "$LOCK"
tt_device_lock_setup
k=$(tt_device_hang_key /repo t)
tt_device_record_hang "$k" a; tt_device_record_hang "$k" a; tt_device_record_hang "$k" a
tt_device_hang_guard "$k" A && echo boards-ok
""",
        reset="boards",
        machine_reset=None,
    )
    assert "boards-ok" in r["stdout"], r["stderr"]


def _end_on_hang(triage: str, *, write_after: float | None, grows_until: float = 0.0, timeout: float = 30) -> tuple:
    """A stand-in session (sleep 600) and tt_device_end_on_hang watching it with 2 s stability, 0.2 s polls; the
    triage log is written `write_after` seconds in (None: never) and keeps growing until `grows_until`."""
    script = f"""
. "{LOCK}"
log=$(mktemp); rm -f "$log"
sleep 600 & pid=$!
tt_device_end_on_hang "$pid" "$log" 2 0.2 & watch=$!
if [[ "{write_after}" != None ]]; then
    sleep {write_after or 0}
    end=$(( $(date +%s%N) + {int(grows_until * 1e9)} ))
    echo "{triage}" >> "$log"
    while (( $(date +%s%N) < end )); do echo more >> "$log"; sleep 0.3; done
    kill -0 "$pid" 2>/dev/null && echo alive_after_growth=1
fi
start=$(date +%s%N)
for _ in $(seq 1 $(( {int(timeout)} * 10 ))); do kill -0 "$pid" 2>/dev/null || break; sleep 0.1; done
if kill -0 "$pid" 2>/dev/null; then echo alive; kill -9 "$pid"; else echo killed; fi
wait "$watch"; echo "watch=$?"
echo "after_ms=$(( ($(date +%s%N) - start) / 1000000 ))"
rm -f "$log"
"""
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=timeout + 60)
    out = dict(line.split("=", 1) for line in r.stdout.split() if "=" in line)
    state = [w for w in r.stdout.split() if w in ("alive", "killed")]
    return state[0], out, r.stderr


def test_a_dispatch_timeout_ends_the_session_once_its_triage_is_written():
    state, out, err = _end_on_hang("triage", write_after=0.5, grows_until=2.0)
    assert out.get("alive_after_growth") == "1"  # not while the triage was still being written
    assert state == "killed" and out["watch"] == "0" and "ending the session" in err


def test_without_a_triage_the_session_is_left_alone():
    state, out, _ = _end_on_hang("", write_after=None, timeout=4)
    assert state == "alive"


def _preempt(pending: bool, after: int, pending_at: float = 0.0, limit: float = 8.0) -> dict:
    """A stand-in session (sleep 600) and tt_device_preempt_on_reset watching it (0.2 s polls), in a private /tmp;
    a reset becomes pending `pending_at` s in (its marker names a live process) when `pending`."""
    script = f"""
set -u
mount -t tmpfs none /tmp || exit 99
. "{LOCK}"
tt_device_lock_setup
sleep 600 >/dev/null 2>&1 & s=$!
owner=
start=$(date +%s%N)
tt_device_preempt_on_reset "$s" /tmp/pre.flag {after} 0.2 & w=$!
if [[ {str(pending).lower()} == true ]]; then
    sleep {pending_at}; sleep 600 >/dev/null 2>&1 & owner=$!; echo "$owner" > /tmp/tt-device.reset-pending
fi
for _ in $(seq 1 {int(limit * 10)}); do kill -0 "$s" 2>/dev/null || break; sleep 0.1; done
if kill -0 "$s" 2>/dev/null; then echo state=alive; kill -9 "$s"; else echo state=killed; fi
echo after_ms=$(( ($(date +%s%N) - start) / 1000000 ))
wait "$w"; echo watch=$?
[[ -s /tmp/pre.flag ]] && echo flag=1 || echo flag=0
[[ -n "$owner" ]] && kill -9 "$owner" 2>/dev/null
"""
    r = subprocess.run(["unshare", "-rm", "bash", "-c", script], capture_output=True, text=True, timeout=60)
    assert r.returncode != 99, r.stderr
    out = dict(line.split("=", 1) for line in r.stdout.split() if "=" in line)
    out["stderr"] = r.stderr
    return out


def test_a_pending_reset_preempts_a_session_once_it_has_run_the_limit():
    out = _preempt(pending=True, after=2, pending_at=0.3)
    assert out["state"] == "killed" and out["flag"] == "1" and out["watch"] == "0"
    assert int(out["after_ms"]) >= 1900  # not before the session had run the limit
    assert "preempted after" in out["stderr"]


def test_no_pending_reset_never_preempts():
    out = _preempt(pending=False, after=1, limit=4)
    assert out["state"] == "alive" and out["flag"] == "0"


def test_preemption_off_with_zero_limit():
    out = _preempt(pending=True, after=0, limit=3)
    assert out["state"] == "alive" and out["flag"] == "0"
