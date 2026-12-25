"""Make the perf_automation package importable for tests without install.

Adds the perf_automation root (parent of this tests/ dir) to sys.path so
`import agent` resolves regardless of pytest's invocation cwd.
"""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


# --- hermetic by default -------------------------------------------------------------------------
# Several timers and classifiers now consult a Claude Code agent when they have no observation to
# scale from. That is correct in a run, but a TEST must never depend on an external process: it makes
# results non-deterministic (the agent's number varies), slow, and dependent on `claude` being on
# PATH. Tests that specifically exercise the agent path stub it and can opt in by unsetting this.

import pytest as _pytest


@_pytest.fixture(autouse=True)
def _no_live_agent_calls(monkeypatch):
    monkeypatch.setenv("PERF_MCP_NO_AGENT_CLASSIFY", "1")
    # Nor may a test install system packages (pkgtools.ensure_system_tool): the Galaxy reset path
    # installs its host tool when it is missing, and a test must never run apt-get on the machine.
    monkeypatch.setenv("TT_HW_PLANNER_NO_SYSTEM_INSTALL", "1")
    # Nor may a result depend on whether the checkout happens to have uncommitted edits.
    # record_kernel_attempt refuses an attempt with no source diff (NO SOURCE CHANGE), and it reads
    # that diff from the live git tree -- so tests that record synthetic attempts passed in a dirty
    # checkout and failed in a clean one. A test that exercises the diff gate itself unsets this.
    monkeypatch.setenv("PERF_MCP_ALLOW_NO_DIFF", "1")
    yield


@_pytest.fixture(autouse=True)
def _private_temp_state(tmp_path_factory, monkeypatch):
    """No test may touch the tool's REAL temp state.

    The ledger was only one of these files. perf_automation keeps ~20 more durable artifacts beside
    it -- baselines, gate verdicts, the knob cache, board topology, throughput, profile caches -- and
    every one is built inline as ``Path(tempfile.gettempdir()) / "perf_mcp_...json"`` at 24 separate
    call sites. None is truncated on startup, so whatever a test leaves is what the next REAL run
    reads. Proven, not theorised: a sentinel planted in perf_mcp_baseline_model_main.json was
    clobbered by this suite with test data (wall_ms 20.15, device_ms 0.3651) -- a value shaped exactly
    like the degenerate baselines we spend runs chasing.

    Redirecting ``tempfile.tempdir`` covers all 24 sites at once, because every one of them resolves
    through gettempdir(), which returns this global when set. Per-site edits would touch production
    code paths (including a containment check that legitimately means the real temp dir) for no extra
    safety here.

    The factory's own basetemp is created BEFORE the patch, so pytest's tmp_path machinery is
    unaffected by the redirect.
    """
    import tempfile as _tempfile

    box = tmp_path_factory.mktemp("tmpstate")
    monkeypatch.setenv("PERF_MCP_STATE_DIR", str(box))
    monkeypatch.setenv("PERF_MCP_LEDGER_DIR", str(box))
    # Nor may a test see -- and the recovery reaper SIGKILL -- a real process using the board: recover()
    # runs for real in several tests, and one killed a live device run. An empty directory has no holders.
    monkeypatch.setenv("TT_RECOVERY_DEVICE_DIR", str(box / "no_device_nodes"))
    # The BOARD dir too. It holds facts about the machine rather than the run -- the learned clamp
    # threshold -- so in production it sits one level above the per-model state dir, shared by every
    # model on the host. Unpinned here, that `.parent` walks straight out of this box and into the
    # shared pytest root, where tests inherit each other's clamp observations: a fully mocked test
    # then finds a threshold, reads the real die temperature, and waits 900 s for a hot board to cool.
    monkeypatch.setenv("PERF_MCP_BOARD_STATE_DIR", str(box))
    # AND THE START GATE IS OFF FOR THE SUITE, because it is a hardware behaviour and a unit test has
    # no hardware to gate on. An empty box used to switch it off by accident -- no observations meant
    # no learned threshold meant no wait -- so the isolation above was doing double duty. The moment
    # the threshold became a stated 65C that accident stopped working, and any test reaching the gate
    # polled the REAL thermometer for 900 s: test_fullpipe_2cq_gate hung the suite at 12%.
    #
    # Stated off, so it cannot depend on what the box happens to contain. The tests that exercise the
    # gate itself unset this in their own fixture and drive a mocked thermometer.
    monkeypatch.setenv("PERF_MCP_MAX_START_TEMP_C", "200")
    # AND THE RECOVERY SEES NO BOARD, because a unit test has none.
    #
    # recover() skips a reset when every chip reports a die temperature -- the gate that stops it
    # resetting a live board. Unpinned, that reads the HOST's sysfs: on a machine with healthy chips
    # every recovery test silently skipped its reset (35 failures), and on a machine without them
    # they passed. A test whose result depends on the hardware under the developer's desk is not a
    # test. The tests that exercise the gate patch this themselves.
    #
    # PATCHED AT THE PROBES LAYER, not on device_recovery, for two reasons found the hard way.
    # device_recovery is imported under two module names -- `agent.device_recovery` and
    # `models.experimental.perf_automation.agent.device_recovery` -- which Python keeps as separate
    # objects with separate globals, so patching one leaves the other reading the host. And several
    # fixtures call importlib.reload() on it, which discards any attribute patch outright. probes is
    # neither aliased nor reloaded, and _live_temps reads it at CALL time, so a patch here holds.
    #
    # And it is board_telemetry() rather than _sysfs_asic_temps: the parser is itself under test in
    # test_temperature_has_two_sources..., and stubbing it to silence the gate silenced those too.
    try:
        from agent import probes as _probes

        monkeypatch.setattr(_probes, "board_telemetry", lambda: ([], []), raising=False)
        # Nor may a test OPEN the device: the work probe runs a real op on every visible chip. None is
        # its "no evidence" answer, which leaves every caller deciding exactly as it did without it.
        # The tests of the probe itself drive it with a fake interpreter.
        monkeypatch.setattr(_probes, "device_runs_work", lambda *a, **k: None, raising=False)
    except Exception:  # noqa: BLE001 -- import-time failure here must not break collection
        pass
    # Belt and braces: anything still reaching gettempdir() directly (the containment check in
    # _reap_measurement_dir deliberately does) lands in the box too.
    monkeypatch.setattr(_tempfile, "tempdir", str(box))
    yield


@_pytest.fixture(autouse=True)
def _private_measurement_ledger(tmp_path_factory, monkeypatch):
    """Every test gets its OWN ledger.

    The ledger is deliberately durable and never truncated, so a test that writes to the real one
    leaves a PERMANENT anchor behind -- and the next test to render a report reads it. Not
    hypothetical: three `modeled_floor` rows leaked into the shared default file and made
    test_roofline_report report 341.47 ms whatever floor it was handed, but ONLY when run as part of
    the suite. An order-dependent failure in a report test is expensive to read, and a test that
    silently anchors a developer's real ledger is worse.

    Tests that exercise unkeyed/ambient behaviour delenv this themselves -- which is why the
    DIRECTORY is redirected too. PERF_MCP_LEDGER names ONE file, so deleting it sends any KEYED call
    in that same test straight back to the shared temp dir: test_floor_anchor_writeonce's deliberate
    delenv wrote a real perf_measurements_named_model_main.jsonl into /tmp beside a live run's
    ledger, where it was read as that run having split its anchors across two files. A delenv of
    PERF_MCP_LEDGER cannot switch PERF_MCP_LEDGER_DIR off.
    """
    box = tmp_path_factory.mktemp("ledger")
    monkeypatch.setenv("PERF_MCP_LEDGER_DIR", str(box))
    monkeypatch.setenv("PERF_MCP_LEDGER", str(box / "measurements.jsonl"))
    yield


# --- the machine a pricing test prices ------------------------------------------------------------
# The report has no default machine: it prices the hardware the run DETECTED (summary._run_env reads
# the run's manifest, perf_mcp prices with its manifest's env). A test whose numbers were written for
# one part says so here, through the same manifest path a real run uses, instead of relying on a
# fallback that silently chose a machine for every run.
@_pytest.fixture
def priced_on_blackhole(tmp_path, monkeypatch):
    import json as _json

    from agent.environment import ARCH_FACTS

    facts = dict(ARCH_FACTS["blackhole"])
    manifest = tmp_path / "_machine_manifest.json"
    manifest.write_text(_json.dumps({"env": facts}))
    monkeypatch.setenv("PERF_MCP_MANIFEST", str(manifest))
    return facts


# A make_run_profiled harness with no board: one collected test, no thermal wait, every chip visible.
# Shared so each test that drives a profiled run does not carry its own copy of the same stubs.
@_pytest.fixture
def one_collected_test():
    import subprocess as _sp

    def _collect(cmd, cwd, env=None, capture_output=None, text=None, timeout=None):
        return _sp.CompletedProcess(cmd, 0, "t.py::test_full[S128]\n1 test collected in 0.1s\n", "")

    return _collect


@_pytest.fixture
def quiet_profiler_probes(monkeypatch):
    from agent import device_recovery as _dr
    from agent import probes as _probes

    _probes._NODE_ID_CACHE.clear()
    monkeypatch.setattr(_probes, "_await_cool", lambda *a, **k: None)
    monkeypatch.setenv(_dr.DEVICES_ENV, "all")
    yield _probes
    _probes._NODE_ID_CACHE.clear()
