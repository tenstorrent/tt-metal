"""F350 (owner 2026-12-07, DeepSeek-V4.1 PL.12): the spec's tests.gate_env reaches every gate run (and through the
request env the resident runner), so a ladder never depends on who started the runner."""

from models.demos.common.bringup.core import gate as G


class _Spec:
    path = None

    def __init__(self, env):
        self._env = env

    def get(self, key, default=None):
        return self._env if key == "tests.gate_env" else default


class _Ledger:
    results_dir = "/tmp/results"


def test_the_spec_gate_env_is_in_every_gate_run():
    env = G.gate_env(_Spec({"TT_METAL_SHM_TRACKING_DISABLED": 1}), _Ledger(), "T.1")
    assert env["TT_METAL_SHM_TRACKING_DISABLED"] == "1"


def test_no_gate_env_changes_nothing():
    env = G.gate_env(_Spec(None), _Ledger(), "T.1")
    assert "TT_METAL_SHM_TRACKING_DISABLED" not in env or env["TT_METAL_SHM_TRACKING_DISABLED"] == __import__(
        "os"
    ).environ.get("TT_METAL_SHM_TRACKING_DISABLED")
