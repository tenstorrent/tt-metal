# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""F322 (DeepSeek-V4.1 VF.1): validate refuses a ledger in which a serving-contract test runs in no gate."""

from models.demos.common.bringup import __main__ as M
from models.demos.common.bringup.testing import serving as SV


class _Led:
    def __init__(self, tasks):
        self._t = tasks

    def tasks(self):
        return self._t


def test_a_contract_test_no_gate_runs_is_reported(monkeypatch):
    tests = [{"test": "m/tests/contract/test_cache_starts.py"}, {"test": "m/tests/contract/test_kv_layout.py"}]
    monkeypatch.setattr(SV, "tests", lambda spec: tests)
    led = _Led({"K.1": {"gate": {"cmd": "run m/tests/contract/test_kv_layout.py"}}})
    errs = M.contract_coverage(None, led)
    assert len(errs) == 1 and "test_cache_starts.py" in errs[0] and "F322" in errs[0]
    led = _Led({**led.tasks(), "VF.1": {"gate": {"cmd": "run m/tests/contract/test_cache_starts.py"}}})
    assert M.contract_coverage(None, led) == []
