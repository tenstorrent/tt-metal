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


def test_the_contract_sink_implements_every_abstract_method_of_the_engine_sink():
    """F376 (DeepSeek-V4.1 KC.2, 2026-12-22): mainline added LayerCompletionSink.chunk_failed (#67712) as an abstract
    method; the contract test's Sink lacked it and every contract run failed at instantiation (TypeError, 3 s)."""
    import re
    from pathlib import Path

    from models.demos.common.prefill.runners.layer_completion_ring_writer import LayerCompletionSink

    src = Path(__file__).resolve().parents[1].joinpath("testing", "contract.py").read_text()
    body = src[src.index("class Sink(LayerCompletionSink):") :]
    missing = [m for m in sorted(LayerCompletionSink.__abstractmethods__) if not re.search(rf"def {m}\(self", body)]
    assert not missing, f"testing/contract.py Sink lacks {missing}"
