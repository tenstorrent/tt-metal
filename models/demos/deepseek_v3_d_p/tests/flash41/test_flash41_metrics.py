# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Check producer timing, runner interoperability and failure handling."""

import json
import sys

import pytest

from models.demos.common.prefill.runners.ci import perf_gate
from models.demos.deepseek_v3_d_p.tests.flash41.metrics import measure, report


def _rows(ms, n=11):
    return [(i * ms * 10**6, [(i * ms + ms - 39 + j) * 10**6 for j in range(40)]) for i in range(n)]


@pytest.mark.parametrize("trace", [True, False])
def test_retirement(trace, tmp_path, monkeypatch):
    samples = [measure(_rows(ms), trace) for ms in (200, 150, 100, 250, 50)]
    rec = report(samples, tmp_path, trace)
    assert rec["selected_sample"] == 1
    assert rec["steady_tokens_per_s"] == pytest.approx(5120 / 0.15)
    assert rec["throughput_tok_s"]["@50k"] == pytest.approx(5120 / 0.15)
    assert rec["chunk_index"] == {"@5k": 0, "@50k": 9}
    assert rec["ttfs_ms"] == 150
    if trace:
        assert not rec["ttft_s"] and not rec["chunk_time_ms"]
    else:
        assert rec["ttft_s"]["@50k"] == pytest.approx(1.389)
        assert rec["chunk_time_ms"]["@50k"] == pytest.approx(40)
    path = tmp_path / ("trace.json" if trace else "eager.json")
    assert len(json.loads(path.read_text())["samples"]) == 5
    monkeypatch.setattr(sys, "argv", ["perf_gate.py", str(path), "--require", "1"])
    assert perf_gate.main() == 0


def test_reject_incomplete(expect_error):
    rows = _rows(200)
    with expect_error(ValueError, "Incomplete"):
        measure(rows[:-1], True)
    rows[3][1].pop()
    with expect_error(ValueError, "40 monotone"):
        measure(rows, False)
    with expect_error(ValueError, "five measured"):
        report([], None, False)


@pytest.mark.parametrize("trace", [False, True])
def test_glm53_probe_windows(trace, expect_error):
    rows = _rows(200, 204)
    # Slow only the last retirement by 100 ms. The tail covers four retire intervals.
    rows[-1][1][:] = [t + 100000000 for t in rows[-1][1]]
    rec = measure(rows, trace, probes=True)
    rates = rec["throughput_tok_s"]
    assert list(rates) == ["@5k", "@50k", "@100k", "@255k", "@510k", "@1020k"]
    assert rec["max_seq"] == 1044480
    assert rates["@510k"] == pytest.approx(5120 / 0.2)
    assert rates["@1020k"] == pytest.approx(4 * 5120 / 0.9)
    if trace:
        assert not rec["ttft_s"] and not rec["chunk_time_ms"]
    else:
        assert rec["ttft_s"]["@1020k"] == pytest.approx(40.739)
        assert rec["chunk_time_ms"]["@1020k"] == pytest.approx(40)
    with expect_error(ValueError, "Incomplete"):
        measure(rows[:-1], trace, probes=True)


@pytest.mark.parametrize("trace", [True, False])
def test_prompt_gate(trace, monkeypatch, tmp_path, capsys):
    rec = measure(_rows(200, 204), trace, probes=True)
    data, table = tmp_path / "record.json", tmp_path / "table.json"
    argv = ["perf_gate.py", str(data), "--prompt-chunks", "204", "--prompt-probes", *rec["throughput_tok_s"]]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(perf_gate, "fail_deterministic", perf_gate.fail)
    rates = rec["throughput_tok_s"]
    targets = {label: {"throughput_tok_s": 25600} for label in rates}
    margins = {label: {"throughput_tok_s": 0.05} for label in rates}
    config = {"margin": {"throughput_tok_s": 0.015, "ttft_s": 0.015, "chunk_time_ms": 0.1}, "baselines": {}}

    def gate():
        data.write_text(json.dumps(rec))
        table.write_text(json.dumps(config))
        return perf_gate.main()

    assert gate() == 0  # Local calibration
    mode = "sc1_trace" if trace else "sc1_eager"
    argv.extend(
        ["--table", str(table), "--model", "flash41", "--config", mode, "--power", "14kw", "--require-baseline", "1"]
    )
    assert gate() == 1
    output = capsys.readouterr().out
    assert all(f"TPS {label}:" in output for label in rates)
    assert "TTFS @5k:" in output
    assert ("TTFT @50k:" in output) == (not trace)

    config["baselines"]["flash41"] = {mode: {"14kw": targets, "margin": margins}}
    assert gate() == 0  # TTFS is measured independently of any layer timing targets.
    if not trace:
        targets["@50k"].update(ttft_s=1.839, chunk_time_ms=40)
        assert gate() == 0
        targets["@50k"]["ttft_s"] = 3
        assert gate() == 1
        targets["@50k"]["ttft_s"] = 1.839

    for label in list(rates):
        original = targets.pop(label)
        assert gate() == 1
        targets[label] = original
        for rate, expected_rc in [(24576, 0), (26624, 0), (24319, 1), (26881, 1)]:
            rates[label] = rate
            assert gate() == expected_rc
        rates[label] = 25600

    for metrics, key, invalid in [
        (targets["@50k"], "throughput_tok_s", [None, 0, float("nan")]),
        (rec, "num_chunks", [203]),
        (rec, "ttfs_ms", [0, float("inf")]),
        (rates, "@255k", [0, float("nan")]),
    ]:
        original = metrics.pop(key)
        assert gate() == 1
        for value in invalid:
            metrics[key] = value
            assert gate() == 1
        metrics[key] = original

    for invalid in [0, 1, float("nan")]:
        margins["@1020k"]["throughput_tok_s"] = invalid
        assert gate() == 1


@pytest.mark.parametrize("trace", [True, False])
def test_shared_probe_clock(trace, tmp_path, expect_error):
    from models.demos.deepseek_v3_d_p.tests.flash41.metrics import serving_metrics

    path = tmp_path / "producer.log"
    layers = ",".join(f"{i}-{i+1}@{i:.1f}" for i in range(40))
    rows = []
    for warmup, n in [(1, 10), (0, 204)]:
        for i in range(n):
            end = 1 + (len(rows) + 1) * 0.2
            rows.append(
                f"[producer] CHUNK_RETIRE slot=0 start={i*5120} end={(i+1)*5120} "
                f"first={end-0.04:.6f} retire={end:.6f} warmup={warmup} acks=40 layers={layers}\n"
            )
    rows.append("[producer] first_push=3.01\n")
    path.write_text("".join(rows))
    rec = serving_metrics(tmp_path, trace)
    assert rec["ttfs_ms"] == pytest.approx(190)
    assert rec["throughput_tok_s"] == pytest.approx(measure(_rows(200, 204), trace, probes=True)["throughput_tok_s"])
    assert bool(rec["ttft_s"]) == (not trace)
    assert rec["num_chunks"] == 204
    for bad, reason in [
        (rows[:-1], "first measured push"),
        ([*rows, rows[-1]], "first measured push"),
        ([*rows[:-1], "[producer] first_push=3.17"], "first measured push"),
        ([rows[0].replace("2-3@2.0", "2-3@0.0"), *rows[1:]], "Non-monotone"),
        ([rows[0].replace("39-40@39.0", "39-40@41.0"), *rows[1:]], "Non-monotone"),
        ([rows[0].replace("39-40@39.0", "malformed"), *rows[1:]], "40 ordered"),
        (rows[1:], "Incomplete"),
        ([*rows[:10], *rows[11:13], rows[10], *rows[13:]], "Wrong SC1 retirement"),
        ([rows[0].replace("0-1@", "1-2@"), *rows[1:]], "40 ordered"),
    ]:
        path.write_text("".join(bad))
        with expect_error(ValueError, reason):
            serving_metrics(tmp_path, trace)


@pytest.mark.parametrize("fail", [False, True])
def test_serving_launch(tmp_path, monkeypatch, expect_error, fail):
    import os
    from types import SimpleNamespace
    from unittest.mock import Mock

    from models.demos.deepseek_v3_d_p.tests.flash41 import runner as launch

    runtime = SimpleNamespace(
        config=SimpleNamespace(max_seq_len=1049600, num_users=2, forward_chunks=1, use_trace=True),
        mesh_device=object(),
        checkpoint=object(),
    )
    original = launch._load
    proc = Mock()
    proc.wait.return_value = 0
    proc.poll.return_value = None if fail else 0
    popen = Mock(return_value=proc)
    monkeypatch.setattr(launch.subprocess, "Popen", popen)

    def serve(*args):
        assert args[:4] == (runtime, cache, runtime.mesh_device, runtime.checkpoint)
        assert args[-2:] == (0, True)
        env = popen.call_args.kwargs["env"]
        assert env["PREFILL_H2D_SERVICE_ID"] == os.environ["PREFILL_H2D_SERVICE_ID"]
        assert env["PREFILL_NUM_USERS"] == "1" and os.environ["PREFILL_NUM_USERS"] == "2"
        assert env["PREFILL_PRODUCER_CHUNKS"] == "204" and env["PREFILL_PRODUCER_WARMUP_CHUNKS"] == "10"
        assert env["PREFILL_SEND_SHUTDOWN"] == env["PREFILL_PRODUCER_DRAIN_ACKS"] == "1"
        if fail:
            raise RuntimeError("runner failed")

    def load(name):
        module = original(name)
        if name == "prefill_runner":
            module._serve_request = serve
            size = module.ttnn.Size(1)
            module.ttnn = Mock(distributed_context_get_size=lambda: size)
        return module

    monkeypatch.setattr(launch, "_load", load)
    cache = object()
    args = runtime, cache, tmp_path, tmp_path / "logs"
    if fail:
        with expect_error(RuntimeError, "runner failed"):
            launch.serve_probes(*args)
        proc.kill.assert_called_once()
        proc.wait.assert_called_once_with(timeout=10)
    else:
        launch.serve_probes(*args)
        proc.kill.assert_not_called()
        proc.wait.assert_called_once_with(timeout=60)


@pytest.mark.parametrize(
    "case, count, labels", [("timing", 11, "@5k @50k"), ("probes", 204, "@5k @50k @100k @255k @510k @1020k")]
)
def test_gate_arguments(case, count, labels):
    import subprocess

    from models.demos.deepseek_v3_d_p.tests.flash41 import metrics

    args = subprocess.check_output([sys.executable, metrics.__file__, case], text=True)
    assert args.split() == ["--prompt-chunks", str(count), "--prompt-probes", *labels.split()]
