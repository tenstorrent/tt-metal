# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
import math
import re

import pytest


# GQA rows from both slots must report their per-layer minima, while MLA/index columns remain intact.
def test_ci_pcc_matrix_reports_gqa_and_preserves_mla_index(tmp_path, capsys):
    from models.demos.common.prefill.runners.ci.summarize_ci_run import _pcc_matrix

    log = tmp_path / "stderr"
    log.write_text("[1,0]<stderr>: layer 16: K=0.99980 V=0.99950\n" "[1,0]<stderr>: layer 16: K=0.99990 V=0.99924\n")
    _pcc_matrix(tmp_path)
    lines = capsys.readouterr().out.splitlines()
    assert lines[1].split() == ["layer", "K", "V"]
    assert lines[2].split() == ["16", "0.99980", "0.99924"]
    assert lines[-1].endswith("0.999240")

    with log.open("a") as output:
        output.write("slot 0 layer 16 KV PCC: nope=0.98500 pe=0.97500\n")
        output.write("slot 0 layer 16 (index rank 0) index PCC: 0.96500\n")
    _pcc_matrix(tmp_path)
    lines = capsys.readouterr().out.splitlines()
    assert lines[1].split() == ["layer", "kvpe.nope", "kvpe.pe", "K", "V", "index"]
    assert lines[2].split() == ["16", "0.98500", "0.97500", "0.99980", "0.99924", "0.96500"]
    assert lines[-1].endswith("0.965000")


def test_metrics_sidecar_splits_the_config_suffix_with_its_layout(tmp_path, monkeypatch):
    import json

    from models.demos.common.prefill.runners.ci.summarize_ci_run import _publish_json

    monkeypatch.setenv("PREFILL_SUMMARIES", str(tmp_path))
    for name, model, config in (
        ("kimi_k3_sc4_8x4", "kimi_k3", "sc4_8x4"),
        ("kimi_k3_sc4", "kimi_k3", "sc4"),
        ("glm53_mtp_kv_share_sc1", "glm53_mtp_kv_share", "sc1"),
    ):
        _publish_json({"num_chunks": 1}, name)
        rec = json.loads((tmp_path / "perf_json" / f"{name}.json").read_text())
        assert (rec["model"], rec["config"]) == (model, config)


def _d2d_line(rank, c, start, post, recv, free):
    where = "slot=- start=-" if start is None else f"slot=0 start={start}"
    return (
        f"[1,{rank}]<stderr>: 2026-11-24 | INFO | [pp rank {rank}] D2D_TIMING c={c} {where} "
        f"post={post:.6f} recv={recv:.6f} free={free:.6f}\n"
    )


def _write_stage_logs(root, offsets, warmup=2, chunks=3, chunk_size=10):
    """offsets[rank] = (post, recv, free) seconds past each chunk's whole second; one warmup request of `warmup`
    chunks first, then the measured request of `chunks`, then the shutdown record."""
    for rank, (post, recv, free) in offsets.items():
        log = root / "runner" / "1" / f"rank.{rank}" / "stderr"
        log.parent.mkdir(parents=True)
        lines = [f"[pp rank {rank}/{len(offsets)}] mesh=(8, 4) layers=[{rank}, {rank + 1}) is_first=x\n"]
        starts = [i * chunk_size for i in range(warmup)] + [i * chunk_size for i in range(chunks)] + [None]
        for c, start in enumerate(starts):
            t = float(c)
            lines.append(_d2d_line(rank, c, start, t + post, t + recv, t + free))
        log.write_text("".join(lines))


def test_stage_metrics_reads_each_rank_clock_and_takes_the_smaller_side_of_a_boundary(tmp_path):
    from models.demos.common.prefill.runners.ci.summarize_ci_run import _stage_metrics, _stage_records

    # Per chunk (one second apart): rank 0 hands off at +0.0 and its link is free at +0.2; rank 1 receives 50 ms after
    # it posts at +0.5; rank 2 receives 200 ms after it posts at +0.7. So:
    #   rank 0: fwd = 1.0 - 0.2 = 800 ms, send = 200 ms;  rank 1: recv = 50 ms, send = 0.6 - 0.5 = 100 ms
    #   rank 2: recv = 200 ms;  boundary 0->1 = min(200, 50) = 50 ms, 1->2 = min(100, 200) = 100 ms
    _write_stage_logs(tmp_path, {0: (0.0, 0.1, 0.2), 1: (0.5, 0.55, 0.6), 2: (0.7, 0.9, 0.95)})
    records, stages, notes = _stage_records(tmp_path, real_chunks=3, chunk_size=10)
    assert notes == [] and sorted(records) == [0, 1, 2]
    assert stages[1] == "layers=[1, 2)"
    lines, rec = _stage_metrics(records, stages, notes, chunk_size=10, probe_chunks={0, 2})
    cell = rec["d2d_stage_ms"]["0"]["@10"]
    assert round(cell["fwd"], 3) == 800.0 and round(cell["cycle"], 3) == 1000.0 and round(cell["send"], 3) == 200.0
    assert "recv" not in cell
    assert round(rec["d2d_stage_ms"]["2"]["@30"]["recv"], 3) == 200.0 and "send" not in rec["d2d_stage_ms"]["2"]["@30"]
    assert round(rec["boundary_ms"]["0->1"]["@30"]["transfer"], 3) == 50.0
    assert round(rec["boundary_ms"]["1->2"]["@10"]["transfer"], 3) == 100.0
    assert any(line.startswith("  0->1") for line in lines)


# The GLM-5.4 SC4 runner's startup lines, verbatim from a CI run at the PR head (mpirun's tag kept): the stage and
# host within it come before the mesh.
_MERGED_RANK_LINES = (
    "[1,0]<stdout>: [pp rank 0/4] stage=0/4 host_rank=0 mesh=(8, 4) passes=[0, 26) loop_passes=() layers=[0, 26) "
    "is_first=True is_last=False chunk_size=5120 forward_chunks=1 max_seq_len=1064960 num_users=32",
    "[1,1]<stdout>: [pp rank 1/4] stage=1/4 host_rank=0 mesh=(8, 4) passes=[26, 54) loop_passes=(1,) layers=[26, 54) "
    "is_first=False is_last=False chunk_size=5120 forward_chunks=1 max_seq_len=1064960 num_users=32",
    "[1,2]<stdout>: [pp rank 2/4] stage=2/4 host_rank=0 mesh=(8, 4) passes=[54, 82) loop_passes=(2,) layers=[26, 54) "
    "is_first=False is_last=False chunk_size=5120 forward_chunks=1 max_seq_len=1064960 num_users=32",
    "[1,3]<stdout>: [pp rank 3/4] stage=3/4 host_rank=0 mesh=(8, 4) passes=[82, 106) loop_passes=() layers=[54, 78) "
    "is_first=False is_last=True chunk_size=5120 forward_chunks=1 max_seq_len=1064960 num_users=32",
)


def test_stage_records_read_the_stage_from_the_runner_line_with_stage_and_host(tmp_path):
    from models.demos.common.prefill.runners.ci.summarize_ci_run import _stage_records

    _write_stage_logs(tmp_path, {rank: (0.0, 0.1, 0.2) for rank in range(4)})
    for rank, line in enumerate(_MERGED_RANK_LINES):
        log = tmp_path / "runner" / "1" / f"rank.{rank}" / "stderr"
        log.write_text(line + "\n" + "".join(log.read_text().splitlines(True)[1:]))
    records, stages, notes = _stage_records(tmp_path, real_chunks=3, chunk_size=10)
    assert notes == [] and sorted(records) == [0, 1, 2, 3]
    assert stages == {
        0: "passes=[0, 26) loop_passes=() layers=[0, 26)",
        1: "passes=[26, 54) loop_passes=(1,) layers=[26, 54)",
        2: "passes=[54, 82) loop_passes=(2,) layers=[26, 54)",
        3: "passes=[82, 106) loop_passes=() layers=[54, 78)",
    }


# A looped rank's setup line carries its pass positions between the mesh and its layers; each stage counts the
# positions it runs (stages 1 and 2 build the same layers for loop passes 1 and 2). The GLM-5.4 SC4 lines above, with
# the fields the runner now appends; without stage=, ranks group by their pass positions, not their shared layers.
@pytest.mark.parametrize("with_stage", [True, False])
def test_setup_line_of_a_looped_model(tmp_path, with_stage):
    import re

    from models.demos.common.prefill.runners.ci.summarize_ci_run import _setup_from_logs

    lines = [line + " sp=8 tp=4 sp_axis=0 traced=1\n" for line in _MERGED_RANK_LINES]
    if not with_stage:
        lines = [re.sub(r"stage=\d+/\d+ host_rank=\d+ ", "", line) for line in lines]
    (tmp_path / "stdout").write_text("".join(lines))
    assert _setup_from_logs(tmp_path) == (
        "4 stages x [8,4] (SP8 on mesh axis 0, TP4), 106 layers as 26+28+28+24, 32 slots, "
        "5120-token chunks, 1 per forward, traced"
    )


def test_stage_records_leave_out_a_rank_without_an_end_or_with_foreign_chunks(tmp_path):
    from models.demos.common.prefill.runners.ci.summarize_ci_run import _stage_records

    _write_stage_logs(tmp_path, {0: (0.0, 0.1, 0.2), 1: (0.5, 0.55, 0.6)})
    log = tmp_path / "runner" / "1" / "rank.1" / "stderr"
    log.write_text("".join(line for line in log.read_text().splitlines(True) if "slot=-" not in line))
    records, _, notes = _stage_records(tmp_path, real_chunks=3, chunk_size=10)
    assert sorted(records) == [0] and "rank 1: no shutdown record" in notes[0]
    # Asking for more chunks than the request holds reaches into the warmup: not the request's chunks in order.
    records, _, notes = _stage_records(tmp_path, real_chunks=4, chunk_size=10)
    assert records == {} and "rank 0: its last 4 chunks" in notes[0]


def test_perf_summary_and_gate_name_what_ran(tmp_path, monkeypatch):
    import json
    import sys

    from models.demos.common.prefill.runners.ci import perf_gate
    from models.demos.common.prefill.runners.ci.summarize_ci_run import _perf_metrics, _setup_from_logs

    # Each runner rank's start-up line, verbatim as prefill_runner.py prints it and mpirun tags it in an SC4 job
    # (one rank per stage, so host_rank 0); the last stage is shorter.
    logs = tmp_path / "ranklogs"
    logs.mkdir()
    (logs / "stdout").write_text(
        "".join(
            f"[1,{r}]<stdout>: [pp rank {r}/8] stage={r}/8 host_rank=0 mesh=(4, 4) "
            f"layers=[{12 * r}, {min(12 * r + 12, 93)}) is_first={r == 0} is_last={r == 7} "
            "chunk_size=2560 forward_chunks=4 max_seq_len=1064960 num_users=87 sp=4 tp=4 sp_axis=0 traced=1\n"
            for r in range(8)
        )
    )
    setup = _setup_from_logs(logs)
    assert setup == (
        "8 stages x [4,4] (SP4 on mesh axis 0, TP4), 93 layers as 12+12+12+12+12+12+12+9, 87 slots, "
        "2560-token chunks, 4 per forward (packed), traced"
    )
    lines, rec = _perf_metrics(_packed_spans(40, 4, 0.2, tail_s=0.2), 2560, 8, {39}, chunks_per_forward=4, setup=setup)
    assert lines[1] == f"run: {setup}"
    assert rec["setup"] == setup

    summaries = tmp_path / "summaries"
    monkeypatch.setenv("PREFILL_SUMMARIES", str(summaries))
    monkeypatch.delenv("CI_FAILURE_RECORDS", raising=False)
    perf_json = tmp_path / "kimi_k3_1_packed_sc4.json"
    perf_json.write_text(json.dumps(rec))
    label = next(iter(rec["throughput_tok_s"]))
    table = tmp_path / "baselines.json"
    table.write_text(
        json.dumps(
            {
                "margin": {"throughput_tok_s": 0.05},
                "baselines": {
                    "kimi_k3_1": {
                        "sc4_packed": {"probe": label, "8kw": {"throughput_tok_s": rec["throughput_tok_s"][label]}}
                    }
                },
            }
        )
    )
    args = [str(perf_json), "--table", str(table), "--model", "kimi_k3_1", "--config", "sc4_packed", "--power", "8kw"]
    monkeypatch.setattr(sys, "argv", ["perf_gate.py", *args])
    assert perf_gate.main() == 0
    gate = (summaries / "perf" / "kimi_k3_1_packed_sc4_gate.md").read_text().splitlines()
    assert gate[2] == f"run: {setup}; baseline kimi_k3_1/sc4_packed on the 8kw power class"


def test_producer_log_preserves_order_and_matches_one_measured_request(tmp_path):
    from models.demos.common.prefill.runners.ci.summarize_ci_run import _spans_from_logs, parse_producer_log

    path = tmp_path / "stderr"
    warmup = "[producer] CHUNK_RETIRE slot=2 start=0 end=32 first=1 retire=2 warmup=1\n"
    first = "[producer] CHUNK_RETIRE slot=2 start=0 end=32 first=3 retire=4 warmup=0 acks=2 layers=3-5@0,1-2@250\n"
    last = "[producer] CHUNK_RETIRE slot=2 start=32 end=64 first=5 retire=6 warmup=0\n"
    push = "[producer] first_push=2.5\n"
    path.write_text(warmup + first + last + push)
    log = parse_producer_log(path)
    assert log.records[0].warmup
    assert log.records[1] == (2, 0, 32, 3, 4, False, 2, [(3, 5, 3), (1, 2, 3.25)])
    assert log.first_push == 2.5
    assert log.ttfs_ms == 1500

    for text in (
        first + last,  # Older producer.
        first + push + push,
        warmup + first + push.replace("2.5", "1.9"),
        first + push.replace("2.5", "3.1"),
        first + last.replace("slot=2", "slot=3") + push,
        last + push,  # Truncated request.
        first + first + push,
    ):
        path.write_text(text)
        assert parse_producer_log(path).ttfs_ms is None

    # Common summaries still sort on the producer clock and take the requested suffix.
    path.write_text(warmup + last + first)
    (tmp_path / "other").write_text(push)
    assert parse_producer_log(path).ttfs_ms is None
    assert _spans_from_logs(tmp_path, 1) == [(5, 6, 0, [])]


# Without a baseline the gate only reports, so it must check that the whole request retired: a run cut short reports a
# shallow rate that would otherwise pass. Runs the summarizer and the gate as CI does (--real-chunks 40).
@pytest.mark.parametrize("retired, rc", [(40, 0), (12, 1)])
def test_unbaselined_gate_fails_a_run_cut_short(tmp_path, monkeypatch, retired, rc):
    import json
    import sys

    from models.demos.common.prefill.runners.ci import perf_gate, summarize_ci_run

    monkeypatch.delenv("CI_FAILURE_RECORDS", raising=False)
    summaries = tmp_path / "summaries"
    monkeypatch.setenv("PREFILL_SUMMARIES", str(summaries))
    logs = tmp_path / "ranklogs"
    logs.mkdir()
    (logs / "stderr").write_text(
        "".join(
            f"[producer] CHUNK_RETIRE slot=0 start={c * 2560} end={(c + 1) * 2560} first={begin:.3f} "
            f"retire={end:.3f} warmup=0 acks=24\n"
            for c, (begin, end, _) in enumerate(_packed_spans(retired, 4, 0.2, tail_s=0.2))
        )
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["summarize_ci_run.py", "--ranklogs", str(logs), "--real-chunks", "40", "--chunk-size", "2560"]
        + ["--pipeline-ranks", "8", "--chunks-per-forward", "4", "--summary-name", "run_sc4"],
    )
    summarize_ci_run.main()
    table = tmp_path / "baselines.json"
    table.write_text(json.dumps({"margin": {}, "baselines": {}}))
    perf_json = summaries / "perf_json" / "run_sc4.json"
    args = [str(perf_json), "--table", str(table), *"--model run --config sc4 --power 8kw --require 1".split()]
    monkeypatch.setattr(sys, "argv", ["perf_gate.py", *args])
    assert perf_gate.main() == rc


def _packed_spans(num_chunks, chunks_per_forward, forward_s, tail_s):
    # Every chunk of a packed forward retires at the forward's end. A short final forward is padded to a
    # full one, so it costs tail_s (near forward_s), not its share of forward_s.
    spans, t = [], 0.0
    for start in range(0, num_chunks, chunks_per_forward):
        size = min(chunks_per_forward, num_chunks - start)
        begin, t = t, t + (forward_s if size == chunks_per_forward else tail_s)
        spans += [(begin, t, 24)] * size
    return spans


# A packed forward's chunks retire together. The throughput window must span whole forwards: an edge
# inside a forward credits chunks that retired at the window's start against a later forward's time.
@pytest.mark.parametrize("cpf", [2, 4, 8])
def test_packed_throughput_windows_span_full_forwards(cpf):
    from models.demos.common.prefill.runners.ci.summarize_ci_run import _perf_metrics

    chunk, forward_s = 2560, 0.2
    rate = cpf * chunk / forward_s
    # 410 % 4 == 2 and 410 % 8 == 2: a short final forward, here costing its share of a full one.
    spans = _packed_spans(410, cpf, forward_s, tail_s=forward_s * (410 % cpf or cpf) / cpf)
    probes = {0, 19, 39, 100, 204, 409}

    _, rec = _perf_metrics(spans, chunk, 2, probes, chunks_per_forward=cpf)
    assert rec["chunks_per_forward"] == cpf
    assert list(rec["throughput_tok_s"]) == ["@2k", "@50k", "@100k", "@252k", "@512k", "@1M"]
    for label, tput in rec["throughput_tok_s"].items():
        assert abs(tput - rate) / rate < 1e-9, (label, tput)


def test_packed_throughput_without_forward_grouping_overcounts_the_tail():
    from models.demos.common.prefill.runners.ci.summarize_ci_run import _perf_metrics

    # The pre-fix window at chunk 409 (405..409) credits 4 chunks to the 2-chunk final forward's time.
    spans = _packed_spans(410, 4, 0.2, tail_s=0.2)
    _, rec = _perf_metrics(spans, 2560, 2, {409})
    assert abs(rec["throughput_tok_s"]["@1M"] / (4 * 2560 / 0.2) - 1.0) < 1e-9
    _, rec = _perf_metrics(_packed_spans(410, 4, 0.2, tail_s=0.1), 2560, 2, {409})
    assert abs(rec["throughput_tok_s"]["@1M"] / (4 * 2560 / 0.2) - 2.0) < 1e-9


def test_packed_tail_probe_includes_the_short_final_forward():
    from models.demos.common.prefill.runners.ci.summarize_ci_run import _perf_metrics

    # Seven full forwards and a padded two-chunk tail cost eight full intervals.
    spans = _packed_spans(410, 4, 0.2, tail_s=0.2)
    _, rec = _perf_metrics(spans, 2560, 2, {409}, chunks_per_forward=4)
    assert rec["throughput_tok_s"]["@1M"] == pytest.approx(30 * 2560 / 1.6)


@pytest.mark.parametrize("cpf", [2, 4, 8])
def test_packed_tps_forward_windows(cpf):
    from models.demos.common.prefill.runners.ci.summarize_ci_run import _perf_metrics

    # Uneven retires make the exact endpoints observable, including near either edge.
    spans = [(i, i**2 + 1, 24) for i in range(21) for _ in range(cpf)]
    probes = {0, 10 * cpf + 1, 21 * cpf - 1}
    _, rec = _perf_metrics(spans, 2560, 2, probes, chunks_per_forward=cpf)
    windows = [(0, 8), (6, 14), (12, 20)]
    expected = [(hi - lo) * cpf * 2560 / (hi**2 - lo**2) for lo, hi in windows]
    assert list(rec["throughput_tok_s"].values()) == pytest.approx(expected)


@pytest.mark.parametrize("cpf, chunk_size, probe", [(4, 2560, 19), (8, 2560, 19), (2, 5120, 9)])
def test_packed_first_probe_excludes_the_last_two_intervals_of_50k(cpf, chunk_size, probe):
    from models.demos.common.prefill.runners.ci.summarize_ci_run import _perf_metrics

    # The last two intervals take twice as long. Only the 50k probe should include them.
    spans = [(i, i + 1 + max(0, i - 6), 24) for i in range(12) for _ in range(cpf)]
    _, rec = _perf_metrics(spans, chunk_size, 2, {0, probe}, chunks_per_forward=cpf)
    tokens = cpf * chunk_size
    assert list(rec["throughput_tok_s"].values()) == [tokens, 8 * tokens / 10]


def test_packed_tps_separates_pipeline_drain():
    from models.demos.common.prefill.runners.ci.summarize_ci_run import _perf_metrics

    # The final forward starts at 10. Its first ack precedes the last two retires.
    spans = [(i, i + 2 if i < 10 else 14, 24) for i in range(11) for _ in range(4)]
    _, rec = _perf_metrics(spans, 2560, 2, {43}, chunks_per_forward=4)
    assert rec["pre_drain_throughput_tok_s"] == 4 * 2560
    assert list(rec["throughput_tok_s"].values()) == [32 * 2560 / 10]


def test_short_packed_request_uses_available_intervals():
    from models.demos.common.prefill.runners.ci.summarize_ci_run import _perf_metrics

    spans = _packed_spans(6, 4, 0.2, tail_s=0.1)
    _, rec = _perf_metrics(spans, 2560, 2, {0, 5}, chunks_per_forward=4)
    assert list(rec["throughput_tok_s"].values()) == pytest.approx([51200, 51200])
    assert "pre_drain_throughput_tok_s" not in rec


def test_packed_request_of_one_forward_reports_no_rate():
    from models.demos.common.prefill.runners.ci.summarize_ci_run import _perf_metrics

    for n in (3, 4):  # one short forward, one full forward
        _, rec = _perf_metrics(_packed_spans(n, 4, 0.2, tail_s=0.2), 2560, 1, {0, n - 1}, chunks_per_forward=4)
        assert rec["throughput_tok_s"] == {}, n


def test_one_chunk_per_forward_window_is_unchanged():
    from models.demos.common.prefill.runners.ci.summarize_ci_run import _perf_metrics

    # Pipelined single-chunk forwards retiring unevenly: the window stays d +/- 4 chunks, capped at the ends.
    ends = [0.1 + 0.05 * i + 0.01 * (i % 3) for i in range(410)]
    spans = [(end - 0.1, end, 24) for end in ends]
    probes = [0, 19, 204, 409]
    _, rec = _perf_metrics(spans, 2560, 2, set(probes), chunks_per_forward=1)
    expected = []
    for d in probes:
        lo, hi = max(0, d - 4), min(409, d + 4)
        expected.append((hi - lo) * 2560 / (ends[hi] - ends[lo]))
    assert list(rec["throughput_tok_s"].values()) == expected


def _pipeline_logs(
    path,
    layer_ms,
    num_chunks=40,
    chunks_per_forward=1,
    batched_acks=False,
    split=(),
    handoff_ms=0.0,
    bounded=False,
    ack_every=1,
    drain_ms=0.0,
    tail_ms=(),
):
    """Runner and producer log lines of a pipeline whose stage k takes layer_ms[k][i] ms for its layer i.

    All forwards are queued at the start. A forward reaches stage k handoff_ms after stage k-1 finishes it; when
    bounded, stage k also waits for stage k+1 to take its previous forward. A stage acks every ack_every layers, or
    with batched_acks all at once, drain_ms apart. A forward in `split` acks the layers either side of
    the stage 0/1 boundary in one message. tail_ms: the last stage's auxiliary tail (an MTP level), one ack per entry
    past the last trunk layer, each that many ms after the previous."""
    sizes = [len(costs) for costs in layer_ms]
    bounds = [sum(sizes[:k]) for k in range(len(sizes) + 1)]
    lines = [
        f"[1,{k}]<stdout>: [pp rank {k}/{len(sizes)}] mesh=(4, 4) layers=[{bounds[k]}, {bounds[k + 1]}) "
        f"chunk_size=2560 forward_chunks={chunks_per_forward} max_seq_len=1064960 num_users=88\n"
        for k in range(len(sizes))
    ]
    done = [0.0] * len(sizes)
    started = [0.0] * len(sizes)
    for f in range(0, num_chunks, chunks_per_forward):
        arrived, acks = 1.0, []
        prev_started = list(started)
        for k, costs in enumerate(layer_ms):
            start = max(arrived, done[k], prev_started[k + 1] if bounded and k + 1 < len(sizes) else 0.0)
            started[k] = start
            t = start
            for i, ms in enumerate(costs):
                t += ms / 1000.0
                if not batched_acks and ((i + 1) % ack_every == 0 or i + 1 == len(costs)):
                    acks.append((bounds[k] + i + 1 - ((i % ack_every) + 1), bounds[k] + i + 1, t))
            if batched_acks:
                acks += [(bounds[k] + i, bounds[k] + i + 1, t + i * drain_ms / 1000.0) for i in range(len(costs))]
            if k == len(layer_ms) - 1:
                for j, ms in enumerate(tail_ms):
                    t += ms / 1000.0
                    acks.append((bounds[-1] + j, bounds[-1] + j + 1, t))
            done[k] = t
            arrived = t + handoff_ms / 1000.0
        if f in split:
            b = bounds[1]
            acks = [a for a in acks if a[0] not in (b - 1, b)] + [(b - 1, b + 1, next(t for a, _, t in acks if a == b))]
            acks.sort(key=lambda a: a[2])
        first = acks[0][2]
        layer_field = ",".join(f"{a}-{z}@{(t - first) * 1000.0:.1f}" for a, z, t in acks)
        for c in range(f, min(f + chunks_per_forward, num_chunks)):
            lines.append(
                f"[1,0]<stderr>: [producer] CHUNK_RETIRE slot=0 start={c * 2560} end={(c + 1) * 2560} "
                f"first={first:.6f} retire={done[-1]:.6f} warmup=0 acks={len(acks)} layers={layer_field}\n"
            )
    path.mkdir()
    (path / "log").write_text("".join(lines))
    return path


def _runs(stages):
    """Each stage's ack-id runs."""
    return [stage.runs for stage in stages]


def _uniform(work_ms, layers):
    return [[ms / n] * n for ms, n in zip(work_ms, layers)]


def _measure(logs, num_chunks=40, chunks_per_forward=1):
    from models.demos.common.prefill.runners.ci.summarize_ci_run import _perf_metrics, _spans_from_logs, _stage_ranges

    _, rec = _perf_metrics(
        _spans_from_logs(logs, num_chunks),
        2560,
        len(_stage_ranges(logs)),
        {num_chunks - 1},
        chunks_per_forward,
        stages=_stage_ranges(logs),
    )
    return rec


# The queue forms in front of the slowest stage; latency counts it only when that stage is past the first.
@pytest.mark.parametrize("slowest", [0, 1, 2])
def test_chunk_time_excludes_the_queue_wherever_it_forms(tmp_path, slowest):
    work = [100.0, 100.0, 100.0]
    work[slowest] = 110.0
    rec = _measure(_pipeline_logs(tmp_path / "logs", _uniform(work, [12, 12, 9])))
    assert rec["chunk_time_ms"]["@100k"] == pytest.approx(310.0, abs=0.5)
    assert rec["stage_ms"]["@100k"] == pytest.approx(work, abs=0.5)
    if slowest:
        assert rec["latency_ms"]["@100k"] > 400.0 and rec["queued_ms"]["@100k"] > 100.0
    else:
        assert rec["latency_ms"]["@100k"] < 310.0


def test_stages_that_ack_together_have_no_chunk_time(tmp_path, monkeypatch):
    import json

    from models.demos.common.prefill.runners.ci.summarize_ci_run import (
        _perf_metrics,
        _publish_json,
        _spans_from_logs,
        _stage_ranges,
    )

    logs = _pipeline_logs(
        tmp_path / "logs", _uniform([120.0, 100.0], [12, 12]), chunks_per_forward=4, batched_acks=True, drain_ms=0.2
    )
    lines, rec = _perf_metrics(_spans_from_logs(logs, 40), 2560, 2, {0, 19, 39}, 4, stages=_stage_ranges(logs))
    assert len(rec["chunk_time_curve_ms"]) == 40 and rec["latency_ms"]["@100k"] > 0
    assert [line for line in lines if "chunk_time" in line] == [
        "chunk_time: n/a (every forward has a stage whose acks do not show when it started: acked as a batch or "
        "in one ack)"
    ]
    # n/a is null in the metrics JSON.
    monkeypatch.setenv("PREFILL_SUMMARIES", str(tmp_path))
    _publish_json(rec, "kimi_k3_1_packed_sc1")
    sidecar = json.loads((tmp_path / "perf_json" / "kimi_k3_1_packed_sc1.json").read_text(), parse_constant=pytest.fail)
    assert sidecar["chunk_time_ms"]["@100k"] is None
    assert set(sidecar["chunk_time_curve_ms"]) == {None}


# A [RING,RING] seam stage runs on two hosts, one rank each, both logging the stage's layers: it is one stage, timed
# once (counting it per rank summed its work twice: GLM-5.3 SC4 [RING,RING] 1M chunk_time read 724 ms, not 492).
@pytest.mark.parametrize("stage_field", [True, False])
def test_a_stage_on_two_ranks_counts_once(tmp_path, stage_field):
    from models.demos.common.prefill.runners.ci.summarize_ci_run import _setup_from_logs, _stage_ranges

    logs = _pipeline_logs(tmp_path / "logs", _uniform([100.0, 120.0, 90.0], [12, 12, 9]))
    log = logs / "log"
    ranks = [(0, 0, 12), (1, 12, 24), (1, 12, 24), (2, 24, 33)]  # (stage, lo, hi): stage 1 on ranks 1 and 2
    head = []
    for r, (stage, lo, hi) in enumerate(ranks):
        tag = f"stage={stage}/3 host_rank={int(r == 2)} " if stage_field else ""
        head.append(
            f"[1,{r}]<stdout>: [pp rank {r}/4] {tag}mesh=(4, 4) layers=[{lo}, {hi}) is_first={r == 0} "
            f"is_last={r == 3} chunk_size=2560 forward_chunks=1 max_seq_len=1064960 num_users=55 sp=4 tp=4 "
            "sp_axis=0 traced=1\n"
        )
    log.write_text("".join(head) + "".join(l for l in log.read_text().splitlines(True) if "[pp rank" not in l))
    assert _runs(_stage_ranges(logs)) == [((0, 12),), ((12, 24),), ((24, 33),)]
    rec = _measure(logs)
    assert rec["chunk_time_ms"]["@100k"] == pytest.approx(310.0, abs=0.5)
    assert rec["stage_ms"]["@100k"] == pytest.approx([100.0, 120.0, 90.0], abs=0.5)
    assert "33 layers as 12+12+9" in _setup_from_logs(logs)
    assert _setup_from_logs(logs).startswith("3 stages on 4 ranks x [4,4]")


# Packed stage times are per chunk; a short final forward is divided by its own chunk count.
def test_packed_stage_times_are_per_chunk(tmp_path):
    from models.demos.common.prefill.runners.ci.summarize_ci_run import _spans_from_logs, _stage_ranges, _stage_times

    logs = _pipeline_logs(tmp_path / "logs", _uniform([120.0, 100.0], [12, 12]), num_chunks=38, chunks_per_forward=4)
    rec = _measure(logs, 38, 4)
    assert rec["stage_ms"]["@95k"] == pytest.approx([30.0, 25.0], abs=0.2)
    assert rec["chunk_time_ms"]["@95k"] == pytest.approx(55.0, abs=0.2)
    per_forward, split = _stage_times(_spans_from_logs(logs, 38), _stage_ranges(logs), 4)
    assert split
    assert per_forward[37][0] == pytest.approx([60.0, 50.0], abs=0.2)  # chunks 36 and 37


def test_a_forward_that_cannot_be_split_by_stage_does_not_lose_the_probe(tmp_path):
    rec = _measure(_pipeline_logs(tmp_path / "logs", _uniform([100.0, 110.0], [12, 12]), split={38}))
    assert rec["chunk_time_ms"]["@100k"] == pytest.approx(210.0, abs=0.5)
    # A window mostly unsplit is n/a.
    rec = _measure(_pipeline_logs(tmp_path / "most", _uniform([100.0, 110.0], [12, 12]), split=set(range(33, 40))))
    assert rec["chunk_time_ms"]["@100k"] != rec["chunk_time_ms"]["@100k"]


# Back-pressure (a one-forward buffer between stages) and hand-offs fall outside a stage's own first and last ack.
def test_chunk_time_excludes_back_pressure_and_hand_offs(tmp_path):
    work = [100.0, 60.0, 150.0]
    rec = _measure(_pipeline_logs(tmp_path / "logs", _uniform(work, [12, 12, 9]), bounded=True, handoff_ms=5.0))
    assert rec["chunk_time_ms"]["@100k"] == pytest.approx(310.0, abs=0.5)
    assert rec["stage_ms"]["@100k"] == pytest.approx(work, abs=0.5)
    assert rec["latency_ms"]["@100k"] > 400.0
    assert rec["throughput_tok_s"]["@100k"] == pytest.approx(2560 / 0.150, rel=1e-3)


def test_a_stage_acking_every_two_layers_is_timed(tmp_path):
    rec = _measure(_pipeline_logs(tmp_path / "logs", _uniform([120.0, 100.0], [12, 12]), ack_every=2))
    assert rec["stage_ms"]["@100k"] == pytest.approx([120.0, 100.0], abs=0.5)


# Scaling counts the first ack's layers at the stage average, so a stage starting on a cheap layer reads high.
def test_scaling_counts_the_first_layer_at_the_stage_average(tmp_path):
    rec = _measure(_pipeline_logs(tmp_path / "logs", [[10.0, 30.0, 30.0, 30.0], [25.0] * 4]))
    assert rec["stage_ms"]["@100k"] == pytest.approx([120.0, 100.0], abs=0.5)  # stage 0 does 100 ms of work


def test_scaling_report_shows_an_unmeasured_probe_as_missing_and_drops_an_unmeasured_metric():
    from models.demos.common.prefill.runners.ci.scaling_summary import _ref_rows, _rows

    rows = _ref_rows({"chunk_time_ms": {"@100k": None, "@1M": 796.4}, "throughput_tok_s": {"@1M": 22788.0}})
    assert ["chunk_time @100k", "-"] in rows
    assert ["chunk_time @1M", "796 ms"] in rows
    rows = _ref_rows({"chunk_time_ms": {"@100k": None, "@1M": None}, "throughput_tok_s": {"@1M": 22788.0}})
    assert [row[0] for row in rows] == ["throughput @1M"]
    unmeasured = {"chunk_time_ms": {"@1M": None}, "throughput_tok_s": {"@1M": 22788.0}}
    assert [row[0] for row in _rows(unmeasured, unmeasured)] == ["throughput @1M"]


# A looped rank from before the runner logged its ack ids (no acks=): its pass-2 stage logs the loop's layers but acks
# under ids past the model's layers, so the stages cannot be split by layer range: chunk_time is n/a, not the pass-1
# stage's acks counted twice. Its latency (first to last layer ack) needs no split and is still reported.
def test_a_looped_rank_without_ack_ids_has_no_stage_split(tmp_path):
    from models.demos.common.prefill.runners.ci.summarize_ci_run import _perf_metrics, _spans_from_logs, _stage_ranges

    logs = _pipeline_logs(tmp_path / "logs", _uniform([100.0, 100.0], [4, 4]))
    assert _runs(_stage_ranges(logs)) == [((0, 4),), ((4, 8),)]
    log = logs / "log"
    log.write_text(
        log.read_text().replace("mesh=(4, 4) layers=[4, 8)", "mesh=(4, 4) passes=[4, 8) loop_passes=(2,) layers=[0, 4)")
    )
    assert _stage_ranges(logs) == []
    rec = _measure(logs)
    assert rec["chunk_time_ms"]["@100k"] != rec["chunk_time_ms"]["@100k"]
    # Two 100 ms stages back to back, every forward queued at the start: each forward's first ack comes 100 ms after
    # the previous one's, its last 200 ms after its first ack minus one layer (stage 0's first layer, 25 ms).
    assert rec["latency_ms"]["@100k"] == pytest.approx(175.0, abs=0.5)
    assert len(rec["latency_curve_ms"]) == 40 and all(
        v == pytest.approx(175.0, abs=0.5) for v in rec["latency_curve_ms"]
    )
    lines, _ = _perf_metrics(_spans_from_logs(logs, 40), 2560, 2, {39}, stages=_stage_ranges(logs))
    assert "ack ids" in next(line for line in lines if line.startswith("chunk_time"))
    assert any(line.startswith("  latency") and "175." in line for line in lines)


def _looped_logs(path, work_ms, ranks, ack_ids, tail_ms=()):
    """Use the runner's layer fields for current logs and explicit strings for legacy logs."""
    layers = [count for count, _ in ranks]
    logs = _pipeline_logs(path, _uniform(work_ms, layers), tail_ms=tail_ms)
    log = logs / "log"
    n = len(ranks)
    head = [
        f"[1,{r}]<stdout>: [pp rank {r}/{n}] stage={r}/{n} host_rank=0 mesh=(8, 4) "
        f"{fields} is_first={r == 0} is_last={r == n - 1} "
        "chunk_size=2560 forward_chunks=1 max_seq_len=1064960 num_users=32 sp=8 tp=4 sp_axis=0 traced=1\n"
        for r, (_, fields) in enumerate(ranks)
    ]
    body = [
        re.sub(r"(\d+)-(\d+)@", lambda m: f"{ack_ids(int(m[1]))}-{ack_ids(int(m[2]) - 1) + 1}@", line)
        for line in log.read_text().splitlines(True)
        if "[pp rank" not in line
    ]
    log.write_text("".join(head + body))
    return logs


# Legacy GLM-5.4 SC4 logs used disjoint ack ids. Of six layers, layers 2-3 run twice. Pass 2 used ids 8-9
# (layer + 6) and MTP used 6. The summary uses acks= to distinguish the loop stages and assigns unclaimed ids
# to the tail.
@pytest.mark.parametrize("legacy", [False, True], ids=["pass-positions", "legacy"])
def test_a_looped_model_is_timed_per_stage_by_its_ack_ids(tmp_path, legacy):
    from models.demos.common.prefill.runners.ci.summarize_ci_run import _perf_metrics, _spans_from_logs, _stage_ranges

    if legacy:
        ranks = [
            (2, "passes=[0, 2) loop_passes=() layers=[0, 2) acks=[0, 2)"),
            (2, "passes=[2, 4) loop_passes=(1,) layers=[2, 4) acks=[2, 4)"),
            (2, "passes=[4, 6) loop_passes=(2,) layers=[2, 4) acks=[8, 10)"),
            (2, "passes=[6, 8) loop_passes=() layers=[4, 6) acks=[4, 6)"),
        ]
    else:
        from models.demos.common.prefill.runners.pass_schedule import PassSchedule
        from models.demos.common.prefill.runners.prefill_runner import _rank_layer_fields

        schedule = PassSchedule(((0, 0), (1, 0), (2, 1), (3, 1), (2, 2), (3, 2), (4, 0), (5, 0)), num_layers=6)
        ranks = [(2, _rank_layer_fields(start, 2, schedule.rank_slice(start, 2))) for start in (0, 2, 4, 6)]
    position_ack = [0, 1, 2, 3, 8, 9, 4, 5, 6] if legacy else range(9)  # positions 0-7, then the MTP tail
    logs = _looped_logs(tmp_path / "logs", [100.0, 120.0, 110.0, 90.0], ranks, position_ack.__getitem__, (5.0,))
    stages = _stage_ranges(logs)
    expected = [(0, 2), (2, 4), (8, 10), (4, 6)] if legacy else [(0, 2), (2, 4), (4, 6), (6, 8)]
    assert _runs(stages) == [(span,) for span in expected]
    assert [stage.label for stage in stages] == ["[0, 2)", "[2, 4) loop 1", "[2, 4) loop 2", "[4, 6)"]
    rec = _measure(logs)
    assert rec["stage_ms"]["@100k"] == pytest.approx([100.0, 120.0, 110.0, 95.0], abs=0.5)
    assert rec["chunk_time_ms"]["@100k"] == pytest.approx(425.0, abs=0.5)
    lines, _ = _perf_metrics(_spans_from_logs(logs, 40), 2560, 4, {39}, stages=stages)
    assert any(line.startswith("  chunk_time") and "stages 100 120 110 95 (slowest 1)" in line for line in lines)
    assert any("[2, 4) loop 2" in line and line.split()[0] == "2" for line in lines)
    assert any(f"auxiliary tail, the acks past layer {position_ack[8]}" in line for line in lines)


# Legacy GLM-5.4 SC1 in small: one rank runs every pass and its ack ids have a gap (pass 2 jumps past the layers and the
# coda comes back): one stage, timed from its first run's first ack to its last run's last.
def test_one_looped_rank_over_every_pass_is_one_stage(tmp_path):
    ranks = [(8, "passes=[0, 8) loop_passes=(1, 2) layers=[0, 6) acks=[0, 4)+[8, 10)+[4, 6)")]
    logs = _looped_logs(tmp_path / "logs", [400.0], ranks, [0, 1, 2, 3, 8, 9, 4, 5].__getitem__)
    from models.demos.common.prefill.runners.ci.summarize_ci_run import _stage_ranges

    assert _runs(_stage_ranges(logs)) == [((0, 4), (8, 10), (4, 6))]
    rec = _measure(logs)
    assert rec["stage_ms"]["@100k"] == pytest.approx([400.0], abs=0.5)
    assert rec["chunk_time_ms"]["@100k"] == pytest.approx(400.0, abs=0.5)


# The last stage's time covers its auxiliary tail (an MTP level acks once per decode level, past the last trunk
# layer): trunk's last ack -> tail's last ack, once, however many tail acks.
@pytest.mark.parametrize("tail_ms", [(), (6.0,), (2.0, 2.0, 2.0)])
def test_the_last_stage_includes_its_auxiliary_tail_once(tmp_path, tail_ms):
    rec = _measure(_pipeline_logs(tmp_path / "logs", _uniform([100.0, 90.0], [12, 9]), tail_ms=tail_ms))
    assert rec["stage_ms"]["@100k"] == pytest.approx([100.0, 90.0 + sum(tail_ms)], abs=0.5)
    assert rec["chunk_time_ms"]["@100k"] == pytest.approx(190.0 + sum(tail_ms), abs=0.5)


# Packed: the tail is divided by the forward's chunks like the trunk, a short final forward by its own count.
def test_a_packed_forward_divides_its_tail_by_its_chunks(tmp_path):
    from models.demos.common.prefill.runners.ci.summarize_ci_run import _spans_from_logs, _stage_ranges, _stage_times

    logs = _pipeline_logs(
        tmp_path / "logs", _uniform([120.0, 100.0], [12, 12]), num_chunks=38, chunks_per_forward=4, tail_ms=(4.0, 4.0)
    )
    rec = _measure(logs, 38, 4)
    assert rec["stage_ms"]["@95k"] == pytest.approx([30.0, 27.0], abs=0.2)
    per_forward, _split = _stage_times(_spans_from_logs(logs, 38), _stage_ranges(logs), 4)
    assert per_forward[37][0] == pytest.approx([60.0, 54.0], abs=0.2)  # chunks 36 and 37


# A last stage whose trunk acks as a batch stays unmeasured: the tail does not make it measurable.
def test_a_tail_does_not_time_a_batch_acked_stage(tmp_path):
    logs = _pipeline_logs(tmp_path / "logs", _uniform([120.0, 100.0], [12, 12]), batched_acks=True, tail_ms=(5.0,))
    rec = _measure(logs)
    assert math.isnan(rec["stage_ms"]["@100k"][-1])


def _rank_lines(ranks, tags):
    """Runner start-up lines for ranks [(stage, lo, hi)]; tags[r]: that rank's 'stage=s/n host_rank=h ' or ''."""
    return "".join(
        f"[1,{r}]<stdout>: [pp rank {r}/{len(ranks)}] {tags[r]}mesh=(4, 4) layers=[{lo}, {hi}) is_first={r == 0} "
        f"is_last={r == len(ranks) - 1} chunk_size=2560 forward_chunks=1 max_seq_len=1064960 num_users=55 sp=4 "
        "tp=4 sp_axis=0 traced=1\n"
        for r, (_stage, lo, hi) in enumerate(ranks)
    )


# A stage split is trusted only when it is consistent: every rank line names its stage or none does, and every
# declared stage has a rank.
@pytest.mark.parametrize(
    "tags, ok",
    [
        (
            ["stage=0/3 host_rank=0 ", "stage=1/3 host_rank=0 ", "stage=1/3 host_rank=1 ", "stage=2/3 host_rank=0 "],
            True,
        ),
        (["stage=0/3 host_rank=0 ", "", "stage=1/3 host_rank=1 ", "stage=2/3 host_rank=0 "], False),  # mixed
        (
            ["stage=0/4 host_rank=0 ", "stage=1/4 host_rank=0 ", "stage=1/4 host_rank=1 ", "stage=2/4 host_rank=0 "],
            False,
        ),
        (
            ["stage=0/3 host_rank=0 ", "stage=1/3 host_rank=0 ", "stage=1/4 host_rank=1 ", "stage=2/3 host_rank=0 "],
            False,
        ),
    ],
)
def test_an_inconsistent_stage_split_is_not_trusted(tmp_path, tags, ok):
    from models.demos.common.prefill.runners.ci.summarize_ci_run import _stage_ranges

    (tmp_path / "logs").mkdir()
    ranks = [(0, 0, 12), (1, 12, 24), (1, 12, 24), (2, 24, 33)]
    (tmp_path / "logs" / "log").write_text(_rank_lines(ranks, tags))
    assert _runs(_stage_ranges(tmp_path / "logs")) == ([((0, 12),), ((12, 24),), ((24, 33),)] if ok else [])


@pytest.mark.parametrize(
    "size, windows, labels, indices",
    [
        (5120, (204,), "@5k @50k @100k @255k @510k @1020k", [0, 9, 19, 50, 101, 203]),
        (2560, (408, 408), "@2k @50k @100k @252k @510k @1020k", [0, 19, 39, 100, 203, 407]),
        (4096, (96, 256), "@4k @52k @100k @192k @252k @384k @512k @1M", [0, 12, 24, 47, 62, 95, 127, 255]),
        (256, (2,), "@256 @512", [0, 1]),  # Both labels round to @0k. Use exact tokens.
    ],
)
def test_throughput_indices(size, windows, labels, indices):
    from models.demos.common.prefill.runners.ci.summarize_ci_run import _perf_metrics, ci_probe_chunks

    probes = ci_probe_chunks(size, *windows)
    assert probes == indices
    spans = [(i, i, 1, []) for i in range(max(windows))]
    _, rec = _perf_metrics(spans, size, 1, probe_chunks=probes)
    assert rec["chunk_index"] == dict(zip(labels.split(), indices, strict=True))
    assert rec["throughput_tok_s"] == {label: size for label in labels.split()}
    assert not rec["ttft_s"] and not rec["chunk_time_ms"]


@pytest.mark.parametrize("args", [(0, 204), (-1, 204), (5120,), (5120, 0), (5120, 204, -1)])
def test_invalid_probe_windows(args, expect_error):
    from models.demos.common.prefill.runners.ci.summarize_ci_run import ci_probe_chunks

    with expect_error(ValueError, "positive"):
        ci_probe_chunks(*args)
