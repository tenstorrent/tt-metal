# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# Exercise the same parser against streamed and complete tt-run output.
import json

from models.demos.nemochonk_flash_422b_a24b_preview.scripts.evidence import pipeline_results, summarize


def records(i, n=2560):
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.model_config import FlashConfig

    for s in range(3):
        yield f"[1,0]<stdout>:Flash layer={i} stream={s} rows={n} PCC=0.999 NRMSE=0.032"
    if n == 2560:
        fields = ("value", "key", "index_key") if i in FlashConfig.DSA_LAYERS else ("gdp_state", "conv_state")
        for k in fields:
            yield f"Flash layer={i} state={k} rows={n} PCC=0.998 NRMSE=0.061"
    yield f"Flash DRAM layer_{i} banks=8 allocated=88 free=12 contiguous=10"


def test_pending_and_partial_runs(tmp_path):
    (tmp_path / "host.xml").write_text("<testsuites>")
    report = summarize(tmp_path)
    assert report["suites"][0]["status"] == "Incomplete"
    assert all(row["status"] for row in report["suites"])
    lines = (
        list(records(0))
        + list(records(26))[:2]
        + ["Flash parity failure 26 private_payload", "Flash chain layer=0 PCC=nan NRMSE=inf"]
    )
    result = pipeline_results(lines)
    assert result["status"] == "Running"
    assert result["isolated_passes"] == [1, 0]
    assert result["layers"][1]["isolated"] == "Failed"
    assert result["layers"][0]["chain"]["status"] == "Failed"
    assert "private_payload" not in json.dumps(result, allow_nan=False)


def test_four_lane_controls_require_every_serial_and_original_state():
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.model_config import FlashConfig

    log = [line for i in range(52) for line in records(i)]
    log += [f"Flash rank={r} lane={j} checkpoint PCC=1 NRMSE=0" for r in range(2) for j in range(4)]
    log += ["Flash F4 controls enabled rank=0", "Flash F4 controls enabled rank=1"]
    done = "[tt-run] job end: outcome=clean exit=0"
    assert pipeline_results([*log, done], forward_chunks=4)["status"] == "Incomplete"
    for i in range(52):
        if i % 26 < 18:
            log.append(f"Flash placement layer={i} matched=25000 picks=25600")
            for lane in range(4):
                log.append(f"Flash routing layer={i} lane={lane} blocks=4 changed_ids=0 changed_weights=0")
        fields = ("value", "index_key", "key") if i in FlashConfig.DSA_LAYERS else ("gdp_state", "conv_state")
        for lane in range(4):
            if lane:
                log.append(f"Flash lane spread layer={i} lane={lane} changed=0 NRMSE=0")
            for source in ("checkpoint", "serial"):
                for field in (*fields, "stream0", "stream1", "stream2"):
                    log.append(f"Flash layer={i} packed={lane} {source}={field} rows=2560 PCC=0.999 NRMSE=0.007")
    report = pipeline_results([*log, done], forward_chunks=4)
    controls = report["packed_layers"]
    assert controls["status"] == report["status"] == "Passed"
    assert controls["checks"] == {"checkpoint": 1088, "serial": 1088}
    assert len(controls["spreads"]) == 156
    assert len(controls["routing"]) == 144
    route = "Flash routing layer=41 lane=3 blocks=4 changed_ids=0 changed_weights=0"
    reduced = [line for line in log if line != route]
    assert pipeline_results([*reduced, done], forward_chunks=4)["status"] == "Incomplete"
    assert pipeline_results([*log, route, done], forward_chunks=4)["status"] == "Failed"
    for term in ["lane=3", "blocks=4", "changed_weights=0", "changed_ids=0"]:
        change = route.replace(term, term[:-1] + ("4" if term == "lane=3" else "2"))
        assert pipeline_results([*reduced, change, done], forward_chunks=4)["status"] == "Failed"
    spread = [line.replace("changed=0 NRMSE=0", "changed=1 NRMSE=1e-6") for line in log]
    assert pipeline_results([*spread, done], forward_chunks=4)["status"] == "Failed"
    last = log.pop()
    assert pipeline_results([*log, done], forward_chunks=4)["status"] == "Incomplete"
    for suffix in ([last, last], [last.replace("0.007", "0.011")], [last.replace("0.999", "nan")]):
        report = pipeline_results([*log, *suffix, done], forward_chunks=4)
        assert report["status"] == report["packed_layers"]["status"] == "Failed"
        json.dumps(report, allow_nan=False)


def test_lanes_and_chains():
    log = [line for i in range(52) for line in records(i)]
    log += [
        "Flash routes layer=5 matched=78 picks=80",
        "Flash chain layer=25 PCC=0.98 NRMSE=0.19",
        "Flash eager mode=AAAB median_ms=125 tokens_per_second=81920 runs=3",
        "Flash rank=0 lane=0 checkpoint PCC=0.98 NRMSE=0.19",
        "Flash rank=1 lane=0 checkpoint PCC=0.99 NRMSE=0.03",
        "[tt-run] job end: outcome=failed exit=1",
    ]
    result = pipeline_results(log)
    assert result["isolated_passes"] == [26, 26]
    assert result["status"] == "Failed"
    assert result["layers"][5]["router"] == {"matched": 78, "picks": 80}
    assert result["timings"]["AAAB"]["runs"] == 3
    assert result["lanes"]["1/0"]["status"] == "Passed"
    log[-3] = "Flash rank=0 lane=0 checkpoint PCC=0.999 NRMSE=0.01"
    log[-1] = "[tt-run] job end: outcome=clean exit=0"
    assert pipeline_results(log)["status"] == "Failed"
    log[-5] = "Flash chain layer=25 PCC=0.999 NRMSE=0.01"
    assert pipeline_results(log, forward_chunks=4)["status"] == "Incomplete"
    assert pipeline_results(log)["status"] == "Passed"


def test_stored_replay_is_scored_independently():
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.model_config import FlashConfig

    log = [line for i in range(52) for line in records(i)]
    log.extend(f"Flash rank={i} lane=0 checkpoint PCC=1 NRMSE=0" for i in range(2))
    for label in ("replay", "packed"):
        for layer in range(52):
            fields = ("key", "index_key", "value") if layer in FlashConfig.DSA_LAYERS else ("conv_state", "gdp_state")
            for field in ("out", *fields):
                log.append(f"Flash {label} start=0 layer={layer} field={field} PCC=0.999 NRMSE=0.02")
        log.append(f"Flash {label} picks start=0 layer=41 matched=25599 picks=25600")
        log.append(f"Flash {label} start=0 layer=51 field=logits PCC=1 NRMSE=0")
        log.append(f"Flash {label} last start=0 top1=3 reference=3")
    log.append("[tt-run] job end: outcome=clean exit=0")
    report = pipeline_results(log)
    assert report["status"] == "Passed"
    assert report["packed"]["0"]["41"]["router"]["matched"] == 25599
    assert report["packed_top1"] == report["top1"]
    assert pipeline_results(log[:-2] + log[-1:])["status"] == "Incomplete"
    log[-2] = "Flash packed last start=0 top1=3 reference=7"
    assert pipeline_results(log)["status"] == "Failed"
    log[-2] = "Flash packed last start=0 top1=3 reference=3"
    log[-3] = "Flash replay start=0 layer=51 field=logits PCC=0.98 NRMSE=0.13"
    report = pipeline_results(log)
    assert report["status"] == "Failed"
    assert report["replay"]["0"]["51"]["logits"]["nrmse"] == 0.13


def test_f1_timing_and_replay():
    log = [line for i in range(52) for line in records(i)]
    log.extend(f"Flash rank={i} lane=0 checkpoint PCC=1 NRMSE=0" for i in range(2))
    log.extend(
        [
            "Flash trace mode=A median_ms=300 tokens_per_second=8533.33 runs=3",
            "Flash pipeline rank=1 case=trace-warm-7680-1 forwards=3 tokens=7680 wall_ms=600.02 tokens_per_second=12799.57 stage_median_ms=145.62 first_ms=299.82 completion_ms=[299.82,450.0,600.0]",
            "Flash fixed F1 rank=0 median_ms=148.7 runs=10 equal=True",
            "Flash owners layer=41 active=250 max_active=20 min_load=187 max_load=8172 tiles=962",
            "Flash replay picks start=0 layer=41 matched=25333 picks=25600",
            "Flash replay start=0 layer=41 field=out PCC=0.999 NRMSE=0.01",
            "Flash replay last start=0 top1=1100 reference=1100",
            "Flash trace state start_layer=0 fields=58 length=2560 exact=True",
            "[tt-run] job end: outcome=completed exit=0",
        ]
    )
    report = pipeline_results(log)
    assert report["status"] == "Incomplete"
    assert report["trace_timings"]["A"]["milliseconds"] == 300
    assert report["pipeline"]["trace-warm-7680-1"]["1"]["forwards"] == 3
    assert report["fixed"]["0"]["equal"]
    assert report["owners"]["41"]["max_load"] == 8172
    assert report["replay"]["0"]["41"]["router"]["matched"] == 25333
    assert report["traced_states"]["0"]["fields"] == 58
    log.append("Flash replay start=0 layer=50 field=out PCC=0.97 NRMSE=0.21")
    assert pipeline_results(log)["status"] == "Failed"
    log[-1] = "Flash replay last start=0 top1=4 reference=2"
    assert pipeline_results(log)["status"] == "Failed"


def test_isolated_readback_coverage():
    log = list(records(1, 8)) + list(records(3)) + list(records(4))
    log.extend(
        [
            "Flash placement layer=3 matched=25542 picks=25600",
            "Flash routes layer=3 matched=77 picks=80",
        ]
    )
    result = pipeline_results(log)
    assert result["isolated_passes"] == [2, 0]
    probe, dsa, gdp = result["layers"]
    assert probe["isolated"] == "Probe"
    assert dsa["placement"]["matched"] == 25542
    assert dsa["router"]["matched"] == 77
    assert gdp["state"]["conv_state"]["rows"] == 2560
    missing = [line for line in log if "state=index_key" not in line]
    assert pipeline_results(missing)["layers"][1]["isolated"] == "Incomplete"
    mismatch = [line.replace("state=gdp_state rows=2560", "state=gdp_state rows=8") for line in log]
    assert pipeline_results(mismatch)["layers"][2]["isolated"] == "Incomplete"
    bad = [line.replace("NRMSE=0.061", "NRMSE=0.11") if "state=value" in line else line for line in log]
    assert pipeline_results(bad)["layers"][1]["isolated"] == "Failed"


def _prompt_case(prefix, chunks, *, all_layers=False):
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.model_config import FlashConfig

    start = 0 if all_layers else 2560 * (chunks - 1)
    size = 2560 * chunks
    entries = [f"replay coverage tokens={size} layer_start={start} stride=2560 all=1 windows=1 stored=0"]
    for layer_start in range(start, size, 2560):
        for i in range(52):
            fields = ("key", "value", "index_key") if i in FlashConfig.DSA_LAYERS else ("gdp_state", "conv_state")
            for key in ("out", *fields):
                entries.append(f"replay start={layer_start} layer={i} field={key} PCC=1 NRMSE=0")
    for offset in range(0, size, 2560):
        report = dict(
            rows=2560, top1_matches=2559, eligible=2200, matched=2200, largest_flip=dict(position=offset + 1, gap=0.07)
        )
        entries.append(f"all predictions start={offset} {json.dumps(report)}")
        for key in ("window", "logits"):
            entries.append(f"replay start={offset} layer=51 field={key} PCC=1 NRMSE=0")
        entries.append(f"replay last start={offset} top1=2 reference=2")
        entries.append(f"window start={offset} eligible=10 matched=10")
    entries.append(f"high_margin matched={10*chunks} eligible={10*chunks} required=8")
    for first in (0, 26):
        entries.append(f"trace state start_layer={first} fields=58 length={size} exact=True")
    return [f"[1,1]<stdout>:Flash {prefix}{entry}" for entry in entries]


def test_short_and_held_out_evidence_share_weights_but_keep_separate_coverage():
    base = [line for i in range(52) for line in records(i)]
    base.extend(f"Flash rank={i} lane=0 checkpoint PCC=1 NRMSE=0" for i in range(2))
    base.append("Flash prompt set count=2 trace=1")
    base.extend(_prompt_case("", 1))
    held = _prompt_case("held-out ", 22)

    def read(extra):
        return pipeline_results([*base, *extra, "[tt-run] job end: outcome=clean exit=0"])

    both = read(held)
    assert both["status"] == "Passed"
    assert both["traced_states"]["0"]["length"] == 2560
    assert both["held_out"]["traced_states"]["0"]["length"] == 56320
    assert list(both["predictions"]) == ["0"]
    assert list(both["held_out"]["predictions"]) == [str(i) for i in range(0, 56320, 2560)]
    assert both["held_out"]["high_margin"]["eligible"] == 220
    assert read([])["status"] == "Incomplete"
    for missing in (
        "trace state start_layer=0",
        "all predictions",
        "all predictions start=0 ",
        "field=window",
        "field=out",
        "window start=0",
        "high_margin",
    ):
        assert read([line for line in held if missing not in line])["status"] == "Incomplete", missing
    for before, after, verdict in (
        ('"matched": 2200', '"matched": 2199', "Incomplete"),
        ('"rows": 2560', '"rows": 2559', "Incomplete"),
        ('"position": 53761', '"position": 1', "Incomplete"),
        ('"gap": 0.07', '"gap": NaN', "Incomplete"),
        ("length=56320", "length=2560", "Incomplete"),
        ("exact=True", "exact=False", "Failed"),
        ("field=window PCC=1", "field=window PCC=0.96", "Failed"),
        ("matched=220 eligible=220", "matched=219 eligible=220", "Failed"),
    ):
        assert read([line.replace(before, after) for line in held])["status"] == verdict, before
    bad = [line.replace('"matched": 2200', '"matched": 2199').replace('"gap": 0.07', '"gap": 3.0') for line in held]
    assert read(bad)["status"] == "Failed"


def test_sequential_stages_need_matching_evidence(expect_error):
    import re

    from models.demos.nemochonk_flash_422b_a24b_preview.scripts.evidence import resident_results

    def stages(chunks, title):
        prefix = "" if title == "short" else "held-out "
        logs = [[], ["Flash replay start=0 layer=26 field=out PCC=0 NRMSE=1"]]
        for line in _prompt_case("", chunks):
            text = line.split("Flash ", 1)[1]
            if text.startswith("trace state"):
                continue
            owners = (0, 1) if "coverage" in text else (1,)
            if match := re.search(r"layer=(\d+)", text):
                owners = (int(match[1]) // 26,)
            for rank in owners:
                logs[rank].append("Flash " + "handoff " * rank + prefix + text)
        for rank, log in enumerate(logs):
            for i in range(26 * rank, 26 * rank + 18):
                log.append(
                    "Flash "
                    + "handoff " * rank
                    + prefix
                    + f"replay picks start={2560*(chunks-1)} layer={i} matched=25000 picks=25600"
                )
            log.append(f"Flash handoff rank={rank} prompt={title} chunks={chunks} sha256=" + "a" * 64)
        return logs

    top, bottom = stages(1, "short")
    long_top, long_bottom = stages(22, "held-out")
    assert resident_results(top + long_top, bottom + long_bottom)["replay_status"] == "Passed"
    result = resident_results(top + long_top, bottom + long_bottom, held_out=True)
    assert result["replay_status"] == "Passed" and result["boundary_sha256"] == "a" * 64
    assert not result["traced_states"] and set(result["predictions"]) == {str(i) for i in range(0, 56320, 2560)}
    assert resident_results(top, bottom[:-1])["replay_status"] == "Incomplete"
    assert resident_results(top[:-2] + top[-1:], bottom)["replay_status"] == "Incomplete"
    failed = [s.replace("field=out PCC=1", "field=out PCC=0") for s in bottom]
    assert resident_results(top, failed)["replay_status"] == "Failed"
    with expect_error(ValueError, "Different resident"):
        resident_results(top, bottom[:-1] + [bottom[-1].replace("a" * 64, "b" * 64)])
    with expect_error(ValueError, "Duplicate resident"):
        resident_results(top, bottom + [bottom[-2]])
    with expect_error(ValueError, "wrong resident stage"):
        resident_results([s.replace("layer=0 ", "layer=26 ") for s in top], bottom)


def test_boundary_report_rejects_reused_and_incomplete_captures(tmp_path, expect_error):
    import torch
    from safetensors.torch import save_file

    from models.demos.nemochonk_flash_422b_a24b_preview.scripts.evidence import compare_boundaries

    f1, f4 = tmp_path / "f1", tmp_path / "f4"
    f1.mkdir()
    f4.mkdir()
    with expect_error(ValueError, "distinct F1 and F4 captures"):
        compare_boundaries(f1, f1)
    first = "0-L49.safetensors"
    save_file({"out": torch.zeros(3, 4)}, f1 / first)
    report = compare_boundaries(f1, f4)
    assert report["status"] == "Incomplete" and len(report["missing"]) == 12
    assert "held-out/53760-L51.safetensors" in report["missing"]
    (f4 / first).symlink_to(f1 / first)
    with expect_error(ValueError, "same capture"):
        compare_boundaries(f1, f4)
    (f4 / first).unlink()
    save_file({"out": torch.zeros(3, 4)}, f4 / first)
    with expect_error(ValueError, "full BF16 residual chunk"):
        compare_boundaries(f1, f4)


def test_all_qualification_suites_are_reported(tmp_path):
    from models.demos.nemochonk_flash_422b_a24b_preview.scripts.evidence import SUITES

    assert len(SUITES) == 9
    for key in ("sparse-vk", "top-recurrence", "bottom-recurrence"):
        (tmp_path / f"{key}.xml").write_text('<testsuite time="1.5"><testcase name="k"/></testsuite>')
    reports = {row["name"]: row for row in summarize(tmp_path)["suites"]}
    for key in ("sparse-vk", "top-recurrence", "bottom-recurrence"):
        assert reports[SUITES[key]]["status"] == "Passed"
    assert reports[SUITES["top-blocks"]]["status"] == "Open"


def test_prompt_qualification_requires_complete_rank_and_moe_coverage(tmp_path):
    import re

    from models.demos.nemochonk_flash_422b_a24b_preview.scripts.evidence import prompt_qualification, resident_report

    cfg = {"ffn_layer_types": (["dense"] * 8 + ["moe"] * 18) * 2}
    short = _prompt_case("", 3, all_layers=True)
    long = _prompt_case("held-out ", 22)
    for packet, prefix, offsets in ((short, "", [0, 2560, 5120]), (long, "held-out ", [53760])):
        for start in offsets:
            for i, kind in enumerate(cfg["ffn_layer_types"]):
                if kind == "moe":
                    packet.append(f"Flash {prefix}replay picks start={start} layer={i} matched=24715 picks=25600")

    def check(lines):
        report = pipeline_results(["Flash prompt set count=2 trace=1", *lines])
        return prompt_qualification(report, report["held_out"], cfg)

    result = check(short + long)
    assert result["status"] == "Passed"
    assert result["short"]["positions"] == 7680 and result["held_out"]["positions"] == 56320
    assert result["short"]["greedy_matches"] == 7677 and result["held_out"]["high_margin"] == 48400
    assert check(short)["status"] == "Incomplete"
    assert check(_prompt_case("", 1) + long)["status"] == "Incomplete"
    assert check(short[:-1] + long)["short"]["missing"] == ["replay routing at 5120"]
    swapped = [s.replace("picks start=0 layer=8 ", "picks start=0 layer=7 ") for s in short]
    assert check(swapped + long)["short"]["missing"] == ["replay routing at 0"]
    wrong_count = [s.replace("picks=25600", "picks=25599") for s in long]
    assert check(short + wrong_count)["held_out"]["missing"] == ["replay routing at 53760"]
    assert check([s for s in short if "trace state" not in s] + long)["status"] == "Incomplete"
    wrong = [s.replace("top1=2", "top1=9") for s in short]
    assert check(wrong + long)["status"] == "Failed"

    logs = [[], []]
    for line in short + long:
        text = line.split("Flash ", 1)[1]
        if "trace state" in text:
            continue
        owner = re.search(r"layer=(\d+)", text)
        ranks = (int(owner[1]) // 26,) if owner else (0, 1) if "coverage" in text else (1,)
        for rank in ranks:
            logs[rank].append("Flash " + "handoff " * rank + text)
    paths = [tmp_path / "top.log", tmp_path / "bottom.log"]
    for rank, path in enumerate(paths):
        for name, chunks in (("short", 3), ("held-out", 22)):
            logs[rank].append(f"Flash handoff rank={rank} prompt={name} chunks={chunks} sha256=" + "a" * 64)
        path.write_text("\n".join(logs[rank]) + "\n")
    assert resident_report(paths, cfg)["qualification"]["status"] == "Passed"
    paths[1].write_text("\n".join(logs[1]))
    partial = resident_report(paths, cfg)["qualification"]
    assert partial["short"]["status"] == "Passed"
    assert partial["status"] == partial["held_out"]["status"] == "Incomplete"


def test_trace_stability_requires_all_samples_both_ranks_and_exact_live_rows():
    lines = ["Flash stability plan runs=2", "Flash replay coverage tokens=7680 layer_start=0 stride=2560"]
    for r in (0, 1):
        lines.append(f"Flash stable rank={r} case=text runs=2 addresses=6 dram=123 l1=18 l1_small=13")
        for i in range(2):
            lines.append(
                f"Flash pipeline rank={r} case=trace-text-repeat-{i} forwards=1 tokens=7680 "
                "wall_ms=250 tokens_per_second=30720 stage_median_ms=125 first_ms=250"
            )

    def status(log):
        return pipeline_results(log, forward_chunks=4)["stability"]["status"]

    assert status(lines) == "Passed"
    assert status(lines[:-1]) == "Incomplete"
    assert status(lines + [lines[-1]]) == "Incomplete"
    assert status(lines + [lines[2]]) == "Incomplete"
    assert status(lines[:2] + lines[3:]) == "Incomplete"
    assert status(lines[:-1] + [lines[-1].replace("7680", "10240")]) == "Incomplete"
    assert pipeline_results(lines)["stability"]["status"] == "Incomplete"
