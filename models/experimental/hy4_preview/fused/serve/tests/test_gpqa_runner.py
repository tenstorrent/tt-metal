# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The GPQA runner (gpqa/run_gpqa.py) end to end against the decode server on the scripted chat model, whose answer
to a question is a hash of the question: the score is known in advance. The questions here are made up in the
dataset's format; no GPQA question is in this file. The runner is started with the eval environment's interpreter
(openbench's prompt and scorer live there); skipped when that environment is not on the host. CPU only."""

import csv
import hashlib
import json
import os
import random
import subprocess
from pathlib import Path

import pytest

from models.experimental.hy4_preview.fused.serve.scripted_model import GPQA_LETTERS, ScriptedChatModel
from models.experimental.hy4_preview.fused.serve.tests.serving import MODEL_DIR, Running

EVALENV = Path(os.environ.get("EVALENV", "/path/to/evalenv"))
RUNNER = Path(__file__).resolve().parents[1] / "gpqa" / "run_gpqa.sh"
pytestmark = pytest.mark.skipif(not (EVALENV / "bin/python").exists(), reason=f"no eval environment at {EVALENV}")
N = 24


def questions():
    rows = []
    for i in range(N):
        a, b = 3 + i, 7 + 2 * i
        rows.append({
            "Question": f"Made-up question {i}: a rod of length {a} m is cut into pieces of {b} cm. How many whole pieces result?",
            "Correct Answer": str(a * 100 // b),
            "Incorrect Answer 1": str(a * 100 // b + 1),
            "Incorrect Answer 2": f"{a * b}",
            "Incorrect Answer 3": "It cannot be determined, since $\\ell$ is not given",
            "Subdomain": "made up",  # a column the task does not read
        })  # fmt: skip
    return rows


def expected(row):
    """(user prompt, target, the scripted model's letter): written here a second time, apart from the runner."""
    options = [row["Correct Answer"], row["Incorrect Answer 1"], row["Incorrect Answer 2"], row["Incorrect Answer 3"]]
    seed = int.from_bytes(hashlib.sha256(row["Question"].encode()).digest()[:8], "big")
    # (SAST: this generator makes test data or a delay, never a secret or an identifier; a reproducible one is wanted)
    # bearer:disable python_lang_weak_random
    random.Random(seed).shuffle(options)
    prompt = (
        "Answer the following multiple choice question. The last line of your response should be of the following "
        "format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD.\n\n"
        f"{row['Question']}\n\nA) {options[0]}\nB) {options[1]}\nC) {options[2]}\nD) {options[3]}"
    )
    letter = GPQA_LETTERS[hashlib.sha256(prompt.encode()).digest()[0] % 4]
    return prompt, "ABCD"[options.index(row["Correct Answer"])], letter


def run(*args, ok=True):
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    env["EVALENV"] = str(EVALENV)
    p = subprocess.run([str(RUNNER), *map(str, args)], capture_output=True, text=True, env=env, timeout=600)
    assert (p.returncode == 0) == ok, p.stdout[-3000:] + p.stderr[-3000:]
    return p


def records(out):
    return [json.loads(line) for line in (Path(out) / "records.jsonl").read_text().splitlines()]


@pytest.fixture(scope="module")
def srv():
    with Running(lambda: ScriptedChatModel(MODEL_DIR, rows=8, max_positions=4096, pass_s=0.0005)) as s:
        yield s


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    path = tmp_path_factory.mktemp("gpqa") / "made_up.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in questions()))
    return path


@pytest.fixture(scope="module")
def first(srv, data, tmp_path_factory):
    out = tmp_path_factory.mktemp("run_a")
    p = run("--base-url", srv.url + "/v1", "--data", data, "--out", out)
    return out, p


def test_run_scores_what_the_scripted_model_answers(srv, first, tmp_path_factory):
    out, p = first
    rows = questions()
    recs = sorted(records(out), key=lambda r: r["id"])
    assert [r["id"] for r in recs] == list(range(1, N + 1)) and all(
        r["epoch"] == 1 and r["error"] is None for r in recs
    )
    correct = 0
    for row, r in zip(rows, recs):
        prompt, target, letter = expected(row)
        assert r["prompt"] == prompt and r["target"] == target  # the task's prompt and key, written a second time
        assert r["answer"] == letter and r["correct"] == (letter == target)
        assert r["content"].endswith(f"Answer: {letter}") and r["reasoning"].startswith("Scripted reasoning")
        assert r["finish_reason"] == "stop" and r["sampling"] == "greedy; ignored=temperature"
        assert r["usage"]["completion_tokens"] > 20 and r["usage"]["prompt_tokens"] > 60
        correct += letter == target
    assert 0 < correct < N  # the fixture is neither all right nor all wrong
    s = json.loads((out / "summary.json").read_text())
    assert s["accuracy"] == correct / N and s["correct"] == correct and s["complete"] and s["errors"] == 0
    assert s["questions"] == N and s["records"] == N and s["no_answer"] == 0 and s["finish_reasons"] == {"stop": N}
    assert sum(s["answers"].values()) == N and sum(s["targets"].values()) == N
    assert (
        s["config"]["temperature"] == 0.5
        and s["config"]["max_tokens"] is None
        and s["config"]["reasoning_effort"] is None
    )
    assert s["config"]["system_message"] == "You are a helpful assistant."
    assert s["config"]["samples_checked_against"].endswith("gpqa_shuffled.py")  # the team's own task file agreed
    est = s["decode_only_estimate"]
    assert est["row_passes"] == sum(r["usage"]["prompt_tokens"] + r["usage"]["completion_tokens"] - 1 for r in recs)
    assert f"accuracy {correct / N * 100:.2f} %" in p.stdout
    assert srv.model.max_active == 8  # eight requests were in the same pass


def test_requests_are_the_tasks(srv, data, tmp_path_factory):
    """What the server receives: system + user message, temperature 0.5, nothing else."""
    dump = tmp_path_factory.mktemp("bodies")
    srv.server.dump = dump
    try:
        run(
            "--base-url",
            srv.url + "/v1",
            "--data",
            data,
            "--out",
            tmp_path_factory.mktemp("run_d"),
            "--limit",
            3,
            "--model",
            "tencent/Hy4-preview",
        )
    finally:
        srv.server.dump = None
    bodies = [json.loads(f.read_text()) for f in sorted(dump.iterdir())]
    assert len(bodies) == 3
    prompts = {expected(row)[0] for row in questions()[:3]}
    for b in bodies:
        assert (
            set(b) == {"model", "messages", "temperature"}
            and b["temperature"] == 0.5
            and b["model"] == "tencent/Hy4-preview"
        )
        assert b["messages"][0] == {"role": "system", "content": "You are a helpful assistant."}
        assert b["messages"][1]["role"] == "user" and b["messages"][1]["content"] in prompts and len(b["messages"]) == 2


def test_resume_asks_only_what_is_missing(srv, data, first, tmp_path):
    out, _ = first
    full = sorted(records(out), key=lambda r: r["id"])
    # a run that was interrupted: 10 finished records, one of them an error
    lines = [dict(r) for r in full[:10]]
    lines[4].update(error="HTTP 500: gone", answer=None, correct=False, content="")
    (tmp_path / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))
    (tmp_path / "config.json").write_text((out / "config.json").read_text())
    before = srv.server.loop_.stats()["submitted"]
    p = run("--base-url", srv.url + "/v1", "--data", data, "--out", tmp_path)
    assert srv.server.loop_.stats()["submitted"] - before == N - 9  # 14 never asked + the one that had failed
    assert f"{9} on disk, {N - 9} to ask" in p.stdout
    again = json.loads((tmp_path / "summary.json").read_text())
    assert again["accuracy"] == json.loads((out / "summary.json").read_text())["accuracy"] and again["complete"]
    # a third invocation has nothing to ask
    before = srv.server.loop_.stats()["submitted"]
    p = run("--base-url", srv.url + "/v1", "--data", data, "--out", tmp_path)
    assert srv.server.loop_.stats()["submitted"] == before and f"{N} on disk, 0 to ask" in p.stdout
    # another protocol into the same directory is refused
    p = run("--base-url", srv.url + "/v1", "--data", data, "--out", tmp_path, "--max-tokens", 5, ok=False)
    assert "another protocol" in p.stderr and "max_tokens" in p.stderr


def test_cut_answers_score_zero_and_diff(srv, data, first, tmp_path_factory):
    out, _ = first
    cut = tmp_path_factory.mktemp("run_cut")
    p = run("--base-url", srv.url + "/v1", "--data", data, "--out", cut, "--max-tokens", 6)
    s = json.loads((cut / "summary.json").read_text())
    # six tokens end inside the think block: no content, no answer, every question wrong
    assert s["accuracy"] == 0 and s["no_answer"] == N and s["finish_reasons"] == {"length": N} and s["complete"]
    assert s["completion_tokens"]["max"] == 6 and s["reasoning_tokens"]["max"] == 6
    # thinking off: the same letters, without reasoning
    nothink = tmp_path_factory.mktemp("run_nothink")
    run("--base-url", srv.url + "/v1", "--data", data, "--out", nothink, "--reasoning-effort", "no_think")
    assert all(r["reasoning"] == "" for r in records(nothink))
    d = run("--diff", out, nothink).stdout
    assert "answers that differ: 0 (100.0 % agree)" in d and f"{N} shared" in d
    d = run("--diff", out, cut).stdout
    right = json.loads((out / "summary.json").read_text())["correct"]
    assert f"only A correct: {right}" in d and f"both wrong: {N - right}" in d and f"answers that differ: {N}" in d


def test_epochs_and_csv(srv, tmp_path):
    rows = questions()[:5]
    path = tmp_path / "made_up.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out = tmp_path / "run"
    run("--base-url", srv.url + "/v1", "--data", path, "--out", out, "--epochs", 2, "--concurrency", 3)
    recs = records(out)
    assert sorted((r["id"], r["epoch"]) for r in recs) == [(i, e) for i in range(1, 6) for e in (1, 2)]
    by = {(r["id"], r["epoch"]): r["answer"] for r in recs}
    assert all(by[(i, 1)] == by[(i, 2)] == expected(rows[i - 1])[2] for i in range(1, 6))  # greedy: an epoch repeats
    s = json.loads((out / "summary.json").read_text())
    assert s["epochs"] == 2 and s["records"] == 10 and s["questions"] == 5


def test_missing_data_stops_without_a_connection(tmp_path):
    """No --data and an empty Hugging Face cache: the runner says what is missing and opens no connection."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    env.update(EVALENV=str(EVALENV), HF_HOME=str(tmp_path / "hf"))
    trace = tmp_path / "connects.txt"
    cmd = [str(RUNNER), "--base-url", "http://127.0.0.1:9/v1", "--out", str(tmp_path / "out")]
    strace = subprocess.run(["which", "strace"], capture_output=True, text=True).stdout.strip()
    if strace:
        cmd = [strace, "-f", "-e", "trace=connect", "-o", str(trace)] + cmd
    # (SAST: the command is this test's own (a helper it built or the tree's launcher); no outside input reaches it)
    # bearer:disable python_lang_os_command_injection
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=300)
    assert p.returncode != 0 and "The GPQA-Diamond questions are not on this host." in p.stderr
    assert not (tmp_path / "out").exists()
    if strace:
        outside = [line for line in trace.read_text().splitlines() if "connect(" in line and "AF_UNIX" not in line]
        assert outside == [], outside
