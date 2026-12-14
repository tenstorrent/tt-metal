# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The GPQA runner (gpqa/run_gpqa.py) end to end against the decode server on the scripted chat model, whose answer
to a question is a hash of the question: the score is known in advance. The questions here are made up in the
dataset's format; no GPQA question is in this file. The runner is started with the eval environment's interpreter
(openbench's prompt and scorer live there); skipped when that environment is not on the host. CPU only."""

import csv
import hashlib
import importlib.util
import json
import os
import random
import re
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from models.experimental.hy4_preview.fused.serve.scripted_model import GPQA_LETTERS, ScriptedChatModel
from models.experimental.hy4_preview.fused.serve.tests.serving import MODEL_DIR, Running


def _evalenv() -> Path:
    if os.environ.get("EVALENV"):
        return Path(os.environ["EVALENV"])
    if os.environ.get("HY4_HOST_ROOT"):
        return Path(os.environ["HY4_HOST_ROOT"]) / "mm" / "evalenv"
    return Path("/path/to/evalenv")


EVALENV = _evalenv()
GPQA_DIR = Path(__file__).resolve().parents[1] / "gpqa"
RUNNER = GPQA_DIR / "run_gpqa.sh"
needs_evalenv = pytest.mark.skipif(not (EVALENV / "bin/python").exists(), reason=f"no eval environment at {EVALENV}")
N = 24
BOTH_MODELS = ("tencent/Hy4-preview", "tencent/Hy4")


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


def _host_team_task_dir() -> str | None:
    if os.environ.get("GPQA_TEAM_TASK_DIR"):
        return os.environ["GPQA_TEAM_TASK_DIR"]
    if os.environ.get("HY4_HOST_ROOT"):
        d = Path(os.environ["HY4_HOST_ROOT"]) / "mm" / "tt-inference-server" / "llm_module" / "openbench_tasks"
        if (d / "gpqa_shuffled.py").is_file():
            return str(d)
    return None


def run(*args, ok=True, extra_env=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    env["EVALENV"] = str(EVALENV)
    team_dir = _host_team_task_dir()
    if team_dir:
        env["GPQA_TEAM_TASK_DIR"] = team_dir
    if extra_env:
        env.update(extra_env)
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
    extra_env = None
    if not _host_team_task_dir():
        fix_dir = tmp_path_factory.mktemp("team_task")
        (fix_dir / "gpqa_shuffled.py").write_text(
            "import hashlib, random\n"
            "from types import SimpleNamespace\n"
            "from openbench.utils.text import MULTIPLE_CHOICE_PROMPT_TEMPLATE\n"
            "def record_to_mcq_sample(record):\n"
            "    opts = [record['Correct Answer'], record['Incorrect Answer 1'],"
            " record['Incorrect Answer 2'], record['Incorrect Answer 3']]\n"
            "    seed = int.from_bytes(hashlib.sha256(record['Question'].encode('utf-8')).digest()[:8], 'big')\n"
            "    random.Random(seed).shuffle(opts)\n"
            "    prompt = MULTIPLE_CHOICE_PROMPT_TEMPLATE.format("
            "prompt=record['Question'], option_a=opts[0], option_b=opts[1], option_c=opts[2], option_d=opts[3])\n"
            "    return SimpleNamespace(input=prompt, target='ABCD'[opts.index(record['Correct Answer'])])\n"
        )
        extra_env = {"GPQA_TEAM_TASK_DIR": str(fix_dir)}
    p = run("--base-url", srv.url + "/v1", "--data", data, "--out", out, extra_env=extra_env)
    return out, p


@needs_evalenv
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


@needs_evalenv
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


@needs_evalenv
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


@needs_evalenv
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


@needs_evalenv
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


@needs_evalenv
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


# ---- tiny fake OpenAI server (host-only, works for both preview and official model names) --------------------------
MCQ_TEMPLATE = (
    "Answer the following multiple choice question. The last line of your response should be of the following "
    "format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD.\n\n"
    "{prompt}\n\nA) {option_a}\nB) {option_b}\nC) {option_c}\nD) {option_d}"
)
SYSTEM_MESSAGE = "You are a helpful assistant."


def _extract_answer(text: str):
    m = re.search(r"(?i)Answer:\s*([A-D])\b", text or "")
    return m.group(1).upper() if m else None


class FakeOpenAIServer:
    """Minimal stdlib OpenAI-compatible HTTP server serving one model id on /v1/models and /v1/chat/completions."""

    def __init__(self, served_name: str, check_model: bool = True, models_response: tuple[int, dict] | None = None):
        self.served_name = served_name
        self.check_model = check_model
        self.models_response = models_response
        self.models_hits = 0
        self.requests = []
        self._lock = threading.Lock()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def _send(self, code: int, payload: dict):
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path == "/v1/models":
                    with owner._lock:
                        owner.models_hits += 1
                    if owner.models_response is not None:
                        self._send(*owner.models_response)
                        return
                    self._send(
                        200,
                        {
                            "object": "list",
                            "data": [{"id": owner.served_name, "object": "model", "owned_by": "fake"}],
                        },
                    )
                    return
                self._send(404, {"error": f"unknown path {self.path}"})

            def do_POST(self):
                if self.path != "/v1/chat/completions":
                    self._send(404, {"error": f"unknown path {self.path}"})
                    return
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                with owner._lock:
                    owner.requests.append(body)
                if owner.check_model and body.get("model") != owner.served_name:
                    self._send(404, {"error": f"unknown model {body.get('model')!r}; serving {owner.served_name!r}"})
                    return
                user = [m["content"] for m in body["messages"] if m["role"] == "user"][-1]
                letter = GPQA_LETTERS[hashlib.sha256(user.encode("utf-8")).digest()[0] % 4]
                no_think = body.get("reasoning_effort") == "no_think"
                reasoning = "" if no_think else f"Fake reasoning for {owner.served_name}: pick {letter}."
                content = f"Chosen option.\n\nAnswer: {letter}"
                self._send(
                    200,
                    {
                        "id": "chatcmpl-fake",
                        "object": "chat.completion",
                        "model": body["model"],
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": content,
                                    "reasoning": reasoning,
                                    "reasoning_content": reasoning,
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 80,
                            "completion_tokens": 30,
                            "total_tokens": 110,
                            "completion_tokens_details": {"reasoning_tokens": 0 if no_think else 15},
                        },
                    },
                )

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._httpd.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(10)


def _load_run_gpqa():
    spec = importlib.util.spec_from_file_location("run_gpqa_mod", GPQA_DIR / "run_gpqa.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fake_openai_server_discovers_both_models(tmp_path, monkeypatch, capsys):
    """Host-only proof (no EVALENV, no device): run_gpqa.py discovers both tencent/Hy4-preview and tencent/Hy4
    from /v1/models, records the model in config.json / summary.json, refuses to mix two models in one run
    directory, honors an explicit --model override, and diffs two runs across model names."""
    mod = _load_run_gpqa()
    monkeypatch.setattr(mod, "openbench_objects", lambda: (MCQ_TEMPLATE, SYSTEM_MESSAGE, _extract_answer))
    monkeypatch.setattr(mod, "team_task", lambda: (None, None))
    rows = questions()[:6]
    data_path = tmp_path / "questions.jsonl"
    data_path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    outs = {}
    for model_name in BOTH_MODELS:
        out = tmp_path / model_name.replace("/", "_")
        outs[model_name] = out
        with FakeOpenAIServer(model_name) as fake:
            rc = mod.main(
                ["--base-url", fake.base_url, "--data", str(data_path), "--out", str(out), "--concurrency", "3"]
            )
            assert rc == 0
            assert fake.models_hits == 1
            assert len(fake.requests) == len(rows)
            assert all(req["model"] == model_name for req in fake.requests)
        cfg = json.loads((out / "config.json").read_text())
        summary = json.loads((out / "summary.json").read_text())
        assert cfg["model"] == model_name and summary["config"]["model"] == model_name
        assert summary["complete"] and summary["errors"] == 0 and summary["records"] == len(rows)
        recs = sorted(records(out), key=lambda r: r["id"])
        for row, rec in zip(rows, recs):
            prompt, target, letter = expected(row)
            assert rec["prompt"] == prompt and rec["target"] == target
            assert rec["answer"] == letter and rec["correct"] == (letter == target)
            assert rec["reasoning"].startswith(f"Fake reasoning for {model_name}")

    # resuming a preview run directory against an official server must be refused (model is part of config.json)
    with FakeOpenAIServer("tencent/Hy4") as fake:
        with pytest.raises(SystemExit) as exc:  # allow-pytest.raises: host check
            mod.main(["--base-url", fake.base_url, "--data", str(data_path), "--out", str(outs["tencent/Hy4-preview"])])
        assert "another protocol" in str(exc.value) and "model" in str(exc.value)
        assert fake.models_hits == 1 and fake.requests == []

    # explicit --model overrides /v1/models without calling /v1/models
    explicit_out = tmp_path / "explicit_hy4"
    with FakeOpenAIServer("tencent/Hy4-preview", check_model=False) as fake:
        rc = mod.main(
            [
                "--base-url",
                fake.base_url,
                "--data",
                str(data_path),
                "--out",
                str(explicit_out),
                "--model",
                "tencent/Hy4",
            ]
        )
        assert rc == 0 and fake.models_hits == 0
        assert all(req["model"] == "tencent/Hy4" for req in fake.requests)
        assert json.loads((explicit_out / "config.json").read_text())["model"] == "tencent/Hy4"

    # --diff compares a preview run directory and an official run directory cleanly
    capsys.readouterr()
    assert mod.main(["--diff", str(outs["tencent/Hy4-preview"]), str(outs["tencent/Hy4"])]) == 0
    diff_out = capsys.readouterr().out
    assert "6 shared (question, epoch)" in diff_out and "answers that differ: 0 (100.0 % agree)" in diff_out

    # discover_model error paths: HTTP 500 or empty data list must exit cleanly with no chat requests sent
    for resp, expected_msg in (
        ((500, {"error": "unavailable"}), "failed: HTTP 500"),
        ((200, {"object": "list", "data": []}), "returned no model id"),
    ):
        with FakeOpenAIServer("tencent/Hy4", models_response=resp) as fake:
            with pytest.raises(SystemExit) as exc:  # allow-pytest.raises: host check
                mod.main(["--base-url", fake.base_url, "--data", str(data_path), "--out", str(tmp_path / "err_out")])
            assert expected_msg in str(exc.value), str(exc.value)
            assert fake.models_hits == 1 and fake.requests == []

    # resuming when samples_checked_against differs (e.g. None vs a team task path) is allowed
    hy4_cfg_path = outs["tencent/Hy4"] / "config.json"
    hy4_cfg = json.loads(hy4_cfg_path.read_text())
    hy4_cfg["samples_checked_against"] = "/some/other/gpqa_shuffled.py"
    hy4_cfg_path.write_text(json.dumps(hy4_cfg, indent=1))
    with FakeOpenAIServer("tencent/Hy4") as fake:
        rc = mod.main(["--base-url", fake.base_url, "--data", str(data_path), "--out", str(outs["tencent/Hy4"])])
        assert rc == 0 and fake.requests == []


@needs_evalenv
@pytest.mark.parametrize("model_name", BOTH_MODELS)
def test_run_gpqa_sh_fake_openai_server_both_models(tmp_path, model_name):
    """End-to-end run_gpqa.sh (with real openbench) against the fake OpenAI server for both model names."""
    rows = questions()[:4]
    data_path = tmp_path / "q.jsonl"
    data_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "out"
    with FakeOpenAIServer(model_name) as fake:
        p = run("--base-url", fake.base_url, "--data", data_path, "--out", out, "--concurrency", 2)
        assert fake.models_hits == 1 and len(fake.requests) == len(rows)
        assert all(req["model"] == model_name for req in fake.requests)
    assert f"model {model_name}" in p.stdout
    summary = json.loads((out / "summary.json").read_text())
    assert summary["complete"] and summary["config"]["model"] == model_name and summary["records"] == len(rows)
