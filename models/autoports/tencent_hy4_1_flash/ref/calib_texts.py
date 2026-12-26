# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Calibration text for gptq.py, disjoint from the golden texts and from the evals.

  python calib_texts.py      writes <work>/calib/NN/tokens.npy, roles.npy and <work>/calib/sources.json

Sources (public, Apache-2.0; row numbers, revision and hashes go to sources.json):
  open-thoughts/OpenThoughts-114k     maths, code and science questions with long reasoning
  CohereLabs/aya_dataset              short instructions in many languages
  NousResearch/hermes-function-calling-v1   function calls
  upstream tt-metal commits           turned into tool-use transcripts: read the file, edit it, test, summarise
Not used: anything from GPQA, MMLU-Pro, SWE-bench or Terminal-Bench. overlap() looks for shared 12-word runs with the
golden texts and with the eval questions on this machine; a sample with one is dropped.
"""
import hashlib
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

import texts

WORK = os.environ.get("HY_CALIB", "/home/ttuser/bringup-hy41-opus56/work/calib")
EVAL_DATA = "/home/ttuser/bringup-hy41-opus56/work/evals"
CAP = 2300  # tokens per sequence
NTOK = {"think": 26000, "aya": 5000, "tools": 5000, "commits": 14000, "solutions": 10000, "files": 11000}


def rows(ds, config, offset, length=1):
    os.makedirs(f"{WORK}/raw", exist_ok=True)
    f = f"{WORK}/raw/{ds.replace('/', '_')}_{config}_{offset}_{length}.json"
    if not os.path.exists(f):
        q = urllib.parse.urlencode(dict(dataset=ds, config=config, split="train", offset=offset, length=length))
        req = urllib.request.Request(f"https://datasets-server.huggingface.co/rows?{q}", headers={"User-Agent": "python"})
        for wait in (5, 60, 120, 240):  # few and slow requests; the server limits the rate
            time.sleep(wait)
            try:
                body = urllib.request.urlopen(req, timeout=60).read()
                break
            except urllib.error.HTTPError as e:
                if e.code != 429 or wait == 240:
                    raise
        json.loads(body)["rows"]
        open(f, "wb").write(body)
    return [None if r["truncated_cells"] else r["row"] for r in json.load(open(f))["rows"]]


def think():
    ds = "open-thoughts/OpenThoughts-114k"
    # blocks of the dataset by subject, one row of each in turn: science, code, maths, science, code, maths, ..., riddles
    at = (111500, 3000, 68300, 112200, 12400, 24000, 110900, 1160, 101400, 113500)
    blocks = {b: rows(ds, "default", b, 20) for b in at}
    for off, r in [(b + i, v[i]) for i in range(20) for b, v in blocks.items() if i < len(v)]:  # one of each block in turn
        if r is None:
            continue
        c = r["conversations"]
        m = re.match(
            r"\s*<\|begin_of_thought\|>(.*?)<\|end_of_thought\|>\s*<\|begin_of_solution\|>(.*?)<\|end_of_solution\|>",
            c[1]["value"], re.S)  # fmt: skip
        if m:
            q = re.sub(r"^Return your final response within \\boxed\{\}\.\s*", "", c[0]["value"])
            yield f"{ds} row {off}", [
                {"role": "user", "content": q},
                {"role": "assistant", "reasoning_content": m[1].strip(), "content": m[2].strip()},
            ], None


def aya():
    ds, rng = "CohereLabs/aya_dataset", np.random.default_rng(8)
    want = ["Simplified Chinese", "German", "French", "Spanish", "Japanese", "Russian", "Portuguese", "Standard Arabic",
            "Hindi", "Korean", "Italian", "Turkish", "Vietnamese", "English", "Traditional Chinese", "Polish"]  # fmt: skip
    seen = {}
    for off in rng.permutation(2000)[:8] * 100:
        for i, r in enumerate(rows(ds, "default", int(off), 100)):
            l = r["language"] if r else None
            if l in want and seen.get(l, 0) < 2 and len(r["targets"]) > 250:
                seen[l] = seen.get(l, 0) + 1
                yield f"{ds} row {off + i} ({l})", [
                    {"role": "user", "content": r["inputs"]}, {"role": "assistant", "content": r["targets"]}], None  # fmt: skip


def tools():
    ds, rng = "NousResearch/hermes-function-calling-v1", np.random.default_rng(9)
    for off, r in [(b + i, r) for b in rng.permutation(90)[:3] * 20 for i, r in enumerate(rows(ds, "func_calling", int(b), 20))]:
        if r is None:
            continue
        msgs, n = [], 0
        for c in r["conversations"][1:]:
            v = c["value"]
            if c["from"] == "human":
                msgs.append({"role": "user", "content": v})
            elif c["from"] == "tool":
                for t in re.findall(r"<tool_response>(.*?)</tool_response>", v, re.S):
                    msgs.append({"role": "tool", "content": t.strip()})
            else:
                calls = []
                for t in re.findall(r"<tool_call>(.*?)</tool_call>", v, re.S):
                    try:
                        j = json.loads(t)
                    except ValueError:
                        import ast

                        try:
                            j = ast.literal_eval(t.strip())
                        except (ValueError, SyntaxError):
                            continue
                    n += 1
                    calls.append(texts.call(j["name"], n, **j["arguments"]))
                body = re.sub(r"<tool_call>.*?</tool_call>", "", v, flags=re.S).strip()
                msgs.append({"role": "assistant", "content": body, **({"tool_calls": calls} if calls else {})})
        if n:
            yield f"{ds} row {off}", msgs, json.loads(r["tools"])


def git(*a):
    return subprocess.run(["git", "-C", texts.REPO, *a], capture_output=True, text=True, errors="replace").stdout


def commits():
    """An upstream commit that changes one or two source files, told as an agent's session."""
    used = {f[0] for f in texts.LONG_FILES}
    log = git("log", "--no-merges", "--format=%H%x09%s", "-n", "2500", texts.BASE).splitlines()
    for line in log[5::2]:
        h, subj = line.split("\t", 1)
        files = [f.split("\t") for f in git("show", "--numstat", "--format=", h).splitlines()]
        files = [(p, int(a), int(d)) for a, d, p in files if a.isdigit()]
        src = [f for f in files if f[0].endswith((".py", ".cpp", ".hpp", ".h", ".md", ".yaml"))]
        if not 1 <= len(src) <= 3 or not 6 <= sum(a + d for _, a, d in src) <= 110 or any(f[0] in used for f in src):
            continue
        title = re.sub(r"\s*\(#\d+\)|#\d+:?\s*", "", subj).strip()
        body = "\n".join(x for x in git("show", "-s", "--format=%b", h).splitlines() if not re.match(r"[\w-]+: .*<", x))
        body = re.sub(r"<!--.*?-->", "", body, flags=re.S).strip()[:900]
        msgs = [
            {"role": "system", "content": "You are a coding agent in the repository /workspace/tt-metal. Use the tools, keep changes small."},
            {"role": "user", "content": f"{title}\n\nPlease make this change."},
        ]
        n = 0
        for p, _, _ in src:
            old, diff = git("show", f"{h}~1:{p}"), git("show", "-U2", "--format=", h, "--", p)
            hunks = re.split(r"^@@ -(\d+)(?:,(\d+))? .*?@@.*\n", diff, flags=re.M)[1:]
            hunks = [(int(hunks[i]), hunks[i + 2]) for i in range(0, len(hunks), 3)][:4]
            if not old or not hunks:
                continue
            a = max(1, hunks[0][0] - 12)
            part = old.splitlines()[a - 1 : a + 48]
            n += 1
            msgs += [
                {"role": "assistant", "reasoning_content": f"The change concerns {p}. Let me read the code around line {hunks[0][0]} first.",
                 "content": "", "tool_calls": [texts.call("read_file", n, path=p, start=a, end=a + len(part) - 1)]},
                texts.tool(n, "\n".join(f"{a + i}\t{x}" for i, x in enumerate(part))),
            ]  # fmt: skip
            calls = []
            for _, t in hunks:
                ls = [x for x in t.splitlines() if x[:1] in " +-"]
                n += 1
                calls.append(texts.call("edit_file", n, path=p, old="\n".join(x[1:] for x in ls if x[0] != "+"),
                                        new="\n".join(x[1:] for x in ls if x[0] != "-")))  # fmt: skip
            msgs.append({"role": "assistant", "reasoning_content": body if len(calls) and body else f"{title}. I'll edit {os.path.basename(p)}.",
                         "content": f"I'll update `{os.path.basename(p)}`.", "tool_calls": calls})  # fmt: skip
            msgs += [texts.tool(int(c["id"].split("_")[1]), f"Edited {p}") for c in calls]
        if n:
            msgs.append({"role": "assistant", "reasoning_content": "The edits are in place. Summarise.",
                         "content": f"Done: {title}.\n\n{body}\n\nChanged files:\n" + "\n".join(f"- `{p}` (+{a}, -{d})" for p, a, d in src)})  # fmt: skip
            yield f"tt-metal commit {h}", msgs, texts.TOOLS


def solutions():
    """Worked solutions without the reasoning, each with its code; several share a sequence."""
    ds = "open-thoughts/OpenThoughts-114k"
    for i in range(1, 20):  # row 0 of each block may be in `think`
        for b in (3000, 12400, 1160):
            r = rows(ds, "default", b, 20)[i]
            m = r and re.search(r"<\|begin_of_solution\|>(.*?)<\|end_of_solution\|>", r["conversations"][1]["value"], re.S)
            if m and "```" in m[1]:
                q = r["conversations"][0]["value"][:1500]
                yield f"{ds} row {b + i} (solution)", [{"role": "user", "content": q}, {"role": "assistant", "content": m[1].strip()}], None


def files():
    """Source files of the repository as an answer that writes a module."""
    used = {f[0] for f in texts.LONG_FILES}
    names = [p for p in git("ls-tree", "-r", "--name-only", texts.BASE, "models", "tools", "scripts", "tests/scripts").splitlines()
             if p.endswith(".py") and p not in used and "autoports" not in p]  # fmt: skip
    for p in np.random.default_rng(10).permutation(names):
        s = re.sub(r"\A(#.*\n)+", "", texts.repo_file(str(p)) or "").strip()
        if 3500 < len(s) < 8000 and s.count("\ndef ") + s.count("\nclass ") >= 3:
            ask = f"Write the Python module `{os.path.basename(p)}` with " + ", ".join(
                f"`{n}`" for n in re.findall(r"^(?:def|class) (\w+)", s, re.M)[:8])  # fmt: skip
            yield f"tt-metal file {p}", [{"role": "user", "content": ask + "."},
                {"role": "assistant", "content": f"Here is the module:\n\n```python\n{s}\n```"}], None  # fmt: skip


def shingles(s, n=12):
    w = re.findall(r"\w+", s.lower())
    return {hash(tuple(w[i : i + n])) for i in range(len(w) - n + 1)}


def forbidden():
    """12-word runs of the golden texts and of every eval text on this machine; the number of files read is reported."""
    out, n = set(), 0
    for t in ("reason", "code", "agentic", "long32k"):
        out |= shingles(open(f"{texts.GOLD}/{t}/text.txt").read())
    for d, _, fs in os.walk(EVAL_DATA):
        if "/venv" in d or "/logs" in d or "/results" in d:
            continue
        for f in fs:
            p = f"{d}/{f}"
            if f.endswith((".json", ".jsonl", ".csv", ".md", ".txt", ".toml", ".yaml")) and os.path.getsize(p) < 2e8:
                out |= shingles(open(p, errors="replace").read())
                n += 1
            elif f.endswith((".parquet", ".arrow")):
                import pyarrow as pa
                import pyarrow.parquet as pq

                if f.endswith(".parquet"):
                    tb = pq.read_table(p)
                else:
                    try:
                        tb = pa.ipc.open_stream(p).read_all()
                    except pa.ArrowInvalid:
                        continue
                for c in tb.column_names:
                    if pa.types.is_string(tb[c].type) or pa.types.is_large_string(tb[c].type):
                        out |= shingles("\n".join(x for x in tb[c].to_pylist() if x))
                n += 1
    print("eval files checked for overlap:", n, "runs", len(out))
    return out


def main():
    tok, bad = texts.Tok(), forbidden()
    src, k = [], 0
    for name, gen in (("think", think), ("aya", aya), ("tools", tools), ("commits", commits), ("solutions", solutions), ("files", files)):
        total, pend = 0, []

        def emit(ids, what):
            nonlocal k, total
            d = f"{WORK}/{k:02d}"
            os.makedirs(d, exist_ok=True)
            np.save(f"{d}/tokens.npy", ids)
            np.save(f"{d}/roles.npy", tok.roles(ids))
            src.append(dict(seq=k, kind=name, T=len(ids), source=what, sha256=hashlib.sha256(ids.tobytes()).hexdigest()))
            total, k = total + len(ids), k + 1

        long_ones = 0
        for what, msgs, tl in gen():
            try:
                ids = tok.render(msgs, tl)
            except Exception as e:
                print("skip", what, type(e).__name__)
                continue
            # message by message: the chat markup and the tool schemas are the same everywhere
            if any(shingles(m.get(f) or "") & bad for m in msgs for f in ("content", "reasoning_content")):
                print("overlap, dropped:", what)
                continue
            if name in ("aya", "solutions"):  # short dialogues, each rendered on its own, share one sequence
                pend.append((ids, what))
                if sum(len(i) for i, _ in pend) > 1600:
                    emit(np.concatenate([i for i, _ in pend])[:CAP], [w for _, w in pend])
                    pend = []
            else:
                if len(ids) > CAP:
                    if name != "think" or long_ones >= 7:  # seven cut reasoning traces, otherwise whole dialogues
                        continue
                    long_ones += 1
                emit(ids[:CAP], what)
            if total >= NTOK[name]:
                break
        print(name, total, "tokens")
    revs = {}
    for ds in ("open-thoughts/OpenThoughts-114k", "CohereLabs/aya_dataset", "NousResearch/hermes-function-calling-v1"):
        req = urllib.request.Request(f"https://huggingface.co/api/datasets/{ds}", headers={"User-Agent": "python"})
        revs[ds] = json.load(urllib.request.urlopen(req, timeout=60)).get("sha")
    json.dump(dict(revisions=revs, sequences=src), open(f"{WORK}/sources.json", "w"), indent=1, ensure_ascii=False)
    print("sequences", k, "tokens", sum(s["T"] for s in src), "model-written",
          sum(int((np.load(f"{WORK}/{i:02d}/roles.npy") == 2).sum()) for i in range(k)))  # fmt: skip


if __name__ == "__main__":
    main()
