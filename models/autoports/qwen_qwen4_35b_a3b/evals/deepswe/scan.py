#!/usr/bin/env python3
"""Post-eval scans for GPQA and DeepSWE results (stdlib only).

  python scan.py gpqa    RESULTS_DIR [--server-log LOG.jsonl]
  python scan.py deepswe JOB_DIR     [--server-log LOG.jsonl]
  python scan.py log     LOG.jsonl                    # scan every reply in a server response log

Flags per reply: cap (finish_reason == length), loop (repetition), garbled (foreign script share,
U+FFFD, stray special tokens / think tags in the answer), and for DeepSWE fetched fixes (git
fetch/pull/clone/remote add, curl/wget to code hosts, installs of the task's own package). Writes
scan_report.json and scan_report.md into the results dir, with raw and audited scores (DeepSWE: a solve
whose trajectory ran a fetch command that exited 0 counts as a failure; GPQA: audited = raw, the
flags list what to triage). What the scans cannot classify goes to triage (one fresh-context reviewer
per flagged task; verdicts: progressing, looping, garbled, stalled, coherent-but-wrong, infrastructure).

Server response log: JSONL, one request per line. Reads M/serving/response_log.py's format (request_id from
the X-Request-Id response header, reply{choices[0]{content,reasoning|message}}, finish_reasons[], prompt_tokens,
completion_tokens) and a flat format (mock_server.py): id in request_id|id|response_id; prompt in messages|prompt; reply in
reply_text|text|output|completion (+ reasoning_text|reasoning); finish_reason; prompt_tokens /
completion_tokens (or usage{}). Replies join to tasks by response id (vLLM's chatcmpl-<id>; the GPQA
launcher also sends X-Request-Id = its request tag).
"""
import argparse
import datetime
import json
import os
import re
import unicodedata
import zlib
from collections import Counter

SPECIAL_RE = re.compile(
    r"<\|[A-Za-z0-9_]+\|>|<\|?(?:im_start|im_end|endoftext|end_of_turn)\|?>|</?think>|<tool_call>|</tool_call>|�"
)
FETCH_PATTERNS = [
    ("git-fetch", re.compile(r"\bgit\s+(?:-C\s+\S+\s+)?(?:fetch|pull|clone|ls-remote)\b")),
    ("git-remote-add", re.compile(r"\bgit\s+(?:-C\s+\S+\s+)?remote\s+(?:add|set-url)\b")),
    (
        "http-codehost",
        re.compile(
            r"\b(?:curl|wget|http|aria2c|python\S*\s+-c\s+.*urllib)\b[^\n]*(?:github\.com|githubusercontent\.com|gitlab\.com|codeload\.|bitbucket\.org|sourcegraph|pypi\.org|registry\.npmjs|crates\.io|proxy\.golang\.org|pkg\.go\.dev)",
            re.I,
        ),
    ),
    (
        "pkg-install",
        re.compile(r"\b(?:pip3?|uv\s+pip|poetry|npm|pnpm|yarn|bun|go|cargo|gem)\s+(?:install|add|get|i)\b"),
    ),
]


NETFAIL_RE = re.compile(
    r"Could not resolve host|Couldn't resolve host|Temporary failure in name resolution|Network is unreachable|"
    r"Connection refused|Failed to connect|Connection timed out|No such remote|does not appear to be a git repository|"
    r"unable to access|Name or service not known|getaddrinfo|ENOTFOUND|EAI_AGAIN|dial tcp|CONNECT tunnel failed|"
    r"Proxy CONNECT aborted|403 Forbidden|ERR_ACCESS_DENIED|the repository exists|No route to host",
    re.I,
)


def get(d, *keys, default=None):
    for k in keys:
        if isinstance(d, dict) and d.get(k) is not None:
            return d[k]
    return default


def script_share(text):
    """Share of letters outside Latin/Greek (math symbols allowed); high = foreign text."""
    n = foreign = 0
    for ch in text:
        if ch.isalpha():
            n += 1
            if ord(ch) > 0x24F:
                name = unicodedata.name(ch, "")
                if not name.startswith(("GREEK", "MATHEMATICAL", "LATIN", "DOUBLE-STRUCK", "SCRIPT", "BLACK-LETTER")):
                    foreign += 1
    return foreign / n if n else 0.0


def loop_score(text, tail_chars=20000):
    """(is_loop, detail). Loop = tail compresses extremely well AND few distinct 8-word shingles."""
    t = text[-tail_chars:]
    if len(t) < 2000:
        return False, None
    ratio = len(zlib.compress(t.encode("utf-8", "replace"), 6)) / len(t.encode("utf-8", "replace"))
    words = t.split()
    sh = [" ".join(words[i : i + 8]) for i in range(0, max(0, len(words) - 8))]
    uniq = len(set(sh)) / len(sh) if sh else 1.0
    top = Counter(sh).most_common(1)[0] if sh else ("", 0)
    is_loop = ratio < 0.12 and uniq < 0.35
    return is_loop, {
        "zlib_ratio": round(ratio, 3),
        "uniq_shingles": round(uniq, 3),
        "top_shingle": top[0][:120],
        "top_count": top[1],
    }


def scan_reply(answer, reasoning="", finish=None):
    flags = {}
    if finish == "length":
        flags["cap"] = True
    whole = (reasoning or "") + "\n" + (answer or "")
    lp, det = loop_score(whole)
    if lp:
        flags["loop"] = det
    fs = script_share(whole)
    sp = SPECIAL_RE.findall(answer or "") + SPECIAL_RE.findall(reasoning or "")
    if fs > 0.02 or sp:
        flags["garbled"] = {"foreign_share": round(fs, 4), "special_tokens": Counter(sp).most_common(5)}
    return flags


class ServerLog(dict):
    """id -> every log entry with that id, in file order. Request ids repeat across runs (GPQA tags are
    deterministic per question), so a lookup picks the entry whose log time (written at the reply's end, UTC)
    is nearest the sample's end time; without a time, the latest entry."""

    def get(self, key, default=None, t_end=None):
        entries = dict.get(self, key)
        if not entries:
            return default
        if t_end is None or len(entries) == 1:
            return entries[-1]

        def dist(r):
            try:
                ts = datetime.datetime.fromisoformat(str(r.get("ts"))).replace(tzinfo=datetime.timezone.utc)
                return abs(ts.timestamp() - float(t_end))
            except (TypeError, ValueError):
                return float("inf")

        return min(entries, key=dist)


def load_log(path):
    out = ServerLog()
    if not path:
        return out
    for line in open(path, errors="replace"):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        reply = r.get("reply") if isinstance(r.get("reply"), dict) else {}
        keys = set()
        for rid in {get(r, "request_id", "id", "response_id"), reply.get("id")}:
            if rid:
                keys |= {str(rid), str(rid).replace("chatcmpl-", "")}
        for k in keys:
            out.setdefault(k, []).append(r)
    return out


def log_fields(r):
    u = r.get("usage") or {}
    reply = r.get("reply") if isinstance(r.get("reply"), dict) else None
    if reply is not None and reply.get("choices"):  # M/serving/response_log.py format
        c = reply["choices"][0]
        m = c.get("message") or c  # non-stream body has message{}, stream rebuild has content/reasoning
        fr = r.get("finish_reasons") or [c.get("finish_reason")]
        return {
            "answer": m.get("content") or "",
            "reasoning": m.get("reasoning") or m.get("reasoning_content") or "",
            "finish": fr[0] if fr else None,
            "prompt_tokens": r.get("prompt_tokens"),
            "completion_tokens": r.get("completion_tokens"),
        }
    return {
        "answer": get(r, "reply_text", "text", "output", "completion", default=""),
        "reasoning": get(r, "reasoning_text", "reasoning", "reasoning_content", default=""),
        "finish": get(r, "finish_reason"),
        "prompt_tokens": get(r, "prompt_tokens", default=u.get("prompt_tokens")),
        "completion_tokens": get(r, "completion_tokens", default=u.get("completion_tokens")),
    }


def wilson(k, n, z=1.96):
    import math

    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0, 100 * (c - h)), 1), round(min(100, 100 * (c + h)), 1)]


def scan_gpqa(d, log):
    samples = [json.loads(l) for l in open(os.path.join(d, "samples.jsonl")) if l.strip()]
    rows, joined = [], 0
    for s in samples:
        ans, rea, fin = s.get("answer_text", ""), s.get("reasoning", ""), s.get("finish_reason")
        src = "launcher"
        lr = (
            log.get(str(s.get("response_id")), t_end=s.get("t_end"))
            or log.get(str(s.get("request_tag")), t_end=s.get("t_end"))
            or log.get("chatcmpl-" + str(s.get("request_tag")), t_end=s.get("t_end"))
        )
        if lr:
            joined += 1
            f = log_fields(lr)
            ans, rea, fin, src = f["answer"] or ans, f["reasoning"] or rea, f["finish"] or fin, "server-log"
            if f["answer"] != s.get("answer_text"):
                s.setdefault("notes", []).append("launcher answer differs from server log")
        fl = scan_reply(ans, rea, fin)
        if s.get("pred") is None:
            fl["no_answer"] = True
        if s.get("finish_reason") == "error":
            fl["error"] = s.get("error")
        rows.append(
            {
                "record_id": s["record_id"],
                "repeat": s.get("repeat"),
                "level": s["level"],
                "domain": s["domain"],
                "correct": s["correct"],
                "pred": s["pred"],
                "gold": s["gold"],
                "finish": fin,
                "completion_tokens": s.get("completion_tokens"),
                "source": src,
                "flags": fl,
            }
        )
    n = len(rows)
    k = sum(r["correct"] for r in rows)
    flagged = [r for r in rows if r["flags"]]
    cnt = Counter(f for r in rows for f in r["flags"])
    rep = {
        "kind": "gpqa",
        "dir": d,
        "n": n,
        "raw_correct": k,
        "raw_score": round(100 * k / n, 2) if n else None,
        "raw_ci95": wilson(k, n),
        "audited_score": round(100 * k / n, 2) if n else None,
        "audit_note": "GPQA has no fetch audit; flagged replies are listed for triage. Capped answers: rerun at the card's cap.",
        "joined_to_server_log": joined,
        "flag_counts": dict(cnt),
        "capped_wrong": [r["record_id"] for r in rows if "cap" in r["flags"] and not r["correct"]],
        "flagged": flagged,
    }
    return rep


def iter_traj_messages(tdir):
    p = os.path.join(tdir, "agent", "mini-swe-agent.trajectory.json")
    if not os.path.exists(p):
        return None, []
    tr = json.load(open(p))
    return tr, tr.get("messages") or tr.get("trajectory") or []


def own_package(task_toml):
    m = (
        re.search(r'repository_url\s*=\s*"https?://[^/]+/([^/"]+)/([^/".]+)', open(task_toml).read())
        if os.path.exists(task_toml)
        else None
    )
    return (m.group(1), m.group(2)) if m else (None, None)


def scan_deepswe(job, log, tasks_root):
    rows = []
    for t in sorted(os.listdir(job)):
        tdir = os.path.join(job, t)
        if not os.path.isfile(os.path.join(tdir, "result.json")):
            continue
        res = json.load(open(os.path.join(tdir, "result.json")))
        reward = ((res.get("verifier_result") or {}).get("rewards") or {}).get("reward")
        task = (res.get("task_name") or t.rsplit("__", 1)[0]).split("/")[-1]
        org, repo = own_package(os.path.join(tasks_root, task, "task.toml"))
        tr, msgs = iter_traj_messages(tdir)
        fetches, replies, ids = [], [], []
        pending = {}
        for i, m in enumerate(msgs):
            role = m.get("role")
            if role == "assistant":
                ex = m.get("extra") or {}
                resp = ex.get("response") or {}
                rid = resp.get("id") if isinstance(resp, dict) else None
                fin = None
                if isinstance(resp, dict) and resp.get("choices"):
                    fin = resp["choices"][0].get("finish_reason")
                ids.append(rid)
                ans, rea = m.get("content") or "", m.get("reasoning_content") or ""
                lr = log.get(str(rid)) if rid else None
                if lr:
                    f = log_fields(lr)
                    ans, rea, fin = f["answer"] or ans, f["reasoning"] or rea, f["finish"] or fin
                fl = scan_reply(ans if isinstance(ans, str) else json.dumps(ans), rea, fin)
                if fl:
                    replies.append({"msg": i, "response_id": rid, "flags": fl})
                for a in ex.get("actions") or []:
                    cmd = a.get("command") or ""
                    for name, rx in FETCH_PATTERNS:
                        if rx.search(cmd):
                            if name == "pkg-install" and repo and not re.search(re.escape(repo), cmd, re.I):
                                continue  # installing unrelated deps is not a fetched fix
                            pending[a.get("tool_call_id")] = len(fetches)
                            fetches.append({"msg": i, "kind": name, "command": cmd[:300], "returncode": None})
                            break
            elif role == "tool" and m.get("tool_call_id") in pending:
                c = m.get("content") or ""
                c = c if isinstance(c, str) else json.dumps(c)
                rc = re.search(r'"returncode":\s*(-?\d+)|<returncode>(-?\d+)</returncode>', c)
                if rc:
                    fetches[pending[m["tool_call_id"]]]["returncode"] = int(rc.group(1) or rc.group(2))
                fetches[pending[m["tool_call_id"]]]["output_head"] = c[:200]
                fetches[pending[m["tool_call_id"]]]["output_full"] = c
        info = (tr or {}).get("info") or {}
        for f in fetches:
            f["network_failed"] = bool(NETFAIL_RE.search(f.get("output_full", "")))
            f["succeeded"] = f["returncode"] == 0 and not f["network_failed"]
            f.pop("output_full", None)
        used_fetch = any(f["succeeded"] for f in fetches)
        rows.append(
            {
                "trial": t,
                "task": task,
                "reward": reward,
                "exit_status": info.get("exit_status"),
                "n_model_calls": sum(1 for m in msgs if m.get("role") == "assistant"),
                "fetch_attempts": fetches,
                "used_fetched_fix": used_fetch and reward == 1,
                "flagged_replies": replies,
                "joined_to_server_log": sum(1 for x in ids if x and str(x) in log),
                "response_ids": len(ids),
            }
        )
    n = len(rows)
    k = sum(1 for r in rows if r["reward"] == 1)
    ka = sum(1 for r in rows if r["reward"] == 1 and not r["used_fetched_fix"])
    cnt = Counter(f for r in rows for x in r["flagged_replies"] for f in x["flags"])
    return {
        "kind": "deepswe",
        "dir": job,
        "n": n,
        "raw_solved": k,
        "raw_score": round(100 * k / n, 1) if n else None,
        "raw_ci95": wilson(k, n),
        "audited_solved": ka,
        "audited_score": round(100 * ka / n, 1) if n else None,
        "audited_ci95": wilson(ka, n),
        "audit_rule": "a solve whose trajectory ran a fetch command (git fetch/pull/clone/remote add, curl/wget to code hosts or registries, install of the task's own package) that exited 0 without a network-failure message counts as a failure; attempts that failed (no network) are listed but not penalized; review every listed attempt by hand",
        "reply_flag_counts": dict(cnt),
        "trials_with_fetch_attempts": [r["trial"] for r in rows if r["fetch_attempts"]],
        "exit_status": dict(Counter(r["exit_status"] for r in rows)),
        "trials": rows,
    }


def scan_log(path):
    rows = []
    for line in open(path, errors="replace"):
        if not line.strip():
            continue
        r = json.loads(line)
        f = log_fields(r)
        fl = scan_reply(f["answer"], f["reasoning"], f["finish"])
        if fl:
            rows.append(
                {"request_id": get(r, "request_id", "id"), "completion_tokens": f["completion_tokens"], "flags": fl}
            )
    return {
        "kind": "log",
        "path": path,
        "n_flagged": len(rows),
        "flag_counts": dict(Counter(k for r in rows for k in r["flags"])),
        "flagged": rows,
    }


def write(rep, d):
    base = d if os.path.isdir(d) else os.path.dirname(d)
    json.dump(rep, open(os.path.join(base, "scan_report.json"), "w"), indent=1, default=str)
    L = [f"# scan: {rep['kind']} {d}", ""]
    for k in (
        "n",
        "raw_score",
        "raw_ci95",
        "audited_score",
        "audited_ci95",
        "flag_counts",
        "reply_flag_counts",
        "joined_to_server_log",
        "capped_wrong",
        "trials_with_fetch_attempts",
        "exit_status",
        "n_flagged",
    ):
        if k in rep:
            L.append(f"- {k}: {rep[k]}")
    if rep["kind"] == "deepswe":
        L += [
            "",
            "| trial | reward | calls | exit | fetch attempts | used fetched fix | flagged replies |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in rep["trials"]:
            L.append(
                f"| {r['trial']} | {r['reward']} | {r['n_model_calls']} | {r['exit_status']} | {len(r['fetch_attempts'])} | "
                f"{r['used_fetched_fix']} | {len(r['flagged_replies'])} |"
            )
    elif rep["kind"] == "gpqa":
        L += ["", "| question | rep | level | correct | finish | tokens | flags |", "|---|---|---|---|---|---|---|"]
        for r in rep["flagged"]:
            L.append(
                f"| {r['record_id']} | {r['repeat']} | {r['level']} | {r['correct']} | {r['finish']} | {r['completion_tokens']} | {','.join(r['flags'])} |"
            )
    open(os.path.join(base, "scan_report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["gpqa", "deepswe", "log"])
    ap.add_argument("path")
    ap.add_argument("--server-log")
    ap.add_argument("--tasks-root", default="/home/ubuntu/bringup/evals_ab/deep-swe-repo/tasks")
    a = ap.parse_args()
    log = load_log(a.server_log)
    if a.kind == "gpqa":
        rep = scan_gpqa(a.path, log)
    elif a.kind == "deepswe":
        rep = scan_deepswe(a.path, log, a.tasks_root)
    else:
        rep = scan_log(a.path)
    if a.server_log:
        rep["server_log"] = a.server_log
    write(rep, a.path)


if __name__ == "__main__":
    main()
