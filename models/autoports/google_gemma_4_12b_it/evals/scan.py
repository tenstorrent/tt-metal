#!/usr/bin/env python3
"""Scan saved replies for serving faults: capped answers, garbled/foreign text, repetition loops, stray tokens.

  python scan.py DIR_OR_JSONL [--kind gpqa|aime|mmlupro|mmmlu|lcb|bbeh|swe|tau2] [--json out.json]

gpqa: DIR/replies.jsonl from gpqa.py; aime, mmlupro, mmmlu: the same format from aime.py, mmlupro.py, mmmlu.py (ids
get '#repeat'; mmmlu skips the foreign-script check, its answers are in 14 languages); lcb: the same format from
lcb.py ('unparsed_answer' = no fenced code block; 'correct' is the sandbox grade from DIR/grades.jsonl when present); bbeh: the same format from bbeh.py
('no_answer_prefix' = none of the official grader's four 'The answer is' prefixes in the visible answer; the official
grader then compares the answer's first line). swe: a mini-SWE-agent output dir (*.traj.json). tau2: a tau2 results.json.
A capped reply is not a loop unless it also repeats. Exit status 0 always; read the table.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
import zlib
from collections import Counter
from pathlib import Path

STRAY = re.compile(
    r"<\|?(?:turn|channel|think|tool_call|tool_response|tool|image|audio|video|bos|eos|pad|unk|mask)\|?>"
    r"|<(?:turn|channel|tool_call|tool_response|tool)\|>|<unused\d+>|\[multimodal\]|<\|\"\|>"
)
# scripts that should not appear in an English science answer (math/greek/arrows are fine)
FOREIGN = re.compile(r"[\u0400-\u04FF\u0590-\u06FF\u0900-\u0DFF\u0E00-\u0EFF\u3040-\u30FF\u3400-\u9FFF\uAC00-\uD7AF]")
REPL = "\ufffd"
BBEH_PREFIXES = ("The answer is:", "The final answer is ", "The final answer is: ", "The answer is ")  # bbeh.py


def loop_score(text: str) -> dict:
    """Repetition evidence on the tail of a text."""
    tail = text[-30000:]
    if len(tail) < 2000:
        return {"loop": False}
    ratio = len(zlib.compress(tail.encode("utf-8", "ignore"), 6)) / max(1, len(tail.encode("utf-8", "ignore")))
    lines = [l.strip() for l in tail.splitlines() if len(l.strip()) > 8]
    top_line, top_n = (Counter(lines).most_common(1) or [("", 0)])[0]
    words = tail.split()
    ngr = Counter(tuple(words[i : i + 8]) for i in range(0, max(0, len(words) - 8)))
    top_ng, ng_n = (ngr.most_common(1) or [((), 0)])[0]
    loop = ratio < 0.10 or top_n >= 12 or (ng_n >= 25 and len(words) > 0 and ng_n * 8 / len(words) > 0.5)
    return {"loop": loop, "zlib_ratio": round(ratio, 3), "top_line_repeats": top_n, "top_8gram_repeats": ng_n}


def scan_text(text: str, where: str = "content", foreign: bool = True) -> list[str]:
    flags = []
    if not text:
        return flags
    if STRAY.search(text):
        flags.append(f"stray_token[{where}]:{STRAY.search(text).group(0)}")
    n_foreign = len(FOREIGN.findall(text)) if foreign else 0
    if n_foreign and n_foreign / max(1, len(text)) > 0.02:
        flags.append(f"foreign_text[{where}]:{n_foreign / len(text):.1%}")
    if REPL in text:
        flags.append(f"replacement_char[{where}]:{text.count(REPL)}")
    nonword = sum(
        1
        for c in text[-5000:]
        # combining marks (Unicode M*: Indic vowel signs, viramas, ...) are parts of words, not odd characters
        if not (
            c.isalnum() or c.isspace() or c in ".,;:()[]{}+-=*/^_<>%'\"!?\\$|&#@~`" or unicodedata.category(c)[0] == "M"
        )
    )
    if len(text) > 500 and nonword / min(5000, len(text)) > 0.15:
        flags.append(f"garbled[{where}]:odd_chars={nonword / min(5000, len(text)):.0%}")
    ls = loop_score(text)
    if ls["loop"]:
        flags.append(f"repetition_loop[{where}]:{ls}")
    return flags


def scan_gpqa(path: Path, kind: str = "gpqa") -> list[dict]:
    p = path / "replies.jsonl" if path.is_dir() else path
    foreign = kind != "mmmlu"
    graded = {}
    if kind == "lcb" and path.is_dir() and (path / "grades.jsonl").exists():
        for line in (path / "grades.jsonl").read_text().splitlines():
            if line.strip():
                g = json.loads(line)
                graded[(g["task_id"], g["repeat"], g.get("response_id"))] = g
    out = []
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        fl = []
        if r.get("error"):
            fl.append(f"request_error:{r['error'][:80]}")
        else:
            if r.get("finish_reason") == "length":
                fl.append("capped")
            if not (r.get("content") or "").strip():
                fl.append("empty_content")
            if r.get("pred") is None and r.get("finish_reason") != "length":
                fl.append("unparsed_answer")
            vis = (r.get("content") or "").rsplit("<channel|>", 1)[-1]
            if kind == "bbeh" and r.get("finish_reason") != "length" and not any(p in vis for p in BBEH_PREFIXES):
                fl.append("no_answer_prefix")
            fl += scan_text(r.get("content") or "", "content", foreign)
            fl += scan_text(r.get("reasoning") or "", "reasoning", foreign)
        out.append(
            {
                "id": r["task_id"] if kind == "gpqa" else f"{r['task_id']}#{r.get('repeat', 0)}",
                "response_id": r.get("response_id"),
                "flags": fl,
                "finish": r.get("finish_reason"),
                "tokens": (r.get("usage") or {}).get("completion_tokens"),
                "correct": r.get("correct"),
            }
        )
        g = graded.get((r["task_id"], r.get("repeat", 0), r.get("response_id")))
        if g is not None:
            out[-1].update(correct=g["passed"], outcome=g["outcome"])
        if kind == "lcb" and not r.get("error") and r.get("pred") is not None and not r["pred"].strip():
            fl.append("empty_code_block")
    return out


def scan_swe(path: Path) -> list[dict]:
    out = []
    for tp in sorted(path.glob("**/*.traj.json")):
        t = json.loads(tp.read_text())
        fl, ntok = [], 0
        calls = 0
        for m in t.get("messages", []):
            if m.get("role") != "assistant":
                continue
            calls += 1
            resp = (m.get("extra") or {}).get("response") or {}
            ch = (resp.get("choices") or [{}])[0]
            if ch.get("finish_reason") == "length":
                fl.append("capped")
            ntok += (resp.get("usage") or {}).get("completion_tokens") or 0
            fl += scan_text(m.get("content") if isinstance(m.get("content"), str) else "", "assistant")
            fl += scan_text(m.get("reasoning_content") or m.get("reasoning") or "", "reasoning")
        info = t.get("info", {})
        out.append(
            {
                "id": t.get("instance_id") or tp.stem,
                "flags": sorted(set(fl)),
                "finish": info.get("exit_status"),
                "tokens": ntok,
                "model_calls": calls,
            }
        )
    return out


def scan_tau2(path: Path) -> list[dict]:
    p = path / "sim" / "results.json" if path.is_dir() else path
    j = json.loads(p.read_text())
    out = []
    for s in j.get("simulations", []):
        fl = []
        for m in s.get("messages", []):
            if m.get("role") == "assistant":
                raw = m.get("raw_data") or {}
                ch = (raw.get("choices") or [{}])[0]
                if ch.get("finish_reason") == "length":
                    fl.append("capped")
                fl += scan_text(m.get("content") or "", "assistant")
        out.append(
            {
                "id": f"{s.get('task_id')}#{s.get('trial')}",
                "flags": sorted(set(fl)),
                "finish": s.get("termination_reason"),
                "reward": (s.get("reward_info") or {}).get("reward"),
            }
        )
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path")
    ap.add_argument(
        "--kind", default="gpqa", choices=["gpqa", "aime", "mmlupro", "mmmlu", "lcb", "bbeh", "swe", "tau2"]
    )
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    if a.kind in ("gpqa", "aime", "mmlupro", "mmmlu", "lcb", "bbeh"):
        rows = scan_gpqa(Path(a.path), a.kind)
    else:
        rows = {"swe": scan_swe, "tau2": scan_tau2}[a.kind](Path(a.path))
    cnt = Counter(f.split("[")[0].split(":")[0] for r in rows for f in r["flags"])
    flagged = [r for r in rows if r["flags"]]
    print(f"{len(rows)} replies/trajectories, {len(flagged)} flagged; by flag: {dict(cnt)}")
    for r in flagged:
        print(f"  {r['id']}: finish={r.get('finish')} tokens={r.get('tokens')} -> {'; '.join(r['flags'])[:300]}")
    if a.json:
        Path(a.json).write_text(json.dumps({"counts": dict(cnt), "rows": rows}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
