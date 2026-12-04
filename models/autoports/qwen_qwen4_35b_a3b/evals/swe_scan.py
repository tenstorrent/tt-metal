#!/usr/bin/env python3
"""Scan replies for problems: cut at the output cap, garbled/foreign text, stray tokens, loops.

  swe_scan.py --swe <run_dir>          mini-SWE-agent trajectories under <run_dir>/agent/*/*.traj.json
  swe_scan.py --gpqa <result_dir>      replies.jsonl from gpqa_eval.py
Writes scan.json next to the input and prints a table. A reply cut at the cap is only a flag, not a verdict;
a loop needs repetition. Small fresh-context reviewers can take the flagged items from scan.json.
"""
import argparse
import collections
import glob
import json
import os
import re

STRAY = re.compile(r"<\|[A-Za-z_0-9]+\|>|</?think>|</?tool_call>|<tool_response>|\[PAD\d*\]|<unk>|�")
FOREIGN = re.compile(r"[Ѐ-ӿ֐-ۿऀ-෿฀-๿぀-ヿ一-鿿가-힯]")


def scan_text(text, reasoning=""):
    out = []
    for name, t in (("content", text or ""), ("reasoning", reasoning or "")):
        if not t:
            continue
        m = STRAY.findall(t)
        if m and not (name == "reasoning" and set(m) <= {"</think>", "<think>"}):
            out.append(("stray_token", name, collections.Counter(m).most_common(3)))
        f = FOREIGN.findall(t)
        if len(f) > 20 and len(f) / max(1, len(t)) > 0.02:
            out.append(("foreign_text", name, "%d chars (%.1f%%)" % (len(f), 100 * len(f) / len(t))))
        # loops: a normalized line (or 8-word shingle) repeated many times
        lines = [l.strip() for l in t.split("\n") if len(l.strip()) > 20]
        if lines:
            l, c = collections.Counter(lines).most_common(1)[0]
            if c >= 15:
                out.append(("loop_line", name, "%dx %r" % (c, l[:80])))
        w = t.split()
        if len(w) > 400:
            sh = collections.Counter(" ".join(w[i : i + 10]) for i in range(0, len(w) - 10, 5))
            s, c = sh.most_common(1)[0]
            if c >= 30 and c / max(1, len(w) / 5) > 0.2:
                out.append(("loop_ngram", name, "%dx %r" % (c, s[:80])))
        # tail repetition: last 200 chars repeated 5+ times in the last 4000 chars
        tail = t[-4000:]
        if len(t) > 2000 and tail.count(t[-100:]) >= 5:
            out.append(("loop_tail", name, repr(t[-100:])))
    return out


def scan_swe(run):
    res = {}
    for p in sorted(glob.glob(os.path.join(run, "agent", "*", "*.traj.json"))):
        d = json.load(open(p))
        iid = os.path.basename(p)[: -len(".traj.json")]
        flags = []
        cmds = []
        ncut = 0
        nasst = 0
        ctoks = 0
        for i, m in enumerate(d["messages"]):
            if m["role"] != "assistant":
                continue
            nasst += 1
            r = (m.get("extra") or {}).get("response") or {}
            ch = (r.get("choices") or [{}])[0]
            if ch.get("finish_reason") == "length":
                ncut += 1
                flags.append(("cut_at_cap", i, ""))
            ctoks += (r.get("usage") or {}).get("completion_tokens") or 0
            msg = ch.get("message") or {}
            for f in scan_text(msg.get("content") or "", msg.get("reasoning_content") or msg.get("reasoning") or ""):
                flags.append((f[0], i, "%s %s" % (f[1], f[2])))
            for a in (m.get("extra") or {}).get("actions") or []:
                cmds.append(a.get("command", ""))
        c = collections.Counter(cmds)
        if c and c.most_common(1)[0][1] >= 8 and len(c.most_common(1)[0][0]) > 15:
            flags.append(("repeated_command", -1, "%dx %r" % (c.most_common(1)[0][1], c.most_common(1)[0][0][:80])))
        run_ = 0
        mx = 0
        prev = None
        for x in cmds:
            run_ = run_ + 1 if x == prev else 1
            prev = x
            mx = max(mx, run_)
        if mx >= 4:
            flags.append(("consecutive_same_command", -1, "%dx" % mx))
        info = d.get("info", {})
        res[iid] = dict(
            exit_status=info.get("exit_status"),
            calls=nasst,
            completion_tokens=ctoks,
            cut=ncut,
            submission_len=len(info.get("submission") or ""),
            flags=flags,
        )
    return res


def scan_gpqa(rd):
    res = {}
    for l in open(os.path.join(rd, "replies.jsonl")):
        r = json.loads(l)
        fl = []
        if r["finish_reason"] == "length":
            fl.append(("cut_at_cap", 0, "completion_tokens=%s" % (r.get("usage") or {}).get("completion_tokens")))
        if r.get("error"):
            fl.append(("request_error", 0, r["error"][:200]))
        if r["pred"] is None and r["finish_reason"] == "stop":
            fl.append(("no_answer_found", 0, r["content"][-150:]))
        for f in scan_text(r["content"], r["reasoning"]):
            fl.append((f[0], 0, "%s %s" % (f[1], f[2])))
        if fl:
            res[r["record_id"] + ("#" + r["response_id"] if r.get("response_id") else "")] = dict(
                flags=fl, correct=r["correct"]
            )
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--swe")
    ap.add_argument("--gpqa")
    a = ap.parse_args()
    if a.swe:
        res = scan_swe(a.swe)
        path = os.path.join(a.swe, "scan.json")
    else:
        res = scan_gpqa(a.gpqa)
        path = os.path.join(a.gpqa, "scan.json")
    json.dump(res, open(path, "w"), indent=1)
    cnt = collections.Counter(f[0] for v in res.values() for f in v["flags"])
    print("items flagged: %d; by kind: %s -> %s" % (sum(1 for v in res.values() if v["flags"]), dict(cnt), path))
    for k, v in res.items():
        if v["flags"]:
            print(" ", k, v.get("exit_status", ""), [(f[0], f[2][:60]) for f in v["flags"][:3]])
