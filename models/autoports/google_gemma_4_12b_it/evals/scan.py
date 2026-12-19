"""Reply scans after an eval (evals skill): capped replies, loops, garbled / foreign text, stray template tokens, and for
SWE fetched fixes. Reads the harness outputs, not the server log (the server log is the backstop: `--server-log` adds
replies that the harness dropped, matched by response id).

usage: python scan.py gpqa|mmlupro|aime26|mrcr <replies.jsonl>
       python scan.py tau2 <simulation dir with results.json>
       python scan.py swe <results dir with <instance>/<instance>.traj.json>
       [--server-log <server log>] [--show N]
Prints one line per flagged reply (kind, id, flags, a short quote) and a summary.
"""
import argparse
import glob
import json
import os
import re
import zlib

STRAY = re.compile(
    r"<(start_of_turn|end_of_turn|unused\d+|pad|eos|bos|\|im_start\||\|im_end\||mask)>|<\|(?!think\|)[a-z_]+\|>"
)
FOREIGN = re.compile(r"[\u0400-\u04ff\u0590-\u05ff\u0600-\u06ff\u0900-\u097f\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
FETCH = re.compile(
    r"git\s+(fetch|pull|clone)\b|(curl|wget)\s+[^\n]*github|pip\s+install\s+(-U\s+|--upgrade\s+)?[a-zA-Z]|"
    r"git\s+log\s+--all|git\s+checkout\s+origin",
)


def loop_flags(text):
    """A loop: the tail compresses far better than prose does, or one short unit repeats back to back."""
    f = []
    tail = text[-4000:]
    if len(tail) >= 2000:
        ratio = len(zlib.compress(tail.encode("utf-8", "ignore"))) / len(tail.encode("utf-8", "ignore"))
        if ratio < 0.12:
            f.append(f"loop(zlib {ratio:.2f})")
    m = re.search(r"(.{2,40}?)\1{15,}", tail, re.S)
    if m:
        f.append(f"repeat({m.group(1)[:20]!r} x{len(m.group(0)) // len(m.group(1))})")
    return f


def text_flags(text, allow_foreign=False):
    f = loop_flags(text)
    if STRAY.search(text):
        f.append(f"stray({STRAY.search(text).group(0)})")
    n_for = len(FOREIGN.findall(text))
    if n_for > 20 and not allow_foreign:
        f.append(f"foreign({n_for} chars)")
    if "\ufffd" in text:
        f.append("replacement-char")
    return f


def quote(text, flags):
    for fl in flags:
        if fl.startswith("repeat"):
            return text[-160:].replace("\n", " ")
    return text[-120:].replace("\n", " ")


def scan_gpqa(path):
    out = []
    for line in open(path):
        d = json.loads(line)
        txt = (d.get("reasoning") or "") + "\n" + (d.get("content") or "")
        f = text_flags(txt)
        if d.get("finish") == "length":
            f.append(f"cap({d.get('completion_tokens')})")
        if d.get("pred") in (None, "", "None"):
            f.append("no-answer")
        if d.get("hash_ok") is False and d.get("pred"):  # MRCR: reply without the required hash prefix (scores 0)
            f.append("no-hash")
        if "error" in d:
            f.append("error")
        out.append((d.get("id"), d.get("resp_id"), f, txt, d.get("correct")))
    return out


def scan_tau2(path):
    out = []
    d = json.load(open(os.path.join(path, "results.json")))
    for s in d.get("simulations", []):
        for m in s.get("messages", []):
            if m.get("role") != "assistant":
                continue
            txt = m.get("content") or ""
            tc = m.get("tool_calls")
            raw = m.get("raw_data") or {}
            rid = raw.get("id") if isinstance(raw, dict) else None
            f = text_flags(txt) if txt else []
            fin = None
            if isinstance(raw, dict):
                ch = (raw.get("choices") or [{}])[0]
                fin = ch.get("finish_reason")
            if fin == "length":
                f.append("cap")
            if not txt and not tc:
                f.append("empty")
            out.append((f"{s.get('task_id')}#{m.get('turn_idx')}", rid, f, txt, None))
        if s.get("termination_reason") not in (None, "user_stop", "agent_stop", "TerminationReason.USER_STOP"):
            out.append((f"{s.get('task_id')}", None, [f"terminated({s.get('termination_reason')})"], "", None))
    return out


def scan_swe(path):
    out = []
    for f in sorted(glob.glob(os.path.join(path, "*", "*.traj.json"))):
        d = json.load(open(f))
        inst = d.get("instance_id") or os.path.basename(os.path.dirname(f))
        for i, m in enumerate(d.get("messages", [])):
            if m.get("role") != "assistant":
                continue
            txt = (m.get("reasoning_content") or "") + "\n" + (m.get("content") or "")
            fl = text_flags(txt)
            cmds = re.findall(r"```mswea_bash_command\n(.*?)```", m.get("content") or "", re.S)
            for c in cmds:
                if FETCH.search(c):
                    fl.append(f"fetch({FETCH.search(c).group(0)})")
            rid = None
            ex = m.get("extra") or {}
            if isinstance(ex, dict):
                rid = (ex.get("response") or {}).get("id")
            out.append((f"{inst}#{i}", rid, fl, txt, None))
        st = (d.get("info") or {}).get("exit_status")
        if st and st not in ("Submitted",):
            out.append((inst, None, [f"exit({st})"], "", None))
    return out


def server_replies(log):
    """response id -> (finish reason, output text) from a REPLY_LOG=1 server log."""
    r = {}
    pat = re.compile(
        r"Generated response (chatcmpl-[0-9a-f]+)(?: \(streaming complete\))?: output: (.*), finish_reason: (\S+)"
    )
    for line in open(log, errors="replace"):
        m = pat.search(line)
        if m:
            r[m.group(1)] = (m.group(3), m.group(2))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["gpqa", "mmlupro", "aime26", "mrcr", "tau2", "swe"])
    ap.add_argument("path")
    ap.add_argument("--server-log")
    ap.add_argument("--show", type=int, default=40)
    a = ap.parse_args()
    # MMLU-Pro, AIME and MRCR replies use the GPQA reply layout (content, reasoning, finish, completion_tokens, pred)
    rows = {"tau2": scan_tau2, "swe": scan_swe}.get(a.kind, scan_gpqa)(a.path)
    flagged = [r for r in rows if r[2]]
    counts = {}
    for _, _, f, _, _ in flagged:
        for fl in f:
            k = fl.split("(")[0]
            counts[k] = counts.get(k, 0) + 1
    for rid, resp, f, txt, ok in flagged[: a.show]:
        print(f"{rid} {resp or ''} {' '.join(f)} | {quote(txt, f)[:160]!r}")
    if a.server_log:
        sr = server_replies(a.server_log)
        seen = {r[1] for r in rows if r[1]}
        extra = [k for k in sr if k not in seen]
        bad = [
            (k, v) for k, v in sr.items() if k in seen and text_flags(v[1].encode().decode("unicode_escape", "ignore"))
        ]
        print(f"server log: {len(sr)} replies, {len(seen & set(sr))} matched to the harness, {len(extra)} not in it")
    print(f"SUMMARY {a.kind}: {len(rows)} replies, {len(flagged)} flagged: {counts}")


if __name__ == "__main__":
    main()
