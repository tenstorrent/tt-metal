#!/usr/bin/env python3
"""cliff_cells_v1.py (D-804/D-805 k7 round-time cliff cell): drive ONE cell against a running v19 window and score it from the server log's 'wide step raw' lines.
  cliff_cells_v1.py --log LOG --out RES.jsonl --cell NAME --quota A,B [--depth-chars N] [--rounds R]
Sends N sequential /v1/completions (greedy, ignore_eos, stream, huge max_tokens, unique prompt per request: no prefix hits).  Admission is by slot: slot s -> pair s%2 (lane 0,4,2,6,..), so request i lands on pair i%2;
the surplus requests of a pair (quota < what the alternation gave) are aborted (socket closed) right after they bound.  When the quota is live, waits for R raw rounds with exactly that (n, pair split), then aborts everything.
Stdlib only; run nice 19 on cpus 4-7,12-15."""
import argparse
import glob
import http.client
import json
import re
import statistics
import threading
import time

MODEL = "Qwen/Qwen4-35B-A3B"


def corpus():
    root = "/home/ttuser/ssinghal/main/tt-metal"
    txt = []
    for f in sorted(glob.glob(root + "/tech_reports/**/*.md", recursive=True)) + sorted(
        glob.glob(root + "/docs/**/*.rst", recursive=True)
    ):
        try:
            txt.append(open(f, errors="ignore").read())
        except OSError:
            pass
    return "\n".join(txt)


def nlines(p):
    with open(p, "rb") as f:
        return sum(1 for _ in f)


def newlines(p, a):
    with open(p, "rb") as f:
        for i, ln in enumerate(f):
            if i >= a:
                yield i, ln.decode("utf8", "replace")


class Req:
    def __init__(self, host, prompt):
        self.c = http.client.HTTPConnection(host, 8000, timeout=3600)
        body = dict(model=MODEL, prompt=prompt, max_tokens=60000, temperature=0, ignore_eos=True, stream=True)
        self.c.request("POST", "/v1/completions", json.dumps(body), {"Content-Type": "application/json"})
        self.r = self.c.getresponse()
        self.status, self.toks, self.first, self.done, self.err = self.r.status, 0, threading.Event(), False, ""
        threading.Thread(target=self.drain, daemon=True).start()

    def drain(self):
        try:
            for ln in self.r:
                if ln.startswith(b"data:") and b"[DONE]" not in ln:
                    self.toks += 1
                    self.first.set()
        except Exception as e:  # closed by abort
            self.err = repr(e)
        self.done = True

    def abort(self):
        try:
            self.r.close()
            self.c.sock.shutdown(2)
            self.c.close()
        except Exception:
            pass


def score(log, a, b, n, split):
    rows = []
    pat = re.compile(r"wide step raw n=(\d+) pairs=(\d+)/(\d+) model=([\d.]+)(.*)")
    for _, ln in newlines(log, a):
        m = pat.search(ln)
        if m and int(m[1]) == n and (int(m[2]), int(m[3])) == split:
            d = {"model": float(m[4])}
            d.update({k: float(v) for k, v in re.findall(r"ph_(\w+)=([\d.]+)", m[5])})
            rows.append(d)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--quota", required=True)
    ap.add_argument("--depth-chars", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=150)
    ap.add_argument("--timeout", type=int, default=1500)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    q = tuple(int(x) for x in a.quota.split(","))
    N = (
        sum(q) if a.depth_chars else min(8, 2 * max(q))
    )  # shallow: send enough that the alternation covers both quotas, abort the surplus
    if a.depth_chars:
        assert q[0] - q[1] in (0, 1), "deep cells use the natural alternation"
    cor = corpus()
    seed = int(time.time())
    reqs, kept, t0, l0, surplus = [], [0, 0], time.time(), nlines(a.log), []
    for i in range(N):
        if a.depth_chars:
            off = (seed * 7919 + i * 211003) % max(1, len(cor) - a.depth_chars)
            off = cor.find("\n", off) + 1
            p = (
                f"Document {a.cell}-{seed}-{i}.\n"
                + cor[off : off + a.depth_chars]
                + "\n\nSummarize the document above in detail."
            )
        else:
            p = f"Write a long, detailed essay number {seed}-{i} about topic {i}: the history of computing."
        before = nlines(a.log)
        r = Req(a.host, p)
        assert r.status == 200, f"status {r.status}"
        if not r.first.wait(a.timeout):
            raise SystemExit("no first token")
        time.sleep(1.5)
        bind = [
            m
            for _, ln in newlines(a.log, before)
            for m in re.findall(r"bind call=\d+ row=\S+ slot=(\d+) lane=(\d+) pair=(\d+)", ln)
        ]
        slot, lane, pair = (int(x) for x in bind[-1]) if bind else (-1, -1, i % 2)
        r.lane, r.pair = lane, pair
        if kept[pair] < q[pair]:
            kept[pair] += 1
            reqs.append(r)
        else:
            surplus.append(
                r
            )  # aborted only after every request bound: an early abort frees its slot and the next request would take it again
        print(
            f"[{a.cell}] req {i} slot {slot} lane {lane} pair {pair} {'KEEP' if r in reqs else 'abort-later'} t={time.time()-t0:.0f}s",
            flush=True,
        )
    for r in surplus:
        r.abort()
    assert tuple(kept) == q, f"quota {q} not reached: kept {kept}"
    time.sleep(4)  # aborts reach the server; the set settles
    n, split = sum(q), q
    s0 = nlines(a.log)
    t1 = time.time()
    got = 0
    while time.time() - t1 < a.timeout:
        time.sleep(3)
        got = len(score(a.log, s0, None, n, split))
        if got >= a.rounds:
            break
    s1 = nlines(a.log)
    rows = score(a.log, s0, s1, n, split)
    sets = {}
    for _, ln in newlines(a.log, s0):
        m = re.search(r"round \d+ live lanes (\[[\d, ]*\])", ln)
        if m:
            sets[m[1]] = sets.get(m[1], 0) + 1
    toks = [r.toks for r in reqs]
    for r in reqs:
        r.abort()
    med = lambda k: round(statistics.median(x[k] for x in rows if k in x), 2) if rows else None
    keys = sorted({k for x in rows for k in x})
    res = dict(
        cell=a.cell,
        quota=q,
        n=n,
        depth_chars=a.depth_chars,
        rounds=len(rows),
        log_lines=[s0, s1],
        live_sets=sets,
        tokens_streamed=toks,
        median={k: med(k) for k in keys},
        p10_p90_model=[
            round(sorted(x["model"] for x in rows)[len(rows) // 10], 2),
            round(sorted(x["model"] for x in rows)[-1 - len(rows) // 10], 2),
        ]
        if rows
        else None,
    )
    open(a.out, "a").write(json.dumps(res) + "\n")
    print("RESULT", json.dumps(res), flush=True)
    # idle: no log growth for 4 s
    last, t = nlines(a.log), time.time()
    while time.time() - t < 120:
        time.sleep(2)
        c = nlines(a.log)
        if c == last and time.time() - t > 6:
            break
        if c != last:
            last, t = c, time.time()
    time.sleep(2)


if __name__ == "__main__":
    main()
