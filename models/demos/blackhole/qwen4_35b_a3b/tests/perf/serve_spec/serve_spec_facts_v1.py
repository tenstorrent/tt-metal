#!/usr/bin/env python3
"""serve_spec_facts_v1.py (K-S, SERVE_SPEC_WINDOWS.md): the first-boot facts + gates of the spec server in ONE JSON, from the server log (``[qwen4-fact]`` lines of server/boot_facts.py, the round log, bind / prefix / release lines)
and the client files of the first-boot window.  Stdlib only; CPU.
  python3 -I serve_spec_facts_v1.py collect --log SERVER_LOG --marks MARKS --spec SPEC --dir RUNDIR [--boot-s N] --out FIRST_BOOT.json     exit 0 every gate PASS | 1 a gate FAILS
  python3 -I serve_spec_facts_v1.py al --log SERVER_LOG [--marks MARKS]                                                              per-phase AL table of any session (the eval window's INFO)
  python3 -I serve_spec_facts_v1.py selftest
AL of a request = tokens committed per decode round of its lane (``QWEN4_SERVER_ROUND_LOG=1``: ``round N live lanes [..] committed {lane: adv}``), bind -> release of the lane; the prefill's own token is not a round.
MARKS: lines ``<phase> <server log line count when the phase started>`` written by the window; a request belongs to the phase of its bind line."""
import argparse
import json
import os
import re
import sys
import tempfile

FACT = re.compile(r"\[qwen4-fact\] (\{.*\})\s*$")
BIND = re.compile(r"\[qwen4\] bind call=\d+ row=\d+/\d+ slot=\d+ lane=(\d+) pair=\d+ n=(\d+) digest=(\w+) round=(\d+)")
PREFIX = re.compile(r"\[qwen4\] prefix call=\d+ row=\d+/\d+ lane=(\d+) pair=\d+ n=(\d+) hit=(\d+) digest=(\w+)")
ROUND = re.compile(r"\[qwen4\] round (\d+) live lanes \[[^\]]*\] committed \{([^}]*)\}")
PAIR = re.compile(r"(\d+)\)?: (\d+)")  # numpy 2 prints {np.int64(0): 3}
RELEASE = re.compile(r"\[qwen4\] release slot=\d+ lane=(\d+) tag=")
MILESTONES = ("model_built", "drafter_built", "prefix_ready", "model_traces", "drafter_traces")
AL_HIT_MIN = 0.95  # a restored ring must not cost AL (a cold ring costs 16.9 %, G2 v4)


def parse_requests(lines):
    """-> [dict(lane, n, hit, digest, line, rounds, committed, adv, al)] in bind order."""
    cur, out = {}, []
    for i, L in enumerate(lines, 1):
        if m := BIND.search(L):
            r = dict(lane=int(m[1]), n=int(m[2]), hit=0, digest=m[3], line=i, rounds=0, committed=0, adv=[])
            cur[r["lane"]] = r
            out.append(r)
        elif m := PREFIX.search(L):
            if int(m[1]) in cur and cur[int(m[1])]["digest"] == m[4]:
                cur[int(m[1])]["hit"] = int(m[3])
        elif m := ROUND.search(L):
            for lane, adv in PAIR.findall(m[2]):
                r = cur.get(int(lane))
                if r is not None:
                    r["rounds"] += 1
                    r["committed"] += int(adv)
                    r["adv"].append(int(adv))
        elif m := RELEASE.search(L):
            cur.pop(int(m[1]), None)
    for r in out:
        r["al"] = round(r["committed"] / r["rounds"], 4) if r["rounds"] else None
    return out


def by_phase(reqs, marks):
    names = sorted(marks, key=marks.get)
    out = {n: [] for n in names}
    for r in reqs:
        ph = [n for n in names if marks[n] <= r["line"]]
        if ph:
            out[ph[-1]].append(r)
    return out


def read_marks(path):
    return {n: int(v) for n, v in (x.split() for x in open(path) if x.strip())} if path and os.path.exists(path) else {}


def phase_al(rs):
    t, n = sum(r["committed"] for r in rs), sum(r["rounds"] for r in rs)
    return dict(requests=len(rs), rounds=n, tokens=t, al=round(t / n, 4) if n else None)


def common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def chip(w, kind, key, banks):
    return w[kind][key] * banks


def facts_block(lines, gen):
    fs = [json.loads(m[1]) for L in lines if (m := FACT.search(L))]
    last = {}
    for f in fs:
        last[f["what"]] = f
    binds = [f for f in fs if f["what"].startswith("after bind")]
    out = dict(milestones={k: (k in last) for k in MILESTONES}, bind_notes=len(binds))
    if not all(out["milestones"].values()):
        return out
    mb, db, pr, mt, dt = (last[k] for k in MILESTONES)
    banks = mb["DRAM"]["banks"]
    pred = gen.get("usage", {})
    out.update(
        pool=dict(
            layers=mb.get("pool_layers"), pages=mb.get("pages"), expected_layers=10, expected_pages=gen.get("pages")
        ),
        banks=banks,
        dram_per_chip={
            "total": chip(mb, "DRAM", "per_bank", banks),
            "allocated_after_model": chip(mb, "DRAM", "allocated", banks),
            "drafter_resident_bytes": chip(db, "DRAM", "allocated", banks) - chip(mb, "DRAM", "allocated", banks),
            "drafter_resident_predicted": pred.get("draft"),
            "record_arena_bytes": chip(pr, "DRAM", "allocated", banks) - chip(db, "DRAM", "allocated", banks),
            "record_arena_predicted": (pred.get("arena", 0) + pred.get("ring_arena", 0)) or None,
            "allocated_after_drafter_traces": chip(dt, "DRAM", "allocated", banks),
            "free_after_drafter_traces": chip(dt, "DRAM", "free", banks),
            "min_free_seen": min([chip(f, "DRAM", "free", banks) for f in [pr, mt, dt, *binds]]),
        },
        budget=pr.get("budget"),
        trace=dict(
            configured_bytes=gen.get("trace_mb", 0) << 20,
            per_bank_total=mt["TRACE"].get("per_bank"),
            after_model_per_bank=mt["TRACE"].get("allocated"),
            after_drafter_per_bank=dt["TRACE"].get("allocated"),
            after_model_bytes_per_chip=chip(mt, "TRACE", "allocated", banks) if "allocated" in mt["TRACE"] else None,
            after_drafter_bytes_per_chip=chip(dt, "TRACE", "allocated", banks) if "allocated" in dt["TRACE"] else None,
            drafter_traces_bytes_per_chip=(dt["TRACE"]["allocated"] - mt["TRACE"]["allocated"]) * banks
            if "allocated" in dt["TRACE"]
            else None,
            used_frac_after_drafter=round(dt["TRACE"]["allocated"] / dt["TRACE"]["per_bank"], 4)
            if dt["TRACE"].get("per_bank")
            else None,
        ),
    )
    return out


def gate(g, gid, ok, msg):
    g.append(dict(id=gid, ok=bool(ok), msg=msg))


def collect(a):
    lines = open(a.log, errors="replace").read().splitlines()
    marks, gen = (
        read_marks(a.marks),
        json.load(open(a.spec + ".gen.json")) if os.path.exists(a.spec + ".gen.json") else {},
    )
    ph = by_phase(parse_requests(lines), marks)
    cl = {
        n: json.load(open(f"{a.dir}/{f}"))
        for n, f in (("text4", "client_text4.json"), ("prefix", "client_prefix.json"), ("image", "eval_smoke.json"))
        if os.path.exists(f"{a.dir}/{f}")
    }
    fb, g = facts_block(lines, gen), []
    gate(g, "G1", all(fb["milestones"].values()) and fb.get("pool", {}).get("layers") == 10 and fb["pool"]["pages"] == gen.get("pages", fb["pool"]["pages"]),
         f"facts {fb['milestones']}, pool layers {fb.get('pool', {}).get('layers')} (expect 10), pages {fb.get('pool', {}).get('pages')} (spec {gen.get('pages')})")  # fmt: skip
    gate(
        g,
        "G2",
        len(cl) == 3 and all(c["verdict"] == "PASS" for c in cl.values()),
        f"non-empty answers: {[(n, c['verdict']) for n, c in cl.items()]} (text4 4 requests, prefix 2, image smoke 5)",
    )
    t4 = ph.get("text4", [])
    gate(
        g,
        "G3",
        len(t4) == 4 and all(r["al"] and r["al"] > 1 for r in t4),
        f"AL > 1 on the 4 text requests: {[r['al'] for r in t4]} (rounds {[r['rounds'] for r in t4]})",
    )
    pf = ph.get("prefix", [])
    cold, hit = (pf + [None, None])[:2]
    gate(g, "G4", len(pf) == 2 and cold["hit"] == 0 and hit["hit"] > 0, f"prefix pair: server hit tokens {[r['hit'] for r in pf]} (cold 0, second > 0); client cached_tokens {[r.get('cached_tokens') for r in cl.get('prefix', {}).get('results', [])]}")  # fmt: skip
    ratio = hit["al"] / cold["al"] if len(pf) == 2 and cold["al"] and hit["al"] else None
    gate(
        g,
        "G5",
        ratio is not None and ratio >= AL_HIT_MIN,
        f"AL cache-hit vs cold: {hit and hit['al']} / {cold and cold['al']} = {ratio and round(ratio, 3)} (>= {AL_HIT_MIN}; a cold ring would be ~0.83)",
    )
    eq = None
    if len(pf) == 2 and len(cl.get("prefix", {}).get("results", [])) == 2:
        c0, c1 = (r["content"] for r in cl["prefix"]["results"])
        eq = dict(
            content_equal=c0 == c1,
            content_common_prefix_chars=common_prefix(c0, c1),
            adv_common_prefix_rounds=common_prefix(cold["adv"], hit["adv"]),
            adv_rounds=[len(cold["adv"]), len(hit["adv"])],
        )
    img = ph.get("image", [])
    info = dict(
        restore_equality_proxy=eq,
        image_requests=[dict(n=r["n"], al=r["al"], rounds=r["rounds"]) for r in img],
        text_al=phase_al(t4),
    )
    out = dict(spec=a.spec, boot_s=a.boot_s, facts=fb, requests={k: [{x: r[x] for x in ("lane", "n", "hit", "rounds", "committed", "al")} for r in v] for k, v in ph.items()}, info=info, gates=g,
               verdict="PASS" if all(x["ok"] for x in g) else "FAIL")  # fmt: skip
    json.dump(out, open(a.out, "w"), indent=1)
    for x in g:
        print(f"GATE {x['id']}: {'PASS' if x['ok'] else 'FAIL'}  {x['msg']}")
    d = fb.get("dram_per_chip", {})
    print(f"FACTS pool layers {fb.get('pool', {}).get('layers')} pages {fb.get('pool', {}).get('pages')} | drafter resident {d.get('drafter_resident_bytes')} B (pred {d.get('drafter_resident_predicted')}) | "
          f"records {d.get('record_arena_bytes')} B (pred {d.get('record_arena_predicted')}) | DRAM free after traces {d.get('free_after_drafter_traces')} B/chip (min seen {d.get('min_free_seen')}) | "
          f"trace after model {fb.get('trace', {}).get('after_model_bytes_per_chip')} after drafter {fb.get('trace', {}).get('after_drafter_bytes_per_chip')} of {fb.get('trace', {}).get('configured_bytes')} B")  # fmt: skip
    print(f"INFO restore-equality proxy {eq} | image AL {[r['al'] for r in img]} | text {phase_al(t4)}")
    print(f"FIRST BOOT: {out['verdict']} -> {a.out}")
    return 0 if out["verdict"] == "PASS" else 1


def al_table(a):
    lines = open(a.log, errors="replace").read().splitlines()
    reqs, marks = parse_requests(lines), read_marks(a.marks)
    if marks:
        for n, rs in by_phase(reqs, marks).items():
            print(f"AL {n}: {phase_al(rs)}")
    print(f"AL all: {phase_al(reqs)}")
    return 0


def selftest():
    def fact(what, alloc, trace, **kw):
        v = lambda al, free=None: dict(
            banks=8, per_bank=4000, allocated=al, free=4000 - al if free is None else free, largest_free=1
        )  # noqa: E731
        return f"INFO [qwen4-fact] " + json.dumps(
            dict(
                what=what,
                DRAM=v(alloc),
                TRACE=dict(banks=8, per_bank=100, allocated=trace, free=100 - trace, largest_free=1),
                **kw,
            )
        )

    log = [
        fact("model_built", 1000, 0, pool_layers=10, pages=14160),
        fact("drafter_built", 1300, 0),
        fact("prefix_ready", 1700, 0, budget=dict(headroom=5)),
        fact("model_traces", 1700, 60),
        fact("drafter_traces", 1700, 80),
    ]
    mk = (
        lambda lane, n, d: f"x adapter.py:1] [qwen4] bind call=1 row=1/1 slot=0 lane={lane} pair=0 n={n} digest={d} round=3 live_before=[]"
    )  # noqa: E731
    rnd = (
        lambda k, d: f"x adapter.py:1] [qwen4] round {k} live lanes [{', '.join(f'np.int64({l})' for l in d)}] committed {{{', '.join(f'np.int64({l}): {v}' for l, v in d.items())}}}"
    )  # noqa: E731
    rel = lambda lane: f"x adapter.py:1] [qwen4] release slot=0 lane={lane} tag=s1 round=9"  # noqa: E731
    marks = {}
    for ph in ("text4", "prefix", "image"):
        marks[ph] = len(log) + 1
        if ph == "text4":
            log += (
                [mk(l, 40, f"d{l}") for l in range(4)]
                + [rnd(k, {l: 3 for l in range(4)}) for k in range(5)]
                + [rel(l) for l in range(4)]
            )
        elif ph == "prefix":
            for i, hit in enumerate((0, 1920)):
                log += [
                    mk(0, 2000, "dp"),
                    *(
                        [f"x adapter.py:1] [qwen4] prefix call=2 row=1/1 lane=0 pair=0 n=2000 hit={hit} digest=dp"]
                        if hit
                        else []
                    ),
                    *[rnd(k, {0: 4}) for k in range(6)],
                    rel(0),
                ]
        else:
            log += [mk(0, 900, "di"), *[rnd(k, {0: 2}) for k in range(4)], rel(0)]
    d = tempfile.mkdtemp(prefix="facts_selftest_")
    open(f"{d}/log", "w").write("\n".join(log))
    open(f"{d}/marks", "w").write("".join(f"{n} {v}\n" for n, v in marks.items()))
    ok = lambda: dict(verdict="PASS")  # noqa: E731
    json.dump(ok(), open(f"{d}/client_text4.json", "w"))
    json.dump(
        dict(verdict="PASS", results=[dict(content="abc", cached_tokens=0), dict(content="abd", cached_tokens=1920)]),
        open(f"{d}/client_prefix.json", "w"),
    )
    json.dump(ok(), open(f"{d}/eval_smoke.json", "w"))
    json.dump(
        dict(pages=14160, trace_mb=1, usage=dict(draft=300 * 8, arena=100 * 8, ring_arena=300 * 8)),
        open(f"{d}/spec.json.gen.json", "w"),
    )
    ns = argparse.Namespace(
        log=f"{d}/log", marks=f"{d}/marks", spec=f"{d}/spec.json", dir=d, boot_s=1, out=f"{d}/out.json"
    )
    assert collect(ns) == 0
    o = json.load(open(ns.out))
    assert (
        o["facts"]["dram_per_chip"]["drafter_resident_bytes"] == 300 * 8
        and o["facts"]["dram_per_chip"]["record_arena_bytes"] == 400 * 8
    ), o["facts"]
    assert (
        o["facts"]["trace"]["drafter_traces_bytes_per_chip"] == 20 * 8
        and o["info"]["restore_equality_proxy"]["adv_common_prefix_rounds"] == 6
        and o["info"]["text_al"]["al"] == 3.0
    )
    log2 = [
        x for x in log if "hit=1920" not in x
    ]  # the second prefix request without its 'prefix ... hit' line = a miss: G4 must fail
    open(f"{d}/log", "w").write("\n".join(log2))
    assert collect(ns) == 1
    print("SERVE SPEC FACTS SELFTEST PASS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["collect", "al", "selftest"])
    ap.add_argument("--log")
    ap.add_argument("--marks")
    ap.add_argument("--spec")
    ap.add_argument("--dir")
    ap.add_argument("--boot-s", type=int)
    ap.add_argument("--out")
    a = ap.parse_args()
    sys.exit({"collect": collect, "al": al_table, "selftest": lambda _: selftest()}[a.mode](a) or 0)
