#!/usr/bin/env python3
"""serve_spec_facts_v2.py (K-S, KS_B8_B16_SERVE.md, D-759): v1's collector for any B (v1's helpers, its facts block, its gates G1 - G5; only the lane count and the text step's names change).  Stdlib only; CPU.
  python3 -I serve_spec_facts_v2.py collect --lanes N --log SERVER_LOG --marks MARKS --spec SPEC --dir RUNDIR [--boot-s S] --out FIRST_BOOT.json     (the window's phase / client files: ``textn`` / client_textn.json)
  python3 -I serve_spec_facts_v2.py selftest
Differences from v1: G2 / G3 read the N-request ``textn`` step; G3 is 'AL > 1 on each of the N lanes' (B = 16 / W = 2: AL <= 2 per round, so > 1 says the drafter's token is accepted at all); G1 also checks the expected K from the spec's sidecar is the one booted.
At B = 16 the gate that matters is AL_hit (G5): the ring carry of 16 lanes."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import serve_spec_facts_v1 as F  # noqa: E402


def collect(a):
    lines = open(a.log, errors="replace").read().splitlines()
    marks = F.read_marks(a.marks)
    gen = json.load(open(a.spec + ".gen.json")) if os.path.exists(a.spec + ".gen.json") else {}
    ph = F.by_phase(F.parse_requests(lines), marks)
    cl = {
        n: json.load(open(f"{a.dir}/{f}"))
        for n, f in (("textn", "client_textn.json"), ("prefix", "client_prefix.json"), ("image", "eval_smoke.json"))
        if os.path.exists(f"{a.dir}/{f}")
    }
    fb, g = F.facts_block(lines, gen), []
    F.gate(g, "G1", all(fb["milestones"].values()) and fb.get("pool", {}).get("layers") == 10 and fb["pool"]["pages"] == gen.get("pages", fb["pool"]["pages"]),
           f"B={gen.get('B', '?')} K={gen.get('k', '?')}: facts {fb['milestones']}, pool layers {fb.get('pool', {}).get('layers')} (expect 10), pages {fb.get('pool', {}).get('pages')} (spec {gen.get('pages')})")  # fmt: skip
    F.gate(
        g,
        "G2",
        len(cl) == 3 and all(c["verdict"] == "PASS" for c in cl.values()),
        f"non-empty answers: {[(n, c['verdict']) for n, c in cl.items()]} (textn {a.lanes} requests, prefix 2, image smoke 5)",
    )
    tn = ph.get("textn", [])
    F.gate(
        g,
        "G3",
        len(tn) == a.lanes and all(r["al"] and r["al"] > 1 for r in tn),
        f"AL > 1 on each of the {a.lanes} text requests: {[r['al'] for r in tn]} (rounds {[r['rounds'] for r in tn]}; lanes {sorted(r['lane'] for r in tn)})",
    )
    pf = ph.get("prefix", [])
    cold, hit = (pf + [None, None])[:2]
    F.gate(
        g,
        "G4",
        len(pf) == 2 and cold["hit"] == 0 and hit["hit"] > 0,
        f"prefix pair: server hit tokens {[r['hit'] for r in pf]} (cold 0, second > 0)",
    )
    ratio = hit["al"] / cold["al"] if len(pf) == 2 and cold["al"] and hit["al"] else None
    F.gate(
        g,
        "G5",
        ratio is not None and ratio >= F.AL_HIT_MIN,
        f"AL cache-hit vs cold: {hit and hit['al']} / {cold and cold['al']} = {ratio and round(ratio, 3)} (>= {F.AL_HIT_MIN})",
    )
    img = ph.get("image", [])
    info = dict(
        text_lanes=sorted(r["lane"] for r in tn),
        image_requests=[dict(n=r["n"], al=r["al"], rounds=r["rounds"]) for r in img],
        text_al=F.phase_al(tn),
    )
    out = dict(spec=a.spec, lanes=a.lanes, boot_s=a.boot_s, facts=fb, requests={k: [{x: r[x] for x in ("lane", "n", "hit", "rounds", "committed", "al")} for r in v] for k, v in ph.items()}, info=info, gates=g,
               verdict="PASS" if all(x["ok"] for x in g) else "FAIL")  # fmt: skip
    json.dump(out, open(a.out, "w"), indent=1)
    for x in g:
        print(f"GATE {x['id']}: {'PASS' if x['ok'] else 'FAIL'}  {x['msg']}")
    d = fb.get("dram_per_chip", {})
    print(f"FACTS pool layers {fb.get('pool', {}).get('layers')} pages {fb.get('pool', {}).get('pages')} | drafter resident {d.get('drafter_resident_bytes')} B (pred {d.get('drafter_resident_predicted')}) | "
          f"records {d.get('record_arena_bytes')} B (pred {d.get('record_arena_predicted')}) | DRAM free after traces {d.get('free_after_drafter_traces')} B/chip (min seen {d.get('min_free_seen')}) | "
          f"trace after model {fb.get('trace', {}).get('after_model_bytes_per_chip')} after drafter {fb.get('trace', {}).get('after_drafter_bytes_per_chip')} of {fb.get('trace', {}).get('configured_bytes')} B")  # fmt: skip
    print(
        f"INFO image AL {[r['al'] for r in img]} | text {F.phase_al(tn)} | text lanes {info['text_lanes']} (all {a.lanes} distinct = full occupancy)"
    )
    print(f"FIRST BOOT B={a.lanes}: {out['verdict']} -> {a.out}")
    return 0 if out["verdict"] == "PASS" else 1


def selftest():
    import tempfile

    d = tempfile.mkdtemp(prefix="facts_v2_selftest_")
    lines, marks, n = [], [], 0

    def L(s):
        lines.append(s)

    for lanes in (8, 16):
        lines.clear()
        marks.clear()
        for what, f in (
            ("model_built", dict(pool_layers=10, pages=21552)),
            ("drafter_built", {}),
            ("prefix_ready", dict(budget={})),
            ("model_traces", {}),
            ("drafter_traces", {}),
        ):
            v = dict(
                what=what,
                DRAM=dict(
                    banks=8, per_bank=4 << 30, allocated=(1 << 30) * (1 + len(lines)), free=1 << 29, largest=1 << 28
                ),
                TRACE=dict(banks=8, per_bank=160 << 20, allocated=(10 << 20) * (1 + len(lines))),
                **f,
            )
            L("[qwen4-fact] " + json.dumps(v))
        marks.append(f"textn {len(lines)}")
        for u in range(lanes):
            L(f"[qwen4] bind call=1 row={u + 1}/{lanes} slot={u} lane={u} pair=0 n=40 digest=d{u} round=0")
        for k in range(4):
            L(
                f"[qwen4] round {k} live lanes {list(range(lanes))} committed {{{', '.join(f'np.int64({u}): 3' for u in range(lanes))}}}"
            )
        for u in range(lanes):
            L(f"[qwen4] release slot={u} lane={u} tag=x")
        marks.append(f"prefix {len(lines)}")
        L("[qwen4] bind call=2 row=1/1 slot=0 lane=0 pair=0 n=2000 digest=pp round=4")
        L("[qwen4] prefix call=2 row=1/1 lane=0 pair=0 n=2000 hit=0 digest=pp")
        L("[qwen4] round 5 live lanes [0] committed {np.int64(0): 3}")
        L("[qwen4] release slot=0 lane=0 tag=x")
        L("[qwen4] bind call=3 row=1/1 slot=0 lane=0 pair=0 n=2000 digest=pp round=6")
        L("[qwen4] prefix call=3 row=1/1 lane=0 pair=0 n=2000 hit=1920 digest=pp")
        L("[qwen4] round 7 live lanes [0] committed {np.int64(0): 3}")
        L("[qwen4] release slot=0 lane=0 tag=x")
        marks.append(f"image {len(lines)}")
        open(f"{d}/s.log", "w").write("\n".join(lines))
        open(f"{d}/m.txt", "w").write("\n".join(marks))
        ok = dict(verdict="PASS", results=[dict(content="x", completion_tokens=3, status=200)] * 2)
        for f in ("client_textn.json", "client_prefix.json", "eval_smoke.json"):
            json.dump(ok, open(f"{d}/{f}", "w"))
        json.dump(dict(pages=21552, B=lanes, k=3), open(f"{d}/spec.json.gen.json", "w"))
        a = argparse.Namespace(
            lanes=lanes,
            log=f"{d}/s.log",
            marks=f"{d}/m.txt",
            spec=f"{d}/spec.json",
            dir=d,
            boot_s=1,
            out=f"{d}/fb.json",
        )
        assert collect(a) == 0, lanes
        n += 1
    print(f"FACTS V2 SELFTEST PASS ({n} geometries)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["collect", "selftest"])
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--log")
    ap.add_argument("--marks")
    ap.add_argument("--spec")
    ap.add_argument("--dir")
    ap.add_argument("--boot-s", type=float, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    sys.exit(selftest() if a.mode == "selftest" else collect(a))
