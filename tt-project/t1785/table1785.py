#!/usr/bin/env python3
"""table1785.py <lx|hf> [<data dir>]: the cell's rows against RULE.txt, from the files of post1785.sh.
Reads out/<A>-{ref,fl}/results.jsonl (seconds, sequence), read/pic-<A>-{ref,fl}.jsonl (read1785.py) and
read/measures-<A>-{ref,fl}.jsonl (spk1785.py). Writes read/table-<m>.md and read/verdict-<m>.json, prints the ROWS line.
No model and no device: a table over rows that exist.
"""
import json, sys
from pathlib import Path

LINE, R3LIM = 0.68, 6.0
CELL = {
    "lx": dict(A="lx-vid", arm="vid", cell="lightx2v-video-ref", anchor="refclip",
               title="LightX2V (4 forwards, as served) + first + last pictures + a video clip as reference",
               anchor_name="the reference clip's own soundtrack"),
    "hf": dict(A="hf-va", arm="va", cell="hyperflow-voice", anchor="A",
               title="HyperFlow (8 forwards, as served) + first + last pictures + voice A as reference",
               anchor_name="voice A"),
}


def rows(p):
    p = Path(p)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def seed(name):
    return int(name.rsplit("-s", 1)[-1])


def num(v):
    if isinstance(v, dict):
        for k in ("mean", "flicker", "value"):
            if k in v:
                return float(v[k])
        return float(next(x for x in v.values() if isinstance(x, (int, float))))
    return float(v)


def f(v, k=2):
    return "-" if v is None else f"{v:+.{k}f}" if k < 0 else f"{v:.{k}f}"


def sg(v, k=1):
    return "-" if v is None else f"{v:+.{k}f}"


def spread(xs):
    xs = [x for x in xs if x is not None]
    return max(xs) - min(xs) if xs else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def main(m, D="/home/smarton/fasth3/data/ref-cells-base"):
    c, D = CELL[m], Path(D)
    side = {}
    for s, L in (("cell", c["A"] + "-ref"), ("twin", c["A"] + "-fl")):
        res = {seed(r["name"]): r for r in rows(D / "out" / L / "results.jsonl") if r.get("name") and "total_s" in r and not r["name"].startswith("w")}
        pic = {seed(r["name"]): r for r in rows(D / "read" / f"pic-{L}.jsonl")}
        spk = {seed(r["name"]): r for r in rows(D / "read" / f"measures-{L}.jsonl")}
        src = "the raw frames (frames.yuv)"
        if not pic:  # no box read yet: the first read from the mp4 clips on the CPU host (cpuread1785.sh)
            pic = {seed(r["name"]): r for r in rows(D / "read" / f"cpupic-{L}.jsonl")}
        for r in pic.values():
            if "r3" not in (r.get("raw") or {}):
                my = r.get("mean_y") or {}
                a, b = my.get("0"), my.get(str(r.get("frames", 0) - 1))
                if a is not None and b is not None:
                    e = (a + b) / 2
                    r["raw"] = {"y": my, "ends": e, "r3": {k: my[k] - e for k in ("8", "24", "120") if k in my}}
                    src = "the decoded mp4 clip (first read; the read on the raw frames follows)"
        side[s] = dict(res=res, pic=pic, spk=spk, src=src)
    seeds = sorted(set(side["cell"]["res"]) | set(side["twin"]["res"]) | {42, 43, 44})

    def g(s, kind, sd, *path):
        v = side[s][kind].get(sd)
        for k in path:
            v = v.get(str(k)) if isinstance(v, dict) and str(k) in v else (v.get(k) if isinstance(v, dict) else None)
            if v is None:
                return None
        return v

    V, out = {}, []
    runs = [sd for sd in seeds if g("cell", "res", sd, "total_s") is not None]
    V["runs"] = f"{len(runs)} of 3"
    logi = [g("cell", "res", sd, "seq_len", "logical") for sd in runs]
    pad = [g("cell", "res", sd, "seq_len", "padded") for sd in runs]
    tlogi = [g("twin", "res", sd, "seq_len", "logical") for sd in seeds]
    tpad = [g("twin", "res", sd, "seq_len", "padded") for sd in seeds]
    V["used"] = bool(pad) and all(p and p > 77824 for p in pad)
    V["rows"] = dict(cell_logical=logi, cell_padded=pad, twin_logical=tlogi, twin_padded=tpad)
    a = c["anchor"]
    cs = {sd: g("cell", "spk", sd, "s", a) for sd in seeds}
    ts = {sd: g("twin", "spk", sd, "s", a) for sd in seeds}
    have = all(cs[sd] is not None for sd in seeds)
    V["voice"] = dict(anchor=c["anchor_name"], cell=cs, twin=ts,
                      held_n=sum(1 for sd in seeds if cs[sd] is not None and cs[sd] >= LINE),
                      above_twin_n=sum(1 for sd in seeds if cs[sd] is not None and ts[sd] is not None and cs[sd] > ts[sd]),
                      read=have)
    V["voice"]["holds"] = have and V["voice"]["held_n"] == 3 and V["voice"]["above_twin_n"] == 3
    V["reference_held"] = bool(V["used"] and V["voice"]["holds"])
    # B1
    b1, miss = {}, []
    for fr in (8, 24, 120):
        tw = {sd: g("twin", "pic", sd, "raw", "r3", fr) for sd in seeds}
        ce = {sd: g("cell", "pic", sd, "raw", "r3", fr) for sd in seeds}
        sp = spread(tw.values())
        b1[fr] = dict(cell=ce, twin=tw, twin_spread=sp)
        for sd in seeds:
            if ce[sd] is None:
                miss.append(f"f{fr} s{sd} unread")
            elif abs(ce[sd]) > R3LIM:
                miss.append(f"f{fr} s{sd} {ce[sd]:+.1f} outside 6.0")
            elif tw[sd] is not None and sp is not None and ce[sd] < tw[sd] - sp:
                miss.append(f"f{fr} s{sd} {ce[sd]:+.1f} under the twin's {tw[sd]:+.1f} by more than {sp:.1f}")
    V["B1"] = dict(r3=b1, miss=miss, holds=not miss)
    # B3
    tp = {sd: g("twin", "pic", sd, "last_psnr") for sd in seeds}
    cp = {sd: g("cell", "pic", sd, "last_psnr") for sd in seeds}
    sp = spread(tp.values())
    m3 = [f"s{sd} {cp[sd]:.1f} dB against {tp[sd]:.1f} dB" for sd in seeds if cp[sd] is not None and tp[sd] is not None and sp is not None and cp[sd] < tp[sd] - sp]
    V["B3"] = dict(cell_psnr=cp, twin_psnr=tp, twin_spread=sp, miss=m3, holds=not m3 and all(v is not None for v in cp.values()),
                   cell_off={sd: g("cell", "pic", sd, "last_off") for sd in seeds}, twin_off={sd: g("twin", "pic", sd, "last_off") for sd in seeds})
    # B4
    def fl(s, sd):
        v = g(s, "pic", sd, "still_flicker")
        return None if v is None else num(v)

    b4, m4 = {}, []
    tf, cf = [fl("twin", sd) for sd in seeds], [fl("cell", sd) for sd in seeds]
    b4["flicker"] = dict(cell=mean(cf), twin=mean(tf), twin_spread=spread(tf))
    if mean(cf) is not None and mean(tf) is not None and mean(cf) > mean(tf) + spread(tf):
        m4.append(f"flicker {mean(cf):.3f} against {mean(tf):.3f} (spread {spread(tf):.3f})")
    for fr in (0, 8, 24):
        td, cd = [g("twin", "pic", sd, "soft", fr) for sd in seeds], [g("cell", "pic", sd, "soft", fr) for sd in seeds]
        b4[f"detail_f{fr}"] = dict(cell=mean(cd), twin=mean(td), twin_spread=spread(td))
        if mean(cd) is not None and mean(td) is not None and mean(cd) < mean(td) - spread(td):
            m4.append(f"detail f{fr} {mean(cd):.3f} against {mean(td):.3f} (spread {spread(td):.3f})")
    V["B4"] = dict(b4, miss=m4, holds=not m4 and mean(cf) is not None)
    # B5
    ct, tt = [g("cell", "res", sd, "total_s") for sd in seeds], [g("twin", "res", sd, "total_s") for sd in seeds]
    cr, tr = [g("cell", "res", sd, "request_s") for sd in seeds], [g("twin", "res", sd, "request_s") for sd in seeds]
    sec = {}
    for s in ("cell", "twin"):
        sec[s] = {k: mean([g(s, "res", sd, "sections", k) for sd in seeds]) for k in ("encoder", "vae_encode", "denoising", "audio", "vae")}
        sec[s]["untracked"] = mean([g(s, "res", sd, "untracked_s") for sd in seeds])
    V["B5"] = dict(cell_s=ct, twin_s=tt, cell_request_s=cr, twin_request_s=tr, cell_mean=mean(ct), twin_mean=mean(tt),
                   over_twin=None if mean(ct) is None or mean(tt) is None else mean(ct) - mean(tt), sections=sec,
                   load1={s: [g(s, "res", sd, "load1_start") for sd in seeds] for s in ("cell", "twin")})
    V["wer"] = {s: {sd: g(s, "spk", sd, "wer_line") for sd in seeds} for s in ("cell", "twin")}
    V["luma"] = {s: {sd: [g(s, "pic", sd, "luma", fr) for fr in (0, 8, 24, 120)] for sd in seeds} for s in ("cell", "twin")}
    job = next((r.get("job") for r in side["cell"]["res"].values()), "?")

    # markdown
    out.append(f"## {c['cell']}: {c['title']}")
    out.append(f"Tip b5fe2096ada7 on yyz2-d30u08, job {job}, hedgehog start and last pictures, 243 frames at 1344x768, seeds 42-44; the twin is the same call with first + last only, from the same noise.")
    out.append("")
    out.append("luma lines are read on raw clips; the serving host corrects them for users")
    out.append("")
    out.append(f"R3 is read on: cell {side['cell']['src']}; twin {side['twin']['src']}.")
    out.append("")
    out.append(f"| seed | clip | rows logical / padded | likeness to {c['anchor_name']} (line 0.68) | likeness to voice A / voice B | WER of the line | R3 f8 / f24 / f120 (raw frames) | luma against the start picture f0 / f8 / f24 / f120 | last frame: luma diff, PSNR | still flicker | detail f0 / f8 / f24 | device s | request s |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for sd in seeds:
        for s in ("twin", "cell"):
            if g(s, "res", sd, "total_s") is None and g(s, "pic", sd, "frames") is None:
                out.append(f"| {sd} | {s} | no clip | | | | | | | | | | |")
                continue
            r3 = " / ".join(sg(g(s, "pic", sd, "raw", "r3", fr)) for fr in (8, 24, 120))
            lu = " / ".join(sg(g(s, "pic", sd, "luma", fr)) for fr in (0, 8, 24, 120))
            de = " / ".join(f(g(s, "pic", sd, "soft", fr)) for fr in (0, 8, 24))
            w = g(s, "spk", sd, "wer_line")
            out.append(f"| {sd} | {s} | {g(s, 'res', sd, 'seq_len', 'logical')} / {g(s, 'res', sd, 'seq_len', 'padded')} | {f(g(s, 'spk', sd, 's', a), 3)} | "
                       f"{f(g(s, 'spk', sd, 's', 'A'), 3)} / {f(g(s, 'spk', sd, 's', 'B'), 3)} | {f(w)} | {r3} | {lu} | "
                       f"{sg(g(s, 'pic', sd, 'last_off'))}, {f(g(s, 'pic', sd, 'last_psnr'), 1)} dB | {f(fl(s, sd), 3)} | {de} | "
                       f"{f(g(s, 'res', sd, 'total_s'))} | {f(g(s, 'res', sd, 'request_s'))} |")
    out.append("")
    vo = V["voice"]
    out.append(f"- Runs: {V['runs']}.")
    out.append(f"- Reference used: {'yes' if V['used'] else 'NO'} (cell {pad[0] if pad else '-'} padded rows against the twin's {tpad[0]}).")
    out.append(f"- Voice held (line 0.68, and above the twin on each seed): {'HOLDS' if vo['holds'] else ('not read' if not vo['read'] else 'MISS')}: at or over the line on {vo['held_n']} of 3, above the twin on {vo['above_twin_n']} of 3.")
    out.append(f"- B1 brightness on raw frames (R3 within 6.0 and not under the twin by more than the twins' spread): {'HOLDS' if V['B1']['holds'] else 'MISS: ' + '; '.join(miss)}.")
    out.append(f"- B3 last frame: {'HOLDS' if V['B3']['holds'] else 'MISS: ' + '; '.join(m3) if m3 else 'not read'} (twins' PSNR spread {f(sp, 1)} dB).")
    out.append(f"- B4 flicker and detail: {'HOLDS' if V['B4']['holds'] else 'MISS: ' + '; '.join(m4)} (flicker cell {f(b4['flicker']['cell'], 3)} against twin {f(b4['flicker']['twin'], 3)}).")
    b5 = V["B5"]
    out.append(f"- B5 seconds (steady clips, device): cell {f(b5['cell_mean'])} s against twin {f(b5['twin_mean'])} s, {sg(b5['over_twin'], 2)} s; request (with the reference's decode on the host): cell {f(mean(cr))} s against {f(mean(tr))} s.")
    out.append("- Stage split, mean of the three clips (s): " + "; ".join(
        f"{s}: text encode {f(sec[s]['encoder'], 3)}, picture/reference VAE encode {f(sec[s]['vae_encode'], 3)}, denoise {f(sec[s]['denoising'], 3)}, sound decode {f(sec[s]['audio'], 3)}, VAE decode {f(sec[s]['vae'], 3)}, untracked {f(sec[s]['untracked'], 3)}"
        for s in ("cell", "twin")) + f". Host load (1 min) at the clips' start: cell {', '.join(f(x, 1) for x in b5['load1']['cell'])}; twin {', '.join(f(x, 1) for x in b5['load1']['twin'])}.")
    (D / "read" / f"table-{m}.md").write_text("\n".join(out) + "\n")
    (D / "read" / f"verdict-{m}.json").write_text(json.dumps(V, indent=1, default=str) + "\n")

    def per(fn):
        return "/".join(fn(sd) for sd in seeds)

    print(f"ROWS ref cells base: {c['cell']}: {'runs' if len(runs) == 3 else 'fails'} ({V['runs']}); "
          f"reference held {vo['held_n']} of 3 (likeness to {c['anchor_name']} {per(lambda sd: f(cs[sd], 3))} against twin {per(lambda sd: f(ts[sd], 3))}; rows {pad[0] if pad else '-'} against {tpad[0]}); "
          f"R3 f8/f24/f120 per seed {'; '.join('s%d %s' % (sd, '/'.join(sg(b1[fr]['cell'][sd]) for fr in (8, 24, 120))) for sd in seeds)} "
          f"against twin {'; '.join('s%d %s' % (sd, '/'.join(sg(b1[fr]['twin'][sd]) for fr in (8, 24, 120))) for sd in seeds)}; "
          f"luma against the start picture f0/f8/f24/f120 {'; '.join('s%d %s' % (sd, '/'.join(sg(x) for x in V['luma']['cell'][sd])) for sd in seeds)} "
          f"(twin {'; '.join('s%d %s' % (sd, '/'.join(sg(x) for x in V['luma']['twin'][sd])) for sd in seeds)}); "
          f"last frame PSNR {per(lambda sd: f(cp[sd], 1))} dB (twin {per(lambda sd: f(tp[sd], 1))}); "
          f"flicker {f(b4['flicker']['cell'], 3)} (twin {f(b4['flicker']['twin'], 3)}); "
          f"detail f0/f8/f24 {'/'.join(f(b4['detail_f%d' % fr]['cell']) for fr in (0, 8, 24))} (twin {'/'.join(f(b4['detail_f%d' % fr]['twin']) for fr in (0, 8, 24))}); "
          f"seconds {f(b5['cell_mean'])} against twin {f(b5['twin_mean'])} ({sg(b5['over_twin'], 2)} s)")
    print("VERDICT", json.dumps({k: V[k] if not isinstance(V[k], dict) else {a2: b2 for a2, b2 in V[k].items() if a2 in ("holds", "miss", "held_n", "above_twin_n", "read")} for k in ("runs", "used", "voice", "reference_held", "B1", "B3", "B4")}))


if __name__ == "__main__":
    main(*sys.argv[1:])
