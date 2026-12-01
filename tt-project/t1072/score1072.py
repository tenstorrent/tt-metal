#!/usr/bin/env python3
"""t1072 scorer: the low-res first-forward arms of drive_t1072.py (blx04 job labels l10, l4) beside their controls.
  harness/bin/fasth3-cpu $PY -I t1072/score1072.py export    lossless export of every kept clip; the playable clips copied
  ... measure [whole,shimmer,sound,kept,first,win]           the per-clip measures (measures.jsonl); a rerun resumes
  ... lists                                                  bg-pairs.txt and vbench.list
  ... bg                                                     tt-project/t990/bgstab.py on bg-pairs.txt
  ... pairs | sheets | looks                                 labelled pairs (control left, arm right); stills for the look
  ... judge | brief                                          RULE.txt applied: verdict.json, TABLE.txt, index.html
The stages are task 1066's (tt-project/t1066/score1066.py, loaded as a library and pointed at this task's folders):
only the lists, the rule and the page are this task's.
export: x264 qp 0 (lossless) of the driver's raw yuv420p frames, no sharpen, no scaling: the one export every measure
reads. The playable clips and pairs are the driver's own mp4 (the /v1 export: x264 ultrafast crf 20, no sharpen).
Rule: /home/smarton/fasth3/private/streaming/lowres-frames/RULE.txt (written 20:30 PST 11-30 before any clip of this
task was opened; applied as written). Windows: task 1066's windows.json (placed before any number was read).
The look (rule parts 8 and 9): look.json beside this file, {"<arm>": {"note": "...", "miss": "..." or null}}.
Writes only under /home/smarton/fasth3/private/streaming/lowres-frames and /home/smarton/fasth3/data/t1072."""
import html
import importlib.util
import json
import os
import re
import subprocess
import sys
import time

if not sys.flags.isolated:  # other people's tools are run below: never with the caller's PYTHON* settings on the path
    os.execv(sys.executable, [sys.executable, "-I", *sys.argv])
sys.dont_write_bytecode = True
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("score1066", HERE.parent / "t1066" / "score1066.py")
s = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s)

SHA = "a94dc9484370"
DATA = Path("/home/smarton/fasth3/data/t1072")
EXP = DATA / "exports"
DEST = Path(os.environ.get("T1072_DEST") or "/home/smarton/fasth3/private/streaming/lowres-frames")
RULE = Path("/home/smarton/fasth3/private/streaming/lowres-frames/RULE.txt")
VBLIST = DATA / "vbench.list"
DENSE1066 = Path("/home/smarton/fasth3/data/t1066/exports")  # fl8-dense-<case>-<seed>.mp4: the 10 s background reference
ARMS = {"lr1": "1 low-res forward, Sol Lddd", "lr1c": "1 low-res forward counted as a Sol step, Sol Ldds",
        "lr2": "2 low-res forwards, Sol LLdd", "lr2c": "2 low-res forwards counted as Sol steps, Sol LLds"}  # fmt: skip
LENGTHS = ("10s", "4s")
CONTROL = {f"fl4-{a}-{n}": f"fl4-ctl-{n}" for n in LENGTHS for a in ARMS}
TEXT = {f"fl4-ctl-{n}": f"start+last frame, 4 forwards, Sol ddds, {n[:-1]} s (control)" for n in LENGTHS}
TEXT.update({f"fl4-{a}-{n}": f"start+last frame, {n[:-1]} s, {t}" for n in LENGTHS for a, t in ARMS.items()})
fm, mean, pct, rows, now = s.fm, s.mean, s.pct, s.rows, s.now


def hold():
    """Wait while a timing job of this task holds the device: no CPU batch beside a timed clip."""
    while True:
        p = subprocess.run(["tt-device-mcp", "status"], capture_output=True, text=True, timeout=60)
        if not any(" running " in x and "/t1072/run1072.sh" in x for x in p.stdout.splitlines()):
            return
        time.sleep(20)


for _k, _v in dict(SHA=SHA, DATA=DATA, EXP=EXP, DEST=DEST, VBLIST=VBLIST, LABELS=("l10", "l4"), CONTROL=CONTROL,
                   TEXT=TEXT, hold=hold).items():  # fmt: skip
    setattr(s, _k, _v)


def bgref(r, recs):
    """The background reference of a clip (rule part 4): at 10 s task 1066's dense 8-forward clip of the same case,
    seed and frames; at 4 s, where no dense clip exists, this task's control (so a 4 s control has none)."""
    if r["frames"] == 243:
        return DENSE1066 / f"fl8-dense-{r['key']}.mp4"
    c = s.ctl_of(r, recs)
    return EXP / f"{c['name']}.mp4" if c else None


def lists():
    recs, bg, vb = s.records(), [], []
    (DATA / "vb").mkdir(exist_ok=True)
    for name, r in sorted(recs.items()):
        p = EXP / f"{name}.mp4"
        if not p.exists():
            continue
        vb.append(f"{p} {name} {','.join(s.DIMS)} {DATA / 'vb' / (name + '.log')}")
        ref = bgref(r, recs)
        if ref is not None and ref.exists():
            bg.append(f"{name} {ref} {p}")
    (DEST / "bg-pairs.txt").write_text("\n".join(sorted(bg, key=lambda x: x.split()[1])) + "\n")
    VBLIST.write_text("\n".join(vb) + "\n")
    print(f"lists: {len(bg)} background pairs, {len(vb)} clips for VBench", flush=True)


def judge():
    recs, have, vb = s.records(), s.measured(), s.vbench()
    bg = {x["label"]: x for x in rows(DEST / "bg" / "rows.jsonl")}
    look = json.loads((HERE / "look.json").read_text()) if (HERE / "look.json").exists() else {}
    t = subprocess.run([sys.executable, "-I", str(HERE / "table1072.py"), "json", str(DATA / "out" / SHA)], capture_output=True, text=True)  # fmt: skip
    times = {x["arm"]: x for x in json.loads(t.stdout or "{}").get("arms", [])}
    whynot = {}

    def outside(r):
        """Rule 4 on one clip: None when its pair does not count, else True when the clip is outside its reference."""
        x = bg.get(r["name"])
        if not x or not x.get("valid"):
            whynot[r["name"]] = "no background row" if r["frames"] == 243 or r["stem"] in CONTROL else "a 4 s control is the reference"
            return None
        cd, ca = x["dense"].get("cam_px", 0), x["arm"].get("cam_px", 0)
        if min(cd, ca) < 0.5 or max(cd, ca) > 3 * min(cd, ca):
            whynot[r["name"]] = f"camera under 0.5 px a frame or over 3x apart (reference {cd:.2f}, clip {ca:.2f} px)"
            return None
        return bool(x.get("ratio_own", x.get("ratio_mean", 1)) - 1 > 0.5 or x["arm"]["static_frac"] < 0.7 * x["dense"]["static_frac"])

    def split(x):
        if not x or x.get("clip_s") is None:
            return "no timing"
        return (f"clip {fm(x['clip_s'])} s = prompt and frames {fm(x['prep_s'])} + forwards {' + '.join(fm(v) for v in x['forward_s'])}"
                f" ({'/'.join(x['forward_kinds'])}) + audio {fm(x['audio_s'])} + video decode {fm(x['video_decode_s'])} + rest {fm(x['other_s'])}"
                f"; rungs {', '.join(sorted({'+'.join(map(str, v)) for v in x['rungs'].values()}))}; {x['steady_clips']} steady clips,"
                f" {x['trace_captures']} trace captures, {x['cache_misses']} cache misses")  # fmt: skip

    def clip_line(r):
        g = lambda k: have.get((r["name"], k), {})  # noqa: E731
        b = bg.get(r["name"]) or {}
        o = outside(r)
        return (f"    {r['key']}: PSNR {fm(g('first').get('psnr_db'))} dB, PCC {fm(g('first').get('pcc'), 4)}; band F window {fm(g('win').get('F'))}, whole {fm(g('whole').get('F'))};"
                f" shimmer worst tenth {fm(g('shimmer').get('shimmer_p90'), 3)}, detail {fm(g('shimmer').get('detail'))}; VBench {' '.join(fm((vb.get(r['name']) or {}).get(d), 4) for d in s.DIMS)};"
                f" {fm(g('sound').get('lufs'), 1)} LUFS, peak {fm(g('sound').get('true_peak_dbfs'), 1)}; kept first {fm(g('kept').get('start_db'), 1)} dB, final {fm(g('kept').get('last_db'), 1)} dB;"
                f" background {'not counted' if o is None else ('outside' if o else 'inside')}"
                + (f" (ratio_own {fm(b.get('ratio_own', b.get('ratio_mean')))}, static {fm(b['arm']['static_frac'])}/{fm(b['dense']['static_frac'])}, camera {fm(b['arm'].get('cam_px'))}/{fm(b['dense'].get('cam_px'))} px)" if b.get("valid") else "")
                + f"; device {fm((times.get(r['stem'], {}).get('per_clip') or {}).get(r['name'], {}).get('clip_s'))} s")  # fmt: skip

    verdict = {}
    lines = [s.EXPORT, f"rule: {RULE} (written 20:30 PST 11-30, before any clip of this task was opened). Judged {now()}.",
             "Mystic 0.25, 1344x768, start + last frame, 4 forwards, blx04, ltx-rt 4366b7002057 + a94dc9484370. Attention of every row: Sol as served"
             " (H3_SOL_ATTN=1, 3 dense steps); L = forward at 896x512 (dense), d = dense, s = sparse.",
             "Request pattern: every clip of the control and of the arms pays its prompt encode (the tree before task 1070's prompt reuse).",
             "Background reference: at 10 s task 1066's dense 8-forward start+last clip of the same case, seed and frames; at 4 s this task's control.", ""]  # fmt: skip
    for stem in [x for x in TEXT if any(r["stem"] == x for r in recs.values())]:
        arm = sorted((r for r in recs.values() if r["stem"] == stem), key=lambda r: r["name"])
        cs, tm = CONTROL.get(stem), times.get(stem) or {}
        if not cs:
            lines += [f"{stem}: {TEXT[stem]}; n={len(arm)}; {split(tm)}"
                      + (f"; {tm['gap_to_target_s']:.2f} s over the 3.7 s target" if "gap_to_target_s" in tm else ""),
                      *[clip_line(r) for r in arm], ""]  # fmt: skip
            continue
        tc = times.get(cs) or {}
        miss, notes, pend, unclear = [], [], [], []
        pairs_ = [(r, recs.get(f"{cs}-{r['key']}")) for r in arm]
        pairs_ = [(r, c) for r, c in pairs_ if c is not None]

        def col(kind, field, who):
            return [have.get((x["name"], kind), {}).get(field) for x in ([r for r, _ in pairs_] if who == "arm" else [c for _, c in pairs_])]

        def gate(num, what, kind, field, up_mean, up_one):
            both = [(x, y) for x, y in zip(col(kind, field, "arm"), col(kind, field, "ctl")) if x is not None and y is not None]
            if not both:
                pend.append(f"{num} {what}")
                return
            ma, mc = mean([x for x, _ in both]), mean([y for _, y in both])
            pm, worst = pct(ma, mc), max(pct(x, y) for x, y in both)
            if pm > up_mean or worst > up_one:
                miss.append(f"{num} {what}: mean {pm:+.1f}%, worst clip {worst:+.1f}% (limits +{up_mean}% / +{up_one}%)")
            notes.append(f"{num} {what} mean {fm(ma, 3)} against {fm(mc, 3)} ({pm:+.1f}%, worst clip {worst:+.1f}%) on {len(both)} clips")

        fp = [x for x in (have.get((r["name"], "first")) for r, _ in pairs_) if x]
        if fp:
            notes.append(f"1 first pass (no gate): PSNR {fm(mean([x['psnr_db'] for x in fp]))} dB (lowest clip {fm(min(x['psnr_db'] for x in fp))}), "
                         f"PCC {fm(mean([x['pcc'] for x in fp]), 4)}, sound cosine {fm(mean([x['sound_cosine'] for x in fp]), 3)}")  # fmt: skip
        gate(2, "band F window", "win", "F", 10, 25)
        gate(2, "band F whole frame", "whole", "F", 10, 25)
        gate(3, "shimmer worst tenth", "shimmer", "shimmer_p90", 10, 25)
        da, dc = mean(col("shimmer", "detail", "arm")), mean(col("shimmer", "detail", "ctl"))
        if da is not None and dc:
            notes.append(f"3 detail {fm(da)} against {fm(dc)} ({pct(da, dc):+.1f}%)")
            if pct(da, dc) < -5:
                miss.append(f"3 softer: detail {pct(da, dc):+.1f}%")
        oa, oc = [outside(r) for r, _ in pairs_], [outside(c) for _, c in pairs_]
        counted = [x for x in oa if x is not None]
        # at 10 s an arm outside its dense reference swims unless its control is outside too (a control whose pair
        # does not count is not shown outside: the stricter reading); at 4 s the control is the reference itself
        swims = [r["key"] for (r, _), x, y in zip(pairs_, oa, oc) if x and not y]
        if not bg:
            pend.append("4 background")
        else:
            notes.append(f"4 background: {len(counted)} of {len(pairs_)} pairs count; arm outside on {sum(counted)}"
                         + (f", control outside on {sum(bool(y) for y in oc)}" if arm[0]["frames"] == 243 else " (against its control)")
                         + "".join(f"; {r['key']} not counted: {whynot.get(r['name'], 'not measured')}" for (r, _), x in zip(pairs_, oa) if x is None))  # fmt: skip
            if swims:
                miss.append(f"4 swims on {', '.join(swims)}")
            elif not counted:
                unclear.append("4 background: no pair counts")
        for d in s.DIMS:
            a, c = [(vb.get(r["name"]) or {}).get(d) for r, _ in pairs_], [(vb.get(c["name"]) or {}).get(d) for _, c in pairs_]
            if None in a or None in c or not a:
                pend.append(f"5 VBench {d}")
                continue
            p = round(100.0 * (mean(a) / mean(c) - 1), 2)
            notes.append(f"5 VBench {d} {fm(mean(a), 4)} against {fm(mean(c), 4)} ({p:+.2f}%)")
            if p < -1:
                miss.append(f"5 VBench {d} {p:+.2f}%")
        sa, sc = [have.get((r["name"], "sound")) for r, _ in pairs_], [have.get((c["name"], "sound")) for _, c in pairs_]
        if sa and all(sa) and all(sc):
            la, lc = mean([x["lufs"] for x in sa]), mean([x["lufs"] for x in sc])
            fa_, fc_ = mean([x["full_scale_pct"] for x in sa]), mean([x["full_scale_pct"] for x in sc])
            over = [r["key"] for (r, _), x, y in zip(pairs_, sa, sc) if (x["true_peak_dbfs"] or -99) > 0 and not (y["true_peak_dbfs"] or -99) > 0]
            notes.append(f"6 sound: {fm(la, 1)} LUFS against {fm(lc, 1)}; true peak max {fm(max((x['true_peak_dbfs'] or -99) for x in sa), 1)} against "
                         f"{fm(max((x['true_peak_dbfs'] or -99) for x in sc), 1)} dBTP; full-scale share {fm(fa_, 4)}% against {fm(fc_, 4)}%")  # fmt: skip
            if la is not None and lc is not None and abs(la - lc) > 3:
                miss.append(f"6 loudness {la - lc:+.1f} LU from the control")
            if over:
                miss.append(f"6 true peak above 0 dBTP on {', '.join(over)}")
            if fa_ is not None and fc_ is not None and fa_ - fc_ > 0.1:
                miss.append(f"6 full-scale share +{fa_ - fc_:.2f} points")
        else:
            pend.append("6 sound")
        kept = {f: (col("kept", f, "arm"), col("kept", f, "ctl")) for f in ("last_db", "start_db")}
        if any(None in v or not v for pair in kept.values() for v in pair):
            pend.append("7 frames kept")
        else:
            (la_, lc_), (fa2, fc2) = (tuple(mean(v) for v in kept[f]) for f in ("last_db", "start_db"))
            notes.append(f"7 frames kept: final frame {fm(la_, 1)} dB against {fm(lc_, 1)} dB to the given last frame; first frame {fm(fa2, 1)} against {fm(fc2, 1)} dB")
            if la_ < lc_ - 1:
                miss.append(f"7 final frame {la_ - lc_:+.1f} dB under the control")
            if fa2 < fc2 - 1:
                miss.append(f"7 first frame {fa2 - fc2:+.1f} dB under the control")
        if not any((DEST / "sheets" / f"{r['name']}_face.png").exists() for r, _ in pairs_):
            pend.append("8 face crops")
        lk = look.get(stem)
        if lk:
            notes.append(f"8-9 face and look (by AI on stills and sheets, not on playback): {lk['note']}")
            if lk.get("miss"):
                miss.append(f"8-9 look: {lk['miss']}")
        else:
            pend.append("8-9 look")
        call = "MISS" if miss else ("OPEN" if pend or len(pairs_) < 4 else ("UNCLEAR" if unclear else "PASS"))
        saved = tm.get("saved_s")
        verdict[stem] = {"what": TEXT[stem], "control": cs, "n": len(pairs_), "saved_s": saved, "saved_range_s": tm.get("saved_range_s"),
                         "clip_s": tm.get("clip_s"), "control_clip_s": tc.get("clip_s"), "gap_to_target_s": tm.get("gap_to_target_s"),
                         "request_env": tm.get("request_env"), "forward_kinds": tm.get("forward_kinds"), "call": call, "miss": miss,
                         "unclear": unclear, "pending": pend, "notes": notes}  # fmt: skip
        lines += [f"{stem}: {TEXT[stem]}; request_env {tm.get('request_env')}; {call} on {len(pairs_)} clips"
                  + (f" (misses: {'; '.join(miss)})" if miss else "") + (f" (could not be taken: {'; '.join(unclear)})" if unclear else "")
                  + (f" (not yet measured: {', '.join(pend)})" if pend else ""),
                  f"  speed: saved {fm(saved)} s a clip against {cs} ({fm(tc.get('clip_s'))} s) on the same seeds; {split(tm)}"
                  + (f"; {tm['gap_to_target_s']:.2f} s over the 3.7 s target" if "gap_to_target_s" in tm else ""),
                  *[f"  {x}" for x in notes], *[clip_line(r) for r, _ in pairs_], ""]  # fmt: skip
    (DEST / "verdict.json").write_text(json.dumps(verdict, indent=1))
    (DEST / "TABLE.txt").write_text("\n".join(lines) + "\n")
    page(lines, verdict)
    print("\n".join(lines))


def page(lines, verdict):
    def links(folder, pattern="*"):
        return "".join(f'<li><a href="{folder}/{p.name}">{p.name}</a></li>' for p in sorted((DEST / folder).glob(pattern)))

    body = [f"<h1>Low-res first forwards on Mystic start + last-frame stream clips (FastH3 task 1072), {now()} {time.strftime('%Y-%m-%d', time.gmtime(time.time() - 8 * 3600))}</h1>",
            "<p>Mystic 0.25 as served, 1344x768, 4 forwards, blx04. Control left, arm right in every pair. A pass is a proposal for a per-request "
            "preset on 4 clips (3 prompts), never a default. The look was by AI on stills and sheets, not on playback.</p>",
            f"<p>{html.escape(s.EXPORT)}</p>", '<p><a href="RULE.txt">RULE.txt</a> (the pass rule, written first) | <a href="TABLE.txt">TABLE.txt</a></p>',
            "<pre>" + html.escape("\n".join(lines)) + "</pre>"]  # fmt: skip
    for stem in verdict:
        body += [f"<h2>{stem}: {html.escape(TEXT[stem])}: {verdict[stem]['call']}</h2>",
                 "<h3>Pairs (control left, arm right)</h3><ul>" + links("pairs", f"{stem}-c*") + "</ul>",
                 "<h3>Stills (control top, arm bottom)</h3><ul>" + links("sheets", f"{stem}-c*") + links("sheets", f"arm_{stem}_*") + "</ul>"]  # fmt: skip
    body += ["<h2>Every clip alone (the /v1 export)</h2><ul>" + links("clips", "*.mp4") + "</ul>"]
    (DEST / "index.html").write_text("<!doctype html><meta charset=utf-8><title>t1072 low-res first forwards</title>" + "\n".join(body) + "\n")


def brief():
    """One line an arm from verdict.json, for a note."""
    v = json.loads((DEST / "verdict.json").read_text())
    print(s.EXPORT + ". Attention of every row: Sol as served; request pattern: every clip pays its prompt encode.")
    for stem, x in v.items():
        print(f"- {stem} ({x['what']}): clip {fm(x['clip_s'])} s against {fm(x['control_clip_s'])} s, saved {fm(x['saved_s'])} s; {x['call']} on {x['n']} clips"
              + (f"; misses: {'; '.join(x['miss'])}" if x["miss"] else "") + (f"; could not be taken: {'; '.join(x['unclear'])}" if x["unclear"] else "")
              + (f"; not yet measured: {', '.join(x['pending'])}" if x["pending"] else "")
              + "; " + "; ".join(n.strip() for n in x["notes"] if n[:1] in "234567") + ".")  # fmt: skip


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    (DATA / "tmp").mkdir(exist_ok=True)
    os.chdir(DATA / "tmp")
    KINDS = "whole,shimmer,sound,kept,first,win"
    {"export": s.export, "looks": s.looks, "measure": lambda: s.measure((sys.argv[2] if len(sys.argv) > 2 else KINDS).split(",")),
     "lists": lists, "bg": s.bgrun, "pairs": s.pairs, "sheets": s.sheets, "judge": judge, "brief": brief}[sys.argv[1]]()  # fmt: skip
