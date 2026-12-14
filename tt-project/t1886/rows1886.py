#!/usr/bin/env python3
"""rows1886.py (task 1886): before / after rows of one cell of the reference-voice change. Run by rows1886.sh.
  box   <cell> <before dir> <after dir> <rows dir> [first pic] [last pic] [voice] [budget s]
        on yyz2-d30u08, $T/venv/bin/python -I (numpy, scipy, PIL, av, soundfile), CPU only, no device. Reads each
        side's results.jsonl + run logs + clips, writes <rows dir>/box.json, pair-<key>.json (one per clip pair, kept:
        a second call goes on where the first stopped, exit 4 = call again) and snd/*.npy (16 kHz mono, for ECAPA).
        "-" for a picture or voice = none / take it from the rows.
  ecapa <rows dir> <ecapa model dir>     needs torch + speechbrain; writes <rows dir>/ecapa.json
  ecapa-stub <rows dir> <why>            STUB: writes an ecapa.json that says the likeness was NOT computed
  table <cell> <rows dir> <out.json>     stdlib only: merges, prints the rows, writes <out.json>
Row formats read (told apart by the row's keys): tasks 1842/1870 (kind/seed, s<seed>/frames.yuv + audio.npy),
task 1749 (token, clips/<name>.mp4 + wav/<name>.npy), task 1856 (clip/token, <clip>.mp4/.wav, frames/<clip>.yuv).
Levels are the clip's stored Y (tv range 16-235, BT.601); a picture's Y is made the same way."""
import json
import re
import sys
import time
from pathlib import Path

PASS = 0.68
W, H = 1344, 768
LUMA_AT = (0, 8, 24, 120)
SEQ = re.compile(r"packed sequence (\d+) -> bucket (\d+)")


def _rows(p):
    out = []
    for ln in Path(p).read_text(errors="replace").splitlines():
        try:
            out.append(json.loads(ln))
        except ValueError:
            pass  # an empty or torn line
    return out


def _traces(lines):
    return sum("capturing trace" in ln for ln in lines or [])


def read_side(d):
    """One side's folder (results.jsonl in it, or one level down = one folder per arm) -> clips by key, facts."""
    d = Path(d)
    arms = {"": d} if (d / "results.jsonl").exists() else None
    if arms is None:
        subs = sorted(p.parent for p in d.glob("*/results.jsonl"))
        arms = {(s.name + "/" if len(subs) > 1 else ""): s for s in subs}
    clips, info = {}, {"dir": str(d), "arms": {k: str(v) for k, v in arms.items()}, "done": {}, "logs": {}}
    for pre, f in arms.items():
        info["done"][pre or "."] = (f / "done").exists()
        seen, nwarm = set(), 0
        for r in _rows(f / "results.jsonl"):
            c = None
            if "kind" in r and "seed" in r:  # drivers of tasks 1842 and 1870
                warm = r["kind"] != "timed"
                nwarm += warm
                c = {"key": "warm%d" % nwarm if warm else "s%d" % r["seed"], "warm": warm, "seconds": r.get("wall_s"),
                     "load1": r.get("load1"), "aiclk": r.get("aiclk"), "seq": r.get("seq"), "sections_s": r.get("sections_s"),
                     "traces": _traces(r["log"]) if "log" in r else None, "rate": (r.get("sound") or {}).get("rate")}
                if not warm:
                    sd = f / ("s%d" % r["seed"])
                    c.update(yuv=str(sd / "frames.yuv"), audio=str(sd / "audio.npy"))
                proc = r.get("pid")
            elif "clip" in r:  # driver of task 1856
                n = r["clip"]
                a = f / "frames" / (n + ".audio.npy")
                c = {"key": r.get("token") or n, "warm": bool(r.get("warm_up_clip")), "seconds": r.get("call_s"),
                     "load1": r.get("load1"), "load1_end": r.get("load1_end"), "aiclk": r.get("aiclk"),
                     "aiclk_end": r.get("aiclk_end"), "seq": [r.get("rows"), r.get("padded") or r.get("bucket")],
                     "seq_passes": r.get("packed"), "sections_s": r.get("sections_s"), "rate": r.get("sampling_rate"),
                     "traces": len(r["trace_captures"] or []) if "trace_captures" in r else None,
                     "voice": (r.get("ref_audio") or {}).get("file"), "first": r.get("start_picture"),
                     "last": r.get("end_picture"), "yuv": str(f / "frames" / (n + ".yuv")), "mp4": str(f / (n + ".mp4")),
                     "audio": str(a if a.exists() else f / (r.get("wav") or n + ".wav"))}
                proc = ("first", n) if r.get("first_clip_of_process") else "later"
            elif "token" in r:  # driver of task 1749
                s = r.get("seq_len") or {}
                c = {"key": Path(r["mp4"]).stem if r.get("mp4") else r.get("name") or r["token"], "warm": bool(r.get("warm_up")),
                     "seconds": r.get("total_s"), "wall_s": r.get("wall_s"), "load1": r.get("load1_start"),
                     "load1_end": r.get("load1_end"), "aiclk": r.get("aiclk"), "seq": [s.get("logical"), s.get("padded")],
                     "ref_audio_rows": r.get("ref_audio_rows"), "sections_s": r.get("sections"), "rate": r.get("sampling_rate"),
                     "traces": _traces(r["log"]) if "log" in r else None, "voice": r.get("ref_audio_file")}
                if r.get("mp4"):
                    c["mp4"] = str(f / r["mp4"])
                if r.get("wav"):
                    c["audio"] = str(f / r["wav"])
                proc = r.get("pid")
            if c is None:
                continue
            c["first_of_process"] = proc not in seen and proc != "later"
            seen.add(proc)
            c["key"] = pre + c["key"]
            while c["key"] in clips:  # a repeated token
                c["key"] += "+"
            clips[c["key"]] = c
        for lg in sorted(f.glob("run*.log")):
            n, seqs = 0, {}
            with open(lg, errors="replace") as fh:
                for ln in fh:
                    n += "capturing trace" in ln
                    m = SEQ.search(ln)
                    if m:
                        k = m.group(1) + "->" + m.group(2)
                        seqs[k] = seqs.get(k, 0) + 1
            info["logs"][pre + lg.name] = {"capturing_trace_lines": n, "packed_sequence_lines": seqs}
    return clips, info


# ---- box step -------------------------------------------------------------------------------------------------------
def frames_y(c):
    """The clip's stored Y planes, [n] of (h, w) uint8, and where they came from (raw yuv before the mp4)."""
    import numpy as np
    p = Path(c.get("yuv") or "/nonexistent")
    if p.exists():
        a = np.memmap(p, dtype=np.uint8, mode="r")
        n = a.size // (W * H * 3 // 2)
        return a[: n * W * H * 3 // 2].reshape(n, H * 3 // 2, W)[:, :H], "raw yuv420 " + p.name
    p = Path(c.get("mp4") or "/nonexistent")
    if p.exists():
        import av
        ys = []
        with av.open(str(p)) as box:
            for fr in box.decode(video=0):
                pl = fr.planes[0]
                ys.append(np.frombuffer(pl, np.uint8).reshape(fr.height, pl.line_size)[:, : fr.width].copy())
        return ys, "mp4 (lossy) " + p.name
    return None, "no clip file"


def pic_y(p, w, h):
    import numpy as np
    from PIL import Image
    im = Image.open(p).convert("RGB")
    resized = im.size != (w, h)
    if resized:
        im = im.resize((w, h), Image.LANCZOS)
    a = np.asarray(im, dtype=np.float32)
    return 16.0 + (65.481 * a[..., 0] + 128.553 * a[..., 1] + 24.966 * a[..., 2]) / 255.0, resized


def psnr(a, b):
    import numpy as np
    d = a.astype(np.float32) - b.astype(np.float32)
    mse = float(np.mean(d * d, dtype=np.float64))
    return 99.0 if mse == 0 else round(float(10 * np.log10(255.0 ** 2 / mse)), 3)


def load_sound(p, rate):
    """-> (channels, samples) float64, rate. npy = the driver's samples; wav by soundfile; else the file's track by av."""
    import numpy as np
    p = Path(p)
    if p.suffix == ".npy":
        x = np.load(p, allow_pickle=False).astype(np.float64)
        x = x[None] if x.ndim == 1 else (x.T if x.shape[0] > 8 else x)
        return x, int(rate or 32000)
    try:
        import soundfile as sf
        x, r = sf.read(str(p), dtype="float64", always_2d=True)
        return x.T, int(r)
    except Exception:  # noqa: BLE001  not a file libsndfile reads
        import av
        with av.open(str(p)) as box:
            st = box.streams.audio[0]
            rs = av.AudioResampler(format="fltp", layout=st.layout, rate=st.rate)
            parts = [g.to_ndarray() for fr in box.decode(st) for g in rs.resample(fr)]
            return np.concatenate(parts, axis=1).astype(np.float64), int(st.rate)


def to16k(x, rate):
    import numpy as np
    from scipy.signal import resample_poly
    m = x.mean(axis=0)
    if rate != 16000:
        g = int(np.gcd(int(rate), 16000))
        m = resample_poly(m, 16000 // g, int(rate) // g)
    return np.ascontiguousarray(m, dtype=np.float32)


def sound_stats(x, rate):
    import numpy as np

    def db(v):
        return round(float(20 * np.log10(max(float(v), 1e-9))), 2)

    def env(sec):
        k = int(rate * sec)
        n = m.size // k
        return 20 * np.log10(np.sqrt((m[: n * k].reshape(n, k) ** 2).mean(1)) + 1e-9)

    m = x.mean(axis=0)
    e20, e50 = env(0.02), env(0.05)
    floor = float(np.percentile(e20, 5))
    on = e50 > max(e50.max() - 30.0, -50.0)  # task 1870's measure (judge1870.py sound)
    idx = np.flatnonzero(on)
    return {"dur_s": round(m.size / rate, 3), "rate": rate, "channels": int(x.shape[0]), "finite": bool(np.isfinite(x).all()),
            "rms_db": db(np.sqrt((m ** 2).mean())), "peak": round(float(np.abs(x).max()), 4), "peak_db": db(np.abs(x).max()),
            "clipped_samples": int((np.abs(x) >= 0.999).sum()),
            "clipped_share_pct": round(100.0 * float((np.abs(x) >= 0.999).mean()), 4),
            "noise_floor_db": round(floor, 2),  # 5th percentile of the 20 ms window RMS
            "speech_share": round(float((e20 > floor + 15.0).mean()), 3),  # 20 ms windows above the floor by 15 dB
            "quiet_floor_db_1870": round(float(np.percentile(e50, 10)), 2), "loud_windows_share_1870": round(float(on.mean()), 3),
            "active_span_s": [round(idx[0] * 0.05, 2), round((idx[-1] + 1) * 0.05, 2)] if idx.size else None}


def _safe(k):
    return re.sub(r"[^A-Za-z0-9_.+-]", "_", k)


def measure_pair(key, b, a, dflt, out):
    import numpy as np
    res, ys = {"key": key}, {}
    for side, c in (("before", b), ("after", a)):
        s = {}
        y, s["frames_from"] = frames_y(c)
        ys[side] = y
        if y is not None:
            n = len(y)
            h, w = y[0].shape
            s.update(frames=n, size=[w, h], luma={str(f): round(float(y[f].mean()), 3) for f in LUMA_AT if f < n})
            for name, i in (("first", 0), ("last", n - 1)):
                p = c.get(name) or dflt.get(name)
                if p and Path(p).exists():
                    py, resized = pic_y(p, w, h)
                    d = y[i].astype(np.float32) - py
                    s["vs_" + name] = {"picture": str(p), "frame": i, "picture_resized": resized, "picture_luma": round(float(py.mean()), 3),
                                       "luma_offset": round(float(d[16:-16, 16:-16].mean()), 3), "psnr_y": psnr(y[i], np.rint(py))}
        p = Path(c.get("audio") or "/nonexistent")
        if not p.exists() and Path(c.get("mp4") or "/nonexistent").exists():
            p = Path(c["mp4"])
        if p.exists():
            x, rate = load_sound(p, c.get("rate"))
            s["sound"] = dict(sound_stats(x, rate), file=p.name + (" (lossy track)" if p.suffix == ".mp4" else ""))
            s["snd16k"] = "snd/%s-%s.npy" % (side, _safe(key))
            np.save(out / s["snd16k"], to16k(x, rate))
        v = c.get("voice") or dflt.get("voice")
        if v and Path(v).exists():
            s["voice_ref"] = str(v)
            s["ref16k"] = "snd/ref-%s.npy" % _safe(str(v).replace("/", "_")[-60:])
            if not (out / s["ref16k"]).exists():
                np.save(out / s["ref16k"], to16k(*load_sound(v, None)))
        res[side] = s
    yb, ya = ys["before"], ys["after"]
    if yb is not None and ya is not None and yb[0].shape == ya[0].shape:
        n = min(len(yb), len(ya))
        ps = [psnr(yb[i], ya[i]) for i in range(n)]
        res["after_vs_before"] = {"frames": n, "psnr_y_mean": round(float(np.mean(ps)), 3), "psnr_y_min": min(ps),
                                  "psnr_y_min_frame": int(np.argmin(ps)), "identical_frames": sum(p == 99.0 for p in ps),
                                  "psnr_y_every_24": [round(p, 1) for p in ps[::24]]}
    return res


def box(cell, bdir, adir, out, first, last, voice, budget):
    t0 = time.time()
    out = Path(out)
    (out / "snd").mkdir(parents=True, exist_ok=True)
    dflt = {k: v for k, v in (("first", first), ("last", last), ("voice", voice)) if v and v != "-"}
    B, bi = read_side(bdir)
    A, ai = read_side(adir)
    keys = [k for k in B if k in A and not B[k]["warm"] and not A[k]["warm"]]
    left = 0
    for k in keys:
        pf = out / ("pair-%s.json" % _safe(k))
        if pf.exists():
            continue
        if time.time() - t0 > budget:
            left += 1
            continue
        t1 = time.time()
        r = measure_pair(k, B[k], A[k], dflt, out)
        r["measure_s"] = round(time.time() - t1, 1)
        pf.with_suffix(".tmp").write_text(json.dumps(r))
        pf.with_suffix(".tmp").replace(pf)
        print("pair", k, r["measure_s"], "s", json.dumps(r.get("after_vs_before", {}))[:160], flush=True)
    keep = ("key", "warm", "seconds", "wall_s", "load1", "load1_end", "aiclk", "aiclk_end", "seq", "seq_passes", "ref_audio_rows",
            "traces", "first_of_process", "sections_s")
    doc = {"cell": cell, "defaults": dflt, "pairs": keys, "left": left,
           "unpaired": {"before": [k for k in B if k not in A], "after": [k for k in A if k not in B]},
           "sides": {"before": dict(bi, rows=[{k: c.get(k) for k in keep} for c in B.values()]),
                     "after": dict(ai, rows=[{k: c.get(k) for k in keep} for c in A.values()])}}
    (out / "box.json").write_text(json.dumps(doc))
    print("box: %d pairs, %d left, %.0f s" % (len(keys), left, time.time() - t0), flush=True)
    sys.exit(4 if left else 0)


# ---- ECAPA step -----------------------------------------------------------------------------------------------------
def ecapa_stub(rows, why):
    """STUB. No ECAPA model / speechbrain where this ran: the likeness column is NOT computed (every value None)."""
    Path(rows, "ecapa.json").write_text(json.dumps({"stub": True, "why": why, "cos": {}}))
    print("ecapa: STUB, voice likeness NOT computed: " + why)


def ecapa(rows, model):
    """ECAPA cosine of each clip's sound against its reference voice: tt-project/t1735/measure1735.py's Speaker
    (speechbrain EncoderClassifier, 16 kHz mono, unit-norm embedding), whole track and task 1870's loud span."""
    import numpy as np
    import torch
    from speechbrain.inference.speaker import EncoderClassifier
    rows = Path(rows)
    torch.set_num_threads(4)
    m = EncoderClassifier.from_hparams(source=str(model), savedir=str(rows / "ecapa-run"), run_opts={"device": "cpu"},
                                       overrides={"pretrained_path": str(model)})  # the files of <model dir>, no hub call

    def emb(x):
        if x.size < 8000:
            return None
        with torch.no_grad():
            e = m.encode_batch(torch.from_numpy(x)[None]).reshape(-1).numpy().astype(np.float64)
        return e / (np.linalg.norm(e) + 1e-12)

    def cos(a, b):
        return None if a is None or b is None else round(float(np.dot(a, b)), 4)

    refs, out, t0, n = {}, {}, time.time(), 0
    for pf in sorted(rows.glob("pair-*.json")):
        r = json.loads(pf.read_text())
        for side in ("before", "after"):
            s = r.get(side) or {}
            if not s.get("snd16k") or not s.get("ref16k"):
                continue
            if s["ref16k"] not in refs:
                refs[s["ref16k"]] = emb(np.load(rows / s["ref16k"]))
            x = np.load(rows / s["snd16k"])
            sp = (s.get("sound") or {}).get("active_span_s")
            out["%s/%s" % (side, r["key"])] = {
                "whole": cos(refs[s["ref16k"]], emb(x)), "ref": s["voice_ref"],
                "span": cos(refs[s["ref16k"]], emb(x[int(sp[0] * 16000):int(sp[1] * 16000)])) if sp else None}
            n += 1
            print("ecapa", side, r["key"], out["%s/%s" % (side, r["key"])], flush=True)
    doc = {"stub": False, "model": str(model), "clips": n, "seconds_per_clip": round((time.time() - t0) / max(n, 1), 2), "cos": out}
    (rows / "ecapa.json").write_text(json.dumps(doc))
    print("ecapa: %d clips, %.2f s a clip" % (n, doc["seconds_per_clip"]))


# ---- table step -----------------------------------------------------------------------------------------------------
def _f(v, f="%.2f"):
    return "-" if v is None else (f % v if isinstance(v, (int, float)) else str(v))


def _ba(b, a, f="%.2f", diff=False):
    s = "%s / %s" % (_f(b, f), _f(a, f))
    return s + (" (%+.2f)" % (a - b) if diff and None not in (b, a) else "")


def _g(d, *ks):
    for k in ks:
        d = d.get(k) if isinstance(d, dict) else None
    return d


def table(cell, rows, dst):
    rows = Path(rows)
    doc = json.loads((rows / "box.json").read_text())
    ec = json.loads((rows / "ecapa.json").read_text()) if (rows / "ecapa.json").exists() else {"stub": True, "why": "the ecapa step did not run", "cos": {}}
    pairs = []
    for k in doc["pairs"]:
        pf = rows / ("pair-%s.json" % _safe(k))
        r = json.loads(pf.read_text()) if pf.exists() else {"key": k, "missing": True}
        for side in ("before", "after"):
            c = ec["cos"].get("%s/%s" % (side, k))
            r.setdefault(side, {})["voice_cos"] = c
            v = c and (c["span"] if c.get("span") is not None else c["whole"])
            r[side]["voice_pass"] = None if v is None else v >= PASS
        pairs.append(r)
    defects = []
    for side in ("before", "after"):
        for c in doc["sides"][side]["rows"]:
            if c.get("traces") and not c.get("first_of_process"):
                defects.append("%s %s: %d trace capture(s) on a clip that is not the first of its process" % (side, c["key"], c["traces"]))
    for r in pairs:
        for name in ("first", "last"):
            b, a = (_g(r, s, "vs_" + name, "luma_offset") for s in ("before", "after"))
            if None not in (b, a) and a - b <= -0.5:
                defects.append("%s: after is %.2f grey levels darker than before against the %s picture" % (r["key"], b - a, name))
    out = {"cell": cell, "pass_line": PASS, "ecapa": {k: v for k, v in ec.items() if k != "cos"}, "pairs": pairs, "defects": defects,
           "left_unmeasured": doc.get("left"), "unpaired": doc["unpaired"], "defaults": doc["defaults"], "sides": doc["sides"]}
    Path(dst).write_text(json.dumps(out, indent=1))
    p = print
    p("# rows-%s: task 1886, before / after (each cell: before / after)" % cell)
    for side in ("before", "after"):
        s = doc["sides"][side]
        p("%s: %s  done %s  run logs: %s" % (side, s["dir"], s["done"], "; ".join(
            "%s: %d capturing-trace lines, packed %s" % (n, v["capturing_trace_lines"], v["packed_sequence_lines"]) for n, v in s["logs"].items()) or "none"))
    p("ECAPA: " + ("STUB, likeness NOT computed (%s)" % ec.get("why") if ec.get("stub") else "%s, %s s a clip" % (ec["model"], ec["seconds_per_clip"])))
    p("\n| clip | voice cos span (pass %.2f) | voice cos whole | RMS dBFS | peak | clipped samples | noise floor dB | speech share |" % PASS)
    p("|---|---|---|---|---|---|---|---|")
    for r in pairs:
        b, a = r["before"], r["after"]
        vp = " ".join({True: "pass", False: "FAIL", None: "n/a"}[x.get("voice_pass")] for x in (b, a))
        p("| %s | %s %s | %s | %s | %s | %s | %s | %s |" % (
            r["key"], _ba(_g(b, "voice_cos", "span"), _g(a, "voice_cos", "span"), "%.4f"), vp,
            _ba(_g(b, "voice_cos", "whole"), _g(a, "voice_cos", "whole"), "%.4f"),
            _ba(_g(b, "sound", "rms_db"), _g(a, "sound", "rms_db"), diff=True), _ba(_g(b, "sound", "peak"), _g(a, "sound", "peak"), "%.3f"),
            _ba(_g(b, "sound", "clipped_samples"), _g(a, "sound", "clipped_samples"), "%d"),
            _ba(_g(b, "sound", "noise_floor_db"), _g(a, "sound", "noise_floor_db"), "%.1f"),
            _ba(_g(b, "sound", "speech_share"), _g(a, "sound", "speech_share"), "%.3f")))
    p("\n| clip | PSNR-Y after vs before, mean / min (frame) | " + " | ".join("luma f%d (after-before)" % f for f in LUMA_AT) + " | frames from |")
    p("|---|---|" + "---|" * (len(LUMA_AT) + 1))
    for r in pairs:
        b, a, x = r["before"], r["after"], r.get("after_vs_before") or {}
        p("| %s | %s / %s (f%s) | %s | %s |" % (
            r["key"], _f(x.get("psnr_y_mean")), _f(x.get("psnr_y_min")), _f(x.get("psnr_y_min_frame"), "%d"),
            " | ".join(_ba(_g(b, "luma", str(f)), _g(a, "luma", str(f)), diff=True) for f in LUMA_AT),
            _ba(b.get("frames_from"), a.get("frames_from"))))
    p("\n| clip | frame 0 minus first picture, grey levels (after-before) | frame 0 PSNR-Y vs first | last frame minus last picture (after-before) | last frame PSNR-Y vs last |")
    p("|---|---|---|---|---|")
    for r in pairs:
        b, a = r["before"], r["after"]
        p("| %s | %s | %s | %s | %s |" % (
            r["key"], _ba(_g(b, "vs_first", "luma_offset"), _g(a, "vs_first", "luma_offset"), diff=True),
            _ba(_g(b, "vs_first", "psnr_y"), _g(a, "vs_first", "psnr_y")),
            _ba(_g(b, "vs_last", "luma_offset"), _g(a, "vs_last", "luma_offset"), diff=True),
            _ba(_g(b, "vs_last", "psnr_y"), _g(a, "vs_last", "psnr_y"))))
    p("\n| clip | kind | seconds (after-before) | load1 | chip clock | sequence -> padded: before | after | trace captures |")
    p("|---|---|---|---|---|---|---|---|")
    rb = {c["key"]: c for c in doc["sides"]["before"]["rows"]}
    ra = {c["key"]: c for c in doc["sides"]["after"]["rows"]}
    for k in list(rb) + [k for k in ra if k not in rb]:
        b, a = rb.get(k, {}), ra.get(k, {})
        sq = ["%s -> %s" % tuple(_f(v, "%d") for v in (c.get("seq") or [None, None])[:2]) + (
            " (voice rows %d)" % c["ref_audio_rows"] if c.get("ref_audio_rows") else "") for c in (b, a)]
        p("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
            k, "warm" if (b or a).get("warm") else "timed", _ba(b.get("seconds"), a.get("seconds"), diff=True),
            _ba(b.get("load1"), a.get("load1"), "%.1f"), _ba(b.get("aiclk"), a.get("aiclk")), sq[0], sq[1],
            _ba(b.get("traces"), a.get("traces"), "%d")))
    p("\ndefects: " + ("; ".join(defects) if defects else "none found by the script"))
    if doc.get("left") or doc["unpaired"]["before"] or doc["unpaired"]["after"]:
        p("not measured: %s pair(s) left; without a partner: %s" % (doc.get("left"), doc["unpaired"]))
    p("written: %s" % dst)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["box"]:
        a += ["-"] * (9 - len(a))
        box(a[1], a[2], a[3], a[4], a[5], a[6], a[7], float(a[8]) if a[8] != "-" else 190.0)
    elif a[:1] == ["ecapa"]:
        ecapa(a[1], a[2])
    elif a[:1] == ["ecapa-stub"]:
        ecapa_stub(a[1], a[2])
    elif a[:1] == ["table"]:
        table(a[1], a[2], a[3])
    else:
        sys.exit(__doc__)
