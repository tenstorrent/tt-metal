#!/usr/bin/env python3
"""Task #1546, after job 2 (label P, /home/smarton/fasth3/data/t1546/out/P): the second latent decoded by the HiFi4 decoder
(`o-hifi4`), the first latent again by the served and the HiFi4 decoder (do job 1's bytes come back in a second process?) and
the one combined arm (`hifi4-float`: HiFi4 decoder, float output). Rule: RULE-1546.txt, section "If an arm PASSes", and its addendum.
Run as: tt-project/harness/bin/fasth3-cpu python post1546b.py
Appends its section to decode/ROWS-1546.txt (a rerun replaces only this section); clips beside job 1's, named t46-...-job2 where
job 1 has an arm of that name."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import post1546 as p1  # noqa: E402

OUTP = Path("/home/smarton/fasth3/data/t1546/out/P")
ARMS2 = ("served", "o-served", "hifi4", "o-hifi4", "hifi4-float")
JOB1 = {"served": "02a7562c", "o-served": "e9df60f2", "hifi4": "d1e73dfa"}  # crc32 of job 1's first decode of each
MARK = "===== job 2 (label P) ====="
A = "A (authors' decode of the O latent, frames 0-48)"
REFN = "ref (authors' float32 decode, yyz2-d26u02 CPUs)"


def main():
    P = p1.P
    recs = {a: json.loads((OUTP / f"{a}.json").read_text()) for a in ARMS2 if (OUTP / f"{a}.json").exists()}
    old = json.loads((P / "rows" / "measures-1546.json").read_text())
    cache = P / "rows" / "measures-1546-job2.json"
    rows = json.loads(cache.read_text()) if cache.exists() else {}
    clips = {}
    for a in ARMS2:
        r = recs.get(a)
        if r is None or "error" in r or "run0" not in r:
            continue
        if (OUTP / f"{a}.yuv").exists():
            if JOB1.get(a) == r["run0"]["crc32"]:
                continue  # job 1's bytes: its clip and rows stand
            n = f"{a}-job2" if a in JOB1 else a
            p1.enc(P / "clips" / f"t46-{n}.mp4", "yuv420p", OUTP / f"{a}.yuv")
            clips[n] = P / "clips" / f"t46-{n}.mp4"
        else:
            f = OUTP / f"{a}.f32.npy"
            p1.enc(P / "clips" / f"t46-{a}-rgb.mp4", "rgb24", p1.rgb_bytes(f))
            p1.enc(P / "clips" / f"t46-{a}-yuvR.mp4", "yuv420p", p1.yuv_bytes(f, np.rint))
            p1.enc(P / "clips" / f"t46-{a}-yuvT.mp4", "yuv420p", p1.yuv_bytes(f, np.floor))
            for s in ("rgb", "yuvR", "yuvT"):
                clips[f"{a}-{s}"] = P / "clips" / f"t46-{a}-{s}.mp4"
    for n, c in clips.items():
        if n not in rows:
            y = p1.gray(c)
            rows[n] = {"m": p1.measures(y) if y.shape[0] >= 107 else None, "m48": p1.measures(y, 24, 49)}
            del y
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, indent=1))
    tmp.replace(cache)

    L = [MARK]
    say = L.append
    say("Job 2: one load as job 1, then served, o-served, then the decoder rebuilt with HiFi4 matmuls: hifi4, o-hifi4, hifi4-float.")
    for a in ARMS2:
        r = recs.get(a)
        if r is None:
            say(f"{a:11s} not run (no record)")
        elif "error" in r:
            say(f"{a:11s} did not run: {r['error'][:300]}")
        else:
            r0, r1 = r.get("run0", {}), r.get("run1") if isinstance(r.get("run1"), dict) else {}
            p0, pr = r0.get("profile", {}), r1.get("profile", {})
            st = r.get("state", {})
            same = "" if a not in JOB1 else ("; job 1's bytes" if JOB1[a] == r0.get("crc32") else f"; NOT job 1's bytes ({JOB1[a]})")
            say(f"{a:11s} crc {r0.get('crc32')} repeats {r.get('repeats')}{same}; wall {r0.get('wall_s')} / {r1.get('wall_s')} s; profile total "
                f"{p0.get('total')} / {pr.get('total')} s, device part {p0.get('device')} / {pr.get('device')} s; load1 {r1.get('host', {}).get('load1')}; "
                f"fidelity {st.get('decoder_matmul_fidelity')}")  # fmt: skip
    say("")
    m1 = old[REFN]["m"]
    say("first latent, frames 24-106, against the authors' decode (ref: text %.4f leaves %.4f sharp %.2f luma %.2f):" % (m1["text"], m1["leaves"], m1["sharp"], m1["luma"]))  # fmt: skip
    first = [(n, old[n]["m"]) for n in ("served", "hifi4", "float-rgb") if n in old]
    first += [(n, rows[n]["m"]) for n in rows if not n.startswith("o-") and rows[n]["m"]]
    for n, m in first:
        say(f"{n:44s} text {m['text']:.4f} ({100 * (m['text'] / m1['text'] - 1):+.1f}%) leaves {m['leaves']:.4f} ({100 * (m['leaves'] / m1['leaves'] - 1):+.1f}%) sharp {m['sharp']:.2f} luma {m['luma']:.2f}"
            + ("" if n in old else "  (job 2)"))  # fmt: skip
    say("")
    a48, s48 = old[A]["m48"], old["o-served"]["m48"]
    say("second latent (task 1513's device latent of arm O, seed 44), frames 24-48, against the authors' decode A:")
    say(f"line: text <= {1.03 * a48['text']:.4f} (1.03 x A); leaves not raised: <= {s48['leaves'] * 1.005:.4f} (o-served x 1.005, the first latent's allowance; "
        f"with no allowance <= {s48['leaves']:.4f})")  # fmt: skip
    second = [(A, a48), ("o-served", s48), ("o-float-rgb", old["o-float-rgb"]["m48"])] + [(n, rows[n]["m48"]) for n in rows if n.startswith("o-")]
    verdict = None
    for n, m in second:
        v = ""
        if n.startswith("o-hifi4"):
            ok_t, ok_l, ok_l0 = m["text"] <= 1.03 * a48["text"], m["leaves"] <= s48["leaves"] * 1.005, m["leaves"] <= s48["leaves"]
            v = "PASS" if ok_t and ok_l0 else "PASS (leaves inside the allowance only)" if ok_t and ok_l else "NO (text)" if not ok_t else "NO (leaves raised)"
            verdict = v
        say(f"{n:50s} text {m['text']:.4f} ({100 * (m['text'] / a48['text'] - 1):+.1f}%) leaves {m['leaves']:.4f} ({100 * (m['leaves'] / a48['leaves'] - 1):+.1f}%) sharp {m['sharp']:.2f} luma {m['luma']:.2f}  {v}")  # fmt: skip
    say("")
    say("second-latent verdict of hifi4: " + str(verdict))
    say("")
    say("the whole device clip (the O latent, 107 frames), frames 24-106, against the authors' whole clip (ref; the latents differ, so the")
    say("denoise's own share is in these rows too; not a row of the rule):")
    for n, m in [("o-served", old["o-served"]["m"])] + [(n, rows[n]["m"]) for n in rows if n.startswith("o-") and rows[n]["m"]]:
        say(f"{n:44s} text {m['text']:.4f} ({100 * (m['text'] / m1['text'] - 1):+.1f}%) leaves {m['leaves']:.4f} ({100 * (m['leaves'] / m1['leaves'] - 1):+.1f}%) sharp {m['sharp']:.2f} luma {m['luma']:.2f}")  # fmt: skip
    rowsf = P / "ROWS-1546.txt"
    head = rowsf.read_text().split(MARK)[0].rstrip("\n") + "\n\n"
    tmp = rowsf.with_suffix(".tmp")
    tmp.write_text(head + "\n".join(L) + "\n")
    tmp.replace(rowsf)
    print("\n".join(L))


if __name__ == "__main__":
    main()
