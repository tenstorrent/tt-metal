#!/usr/bin/env python3
"""Task #1546, after the blx04 job: clips, rows and verdicts of the decode arms, by RULE-1546.txt and its addendum.
Run as: tt-project/harness/bin/fasth3-cpu python -I post1546.py [second] [pairs:<arm>,<arm>...]
Reads /home/smarton/fasth3/data/t1546/out/O (drive_t1546.py), writes /home/smarton/fasth3/private/mystic-ref/decode/.
Every clip is encoded alike (libx264 veryfast crf 17 mbtree=0 yuv420p 24 fps). A float arm is rounded once to RGB and
sent to ffmpeg as RGB frames (the reference's route): row <arm>-rgb, the row the arm is judged by. Its host-side
splits: <arm>-yuvR (BT.601 limited-range yuv420 on the host in float32, 2x2 mean chroma, rounded) and <arm>-yuvT (the
same, truncated). The device kernel's own coefficients were not read: the splits use the standard BT.601 numbers."""
import json
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np

OUT = Path("/home/smarton/fasth3/data/t1546/out/O")
P = Path("/home/smarton/fasth3/private/mystic-ref/decode")
REF = "/home/smarton/fasth3/private/mystic-ref/clips/ref-s44.mp4"
B13 = "/home/smarton/fasth3/private/mystic-ref/clips/t13-B-s44.mp4"
A48 = "/home/smarton/fasth3/data/t1513/A/A-s44-f0-48.mp4"
O13 = "/home/smarton/fasth3/data/t1513/out/O/mysacc-ex4-4-E-s44.yuv"
W, H, T = 1344, 768, 107
X264 = ["-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-x264-params", "mbtree=0", "-pix_fmt", "yuv420p", "-r", "24"]  # fmt: skip
WINS = (("text", 1150, 300, 192), ("leaves", 0, 270, 192))
ARMS = ("served", "served2", "float", "ov64", "hoststitch", "gather", "nopack", "nobeside", "hifi4", "neighbor")
FF = ["ffmpeg", "-v", "error", "-y", "-threads", "4"]


def enc(dst, pix, feed):
    """feed: a path of raw frames, or an iterator of byte blocks."""
    if dst.exists() and dst.stat().st_size:
        return
    tmp = dst.with_suffix(".tmp.mp4")
    src = feed if isinstance(feed, (str, Path)) else "-"
    cmd = FF + ["-f", "rawvideo", "-pix_fmt", pix, "-s", f"{W}x{H}", "-framerate", "24", "-i", str(src)] + X264 + [str(tmp)]
    if src != "-":
        subprocess.run(cmd, check=True)
    else:
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for b in feed:
            p.stdin.write(b)
        p.stdin.close()
        assert p.wait() == 0, cmd
    tmp.replace(dst)


def gray(c):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(c), "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W).astype(np.float32)


def flick(y, lo=24, hi=None):  # table1513.py's flick
    out = {}
    for n, x0, y0, S in WINS:
        win = y[lo:hi, y0 : y0 + S, x0 : x0 + S]
        d = win[1:] - win[:-1]
        d = d - d.mean((1, 2), keepdims=True)
        out[n] = float(np.abs(d).mean())
    return out


def measures(y, lo=24, hi=None):
    m = flick(y, lo, hi)
    _, x0, y0, S = WINS[0]
    w = y[lo:hi, y0 : y0 + S, x0 : x0 + S]
    lap = 4 * w[:, 1:-1, 1:-1] - w[:, :-2, 1:-1] - w[:, 2:, 1:-1] - w[:, 1:-1, :-2] - w[:, 1:-1, 2:]
    m["sharp"] = float(lap.var((1, 2)).mean())
    m["luma"] = float(y[lo:hi].mean(dtype=np.float64))
    m["frames"] = int(y.shape[0])
    return m


def float_frames(path):
    a = np.load(path, mmap_mode="r")
    a = a.reshape(a.shape[-4:]) if a.ndim == 5 else a  # (3, T, H, W)
    assert a.shape[0] == 3 and a.shape[2:] == (H, W), a.shape
    for t in range(min(T, a.shape[1])):
        yield np.clip((np.asarray(a[:, t], np.float32) + 1.0) / 2.0, 0.0, 1.0)


def rgb_bytes(path):
    for x in float_frames(path):
        yield np.rint(x * 255.0).astype(np.uint8).transpose(1, 2, 0).tobytes()


def yuv_bytes(path, cut):
    for x in float_frames(path):
        r, g, b = x[0], x[1], x[2]
        yy = 16.0 + 65.481 * r + 128.553 * g + 24.966 * b
        cb = 128.0 - 37.797 * r - 74.203 * g + 112.0 * b
        cr = 128.0 + 112.0 * r - 93.786 * g - 18.214 * b
        cb = cb.reshape(H // 2, 2, W // 2, 2).mean((1, 3))
        cr = cr.reshape(H // 2, 2, W // 2, 2).mean((1, 3))
        yield b"".join(np.clip(cut(p), 0, 255).astype(np.uint8).tobytes() for p in (yy, cb, cr))


def crc_file(path):
    c = 0
    with open(path, "rb") as f:
        while blk := f.read(1 << 24):
            c = zlib.crc32(blk, c)
    return f"{c:08x}"


def main():
    second = "second" in sys.argv[1:]
    for d in ("clips", "rows", "diff", "pairs"):
        (P / d).mkdir(parents=True, exist_ok=True)
    recs = {a: json.loads((OUT / f"{a}.json").read_text()) for a in ARMS + ("o-served", "o-float") if (OUT / f"{a}.json").exists()}
    clips = {"ref (authors' float32 decode, yyz2-d26u02 CPUs)": REF, "t13-B-s44 (task 1513's device decode)": B13}
    judged = {}
    for a in ARMS + (("o-served", "o-float") if second else ()):
        r = recs.get(a)
        if r is None or "error" in r or "run0" not in r:
            continue
        if (OUT / f"{a}.yuv").exists():
            enc(P / "clips" / f"t46-{a}.mp4", "yuv420p", OUT / f"{a}.yuv")
            clips[a] = P / "clips" / f"t46-{a}.mp4"
        else:
            f = OUT / f"{a}.f32.npy"
            enc(P / "clips" / f"t46-{a}-rgb.mp4", "rgb24", rgb_bytes(f))
            enc(P / "clips" / f"t46-{a}-yuvR.mp4", "yuv420p", yuv_bytes(f, np.rint))
            enc(P / "clips" / f"t46-{a}-yuvT.mp4", "yuv420p", yuv_bytes(f, np.floor))
            for s in ("rgb", "yuvR", "yuvT"):
                clips[f"{a}-{s}"] = P / "clips" / f"t46-{a}-{s}.mp4"
        judged[a] = a if (OUT / f"{a}.yuv").exists() else f"{a}-rgb"
    rows, rows48 = {}, {}
    cache = P / "rows" / "measures-1546.json"
    old = json.loads(cache.read_text()) if cache.exists() else {}
    for n, c in clips.items():
        if n in old:
            rows[n], rows48[n] = old[n]["m"], old[n]["m48"]
            continue
        y = gray(c)
        rows[n] = measures(y) if y.shape[0] >= 107 else None
        rows48[n] = measures(y, 24, 49)
        del y
    if second and "A (authors' decode of the O latent, frames 0-48)" not in rows48:
        rows48["A (authors' decode of the O latent, frames 0-48)"] = measures(gray(A48), 24, 49)
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(json.dumps({n: {"m": rows.get(n), "m48": rows48[n]} for n in rows48}, indent=1))
    tmp.replace(cache)
    ref = rows["ref (authors' float32 decode, yyz2-d26u02 CPUs)"]
    ctl, ctl2 = rows.get("served"), rows.get("served2")
    L = []
    say = L.append
    say("Task 1546: device VAE decode arms on the reference latent of Mystic seed 44 (107 frames, 1344x768), frames 24-106.")
    say("flick = table1513.py's measure (grey levels); sharp = variance of the 4-neighbour Laplacian of the text window; luma = mean grey.")
    if ctl is None:
        say("NO CONTROL: the served arm did not run; no verdict.")
    else:
        crc = recs["served"]["run0"]["crc32"]
        near = abs(ctl["text"] / 0.4205 - 1) <= 0.01 and abs(ctl["leaves"] / 0.2555 - 1) <= 0.01
        say(f"control: served crc32 {crc} ({'the bytes of task 1513 decode' if crc == '02a7562c' else 'NOT the bytes of task 1513 decode (02a7562c)'}); "
            f"text {ctl['text']:.4f} leaves {ctl['leaves']:.4f} ({'within' if near else 'NOT within'} 1 % of 0.4205 / 0.2555)")  # fmt: skip
        noise = {k: abs(ctl2[k] - ctl[k]) if ctl2 else float("nan") for k in ("text", "leaves", "sharp", "luma")}
        say(f"noise |served2 - served|: text {noise['text']:.4f} leaves {noise['leaves']:.4f} sharp {noise['sharp']:.2f} luma {noise['luma']:.3f}"
            + ("" if ctl2 else " (served2 did not run: noise unknown, taken as 0)"))  # fmt: skip
        nz = {k: (0.0 if v != v else v) for k, v in noise.items()}
        say(f"PASS line: text <= {1.03 * ref['text']:.4f}; leaves <= {max(ctl['leaves'] * 1.005, ctl['leaves'] + nz['leaves']):.4f}; "
            f"sharp >= {0.97 * min(ctl['sharp'], ref['sharp']):.2f}; luma >= {ctl['luma'] - 0.5:.2f}")  # fmt: skip
    say("")
    say(f"{'row':44s} {'text':>7s} {'vs ref':>7s} {'leaves':>7s} {'vs ref':>7s} {'sharp':>8s} {'luma':>7s}  verdict")
    verdicts = {}
    for n, m in rows.items():
        if m is None:
            continue
        v = ""
        arm = next((a for a, j in judged.items() if j == n), None)
        if ctl and n not in ("served",) and (arm or n.endswith(("-yuvR", "-yuvT"))) and not n.startswith("o-"):
            ok_t = m["text"] <= 1.03 * ref["text"]
            ok_l = m["leaves"] <= max(ctl["leaves"] * 1.005, ctl["leaves"] + nz["leaves"])
            ok_s = m["sharp"] >= 0.97 * min(ctl["sharp"], ref["sharp"])
            ok_m = m["luma"] >= ctl["luma"] - 0.5
            drop = ctl["text"] - m["text"]
            if ok_t and ok_l and ok_s and ok_m:
                v = "PASS"
            elif ok_t and ok_l:
                v = "BLUR" if not ok_s else "DARKER"
            elif drop > nz["text"] and drop >= 0.01 * ctl["text"]:
                v = "MOVES" + ("" if ok_l else " (leaves up)")
            else:
                v = "NO"
            if arm:
                verdicts[arm] = v
            else:
                v = f"({v}: host-side split)"
        say(f"{n:44s} {m['text']:7.4f} {100 * (m['text'] / ref['text'] - 1):+6.1f}% {m['leaves']:7.4f} {100 * (m['leaves'] / ref['leaves'] - 1):+6.1f}% "
            f"{m['sharp']:8.2f} {m['luma']:7.2f}  {v}")  # fmt: skip
    say("")
    say("arm state and seconds (from each arm's own job record; run0 = first decode, run1 = the decode right after it):")
    for a in ARMS + ("o-served", "o-float"):
        r = recs.get(a)
        if r is None:
            say(f"{a:11s} not run (no record)")
        elif "error" in r:
            say(f"{a:11s} did not run: {r['error'][:300]}")
        else:
            r0, r1 = r.get("run0", {}), r.get("run1") if isinstance(r.get("run1"), dict) else {}
            p1 = r1.get("profile", {})
            st = r.get("state", {})
            say(f"{a:11s} crc {r0.get('crc32')} repeats {r.get('repeats')} wall {r0.get('wall_s')} / {r1.get('wall_s')} s; profile total of run1 "
                f"{p1.get('total')} s (device_synced {p1.get('device_synced')}); overlap {st.get('decode_tile_overlap')} pack {st.get('pack_spare_columns')} "
                f"stitch {st.get('device_stitch')}/{st.get('stitch_exchange')} beside {st.get('assemble_beside_decode')} fidelity {st.get('decoder_matmul_fidelity')}"
                + (f"; float min {r0.get('min'):.3f} max {r0.get('max'):.3f} bf16-exact {r0.get('bf16_exact')}" if "min" in r0 else ""))  # fmt: skip
    if "o-served" in recs and "run0" in recs["o-served"]:
        c13 = crc_file(O13)
        say(f"second latent: o-served crc32 {recs['o-served']['run0']['crc32']}, task 1513's file {c13}: {'the same bytes' if c13 == recs['o-served']['run0']['crc32'] else 'NOT the same bytes'}")
    if second:
        say("")
        say("second latent (task 1513's device latent of arm O, seed 44), frames 24-48, against the authors' decode A:")
        a48 = rows48["A (authors' decode of the O latent, frames 0-48)"]
        for n in ("A (authors' decode of the O latent, frames 0-48)", "o-served", "o-float-rgb", "o-float-yuvR", "o-float-yuvT"):
            if n in rows48:
                m = rows48[n]
                say(f"{n:50s} text {m['text']:.4f} ({100 * (m['text'] / a48['text'] - 1):+.1f}%) leaves {m['leaves']:.4f} ({100 * (m['leaves'] / a48['leaves'] - 1):+.1f}%) sharp {m['sharp']:.2f} luma {m['luma']:.2f}")
    say("")
    say("verdicts: " + json.dumps(verdicts))
    (P / "ROWS-1546.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    for arg in sys.argv[1:]:
        if arg.startswith("pairs:"):
            pairs([a for a in arg[6:].split(",") if a], clips)


def pairs(names, clips):
    """Per name: the colour clip over its frame difference x8 (diff/), and the text window 2x of ref | served | name, colour over
    difference x8 (pairs/), all with one encode setting."""
    _, x0, y0, S = WINS[0]
    for n in names:
        c = clips[n] if n in clips else n
        tag = n if n in clips else Path(n).stem
        tag = tag.split(" ")[0]
        dst = P / "diff" / f"t46-{tag}-stack.mp4"
        if not dst.exists():
            fc = ("[0:v]format=gbrp,split=2[c][a];[a]split=2[a1][b];[b]tpad=start=1:start_mode=clone[bd];"
                  "[a1][bd]blend=all_mode=difference:shortest=1,lutrgb=r=val*8:g=val*8:b=val*8[d];[c][d]vstack=inputs=2:shortest=1[s]")  # fmt: skip
            tmp = dst.with_suffix(".tmp.mp4")
            subprocess.run(FF + ["-filter_threads", "4", "-i", str(c), "-filter_complex", fc, "-map", "[s]"] + X264 + [str(tmp)], check=True)
            tmp.replace(dst)
        dst = P / "pairs" / f"t46-text-ref-served-{tag}.mp4"
        if not dst.exists() and "served" in clips:
            ins, fc = [], ""
            for i, src in enumerate((REF, clips["served"], c)):
                ins += ["-i", str(src)]
                fc += (f"[{i}:v]format=gbrp,crop={S}:{S}:{x0}:{y0},scale={2 * S}:{2 * S}:flags=neighbor,split=2[c{i}][a{i}];[a{i}]split=2[p{i}][q{i}];"
                       f"[q{i}]tpad=start=1:start_mode=clone[r{i}];[p{i}][r{i}]blend=all_mode=difference:shortest=1,lutrgb=r=val*8:g=val*8:b=val*8[d{i}];")  # fmt: skip
            fc += "[c0][c1][c2]hstack=inputs=3:shortest=1[top];[d0][d1][d2]hstack=inputs=3:shortest=1[bot];[top][bot]vstack=inputs=2:shortest=1[s]"
            tmp = dst.with_suffix(".tmp.mp4")
            subprocess.run(FF + ["-filter_threads", "4"] + ins + ["-filter_complex", fc, "-map", "[s]"] + X264 + [str(tmp)], check=True)
            tmp.replace(dst)
            png = P / "pairs" / f"t46-text-ref-served-{tag}-f48.png"
            subprocess.run(FF + ["-i", str(dst), "-vf", "select=eq(n\\,48)", "-frames:v", "1", str(png)], check=True)
        print("pairs", tag, "done")


if __name__ == "__main__":
    main()
