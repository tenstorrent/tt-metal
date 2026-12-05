#!/usr/bin/env python3
"""Task 1328: the sharpen rows of the two-pass stream cut (RULE-SHARP2P.txt), from task 1316's lossless frames.

  measure1328.py export <result folder> MODE SHORT=<frames path without extension>...
      <path>.yuv + .json + .aud.npy -> <result>/clips/<SHORT>.<MODE>.mp4, video only (the measured file), and
      <result>/clips/<SHORT>.wav for the pair videos. MODE:
        st        serving's stream encode (ltx_server/h3.py at aca13af825f1: libx264 veryfast crf 17 yuv420p,
                  x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0)
        st.sharp  the same with -vf unsharp=5:5:0.5:5:5:0 in the same encode, as serving's x264_args(vf)
        me        task 1316's measure export (veryfast crf 17 mbtree=0, default B-frames)
        me.sharp  the measure export with the same sharpen
  measure1328.py check <result folder> CLIP.mp4...
      every clip: one video stream, no audio, 243 frames, start 0 (exit 1 otherwise)
  measure1328.py rows <result folder> <start picture> <last picture> CLIP.mp4...
      the rows of RULE-CUTS.txt per clip in <result>/rows.jsonl (task 1316's clip_rows, unchanged)
  measure1328.py pair <result folder> LABEL BASE.mp4 ARM.mp4 LEFT_TEXT RIGHT_TEXT ARM.wav
      first pass (PSNR, PCC) in <result>/pairs.jsonl; pairs/<LABEL>.mp4, base left, arm right, labelled, 1280 wide
  measure1328.py crops <result folder> <start picture> OUT.jpg LABEL=CLIP.mp4...
      task 1316's fur-window crops (frames 6, 12, 24 at 2x)
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "t1316"))
import measure1316 as m  # noqa: E402

STREAM = ("-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params "
          "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0").split()
MODES = {"st": (STREAM, []), "st.sharp": (STREAM, ["-vf", m.SHARPEN]),
         "me": (m.ENC, []), "me.sharp": (m.ENC, ["-vf", m.SHARPEN])}


def cmd_export(out, mode, items):
    enc, vf = MODES[mode]
    clips = Path(out) / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    for item in items:
        short, base = item.split("=", 1)
        base = Path(base)
        rec = json.loads(base.with_name(base.name + ".json").read_text())
        w, h = rec["size"]
        assert (w, h) == (m.W, m.H), rec["size"]
        yuv = base.with_name(base.name + ".yuv")
        assert yuv.stat().st_size == rec["frames"] * w * h * 3 // 2, (short, yuv.stat().st_size)
        wav = clips / f"{short}.wav"
        if not wav.exists():
            wave = np.load(base.with_name(base.name + ".aud.npy"))
            wave = wave.reshape(-1, wave.shape[-1]) if wave.ndim > 2 else wave
            if wave.ndim == 2 and wave.shape[0] < wave.shape[1]:
                wave = wave.T
            pcm = np.clip(np.rint(wave.astype(np.float32) * 32767.0), -32768, 32767).astype("<i2")
            ch = 1 if pcm.ndim == 1 else pcm.shape[1]
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", str(rec["sampling_rate"]), "-ac",
                            str(ch), "-i", "-", str(wav)], input=pcm.tobytes(), check=True)
        dst = clips / f"{short}.{mode}.mp4"
        if dst.exists():
            continue
        tmp = clips / f".{short}.{mode}.tmp.mp4"
        m.ff("-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", m.FPS, "-i", yuv, *vf, "-an", *enc,
             "-movflags", "+faststart", tmp)
        tmp.rename(dst)
        print("export", dst, dst.stat().st_size, flush=True)


def cmd_check(out, clips):
    bad = 0
    for clip in clips:
        p = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries",
                            "stream=codec_type,start_time,nb_read_frames", "-of", "json", str(clip)],
                           capture_output=True, text=True, check=True)
        st = json.loads(p.stdout)["streams"]
        ok = (len(st) == 1 and st[0]["codec_type"] == "video" and int(st[0]["nb_read_frames"]) == 243
              and float(st[0]["start_time"]) == 0.0)
        bad += not ok
        print("check", "ok " if ok else "BAD", Path(clip).name, [(s["codec_type"], s.get("nb_read_frames"),
                                                                    s.get("start_time")) for s in st], flush=True)
    with (Path(out) / "check.txt").open("a") as f:
        f.write(f"{len(clips)} clips checked, {bad} bad\n")
    sys.exit(1 if bad else 0)


def cmd_pair(out, label, base, arm, left, right, wav):
    out = Path(out)
    dst = out / "pairs.jsonl"
    if label not in m.have(dst, "label"):
        a, b = m.read_y(base), m.read_y(arm)
        n = min(len(a), len(b))
        se = 0.0
        for t in range(n):
            se += float(np.mean((a[t].astype(np.float32) - b[t].astype(np.float32)) ** 2))
        idx = list(range(0, n, 8))
        pcc = float(np.corrcoef(a[idx].reshape(-1).astype(np.float32), b[idx].reshape(-1).astype(np.float32))[0, 1])
        row = {"label": label, "base": str(base), "arm": str(arm), "frames": n,
               "psnr": m.r3(10 * np.log10(255.0 ** 2 / max(se / n, 1e-9))), "pcc": round(pcc, 5)}
        del a, b
        with dst.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print("pair", row, flush=True)
    pairs = out / "pairs"
    pairs.mkdir(exist_ok=True)
    col = pairs / f"{label}.mp4"
    if not col.exists():
        def text(s):
            s = s.replace(":", "\\:").replace("'", "")
            return f"drawtext=text='{s}':x=8:y=8:fontsize=18:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=4"
        enc = "-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params mbtree=0".split()
        m.ff("-i", base, "-i", arm, "-i", wav, "-filter_complex",
             f"[0:v]scale=640:366,{text(left)}[a];[1:v]scale=640:366,{text(right)}[b];[a][b]hstack=inputs=2",
             "-map", "2:a", "-c:a", "aac", "-b:a", "192k", "-shortest", *enc, "-movflags", "+faststart", col)
    print("pair video", col, flush=True)


def main(argv):
    cmd, out = argv[0], argv[1]
    if cmd == "export":
        cmd_export(out, argv[2], argv[3:])
    elif cmd == "check":
        cmd_check(out, argv[2:])
    elif cmd == "rows":
        m.cmd_rows(out, argv[2], argv[3], argv[4:])
    elif cmd == "pair":
        cmd_pair(out, *argv[2:9])
    elif cmd == "crops":
        m.cmd_crops(out, argv[2], argv[3], argv[4:])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
