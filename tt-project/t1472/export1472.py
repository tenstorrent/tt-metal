"""Task #1472 step 4: serving's stream export applied to a clip's lossless frames, by serving's own code.

  export1472.py <clip.yuv> <start picture.png> <out folder> <name> [frames, default 243] [width height, default 1344 768]

The code is sulphur's ltx-server at release 4b06e1466c68 (the release its stream boxes run, note dca8b31c929b3470),
unpacked read-only with `git archive` into /home/smarton/fasth3/data/t1472/ltx-server-4b06e1466c68: ToneHold from the
start picture (h3.tone_hold of mode h3-10eros-max), then h3_stream.encode_cmds: one ffmpeg process per filter of
h3.video_filter (hqdn3d, luma unsharp), then x264 with h3.x264_args. Frame 0 is not pinned (h3.pins_start(stream) is
false). Arms written as <name>-<arm>.mp4:
  e50    ToneHold + hqdn3d + unsharp 0.5   what the release's code gives a one-pass h3-10eros-max clip
  e25    ToneHold + hqdn3d + unsharp 0.25  the amount sulphur's note named (its two-pass stream value)
  e50nt  hqdn3d + unsharp 0.5, no ToneHold (stage X of the clip-start luma: ToneHold on and off)
  x264   x264 alone with serving's arguments (no ToneHold, no filter)
and <name>-export.json: ToneHold's luma lift and chroma gain per frame (frames 0-24, 120, the last), its start offset
and drift, the filters and the x264 arguments used. CPU only; run through fasth3-cpu."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SRV = "/home/smarton/fasth3/data/t1472/ltx-server-4b06e1466c68"
sys.path.insert(0, SRV)
from ltx_server import h3, h3_stream  # noqa: E402

MODE = "h3-10eros-max"


def encode(frames, vf, path, w, h):
    """frames (T, H*3//2, W) uint8 through serving's chain of ffmpeg processes into path."""
    cmds = h3_stream.encode_cmds(w, h, 24, vf, str(path), False)
    procs, prev = [], None
    for c in cmds:
        p = subprocess.Popen(c, stdin=subprocess.PIPE if prev is None else prev.stdout,
                             stdout=subprocess.PIPE if c is not cmds[-1] else None)
        if prev is not None:
            prev.stdout.close()
        procs.append(p)
        prev = p
    procs[0].stdin.write(frames.tobytes())
    procs[0].stdin.close()
    rcs = [p.wait() for p in procs]
    assert not any(rcs), (rcs, cmds)
    return cmds


def main():
    yuv, pic, out, name = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
    n = int(sys.argv[5]) if len(sys.argv) > 5 else 243
    w, h = (int(sys.argv[6]), int(sys.argv[7])) if len(sys.argv) > 7 else (1344, 768)
    out.mkdir(parents=True, exist_ok=True)
    raw = np.fromfile(yuv, dtype=np.uint8).reshape(n, h * 3 // 2, w)
    assert MODE in h3.TONE_HOLD_MODES and MODE not in h3.LUMA_MODES and not h3.pins_start(True)
    hold = h3.tone_hold(MODE, Image.open(pic))
    held, rows = raw.copy(), []
    for i in range(n):  # one frame a call: ToneHold keeps its state frame by frame, so this is the same as one run
        before = float(held[i, 16:h - 16, 16:w - 16].mean())
        hold(held[i:i + 1])
        after = float(held[i, 16:h - 16, 16:w - 16].mean())
        if i <= 24 or i in (48, 120, n - 1):
            rows.append({"frame": i, "luma_before": round(before, 3), "luma_after": round(after, 3),
                         "lift": round(after - before, 3), "chroma_gain": round(float(hold._cgain), 4)})
    rec = {"clip": str(yuv), "picture": str(pic), "mode": MODE, "release": "4b06e1466c68", "frames": n,
           "tone_hold": {"frames": hold._frames, "start_offset": round(hold._off, 3), "drift": round(hold._drift, 3),
                         "chroma_held": bool(hold._chold), "chroma_drift": round(float(hold._cdrift), 4), "rows": rows},
           "x264": list(h3.x264_args()), "arms": {}}
    vf50, vf25 = h3.video_filter(MODE), h3.video_filter(MODE, h3.STREAM_TWO_PASS_SHARPEN)
    assert vf50.endswith("unsharp=5:5:0.5:5:5:0") and vf25.endswith("unsharp=5:5:0.25:5:5:0"), (vf50, vf25)
    for arm, frames, vf in (("e50", held, vf50), ("e25", held, vf25), ("e50nt", raw, vf50), ("x264", raw, None)):
        path = out / f"{name}-{arm}.mp4"
        encode(frames, vf, path, w, h)
        rec["arms"][arm] = {"file": str(path), "vf": vf, "tone_hold": frames is held, "bytes": path.stat().st_size}
    (out / f"{name}-export.json").write_text(json.dumps(rec, indent=1))
    print("EXPORT", name, json.dumps({"start_offset": rec["tone_hold"]["start_offset"], "drift": rec["tone_hold"]["drift"],
                                      "lift_f0": rows[0]["lift"], "lift_last": rows[-1]["lift"],
                                      "chroma_gain_last": rows[-1]["chroma_gain"],
                                      "arms": {k: v["bytes"] for k, v in rec["arms"].items()}}))


if __name__ == "__main__":
    main()
