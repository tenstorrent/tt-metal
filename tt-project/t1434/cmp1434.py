#!/usr/bin/env python
"""t1434: the device rows of the two cells, from the driver's records and raw exports. Run under harness/bin/fasth3-cpu.
  a  hh-hht-10-f4-lr-s44: file v1t, text, 10 s 1344x768, 4 forwards at defaults on head 9ef37adb150f, against the
     dense clip of 12-07 (task #1427, same noise): noise and frame checksums, PSNR and PCC of the luma, a sheet of
     frames 0/8/24/120/236 (ours above, the dense clip below), and the clip's seconds split from its own record.
  b  oe-oet-6-f4-lr-s44: old Eros, 6 s at defaults: the default stage in its record.
Writes report.txt beside this file and the sheet under /home/smarton/fasth3/data/t1434/tmp.
"""
import json
import os
import sys

import numpy as np
from PIL import Image

D = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("T1434_OUT", "/home/smarton/fasth3/data/t1434/out")  # the override is for a dry run
REF = "/home/smarton/fasth3/data/t1427/out/hh/hh-hht-10-f4-eu-s44"
W, H = 1344, 768
lines = []


def say(x):
    lines.append(x)
    print(x)


def rec(path):
    return json.load(open(path + ".json")) if os.path.exists(path + ".json") else None


def log_of(label, name):
    """The clip's log lines on the low-res stage (the driver keeps the log in renders.jsonl, not in the record)."""
    path = f"{OUT}/{label}/renders.jsonl"
    rows = [json.loads(x) for x in open(path) if x.strip()] if os.path.exists(path) else []
    rows = [r for r in rows if r.get("name") == name]
    return [x for x in (rows[-1].get("log", []) if rows else []) if "low-res" in x or "upscale" in x]


def luma(path, frames):
    return np.memmap(path + ".yuv", dtype=np.uint8, mode="r", shape=(frames, H * 3 // 2, W))[:, :H]


def split(r):
    s = r.get("sections_s") or {}
    fw, den, dec = sum(r["step_s"]), s.get("denoising", 0.0), s.get("vae", 0.0)
    other = {k: v for k, v in s.items() if k not in ("denoising", "vae")}
    res = r["render_s"] - den - dec - sum(other.values())
    parts = " + ".join(f"{k} {v:.2f}" for k, v in sorted(other.items()))
    return (f"forwards {fw:.2f} s ({' '.join(f'{x:.2f}' for x in r['step_s'])}) + set-up {den - fw:.2f} + decode {dec:.2f} + "
            f"{parts} + residue {res:.2f} = {r['render_s']:.2f} s")  # fmt: skip


rc = 0
a, ref = rec(f"{OUT}/hh/hh-hht-10-f4-lr-s44"), rec(REF)
if a is None:
    say("a: no record of hh-hht-10-f4-lr-s44")
    rc = 1
else:
    say(f"a: {a['name']} on {a['tree'][:12]}, rendered {a['rendered_pst']}; request keys {a['request_env']}")
    say(f"   low-res forwards {a['lowres_forwards']} (latent {a['lowres_latent']}), {len(a['step_s'])} forwards, "
        f"video sigmas {a['video_sigmas']}, warnings {a['warnings']}")  # fmt: skip
    say(f"   log lines on a low-res stage: {log_of('hh', a['name']) or 'none'}")
    say(f"   noise equal to the dense clip of 12-07: {a['noise_sha256'] == ref['noise_sha256']}; sigmas equal: "
        f"{a['video_sigmas'] == ref['video_sigmas']}; latent sha {a['latent_sha256']} against {ref['latent_sha256']}; "
        f"frames crc32 {a['crc32']} against {ref['crc32']}")  # fmt: skip
    x, y = luma(f"{OUT}/hh/hh-hht-10-f4-lr-s44", a["frames"]), luma(REF, ref["frames"])
    mse = np.array([np.mean((x[i].astype(np.float32) - y[i]) ** 2) for i in range(len(x))])
    psnr = 10 * np.log10(255**2 / np.maximum(mse, 1e-9))
    pcc = float(np.corrcoef(x[::8].ravel().astype(np.float32), y[::8].ravel().astype(np.float32))[0, 1])
    say(f"   luma against the dense clip: PSNR of the whole clip {10 * np.log10(255**2 / max(mse.mean(), 1e-9)):.2f} dB, "
        f"worst frame {psnr.min():.2f} dB (frame {int(psnr.argmin())}), PCC {pcc:.5f} (every 8th frame), "
        f"identical frames {int((mse == 0).sum())} of {len(mse)}")  # fmt: skip
    say(f"   mean luma ours {x[::8].mean():.2f}, dense {y[::8].mean():.2f}")
    say(f"   seconds: {split(a)}; decode on the device {(a.get('decode_profile') or {}).get('device')}; host {a.get('host')}")
    idx = [0, 8, 24, 120, 236]
    sheet = np.concatenate([np.concatenate([v[i][::2, ::2] for i in idx], 1) for v in (x, y)], 0)
    os.makedirs("/home/smarton/fasth3/data/t1434/tmp", exist_ok=True)
    Image.fromarray(sheet).save("/home/smarton/fasth3/data/t1434/tmp/sheet-a.jpg", quality=90)
    say("   sheet: /home/smarton/fasth3/data/t1434/tmp/sheet-a.jpg (frames 0/8/24/120/236; ours above, dense below)")
    if a["lowres_forwards"] or a["warnings"] or a["noise_sha256"] != ref["noise_sha256"]:
        rc = 1

b = rec(f"{OUT}/oe/oe-oet-6-f4-lr-s44")
if b is None:
    say("b: no record of oe-oet-6-f4-lr-s44")
    rc = 1
else:
    say(f"b: {b['name']} on {b['tree'][:12]}, rendered {b['rendered_pst']}; request keys {b['request_env']}; weights {b['weights'][:12]}")
    say(f"   low-res forwards {b['lowres_forwards']} of {len(b['step_s'])} at latent {b['lowres_latent']}; frames {b['frames']}; "
        f"warnings {b['warnings']}")  # fmt: skip
    for x in log_of("oe", b["name"]):
        say("   log: " + x[:200])
    if b["lowres_forwards"] != 2 or b["lowres_latent"] != "32x56" or b["warnings"]:
        rc = 1
say(f"rows hold: {rc == 0}")
open(os.path.join(D, "report.txt"), "w").write("\n".join(lines) + "\n")
sys.exit(rc)
