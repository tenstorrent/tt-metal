#!/usr/bin/env python3
# t1870, project host: writes the packet's cpu-ref/REF.md (the constructed CPU reference's rows beside the device's,
# with the digests of forward 1's start state) from cmp1870.json and startdig1870.md, and copies both JSONs beside it.
#   python3 -I tt-project/t1870/refmd1870.py   (then gen1870.py --all, which appends REF.md to the README)
import json, os, shutil, subprocess

D = "/home/smarton/fasth3/data/flash-fl-voice-cpu-ref"
P = "/home/smarton/fasth3/data/flash-fl-voice-packet/cpu-ref"
os.makedirs(P, exist_ok=True)
j = json.load(open(D + "/cmp1870.json"))
now = subprocess.run(["date", "+%H:%M PST %m-%d"], env={"TZ": "America/Los_Angeles", "PATH": "/usr/bin:/bin"},
                     capture_output=True, text=True).stdout.strip()
L = []
A = L.append
done = [f["forward"] for f in j["forwards"]]
A(f"## Constructed CPU reference: forward{'s' if len(done) > 1 else ''} {' and '.join(map(str, done))} beside the device (written {now})")
A("")
A("- Every row here is against a **constructed reference**, not an authors' run: the official ref2va pipeline with the authors' "
  "Flash transformer (Video-Rebirth/hyperflow-h3-flash at dc67ea77), float32, dense, CPU, with the position ids of the two "
  "pictures rewritten the way our port places anchored pictures. The authors' release, as read for this task, lists ref2va and fl2va as separate modes (its README lines 21-22) and "
  "no first + last + voice mode to run. "
  "Task 1841's native control is a different thing and is kept apart.")
A("- Device side: arm v6's dump, seed 42, 6-forward schedule, tree ltx-rt bd5ff4ccf50e (build key 7521c0d87053), which pads the "
  "voice with zeros before the voice encoder (before ltx-rt 0ef5cfaa8ead). The reference encodes the voice at its own length. "
  "So the voice rows' difference below includes that pad.")
A("- Forward 2 of the reference is fed with the reference's own forward 1 output (its own step), not with the device's."
  if len(done) > 1 else "- Forward 2 of the reference (fed with its own forward 1 output) is still running on yyz2-d26u08.")
A("")
A("| Forward | Row group | Rows | Input x: cos / rel L2 | Velocity out: cos / rel L2 | After the step: cos / rel L2 |")
A("|---|---|---|---|---|---|")


def c(s):
    return f"{s['cos']:.6f} / {100 * s['rel_rms']:.2f} %" if s else "-"


for f in j["forwards"]:
    i, o, a = f["inputs"], f["outputs"], f.get("after_step", {})
    A(f"| {f['forward']} | video target | {i['x video']['rows']} | {c(i['x video'])} | {c(o['v video'])} | {c(a.get('video'))} |")
    A(f"| {f['forward']} | audio target | {i['xa audio']['rows']} | {c(i['xa audio'])} | {c(o['va audio'])} | {c(a.get('audio'))} |")
    A(f"| {f['forward']} | picture rows (both endpoints) | {i['x picture-ref']['rows']} | {c(i['x picture-ref'])} | not denoised | - |")
    A(f"| {f['forward']} | voice rows | {i['xa voice-ref']['rows']} | {c(i['xa voice-ref'])} | not denoised | - |")
A("")
for f in j["forwards"]:
    A(f"- Forward {f['forward']}: time levels equal on both sides: {f['timestep'].get('equal', f['timestep'].get('levels_equal', 'see cmp1870.json'))}; "
      f"seconds: device {f['seconds']['device']}, reference {f['seconds']['authors']:.0f} (CPU, nice 19, not a timing).")
s = j["start"]
A(f"- Start rows of forward 1: noise of the video target and of the audio target bit-equal (max abs 0); first picture rel L2 "
  f"{100 * s['first-picture']['rel_rms']:.2f} %, last picture {100 * s['last-picture']['rel_rms']:.2f} %, voice rows "
  f"{100 * s['voice-ref']['rel_rms']:.2f} % (cos {s['voice-ref']['cos']:.4f}). Layout (positions, token tags, indices) equal: "
  f"{j['ref_layout']['equals_device_layout']}.")
A("")
A("### Digests of forward 1's start state, device beside constructed reference (ltx-rt-mac's note 14e2619b8e43ece6 asks for them)")
A("")
A("sha256 of each part's float32 little-endian bytes (first 16 hex digits; the full digests are in `cpu-ref/startdig1870.json`).")
A("")
L.extend(open(D + "/startdig1870.md").read().rstrip("\n").split("\n"))
A("")
A("- Reading: the non-voice start is **matched bit for bit only in the noise and the layout**. The picture (endpoint) rows are each "
  "side's own picture encode and differ by 1.3 %. The device's prompt embeddings were not dumped, so "
  "the text start is **not shown as matched**: only the reference's digest exists. A matched non-voice start in ltx-rt-mac's "
  "sense is therefore not given by this pair; an audio-velocity error read from it carries the picture rows' 1.3 % and an "
  "unmeasured text difference besides the voice rows.")
A("- Files: `cpu-ref/cmp1870.json` (all rows), `cpu-ref/startdig1870.json`, `cpu-ref/startdig1870.md`. The tensors stay on the "
  f"project host: `{D}/dev-v6/` (device) and `{D}/ref-flv-s42/` (reference; forward00.pt sha256 on both ends equal).")
open(P + "/REF.md", "w").write("\n".join(L) + "\n")
for n in ("cmp1870.json", "startdig1870.json", "startdig1870.md"):
    shutil.copyfile(D + "/" + n, P + "/" + n)
print(f"{now}: {P}/REF.md written, {len(L)} lines, forwards {done}")
