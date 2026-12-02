#!/usr/bin/env python3
"""table1170.py (task #1170): the per-forward table from rope1170.py's rows.jsonl, beside task #1162's device rows.

  python3 -I table1170.py <out/rows.jsonl>      prints the table (plain text)

The #1162 numbers are copied from /home/smarton/fasth3/private/turbo-sampler/DIFF.txt, section TEXT SCENE, EVERY
FORWARD ON ComfyUI'S OWN INPUT (blx04 job 250): PCC of the clean estimate against ComfyUI's saved x0-<n>, the device
fed ComfyUI's saved inputs. Arm x: our RoPE frequencies. Arm y: ComfyUI's. Reads JSON only.
"""
import json
import sys

DEVICE = {  # forward: (x video, x audio, y video, y audio, x-against-y video, x-against-y audio)
    1: (0.99403, 0.95771, 0.99374, 0.98676, 0.9962, 0.9299),
    2: (0.99227, 0.98249, 0.99043, 0.98707, 0.9884, 0.9865),
    3: (0.99440, 0.99113, 0.99465, 0.98443, 0.9952, 0.9837),
    4: (0.99285, 0.98280, 0.99399, 0.98561, 0.9946, 0.9922),
}
DEVICE_XY_RAW = {1: (0.99784, 0.98986), 2: (0.99395, 0.99659), 3: (0.99747, 0.99363), 4: (0.99706, 0.99552)}

rows = {}
for line in open(sys.argv[1]):
    if line.strip():
        row = json.loads(line)
        rows[(row["arm"], row["forward"])] = row
ours = [rows[("ours", n)] for n in sorted(DEVICE) if ("ours", n) in rows]
control = rows.get(("control", 1))

print("PCC of the clean estimate against ComfyUI's saved x0 (ErosMax low-step file, text scene, seed 42, 448x256).")
print("Every row runs on ComfyUI's own saved input of that forward.")
print()
print("forward  sigma video/audio | ComfyUI, our RoPE (CPU) | device, our RoPE (x) | device, ComfyUI's RoPE (y) | device x against y")
print("                           | video    audio          | video    audio      | video    audio            | video   audio")
for row in ours:
    n = row["forward"]
    d = DEVICE[n]
    print(f"{n:<8} {row['sigma_video']:.4f} / {row['sigma_audio']:.4f}   | {row['clean_video']['pcc']:.5f}  {row['clean_audio']['pcc']:.5f}"
          f"        | {d[0]:.5f}  {d[1]:.5f}    | {d[2]:.5f}  {d[3]:.5f}          | {d[4]:.4f}  {d[5]:.4f}")
print()
print("PCC of the raw model output (each stream's own velocity) under the same change of RoPE frequencies.")
print("forward | ComfyUI ours against ComfyUI (CPU) | device x against device y")
print("        | video    audio                     | video    audio")
for row in ours:
    n = row["forward"]
    print(f"{n:<7} | {row['raw_video']['pcc']:.5f}  {row['raw_audio']['pcc']:.5f}                   | {DEVICE_XY_RAW[n][0]:.5f}  {DEVICE_XY_RAW[n][1]:.5f}")
print()
print("Relative error and least-squares scale of the clean estimate, ComfyUI under our RoPE against ComfyUI:")
for row in ours:
    print(f"forward {row['forward']}: video rel err {row['clean_video']['rel_err']:.4f} scale {row['clean_video']['scale']:.4f}; "
          f"audio rel err {row['clean_audio']['rel_err']:.4f} scale {row['clean_audio']['scale']:.4f}; "
          f"formula check rel err video {row['formula_check_video']['rel_err']:.1e} audio {row['formula_check_audio']['rel_err']:.1e}; "
          f"read the {row['inv_freq_read']} frequencies {row['inv_freq_reads']} times; {row['seconds']:.0f} s")
if control:
    print()
    print(f"Control (forward 1 with the file's own frequencies, same driver): bit-equal to ComfyUI's saved output: {control['output_bit_equal_to_saved']}; "
          f"clean estimate PCC video {control['clean_video']['pcc']:.6f} audio {control['clean_audio']['pcc']:.6f}; "
          f"raw output PCC video {control['raw_video']['pcc']:.6f} audio {control['raw_audio']['pcc']:.6f}; {control['seconds']:.0f} s")
secs = [r["seconds"] for r in ours] + ([control["seconds"]] if control else [])
if secs:
    print(f"CPU: {sum(secs) / len(secs) / 60:.1f} min a forward on 4 threads (wall), {sum(secs) / 60:.0f} min for {len(secs)} forwards.")
