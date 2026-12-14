# t1831: fill SECTION-cells-base.md's placeholders (not @@NOW@@, which apply1831.py sets) -> SECTION-filled.md
from pathlib import Path

t = Path("SECTION-cells-base.md").read_text()
rows = Path("/home/smarton/fasth3/data/ref-8step-arms/out/read/rows.md").read_text().split("\n")
table = "\n".join(l for l in rows if l.startswith("|"))
F = {}
F["NOISE"] = "12 of 12"
F["JOBS"] = """
  - (e6) `t1831b-e6-1` (broker job 004, over 21:33 PST, exit 0): loaded the device weights arm (e) built, 3 clips.
  - (s7) `t1831b-s7-1` (broker job 006, over 21:48 PST): built the device weights for the v1.0 file at strength 0.7
    and ended with the job script's planned stop code 7, no clip (its log has no error line and its test passed; the
    broker counts the code as a failure). `t1831b-s7-2` (broker job 012, over 22:03 PST, exit 0): 3 clips.
  - (v11) `t1831b-v11-1` (broker job 023, over 22:26 PST, exit 0): built its device weights, 3 clips.
  - (ep) `t1831b-ep-1` (broker job 027, over 22:44 PST, exit 0): 3 clips.
  Every job stayed under its 600 s limit; no device fault."""
F["ANSWER"] = """yes. Arm (s7), the 8-step v1.0 file at strength 0.7 with shifts 12 / 3, is the first arm in the
order that passes: level kept 3 of 3, held 3 of 3, look clean 3 of 3, soft on none.

- (e6) shifts 6 / 3, strength 1.0: level kept 3 of 3 | held 3 of 3 | look clean 0 of 3 | middles 119.3 / 119.2 / 120.3: does not pass.
- (s7) strength 0.7, shifts 12 / 3: level kept 3 of 3 | held 3 of 3 | look clean 3 of 3 | middles 118.4 / 119.0 / 119.5: passes.
- (v11) the v1.1 file, strength 1.0: level kept 0 of 3 | held 3 of 3 | look clean 2 of 3 | middles 76.2 / 92.2 / 84.4: does not pass.
- (ep) sparse values forced, strength 1.0: level kept 3 of 3 | held 3 of 3 | look clean 0 of 3 | middles 121.9 / 122.6 / 121.9: does not pass.

On record for the same seeds: arm (a), 4 forwards as served, middles 67.6 / 83.2 / 78.7; arm (e), the 8-step v1.0
file at strength 1.0 with shifts 12 / 3, middles 120.3 / 119.8 / 122.3 with doubled objects."""
F["TABLE"] = table
F["READ"] = """What the six frames show, per arm (read by eye on the full-size frames and the look pages):

- (e6): the authors' fl2v shifts do not remove the doubling. Seed 42: sign text and price tag doubled at f60, part of
  a second product box at the right edge from f24. Seed 43: sign text doubled at f24-f60, price tag doubled at f60,
  box text doubled at f120. Seed 44: sign text doubled at f24-f60, panels of the sheet's cat in the frame at f120,
  f180 and f235.
- (s7): one sign, one price tag and one product box at all six frames on all three seeds, no sheet panel, and the
  sign text is the start picture's. The cat walks in from the left and crosses the table (on screen at f60 and f120
  on all three seeds). One remark: on seed 42 the price tag's first digit is unsteady at f8-f24 (it reads 54, then
  94 as in the picture); that is not a doubled tag and the rule does not count it. Its level sits 9 to 10 under the
  picture, 1 to 3 under arm (e), and its sharpness is 0.95 to 1.02 of arm (a)'s.
- (v11): the v1.1 file at strength 1.0 does not keep the level: the curve falls to 76 by frame 24 on seed 42, like
  arm (a). Its look is clean on seeds 42 and 43; on seed 44 the shot cuts to another camera angle at f60-f180 and a
  panel of the sheet's cat is pasted on the sign at f235.
- (ep): with the sparse values forced the level is the highest of all arms, and the doubling is as strong as arm
  (e)'s: doubled sign text and price tags on all three seeds, a repeated product box on seeds 43 and 44, sheet
  panels in the frame on seed 44 at f120, f180 and f235.

What the look points to: the doubling goes with the v1.0 adapter at full strength at 8 forwards. Arms (e), (e6) and
(ep) all ran it at 1.0 and all double; neither the shifts nor the attention schedule changes that. At strength 0.7
the doubling is gone and the level stays. Whether the v1.1 file's clean look at 1.0 comes with its dark level, as in
arm (a), was not tested apart.

Limits of this read: one scene (one sheet, one start picture), three seeds, a start picture only (no last picture),
frames read by eye at six points. No VBench, no background-stability measure and no seconds were read."""
F["FIX"] = """arm (s7). Nothing was sent to the serving project by this task.

- File: `minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors`, 1,383,677,808 bytes, sha256
  9bac880b1a5d7ac052171cf6cce769f0cceaaa42ffa51de4b8e41143a2bdd2d2, public on Hugging Face
  lightx2v/Minimax-h3-Turbo (the file arm (e) used).
- Forwards: 8 (`num_inference_steps=9`), against 4 as served.
- Shifts: video 12 / audio 3. Strength: `lora_strength=0.7`.
- As the read ran it: `MiniMaxH3TurboPipeline.create_pipeline(lora_path=<file>, lora_strength=0.7, video_shift=12.0,
  audio_shift=3.0)`, task ref2va on the reference transformer, references = the sheet + the start picture anchored
  'first', dense attention (`H3_SOL_ATTN` unset), MINIMAX_H3_DYNAMIC_LENGTH=0, tree ltx-rt b5fe2096ada7. No pipeline
  change was needed.
- Device weights: a box builds them once for the file at this strength (cache entry
  `transformer_ref_resident_adaln_minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16_9bac880b1a5d_x0.7`); here that took
  one job of its own under the 600 s limit, and the clips came from a second job.
- Still owed before it is served, none of it run here: the same read with first + last pictures and on a second
  scene, the background-stability and VBench rows against arm (a), and the seconds per clip of 8 forwards against 4."""
for k, v in F.items():
    assert "@@" + k + "@@" in t, k
    t = t.replace("@@" + k + "@@", v.strip("\n") if k != "JOBS" else v.rstrip("\n"))
assert t.count("@@") == 2, t.count("@@")  # only @@NOW@@ is left
Path("SECTION-filled.md").write_text(t)
print("filled", len(t), "chars;", t.count("\n"), "lines")
