"""t1030: writes ladder_verdict.json (read by post_exact.py page). The face calls and the wording are an AI's look at the
6x zooms of frames 150-155 (look/zoom.py), written at 22:36 PST 11-29; the shimmer numbers are filled in from
ladder/shimmer.jsonl (the page's medium crf 20 copies) and ladder/shimmer_by_encode.jsonl (lossless and the pipeline's
export preset), so no number here is typed by hand.   python ladder_verdict.py
"""
import json
import os
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
LAD = pathlib.Path("/home/smarton/fasth3/private/dense-parity-v1t/ladder")


def rows(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


enc = {r["what"]: r for r in rows(LAD / "shimmer_by_encode.jsonl")}
cop = {r["clip"]: r for r in rows(LAD / "shimmer.jsonl")}


def u(stem):  # the pipeline's export preset (x264 ultrafast crf 20)
    return f'{enc[f"{stem} ultrafast crf 20"]["shimmer"]:.3f}'


def ll(stem):  # as rendered
    return f'{enc[f"{stem} lossless"]["shimmer"]:.3f}'


def c(stem, key="shimmer"):  # the page's copy; its file name has <n>f where the source has f<n>
    x = cop[stem + ".mp4"][key]
    return f"{x:.3f}" if key == "shimmer" else x


S4, S8, S12, SL = u("served_s6_f4"), u("served_s6_f8"), u("served_s6_f12"), u("served_s6_f8_lcm")
E4, E8, E12, EL, EH = u("exact_s6_f4"), u("exact_s6_f8"), u("exact_s6_f12"), u("exact_s6_f8_lcm"), u("exact_s6_f4_hoststate")
X4, X12 = u("exact_ex4_f4"), u("exact_ex4_f12")
psnr = dict(x.split(":") for x in (LAD / "psnr_exact_4f_device_state_vs_host_state.txt").read_text().split()[1:])
RULE = json.loads((HERE / "shift_verdict.json").read_text())["rule"].split(" A 'best 4-forward setting'")[0]

v = {
    "first_line": "seed-6 face holds: exact settings: at none of 4, 8 or 12 forwards (12 is the nearest); served settings: at "
                  "none of 4, 8 or 12 forwards; LCM-like 8 forwards (this task's own step, not checked against ComfyUI's): no "
                  "with either. The noise does not go away by 12 forwards in one pass at 1344x768.",
    "summary": "On seed 6 the face does not hold at 4, 8 or 12 forwards, with the exact or the served numeric settings, nor with "
               f"an LCM-like 8-forward step. More forwards lower the shimmer (pipeline export preset: served settings {S4}, {S8}, "
               f"{S12} at 4, 8, 12 forwards; exact settings {E4}, {E8}, {E12}) but at 12 forwards it is still well above full "
               "H3's 0.062, and the same streaks lie across the small face in every clip. The old case 4 (hedgehog and rabbit) "
               "is whole at every step count. Rendered by blx04 broker jobs 547 (exact settings, 22:00-22:06 PST 11-29) and 549 "
               "(served settings, 22:07-22:11 PST): dense, 10 s, 1344x768, shift 12/3, one model load a job.",
    "rule": RULE,
    "faces": {
        "served_s6_4f": "no (dark streaks across eyes and mouth in all six frames, moving each frame)",
        "served_s6_8f": "no (streaks across the eyes in four of six frames; glasses show in the last two)",
        "served_s6_12f": "no (another figure, dark hood; streaks across the whole face in the last three frames)",
        "served_s6_8f_lcm": "no (another room and woman; streaks across the eyes in the first three frames, soft after)",
        "exact_s6_4f": "no (a smear with streaks; eyes and mouth are blotches that change each frame)",
        "exact_s6_8f": "no (streaks across the eyes in all six frames, changing shape)",
        "exact_s6_12f": "no (the nearest: one face in all six frames with eyes, nose and mouth in place, but red blotches on "
                        "forehead and cheek and the glasses come and go)",
        "exact_s6_4f_hoststate": "no (broken the same way as the device-state clip)",
        "exact_s6_8f_lcm": "no (another room and woman; a light bar and streaks across eyes and nose in four of six frames)",
        "served_ex4_4f": "yes", "served_ex4_8f": "yes", "exact_ex4_4f": "yes", "exact_ex4_8f": "yes", "exact_ex4_12f": "yes",
        "exact_ex4_8f_lcm": "yes",
    },
    "notes": [
        "Notes.",
        "- What ran. blx04 broker jobs 547 (exact settings, 9 clips, 22:00-22:06 PST 11-29) and 549 (served numeric settings "
        "exported lossless, 6 clips, 22:07-22:11 PST), each one model load, on the snapshot of ltx-rt commit 4dd5215c522c: dense, "
        "10 s (243 frames), 1344x768, shift 12/3, Euler on the device unless the row names another sampler. Every clip of a case "
        "starts from the same prompt and noise (results.jsonl holds the noise hashes). The card says 8-12 steps: 12 is taken as "
        "the card's count. The served-settings rows are an extra beside the exact ladder; none was rendered for case 4 at 12 "
        "forwards.",
        "- Why this ladder's numbers differed from the shift table's (0.134 against 0.163 for the same settings): the export "
        f"encode, nothing else. The same render of seed 6 at 4 forwards with the served settings reads {ll('served_s6_f4')} as "
        f"rendered (lossless), {S4} in the pipeline's export preset (x264 ultrafast crf 20; the shift table's own export of these "
        f"settings reads 0.163) and {c('served_s6_4f')} in this folder's copy (x264 medium crf 20). The encoder smooths part of "
        "the frame-to-frame noise away, medium more than ultrafast. The number that compares with the chat agent's 0.163 (and "
        "its 0.138, 0.083, 0.093 and full H3's 0.062) is the pipeline-preset one, the first number of each row above; the "
        f"copies' numbers compare only with each other. The 8-forward served row checks it: {S8} here, 0.143 in the shift table. "
        f"At 12 forwards: served {ll('served_s6_f12')} lossless, {S12} pipeline preset, {c('served_s6_12f')} copy; exact "
        f"{ll('exact_s6_f12')}, {E12}, {c('exact_s6_12f')} (shimmer_by_encode.jsonl).",
        f"- Shimmer by step count on seed 6, pipeline export preset: served settings {S4}, {S8}, {S12} at 4, 8, 12 forwards; "
        f"exact settings {E4}, {E8}, {E12}. It falls with the forwards and the detail number rises (served "
        f"{c('served_s6_4f', 'detail')} to {c('served_s6_12f', 'detail')}, exact {c('exact_s6_4f', 'detail')} to "
        f"{c('exact_s6_12f', 'detail')}), but at 12 forwards it is still {E12}-{S12} against full H3's 0.062 (the chat agent's "
        "number, as given to this task). The noise does not go away at any step count tried.",
        f"- Exact against served settings at the same step count, pipeline export preset: {E4} against {S4} at 4 forwards, {E8} "
        f"against {S8} at 8, {E12} against {S12} at 12, and the same face call in every pair. The exact settings lower the "
        "shimmer a little at 8 and 12 forwards and do not at 4. A forward takes about 3.5 s with the exact settings against "
        "about 2.0 s (data only).",
        "- The damage has one form in all nine seed-6 clips: streaks 2-3 px high across the eye and mouth band of a face about "
        "30 px tall, changing from frame to frame. Step count, numeric settings, fp32 latents on the host and the LCM-like step "
        "all leave it. Whether the reference model in torch shows the same streaks at this size is the sister task's answer "
        "(#1029).",
        "- From pure noise each step count gives another sample: the 12-forward renders show another figure (dark hood), the "
        "LCM-like ones another room (stone door frame, a gray-haired woman with glasses). Each row's crops are judged on their "
        "own, not as one face at rising quality.",
        "- Latents on the host (approximations.md item a3: the latents and the Euler update kept in fp32 on the host instead of "
        f"bf16 on the device), exact settings, 4 forwards: shimmer {EH} against {E4}, the face broken the same way; the two clips "
        f"differ by {float(psnr['average']):.1f} dB PSNR (luma {float(psnr['y']):.1f}), another sample of the same scene. The "
        "bf16 latents are not the cause.",
        "- LCM. The tree has no LCM sampler (git grep -i lcm in models/tt_dit at 4dd5215c522c finds nothing). The two _lcm rows "
        "use this task's own host-side step in a private copy of the tree, written before the order not to build one: after each "
        "forward the predicted clean latent is kept and fresh noise at the next sigma is mixed in (x = (1 - s_next) x0 + s_next "
        "noise), on the Euler row's 8-forward sigmas. It is not checked against ComfyUI's sample_lcm (noise stream, seed "
        f"convention), so these rows do not measure the card's sampler. They read: shimmer {SL} (served) and {EL} (exact) against "
        f"{S8} and {E8} for Euler at 8 forwards, more detail ({c('served_s6_8f_lcm', 'detail')} and "
        f"{c('exact_s6_8f_lcm', 'detail')} against {c('served_s6_8f', 'detail')} and {c('exact_s6_8f', 'detail')}), the face "
        "still streaked. A real LCM sampler takes: the step in the pipeline's sampler loop for the video and the audio latents "
        "(two scaled adds on the device and one noise tensor a step, drawn on the host before the loop), ComfyUI's noise "
        "convention, and a parity test against ComfyUI's sample_lcm on fixed inputs.",
        "- Old case 4 (hedgehog and rabbit, seed 42): both faces whole in all six frames of all six clips; shimmer "
        f"{c('exact_ex4_4f')}-{c('served_ex4_8f')} in the copies ({X4} at 4 and {X12} at 12 forwards in the pipeline preset, "
        f"exact settings); the detail number rises with the forwards (exact {c('exact_ex4_4f', 'detail')}, "
        f"{c('exact_ex4_8f', 'detail')}, {c('exact_ex4_12f', 'detail')}; LCM-like {c('exact_ex4_8f_lcm', 'detail')}). A still "
        "close shot of two big faces does not show the fault at any step count.",
        "- Not this task's data, for context: the chat agent's 768x768 clips of the seed-6 prompt (0.59 megapixel) measure 0.083 "
        f"at 8 forwards and 0.093 at 4, and that face holds. At 1344x768 no step count up to 12 gets there ({E12}-{S12}). The "
        "card's recipe (first pass at 0.4-0.6 megapixel, learned latent upscaler, second pass of 3 steps) is task 1033's build.",
        "- Render seconds are data only (no speed comparison was made): served settings about 9.2 s, 16.4 s and 23.8 s for 4, 8 "
        "and 12 forwards in a warm process; exact settings 16.6 s, 30.3 s and 44.3 s; each job's first clip includes warm-up "
        "(23.1 s and 37.2 s).",
        "- Record: the 4-forward verdict of this model at 10 s was never finished (tasks 893 and 948 are held on the user's "
        "study pause).",
        "- Files: <settings>_<case>_<forwards>f[_lcm|_hoststate].mp4 (s6 = seed 6, ex4 = old case 4, seed 42; with sound), "
        "index.html (clips and crops side by side), look_*.jpg (all rows of a case on one sheet), stills/ (frames and the 2x "
        "face crops of frames 150-155), shimmer.jsonl (the copies), shimmer_by_encode.jsonl (lossless and pipeline preset), "
        "psnr_exact_4f_device_state_vs_host_state.txt.",
    ],
}
t = HERE / "ladder_verdict.json.tmp"
t.write_text(json.dumps(v, indent=1) + "\n")
os.replace(t, HERE / "ladder_verdict.json")
print(v["first_line"])
