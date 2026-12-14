"""mkrows1870.py: ROWS-flv.md of task 1870 from the packet's raw results (reads/rows-video.json, reads/snd/*.jsonl).
The numbers are filled from the files; the look texts are helper R's own words from the sheets opened on 2026-12-14.
Use: python3 mkrows1870.py > ROWS-flv.md"""
import json

P = "/home/smarton/fasth3/data/flash-fl-voice-packet/reads/"
R = json.load(open(P + "rows-video.json"))
A, PR = R["arms"], R["pairs"]
V = {json.loads(ln)["name"].split("-")[0]: json.loads(ln) for ln in open(P + "snd/voice.jsonl")}
M = {json.loads(ln)["name"].split("-")[0]: json.loads(ln) for ln in open(P + "snd/measures.jsonl")}
ARMS = ("v6", "t6", "v4", "t4", "p6")
TW = {"v6": "t6", "v4": "t4", "p6": "v6"}
NAME = {"v6": "v6 = first + last + voice at 6 forwards", "t6": "t6 = its twin without the voice",
        "v4": "v4 = first + last + voice at 4 forwards", "t4": "t4 = its twin without the voice",
        "p6": "p6 = a prompt-form arm of FastH3's own (v6 with the base card's tagged prompt form)"}
L = []
w = L.append


def cs(a):
    return V[a]["cos_voice_span"]


def snd(a):
    return A[a]["sound"]


w("# ROWS-flv: task 1870, native HyperFlow H3 Flash, first + last pictures with a reference voice, hedgehog case (for ltx-rt-mac)")
w("")
w("Written 2026-12-14 03:30 PST by helper R (run 7312). Seed 42, 243 frames 1344x768 at 24 fps (10.125 s), read from the raw frames.yuv and audio.npy of each arm on yyz2-d30u08 (tree bd5ff4ccf50e). One seed: first-pass numbers and looks. Rows and plain looks only; the quality calls are ltx-rt-mac's.")
w("")
w("Arms: " + "; ".join(NAME[a] for a in ARMS) + ". Noise is the same in v6 and t6. p6 is never 'the served case'.")
w("Pictures: the box's files in /mnt/raid/smarton/fasth3-t1793/in/pics/ have the same sha256 as anchor-first.png (ddf36130...) and anchor-last.png (049fa3e5...) of /home/smarton/fasth3/data/t1543/lxr-rfl/; judge1870.py stops if they do not.")
w("Tools: tt-project/t1870/judge1870.py + judge1870.sh (h3_clip_measures.picture_offsets / still_flicker / picture_luma from the tree, unchanged; reader after t1793/read1793.py), snd1870.py + snd1870.sh (t1735/measure1735.py unchanged on yyz2-c31u02, the route of t1842/snd1842.sh), mkrows1870.py (this file's tables). Raw results: reads/rows-video.json, reads/snd/measures.jsonl, reads/snd/voice.jsonl.")
w("")
w("## a. First and last frame against the two pictures")
w("")
w("luma lines are read on raw clips; the serving host corrects them for users")
w("")
w("Luma offset = clip minus picture, grey levels of the stored Y (tv range 16-235; x 1.164 for full range), on the still pixels (picture_offsets). Detail = variance of the Laplacian as a share of the first picture's. Last frame = f242: PSNR on RGB 8 bit of the raw frame against the last picture (and on stored Y); its luma offset is the mean over all pixels inside a 16 px margin.")
w("")
w("| arm | luma f0 | luma f8 | luma f24 | luma f120 | detail f0 / f8 / f24 / f120 | f0 PSNR vs first (RGB dB) | last PSNR vs last (RGB dB) | last PSNR (Y dB) | last luma offset |")
w("|---|---|---|---|---|---|---|---|---|---|")
for a in ARMS:
    r = A[a]
    lo, d = r["first_luma_offset"], r["first_detail_share"]
    w("| %s | %.2f | %.2f | %.2f | %.2f | %.2f / %.2f / %.2f / %.2f | %.2f | %.2f | %.2f | %.2f |" % (
        a, lo["0"], lo["8"], lo["24"], lo["120"], d["0"], d["8"], d["24"], d["120"], r["first_frame0_psnr_rgb"],
        r["last_psnr_rgb"], r["last_psnr_y_stored"], r["last_luma_offset"]))
w("")
w("Arm minus twin: " + "; ".join(
    "%s - %s: luma f0 / f8 / f24 / f120 = %s grey levels, last-frame PSNR %+.2f dB" % (
        a, b, " / ".join("%+.2f" % (A[a]["first_luma_offset"][f] - A[b]["first_luma_offset"][f]) for f in ("0", "8", "24", "120")),
        A[a]["last_psnr_rgb"] - A[b]["last_psnr_rgb"]) for a, b in TW.items()) + ".")
w("")
w("PSNR (stored Y, dB) of single frames against the pictures: how the clip leaves the first and arrives at the last.")
w("")
w("| arm | vs first: f0 / f1 / f2 / f4 / f8 / f24 | vs last: f200 / f232 / f236 / f238 / f240 / f241 / f242 |")
w("|---|---|---|")
for a in ARMS:
    lv, ar = A[a]["leave_psnr_y"], A[a]["arrive_psnr_y"]
    w("| %s | %s | %s |" % (a, " / ".join("%.1f" % lv[f] for f in ("0", "1", "2", "4", "8", "24")),
                           " / ".join("%.1f" % ar[f] for f in ("200", "232", "236", "238", "240", "241", "242"))))
w("")
w("## b. Motion and joins")
w("")
w("Step = mean |frame n+1 - frame n| over the whole frame, stored grey levels. Sheets: clips/sheet-<arm>-s42.jpg (both pictures beside f0 and f242, 16 frames across the clip, and the frames around the two largest steps).")
w("")
w("| arm | mean step | largest steps (frame: levels) | smallest step (frame: levels) | mean step at frames 8k | largest jump of a frame's mean luma | still-pixel share | steps f0>f1 / f1>f2 / f2>f3 |")
w("|---|---|---|---|---|---|---|---|")
for a in ARMS:
    r = A[a]
    w("| %s | %.2f | %s | %s | %.2f | %.2f | %.2f | %s |" % (
        a, r["step_mean"], ", ".join("%d: %.2f" % (k, v) for k, v in r["step_max"][:3]), "%d: %.2f" % tuple(r["step_min"][0]),
        r["step_at_8k"], r["mean_y_jump_max"], r["still_share"], " / ".join("%.2f" % v for v in r["step_series"][:3])))
w("")
w("Chunk joins: decode chunk borders were not looked up in the tree. The step series shows no seam: the steps at frames 8k are not above the clip's mean, the largest steps (4 to 6 levels, near f106-f134 and f207-f216) sit on the rabbit's fast moves on the sheets, no frame pair is frozen (smallest step 0.3 to 0.5), and no frame's mean luma jumps by more than 1.6 levels (no flash).")
w("")
w("Looks (the sheets of all five arms opened):")
w("- All five: the picture moves the whole clip. The hedgehog opens its eyes and arms and talks; from about f105 the rabbit turns, steps left to the green hose reel and gestures; f242 shows the last picture's pose (rabbit with open arms, hedgehog winking). No flash, no freeze, no cut on the sheets. The signs and the background stay sharp.")
w("- v6, t6, t4, p6: the framing stays the pictures' own all the way.")
w("- v4: the framing does not stay put. From about f16 to f113 the picture is pushed in (the Greenfield sign and the right-hand sign are larger, the right sign is cut by the edge); by f129 it is back at the pictures' framing. The number agrees: still-pixel share %.2f against %.2f to %.2f in the other arms. No single-frame cut shows in the step series (largest step %.2f)." % (
    A["v4"]["still_share"], min(A[a]["still_share"] for a in ARMS if a != "v4"), max(A[a]["still_share"] for a in ARMS if a != "v4"), A["v4"]["step_max"][0][1]))
w("- Opening (see f): f0 and f1 sit on the first picture; at f2 the hedgehog's eyes are open and its mouth has changed in one frame step, in v6, t6 and v4 alike.")
w("")
w("## c. Voice likeness and loudness")
w("")
w("ECAPA cosine (t1735/measure1735.py's Speaker, 16 kHz mono) of the clip's sound against the reference voice /home/smarton/fasth3/data/flash-voice-authors/in/voice/voice.wav; line 0.68. The twins have no reference: they give the floor. The reference file against task 1735's set voice A reference: cosine %.4f (the same voice), so sA (measure1735.py as it is) reads the same thing. Loudness on the track as the pipeline returned it (audio.npy, 32 kHz, 2 channels): rms of the channel mean; peak and clipped share (|x| >= 0.999) over both channels." % V["reference"]["voice_file_vs_set_A_ref"])
w("")
w("| arm | ECAPA vs reference (words' span) | whole track | sA (measure1735) | at or over 0.68 | rms dB | peak | clipped share % | quiet floor dB | words recognised |")
w("|---|---|---|---|---|---|---|---|---|---|")
for a in ARMS:
    v, s = V[a], snd(a)
    w("| %s | %.3f | %.3f | %.3f | %s | %.2f | %.3f | %.4f | %.1f | %d |" % (
        a, v["cos_voice_span"], v["cos_voice_whole"], v["sA"], "yes" if v["cos_voice_span"] >= 0.68 else "no (miss)",
        s["rms_db"], s["peak"], s["clipped_share_pct"], s["quiet_floor_db"], M[a]["words"]))
w("")
w("Arm against twin: " + "; ".join("%s - %s: ECAPA %+.3f, rms %+.1f dB" % (a, b, cs(a) - cs(b), snd(a)["rms_db"] - snd(b)["rms_db"]) for a, b in TW.items()) + ".")
w("On record for scale (another case and prompt; not comparison rows): voice + first/last at 4 forwards 0.56 / 0.47 / 0.48 (task 1842, seeds 42-44), at 6 forwards 0.614 / 0.589 / 0.508 (task 1793).")
w("All five tracks are full length (10.125 s) and carry the same two spoken lines (23 words each, the same order, word starts within 0.3 s of each other). The three voice arms peak at full scale (1.0) and have clipped samples; the twins do not.")
w("")
w("## d. Lip fit (a look, not a number)")
w("")
w("Speech spans from the recognised words' times (reads/snd/measures.jsonl; the sound envelope's spans in rows-video.json agree within about 0.3 s): about 0.0-3.9 s (line 1), 4.5-5.1 s and 5.5-7.9 s (line 2), 8.7-9.8 s (its end). Sheets clips/lips-<arm>-s42.jpg: hedgehog face and rabbit face side by side, every 2nd frame for 0.75 s inside three spans, then quiet frames.")
w("")
w("| arm | look |")
w("|---|---|")
w("| v6 | Line 1 (f38-f54): the hedgehog's mouth opens and closes from frame to frame, the rabbit's stays shut. Line 2 (f152-f168) and its end (f212-f228): the rabbit's mouth opens, rounds and closes; the hedgehog's is shut in line 2 and holds one open smile that does not change at the end. A mouth moves with the speech in every span. |")
w("| t6 | The same pattern: the hedgehog's mouth moves in line 1 (f41-f57), the rabbit's in line 2 (f160-f176) and at the end (f217-f233), where the hedgehog holds an open smile. |")
w("| v4 | Line 1 (f38-f54): the hedgehog's mouth moves, the rabbit's is shut. Line 2 (f152-f168): the rabbit's mouth moves, and from f156 the hedgehog's mouth is open too, as a held smile that does not shape words. End (f212-f228): the rabbit's mouth moves, the hedgehog's is held open. |")
w("| t4 | sheet made (clips/lips-t4-s42.jpg), not opened in the time given. |")
w("| p6 | Line 1 (f9-f25 and f63-f79): the hedgehog's mouth opens and closes, the rabbit's is shut. Line 2 (f156-f172): the rabbit's mouth moves, the hedgehog's is shut. One mouth at a time. The end span is not on its sheet. |")
w("")
w("## e. Still-area flicker")
w("")
w("h3_clip_measures.still_flicker on the raw frames: mean |frame n+1 - frame n| on the still pixels, every 4th n from f24. Both scales: grey levels of the stored Y (tv range), and the same x 255/219 (full range).")
w("")
w("| arm | flicker, stored levels | flicker, full-range levels | still-pixel share | Console LightX2V, same clip and encode | at or under Console | ratio against the twin |")
w("|---|---|---|---|---|---|---|")
for a in ARMS:
    r = A[a]
    ratio = "%s/%s = %.2f" % (a, TW[a], PR[a + "/" + TW[a]]["flicker_ratio"]) if a in TW else "(twin)"
    w("| %s | %.3f | %.3f | %.2f | no Console figure exists for this clip | (none given) | %s |" % (a, r["still_flicker"], r["still_flicker_full"], r["still_share"], ratio))
w("")
w("No Console figure exists for this clip: this project's records (tt-project/t1809, t1543, t1842, t1870, quality, notes, baselines) hold no Console LightX2V clip of this first + last + voice hedgehog case, so no yes / no is given. (/home/smarton/fasth3/data/t1543/lxr-rfl is a LightX2V sheet + first + last clip on the same two pictures, with another prompt, seed 44 and no voice: not this clip, not measured here.)")
w("A paired difference against the twin is no verdict by itself: it says how an arm differs from its twin on one seed, not whether either is good enough.")
w("v4's figure is read on %.0f%% of the pixels (its framing moves, see b), the others on %.0f to %.0f%%." % (
    100 * A["v4"]["still_share"], 100 * min(A[a]["still_share"] for a in ARMS if a != "v4"), 100 * max(A[a]["still_share"] for a in ARMS if a != "v4")))
w("")
w("## f. Model accuracy method: difference videos and opening frames")
w("")
w("Difference videos (the arm's colour video on top, |arm - twin| of the luma x4 under it, the arm's sound; 1344x1536): clips/diff-v6-t6-s42-x4.mp4, diff-v4-t4-s42-x4.mp4, diff-p6-v6-s42-x4.mp4. Made from the raw frames; not played by me. Opening crops: clips/open-<arm>-s42.jpg (hedgehog face: the first picture beside f0-f8, and |frame - picture| x4 under them).")
w("")
w("| pair | PSNR Y, clip mean (dB) | PSNR Y f0 / f1 / f2 / f4 / f8 | mean abs difference (levels) | abs difference f0 / f1 / f2 / f8 |")
w("|---|---|---|---|---|")
for k, p in PR.items():
    ps, ad = p["psnr_y_frames_0_8"], p["absdiff_frames_0_8"]
    w("| %s | %.2f | %s | %.2f | %s |" % (k, p["psnr_y_mean"], " / ".join("%.1f" % ps[i] for i in (0, 1, 2, 4, 8)), p["absdiff_mean"],
                                    " / ".join("%.2f" % ad[i] for i in (0, 1, 2, 8))))
w("")
w("Looks (open-v6, open-t6, open-v4 opened; open-t4 and open-p6 made, not opened):")
w("- f0 and f1 are the first picture in all three: the x4 difference crop is near black (fine edge noise only). The numbers agree (table a: PSNR against the first picture %.1f to %.1f dB at f0)." % (
    min(A[a]["leave_psnr_y"]["0"] for a in ARMS), max(A[a]["leave_psnr_y"]["0"] for a in ARMS)))
w("- At f2 the face has changed in one step: eyes open, mouth reshaped, the x4 difference crop lit over the whole face. The numbers agree: PSNR against the first picture falls to %.1f to %.1f dB at f2. By f5-f8 the head is larger in the crop." % (
    min(A[a]["leave_psnr_y"]["2"] for a in ARMS), max(A[a]["leave_psnr_y"]["2"] for a in ARMS)))
w("- Each pair is two different takes after f1 (table above): the voice reference changes the picture as well as the sound. A pair PSNR is a first pass, not a quality line.")
w("- Not quoted as findings: the luma offsets of table a at f8-f120 (the crops are of the moving face and neither confirm nor deny a shift of about 5 levels), and the detail shares.")
w("")
w("## Plain lines (first pass, seed 42)")
w("")
w("1. Two pictures, 6 forwards (v6): held. f0 and f1 sit on the first picture (PSNR %.1f dB at f0) and f242 lands on the last picture (%.2f dB RGB; twin %.2f). The sheet shows the last picture's pose at the end, no jump, flash or freeze." % (
    A["v6"]["leave_psnr_y"]["0"], A["v6"]["last_psnr_rgb"], A["t6"]["last_psnr_rgb"]))
w("2. Two pictures, 4 forwards (v4): first and last frames held the same way (last %.2f dB RGB; twin %.2f), but the framing pushes in between about f16 and f113 and comes back: a miss on background stillness on the look (still-pixel share %.2f, flicker %.2f x its twin). Its twin t4 does not do this." % (
    A["v4"]["last_psnr_rgb"], A["t4"]["last_psnr_rgb"], A["v4"]["still_share"], PR["v4/t4"]["flicker_ratio"]))
w("3. Reference voice: NOT held, at 6 or at 4 forwards. ECAPA %.3f (v6) and %.3f (v4) against the line 0.68; the twins without a reference read %.3f and %.3f, so the voice arms sit at the floor. A first-pass miss on one seed, reported as a miss." % (cs("v6"), cs("v4"), cs("t6"), cs("t4")))
w("4. Sound level: the voice arms are %.1f dB (v6) and %.1f dB (v4) louder than their twins, peak at full scale and clip (%.3f%% and %.3f%% of samples); the twins do not clip." % (
    snd("v6")["rms_db"] - snd("t6")["rms_db"], snd("v4")["rms_db"] - snd("t4")["rms_db"], snd("v6")["clipped_share_pct"], snd("v4")["clipped_share_pct"]))
w("5. Lips: a mouth moves with the speech in every span looked at (hedgehog in line 1, rabbit in line 2). In v4 the hedgehog's mouth also stays open through the rabbit's line.")
w("6. Brightness (raw clips; the serving host corrects them for users): against the first picture v6 is %.1f levels at f0 and %.1f at f120 (twin %.1f and %.1f); the last frame is %.1f levels against the last picture (twin %.1f)." % (
    A["v6"]["first_luma_offset"]["0"], A["v6"]["first_luma_offset"]["120"], A["t6"]["first_luma_offset"]["0"], A["t6"]["first_luma_offset"]["120"],
    A["v6"]["last_luma_offset"], A["t6"]["last_luma_offset"]))
w("7. p6, a prompt-form arm of FastH3's own, beside v6: voice likeness %.3f against %.3f (both far under 0.68), loudness %.2f against %.2f dB rms, clipped %.3f%% against %.3f%%, lip fit the same on the look (one mouth at a time), flicker %.2f x v6, last frame %.2f against %.2f dB." % (
    cs("p6"), cs("v6"), snd("p6")["rms_db"], snd("v6")["rms_db"], snd("p6")["clipped_share_pct"], snd("v6")["clipped_share_pct"],
    PR["p6/v6"]["flicker_ratio"], A["p6"]["last_psnr_rgb"], A["v6"]["last_psnr_rgb"]))
w("8. Not done or open: no Console figure exists for this clip; the difference videos, lips-t4 and open-t4 / open-p6 were made but not looked at; VBench (three fast dimensions) was started detached as vb1870, its rows go to reads/vb/.")
print("\n".join(L))
