#!/usr/bin/env python3
"""Task #1150: writes reads1150.json (the by-eye lines under each pair) and sections1150.json (the page's notes and
text sections). The reads are an AI's reads of the stills named on the page; nobody watched motion.
Rerun, then mkpairs1150.py, then `page1150.sh table`."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
AI = "AI read of the stills (nobody watched motion): "

reads = {
    "own-v1t8-ex4": [
        "RESULT: this pair shows the gain by RULE.txt (measure 1 GAIN, measure 3 GAIN, measure 2 no difference, nothing worse in B).",
        AI + "4x hedgehog crop at frame 120: B shows eyelashes and finer fur strands that A lacks; sign crop: B a touch crisper on letter edges and small print.",
        AI + "strip: the same scene and motion in both. Frame-difference images (text and leaves windows): A carries more and brighter specks than B, most at frame 120. The temporal sign crops are steady in both.",
        "Brightness: both arms sit 6 to 7 grey levels under the start picture; the four off do not change that.",
        "Both clips ran on tree 3159993419c8 with task 1125's driver, not on the served tree 9cf21b09f31b: the split below renders both ends again on the served tree.",
    ],
    "own-m8-ex4": [
        "RESULT (cell mystic8-ex4): this pair does not show the gain by RULE.txt. Detail is 2% lower in B at frame 24 and 24% higher at frame 120 (the rule asks for 10% at both frames). Static regions: text 14% higher in B, leaves 1% lower (small). Brightness: B is 1.9 grey levels further from the start picture at frame 24 and the same at frame 120 (small); the darkening by frame 120 (-11.3 against -11.4) is not cured.",
        AI + "4x crops at frame 120: B is crisper. The hedgehog's eyes and eyelids are drawn more clearly and the sign's letter edges are sharper; A is softer on both. The temporal sign crops (frames 120 to 127) are steady in both arms, B crisper in each.",
        AI + "frame-difference images of the text window: the letters' outlines are about as bright in both arms; in B a leaf moves into the window's lower right corner at frames 60 and 120, which adds to B's text number. These stills show no flicker in either arm.",
        AI + "strip: the same start noise, but the arms part. The store backdrop has changed to plant shelves by frame 60 in B and only by frame 121 in A (20 dB between the arms at frame 24, 17 dB at frame 120).",
    ],
    "own-m8-alley": [
        "RESULT (cell mystic8-alley): no verdict. The two arms are different pictures from frame 0 although the start noise is the same (17 dB at frames 0 and 8; text to video; RULE.txt addendum 3).",
        AI + "face crops, frames 150 to 154: a small, far-away face in both. A: glasses and a dark mouth made out in all five frames, the face smeared. B: glasses made out in all five, nose and mouth fainter. The same count in both: no difference, and it compares two scenes.",
        AI + "strip: the same alley, blue door, scooter and seated woman in both, with different walls, flower pots and camera path.",
    ],
    "split-ends": [
        "RESULT: this pair shows the gain by RULE.txt (measure 1 GAIN, measure 3 GAIN, measure 2 no difference, nothing worse in B). It is the pair of own-v1t8-ex4 again, on the served tree 9cf21b09f31b (jobs 227 and 232): the second pair of jobs that shows it.",
        AI + "4x hedgehog crop at frame 120: B shows eyelashes, a clearer mouth line and teeth, and crisper fur; the sign's lettering is about equal, B a touch crisper.",
        AI + "strip: the same scene and backdrop through the clip in both arms. Frame-difference images: A has more bright specks in the text window at frames 60 and 120 and a few in the leaves window; B is dimmer and more even. The temporal sign and flower crops (frames 120 to 127) are steady in both.",
        "Brightness: both arms sit 6 to 7 grey levels under the start picture; the four off do not change that.",
    ],
    "split-ox": [
        "RESULT: ring SDPA at hifi2 alone against the four on (jobs 235 and 227). Detail +11% at frame 24 and +3% at frame 120 (small by RULE.txt); static text -14%, leaves -12% (small); brightness no difference. Of the four-off gain that is all of it on detail at frame 24, a third at frame 120, and about half on both static windows: it does not carry either measure alone.",
        AI + "4x hedgehog crop at frame 120: B draws eyelashes above both eyes and the eye rims are a little sharper; fur and the sign's lettering are the same.",
        AI + "frame-difference image of the text window: B is a little dimmer than A; bright specks remain at frame 120.",
    ],
    "split-oq": [
        "RESULT: to_qkv at hifi2 alone against the four on (jobs 237 and 227). Static text -26%, leaves -23% (GAIN by measure 3): 92% and 90% of the four-off gain, so by the two-thirds test this switch carries the static-region gain alone. Detail +0% at frame 24 and -3% at frame 120: none of the detail gain. Brightness no difference.",
        AI + "4x hedgehog crop at frame 120: about the same as A (a faint eyelash on one eye); the sign's lettering is the same.",
        AI + "frame-difference image of the text window: B is visibly dimmer than A with fewer bright specks, most clearly at frame 120.",
    ],
    "own-v1t4-ex4": [
        "RESULT: this pair does not show the gain by RULE.txt. Detail is 8% higher in B at frame 24 and 9% at frame 120 (small; the rule asks for 10% at both). Static regions: text 28% lower in B, leaves 19% lower (small; the rule asks for 20% on both). Brightness: B is 0.7 grey levels further from the start picture at frame 120 (small).",
        AI + "4x crops at frame 120: B's hedgehog has eyelashes and a clearer mouth line, the fur slightly crisper; the sign is about equal.",
        AI + "strip: A keeps the store sign as backdrop through the clip. In B the backdrop turns into a wall of hanging plants from about frame 121 (faded at 121, gone at 181 and 242): B drifts from the start picture's backdrop and the arms part (20.8 dB at frame 120).",
        AI + "frame-difference images: A has a few brighter specks in the text window at frames 60 and 120, B is dimmer; the leaves windows are about equal. The temporal sign and flower crops (frames 120 to 127) are steady in both; B's flower crop shows the changed backdrop.",
    ],
    "own-v1t4-alley": [
        "RESULT: no verdict. The two arms are different pictures from frame 0 although the start noise is the same (17.5 dB at frame 0, 18.3 dB at frame 8; text to video; RULE.txt addendum 3).",
        AI + "face crops, frames 150 to 154: garbled in both. A: a grey-haired woman, glasses made out in all five frames, the face streaked. B: glasses made out in all five, nose and mouth a reddish smear. The same count in both: no difference, and it compares two scenes.",
        AI + "strip: the same alley, blue door, scooter and seated woman in both, with different walls, flower pots and camera path. The temporal door and stone crops (frames 120 to 127) are steady in both arms.",
    ],
    "own-v1t8-alley": [
        "RESULT: no verdict. The two arms are different pictures from frame 0 although the start noise is the same (18.1 dB at frame 0, 18.3 dB at frame 8; text to video; RULE.txt addendum 3).",
        AI + "face crops, frames 150 to 154: A: a grey-blond woman with tinted glasses, glasses and mouth made out in all five frames, a little smeared. B: a grey-haired woman, glasses, nose and mouth made out in all five. The same count in both (measure 4 asks for A at one frame or fewer): no gain by the rule; B's face is a little cleaner, on a different scene.",
        AI + "strip: the same alley, blue door, scooter and seated woman in both, with different shutters, flower pots and camera path. The temporal door and stone crops (frames 120 to 127) are steady in both arms.",
    ],
    "fd-v1t8-ex4": [
        "RESULT: small gain in detail (+4% at frame 24, +10% at frame 120); no difference in brightness; no static verdict (f301 filters its encode, f302 does not).",
        AI + "4x hedgehog crop at frame 120: B (f302) shows eyelashes and a little finer fur; A is smoother.",
        "With f301's filter applied to B afterwards, B's static numbers are 33% and 28% under A's (for information: B was encoded twice then).",
    ],
    "fd-v1t8-alley": [
        "RESULT: no verdict. The two arms are different pictures from frame 0 (text to video; 17 dB at frame 8; RULE.txt addendum 3).",
        AI + "she sits far from the camera and her face is a few dozen pixels. A: smeared, the glasses a blur. B: the glasses a little more defined, the face still smeared.",
    ],
    "fd-v1t4-ex4": [
        "RESULT: detail +2% at frame 24 and +9% at frame 120 (below the 3% line at frame 24: no gain by RULE.txt); no difference in brightness; no static verdict (f301's filter).",
        AI + "4x hedgehog crop at frame 120: B shows eyelashes and teeth that A lacks; both are softer than at 8 steps.",
    ],
    "fd-v1t4-alley": [
        "RESULT: no verdict. Different pictures from frame 0 (19 dB at frame 8; RULE.txt addendum 3).",
        AI + "her face is garbled in both (the glasses a smear, the mouth a blotch); B is no better.",
    ],
    "fd-m8-ex4": [
        "RESULT (cell mystic8-ex4): small gain in detail by the numbers (+9%, +12%), but the two arms take different camera paths (20 dB at frame 24, 14 dB at frame 120), so the frame-120 crops are not like for like. Static text unchanged (1.17 against 1.15). The darkening by frame 120 (-12.5 against -12.9 grey levels) is not cured; bright areas sit 1.8 and 3.7 levels further from the start picture in B.",
        AI + "strip: in A the store sign is gone by frame 60; in B it stays at frame 60 and the camera pushes in further by frame 121. 4x crop at frame 120: B's hedgehog is larger in the frame with crisper eyes.",
        "This front-door pair does not count for RULE.txt's gain. The pair of this model with both clips ours on blx04 and the same start noise is own-m8-ex4.",
    ],
    "fd-m8-alley": [
        "RESULT (cell mystic8-alley): no verdict. Different pictures from frame 0 (18 dB at frame 8; RULE.txt addendum 3).",
        AI + "A: glasses and mouth roughly made out, smeared. B: glasses made out, the face smeared. No clear difference.",
    ],
    "s3-49-ex4": [
        "RESULT: detail +13% at frame 24 and +20% at frame 120 by the numbers, but the scenes part after frame 60 (25 dB at frame 24, 16 dB at frame 120) and B is more than the four off (hifi4, step cache off, VAE decoder HiFi4, AdaLN precompute off). The camera moves, so the static windows are not static here: no static verdict of weight.",
        AI + "the frame-120 crops show different framings; both are sharp.",
        "Brightness: frame 24 -0.5 (A) against -1.7 (B); frame 120 +6.4 against +3.2.",
        "B's proof is its load switches in task 1140's job record (the env at the build); that record holds no read-back from the built model.",
    ],
    "s3-49-alley": [
        "RESULT: no verdict. Different pictures from frame 0 (14 dB; RULE.txt addendum 3).",
        AI + "A (the four on): her face is blotched in all five frames (dark patches across eyes and nose). B: glasses and the outline of the face are defined and stable in all five, still soft. A small, far-away face.",
    ],
}

sections = {
    "The switches (the four off)": [
        "MINIMAX_H3_AGMM_MODE=accurate, MINIMAX_H3_QKV_MM_FIDELITY=hifi2, MINIMAX_H3_FF_UP_MM_FIDELITY=hifi2, MINIMAX_H3_SDPA_MM_FIDELITY=hifi2.",
        "They are read when the model is built: in serving they are BASE_MATMUL_ENV (sulphur's ltx_server/h3.py), part of the DiT build env, set at worker start or model swap, never per request, on the boxes named in BASE_MATMUL_BOXES. f302 runs them since release c75421de8; f301 runs the four on.",
    ],
    "Reconcile: why the two four-on clips read differently on static regions": [
        "Task 1125's job 155 read 0.50 / 0.36 (text / leaves), f301's clip 0.33 / 0.23. One method.py call over all clips: pairs/reconcile/method-one-call.txt.",
        "The cause is a measuring difference, not a switch: f301 runs a temporal denoise (hqdn3d=0.0001:0.0001:6:4.5) on the streamed encode of ErosMax and Mystic (TEMPORAL_FILTER_BOXES = f301 only). The same filter on job 155's clip gives 0.303 / 0.218 against f301's 0.326 / 0.225 (within 15%: RULE.txt addendum 2). A plain re-encode of job 155 stays at 0.443 / 0.323.",
        "No load or call switch differs between job 155 and f301's mode (start-frame jobs run no low-res stage; both use the tree's Euler sampler and full attention).",
        "So a front-door pair (f301 against f302) gets no static verdict. From the other side: f302's four-off clip with the same filter reads 0.218 / 0.161, 33% and 28% under f301's.",
        "Frame 0: a front-door clip's frame 0 is the start picture itself. Serving's pin_first_frame (sulphur ltx_server/h3.py, read only) replaces the decoded frame 0 with the start picture and fades the difference out over frames 1 to 7 (PIN_HANDOFF_FRAMES = 8, a cosine fade); only a test job can skip it. Our driver exports the model's own frame 0. That is why frame 0 reads detail 1.06 and brightness -0.6 through the front door and 0.92 and -6.3 from our driver. RULE.txt's measures start after the fade on both: detail and brightness at frames 24 and 120, the static measure over frames 24 to the end (method.py). The pin touches none of them, so the flicker comparison above already starts from a later frame on both.",
        "Not tracked down: the front-door clip and the blx04 clip of the same arm are the same scene but not the same pixels (about 25 dB from frame 8). The check-route pair measured it again on the served tree (job 227 against f301's clip): 25.8 / 25.6 / 25.3 / 25.0 dB at frames 0 / 8 / 24 / 120, static 0.326 / 0.225 on f301 against 0.498 / 0.358 on ours, detail within 5%. The two routes differ by the stream's encode with its temporal filter and the frame-0 pin; no other cause was looked for.",
        "The tree does not matter for this arm: this task's four-on clip on the served tree 9cf21b09f31b (job 227) is the same as task 1125's job 155 on tree 3159993419c8 frame for frame (check-tree: no differing pixel at frames 0, 8, 24, 120 and 240 of the exports; every method.py number equal; a forward 1.808 against 1.809 s). So the pair of jobs 155 and 165 (own-v1t8-ex4) stands for the served tree as well.",
    ],
    "Cost (from job and lane logs; no timing run)": [
        "Front door, device seconds a clip, the four on (f301) against the four off (f302), from /home/smarton/chat-run/hf/lane-*.log:",
        "  ErosMax 8 steps: hedgehog 18.22 against 21.89 (+3.67 s, +20%); alley 16.84 against 20.37 (+3.53 s, +21%).",
        "  ErosMax 4 steps: hedgehog 10.24 against 11.60 (+1.36 s, +13%); alley 9.81 against 11.51 (+1.69 s, +17%).",
        "  ErosMax + Mystic 8 steps: hedgehog 18.55 against 21.34 (+2.79 s, +15%); alley 16.89 against 20.24 (+3.35 s, +20%).",
        "blx04, task 1125's jobs 155 and 165 (ErosMax 8 forwards, tree 3159993419c8): a forward takes 1.81 s with the four on and 2.29 s with them off (+0.49 s, +27%), about +3.9 s on 8 forwards. (A blx04 job's clip time holds its first-clip set-up: compare the forwards.)",
        "blx04, this task's jobs 223 and 224 (ErosMax + Mystic, 8 forwards, served tree 9cf21b09f31b, full attention in both): a forward takes 1.81 s with the four on and 2.29 s with them off on the hedgehog (+0.48 s, +27%), 1.78 against 2.25 s on the alley (+0.47 s, +26%). The alley clip, second of each job and so without the first clip's set-up: 16.8 s against 20.3 s (+3.6 s, +21%).",
        "50-step builds, task 1143's job logs: tree defaults 97 to 104 s a clip; speed defaults off 123 to 146 s a clip.",
        "Sulphur 3, 49 forwards (task 1140): 1.82 s a forward with the four on, 3.53 s with its strict arm (hifi4, step cache off): that arm's cost is not the four's cost.",
        "blx04, this task's jobs 227 and 232 (low-step ErosMax, served tree 9cf21b09f31b, full attention in both; five clips a job): a forward takes 1.78 to 1.82 s with the four on and 2.25 to 2.30 s with them off (+0.47 to +0.49 s). The clips that are not first in their job: 8 forwards on the alley 16.25 s against 20.03 s (+3.8 s, +23%); 4 forwards on the hedgehog 9.62 s against 11.53 s (+1.9 s, +20%) and on the alley 9.59 s against 11.56 s (+2.0 s, +21%).",
        "Per switch (the split's one-off arms, a forward against 1.808 s with the four on; all four off 2.298 s, +0.49 s, job 232): ring SDPA at hifi2 alone 2.154 s (+0.35 s, about +2.8 s on 8 forwards; job 235); to_qkv at hifi2 alone 1.829 s (+0.02 s, about +0.2 s on 8 forwards; job 237). The matmul mode and FF-up arms (jobs 243 and 246) waited in blx04's line at 12:00 PST; task 1143's 50-step split read +0.05 and +0.045 s a forward for them. (A one-clip job's clip time holds its set-up: compare the forwards.)",
    ],
    "The split (which single switch carries the gain)": [
        "On the worst low-step pair whose clips are both ours: ErosMax, 8 forwards, hedgehog start frame, seed 44. Six one-clip jobs on the served tree 9cf21b09f31b: the four on, the four off, and each of the four off alone (ring SDPA, matmul mode, FF-up, to_qkv). RULE.txt: a switch carries the gain when its arm alone reaches two thirds of the four-off gain on the measure that showed it.",
        "State at 12:00 PST 12-02: both ends (jobs 227 and 232; the pair split-ends shows the gain: detail +11% / +10%, static -28% / -26%), the ring SDPA arm (job 235) and the to_qkv arm (job 237) are in and read. The matmul mode and FF-up arms (jobs 243 and 246) wait in blx04's line at places 2 and 5. (The first submits of 08:17 PST expired unrun when the box rebooted at 09:51 PST; all were resubmitted from 10:00 PST.)",
        "Static regions: to_qkv at hifi2 alone carries the gain (split-oq: text -26%, leaves -23%, which is 92% and 90% of the four-off gain; the test asks for two thirds). It costs +0.02 s a forward, about +0.2 s on a 10 s clip at 8 forwards, against +0.49 s a forward for all four. Ring SDPA alone brings about half (split-ox: -14% / -12%).",
        "Detail: not carried by either arm read so far. Ring SDPA at hifi2 alone gives +11% at frame 24 and +3% at frame 120 (all of the four-off gain at frame 24, a third at frame 120) for +0.35 s a forward; in the 4x crop it draws the eyelashes the four-off clip shows. to_qkv alone gives none of it (+0% / -3%). Whether matmul mode or FF-up brings the rest at frame 120, or the detail gain is shared, waits for the last two arms.",
        "For comparison, task 1143's split on the 50-step Mystic build: the ring-attention matmul alone brings the face back (+0.34 s a forward); matmul mode alone and FF-up alone do not (+0.05 and +0.045 s a forward). The ring SDPA arm costs the same here (+0.35 s a forward); on the low-step file it brings part of the gain, not all of it.",
    ],
    "Told to sulphur": [
        "Note ccc4c2117fec789b (08:31 PST 12-02): the four values, that they are set at worker start through BASE_MATMUL_BOXES, the own pair's paths and numbers, f301's filter, the cost, and what is not shown (the alley face, 4 steps). Nothing was asked of sulphur: serving stays as it is until the user has looked at a pair.",
        "ErosMax + Mystic 8 with both clips ours (own-m8-ex4, own-m8-alley; jobs 223 and 224): the pair does not show the gain by RULE.txt, so no note went to sulphur for it. The tree keeps the four on for the Mystic fuse (v1tm025).",
        "Note 0a2eb137385c9a72 (11:18 PST 12-02), an update with no request: with both clips ours the four off show the gain on low-step ErosMax at 8 forwards on the hedgehog (two pairs of jobs), not at 4 forwards and not on ErosMax + Mystic 8; no verdict on the alley; the cost a forward and a clip; ring SDPA at hifi2 alone is not enough on this file; the note naming the switch follows when the last three arms end.",
    ],
    "Not checked": [
        "Nobody watched motion: every read is an AI's read of stills, crops and frame-difference images.",
        "The legs against tt-metal main and against a CPU reference are out of this task's scope.",
        "The alley gets no verdict on any pair: its two arms are different pictures from frame 0 with the same start noise (text to video), through the front door and in every pair of our own (ErosMax at 8 and at 4 forwards, ErosMax + Mystic 8). The face crops were read all the same; none shows a gain by measure 4.",
        "The split's last two arms (matmul mode, FF-up; jobs 243 and 246) had not run at 12:00 PST; pairs named split-* that are not rendered yet say 'not made yet' above. The split is one scene with one seed (hedgehog, seed 44).",
        "One seed a scene: the ErosMax + Mystic 8 result (sharper at frame 120, not at frame 24) and the 4-forwards result (small on detail and static, the backdrop drifting in B) rest on the hedgehog with seed 44 alone.",
        "Sulphur 3's four-off arm is task 1140's strict arm (more than the four), proved from its load env only.",
    ],
}
page_notes = [
    "Pairs that count for RULE.txt's gain: both clips ours on blx04, one encode, the same start noise. Front-door pairs (f301 against f302) and task 1140's Sulphur 3 pairs are given by path with their numbers.",
    "The four on = as served now on f301 (full attention in both arms). The four off = AGMM accurate, to_qkv, FF-up and ring SDPA at hifi2.",
]

(HERE / "reads1150.json").write_text(json.dumps(reads, indent=1) + "\n")
(HERE / "sections1150.json").write_text(json.dumps({"page_notes": page_notes, "sections": sections}, indent=1) + "\n")
print(len(reads), "reads,", len(sections), "sections")
