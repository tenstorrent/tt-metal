## N3 (task #1247: a tone reference per scene, and reset when far as a guard; one ex6 chain rendered)
State at 11:05 PST 12-03: finished. The CPU check of the per-scene reference failed, so the one device chain this task had went to
the guard (reset when far). Nothing is proposed for serving. The rows went to sulphur as a note, data only
(94db6e8490c476a3, 11:15 PST 12-03; text: t1247/note-sulphur.txt).

**Reading: no change found here keeps a chained LightX2V stream level when the stream changes scene. A per-scene tone reference
could not be built: no simple chooser tells the two ex6 scenes apart from the frames, so that arm was not rendered and its pick is none.
Reset when far, rendered as a guard on ex6, did what a guard should: no clip of its chain reads as visibly soft beside the as-served
chain's, and on ex4 it is the pick unchanged (task #1244's record). But it is not a remedy: on this chain it switched the tone match
off on 7 of 7 hops, the mountains scene's detail still rose (0.42 to 0.60, 1.43 times) and its tone still drifted (luma -11.5,
saturation x1.25). The pick of section N stays where it was: good while a stream stays in its first scene, not for a stream that
changes scene.** An AI read stills; nobody watched the motion.

Rule written before any number: tt-project/t1247/RULE.txt (09:30 PST; commit e8c888e961e4; sha256 of its 108 lines
7c352768e910efa232013b4376a707425be9ba9983596b43b333111616a6b02b; copy in t1247/). It names two arms and renders one: P, a tone
reference per scene, if a chooser passes a CPU go check; else G, reset when far, as a guard. Scene labels were written by look and
committed before any chooser score (labels.txt, commit 466b756a83db) and before any number of the new chain (labels-g.txt, commit
19fa7fb84361).

### Arm P, a tone reference per scene: not rendered (CPU go check failed)
Idea: keep one untreated reference picture per scene; a fed-back frame gets the pick's full tone match to the reference of the scene
it shows, or opens a new scene. The scene is chosen by picture content: the correlation of small grey thumbnails. Checked on the CPU
on the 13 kept fed-back ex6 frames of task #1226 and the 7 kept ex4 frames of task #1205's pick chain, with my labels as the truth.
A form separates when the lowest score of a frame for its own scene is at least 0.10 above the highest score of any frame for
another scene.

| chooser form | lowest own-scene score | highest other-scene score | margin (needs +0.10) |
|---|---|---|---|
| c1-32: 32x18 thumbnail against the scene's reference | -0.054 | 0.236 | -0.290 |
| c1-16: the same at 16x9 | -0.068 | 0.300 | -0.368 |
| c2-32: the larger of reference and the scene's latest member, 32x18 | -0.038 | 0.375 | -0.413 |
| c2-16: the same at 16x9 | -0.046 | 0.478 | -0.524 |

No form separates: NO GO. In the best form (c1-32) an ex6 frame scores higher for its own scene than for another on 6 of the 10
frames that have an own scene (wrong on B 3, B 6, C 3, C 6); the ex6 scores are all low (own -0.05 .. 0.47): by the labels the
framing changes a lot between clips of one scene, which is the likely reason. On ex4 all 7 frames score only their own scene (0.44 .. 0.85), and there the per-scene
picture would equal the pick's kept start picture on every frame. The move a per-scene match would make on ex6 is large even with
the right scene: for example +9.81 levels on B clip 3 (1.96 times task #1244's cap) and a colour gain of 1.478 on B clip 6. After
that move the shares of near-black and near-white pixels miss the rule's a2 on 5 joined frames (B 3, B 5, C 3, C 6, C 7).
Limit: the threshold would have been fitted to these 20 frames; no stream was held out. All rows: t1247/cpu1247.txt.

### Arm G, reset when far, as a guard: the one rendered chain
Rule of the arm (driver arm mrlev085): if the full tone match to the current reference would need a mean offset over 5 levels or a
luma or colour gain outside 0.9 .. 1.1, there is no tone match on this hop and the frame as sent becomes the reference; else the
pick's full match. The detail level to 0.85 (sigma 3, it only lowers) stays. Rendered once: ex6, clips 2-8, seeds 45-51, each from
the previous clip's last frame; clip 1 is task #1226's as-served clip 1, not rendered again. blx04 job 471 through the broker,
10:33-10:38 PST 12-03, exit 0; tree ltx-rt 51a4e808fa4c; base H3 with the LightX2V fl2v v1.3 adapter, 4 forwards, 1344x768;
export x264 veryfast crf 17, no sharpen.

What the guard did, hop by hop (t1247/guard-1247.txt):

| start picture of clip | guard | a full match would have needed: offset, luma gain, colour gain | detail level |
|---|---|---|---|
| 2 | reset, no tone match | +11.40, 1.028, 1.142 | untouched (0.50, under the target) |
| 3 | reset, no tone match | +2.62, 1.082, 0.763 | 1.09 -> 0.85 |
| 4 | reset, no tone match | +8.41, 0.885, 1.286 | untouched (0.42) |
| 5 | reset, no tone match | -10.02, 1.322, 1.514 | 1.18 -> 0.85 |
| 6 | reset, no tone match | +7.72, 0.957, 0.973 | untouched (0.52) |
| 7 | reset, no tone match | -12.40, 1.038, 1.155 | 1.32 -> 0.85 |
| 8 | reset, no tone match | +9.62, 0.950, 1.243 | untouched (0.71) |

So on this stream the guard turned the pick into "as served, plus the detail level on the hops into clips 3, 5 and 7". Clip 2's
export is byte-identical to the as-served chain's clip 2.

Rows by scene. B = as served (task #1226), C = the pick with the full match (task #1226), G = this task's chain. D = variance of the
Laplacian (672x384 grey) as a share of the first start picture's. These rows use ffmpeg's default conversion, as the rows on record;
the rows with `-vf scale=flags=accurate_rnd+full_chroma_int` are in t1247/rows-1247.txt and give the same D, joins and verdicts to
within 0.01 (luma about 1.2 higher, saturation about 0.5 to 1.7 lower). First picture: luma 125.3, spread 72.7, saturation 113.4,
under 24 7.3%, over 232 7.5%.

| clip | scene (by look) | D last frame: B | C | G | mean D frames 0-24: B | C | G | join into the clip: B | C | G |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | mountains | 0.42 | 0.42 | 0.42 | 0.94 | 0.94 | 0.94 | - | - | - |
| 2 | building | 0.92 | 0.89 | 0.92 | 0.50 | 0.50 | 0.50 | 1.28 | 1.30 | 1.28 |
| 3 | mountains | 0.40 | 0.43 | 0.35 | 1.23 | 0.97 | 0.96 | 1.33 | 1.38 | 1.33 |
| 4 | building | 1.06 | 0.68 | 1.00 | 0.52 | 0.47 | 0.50 | 1.22 | 1.23 | 1.21 |
| 5 | mountains | 0.56 | 0.46 | 0.44 | 1.18 | 0.79 | 0.88 | 1.30 | 1.36 | 1.31 |
| 6 | building | 1.11 | 1.01 | 1.11 | 0.69 | 0.61 | 0.52 | 1.22 | 1.22 | 1.23 |
| 7 | mountains | 1.14 | 0.55 | 0.60 | 1.22 | 0.92 | 0.91 | 1.26 | 1.27 | 1.30 |
| 8 | building | 1.29 | 0.64 | 0.90 | 1.18 | 0.61 | 0.69 | 1.23 | 1.31 | 1.24 |

Tone of each clip's last frame, chain G (B's and C's rows: t1247/rows-1247.txt):

| clip | scene | luma mean | spread | saturation | under 24 | over 232 |
|---|---|---|---|---|---|---|
| 1 | mountains | 114.5 | 71.6 | 119.0 | 9.2% | 9.6% |
| 2 | building | 111.7 | 66.4 | 143.2 | 11.4% | 1.9% |
| 3 | mountains | 103.4 | 75.1 | 148.9 | 12.7% | 4.7% |
| 4 | building | 109.8 | 62.0 | 132.0 | 13.1% | 0.1% |
| 5 | mountains | 102.0 | 64.8 | 153.7 | 12.2% | 1.8% |
| 6 | building | 112.5 | 64.5 | 143.0 | 12.8% | 0.6% |
| 7 | mountains | 102.9 | 67.9 | 148.8 | 16.9% | 1.4% |
| 8 | building | 106.1 | 61.9 | 147.3 | 11.9% | 0.2% |

The rule's per-scene reads (S2: the scene's last clip's D within 0.8 .. 1.25 of its first clip's and no clip above 1.6; S3: luma
within 8 levels, spread and saturation within 10%, shares under 24 and over 232 within 3 points, first to last clip of the scene;
S5: no join over 1.5 times the as-served chain's median, here 1.89). For chain G these are reported rows, not part of its pass line.

| chain | mountains (clips 1, 3, 5, 7): S2 | S3 | building (clips 2, 4, 6, 8): S2 | S3 | joins over 1.89 | clip 8 / clip 1 (reported) |
|---|---|---|---|---|---|---|
| B as served | 2.72 MISS | MISS: luma -10.1, sat x1.15, under24 +11.1pt, over232 -6.5pt | 1.39 MISS | MISS: under24 +6.2pt | none | 3.05 |
| C the pick | 1.30 MISS | MISS: luma -8.5, sat x1.12, under24 +6.4pt, over232 -3.4pt | 0.72 MISS | MISS: luma -8.3, sat x0.84, under24 -7.6pt | none | 1.52 |
| G reset when far | 1.43 MISS | MISS: luma -11.5, sat x1.25, under24 +7.7pt, over232 -8.1pt | 0.97 ok | ok | none | 2.13 |

No chain is level in both scenes. G's building scene reads level and steady in tone (D 0.92, 1.00, 1.11, 0.90); its mountains scene
does not. No clip of any chain is above 1.6.

The look (the guard's pass line, clause d1; t1247/LOOK.txt): the first pass named G's clips 3, 5, 6, 7 and 8, each because its mean D
over frames 0-24 is under 0.8 of B's (0.78, 0.74, 0.75, 0.75, 0.59); none on its last frame. Read at whole frame and 1:1 crops, last
and middle frame of every clip, B beside G: clip 2 is identical to B's; in clips 3 to 8 G's face, braid, pack and blanket are about as
sharp as B's; the yak's fur is a little smoother than B's in clips 5 and 6 and, with the stone wall behind, in clip 7's middle frame,
which is the closest case; none reads as visibly soft. From clip 3 on the two chains show other content (G often a smooth leather
saddle where B has embroidered cloth), which is part of the D difference. Because the first pass named the first 25 frames and the
rule's look reads only last and middle frames, frame 12 of clips 3, 5, 6, 7 and 8 was read as well (extra stills, no clause of the
rule reads them): no G frame reads soft there either; B's later clips look harsher, as its detail runs up. Looked at by a model, at
stills; nobody watched the motion, the pair video's included.

Guard verdict by the rule: d1 met (no G clip visibly soft beside B's), d2 cited from task #1244 (on the 7 kept ex4 frames reset
when far feeds the pick's start picture, identical; this task's driver reproduces 0 resets of 7 there). The pass line is met. By the
rule's own words that says the pick with the guard does no harm when the scene changes, not that it keeps such a stream level, and
no claim of a remedy is made from it.

Same-noise pair, B left and G right, the change from the frame before (x 8) directly under each colour video, all 8 clips, 81 s:
t1247/pairs/t1247-ex6-chainpair-as-served-vs-reset-when-far.mp4. Stills: t1247/sheets/ (t1247-cN-whole.jpg and -crop.jpg for clips
2-8, the three chains' last frames, the frame-12 sheets).

Limits: one chain, one start picture (ex6), one seed list, 4 clips a scene. The chooser's result is on 20 kept frames of two
streams. The guard's thresholds are task #1244's cap, not tuned here. On this chain the guard never let a tone match run, so the
chain says nothing about a hop where it would. No VBench run was ordered or made; the rule's look decides. The task's data folder
stood at 11 G for about 10 minutes after the chain (the limit was 5 G) until the frame dumps and the task's own cache were deleted;
it is at 0.9 G now.

What this leaves open: a stream that changes scene still drifts in the scene the guard cannot hold. A remedy needs to know which
scene a frame shows, and the thumbnail chooser does not. Serving cannot tell a fed-back frame from a fresh upload, so any remedy
needs the client or a new request field (for example one that says when a request starts a new scene); none is proposed here.
Files: tt-project/t1247/ in the project root (RULE.txt, labels.txt, labels-g.txt, drive_t1247.py, cpu1247.py, cpu1247.txt,
cpu1247.json, fold1247.py, rows.json, rows-1247.txt, guard-1247.txt, LOOK.txt, chain1247.sh); copies of the rule, labels, rows,
guard record and look in t1247/ here.

