# Task 1947: reference voice not followed in the ErosMax fast split

Times PST. Tree: ltx-rt tip c43101b15110, build /home/smarton/fasth3/data/builds/91b739f8f40b.

## State (00:41 PST 12-16)

- No code changed yet. Step 1 (reproduce and locate) is waiting for the blx04 broker.
- Kit: /home/smarton/fasth3/data/t1947/job/ (copies in tt-project/t1947/):
  drive1947.py, run1947.sh, env1947.yaml, blx04-submit.sh, chain1947.sh.
- Chain `t1947-loc` (detached, pid 3786229), label `loc`, voice arms
  `1p-af,vs-af,vsr-af,v1,vs,vse-af,l3-af`, seed 42, voice B, one process loaded with the
  split warm-up key as task 1942 does.
  - log: tt-project/state/runs/7800/t1947-loc.log, rc: .../t1947-loc.rc
  - chain log: /home/smarton/fasth3/data/t1947/chain.log, chain-steps.log; end: loc.done
  - output: /home/smarton/fasth3/data/t1947/out/loc/voice/ (rows.jsonl, audio-*.npy)
  - 00:38-00:41: submit refused, another FastH3 job (task 1946's job 974) waits on blx04;
    the chain retries every 30 s.
  - retry_when: `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/7800/t1947-loc.rc`

## Arms (drive1947.py)

- `1p-af`: one pass, 8 forwards, Euler, woman scene, [voice, first, last] (control).
- `vs-af`: split as task 1942 sends it (lcm, 2/3, learned, 3 small + 2 full), woman scene.
- `vsr-af`: the same with MINIMAX_H3_REFINE_SOUND=off (sound of the small stage).
- `vse-af`: split with Euler. `l3-af`: 3 full-size LCM forwards, no small stage.
- `v1`, `vs`: task 1942's own arms on the Momo scene, seed 42 only.

## Why this design

Task 1942's one-pass arm `v1` read 0.01-0.11 too (Momo scene, process with the split
warm-up key), while task 1946's one pass on the woman scene reads 0.45-0.51. So the split
is not shown to be the cause yet: scene, process state and box differ. A code read of the
split path (`_denoise_lowres`, `_denoise_refine`, pipeline_minimax_h3.py) found no place
where voice rows are dropped.

## Reading the locate job

- `1p-af` >= 0.45 and `vs-af` < 0.30: premise holds. `vsr-af` against `vs-af` names the
  stage; `vse-af` and `l3-af` separate sampler, resolution and forward count.
- `1p-af` low: process state (warm-up key) or box. Next: `1p-af` without the warm key.
- both follow: premise fails. Change no file, hand off done, outcome rejected, with `v1`
  and `vs` on Momo as the evidence that the low reads belong to that scene.

## Locate job 977 (blx04, 00:47-00:52 PST, 271.7 s, tree c43101b15110, process WITH the split warm-up key)

Voice measure (sB = similarity to voice B, sA = wrong-voice control), seeds 42 / 43 / 44:
- `1p-af` one pass 8 forwards, woman scene: 0.448 / 0.505 / 0.511 (sA 0.03-0.09)
- `vs-af` split as task 1942 sends it, woman scene: 0.543 / 0.555 / 0.509 (sA -0.01-0.08)
- `vsr-af` split, sound of the small stage: 0.454 / 0.477 / 0.496
- `vse-af` split with Euler: 0.558 / 0.547 / 0.584
- `l3-af` 3 full LCM forwards: 0.480 / 0.403 / 0.473
- `v1` task 1942's one pass, Momo scene, seed 42: 0.008 (sA 0.096)
- `vs` task 1942's split, Momo scene, seed 42: 0.105 (sA 0.120)
Frames of `v1` and `vs` equal task 1942's clips (sha cafb310396, 60ed555b64).

PREMISE FAILS: the split follows the voice on the woman scene (each seed >= 0.30 and within
0.10 of one pass). The low reads belong to task 1942's request form (Momo prompt
/home/smarton/fasth3/data/t1912/in/prompt.txt, home.png as first and last), in the same
process. No file change. Rows: /home/smarton/fasth3/data/t1947/out/loc/measures-e1947-loc.jsonl,
extra-e1947-loc.jsonl. Measure script: tt-project/t1947/measure1947.sh.

Coordinator updates: 00:33 (reply to sulphur's note 38824b8a3ce6e606 with the result),
00:47 (name the difference between 1942's and 1946's forms; read serving's form, read only;
ROWS note), 00:52 (blx04: take turns with task 1946, hold a job at most 30 min).

## Next step (00:59 PST)

1. Read the Momo prompt and serving's form (worker.py _prep_h3 987-1039) and name what in
   1942's form loses the voice (prompt or pictures); a cross job (woman prompt + home.png,
   Momo prompt + woman pictures, one pass, seed 42) only if the read does not settle it.
2. ROWS note, reply to sulphur's note 38824b8a3ce6e606, hand off done / rejected, no_push.

## Old next step (superseded)

1. When out/loc/voice has audio-*.npy: copy them to yyz2-c31u02
   /mnt/raid/smarton/fasth3-t1735/clips/e1947/wav/ and measure as
   tt-project/t1946/run1946m.sh does (extra1946.py, measure1735.py, nice 19).
2. Apply the reading above. Fix only if the premise holds; device test label prefix `f-`
   runs tree /home/smarton/fasth3/data/t1947/tree-fix.
3. After landing: `landed:` note, ROWS note, `ttp note --reply 38824b8a3ce6e606` to sulphur.

## Cross job (label `x`, blx04 broker job 987, submitted 01:02:55 PST)

- Chain `t1947-x` (rc tt-project/state/runs/7800/t1947-x.rc), voice arms `v1,xp-af,xi,xn`, one pass
  (9 steps = 8 forwards, Euler), seeds 42-44 (`v1` seed 42 only), no split warm-up key.
  - `xp-af`: woman pictures + task 1942's (Momo) prompt -> tests the prompt
  - `xi`: home.png as first and last + the woman prompt -> tests the pictures
  - `xn`: Momo scene, prompt without ", in a sweet, bubbly voice with a soft Japanese accent"
  - `v1`: Momo scene as is (control; 0.008 in job 977; frames sha cafb310396 if the process state is no factor)
- Measure step `t1947-xm` (rc tt-project/state/runs/7800/t1947-xm.rc; log .../t1947-xm.log with
  `MEASURE <arm>-s<seed> sB .. sA ..` lines then MEASURE_DONE); rows land in
  /home/smarton/fasth3/data/t1947/out/x/measures-e1947-x.jsonl and extra-e1947-x.jsonl.
- Voice B is a female voice (voice-ref/set-woman/README.md).

## Serving's request form (read only, /home/smarton/sulphur/ltx-server/ltx_server)

- worker.py `_h3_reference_loader` (about 997-1040): a spec with `anchor` -> `MiniMaxH3Reference(image, anchor)`,
  whole picture; audio -> `MiniMaxH3Reference(audio=waveform, sample_rate=sr)`; list in the job's order.
- h3.py `split_refs` (814-821): the split takes only anchored pictures plus a voice; `pipeline_prompt` renders an
  anchored job's prompt as the user wrote it. So serving's form = the form of both scenes; only prompt and pictures
  (the user's) differ.

## Sent

- 01:04 PST reply to sulphur's note 38824b8a3ce6e606: filed as 7bdad9bbe273d198 (text: tt-project/t1947/note-sulphur-1.txt).
- `ttp web FastH3` (I wanted a task link) printed "restarted the daemon (restarted)": say so in the hand-off.
- No tree staged on yyz2-c21u08 (acked in the 01:02 note): nothing of mine to remove there.

## Next step (wake)

1. Read `tail -14 tt-project/state/runs/7800/t1947-xm.log` (run folder 7800). Judge: which of `xp-af`, `xi` is
   under 0.30 names prompt or pictures; `xn` >= 0.30 names the voice description in the prompt.
2. ROWS note (`ttp note "ROWS ..."`) with job 977's and job 987's rows; second reply to sulphur
   (`ttp note --reply 38824b8a3ce6e606`, ends [Authored by AI]) with the named difference.
3. `bin/fasth3-box-hours` has job 987 (chainlib adds it); remove my c31u02 folders clips/e1947-loc and clips/e1947-x
   (rule of message 5106); `tp-commit --check`; result.json: done, outcome rejected, no_push (notes and drivers only),
   message with the rows; cells locate-s42 measured, fix-* / plain-twin / seconds not run (no fix).

## Cross job 987 rows (blx04, 01:05-01:10 PST, 243 s in the process, one pass, no warm-up key)

sB (sA) on seeds 42 / 43 / 44:
- `v1` Momo scene as is, seed 42: 0.008 (0.096), frames sha cafb31039630 again
- `xp-af` woman pictures + Momo prompt: 0.091 / 0.028 / 0.064 (0.052 / 0.103 / 0.167), 10 words (Momo's line)
- `xi` home.png first + last + woman prompt: 0.159 / 0.156 / 0.183 (0.000 / 0.043 / 0.071), 15-19 words, wer_line 0.36-0.73
- `xn` Momo scene, voice description cut: 0.090 / -0.002 / 0.126 (0.035 / 0.067 / 0.035)
Named: task 1942's prompt and its picture each lose the voice at one pass, the prompt more. ROWS note sent 01:14 PST.
Rows: /home/smarton/fasth3/data/t1947/out/x/measures-e1947-x.jsonl.

## Prompt-part job (label `y`, chain t1947-y, measure t1947-ym; started 01:14 PST, behind task 1946's job 991)

One pass, seeds 42-44, arms (drive1947.py):
- `xl-af` woman pictures, woman prompt with Momo's spoken line (the line; short-speech limit of the measure)
- `xd-af` woman pictures, Momo prompt with "She says clearly, in a calm voice:" in place of its first sentences (the person kept)
- `xc-af` woman pictures, Momo's delivery words and line + the woman scene's person and room
- `xw` the woman's first.jpg as first and last, voice last, woman prompt (the form against the face)
Read: `grep ^MEASURE tt-project/state/runs/7800/t1947-ym.log`; rows land in /home/smarton/fasth3/data/t1947/out/y/.

## 01:11 PST update: the c21u08 staging removal is mine

- Task 1947 staged nothing on yyz2-c21u08. The weights staging is task 1946's (file
  /home/smarton/fasth3/data/t1946/job/c21u08-staging.txt, not written at 01:16 PST; /mnt/raid 214 G free then).
- Plan: after the `y` rows, hand off waiting on task 1946's end (probe:
  `ttp task FastH3 show 1946 | grep -qE 'status: (done|needs_review|failed)'`), then on the wake:
  1. read the staging file for the folder(s) task 1946 staged for the voice bug (weights; no tree of mine);
  2. `bash tt-project/t1947/rm-c21u08.sh <folder>` (checks of message id 5106, then rm --one-file-system, then df);
  3. close the staging's ledger entry (`ttp machines change list yyz2-c21u08`, `ttp machines change close <id>`);
  4. `ttp note "ROWS disk c21u08 <time PST>: <free G> G free ..."`; result.json done, outcome rejected, no_push.
  Never remove /mnt/raid/smarton/fasth3-c21u08/build-*, models/, or other tasks' folders (t1936, t1940): only what the
  staging file names as staged for the voice bug.

## 01:18 PST update (newest): no removal, no second box

- The c21u08 part is withdrawn: task 1947 owns no removal there and copies no tree. The section above
  ("the c21u08 staging removal is mine") is void; rm-c21u08.sh stays unused.
- ROWS note in the asked form sent about 01:22 PST (jobs 977 and 987, cause, what serving can do today).
- Second note to sulphur (reply to 38824b8a3ce6e606) filed as ff969c18166c0808: text in
  tt-project/t1947/note-sulphur-2.txt; it asks whether serving's prompt rewrite adds a voice description.
- No tree change starts; a proposal goes in the hand-off (reference voice loses to the prompt at the strength we run).

## Prompt-part job 998 rows (blx04, 01:19:44-01:25:22 PST, 280.9 s in the process, one pass; measure done 01:27:54 PST)

ErosMax fast one pass 8 forwards, tree c43101b15110, voice B, 10 s 1344x768, first + last, seeds 42 / 43 / 44.
Similarity to voice B, in brackets to wrong voice A. Rows: /home/smarton/fasth3/data/t1947/out/y/measures-e1947-y.jsonl, extra-e1947-y.jsonl.
- `xl-af` woman pictures, woman prompt with the streamer's spoken line: 0.249 / 0.428 / 0.413 (0.054 / 0.116 / 0.046). Follows on 2 of 3 seeds.
- `xd-af` woman pictures, streamer prompt with "She says clearly, in a calm voice:" in place of its acting sentences (its person and room kept): 0.051 / 0.165 / 0.143 (0.067 / 0.138 / 0.150). Lost.
- `xc-af` woman pictures, the streamer's acting and voice words and line + the woman scene's person and room: 0.117 / 0.041 / 0.035 (0.100 / 0.065 / 0.036). Lost.
- `xw` the woman's first picture as first and last, woman prompt: 0.457 / 0.462 / 0.463 (0.033 / 0.052 / 0.090), line word for word. Follows.
- Sound, all 12 clips: speech present (10-14 words), peak 0.75-0.995, clipping 0.0, rms -22.3 to -18.0 dBFS, 10.12 s.

## Verdict (final)

- Spec premise fails: the split follows the voice as one pass does (job 977). No pipeline file changed, nothing to land. Outcome rejected, no_push.
- Cause of task 1942's lost voice: the reference voice loses to what the prompt says about the speaker (acting and voice words: xc-af; a described person and room that are not the pictures': xd-af), and the streamer picture alone about halves it (xi 0.16-0.18). The excited line alone costs little (xl-af). Not the split, the sampler, the warm-up key, the tree or one picture as first and last (xw).
- references.py has no strength setting for the reference voice. A tree change is a proposal in the hand-off (01:16 PST update: do not start it).

## Done at the end (run 7822)

- `ttp note "ROWS voice-parts 01:28 PST ..."`; third note to sulphur d36259b32a08fd32 (tt-project/t1947/note-sulphur-3.txt).
- box-hours holds jobs 977, 987, 998 (blx04, task 1947).
- yyz2-c31u02: removed /mnt/raid/smarton/fasth3-t1735/clips/e1947-{loc,x,y} and work/*e1947* (own files only, no links, no mount, no process; 167 G free after). Nothing of mine on yyz2-c21u08 (rm-c21u08.sh unused).
- Milestone receipt served-tree-rows on o954 recorded; result.json in run 7822.
