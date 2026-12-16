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
