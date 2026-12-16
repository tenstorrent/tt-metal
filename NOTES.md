# Task 1957: short condition buffer on the base H3 pipeline

## Stop condition (code read, 04:30 PST 12-16): not hit

- The mechanism is shared code since dc803793a692 (`_condition_video_buffer`, `_tt_cond_video_short`,
  `prepare_static_sources(condition_video_cap=...)`). The base default was None; Flash set 8192.
- Bytes: the buffer's row count feeds only the upload and the per-row `proj_in`; the source table keeps the
  cap's row layout; rows from the stream's end to the cap are never read (`_assembly_indices`). No clip byte
  can change. Flash measured 9 of 9 byte-equal on the device with this same code.
- Traces: the first request of an unbound buffer on a traced denoise runs untraced once and releases the
  denoise traces once (`_denoise`: `warm = ... and cond_bound`). The tree's own warm-up on the traced preset
  (7-rung ref2va ladder) binds both buffers in its ladder walk before the captures (top rung, ladder[1] and
  ladder[2] take the cap's buffer; the other rungs the short one).
- Serving (sulphur `ltx_server/worker.py`, read only): the 4x8 workers run `trace_denoise` off, so no trace
  release at all. Its ref2va warm cells (one picture, two pictures, the audio-ref cell) all fit 8192 rows, so
  they bind the short buffer at load. The cap's buffer is then first bound by the first long reference
  (a video clip, or more than eight 1344x768 pictures): one buffer allocation and a few program compiles.
  A traced worker warmed through `warmup(rungs=...)` must name one long-reference request too.

## Plan

1. Base default 8192 + one off switch `MINIMAX_H3_CONDITION_SHORT_ROWS=0`; Flash's override removed (same value).
2. Device job on blx04 (broker, 600 s): kit in `tt-project/t1957/`, from task 1949's branch.
3. Land, `landed:` note, note to sulphur.

## State

(see the bottom of this file for the newest entry)

### 04:50 PST 12-16 (run 7861, after the 3rd compaction)

- Code: 53e40f096f53 (base default 8192, off switch `MINIMAX_H3_CONDITION_SHORT_ROWS=0` read at each request,
  Flash's override removed; +10 -6). Committed with `SKIP=check-models-do-not-import-tests`: that hook fails on
  `models/tt_dit/tools/diffvae_bench.py:756` at the ltx-rt tip, not on this change.
- CPU: the three tests pass by exact id; the whole H3 host suite passes (976 passed, 3 skipped; run folder 7861
  `hosttests.log`), run the way `tt-project/harness/checks/h3-host-tests.sh` runs it.
- Kit: task 1949's files copied to `tt-project/t1957/` (not yet adapted or committed).
- Next: write `drive1957.py` + `run1957.sh` (one voice process, split on, 4 forwards, arms off/on by the env key,
  blocks: off w+3 timed, on first+3 timed, on with off's inputs and seeds for the byte pairs), device-lint,
  submit one blx04 broker job (`-t 600`, preemptable), hand off `waiting` on it.

### 04:42 PST 12-16 (run 7861, after the 4th compaction): device job design

- `trace_denoise` is quad-only (pipeline_minimax_h3.py line 632), so the blx04 4x8 job has no trace release.
- Kit to write in `tt-project/t1957/` from task 1949's copies (branch head 2aa0598cb038): `drive1957.py`,
  `run1957.sh`, `blx04-submit.sh`, spec, env yaml, `unset.inc` (+ `MINIMAX_H3_CONDITION_SHORT_ROWS`), a table script.
- Arms: `off` = `MINIMAX_H3_CONDITION_SHORT_ROWS=0`, `on` = key unset; both with `MINIMAX_H3_PROMPT_KEYFRAMES=1`.
  One step list `(arm, letter, shift, seed)`, the input shift counted across arms (coordinator update 04:20 PST).
- Voice process (ErosMax v1t, base pipeline, ref2va, `MINIMAX_H3_AUDIO_T_SHARD=1`, 4 forwards, rung 79872):
  off w 0 40, off w 0 41, off a 2..4 seeds 42..44 (timed), on f 0 41 (first request on the short buffer; byte pair
  with off w 41), on a 5..7 seeds 42..44 (timed, new inputs), on p 2..4 seeds 42..44 (the off arm's inputs: byte
  pairs, not in the seconds table), then off a 8..10 if time is left (drift).
- LightX2V process (Turbo pipeline + adapter `minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16`, sheet + first + last from
  `/home/smarton/fasth3/data/t1857/in-B`, cache `/home/smarton/fasth3/data/t1707/dit_cache`, none of the ErosMax
  keys): off w 41, off r 42, off r 43, on f 41, on r 42, on r 43. Runs last, cut first by the deadline.
- Rows: unique tag per step, `sha` (pictures) and `audio_sha` (sound), set-up = first step end minus the median
  forward, wall, sections, host load.
- Tree for the job: `/home/smarton/fasth3/data/t1957/tree` = hard-link copy of `/home/smarton/fasth3/data/t1936/tree`
  (commit c43101b15110) with the files that differ from my head copied over (`cp --remove-destination`); build
  `/home/smarton/fasth3/data/builds/91b739f8f40b` (same key as my head's inputs: only models/ files differ).
- Estimate on blx04: voice 45 s load + 48 s first clip + 14 clips x 10.5 s = 245 s; LightX2V about 145 s; budget 570 s.
- Next: write the kit, stage, collect-only check, device-lint, occupancy, submit through `chain_job` under
  `ttp detach`, hand off `waiting` (light wake) unless the job ends quickly.

### 04:58 PST 12-16 (run 7861, after the 5th compaction): kit written and staged

- Kit in `tt-project/t1957/` (staged copy in `/home/smarton/fasth3/data/t1957/job/`): `drive1957.py` (steps, rows),
  `run1957.sh <budget> <label> [voice,lx|voice|lx|check]`, `chain1957.sh <name> <label> [tries] [procs]` (chain_job,
  resend on exit 7), `blx04-submit.sh` (my blx04 reason), `env1957.yaml`, `unset.inc`, `wait1957.sh <name>`
  (retry_when), `table1957.py <out/label>` (byte pairs, set-up, forward, wall).
- Staged: `/home/smarton/fasth3/data/t1957/tree` (hard links of t1936's tree + my five files; `diff -rq models` against
  the worktree is empty; COMMIT 53e40f096f53), `dit_lx/` (hard-link copy of t1707's cache; the adapter's digest
  e470d3043fb3 matches its entry), voice reads t1942's cache as task 1949 did. Collect-only check passes.
- Next: `ttp detach t1957-chain --idle-ok "waits on the blx04 broker" -- bash /home/smarton/fasth3/data/t1957/job/chain1957.sh c1 run1 3`;
  rows land in `/home/smarton/fasth3/data/t1957/out/run1/{voice,lx}/rows.jsonl`; read with `table1957.py`.
  Then: `ttp checks --tests ...::test_flash_uploads_a_short_reference_at_its_short_rows --base 408bea6357c3`, review lane,
  land (`ttp push --detach` from a land branch with 53e40f096f53 only), `landed:` note, note to sulphur, result.json.

### 04:55 PST 12-16 (run 7861, after the 6th compaction): job 022 sent

- Chain `t1957-chain` (detached; `chain1957.sh c1 run1 3`) submitted blx04 broker job 022 at 04:51:34 PST
  (first try failed on a missing execute bit of `blx04-submit.sh`; fixed, commit after b1c1f9c82f1d).
- Wait probe: `ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/7861/t1957-chain.rc`
  or `bash /home/smarton/fasth3/data/t1957/job/wait1957.sh c1`. Chain exit code lands in `/home/smarton/fasth3/data/t1957/c1.done`.
- Read: `python3 /home/smarton/fasth3/data/t1957/job/table1957.py /home/smarton/fasth3/data/t1957/out/run1`.
  If lx was cut and voice is done: `chain1957.sh c2 run1 2 lx`.
- Test proof open: `ttp checks --tests ...::test_flash_uploads_a_short_reference_at_its_short_rows --base 408bea6357c3`
  gave "no verdict (exit 1)" on both sides (run folder `checks-compare.json`); cause not found yet.
- Left: review lane (ponytail), `ttp slop --diff`, `ttp checks`, land 53e40f096f53 from a land branch, `landed:` note,
  gap row, note to sulphur (never `MINIMAX_H3_AUDIO_T_SHARD=1` on 54bc1bd94258), result.json with `message`.

### 05:05 PST 12-16 (run 7861, after the 7th compaction): review passed, voice process done

- Land branch `ttp/t1957-short-condition-buffer-for-voice-and-pic-land`, head 7e0d7e11c5af = origin/ltx-rt 30858a50f7c5 +
  bf22c029ac1b (the change) + 7e0d7e11c5af (the two tests clear the off switch first). +12 -6 in 4 files.
- Review (opus subagent, tt-ponytail-review): Ship on 7e0d7e11c5af; its one note (tests did not clear the key) is fixed.
  Run folder 7861 `ponytail.json`. Its unchecked point: the cap's buffer is now allocated later in a server's life.
- Test proof by hand (`ttp checks --tests` cannot narrow the H3 host check): the flash test fails on 408bea6357c3 with
  `assert (<object>, 149632) == (<object>, 8192)` and passes on the head.
- Job 022 (blx04 broker, started 04:59:18 PST): voice process done (15 clips). Partial rows: off set-up 0.213 s
  (0.208-0.217), first request on the short buffer 0.108 s; s41 pair pictures and sound byte-equal.
- Next: `python3 /home/smarton/fasth3/data/t1957/job/table1957.py /home/smarton/fasth3/data/t1957/out/run1`; when lx is
  done and all pairs are equal: `ttp push --detach` from the land branch, `landed:` note, `fasth3-gap-row ref2va-setup`,
  one note to sulphur (never `MINIMAX_H3_AUDIO_T_SHARD=1` on 54bc1bd94258), result.json with `message`.

## 05:15 PST 12-16: job 022 read, checks passed, push started

- blx04 broker job 022 (04:59 to 05:07 PST, exit 0). Rows: `/home/smarton/fasth3/data/t1957/out/run1/{voice,lx}/rows.jsonl`;
  table: `python3 /home/smarton/fasth3/data/t1957/job/table1957.py /home/smarton/fasth3/data/t1957/out/run1`.
- ErosMax fast + voice + first + last, seeds 42-44: set-up 0.213 s off, 0.108 s on, 0.205 s off again; clip 10.03 s off,
  9.92 s on. LightX2V + sheet + first + last: set-up 0.214 s off, 0.108 s on. Pictures and sound byte-equal 7 of 7 pairs.
  First request on the short buffer: no extra cost on 4x8.
- Land branch `ttp/t1957-short-condition-buffer-for-voice-and-pic-land`, head 7e0d7e11c5af (bf22c029ac1b + 7e0d7e11c5af on
  origin/ltx-rt 30858a50f7c5). Review: Ship on that head (run 7861 ponytail.json). `ttp checks --target origin/ltx-rt`: 4 passed.
- `ttp push --detach` started 05:11 PST; marker
  `/home/smarton/fasth3/tt-metal/tt-project/state/pushes/t1957-20261216-131151-3979970.json`. The push reads the worktree:
  it stays on the land branch until the push ends.
- After the landing: `/home/smarton/fasth3/data/t1957/job/postland.sh` (landed: note, note to sulphur from
  `note-sulphur.tmpl`, back to the task branch), then `python3 /home/smarton/fasth3/data/t1957/job/mkresult.py done <sha> <note id>`.
- `fasth3-gap-row` not run: row `ref2va-setup` holds task 966's 0.508 s; a second record would overwrite it.

## 05:16 PST 12-16: landed, notes sent

- Landed on ltx-rt at 05:14 PST: 7e0d7e11c5af (with bf22c029ac1b below it), by `ttp push` from the land branch.
- `landed:` note written. Note to sulphur filed as aec2069d1bcf6c5e (text: `/home/smarton/fasth3/data/t1957/note-sulphur.txt`).
- Nothing is left for this task. Open on the voice overhead: voice encode +0.17 s, the voice's 547 rows (serving's
  rung and voice length), text encode +0.02-0.03 s.
