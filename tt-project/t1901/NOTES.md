# Task 1901: Flash Fast, job kinds alternated in one process (order 5947, obligation o937)

no_push. One timing job (two at most) on yyz2-d30u08 through tt-buddy's broker with the kit (send.sh run, BROKER_BOX_QUIET=1).

## Files
- `drive1901.py`: task 1893's driver + watches per clip (new programs by stage mark and by forward, weight loads
  `cache.load_model`, frees `Module.deallocate_weights`, trace releases, live traces, loaded modules, device memory),
  a digest of the frames (`sha`) and of the sound (`sound_sha`) per clip, and at job start the sha256 of the build's
  loaded libraries, the driver files, the inputs and the weights manifest (`weights.json`, made by `box/stage1901.py`).
- `box/r1901.sh <job> <plan> fl`: the box script (tree c1386094baad over build a29b7b89691c, switches as served).
- `box/stage1901.py <job folder>`: CPU-only staging on the box (changed picture copies in `in/{D,E,F,G}`, `weights.json`).
- `plan-a1.json`: 12 clips, seeds 51-62, a new prompt and new pictures on each: fl (first of the process, no gate),
  text, fl, text, fl, text, text, fl, fl, then with syncs at the stage marks: text, fl, fl.
- Box folder: /mnt/raid/smarton/fasth3-d30u08/t1901 (ledger entry needed when made).

## What is known from code (origin/ltx-rt c1386094baad, read only)
- pipeline_minimax_h3.py 5185-5189: `if self.trace_denoise and not warm: self._release_traces_for_recapture()`; `warm`
  needs `cond_bound` (the condition-video buffer bound): suspect for a cost that returns at a change of kind.
- residency.py 80-94: `Residency.load` evicts the modules in `entry.evicts` (Offload.evict -> deallocate_weights) and
  calls `release_traces` on evict. Transformer registered with evicts = ref encoders that are not kept (2515-2530).

## State
- 08:53 PST 12-14: staged on the box (/mnt/raid/smarton/fasth3-d30u08/t1901, ledger entry 10495; checksums match), job a1
  sent = broker job 253 on yyz2-d30u08 (behind jobs 251 of task 1891 and 252 of task 1900). Jobs used: 1 of 2.
  Sender: `ttp detach` name t1901-a1, log and rc in tt-project/state/runs/7420/t1901-a1.{log,rc}
  (check: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/7420/t1901-a1.rc`). `ttp obligation progress o937` recorded.
- On the box: rows in t1901/out/a1/{results,setup}.jsonl, run log t1901/jobs/a1.log, quiet rows in
  /mnt/raid/smarton/fasth3-d30u08/quiet/rows.log. Exit 0 = all 12 clips, 7 = stopped on time (rows kept), 75 = nothing opened.
- 08:58 PST: (a) is DONE: FRESH-INPUT.md corrected (counts and seeds only; line 'Correction 08:56 PST 12-14'), answer sent
  as note 981d9335eb81af9f (reply to 15de16499ccfef3b). Do not redo.
- 08:59 PST: read1901.py written (`python3 tt-project/t1901/read1901.py tt-project/t1901/out/a1/results.jsonl [quiet rows.log]`).
  Second-arm option written LOCALLY ONLY (drive1901.py T1901_MESH=serving, r1901.sh fifth argument `serving`): the box still
  holds a1's copies (commit 336fe8955b09). For the second arm: scp drive1901.py and box/r1901.sh to
  yyz2-d30u08:/mnt/raid/smarton/fasth3-d30u08/t1901/ (after a1 has ended), then send.sh run ... 1901 a2 570 ... --
  bash /mnt/raid/smarton/fasth3-d30u08/t1901/r1901.sh a2 plan-a1.json fl flash serving. Only if a1 shows no returning cost.
- Broker at 08:58 PST: job 251 (task 1891) running since 08:52, 252 (task 1900) next, then 253 (mine): start by about
  09:10 PST, end by about 09:20 PST. Host load 10.6 (the quiet gate waits up to 150 s, rows then say clean: no).
- Fetch after the end: `mkdir -p tt-project/t1901/out/a1 && scp yyz2-d30u08:/mnt/raid/smarton/fasth3-d30u08/t1901/out/a1/{results,setup}.jsonl
  yyz2-d30u08:/mnt/raid/smarton/fasth3-d30u08/t1901/jobs/a1.log tt-project/t1901/out/a1/` and the lines of
  /mnt/raid/smarton/fasth3-d30u08/quiet/rows.log that name 1901.
- Next: [(a) done] (a) task 1893's table corrections (counts and seeds only) in /home/smarton/fasth3/private/best-timings/FRESH-INPUT.md
  and the answer by `ttp note --reply 15de16499ccfef3b`; (b) when a1 has ended: copy out/a1 + jobs/a1.log to
  tt-project/t1901/out/a1/, write read1901.py (after t1893/read1893.py): per clip wall, before forward 1 by stage, each
  forward, decodes, new programs, loads, frees, trace releases, device memory, load, chip clock, clean, digests;
  compare fl_after_text_N with fl_after_fl; (c) cost returns: cause line (file:line) and whether text needs the memory;
  does not return: second arm with serving's device parameters (task 1891's g4), one more job at most;
  (d) `ttp note "ROWS kind change: ..."`, `ttp note --reply e507442db34a726d`, `ttp note --to sulphur`, section in
  FRESH-INPUT.md, box-hours row if collect did not book it, `ttp obligation receipt o937`, tp-commit --check, result.json.

## 09:17 PST 12-14: arm a1 read, arm a2 sent

- a1 = yyz2-d30u08 broker job 253 (08:59:51-09:03:41 PST, rc 0, 231 s): rows in out/a1/; table and the cause lines in
  /home/smarton/fasth3/private/best-timings/FRESH-INPUT.md section 9. Answer on our device parameters: the first-of-kind
  cost does not return (first + last after text 10.78 / 10.82 / 10.81 / 10.85 s against 10.77 / 10.82 s after first +
  last; 0 new programs, 0 loads, 0 frees from clip 2 on; device memory constant). Nothing is evicted.
- Sent: reply to the serving project's note 6553f324ada103b3 (our note 9c999010552dcecb: job 219's env, command line,
  tree and build, and a1 beside its two statements); a1 rows to ltx-rt-mac (note 34acdccd887c0d3b, reply to
  e507442db34a726d). Texts in scratch/.
- a2 = broker job 257 (sent 09:12 PST, running 09:15 PST): plan-a2.json (mkplan_a2.py; a1's 12 clips, then 7 clips for
  the prompt rung 77824 -> 79872; pictures made on the box by box/stage1901b.py), serving's device parameters
  (`r1901.sh a2 plan-a2.json fl flash serving`). Sender log and rc: tt-project/state/runs/7434/t1901-a2.{log,rc};
  record: broker/a2.rec.
- Next step: when `ttp detach --check tt-project/state/runs/7434/t1901-a2.rc` passes, fetch
  yyz2-d30u08:/mnt/raid/smarton/fasth3-d30u08/t1901/out/a2/{results.jsonl,setup.jsonl,*.log} into out/a2/, compare clips
  0-11 with a1 (times, new programs, loads, frees, trace releases, device memory with the trace region), read clips
  12-18 (first clip on rung 79872, the return to it, the long text rung 75776), then: section 9.3 in FRESH-INPUT.md,
  `ROWS kind change:` note, rows to sulphur and ltx-rt-mac, `ttp obligation receipt o937`, result.json. No third job.

## 09:27 PST 12-14: arm a2 read (broker job 257, rc 0, 382 s, 09:15:18-09:21:39 PST); write-up in progress

Rows: `python3 tt-project/t1901/read_a2.py a2` (out/a2/results.jsonl, 19 clips; quiet-rows.txt: every clip `clean: no`,
host load 13-112, chip clock 1350 MHz x32 at each clip start).

- Kind change on the serving worker's device parameters (4352 B fabric payload, l1_small 32768, 640 MiB trace region):
  first + last after text 10.82 / 10.89 / 10.97 / 10.88 s, after first + last 10.90 / 10.88 s; text 10.05-10.15 s.
  From clip 2 on: 0 new programs, 0 loads, 0 frees, 0 trace releases; DRAM constant 2178.7 used / 1815.7 free MiB.
  The first-of-kind cost does not return; nothing is evicted. Same answer as a1.
- Clips 0-11: same picture and sound digests as a1's clips (12 of 12): the device parameters change no output.
- Clip 0 52.02 s (a1 31.42 s), first text clip 11.77 s (a1 10.65 s), same program counts (585, 41). The box's kernel
  cache folder gained 445 + 127 folders in the job's first two minutes against 51 + 4 in a1's: most likely kernel
  compiles for the changed device parameters (an inference; once per box, not per kind change).
- Prompt rung 77824 -> 79872 (first + last, 475-487 tokens): first clip on it 13.07 s against 11.25-11.27 s steady on
  that rung = about +1.8 s once (37 new programs: 20 in the text encoder for the new length, 16 in forward 1; text
  encoder 1.85 against 0.35 s; forward 1 2.48 against 2.27 s). Steady: forwards 2.26-2.28 against 2.15-2.16 s =
  +0.4 s a clip. Back on it after a text job and a short first + last job (clip 16): 11.25 s, 0 new programs.
- First long text clip (444 tokens, rung 75776): 15.40 s, forward 1 5.68 s, 41 new programs: +5.3 s once.
- 1722-token first + last prompt (clip 18, rung 79872): 16.22 s; text encoder 5.06 s with 22 new programs (new text
  length); forwards 2.29-2.31 s. Its repeat was not run.
- Reconcile, a2 clip 2: 0.75 + 8.58 + 0.056 + 1.402 = 10.79 of 10.824 s, residue 0.04 s.
- Gap to 8.0 s: first + last 10.8-10.9 s -> 2.8-2.9 s; text 10.05-10.15 s -> 2.0-2.1 s. The kind change is 0 s.

Both of my jobs are used (a1 = 253, a2 = 257). No third job.

Next step (in order): section 9.3 in /home/smarton/fasth3/private/best-timings/FRESH-INPUT.md; `ttp note "ROWS kind
change: ..."`; a2 rows to sulphur (`ttp note --to sulphur`) and ltx-rt-mac (`ttp note --reply e507442db34a726d`);
`ttp obligation receipt o937`; box-hours rows for 231 s and 382 s (tt-project/harness/bin/fasth3-box-hours);
tp-commit + `tp-commit --check`; result.json (status done, no_push).

## 09:29 PST 12-14: a2 written up and sent

Done: FRESH-INPUT.md section 9.3; `ROWS kind change:` note with both arms; a2 rows to sulphur (note
1de7331921647636, text scratch/rows-sulphur-a2.txt) and to ltx-rt-mac (note 559eca9e6729d34e, text
scratch/rows-mac-a2.txt); obligation o937 receipt; box-hours rows of 231 s and 382 s are booked (send.sh).
Next step: `tp-commit --check`, then result.json (status done, no_push). Nothing else is open.

Correction, 12-14 10:40 PST (task 1906, on ltx-rt-mac's note bf3e00d39d453768, both checked against the code): (1) the device DRAM figures of this section are per DRAM bank of a chip (8 banks a chip), not per chip: `ttnn.get_memory_view` gives `total_bytes_allocated_per_bank`, `total_bytes_free_per_bank` and `largest_contiguous_bytes_free_per_bank` (drive1901.py `_device_memory`). a1 has 76.8 MiB more free a bank than a2: the 640 MiB trace region is 80 MiB a bank, less 3.2 MiB that a2 uses less. (2) `trace_denoise` is set in the 4x32 (quad) preset, not in a 2x2 one (pipeline_minimax_h3.py lines 638-649, at c1386094baad and at origin/ltx-rt). What followed from it stands: the 4x8 preset has no denoise trace by default, so the release near lines 5187-5189 does not run in these jobs.
