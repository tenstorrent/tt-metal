# Task 1842 notes (Flash reference overhead, next exact pieces)

## State at 21:22 PST 12-13 (run 7193)
- Step 0 done: sulphur note 1d3e5b4cb75abce1 (tip 721c4cfd08d2 = fd342a5f7f68 + a3d221d5324c + a tidy; serve line stays).
- Box: yyz2-d30u08 first (coordinator 21:10 PST). tt-buddy installs its broker there (about 30 min from 21:20 PST):
  NO direct job, nothing queued on the lock; once `ssh yyz2-d30u08 command -v tt-device-mcp` answers, submit through it
  (`tt-device-mcp run-bg ... -t 600 --preemptable`, form: tt-project/t1831/send1831.sh). send1842.sh exits 9 when a broker
  answers: its broker path is still to write.
- Staged on the box: /mnt/raid/smarton/fasth3-d30u08/tree-721c4cfd08d2 (sha256 checked; ledger entry 10200, undo removes
  the tree and /mnt/raid/smarton/fasth3-d30u08/t1842). Local copy: /home/smarton/fasth3/data/flash-ref-overhead/stage.
- Kit: tt-project/t1842/{drive1842.py,job1842.sh,send1842.sh} (tp-commit 5c0831aebeca). Build on the box:
  build-a29b7b89691c (same build 1809's check used; the tip's key 7521c0d87053 differs by a profiler-only kernel line).
- No device job has run yet. Job t1842-j1 (arms c cs a on tree-721c4cfd08d2 = the tip check) was withdrawn from the lock queue.

## Next steps
1. Tip check: `send1842.sh send t1842-j1 tree-721c4cfd08d2 c cs a` (through the broker when it answers); the 9 clip hashes
   must equal /home/smarton/fasth3/data/flash-ref-overhead/out/tree-4065f4f71152/{c,cs,a}/results.jsonl (rows "sha");
   seconds beside 16.01 / 16.28 / 14.64 s. Then the serve line (backup, ancestor check), notes.
2. Piece (a) rows: jobs `c4 c4o a4`, `cs4 cs4o as4`, `cp cpf ap` (short prompt, voice pads to 77824; cpf = floor line at 77824).
3. Piece (b): set-up rows (pipeline_minimax_h3.py:527, 5090-5118; transformer_minimax_h3.py:53, 512, 528-537).
4. Piece (c): code read of a sheet forward against a voice forward.
5. Fold follow-up 20784 into the next commit on the Flash file pair (test tidy + one comment line or a narrowing of reads_floor).

## State at 21:35 PST 12-13 (run 7193, after the 4th compaction)

- Broker: tt-buddy's device broker takes jobs on yyz2-d30u08 since 21:22 PST (coordinator update 21:27 PST): every
  device job goes through it, never a direct run. Kit (tp-commit 88f0860eb6bc on fasth3-opt): `send1842.sh send
  <job name> <tree folder> <arm>...` submits `brk1842.sh` with `tt-device-mcp run-bg -t 600 --preemptable`, polls the
  rc file, copies log and out/ back, writes `jobs/<job name>.res` (`rc secs load brokerjob`).
- Tip check sent 21:34 PST: `ttp detach t1842-tip` -> job t1842-j1 = arms c cs a on tree-721c4cfd08d2. Its rows:
  /home/smarton/fasth3/data/flash-ref-overhead/out/tree-721c4cfd08d2/{c,cs,a}/results.jsonl; the 9 timed `sha`
  values must equal out/tree-4065f4f71152/{c,cs,a}. Then: serve line (backup, ancestor check), `SERVE line:` note,
  sulphur note.
- Next jobs (pair arm first in each): `c4 c4o a4`, `cs4 cs4o as4`, `cp cpf ap`, then `co cso` if 6-forward off rows
  are wanted from the tip (1809 has them from tree 13e7d49f9579).

## Piece (b), set-up rows: what was read (no code yet)

- Source table: `[prompt (cap) | condition video (cap) | condition audio (cap) | audio | video]`. ref2va caps:
  prompt 61440, condition video 149632, condition audio 2432. Real rows: twin 2016 keyframe rows (cap 2112), voice
  2016 video + 515 audio, sheet about 4040 video. So a ref2va job uploads and projects 149632 rows of which
  2016-4040 are real (pipeline_minimax_h3.py:5163-5198; transformer `prepare_static_sources` 485-545).
- The padded condition rows are never read: `_assembly_indices` (pipeline 2362-2393) points pad rows at source row
  0 and indexes only the real condition rows. So projecting only real rows changes no read row, if proj_in gives the
  same per-row values at a smaller row count (the device sha256 check decides).
- What a smaller shape must respect: (1) `_tt_cond_video` is one StateTensor bound at cap size before traces;
  under traced serving `update` copies into that buffer (utils/tracing.py:56-81), so a smaller tensor needs a second
  StateTensor bound before capture; (2) `prepare_static_sources` advances `row` by the tensor's own row count, so the
  offsets need the caps passed in; (3) proj_in / to_layout / slice_write at the small shape must be compiled before
  trace capture (precedent `_warm_prompt_pad`, pipeline 4175-4197; `_capture_traces` 3846); (4) a CPU test that
  fails without the change.
- Design if built: two shapes only for ref2va's condition video: a small rung (8192 rows: keyframes + a sheet)
  when the real rows fit, else the cap. It touches the core H3 pipeline shared by every ref2va model, for 0.10 s.

## State at 21:42 PST 12-13 (run 7193, after the 5th compaction)

- Coordinator updates 21:33 and 21:38 PST: broker jobs on yyz2-d30u08 go without the box lock; Quad's reliability
  run can cap the chip clock at 1200 MHz: read `/sys/class/tenstorrent/*/tt_aiclk` inside each job, write it beside
  the seconds rows (`aiclk` = [lowest, highest, chips] in results.jsonl; `clock <min> <max>` in the job log, kit
  commit 6c554df2fa2f on fasth3-opt), leave out any seconds row taken capped. Hashes and picture rows are not
  touched by the clock. Nothing on yyz2-c21u08 (chip fault 21:33 PST).
- Job t1842-j1 (tip check, broker job 005, arms c cs a) was sent before the clock rule: its rows have no `aiclk`.
  A sample from outside at 21:37 PST read 1075-1200 MHz on 32 chips (cap on): its seconds are left out, its hashes
  stand. A row counts as uncapped only when its `aiclk` highest value is clearly above 1200.
- Piece (c), code read (Explore subagent; a read, not a measurement): nothing exact is removable on the device for
  sheet over voice. The ring SDPA already skips key chunks past the real length and trims padded tiles
  (attention_minimax_h3.py:905-932; ring_joint_kv_pad_derivation.hpp:129-143); the sheet has ceil(79700/32)=2491
  real key tiles against the voice's 2439 = +52 key tiles (+2.1 %) for all 312 query tiles on every device: real
  work. Pad query rows are computed, but the sheet has only 172 of them (under one 256-row Q chunk). Host gap
  0.05-0.07 s (pipeline 3162-3213, once a request): most likely the prompt encode at 3134 (the sheet picture adds
  vision tokens; reading back costs about 0.05 s, comment at 2029-2031), not proven; the `reference encode` log
  line at 3185 would confirm or rule out the VAE path. Exact host candidates: piece (b) itself; caching the picture
  key (references.py:231) and the prompt-reuse key (pipeline:287) by object, 2-10 ms. Not built.
- Piece (b) decision: see below once taken. Option A (a small condition-video rung beside the cap) changes the core
  H3 pipeline and transformer shared by every ref2va model for about 0.10 s a clip.

Next: read t1842-j1 (`jobs/t1842-j1.res`, `out/tree-721c4cfd08d2/{c,cs,a}/results.jsonl` against
`out/tree-4065f4f71152`), move the serve line on equality, then send `c4 c4o a4`, `cs4 cs4o as4`, `cp cpf ap`.
