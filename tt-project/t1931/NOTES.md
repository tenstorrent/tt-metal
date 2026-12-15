# t1931: reference voice encoder, time split off against on (parity read, no_push)

Times PST (host clock UTC: PST = UTC - 8). Run 7622 started 00:03 PST 12-15. Rows promised to the chat by 02:30 PST.

## Do 1, the read (done, no device), code of ltx-rt c43101b15110

- Split: `MiniMaxH3Pipeline._build_audio_encoder` (pipelines/minimax_h3/pipeline_minimax_h3.py) builds
  `MiniMaxH3AudioEncoder` with `ParallelFactor(factor=8, mesh_axis=1)` when `audio_t_shard` is true (4x8 preset; key
  `MINIMAX_H3_AUDIO_T_SHARD` read once at the pipeline build), else factor 1. The 8 time parts run the DAC trunk, are
  gathered (`_all_gather_t`) before the causal attention block (`pre_block`), then `mean_proj`.
- Pad: the pipeline's `encode_references` (references.py) pads every window on the host with zeros to 604 hops
  (483,200 samples, 15.1 s; `_reference_audio_pad_to_max_duration = True`, the class default, never set False), keeps
  rows `[:ceil(samples/800)]`. The encoder is built with `pad_samples = 604*800`; with the split on the device length
  is rounded up to hop*8: 608 hops (4 hops of alignment pad, zeroed after each conv by `_zero_tail`, masks released
  after each encode). So the 8 parts are always 76 hops (1.9 s) each: no window length gives uneven parts. A shorter
  window changes only the content (more zeros), not a shape.
- Halo: `_t_neighbor_pad` (layers/audio_ops.py) sends halo rows between neighbour columns through the audio CCL
  manager's buffers (shape-keyed, persistent, rewritten at each use; a row wider than a fabric packet goes in pieces,
  5b8e5dee0004).
- Second encode in one job: kept rows `_reference_rows` are keyed by (pad flag, sha256 of the windowed waveform), not
  by the split: the same voice at the same window in one pipeline is not encoded again; another window is a new encode
  on the same encoder. An encoder built for the other split is evicted and rebuilt (`_prepare_audio_encoder`), CCL
  buffers stay. Keep policy differs with the split on (kept encoder not loaded while denoise traces are active:
  traces released first).
- By design: no difference between off and on at any window. Proof in the tree before this task: only
  `test_audio_encode_as_the_pipeline_builds_it` (torch.equal at the full 604-hop random waveform) and task 1926's one
  10 s clip. Not tested before: content shorter than 604 hops, repeated encodes, shorter after longer, a rebuild.

## Do 2, the job

- Files: `parity1931.py` (driver), `job1931.sh` (job script; from t1930/job1930.sh). On the box:
  `/mnt/raid/smarton/fasth3-d30u08/t1931/{bin,cwd,home,out/<tag>,job.env}` (ledger entry made before the folder).
- Encoder built as the pipeline builds it (as the tree test), windows cut and padded as the pipeline does. Voices:
  `male0` (255 hops, the 10 s job's voice: its 10.125 s window leaves it whole = the control), `long` = male0 +
  female0 + male1 + female6 cut at 604 hops. Windows (frames/24): 51 f 2.125 s 85 hops; 79 f 3.292 s 105333 samples
  (not a whole hop; 132 rows); 123 f 5.125 s 205 hops; 159 f 6.625 s 265 hops; 243 f 10.125 s 405 hops; 363 f = 604
  hops; and exactly 1.9 s (76 hops, one part) and 3.8 s (152 hops, two parts).
- Builds in one process: off, on, off2, on2. off/on run 15 pad-to-max cases (c01..c15, with repeats c02, c11, c12
  and shorter-after-longer c04, c11, c13) and 8 pad-to-hop cases (h01..h08); off2/on2 run 5 cases after a rebuild.
- Rows: `out/<tag>/rows.jsonl` (kind encode | split | repeat | rebuild | build | ...), npy per encode.
- Kernel root build-a29b7b89691c (4th argument), host libraries build-91b739f8f40b, tree t1925/tree-c43101b15110.
- Codes: 0 all builds done, 7 stopped on time (send again with the same tag; done builds are skipped), 6 failed.

## State

- 00:21 PST: broker job 485 on yyz2-d30u08 (tag parity, budget 570) sent with `ttp detach t1931-parity` (log and rc in
  run folder 7622; check: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/7622/t1931-parity.rc`).
  Queued behind the broker's health gate (Quad's job 484 yielded 00:21).
- Read: `ssh yyz2-d30u08 cat /mnt/raid/smarton/fasth3-d30u08/t1931/out/parity/rows.jsonl > <local>` then
  `python3 tt-project/t1931/table1931.py <local>`; job log `out/parity/job.log`.
- Code 7 (stopped on time): send the same command again with the same tag (done builds are skipped).
- Then: notes `ROWS voice split parity: ...` and `ROWS voice split parity, times: ...`, the reply
  `ttp note --reply e16d18e49f772bd9`, result.json (cells control-10s, short-windows, uneven-length, repeated-encode,
  answer-sent; `message` = the chat answer; no_push).
- /dev/shm temp files of the read: deleted 00:22 PST.
- Written outside the task folder: only `/mnt/raid/smarton/fasth3-d30u08/t1931` on the box (ledger #10764, ends 12-22).
