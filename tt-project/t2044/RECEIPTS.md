# Task 2044: imaging-score receipt and driver delta (Flash sparse arm N-E4)

Made 2026-12-16 about 20:10 PST from saved records. Nothing was scored, rendered or timed for it.

## Imaging-score receipt

- Operation: `tt-project/harness/bin/fasth3-score --list /home/smarton/fasth3/data/t2029/vb/list.txt`, started
  detached as `t2029-vb` in run 8231 of task 2029, 18:36:25-18:38:26 PST 12-16, exit 0 (`t2029-vb.rc` = 0).
- Backend: CPU, on the Beanfield scoring host yyz2-d26u08 (driver log: "[bean] 2 clips to yyz2-d26u08:...",
  "imaging_quality rc=0 in 64 s" for each clip, "SCORE_DONE scored=2 of 2 failed_parts=0"). No device backend.
  Dimension: VBench imaging_quality (the logs name the model: MUSIQ, checkpoint `musiq_spaq_ckpt-358bb6af.pth`).
- Source clips:
  - dense: `/home/smarton/fasth3/private/flash-sparse-schedule/ne4/encodes/D-s52.mp4`, 3,814,642 bytes,
    sha256 62cde7175164ad9b5e23c05df462200159cb1baa62de4f05eafb179e171c1e1a
  - N-E4: `/home/smarton/fasth3/private/flash-sparse-schedule/ne4/encodes/NE4-s52.mp4`, 3,952,926 bytes,
    sha256 f31f93b71b694aa51e714aaf26dddd427f21971bf1569092a8ef3a4ecce91a54
- Outputs:
  - `/home/smarton/fasth3/data/t2029/vb/D-s52.log`,
    sha256 8c730a26a89f545a9a3b430384b21dd32a9168bc257ca282964f46587bc755a0,
    row `VB {"tag": "t2029-D-s52", "imaging_quality": 0.7052328899367847}`
  - `/home/smarton/fasth3/data/t2029/vb/NE4-s52.log`,
    sha256 6bc0848269e749877dd6f7dc0d3fee18a357a74ad2cd187e4c493de670fe41a9,
    row `VB {"tag": "t2029-NE4-s52", "imaging_quality": 0.6981127176167052}`
  - list file `/home/smarton/fasth3/data/t2029/vb/list.txt`,
    sha256 30bad5858826dd4aee1d7d56f88727a88d67109be48e5ddcb1814a017acc45aa
  - driver log `tt-project/state/runs/8231/t2029-vb.log`,
    sha256 2ebf2c96a8728e2ff1fd6328d79d49c6226d3f9220dd8831a3d3129a0638f677
- Scoring spread: **no scoring-spread measurement on record.** Each clip was scored once in task 2029, and the N-E4
  clip has no second score anywhere. The one repeat on record is incidental: the dense seed 52 clip with the same
  sha256 62cde717... was also scored in task 2011's held list (run 8175, `vb2011held`, 16:40:32-16:55:54 PST, on the
  other host yyz2-c31u02, tag t2011-D-s52, log `/home/smarton/fasth3/data/t2011/vb/D-s52.fast.log`,
  sha256 560a4f066af0d9d49a4c32c9cbada4fefb7fb011d205cae8678c5b9ef57e00b3) and gave the identical
  0.7052328899367847. That is one clip twice, not a spread over renders or seeds.
- Other imaging_quality rows of task 2011, same tool, for context: N seed 52 0.6952703816606184, NE seed 52
  0.6965951114230685, dense seed 42 0.7186154476212866, dense seed 51 0.7233473086259002.

## Driver delta

Both drivers are saved, and their hashes match the bindings rows the jobs wrote in `setup.jsonl`:

| file | sha256 | lines | used by | committed (root) |
|---|---|---|---|---|
| `tt-project/t2011/drive2011.py` | c04127dfbd39557b49031a6e695949e35fd425120caf9af0ac5a5e8003dc33ae | 590 | jobs 228, 236 | ce78336ff538, 15:31 PST 12-16 |
| `tt-project/t2029/drive2029.py` | f5ea2da30bed9ee8d11de99649c52a899fa55a0175d8dc88a373950776ee99f6 | 594 | job 257 | 915f6d1b8db5, 17:30 PST 12-16 |
| `tt-project/t2029/drive2029k.py` | f2aa0204c5f68d6db571a92b2b08693582052e274cb93606345ddf5cb244471a | 599 | job 262 | 488e30403819, 18:33 PST 12-16 |

The diffs below were **made now (task 2044, 12-16 about 20:10 PST) from those saved files**; no diff was saved at the
time of the jobs.

- `driver-delta-2011-to-ne4.diff` = `diff tt-project/t2011/drive2011.py tt-project/t2029/drive2029.py`,
  sha256 461a32eaa3e3e7f7c6eb359cd284993304ee866fb3e8c0da39b7fd30977f9497, 29 lines. All of it:
  - adds the arm `"NE4": ({**SPARSE, "H3_SOL_SPARSE_STEPS_JOB": "3-6"}, True, (2, 3, 4, 5))`;
  - adds `EDGE_WIDTH = {"NE4": 4}` ("an arm not named here keeps 2");
  - `_edge_blocks(n)` returning `(0, 1, n - 2, n - 1)` becomes `_edge_blocks(n, arm=None)` returning
    `tuple(range(w)) + tuple(range(n - w, n))` with `w = EDGE_WIDTH.get(arm, 2)`;
  - `CUR` gets an `"arm"` field, set per clip, and the three callers of `_edge_blocks` pass the arm.
  Nothing else differs: for every arm but NE4 the edge blocks stay `(0, 1, n - 2, n - 1)`.
- `driver-delta-ne4-to-key.diff` = `diff tt-project/t2029/drive2029.py tt-project/t2029/drive2029k.py`,
  sha256 09ab56e2ad699ba118a7d63a974ea867ad1c7892d7d558560ccdfaca66bfbbce, 18 lines: adds the arm K (the same
  table through the key `H3_SOL_DENSE_BLOCKS=0,1,2,3,45,46,47,48`, with no driver edge override), adds that key and
  two Flash voice keys to the driver's lists of names, and makes the driver's expected dense set of an arm without
  the edge override come from the key.

Other kit files, as the jobs' bindings rows name them: drive1808.py d30c2ed6... and env2011.yaml c1b395db... (all four
jobs); job2011.sh 5a780d46... (228, 236), c2d54f18... (257), 10dbabda... (262); blx04-submit.sh 8a92e7fc... (228,
236), 531a7004... (257, 262).
