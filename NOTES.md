# Task 1717 notes (audio ref cut 3)

State at 14:40 PST 12-12 (run 6690, after the 3rd compaction): nothing measured, no code change yet.

## Decided
- Route to every other FastH3 box is down since 14:16 PST: device jobs go to blx04's galaxy through its broker,
  in turn after tasks 1709, 1707, 1716 (coordinator update 14:28 PST). One route test before each job:
  `timeout 20 ssh -o BatchMode=yes -o ConnectTimeout=12 om-f3-gbh02 true`.
- Driver: tt-project/t1717/drive1717.py = task 1707's driver (/home/smarton/fasth3/private/audio-ref/t1707/drive1707.py)
  with a third length arm (a65, 6.5 s) and more timers (StateTensor.update, _device_metadata, _row_indices,
  _assembly_indices, _output_indices, _adaln_segment, transformer forward / prepare_static_sources / release_traces,
  tilerow_remap fallback).
- Run script: tt-project/t1717/run1717.sh = /home/smarton/fasth3/data/t1707/run1707b.sh with names changed.
  Build /home/smarton/fasth3/data/builds/a29b7b89691c, tree /home/smarton/fasth3/data/t1717/tree-<sha>.
- Measure-first plan (mode ref, one process): a5-s42,a8-s42,a5-s42,a65-s42,a8-s42,a65-s42,anc-s42,anc-s42.
- Data folder: /home/smarton/fasth3/data/t1717/ (rows file due 16:30 PST).

## Where the cost is expected (from the code read so far)
- pipeline_minimax_h3.py `_denoise` 4708-5252: `shape_key` holds layout.digest(); `_BucketState.holds` keeps one shape
  per rung, so a new reference length (and a return to an earlier one) rebuilds RoPE tables, AdaLN indices, tile map,
  assembly and output indices; a rung that is not warm releases the denoise traces and runs untraced first.

## Next step
Write the job files, CPU collect check, submit job m1 to blx04's broker in turn, then `ttp note "FIRST: ..."`.
Obligation o671: progress due by 16:15 PST.
