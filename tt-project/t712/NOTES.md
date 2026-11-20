# t712: widen the H3 preamble reuse key to hit across prompt token counts — stopped at step 0

Result (2026-11-20, PST): **stop, no code change.** Every tensor #701 caches depends on the exact prompt
token count L. None depends only on the shape or the padded length. A hit across token counts would have to
rebuild and re-upload all of them, so it would save about 0 s (the spec's stop line is under about 0.05 s).
Keying on the padded length alone, as sulphur's note 494b0f99e427c0df suggests, would reuse stale tensors
and give wrong output.

No device job ran. Base: origin/ltx-rt e6de7f07de2 (#701's cache landed).

## Why every tensor depends on L

The packed row order is `[text L rows | condition blocks | audio | video | pad]`, and media rows take the
time position `L + t` (packing.py: "prompt length shifts the whole media clock").

Checked on CPU for L=33 vs L=41 (`step0_hosttime.py`, output in `step0_hosttime.out`):

| Cached tensor | Depends on | Rows that change, 10 s t2v (73728) | 10 s fl2v first+last (75520) | 6 s t2v (63488) |
|---|---|---|---|---|
| rope_cos, rope_sin | L | 72600 (98.5%) | 74616 (98.8%) | 42360 (66.7%) |
| adaln, tsi | L | 16 | 24 | 16 |
| adaln_expanded | L | 0.2% of entries | 0.4% | 0.2% |
| adaln_tile_map | L, only when a section edge moves into another 32-row tile | 0 here | 0 here | 0 here |
| assembly_idx | L (rows shift by the change in L) | by construction | | |
| _tt_video_out_idx, _tt_audio_out_idx | L (start = L + ...) | all | | |
| _tt_logical_n | L (L + media rows) | 1 value | | |

The RoPE change is not only a row shift: with the rows lined up, 100% of media rows still differ, because
the time-axis block is cos/sin((L + t)·f).

## Cost of a rebuild, by part

blx06, 10Eros serving env, #701's base arm (job 781, 12 requests, every one rebuilds;
`/home/smarton/fasth3/data/t701/out_base/gen_*.json`, field `stamps`):

| Part | Range (s) | Mean (s) |
|---|---|---|
| RoPE host build (`build_rope_tables` + `prepare_rope_tables`) | 0.010-0.108 | 0.067 |
| RoPE upload (2 float32 tables, 37.7 MB each) | 0.021-0.056 | 0.037 |
| Index tensors, host builds | 0.010-0.120 | 0.058 |

The host builds are two-state: about 0.02 s in total on some requests and about 0.2 s on others, within one
job. CPU check on blx04 (`step0_hosttime.out`, box load 42-57 of 64): the two RoPE builds take 0.023-0.065 s
on 32 torch threads and 0.10-0.13 s on one thread; every other builder is under 2 ms. So the slow state is
the host waiting for CPU, not more work. What takes the CPU on blx06 during the preamble is not identified.

## What this means for sulphur

- #701's cache (on ltx-rt) hits only when the previous request on the rung had the same canvas, frame count
  and prompt token count. In sulphur's sample (84% same shape, 4% same prompt) that is the 4% of same-prompt
  repeats plus different prompts that happen to tokenize to the same count.
- The preamble is 0.13 s on a hit and 0.15-0.39 s on a rebuild, of a request of about 11 s.
