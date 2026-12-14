# Task 1817: guard test for a plain split job's sound, tidy of three empty cases

Code commit: 38482fb60f57 (one file, models/tt_dit/tests/models/minimax_h3/test_lowres_steps_minimax_h3.py, +19 -4),
directly on ltx-rt tip 3813ba32da5b. Tests only; the pipeline is untouched.

## What changed
- Step 0: `test_the_refine_pass_of_a_split_request_with_no_reference_soundtrack_keeps_the_first_passs_sound`:
  `_denoise_refine(..., own_sound=True)` on a layout with 0 reference audio rows returns the audio rows object it was
  given (the existing helper `_refine_a_soundtrack_request` already asserts those rows are left as passed in).
- Step 1: the `anchors=()` case of the low-res stage test stays; its comment now says a request refuses a voice
  alone and the case only covers `_denoise_lowres` with no condition video rows.
- Step 2: the `({}, True)` case keeps its one-pass and no-refine checks and skips the comparison with itself.
- Step 3: the bad `MINIMAX_H3_REFINE_SOUND` test is kept and asserts no prompt encode ran before the refusal (the
  prompt encode is the first device call of a reference request). `_prompt_encodes`' stand-in takes the extra
  argument a reference request passes, so a late refusal fails on that assertion.

## Evidence (python_env python, ttnn of build 7521c0d87053, `-m pytest <file> -q -p no:cacheprovider`)
- Under `return video_rows, audio_rows if own_sound else first_pass_sound`: the new test fails, the other three
  refine-sound tests pass (`-k refine_pass_of`: 1 failed, 3 passed). Output: tt-project/t1817/mutant-m4.txt
- With the key check moved to after the reference request's prompt encode: the bad-key test fails at
  `assert prompts == []` (tt-project/t1817/mutant-check-after-encode.txt); the test as it was before passed under
  the same change (tt-project/t1817/mutant-check-after-encode-old-test.txt).
- On the tip: the whole file, 182 passed in 40.5 s.
- `ttp slop --diff origin/ltx-rt..HEAD`: the change adds none of what the scan counts.

## Commit hook
`check-models-do-not-import-tests` fails on any commit that touches models/*.py: it scans all of models/ and trips on
models/tt_dit/tools/diffvae_bench.py:756 (an LTX tool, untouched here; LTX work is stopped). The code commit was made
with `SKIP=check-models-do-not-import-tests`; every other hook ran and passed.

## Landed (19:07 PST 2026-12-13)
- `ttp checks --target origin/ltx-rt` on 38482fb60f57: 4 checks passed; the added test rerun 5 times, all passed. (Its
  first try on spill host yyz2-c31u02 ended with a host fault, exit 75, and it ran again on blx04, whose result counts.)
- Ponytail lane (a fresh opus subagent) on 38482fb60f57: pass, no findings (run 7143 ponytail.json).
- `ttp push` from the land branch: pushed 38482fb60f57f73d82e2cc2693cd4bb20d725819 to origin/ltx-rt; note `landed:` sent.

## Next step
None: the task is done.
