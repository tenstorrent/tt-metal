# Task 1621: Flash text rung 73728 gets a lower bound (73386 packed tokens)

- Code commit: 77a54c85f2b5 (base: origin/ltx-rt b3c81d4fdda5), +38/-14 lines in pipeline_minimax_h3.py,
  pipeline_minimax_h3_flash.py, test_flash_minimax_h3.py. It is the head of the land branch
  `ttp/t1621-flash-rung-73728-lower-bound-so-the-9-s--land` (first version 992998980515; the review's note, one assert
  that the new test repeats, was taken by amending).
- Change: `_select_bucket` hands the request's length to `_request_ladder`; Flash keeps a text rung only when the
  request packs to `FLASH_TEXT_RUNG_MIN_TOKENS` (73728: 73386) or more. Warm-up forces its rung, so it is untouched.
- Flash builds no VSA config (only the Turbo pipeline does), so the length is the packed token count.
- CPU tests (build /home/smarton/fasth3/data/builds/a29b7b89691c, via fasth3-cpu and /tmp/t1621-pytest.sh):
  test_flash_minimax_h3.py 42 passed; on the base the new test failed with 73728 in place of 76800 for 9 s.
- `ttp checks` on 77a54c85f2b5: 4 checks passed (run 6120). Review lane: pass, no findings (run 6120 ponytail.json).
- Table rebuild: task 1611's two builders (tt-project/t1611/tokens1611.py and table1611.py in the project root), run
  from temporary copies with these edits and no copy kept here:
  tokens1611.py: `FLASH_TEXT_RUNG_MIN_TOKENS` joins the names read from pipeline_minimax_h3_flash.py (line 70) and the
  names it executes (line 77); line 100 calls `p._request_ladder(anchors, tokens)`.
  table1611.py: the three `("text", 9, <size>)` entries of RENDERED (lines 23-25) go, as those shapes take no Flash rung.
  Run as task 1611 ran them, on a copy of the five minimax_h3 files of the code commit.
  Results: tt-project/t1621/shapes72.json: 3 of 216 rows differ from task 1611's: 9 s text at 1536x672, 1344x768,
  768x1344 (window 73728 for prompts of 2879-3008 tokens gone, rung at 3008 tokens 73728 -> 76800).
  tt-project/t1621/SHAPES-72.txt: only those three rows and the count line (12 -> 9 of 72 shapes) differ.
- The commit hook `check-models-do-not-import-tests` fails on ltx-rt itself (models/tt_dit/tools/diffvae_bench.py:756,
  not in this change): committed with SKIP for that one hook.
- Landed on ltx-rt 2026-12-09 03:29 EST: 77a54c85f2b5b7be4cda105df81a576671819655 (`ttp push` from the land branch).
- Note to sulphur queued (3b30eae9ab6eab9c): the commit, nothing to warm changes. Obligation o569: receipt recorded.

Nothing is left to do.
