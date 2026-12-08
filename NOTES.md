# Task 1487: ErosMax two passes, per-clip chroma ramp trim (form pr with a bound)

Run 5513 (12-07 23:38 PST start).

## Done
- Step 1 rule: addendum "2026-12-07 23:45 PST (task 1487, cell ramp-guard ...)" appended to
  /home/smarton/fasth3/private/erosmax-colour/RULE.txt before any clip was opened (bound 0.93-1.00 at frame 8,
  lines G-a to G-e, clips G1 pan ex2 s44/42/43, G2 pan 12-04 render, G3 owl ex1 s44, H hedgehog, stand-ins S1 face
  text and S2 motion text; no face or fast-motion start-picture clip is at hand).

## Where things are
- 1482's reference scripts (read only): tt-project/worktrees/t1482/tt-project/t1482 (ramp1482.py, ramplut1482.py,
  rule1449.py, sat1449.py, motionrows1482.py), commit e75ff0db8240.
- My drivers: tt-project/t1487/ in this worktree. Results: /home/smarton/fasth3/private/erosmax-colour/t1487/.
  Frames (removed after each clip): /home/smarton/fasth3/data/t1487/.

## Next step
- Run tt-project/t1487/guard1487.sh through fasth3-cpu, read crops and difference videos first, then the numbers,
  post `ROWS erosmax-colour ramp-guard`. Miss: no code, hand back with a pick. Pass: step 2 (build).

## State 2026-12-08 00:00 PST (run 5513, after the 3rd compaction)
- Guard job done (rc 0, log state/runs/5513/guard1487.log, "GUARD DONE"). Ledger #8153 on blx04 for /home/smarton/fasth3/data/t1487 (close after rm -rf).
- g_8 per clip: ex2 v1tp s44 0.9969 trim, s42 1.0039 no trim, s43 1.0034 no trim; ex2 v1te s44 0.9914 trim; ex1 v1tf s44 0.9854 trim;
  hedgehog s44 0.9619, s42 0.9544, s43 0.9522 (all trim); fat s44 1.0010 no trim; mot s44 0.9916 trim, s42 0.9547 trim, s43 1.0089 no trim;
  shapes: 10 768x1344 1.0129 no, 10 768x768 0.9981 trim, 5 1344x768 0.9736 trim, 15 1344x768 0.9849 trim, 5 768x1344 1.0049 no, 15 768x768 0.9898 trim.
- Rows: /home/smarton/fasth3/private/erosmax-colour/t1487/<scene>/rows/<name>-{a0,prb}.json; curves <scene>/ramp/<name>.json; shapes/<name>.json.
- Next: write tt-project/t1487/guardtable1487.py (G-a..G-e), look at crops/strips/diff videos first (subagent), post `ROWS erosmax-colour ramp-guard`.
- Build map (Explore subagent): hook in pipeline_minimax_h3.py `_denoise_and_decode` around the `_decode_video` call (about line 3267-3276);
  video is np.uint8 (F, H*3//2, W) planar; the decode streams chunks to on_video_frames (first hand-out frames 0-16, read-only views), so a
  streaming caller needs the trim in a wrapper of on_frames; policy pattern = `vae_tile_overlap` in policy.py (key, table by weights digest);
  job kind via `sol_ref_job_kind(reference_kinds, keyframe_anchors) == "image"`; two-pass = `scheduler is not whole_schedule and refine is not None`
  and LOWRES_UPSCALE_ENV == "learned"; weights `EROS_MAX_V1_TURBO` (policy.py:121); tests: test_policy_minimax_h3.py (~715),
  test_decode_order_minimax_h3.py:157 (drives _denoise_and_decode with stubs). Log with `self._log(f"chroma ramp trim: ...")`.

## 00:10 PST 12-08: guard read done, MISS on G2 -> no code (the rule of 23:45 PST)
- Table: `/home/smarton/fasth3/private/erosmax-colour/t1487/GUARD-TABLE.txt` (python -I tt-project/t1487/guardtable1487.py).
  Verdict line: G1:holds G2:MISS G3:holds S1:holds S2:MISS G-e:holds -> BUILD does not start.
- Look first (stills, difference x16 sheets, /home/smarton/fasth3/data/t1487/look): no new artifact in any clip;
  prb only lowers colour slightly and evenly; frame 0 bit-identical; mp4s not played.
- G2 (v1te ex2 s44, the 12-04 pan render, served recipe): g_8 0.9914, trimmed; colour/own frame 0 at 48 and 120
  goes 0.996 0.986 -> 0.987 0.978 (0.009 and 0.008 farther from 1.0, allowance 0.005). Flicker, luma, copies ok.
- S2 mot-s44 (text stand-in): g_8 0.9916, frame 8 0.952 -> 0.945 (0.007 farther). Others hold or are not trimmed.
- G-e: hedgehog s44/42/43 g_8 0.9619 0.9544 0.9522, prb export sha = task 1482's pr export.
- My pick for the coordinator: prb with the bound 0.93 <= g_8 < 0.990 (trim only when the clip's own rise at
  frame 8 is outside the 0.99-1.01 line). By the rows at hand G2 (0.9914), v1tp s44 (0.9969), mot-s44 (0.9916)
  stay as served; owl (0.9854), mot-s42 (0.9547), hedgehog stay trimmed and hold. Caveats: a line changed after the
  clips were opened (needs a new dated addendum and a fresh clip); thin margin G2 0.9914 / owl 0.9854; hedgehog
  15 s 768x768 (0.9898) still trimmed and moves 0.010 farther at 24-120 on decoded frames.
- Not built: build, cpu-tests, device-on-off, unchanged-cells, checks, push, sulphur-note.
- Left in this run: ROWS notes, frame0-read (step 5, CPU, capped), clean-up (keep look sheets in X/look, rm
  /home/smarton/fasth3/data/t1487, close ledger 8153), tp-commit --check, result.json (hand back with the pick).

## 00:25 PST 12-08: ROWS notes posted, frame0-read done, clean-up done
- ROWS erosmax-colour ramp-guard posted in 3 parts (texts: tmp/rows1-3.txt, not tracked).
- frame0-read (subagent, CPU): mp4 frame 0 / start picture s44 1.052, s42 1.051, s43 1.049. Not the measure or
  the export (both BT.601 limited; the picture through the same x264 export +0.1 %). Frame 0 is generated, not held:
  final latent frame 0 against the picture's condition rows: spread ratio 1.019, correlation 0.996; hand-off before
  the refine 1.000 -> the refine adds about 2 % in the latent. VAE round trip share: not measured. Raw yuv gone.
  Files: /home/smarton/fasth3/private/erosmax-colour/t1487/frame0/ (frame0.py, frame0.json, arms.py, arms.json).
- Look sheets kept: /home/smarton/fasth3/private/erosmax-colour/t1487/look/ (49 files).
- /home/smarton/fasth3/data/t1487 removed, ledger 8153 closed. Obligation o569 progress recorded.
- Next: result.json (hand back with the pick; follow-up `continue:` for the build once the coordinator decides).

## Hand-off check send-back (00:30 PST 12-08): driver names and comments
- The hand-off check's scan named duplicate function names and two dated comment lines in the drivers.
- Fixed: guard1487.sh `clip` -> `guard_clip`; ramp1487.py `trim` -> `ramp_trim`, `decode` -> `decode_frames`;
  guardtable1487.py `row` -> `rows_json`, `clip` -> `clip_lines`; the head comments of the three state the rule.
- Checked: guardtable1487.py prints GUARD-TABLE.txt byte for byte; ramp1487.py info on the hedgehog s44 clip gives
  g_8 0.9619 as before.
- Stay: rule1449.py and sat1449.py are byte-identical copies of task 1482's measuring scripts (cmp), kept so the
  rows match 1482's; the numbers in the drivers are the rule's frames, boxes and thresholds.
- Next step: write result.json again (scan_fixed, scan_stays, new head) and stop. No build, device job or push.
