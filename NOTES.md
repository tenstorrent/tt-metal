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
