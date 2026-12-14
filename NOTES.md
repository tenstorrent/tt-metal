# Task 1913: land the voice encoder's one-matmul-program change (notes; stays off ltx-rt)

## Done (13:20 PST 12-14)
- Step 1: code commit 866e64f2e43c on this branch, on ltx-rt tip 91b739f8f40b; a cherry-pick of bd1364aa100a
  (task 1909), `git diff bd1364aa100a HEAD` empty for both files; +46 -1.
- Step 2, CPU tests on the head (build /home/smarton/fasth3/data/builds/91b739f8f40b, no device): the H3 policy test
  file, 4 host tests of test_audio_minimax_h3.py and the 4x8 preset test of test_pipeline_minimax_h3.py:
  209 passed, 1 skipped (real-checkpoint fusion test: no audio_vae on blx04). Log: state/runs/7509/out/clip-2.log.
  The new test fails on the base encoder file: `['linear', 'minimal_matmul'] == ['minimal_matmul', ...]`.

## Open
- Step 3, device job: box yyz2-d30u08 (task 1909's kit there; build-91b739f8f40b = a build of the tip exists there).
  At 13:15 PST job 328 of task 1908 waited in its queue: no send while one waits.
  Plan: tt-project/t1913/{stage1913.sh, box/flash1913.sh, drive1891.py (task 1891's committed driver), wait-send.sh}
  in the project root; tree-866e64f2e43c and kit folder t1913 on the box; one job `flash1913.sh <tag>`:
  part 1 = drive1909.py's five cases (env of flash1909.sh), part 2 = one LightX2V voice + first + last clip
  (drive1891.py, T1891_MESH=serving, arm off) if 300 s or more are left. Exit 7 = clip stopped on time: same tag again.
- Step 4: tell-first note to ltx-rt-mac (reply 93374bac1f7430fe), ponytail lane, land branch
  `ttp/t1913-land-the-voice-encoder-s-one-matmul-prog-land` from origin/ltx-rt + cherry-pick 866e64f2e43c,
  `ttp push --detach`; then `ttp task FastH3 superseded 1909 <sha>`, `ttp note "landed: ..."`, serving note
  (reply 7879e336769ab439).
- Step 5: saved evidence of job 317 under tt-project/t1913/ (project root), reply to 93374bac1f7430fe.

## Next step
Write the four kit files, killscan, tp-commit, stage, ledger entry, device-lint, start the detached wait-send.
