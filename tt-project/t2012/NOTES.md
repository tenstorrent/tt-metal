# Task 2012: LightX2V + voice reference 10 s, hard cut at frame 165 on c43101b15110?

State of 13:50 PST 12-16 (run 8091).

## Done
- Step 1: reply to sulphur's note 3d7bff4909e40344 sent 13:37 PST (note 4dac1d3f7a310446).
- Step 2 (records): `cutscan.py` is sulphur's hard-cut rule (clip_quality.py hard_cuts: 96 px grey, step >= 8.0 and
  >= 8.0x the neighbourhood median, frame = i + 1). 12 saved LightX2V voice clips of task 1735 (tree a03c58046a92,
  `/home/smarton/fasth3/private/voice-ref/lightx2v/clips/`): all 243 frames, no hard cut (largest steps 7.6-11.8
  at frames 3, 9 or 242, ratio 1.2-2.1). ROWS note sent about 13:47 PST.
- Frame 165: frames 164 and 165 are both decode chunk 9 (offsets 11-12), both latent 48; chunk 9's seam fade is
  frames 153-157. No decode, tile or latent edge of ours at 165.
- Sulphur's task 11487 record: the failed leg (video_7440, h3-fast-r2v, seed 42, voice male0) got ex1's start
  picture and prompt but ex4's last picture (p9.py's P.fit_last() returned a cached p9/last.1344x768.jpg, sha256
  87716ac0cdf0). So the request itself ends in another scene. Unproven as the cause until rendered on both trees.

## Plan for step 3 (nothing submitted yet)
- Lanes yyz2-c21u08, f201, f202, om-f3-gbh02: route down at 13:36 PST -> blx04 through its broker.
- Trees: tip 8f14ca6224ce on build /home/smarton/fasth3/data/builds/91b739f8f40b; 54bc1bd94258 on build
  /home/smarton/fasth3/data/builds/a29b7b89691c. Stage both with git archive under /home/smarton/fasth3/data/t2012/trees/.
- LightX2V Turbo ref2va, 4 forwards (num_inference_steps=5), 243 frames, 1344x768, seed 42, voice male0,
  MINIMAX_H3_DYNAMIC_LENGTH=0, sound kept. Arm A = sulphur's request (ex1 first + the wrong ex4 last + male0 +
  ex1 prompt); arm B = the same with ex1's own last picture.
- Inputs: voice /home/smarton/sulphur/ltx-server/tt-project/state/runs/34505/ar1/in/male0.wav; wrong last
  /home/smarton/sulphur/ltx-server/tt-project/state/runs/35944/p9/last.1344x768.jpg; ex1 first, ex1 last and the
  prompt: from sulphur's mode_matrix_inputs (not yet located).
- Job files to write here: drive2012.py, run2012.sh, unset.inc, env2012.yaml, blx04-submit.sh (copy of the harness
  template, names only), chain2012.sh. Patterns: tt-project/t2010/, /home/smarton/fasth3/data/t1957/job/.
- Weight cache: /home/smarton/fasth3/data/t1957/dit_lx (tip), /home/smarton/fasth3/data/t1707/dit_cache (54bc).

## Next step
Locate inputs, stage trees, write the job files, collect-only on both trees, device-lint, scale note, submit.
