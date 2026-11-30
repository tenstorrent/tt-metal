# t1041: playable pairs for the user's look at the base H3 step cache (10 s text, 20 camera seeds)

Done 02:44 PST 2026-11-30. Order o174. Look folder only, no code change (no_push).

- Output: /home/smarton/fasth3/private/t927-stepcache/look-10s/ (pair_s0.mp4 .. pair_s19.mp4, README.txt, 41 MB).
- Sources: /home/smarton/fasth3/data/t927/out_cam10_f243/t2v_<cam>_s<seed>_{off,default}.mp4 (40 clips, all there;
  even seeds cam1 pan, odd seeds cam2 tracking). Left = off, right = default (cache on), 640 px a half, labelled,
  left clip's sound copied, x264 crf 23 preset medium.
- build_pairs.sh builds (skips pairs already there), check_pairs.sh checks (check.txt: PASS 20 of 20),
  mk_readme.py writes README.txt from gate.txt, bg.jsonl and cam.txt (numbers copied, nothing recomputed).
- Ran through fasth3-cpu (nice 19, CPUs 16-23, 4 threads) instead of the spec's 8 threads on 16-31,48-63:
  the standing CPU batch rule (#815) is the stricter one. 62 s for all 20.
- Top three by imaging drop: seed 2 (-0.0075), seed 17 (-0.0050), seed 19 (-0.0046).
- cam-10s/ already held unlabelled sbs_t2v_*.mp4 (1344x384) from the scoring run; left as they are.
