# Task 1893: fresh-input seconds per stage on yyz2-d30u08 (order 5886, o933)

State 06:56 PST 12-14 (run 7393, after the 3rd compaction): reading done, nothing sent yet.

## Told times
Flash rows about 08:15 PST, full table and kit change about 10:00 PST (order due 10:30 PST).

## Plan (at most 5 broker jobs, each <= 570 s, BROKER_BOX_QUIET=1, through templates/broker-box/send.sh)
1. Job f1: Flash t2va process, 4 forwards, tree-bd5ff4ccf50e over build-a29b7b89691c: text kind and first+last kind;
   per kind warm x2, warm timed, fresh, repeat, repeat2, fresh prompt of a seen length.
2. Job f2: Flash ref2va process (as served: MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0; voice split on by tree default):
   first+last+voice warm, fresh (in-B pictures + voiceB-ref.wav + new prompt), repeat, repeat2, voice-only-new.
3. Job l1: LightX2V first+last (driver from tt-project/t1857/drive1857.py).
4. Job e1: ErosMax stream recipe 4 small + 2 full, first+last, new start picture (t1856 kit on the box).
5. Spare.

## Driver
tt-project/t1893/drive1893.py = copy of tt-project/t1842/drive1842.py + stage marks (wrappers around pm.<name> and
pipeline methods, no model code change) + fresh/repeat/repeat2 clips. Box script from t1842/job1842.sh's run line,
without its flock and holders loop. Box folder /mnt/raid/smarton/fasth3-d30u08/t1893 (needs job.env, ledger entry).

## Facts found
- Prompt cache (_encode_request_prompt): run 1 encodes, run 2 encodes + reads back, run 3+ reuses (upload only).
  Keyframe cache reuses from run 2. So the kit's warm rows (3rd+ run) carry no text or picture encode.
- R2 rows (t1868, a4 = Flash first+last 4f): first clip of a process 25.6 s, 2nd 10.52 s (encoder 0.42 s),
  timed 10.22-10.29 s (encoder 0.03 s, vae_encode 0.005 s). c4 (voice): 30.3 / 11.56 / 11.13-11.20 s.
- Inputs on the box (ours): $S/in/voice (man; warm set), $S/in/pics = $T/t1857/in-A (cat garden), $T/t1857/in-B
  (cat old town), voices $T/t1749/in/voiceB-ref.wav (6.75 s), voiceA-2nd.wav (6.08 s). No copy needed for Flash.

## Next step
Write drive1893.py and the box script, stage $T/t1893 (ledger entry), send job f1 with ttp detach + send.sh run.
