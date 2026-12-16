# Task 2016: Mystic 8 + 3 LCM, device run of the refine-sound default path on the ltx-rt tip

Times PST (America/Los_Angeles). Order o1067 (message id 6709), last open piece. Continues task 1990.

## Pass rule (written 14:25 PST 12-16, before the job; never rewritten)

One blx04 broker job, one model load, Mystic 0.25 fuse (v1tm025), two passes 8 + 3 LCM, 10 s 1344x768, Momo seed 42,
the same start noise in both arms, pipeline not patched (hooks only wrap a function and call the original).

1. Arm `default` (MINIMAX_H3_REFINE_SOUND unset) returns the refine pass's sound: the rows `_decode_audio` is given are the
   rows the refine pass's own `_denoise` returned, and they differ from the rows `_denoise_refine` was given.
2. Arm `off` (MINIMAX_H3_REFINE_SOUND=off) returns the first pass's sound: the rows `_decode_audio` is given are the rows
   `_denoise_refine` was given, and they differ from the rows the refine pass's own `_denoise` returned.
3. The video stream md5 (`ffmpeg -map 0:v -c copy -f md5`) is identical between the two arms.

All three hold = the Mystic row of `policy.REFINE_SOUND_ON` is hit on the tip: yes. Line 1 fails = no: then find why the key
does not match (weights digest, forwards, sampler; the wrapped `refine_sound_listed` records its arguments and result),
report it, propose the fix with its CPU test as a follow-up. No fix is written here.

Rows per arm: side against mid (whole band and voice band), LUFS, peak dBFS, clipped samples, words read.

## State

- Tip of origin/ltx-rt at 14:15 PST 12-16: c24324150f4f044c71ec81d5e1b0fd7fe500cc45 (the commit that added the Mystic row). Build key 91b739f8f40b
  (/home/smarton/fasth3/data/builds/91b739f8f40b, reused).
- Tree: /home/smarton/fasth3/data/t2016/tree (detached worktree at the tip). Job folder /home/smarton/fasth3/data/t2016/job (copy of
  this folder's kit). Out: /home/smarton/fasth3/data/t2016/out/my.
- Kit: drive2016.py (arms default, off; T2016PROOF line a clip), run2016.sh, chain2016.sh (one chain_job, CHAIN_BOX=blx04),
  blx04-submit.sh (template copy, names only), env2016.yaml, unset.inc, read2016.sh (rows and md5).
- blx04 reason: the routes to yyz2-c21u08, f201 and f202 are down since 13:37 PST 12-16 and the Mystic weights and task
  1990's kit are on blx04. blx04 due: 17:00.
- 14:36 PST: no-device check of the driver against the staged tip passed (check2016.py, through fasth3-cpu): the table at
  the tip has the Mystic row [8, 8, 3, lcm] under key f0e1d2f0ad0c...; the header digest of
  /home/sulphur/models/v1/v1tm025.safetensors is that key; the pipeline module's `refine_sound` and `refine_sound_listed`
  can be wrapped (the originals are called); the proof logic names `refine` and `first_pass` right on a stand-in with the
  tip's nesting. The device job still has to show the served request reaches that lookup with these arguments.
- 14:36 PST: `ttp occupancy blx04 --step test` exits 75 (a live realtime stream of sulphur holds blx04). The chain is
  launched with `ttp detach` (step test), which waits for the box itself; the submit script's users-first check stays.
- Next step: `ttp detach t2016-chain --idle-ok "waits on the blx04 broker" -- bash /home/smarton/fasth3/data/t2016/job/chain2016.sh`
  (one job M1, TIMEOUT 560, plan my:momo.default.42,momo.off.42). When /home/smarton/fasth3/data/t2016/chain.done is
  there: `bash tt-project/t2016/read2016.sh words`, judge against the pass rule, write the ROWS note below, hand off.
- 14:38 PST: launched `ttp detach t2016-chain` (pid 1940228) = bash /home/smarton/fasth3/data/t2016/job/chain2016.sh. Log
  tt-project/state/runs/8111/t2016-chain.log, rc file t2016-chain.rc beside it. It waits at the occupancy gate (a live
  realtime stream of sulphur holds blx04; f201's table unread counts as live) and starts by itself when the gate opens;
  then one broker job M1 (TIMEOUT 560). The chain's own steps: /home/smarton/fasth3/data/t2016/chain-steps.log, chain.log;
  job id in /home/smarton/fasth3/data/t2016/M1.state; done marker /home/smarton/fasth3/data/t2016/chain.done.
- Wait probe: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/8111/t2016-chain.rc`.
- Next wake: (1) job id and exit from chain-steps.log; a failed job: its last 20 log lines and first error line before
  any cause. (2) `bash tt-project/t2016/read2016.sh words` (proof lines, cross-arm checks, video md5, sound rows; words on
  yyz2-c31u02 if its route is back, else carried over from read t1990-rh only where the audio npy is byte-identical to
  job H's -mb- / -md- files). (3) Judge against the pass rule above, write the ROWS note here, check the box hours row
  (`bin/fasth3-box-hours`), `tp-commit --check`, result.json with cells default and off, conclusion, message, no_push.

## ROWS (read 15:40 PST 12-16; broker job 217 on blx04, exit 0, ran 125.5 s from 15:30:39 PST)

Tip c24324150f4f044c71ec81d5e1b0fd7fe500cc45, build 91b739f8f40b. Out: /home/smarton/fasth3/data/t2016/out/my.
Proof lines (pass rule above, all three hold; the Mystic row IS hit on the tip: yes):
1. default: decoded rows 10e2f0f0911c7f40 = the refine pass's own rows; != first pass rows 593cc9dd0956504b. refine_sound_listed called once
   with (weights f0e1d2f0ad0c..., [8,8,3]) sampler lcm -> True.
2. off (key=off): decoded 593cc9dd0956504b = first pass rows; != refine rows. refine_sound_listed not called.
3. Video stream md5 identical: 4486966f5b20e4363532639a94b71586 both arms (frames sha16 9537c34934b33d07). Same noise in both arms.
Rows (whole band side/mid | LUFS | peak dBFS | clipped | over 0.9):
 default (refine sound): -18.27 dB | -18.65 | -3.69 | 0 | 0
 off (first pass sound): -17.40 dB | -16.94 | -0.90 | 0 | 1 (196 samples over 0.7)
Voice band side/mid (300-1000 / 1000-2000 / 2000-4000 Hz): default -25.18 / -15.37 / -12.50; off -23.18 / -16.13 / -12.26.
Words: Whisper host yyz2-c31u02 route down; both audio npy are byte-identical to task 1990's job H (broker job 190): default = my-mb, off = my-md
(sha256 48e05d8c... and 31aeb4c3...), whose words were read there (t1990-rh): word_err 0.957 both arms (the same Momo clip text; not a quality verdict).
Seconds a clip (not a speed row): default 41.4 s (first clip, includes warm-up), off 15.4 s.
Wavs: audio-momo-default-s42.wav, audio-momo-off-s42.wav; clips clip-momo-default-s42.mp4, clip-momo-off-s42.mp4 (all in the out folder).
Box hours booked: blx04 126 s. Serving answer (note 694fc4d4362d4909): serves Mystic in one pass, so this row changes no served clip; f202's tree move from 19:00 PST takes c24324150f4f.
