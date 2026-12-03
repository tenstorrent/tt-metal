# t1166 notes (resume from here)

Question: is ErosMax full's (v1n) softness on a start frame at 50 steps also in ComfyUI's own run of the file (the file
at this recipe), or only in ours? Rule, written 12:04 PST before any clip existed:
`/home/smarton/fasth3/private/erosmax-full-ref/RULE-V1N-REF.txt` (sha256 pinned in `RULE-V1N-REF.sha256`; never rewrite).

## State at the first hand-off (2026-12-02 12:50 PST)

Three clips, same start frame (ex4 hedgehog, `/home/smarton/fasth3/data/t1166/frames/ex4-first-448x256.png`), seed 44,
22 frames at 448x256, the reference's start noise, Euler, 50 steps (49 forwards), shifts 12/3, no guidance:

- R, the ComfyUI CPU reference: running detached as `ref1166` (pid 1506195) since 12:03 PST through `fasth3-cpu`.
  Log `tt-project/state/runs/4247/ref1166.log`, rc file `tt-project/state/runs/4247/ref1166.rc`, end marker `REF1166 ok`,
  outputs `/home/smarton/fasth3/data/t1166/ref/ex4-s44-f22/` (`done.json`, `frames/%04d.png`, `audio.wav`,
  `noise-video.npy`, `x0-N-video.npy`, `latent-video.npy`, `keyframe0-latent.npy`, `sigmas.npy`).
  Forward 8 of 49 at 12:43 PST, about 299 s a forward: expected end about 16:10-16:20 PST.
- T, the device twin (label `v1n.r`, tree defaults, no switch): chain `chain1166-twin`, log `twin.log`, state `twin.state`
  (the broker job id appears there as `twin.N job <id>`), exit code in `twin.done`.
- Y, the yardstick (base H3 full, label `h3.r`, same noise and recipe): chain `chain1166-y`, `y.log`, `y.state`, `y.done`.
- Both chains' submits are refused with exit 75 until the hold `tt-project/state/holds/blx04-brokerfix-1202.hold` ends
  (14:00 PST, coordinator update 12:10 PST). That is expected: they retry every 3 min by themselves. Do not work around it.
- Device outputs: `/home/smarton/fasth3/data/t1166/out/<label>/<label>-ex4r-r-f49-t-s44.{json,yuv,lat.npy,kf.npy,aud.npy}`,
  `setup.jsonl`, `run.log`. Job log: `/var/log/tt-device-broker/*_<id>.log` (has the `load_switches=` and `file=` lines).
- `watch1166` (detached) reports progress every 20 min and `ttp obligation progress o426` every 90 min until all three end.
- Card reading: done, in `SOURCES-card.md`. No 50-step recipe and no non-turbo recipe is named anywhere read, so the
  `card-recipe` cell has nothing to render (report it in `cells_unrunnable` with that reason).
- `post1166.py` (the compare) is written and passed its made-up-data self-test (`--test DIR`).

## State at the second hand-off (2026-12-02 16:10 PST, run 4296)

- R is done (15:55 PST): `REF1166 ok`, rc 0, 49 forwards in 13399 s, decode 216 s; latent-video (1, 24, 7, 16, 28) sha256
  dba5db420af95ed2. Outputs in `/home/smarton/fasth3/data/t1166/ref/ex4-s44-f22/` (22 frames, `done.json`).
- First device round failed, both exit 6, before any forward and with no clip: twin job 277
  (`/var/log/tt-device-broker/2026-12-02_223817_277.log`, 88.6 s) and yardstick job 276 (`..._223812_276.log`, 125.9 s).
  First error line of both: `ValueError: num_frames 22 aligns to 22 (0.92 s); served lengths are 107 to 362 frames (4 to
  15 s)` (`policy.validate_num_frames`, called from `pipeline.__call__` through `policy.validate_request`). The loads were
  fine (v1n 70.0 s, base H3 107.1 s); 32 of 32 chips after. A driver fault: #1125's twins were 107 and 124 frames long.
- Driver fix (`drive_t1166.py`): exactly the reference clip's 22 frames are let past `policy.validate_num_frames` (put
  back in `finally`; the clip record says so in `length_guard`); every other count still gets the tree's check. Also the
  four-off table now expects `sdpa_fidelity` `None` (the op's own HiFi2 when the four are off, same as base H3's first
  block): jobs 276 and 277 logged `four off False` only because the table asked for the string `MathFidelity.HiFi2`.
  Checked on CPU: collect-only run, the `check` plan, the guard refusing 39 and passing 22, and the length helpers at 7
  latent frames (37 audio latents, 1 decode chunk). Device behaviour at this length is unproven until job 293 runs.
- Second round, submitted 16:03 PST: twin = blx04 job 293 (chain key `twin2`: `spec-twin2.txt`, `twin2.log`,
  `twin2.state`, exit code in `twin2.done`), yardstick = job 294 (key `y2`). Queue places 8 and 9 behind job 281 (running)
  and 286-292; each is at most 600 s, so likely done about 17:20-17:50 PST. Detached from run 4296:
  `chain1166-twin2`, `chain1166-y2`, `watch1166b` (rc files in `tt-project/state/runs/4296/`).
- That makes 4 submitted jobs against the spec's "1 to 3": say so in the hand-off (two ended in about 2 min each on the
  driver fault, no forward). Y is rerun because the rule cannot say "soft at this size" without it.
- `post1166.py` now reads the job ids of both rounds (`<key>.state` and `<key>2.state`) and proves the load only from the
  log of the job that made the kept clip (`rec["job"]`). Self-test passed again after the edit.
- If job 293 fails again: quote its last 20 log lines and its first error line. If the device cannot run 22 frames at
  all (trace capture, AdaLN tables or decode at 7 latent frames), report `device-twin` as unrunnable at this length with
  that reason, conclude NOT DECIDED by the rule, show R's own numbers only, and put the longer twin in a follow-up
  (a CPU reference at 107 frames is over the 6 h limit: #1143's sizing).

## State at the third hand-off (2026-12-02 17:05 PST, run 4311): done

- Jobs 293 (twin, v1n.r, 49 forwards, 142.8 s in the job record) and 294 (yardstick, h3.r, 34.8 s) ended 0 with their
  clips; logs `/var/log/tt-device-broker/2026-12-03_000325_293.log` and `2026-12-03_000328_294.log` (the broker reuses
  job ids: older logs ending in `_293.log` are other tasks').
- `post1166.py` fixed twice before the compare counted: `job_of()` reads only the newest log of a job id and strips the
  broker's `[HH:MM:SS] [stdout] ` prefix; its four-off table expects `sdpa_fidelity` `None`
  (`transformer_block_minimax_h3.py:169` at 4e1ea29b1714) and it proves the load only from the kept clip's own job.
- Compare ran; every validity line of T and Y passes. Verdict by the rule: THE REFERENCE IS AS SOFT (line a holds, line c
  does not, crops read for line b: R and T show the same blurred picture, Y is crisper). Written to
  `/home/smarton/fasth3/private/erosmax-full-ref/CONCLUSION.txt`; table in `TABLE.txt`, page `sheet/index.html`.
- The rule's text calls frame 0 the start picture's own decode; frame 0 is already soft in R and T (0.66, 0.65 against
  Y's 1.10), so the model redraws it. Reported, rule not rewritten.
- Removed: `jit`, `dit_cache`, `tmp` under `/home/smarton/fasth3/data/t1166/`. Kept (361 M): `ref/`, `out/`, `frames/`,
  `tree-4e1ea29b1714/`, so the compare can be rerun. Change ledger entry 6991 stays open until 12-16.
- `watch1166b` stopped with `ttp detach --stop`. Nothing of this task runs.

## Next steps (all done in run 4311; kept as the record of the method)

0. Second round: `cat tt-project/t1166/twin2.done tt-project/t1166/y2.done` (0 each); job logs
   `/var/log/tt-device-broker/*_293.log` and `*_294.log`. Where step 1 says `twin.done`, `y.done`, read these.

1. `cat tt-project/state/runs/4247/ref1166.rc` (0) and `grep -c 'REF1166 ok' tt-project/state/runs/4247/ref1166.log` (1);
   `cat tt-project/t1166/twin.done tt-project/t1166/y.done` (0 each); job ids from `twin.state`, `y.state`.
   A failed device job: quote its last 20 log lines and first error line before naming a cause. The chain makes one
   more job by itself after a resumable stop (exit 7). A twin that fails a validity line is fixed and run again.
2. The compare, from a scratch folder (`cd "$(mktemp -d)"`), about a minute:
   `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I /home/smarton/fasth3/tt-metal/tt-project/t1166/post1166.py`
   It writes `clips/`, `diff/`, `crops/`, `TABLE.txt`, `numbers.json`, `sheet/index.html` under
   `/home/smarton/fasth3/private/erosmax-full-ref/` and prints the table, the validity lines and the rule's lines a and c.
3. Read the crops with the Read tool before quoting a number: `crops/W1-f8.png`, `W1-f21.png`, `W2-f8.png`, `W2-f21.png`
   (rule lines b and d), then `frame-f0.png`, `frame-f21.png`.
4. Write the verdict to `/home/smarton/fasth3/private/erosmax-full-ref/CONCLUSION.txt` and run step 2 again (the sheet
   prints that file at its top).
   - AS SOFT: it is the file at this recipe. The card reading is already done (`SOURCES-card.md`): nothing to render.
   - SHARP: name what differs (first look: `keyframe0-latent.npy` row of the table for the start-frame encode, frame 0
     for the decode, the sigma line, the luma lines), one split job at most (`run1166.sh` takes a label and a plan;
     `spec-twin.txt` is the pattern), propose the fix, land nothing.
   - NOT DECIDED: name the line that failed.
5. Hand-off: result.json `done`, `message` with the conclusion line, the table (R beside T), rule file path, clip and sheet
   paths, job ids, the sources with URLs, the settings table, what is not checked, and that an AI read stills and crops
   and nobody watched motion. `cells`: comfy-ref, device-twin; `cells_unrunnable`: card-recipe. `no_push`.
   `ttp obligation receipt o426 "<evidence>"`. Then delete what is no longer needed, by literal path after looking:
   `/home/smarton/fasth3/data/t1166/ref/ex4-s44-f22/x-in-*.npy` and `fwd-*.npy` may stay (small); `dit_cache`, `jit`,
   `tmp` under `/home/smarton/fasth3/data/t1166/` go. Close change ledger entry 6991 only if the folders are removed.
   `tp-commit` every t1166 file changed; `tp-commit --check` must list none.
