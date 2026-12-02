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

## Next steps (in order)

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
