# Task 1101: shortened two-pass recipe for stream clips (final state)

Times are PST, 2026-12-01. Nothing here goes to ltx-rt (`no_push`): a measure and a look only. The task is finished: no step is
left, nothing of it is running (every detached job of run 3989 ended; `chain1101c` and `cpu1101c` rc 0).

## Where things are

- Rule, written 08:49 PST before any clip was opened, never changed: `/home/smarton/fasth3/private/fine-noise/two-pass-short/RULE.txt`
  (sha256 2f8b2382...e62d). Beside it: `TABLE.txt` (10:30 PST, rewritten by `m1101.py table`), `SIGMAS.txt`, `index.html`, `clips/`
  (28), `pairs/` (70) and `for-the-page/<scene>/` with `README.txt` (22 playable clips, 6 stills; rewritten by `m1101.py page`).
- Data: `/home/smarton/fasth3/data/t1101/` (7.7 G: `out/ad0eadcc6592-v1tm025/` latents and clips, `exports/` crf 17 clips and
  sound, `measures/` with `measures.jsonl`, `stills/`, `bg/`; `jit/` the kernel cache; the lossless `*.qp0.mp4` are removed).
  blx04 change ledger entries 6836 (data, ends 12-15) and 6837 (result folder, ends 12-31).
- Drivers (tracked): `chain1101.sh` (device jobs through `blx04-submit.sh` and `chain_job`), `run1101.sh`, `drive_t1101.py`,
  `cpu1101.sh` (host worker under `fasth3-cpu`), `plain1101.py`, `m1101.py` (measures, table, page).
- Sections the table reads: `controls`, `sources`, `modelcard`, `page`, `decisions`, `gap`, `look` (`*.section.txt`) and `look.json`.
- To write the table and page again: from an empty scratch folder,
  `PYTHONDONTWRITEBYTECODE=1 tt-project/harness/bin/fasth3-cpu python_env/bin/python tt-project/t1101/m1101.py page` (seconds;
  it reads `measures/` and copies clips, no render and no measure).

## Jobs (blx04 broker, preemptable, 600 s)

- job 928, group p1: 08:46-08:49 PST, exit 0: the 8 first-pass latents.
- job 932, group b: 08:57-09:02 PST, exit 0: the 14 plain (bicubic) second passes.
- job 940, group l: 10:00-10:04 PST, exit 0: the 14 learned second passes (their upscales made on the host CPU, 347-491 s each).
- The chain died once after job 928 (08:54 PST, a marker read in a pipe under `pipefail`); fixed and relaunched as `chain1101c`
  at 08:55 PST (commit 7c70da8741ab). No job lost or run twice.

## Result (TABLE.txt has every number)

No shortened two-pass arm is servable today.
- Plain upscale (7 arms): all steady the hedgehog, none keeps the fix: the alley stays over one pass all dense (dddd) on the whole
  frame. By AI on stills all 7 show the pale ghost outline on the alley and are harsher than their learned twins. Only
  P4-736-S2-plain fits (8.52 s against 9.3 s); P4-896-S2 9.46 s; P4-640-S2 7.12 s against 7 s.
- Learned upscale (7 arms): all keep the fix and are under dddd on both numbers on both scenes; clean on stills (not softer, no
  ghost outline). The upscaler runs only on the host CPU (6-8 minutes a clip), so the word is at most 'servable but for the
  upscaler's port'. Device stages inside the line: P4-896-S2 9.26 s and P4-736-S2 8.13 s (of 9.3 s), P4-640-S2 6.99 s (of 7 s).
- Best arm a size (by the rule): 1344x768 P4-736-S2-learned: hedgehog 0.014 / 0.009, alley 0.146 / 0.164, 1.17 s left for an
  upscaler on the device. 1024x768 P4-640-S2-learned: hedgehog 0.018 / 0.007, alley 0.110 / 0.147, 0.01 s left: no room.
- As one request (task 1102's measured 0.77 s saving applied to the two calls: an estimate, the rule's sum gives every word):
  P4-736-S2 8.08-8.11 s, P4-896-S2 9.26-9.28 s, P4-640-S2 6.88 s (plain job's calls) to 7.16 s (learned job's calls).
- Limits: one seed a scene; the look is by AI on stills, not on the playing clips; no VBench; the 1024x768 anchor is the
  6-forward clip.

## Orders taken after the spec (all worked into the table and page)

- 08:23 PST: the P4-736 arm; hedgehog against the 8-dense anchor's 0.023 on both numbers per arm; device time as one stream clip.
- 09:06 PST: keep both upscale kinds; the 'under dddd on both' column; the plain twin and the 8 + 3 pair in the page folder; no
  device port of the upscaler here (that is task 1104).
- 09:15 PST: host upscales in the order P4-736, P4-640, P4-896, P8-640; report 2l as the first learned numbers exist.
- 09:31 PST: the 'ghost outline (alley)' column and still pair; a clip where it is seen is not a servable arm.
- 09:52 PST: task 1102's 1024x768 hedgehog 0.022 / 0.005 beside P4-640-S2-plain's 0.025 / 0.005 (1.14x on the whole frame, named
  as a difference, cause not known); the one-request estimate for every arm; both readings of the 8 + 3 plain alley number
  (0.168 / 0.194 from task 1100's driver, 0.192 / 0.218 through task 1102's request).

## Reports

Report 1 (first-pass times) and report 2 (plain numbers, 09:28 PST) are sent. Report 2l (first learned numbers, queued 10:12 PST)
and report 3 (the final table, `report3.txt`, queued 10:31 PST) were queued from run 4000 and are sent when that run ends.
Obligation o379: progress and this task's receipt recorded 10:33 PST (the receipt says the shimmer order itself is not met).

## What a later task would do (not started here)

- The learned upscaler's device port (task 1104) decides whether P4-736-S2-learned becomes servable (it has about 1.2 s).
- A wider seed check of P4-736-S2-learned (and P4-640-S2-learned) before any default changes.
- The request settings a stream worker would send through task 1102's one-request path, timed on that path.
