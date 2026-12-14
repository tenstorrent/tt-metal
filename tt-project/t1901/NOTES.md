# Task 1901: Flash Fast, job kinds alternated in one process (order 5947, obligation o937)

no_push. One timing job (two at most) on yyz2-d30u08 through tt-buddy's broker with the kit (send.sh run, BROKER_BOX_QUIET=1).

## Files
- `drive1901.py`: task 1893's driver + watches per clip (new programs by stage mark and by forward, weight loads
  `cache.load_model`, frees `Module.deallocate_weights`, trace releases, live traces, loaded modules, device memory),
  a digest of the frames (`sha`) and of the sound (`sound_sha`) per clip, and at job start the sha256 of the build's
  loaded libraries, the driver files, the inputs and the weights manifest (`weights.json`, made by `box/stage1901.py`).
- `box/r1901.sh <job> <plan> fl`: the box script (tree c1386094baad over build a29b7b89691c, switches as served).
- `box/stage1901.py <job folder>`: CPU-only staging on the box (changed picture copies in `in/{D,E,F,G}`, `weights.json`).
- `plan-a1.json`: 12 clips, seeds 51-62, a new prompt and new pictures on each: fl (first of the process, no gate),
  text, fl, text, fl, text, text, fl, fl, then with syncs at the stage marks: text, fl, fl.
- Box folder: /mnt/raid/smarton/fasth3-d30u08/t1901 (ledger entry needed when made).

## What is known from code (origin/ltx-rt c1386094baad, read only)
- pipeline_minimax_h3.py 5185-5189: `if self.trace_denoise and not warm: self._release_traces_for_recapture()`; `warm`
  needs `cond_bound` (the condition-video buffer bound): suspect for a cost that returns at a change of kind.
- residency.py 80-94: `Residency.load` evicts the modules in `entry.evicts` (Offload.evict -> deallocate_weights) and
  calls `release_traces` on evict. Transformer registered with evicts = ref encoders that are not kept (2515-2530).

## State
- 08:55 PST 12-14: driver, box script, plan, staging script written and compile; nothing staged, no job sent (0 of 2).
- Next: tp-commit; stage on the box (+ ledger entry); device-lint; `ttp detach --step none t1901-a1 --idle-ok "waits on
  the yyz2-d30u08 broker" -- env BROKER_BOX_QUIET=1 harness/templates/broker-box/send.sh run yyz2-d30u08 1901 a1 570
  "Flash Fast, job kinds alternated" -- bash /mnt/raid/smarton/fasth3-d30u08/t1901/r1901.sh a1 plan-a1.json fl`;
  `ttp obligation progress o937`; then task 1893's table corrections (note 15de16499ccfef3b); rows -> ROWS note,
  `ttp note --reply e507442db34a726d`, `ttp note --to sulphur`, section in private/best-timings/FRESH-INPUT.md,
  box-hours row, `ttp obligation receipt o937`, result.json.
