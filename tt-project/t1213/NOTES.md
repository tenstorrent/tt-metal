# Task 1213: is the uneven 8-frame cadence LightX2V's own? (read-only, CPU only, no device job)

Run 4442, 2026-12-03 01:55-02:10 PST. Finished in one run; nothing waits.

- Output folder: `/home/smarton/fasth3/private/lightx2v-cadence-cpu/` (RULE.txt, TABLE.txt, CONCLUSION.txt, the look
  `L1-look.mp4`, `L1-look-slow.mp4`, `L1-look-cpu.png`, `L1-look-twin.png`, `work/` with cad.jsonl and the x264 exports).
- The files here are copies of its text files and scripts (cad.jsonl holds every measured line and series).
- RULE.txt sha256 01769202ce03790988e411affd61cb2ff8e3e7fce1adc9ed15ab99bf002f2039, noted before any clip was opened.
- Rerun: `tt-project/harness/bin/fasth3-cpu bash run_all.sh` in the output folder (python_env's python3 -I -B; it loads
  task 1205's `/home/smarton/fasth3/private/lx-fl-pops/repro/pops.py` by path, read-only), then `table.py`, `extra.py`,
  `look.py L1-look 1344x768 <CPU frames pattern> <twin .yuv>`.
- Result: see CONCLUSION.txt. First line: the authors' code on CPU shows the uneven cadence too (the model's own);
  shown on one thin start-frame pair (39 frames, 1344x768: CPU 0.24, twin 0.19); the user's first+last-frame job has
  no CPU clip.
- No clip of another task was changed; no variant clip was opened; no device job, no scoring process.
