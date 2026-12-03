# Task 1267 notes (the one state file; after a compact read only this)

Run 4607 started 12:46 PST 2026-12-03. Output: /home/smarton/fasth3/private/lx-fl-cpu/ ; data: /home/smarton/fasth3/data/t1267.

## State
- [x] rule: RULE.txt written 12:58 PST before any clip; sha256 in RULE.sha256 (copy in this folder, in git).
- [ ] hf-cadence: 1194's HyperFlow 1344x768 CPU/twin pair appended to 1213's TABLE.txt as a dated block.
- [ ] cpu448 / cpu1344: detached CPU chain (ref1267.py), 448x256 x 124 frames, then 1344x768 x 39 frames.
- [ ] twin448 / twin1344: one blx04 broker job (600 s, preemptable), drive_t1267.py, noise from the CPU runs.
- [ ] read / table: post1267.py, TABLE.txt, CONCLUSION.txt, pairs/.

## Facts
- Pictures: /home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/{first,last}.jpg, both 1920x1088; prompt.txt beside.
- Authors' code: first picture stretched (LANCZOS), last picture cover-cropped (before_encoder.py 139-158).
- 1194's inputs and paths: tt-project/t1194/refrun1194.sh (venv /home/smarton/fasth3/data/t1124/venv-ref,
  hyperflow src under data/t1124, adapter /home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors).
- ground.py: frame 0 PSNR against the start picture on 1194's pairs: LX 36.35 (CPU) / 36.05 (twin), HF 34.80 / 34.25.
- Python for reads: python_env/bin/python -I through tt-project/harness/bin/fasth3-cpu.

## 13:08 PST: CPU chain started (cells cpu448, cpu1344)
- hf-cadence cell done (commit 381f66f73d4a): H1 rows in the cadence table, R 0.25 CPU / 0.28 twin, both uneven, weakest phases 7,5.
- Inputs copied read-only to /home/smarton/fasth3/data/t1267/inputs (first.jpg, last.jpg 1920x1088, ex4-prompt.txt = the plain
  scene prompt of the earlier references, sha256 f5588a0c87f7..., not the ex4 folder's ref2va-form prompt.txt). Say so in TABLE.
- ref1267.py = ref1194.py + --last-image + --noise-only (stops before forward 1; a later full run must draw equal noise).
- refrun1267.sh <name> <w> <h> <frames> [lift]; chain1267.sh: noise1344 -> cpu448 -> read A (post1267.sh A, if present and
  executable) -> cpu1344 (8 h cap) -> read all (post1267.sh all). Detached as chain1267 from run 4607:
  log tt-project/state/runs/4607/chain1267.log, rc .../chain1267.rc; data /home/smarton/fasth3/data/t1267/{cpu448,cpu1344}.
  retry_when: tt-project/harness/bin/ttp detach --check tt-project/state/runs/4607/chain1267.rc
- Expected: cpu448 about 1.8 h, cpu1344 about 5 h; chain end about 20:15 PST.
- Next: device twin of both sizes (one blx04 job, 600 s, preemptable) once cpu448/noise-audio.pt and cpu1344/noise-audio.pt
  exist and the broker has no queued job of tasks 1253 and 1260; then post1267.py (the read by RULE.txt).
