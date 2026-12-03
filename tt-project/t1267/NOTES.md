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
