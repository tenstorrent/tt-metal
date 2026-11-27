# t767 notes (batch b767: #767 sparse ring SDPA kernel efficiency, #768 token grouping for Sol)

Times are PST. Worktree `tt-project/worktrees/t767`, branch `ttp/t767-sparse-ring-sdpa-kernel-efficiency-user-`,
base origin/main ce7d111b5cdd. No code commits yet.

## Set-up (done, 2026-11-26 20:42 PST)
- Host build of the base: `tt-project/t767/build767.sh` (log `state/runs/2941/build767.log`), `COMMIT.build` = ce7d111b5cdd.
  Kernel-only edits need no rebuild; a program-factory edit needs a commit and a rebuild (never while my jobs are queued).
- Kernel snapshots: `snap767.sh <name>` copies the sdpa kernels into `/home/smarton/fasth3/data/t767/snap/<name>`
  (a symlink farm used as TT_METAL_RUNTIME_ROOT, own JIT cache `jit_<name>`). `base` = unmodified main.
- Jobs: `chain767.sh <plan>` submits `run767.sh` jobs through `blx04-submit.sh` (box health, occupancy, device-lint,
  `ttp lock blx04-device`, `--preemptable`, 600 s). State `<plan>.state`, log `<plan>.log`, end marker `<plan>.done`.
- Driver `test_t767_profile.py` (never pushed): results in `/home/smarton/fasth3/data/t767/out_<snap>_<tag>/results.jsonl`.

## Step 2 profile (running)
- `profile1.plan`: 10 s shape (9184 rows), snapshot base, 21 cases. Chain `chain767` (run 2941), first job 682.
- Read: `gather` = K/V ring traffic floor; `dense` = LoFi dense call; `sparse:rand<d>` vs `kept:rand<d>` = pooled term;
  `kept:diag` = one kept block per Q block (traffic + fixed costs, almost no math); `kept:steps16|4` = every piece used
  by 1/16 or 1/4 of the Q blocks (per-step fixed cost); `rand0` = band + block 0 only; `clus`/`uneven` = structure.
- Still to run: the 6 s shape (rows from #764's 158-frame log), sulphur's 10 s bucket (9600 rows, logical_n 73419: #764's
  run log says the served 10 s path is bucketed to 9600 rows/device, not 9184), real Sol masks (`sol:<npz>`, #764 dumps
  under `/home/smarton/fasth3/data/t764/masks/f<frames>/`).
- Stop rule: unused-piece traffic plus fixed costs under 15% of the op -> hand back with the profile.

## Reasoning so far (not measured)
- With ~18.5 resident Q blocks per core at 10 s, a random mask at d 0.1-0.3 leaves no unused K/V piece on any core, so
  skipping unused pieces only helps real Sol masks with structure (or #768's grouping). On random masks the levers are
  per-step fixed cost, math per kept block and lockstep.

## #768 (not started)
- CPU go/no-go needs post-RoPE Q/K dumps: #764's chain764b writes `qk_sol_tau1.0_step<S>_layer<L>.pt` under
  `/home/smarton/fasth3/data/t764/masks/f<frames>/` (none yet at 20:45 PST). Torch mirror of the Sol rule:
  `worktrees/t764/models/tt_dit/tests/models/minimax_h3/test_sol_prepass_minimax_h3.py::torch_reference`.

## Next step
1. When `tt-project/t767/profile1.done` exists: read `out_base_r9184/results.jsonl`, compute the split, apply the stop rule.
2. Add plans for 6 s, 9600:73419 and Sol masks; then implement in order of measured cost (new snapshot per kernel edit).
