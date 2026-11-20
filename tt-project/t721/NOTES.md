# t721: LoFi A/B for the FF up and to_qkv matmuls (10Eros H3), order o80 (user #796)

## State 2026-11-20 11:05 PST (run 2796)
- Code: branch `ttp/t721-10eros-h3-lofi-a-b-for-the-ff-up-and-to-`, one commit ec46c9f81ea on origin/ltx-rt e6de7f07de2:
  `MINIMAX_H3_FF_UP_MM_FIDELITY` and `MINIMAX_H3_QKV_MM_FIDELITY`, default HiFi2. It is batch b720's 93954fddefc
  cherry-picked off #720's default change, plus the `default` argument of `math_fidelity_from_env` (the same hunk as
  #720's c792a2c68de, so a rebase onto #720's landing merges cleanly). Not pushed, no default changed.
- CPU tests, 3 pass on ec46c9f81ea: models/tt_dit/tests/unit/test_minimax_h3_mm_fidelity.py
  `::test_ff_up_and_qkv_flags` (2 cases) and `::test_feedforward_routes_ff1_config`, with #702's build:
  `T=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t702; env PYTHONPATH=$PWD:$T/ttnn:$T/tools LD_LIBRARY_PATH=$T/build_Release/lib TT_METAL_HOME=$T TTP_NO_DEVICE=1 /home/smarton/fasth3/tt-metal/python_env/bin/python -m pytest --rootdir=. --confcutdir=. -q -p no:cacheprovider <ids>`
- When #720 lands on ltx-rt: rebase, and take the test file as on 93954fddefc (its helpers plus #720's two tests).

## Device stage (running)
- Chain: `tt-project/t721/chain721.sh`, detached as `chain721` (state/runs/2796/chain721.log, .rc). It is
  tt-project/t720/chain720.sh without the `default` arm (that e2e is #725's). Arms through blx06's broker, one job
  each (-t 600, preemptable): ring, ffup, qkv on seeds 0-2; then post720.sh (cmp720.py); a family that saves at
  least 0.15 s per clip also runs seeds 3-4 (`<arm>34`), and the compare runs again.
- The jobs run the overlay staged on blx06 at 93954fddefc (ledger #5643, mine since the coordinator's 11:00 PST
  note): the same flag code as ec46c9f81ea, with `MINIMAX_H3_SDPA_MM_FIDELITY=lofi` set explicitly in every arm.
- Results: blx06 and blx04 /home/smarton/fasth3/data/t720/out_<arm>, compare in data/t720/cmp (table.txt, cmp.json,
  standing.txt, stills/, videos/); job lines in tt-project/t721/chain721.results.
- blx06 dropped a chip at 10:51 PST with no FastH3 job running (job 912 was killed while queued); its broker power
  cycled it at 10:54 and it showed 32 chips and passed fabric-check at 10:59 PST, before my first job.

## Next step
1. When chain721.rc exists: read chain721.results and data/t720/cmp/table.txt.
2. Stop rule: a family under 0.15 s per clip is shelved. PSNR: #702's LoFi ring arm is already 14-24 dB from
   all-HiFi2 and passed #707's judging, so a PSNR in the bf8 range alone does not tell a bad family; report it and
   judge a family that stands on speed with #707's tools (tt-project/t707: vb707.sh, vbsum707.py, audio707.py,
   motion707.py, blurcal707.py; venv /home/smarton/fasth3/data/t707/vbench_env on blx04, CPU only, niced).
3. When the device jobs end: undo ledger #5643 with its recorded undo and close it.
4. Rebase onto origin/ltx-rt, `ttp checks`, hand off with the verdict per family. No `ttp push`, no default change.
