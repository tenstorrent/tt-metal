# t1742 notes
- Step 1 (no device) done; its read is in RULE.txt (t1713) addendum 00:25 PST 12-13.
- Changed arm H1: patch handover.patch (MINIMAX_H3_LOWRES_HANDOVER, tree-ba296b215de6h1 on yyz2-c21u08 = hardlink copy of the staged tree + the patch), driver drive_flash1713.py (4th field of T1713_ARM = hand-over sigma index), env t1742ab-h1.env. CPU test test_handover.py: OK (window sigmas 0.825217, 0.471725, 0.147401, 0.049626 -> 0).
- Chain: chain1742.sh (ttp detach --idle-ok ... -- bash tt-project/t1742/chain1742.sh); data /home/smarton/fasth3/data/t1742.
- Next: collect rows (rows1713k.* adapted), measures, VBench via fasth3-score, pairs to /home/smarton/fasth3/private/flash-lowres-1212, note 'ROWS flash-lowres hand-over:'.
