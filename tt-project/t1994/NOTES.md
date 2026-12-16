# Task 1994: ErosMax web default first + last 10 s, 8 small + 2 full against 8 + 3 (LCM, device step on in both arms)

## Rule (written 11:27 PST 12-16 before any clip of this task exists; never rewritten, message id 1701)
Copied verbatim from tt-project/t1971/NOTES.md lines 342-359 (task 1971's lines and bars for its 6 + 2 and 4 + 2 rows), with the arm and reference renamed for this task:
arm = 8 small + 2 full LCM (w82), reference = 8 small + 3 full LCM (w83), same job, same noise and pictures, device LCM step ON in both.
8 + 2 passes when on seeds 42-44 no line misses on more than one seed, no miss is at 1.5 times its bar or more, the background stays inside its limits, and the look passes on each seed.
Reader task (task 1971's): pairs1971.py, stage-pic1971.sh (pic1971.py measure + sheet), stage-flk1971.sh, crop1971.py, judge1971.py --forwards, secs1971.py; VBench by fasth3-score --device.

```
## Web default forwards: pass/miss lines (written 09:18 PST 12-16, before job j8 ran; no forwards clip exists yet; not to be rewritten)
Arm = 6 small + 2 full LCM (w62a) or 4 small + 2 full LCM (w42a), switch off. Reference = fl10 off, the 8 + 3 arm of
job 067 (out/j1), same seeds 42-44, noise and pictures. Rows only either way; nothing lands and no recipe leaves.
- VBench (device backend): arm's mean of each dimension not below 8 + 3's mean by more than 8 + 3's seed SD; a line
  within 0.002 of its bar is rescored on CPU.
- Background swim: ratio arm / 8 + 3 per seed inside 1 +- twice 8 + 3's seed spread (SD / mean), never over 1.25.
- Still-pixel flicker on a common mask: arm's value per seed not above 8 + 3's by more than 8 + 3's seed SD.
- Detail and hair band at frames 0 / 8 / 24 / 120 against the start picture: arm not below 8 + 3 by more than 8 + 3's
  seed spread.
- Luma at frames 0 / 8 / 24 / 120 against the start picture (raw clips): arm's offset not larger than 8 + 3's by more
  than 8 + 3's seed SD.
- Last frame against the last picture: arm's PSNR not below 8 + 3's by more than 0.5 dB a seed (8 + 3's own seed
  spread, 0.06 dB, is below what is visible).
- Head shift in frames 1-8: arm's largest luma shift against frame 0 not above 8 + 3's by more than 1.0 grey level.
- Sound: loudness within 1 LU of 8 + 3's per seed, no new clipping.
- Look: worst frame of each pair and 2x crops: no seam, tile edge, banding, smear or artifact that 8 + 3 lacks;
  visibly softer texture at 2x is a miss.
- PSNR / PCC against 8 + 3: first pass only (fewer forwards change the picture; a miss here is a row, not a drop).
```

## State
- 11:30 PST 12-16: kit copied from t1971 (names only; l82 recipe; job j1 = w83a, w82a (exported), w82r, w83r (seconds only), device LCM step ON in all; `python drive1994.py plan j1`: 17 clips, about 364 s, 1 job of 570 s). Tree = task 1971's (read only) tree-02551066d492; data in /home/smarton/fasth3/data/t1994 (ledger #11150); pairs folder /home/smarton/fasth3/private/web-default-forwards/w82a/.
- Chain `t1994-c1` (run 8022): `j1:2:1600` through the blx04 broker; submit waits behind other FastH3 jobs (tasks 1990, 1971, 1991 go first); rc tt-project/state/runs/8022/t1994-c1.rc; steps in data/t1994/chain-steps.log; rows in data/t1994/out/j1/{rows,clips}.jsonl.
- Order 6732 (11:28 PST): nothing lands and nothing goes to sulphur; name the pairs folder and its index in 'ROWS web default 8 + 2'; the owner's agent looks first.
- Next: when the chain ends, readers: pairs1994.py out/j1 w83a w82a <dest>; stage-pic1994.sh / stage-flk1994.sh under `ttp lock --cpu yyz2-c31u02`; crop1994.py; fasth3-score --device --list; judge1994.py w82a --forwards; secs1994.py; look at worst frame per seed; post ROWS + VERDICT per the rule above; fasth3-box-hours add blx04 1994 <s> j1.
