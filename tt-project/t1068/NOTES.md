# Task 1068: size-matched fur check (CPU only, no render)

Status: done, 19:26 PST 2026-11-30. Deliverable: /home/smarton/fasth3/private/fine-noise/size-matched/
(RESULT.txt, RULE.txt, TABLE.txt, matched.png, LEVELS.txt, windows.json, rows.jsonl, bn.jsonl, verdict.json).

Verdict by RULE.txt: the gap stays at equal size (R_F 1.50, R_A 1.51 at equal strand pitch; G_F 1.29, G_A 1.46).
Side readings: about half of the gap is brightness; Chili's hedgehog is 1.41 times as wide, strands in proportion.

Scripts (run each as `tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1068/<script>`):
- clips1068.py: the clips (ours: blx04 job 703's 4 hedgehog clips; Chili's: read only), their modes and attention.
- stills1068.py, crops1068.py: stills and full-size crops for marking and checking the fur windows.
- pitch1068.py: `gate` (calibration on task 1064's zoom and soft arms) and `scan WINDOWS.json OUT.jsonl`.
- bn1068.py: F / A of each window from /home/smarton/chat-run/bandnoise.py itself, on frames 0-80.
- match1068.py: `table` (TABLE.txt, verdict.json), `brief` (one row a clip), `sheet` (matched.png).
- levels1068.py: range tag and luma levels of each clip (LEVELS.txt).
Scratch: /home/smarton/fasth3/data/t1068/ (stills, crops; ledger entry 6781, deliverable folder 6780).
