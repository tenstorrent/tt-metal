# t1414 state (old Eros export: a stand-in for the card's post step)

Updated 2026-12-06 17:55 PST. CPU only, no device job, no code change in the tree, nothing pushed.

- rule-first: done. `/home/smarton/fasth3/private/blur-olderos/poststep/RULE-POSTSTEP.txt`,
  sha256 37b892a51ba44967ccd2f8c9e944bb906a2887edc56d6cd7c1724139c794e372 (written 17:31 PST, before any arm).
- arms: done. 12 arms + control on 5 sources (seeds 42/43/44 raw mp4, seed 44 lossless frames, the card's CPU clip),
  TT Console through the control. Clips in `/home/smarton/fasth3/data/t1414/<set>/<arm>.mp4` (change ledger #7651).
- rows: done. `.../poststep/TABLE-POSTSTEP.txt` (from `rows-<set>.jsonl` by `table1414.py`).
- crops: done. `.../poststep/sheets/` (look-*, sign-*, crops-s4X-f8|f24.jpg), the look in `.../poststep/look.json`.
- pairs: done. `.../poststep/pairs/pair-K-A2-s44.mp4`, `pair-K-HC-s44.mp4`, `pair-H-HC-s44.mp4` (1280x732, 243 frames).
- sulphur-note: not sent. No arm passes the rule, and the spec says no note then.
- hand-off: result.json of run 5108.

Verdict: no arm passes. Details in NOTES.md.
