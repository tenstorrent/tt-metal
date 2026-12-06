# Task 1391: ErosMax sign-text pulse on the text-only 8+3 clips (CPU read, no render)

Run 5000, 2026-12-05 20:39-21:00 PST. Done in one run; nothing is left running.

- Rule (written before any number, never rewritten): `/home/smarton/fasth3/private/erosmax-pulse-filter/RULE-TEXTONLY-PULSE.txt`,
  sha256 `f355dbb1d17c547d179322d3f36bf456fa543bedf161a85edf689b908fb5a815`.
- Table and the one sentence: `/home/smarton/fasth3/private/erosmax-pulse-filter/TABLE-TEXTONLY.txt`.
- Rows: `rows-textonly.jsonl`, first.py lines: `first-textonly.txt`, crop strip: `crops-textonly-s44.png` (same folder).
- Scripts: `pulse1391.py` (`rows`, `table`, `crops`; imports t1360/seeds1360.py and t1342/pulse1342.py) and
  `first1391.sh` (lossless y4m wrap in `/home/smarton/fasth3/data/t1391/tmp`, then `/home/smarton/chat-run/first.py`).
  Both run as `tt-project/harness/bin/fasth3-cpu python_env/bin/python -I ...` (the system python3 has no numpy).

Result: the pulse is still there with the text-only prompt, at the same size. Text-only R 1.60 / 1.62 / 1.59 on the
sign text and 1.95 / 1.98 / 1.97 on the leaves (seeds 42 / 43 / 44), P 0.395 and 0.449 grey levels on the mean. The
tree-request clips of seeds 42 and 43 are not still (drift), so the rule gives no three-seed word against the tree
request; the one still pair (seed 44) is unchanged. Text-only removes the drift flicker, not the pulse.
