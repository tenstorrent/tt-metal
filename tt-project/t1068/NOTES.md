# Task 1068: size-matched fur check (CPU only)

- Rule: /home/smarton/fasth3/private/fine-noise/size-matched/RULE.txt (written 18:52 PST 11-30 before any measure;
  amendment 1 and the gate result appended about 19:03 PST).
- Run pattern: `PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; timeout 280 tt-project/harness/bin/fasth3-cpu $PY -I tt-project/t1068/<script>`
- Scratch: /home/smarton/fasth3/data/t1068 (ledger #6781); deliverables: /home/smarton/fasth3/private/fine-noise/size-matched (ledger #6780).
- Done: clips1068.py (clip list), stills1068.py (sheets for the AI look), pitch1068.py gate (E1 passes on belly windows, frames 0-80).
- Our windows (belly fur, frames 0-80, AI look): s42 clips (394,494) (394,522); 6f-s43 and 8f-s43 (378,494) (378,526).
- Next: mark belly windows on Chili's 25 clips (stills at frames 0, 40, 80), `pitch1068.py scan windows.json rows.jsonl`,
  then the table, verdict and sheet (match1068.py, to write), result note, result.json.
