# t1938 notes (worker run 7700, started 14:15 PST 2026-12-15)

Task: shorten FastH3's coordinator fixed prompt from ttproject's draft
(`/home/smarton/tt-project-dev/skills/tt-project/state/fasth3-condense/`, read only, nothing executed).
Reply route: `ttp note --reply a230c7f94061c4ac '<text>'`. Hand-off: `state/runs/7700/result.json`, `no_push`.
cells: draft-check, charter-actions, section-ends, notes-trim, sizes, reply

## Done
- First step passed: owner's-agent words of ttproject msg 7183 are on ttproject's record (ledger o2878).
  `ttp said` cannot see relayer messages (upstream follow-up for the hand-off).
- section-ends: all 11 ends of the dated sections (CHARTER.md lines 362-478, 23 sections) are over; `section-ends.md`.
- agent orders since 5737 without a charter cite: `agent-orders.md` (22 rows + 2 user-labelled).
- Checked: our prompt-note block (`prompts/coordinator.md` lines 304-813, 47,396 B with markers) equals the draft's
  `src/notes.orig.md` (47,321 B) and run 7699's system.md lines 646-1153. system.md before: 299,452 B.
- Charter apply path (subagent read): no "same meaning" path; removing or rewriting a cited item needs the owner's
  word of that turn, a queued approval, or `over` (>= 20 chars). `replaces` + `over` retires a whole section.
  ttproject's msg 7183 is not citable as `source.msg` in FastH3's chat. `excepts` only with new text.

## Open (in order)
1. notes-trim: shorten the 28 sections in prompts/coordinator.md (compare with draft notes.md; keep ours where the
   draft drops a rule), commit in harness repo by file name, `ttp checks --purpose harness`.
2. draft-check: draft restrictions.md (B1-B20, E1-E48) against src/restrictions.orig.md via map.restrictions.json.
3. charter-actions.json (retire the 22 ended sections first: `replaces` full heading + `over`), risk list,
   paperwork (Prodia Resources line msg 6293/6290; `bin/fasth3-limit-cites`; exception texts for agent-orders.md).
4. sizes, reply note, tp-commit of this folder, result.json.

## Slips to report
- A subagent wrote 3 temp copies of task records under /tmp and removed them.

## State 14:42 PST (after compaction 4)
- draft-check: DONE, `draft-check.md` (39 whole, 86 all sentences, 78/78 ban sets equal; findings 1-8; old wording kept for B3/B4/B5 and the head line).
- section-ends: DONE, `section-ends.md` (all 11 ends over; 23 dated sections retire).
- agent-orders: list done (`agent-orders.md`); exception texts still to write into charter-actions.json.
- NEXT: (3) notes-trim in `harness/prompts/coordinator.md` lines 304-813 (subagent edit + my token check), commit in harness repo; then charter-actions.json + risk-list.md; `bin/fasth3-limit-cites`; sizes; reply `ttp note --reply a230c7f94061c4ac`; result.json with cells.

## State 14:58 PST (after the 5th compaction)

Done cells: draft-check (`draft-check.md`), section-ends (`section-ends.md`), notes-trim.
- notes-trim: harness commit 5b91bfee. `prompts/coordinator.md` 115,165 -> 107,041 B (-8,124 B); the 28
  note sections 47,293 -> about 39,170 B. Role text (lines 1-303) and the 4 local markers unchanged.
  Checked by my script (`scratch/notescheck.py`) and by an independent audit: 28 of 28 sections no finding.
- `ttp checks --purpose harness` (detached, checks1938): not run, rc 1: no spill host (Quad window on
  yyz2-c31u02), blx04 load 72-79 over its ceiling 56, then the head moved (memory commits on main).
  Start it again once: `ttp detach checks1938b --step none -- ttp checks --purpose harness`.
- `bin/fasth3-limit-cites`: 3 warn lines without a cite (`scratch/limit-cites.out`).

Open cells, in order:
1. charter-actions: write `charter-actions.json` by script (22 `replaces` + `over` retirements, newest
   first: 7083.10, 7074.12, 7074.11, 7072.5, 7072.4, 7072.3, 7064.2, 7054.8..7054.5, 7032.4..7032.2,
   7026.9..7026.7, 7013.5, 7013.4, 6938.7..6938.5, 6692.2; then paperwork: Prodia Resources line, the 3
   limit-cites lines, exception texts for open owner's-agent orders) and `risk-list.md`.
2. sizes: printed bytes the 23 retirements remove (from the draft folder's `src/restrictions.orig.md`);
   system.md before 299,452 B; after the note trim expected about 291,328 B.
3. reply: `ttp note --reply a230c7f94061c4ac "<few lines> [Authored by AI]"`; record the note id.
4. tp-commit the task files by path, `tp-commit --check`, result.json with
   `cells: draft-check, charter-actions, section-ends, notes-trim, sizes, reply`.
No more subagents (pace).

## State 15:04 PST (after the 6th compaction)

Done and committed: draft-check.md, section-ends.md, agent-orders.md, notes trim (harness commit 5b91bfee).
Open, in order: (1) `scratch/mkactions.py` writes `charter-actions.json` (batch A: 23 retirements by
`replaces` + `over`, newest first; batch B: Prodia Resources line, cites for charter lines 22 and 38;
batch C: scoped exceptions for the open orders 5889, 6302 with 6339, 6345; not-actions lists);
(2) `risk-list.md`; (3) sizes: system.md 299,452 B before, about 291,328 B after the notes trim, plus the
printed bytes the 23 retirements remove; (4) `ttp note --reply a230c7f94061c4ac`; (5) commit with
tp-commit, `tp-commit --check`, result.json.
Checks: `ttp checks --purpose harness` did not run twice (no spill host until 15:45 PST, blx04 load 73 over
56, and memory commits moved the harness head each time). Report as not run unless a third try passes.
A script must not hold the served tree's path as a literal (the guard reads it as a write there): read
charter lines 22 and 38 from CHARTER.md instead.

## State 15:05 PST

Correction: the charter has 23 dated sections of 12-12 and 12-13, not 22 (an earlier count of mine was one
short; `scratch/mkactions.py` checks its list against the charter's headings).
Done: `charter-actions.json` (23 retirements, 3 paperwork actions, 8 scoped exceptions for the open orders
5889, 6302 with 6339, 6345; lists of what is not an action), `risk-list.md`.
Sizes: system.md 299,452 B (runs 7699, 7703, 7704, 7706) to 291,328 B (runs 7707, 7709) after the notes
trim (-8,124 B). The 23 retirements remove 38,856 B of the printed block (176,834 to 137,978 B;
`scratch/sizes.py`), so system.md would be about 252,472 B.
Checks: `ttp checks --purpose harness` could not run (two tries; no spill host, load over the ceiling, head
moved by memory commits). Its one test file, runtime/tests/test_quietgate.py, run by hand: 5 passed.
Left: the reply to ttproject (`ttp note --reply a230c7f94061c4ac`), `tp-commit --check`, result.json.

Reply sent 15:06 PST: note c6065b0a761285af (text in `reply.txt`). Left: `tp-commit --check`, result.json.

## State 15:14 PST: hand-off written
- result.json of run 7700 written by `scratch/mkresult.py <path>` (status done, 6 cells, no_push).
- Clock times corrected: the reply went out 15:06 PST, charter-actions.json was made 15:04 PST.
- risk-list.md point 9 now carries the read of the scope test (`_scoped_exception`); all 8 `excepts`
  clauses are in the charter word for word, each text one line; the 23 headings are in the charter.
- Nothing left for this task. The coordinator sends the actions; the three follow-ups are in result.json.
