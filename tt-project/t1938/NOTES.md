# t1938 notes (worker run 7700, started 14:15 PST 2026-12-15)

Task: shorten FastH3's coordinator fixed prompt from ttproject's draft
(`/home/smarton/tt-project-dev/skills/tt-project/state/fasth3-condense/`, read only, nothing executed).
Reply route: `ttp note --reply a230c7f94061c4ac '<text>'`. Hand-off: `state/runs/7700/result.json`, `no_push`.
cells: draft-check, charter-actions, section-ends, notes-trim, sizes, reply

## Done
- First step passed: owner's-agent words of ttproject msg 7183 are on ttproject's record (ledger o2878).
  `ttp said` cannot see relayer messages (upstream follow-up for the hand-off).
- section-ends: all 11 ends of the dated sections (CHARTER.md lines 362-478, 22 sections) are over; `section-ends.md`.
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
- section-ends: DONE, `section-ends.md` (all 11 ends over; 22 dated sections retire).
- agent-orders: list done (`agent-orders.md`); exception texts still to write into charter-actions.json.
- NEXT: (3) notes-trim in `harness/prompts/coordinator.md` lines 304-813 (subagent edit + my token check), commit in harness repo; then charter-actions.json + risk-list.md; `bin/fasth3-limit-cites`; sizes; reply `ttp note --reply a230c7f94061c4ac`; result.json with cells.
