# Check of ttproject's Restrictions draft against FastH3's live Restrictions block (task 1938)

Draft: `/home/smarton/tt-project-dev/skills/tt-project/state/fasth3-condense/restrictions.md` (64,882 B).
Old block: its `src/restrictions.orig.md` (176,834 B, 413 lines), byte-equal to the BINDING RESTRICTIONS
block of coordinator runs 7695, 7699, 7703 and 7704. CHARTER.md was last changed 12-13 15:11 PST, before
the draft was made, so the draft was made from the current charter.

## Method (my own scripts, nothing of the draft folder executed)

- `scratch/draftcheck.py <draft dir> <out>`: parses old items (129 top-level items, 78 distinct exception
  texts, each with its quoted bans) and new blocks (B1-B20, E1-E48, R1), maps them through
  `map.restrictions.json`, and checks: (i) every sentence of each old item is in its new block;
  (ii) per exception text, the set of bans it is stored against equals the new "Exception to Bx, By" set;
  (iii) each sentence sits in the matching sub-line or the block's shared lines, not only in a sibling;
  (iv) draft wording that is not in the old block.
- `scratch/draftcheck2.py <draft dir>`: sentences the draft moved to a block's shared lines, against every
  old item of that block; where each old Until and probe line went.
- An exact-case pass over every verbatim quote (102), message id (106) and limit token (600 s, 1200,
  4 workers, 6 workers, box names, 8.0 s, 124 frames, seeds): 0 changed or missing.

Result: 39 items carried whole, 86 with every sentence present, 78 of 78 exception texts with the same set
of bans, all Until and probe lines on the right blocks. No item is looser, narrower or missing. The
differences below are all rewordings; three of them touch bans.

## Findings (item: what differs; kept wording)

1. **B3, B4, B5 (old lines 327 and 330): reworded scope sentence of a ban.** Old: "This is a further limit
   on top of every item above, all of which still hold as written." (B5: "... on top of every item above:
   where the message id 2312 exceptions name 10Eros-Max, Turbo or Mystic work, that part waits ..."). Draft:
   "every item that stood before it in the original block (B1, B2, B6, B7 and E1-E37)" (B5: "B1-B4, B6, B7
   and E1-E37"). The list mirrors the old print order, but "every item above" in the charter means every
   item above it in the charter. **Kept: the old wording.** My actions do not rewrite or move B1-B7.
2. **Head line of the draft is wrong as written.** "An item 'Exception to Bx, By' holds everywhere except
   inside its own scope" says the exception holds everywhere. Old: the ban "holds everywhere except inside
   this scope, where this item wins". **Kept: the old sentence** (the harness prints it; not a charter item).
3. **B8 "Device jobs never run on a box serving users." is new as a ban of its own.** In the charter it is
   a sentence inside exception items (label "(Restrictions)"), and user msg #4386 (E33) is stored as an
   exception to it. Stricter, not looser. No action: the sentence stays where it is.
4. **Old item 327 is split into B3 and B4** ("At most 4 workers run at once, only on landing work." becomes
   B4, "same message #1371, part of B3"), both with the same Until and probe. Mirrors how exceptions are
   stored against that sentence. Same meaning; no action.
5. **B9-B20 are sentences of exception items** (B9/B11 of E16, B10 of E18, B12 of E23, B13 of E24, B14/B15
   of E25, B16/B17 of E35, B18 of E1, B19 of E45, B20 of E46) that later exceptions were stored against.
   Faithful to storage. B19 and B20 go when E45 and E46 retire.
6. **E41 (old lines 350 and 352):** the two sub-items said "It loosens nothing else."; the draft's shared
   line says "It loosens nothing else: the LTX stop still holds." Stricter restatement; E41 retires anyway.
7. **Shared "It loosens nothing else." line in 16 blocks** (E13, E16-E21, E25, E28, E34, E35, E39, E40, E42,
   E43, E45): one or two old items of each block have a longer sentence ("It loosens nothing else: the LTX
   stop ... still hold.") instead of the bare one. The draft keeps the longer sentence in that item's own
   sub-line (check (iii)), so nothing is lost; the bare shared line then repeats it. Same meaning.
8. **R1 (old line 412)** is a line the harness prints, not a charter item. No action.

## What this means for the rewrite

- The draft's content is equal to the old block except findings 1 and 2, where the old wording is kept.
- The draft's **form** cannot be stored: the charter keeps one stored line per (exception, ban) pair and
  the renderer writes "Exception to each ban quoted below ..." with the quoted bans as sub-bullets
  (`runtime/prompts.py`); a B-number list does not exist there. 329 stored exception lines hold 78 distinct
  texts; the quoted-ban sub-bullets are about 104 KB of the 176.8 KB block. That saving needs a change of
  the renderer (ttproject's code), not charter actions.
- What charter actions can do now: retire the 22 dated sections whose ends are proven
  (`section-ends.md`): the draft's E38-E48. See `charter-actions.json`.
