# Risk list for the charter actions of task 1938 (for FastH3's coordinator)

Actions: `tt-project/t1938/charter-actions.json`. Evidence: `section-ends.md`, `draft-check.md`,
`agent-orders.md` in the same folder. Read of the charter tool: `runtime/ttp/coordinator.py` as of
12-15 (handler of `charter_update`, `_charter_update`, `_replaces_hits`).

## Check before sending

1. **Whose word retires a section.** No message of the owner orders these retirements. Each goes by
   `over`: the statement that the section's own Until is met, with its record. ttproject's note (its
   message 7183) is that project's statement, not the owner's word in FastH3's chat: never use it as
   `source`.
2. **Send batch A in a turn with no message of the owner or of the owner's agent** (a wake turn). In a
   turn that carries one, the harness reads the edit as the owner's: it then folds every permanent
   Restrictions section into one block, asks for that turn's words in `source` for each cited item that
   goes, and runs the held-item check on the retired text. None of that is wanted here.
3. **Order: newest first**, as listed. Sections 7072.4 and 7072.5 hold exceptions to a sentence of 7072.3
   and 7072.4, and 7083.10 to a sentence of 7074.11.
4. **Full heading in `replaces`.** "Restrictions (added 2026-12-13" alone starts many headings and is
   refused. One action retires one section: 23 actions.
   The form comes from reading the code; no action was tried. Send the first one alone and read its result.
5. **Each retirement posts a low alert to the owner** ("Retired the charter restriction section ..."),
   23 in all, writes the old text to CHARTER.history.md and runs the check of tools that enforce the
   retired items. Send a few per turn and read each result.
6. **End 5 (brightness constant, turns 7032.2-7032.4) did not meet its literal Until.** The owner's agent
   dropped the work (message id 5405) and task 1778 was cancelled; nothing landed. Retiring it removes a
   permission only. If the coordinator wants the literal Until, leave these three sections in.
7. **End 4 (trace-keeping, turns 7026.7-7026.9):** the landing and the note id are on record; I did not
   read the note's text, so "with the before and after seconds" rests on the task's hand-off.
8. **Nothing restrictive leaves with these sections.** All 23 hold exceptions only; their riders ("no other
   speed measurement starts under it", "the count of workers is not raised") bound the excepted work. The
   limit of 4 workers stands again without the 6-worker exception. The sentence "A 4-minute job that makes
   a result mean something never needs a word from me: run it and tell me after." leaves the charter with
   section 7072.3; it stood there only as part of that exception. If the coordinator relies on it as a
   standing word of the owner's agent, keep it in memory with its message id 5468.
9. **Batch C is a draft.** Each quote must be word for word in its message; each text must not go wider
   than the message. `excepts` goes with new `text` only, one ban per action. Checked here: all 8 `excepts`
   clauses are in the charter word for word and each text is one line. The harness's scope test
   (`_scoped_exception`) also wants: a scope the clause does not name (a box, resource, action, time
   window or end), no general word, and each scope name in the quoted words unless it is ordered work on
   the project's own resources. If the text is wider than another standing ban, the harness stores the same
   exception beside that ban itself, or refuses when that ban guards an owner-only class. So read each
   result: if it says the exception also went in beside the order's other bans, skip that order's
   remaining actions. On a refusal, follow its message, do not widen the text.
   Send an exception only while its task is open; for finished work it permits nothing.
10. **Batch B, third action:** bin/fasth3-limit-cites keeps warning on charter line 38 until the checker
    takes message ids of 1-2 digits (follow-up of task 1938). Line 13 gets no action.
11. **After each batch** compare the Restrictions block of the next prompt with the last one: the only
    lines gone are those of the retired sections (38,856 B in all: 176,834 B to 137,978 B).

## What a new coordinator session loses

- The prompt changes with the charter, so the session after it starts from the hand-off, not from what
  the old session had read. Put in the hand-off: which batches were sent, which actions were refused and
  with what message, and the paths of this folder.
- The retired text is no longer in the prompt. It stays in CHARTER.history.md; a question on one of those
  12-12 and 12-13 permissions is answered from there and from `section-ends.md`.
- Workers that started before a charter change keep the old block until their next run.

## What these actions do not do

- They do not shorten the undated section: 329 stored exception lines hold 78 distinct texts, and the
  quoted bans printed under each are about 104 KB. The charter tool has no way to store the draft's
  numbered form. That saving needs a change of the renderer (ttproject's code; follow-up of task 1938).
- They do not reword any ban. The draft's reworded scope sentence of B3, B4 and B5 and its head line are
  not taken over (`draft-check.md`, findings 1 and 2).
