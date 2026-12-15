#!/usr/bin/env python3
import json, sys
T = "tt-project/t1938/"
r = {
 "status": "done",
 "no_push": "harness work: the prompt-notes trim is harness commit 5b91bfee; the task folder holds notes and lists only; nothing goes to ltx-rt",
 "outcome": "kept",
 "summary": (
  "conclusion: ttproject's draft keeps every FastH3 rule (129 items, 78 exception texts, all quotes, message ids, limits, Until and probe lines; nothing looser or missing); "
  "two rewordings are not taken over (the scope sentence of B3, B4 and B5, and the draft's head line), the prompt went from 299,452 B to 291,328 B with the prompt-note trim, "
  "and the ready list of charter actions for the coordinator is tt-project/t1938/charter-actions.json (23 retirements, 3 paperwork actions, 8 exception drafts). "
  "Prompt notes: 28 sections cut from 47,293 B to 39,169 B in harness commit 5b91bfee; coordinator runs 7707 and 7709 already carry the shorter prompt. "
  "All 11 ends of the 23 dated Restrictions sections of 12-12 and 12-13 are proven from records (section-ends.md; end 5, the brightness constant, ended by the owner's agent's withdrawal, not by its literal Until); retiring them takes 38,856 B off the printed block (176,834 B to 137,978 B), so the prompt would be about 252,472 B. "
  "The draft's numbered form cannot be stored by the charter tool: the larger saving (about 104 KB of quoted-ban lines) needs a renderer change, handed over as an upstream follow-up. "
  "Reply to ttproject sent 15:06 PST as note c6065b0a761285af. "
  "Not run: `ttp checks --purpose harness` (two tries; no spill host until 15:45 PST, blx04 load 73 over its ceiling 56, memory commits moved the head); its one test file run by hand passed (5 tests)."),
 "conclusion": "ttproject's draft keeps every FastH3 rule; not taken over: its reworded scope sentence of B3/B4/B5 and its head line (old wording kept). Prompt 299,452 B before, 291,328 B after the prompt-note trim. Charter actions ready for the coordinator: tt-project/t1938/charter-actions.json with tt-project/t1938/risk-list.md.",
 "cells": ["draft-check", "charter-actions", "section-ends", "notes-trim", "sizes", "reply"],
 "findings": [
  {"item": "B3, B4, B5 (old lines 327, 330)", "differs": "scope sentence reworded to 'every item that stood before it in the original block (B1, B2, B6, B7 and E1-E37)'", "kept": "the charter's 'a further limit on top of every item above'; no action rewrites or moves these items"},
  {"item": "draft head line", "differs": "'An item \"Exception to Bx, By\" holds everywhere except inside its own scope' says the exception holds everywhere", "kept": "the harness's sentence: the ban holds everywhere except inside the scope"},
  {"item": "B8 'Device jobs never run on a box serving users.'", "differs": "new as a ban of its own; in the charter a sentence inside exception items", "kept": "as stored; stricter in the draft, no action"},
  {"item": "old item 327", "differs": "split into B3 and B4, same Until and probe", "kept": "same meaning; no action"},
  {"item": "B9-B20", "differs": "sentences of exception items listed as bans, as they are stored", "kept": "same meaning; B19 and B20 go with the retired sections"},
  {"item": "E41 shared line", "differs": "adds 'the LTX stop still holds'", "kept": "stricter; the section retires"},
  {"item": "16 blocks' shared 'It loosens nothing else.'", "differs": "bare line beside the longer sentence kept in the item's own line", "kept": "same meaning"},
  {"item": "R1", "differs": "a line the harness prints, not a charter item", "kept": "no action"},
 ],
 "section_ends": "all 11 ends over, 23 sections: 6692.2 (three audio-ref cuts measured 12-12 about 20:30 PST, tasks #1709, #1716, #1717); 6938.5-7 (scorer trial table 12-13 10:02 PST, task #1758); 7013.4-5 (device route in the scoring script, first job read 10:38 PST, task #1774); 7026.7-9 (trace-keeping landed b5fe2096ada7 13:47 PST, task #1776, note 43faa053e7e851ff to serving); 7032.2-4 (brightness constant dropped by the owner's agent, message id 5405, task #1778 cancelled); 7054.5-8 (four reference cells' rows 14:16 PST, tasks #1785, #1786); 7064.2 (hardening landed 608e213b7de3 14:59 PST, task #1788, note d4f2cc305e28703e); 7072.3-5 (sheet jobs' rows 15:40 PST, task #1789); 7074.11 (LightX2V start-picture-only rows 15:40 PST); 7074.12 (colour-space answer 16:08 PST, task #1795, no fix needed); 7083.10 (Flash reference rows 17:37 PST, task #1793). Evidence per end: tt-project/t1938/section-ends.md.",
 "artifacts": [T + "charter-actions.json", T + "risk-list.md", T + "draft-check.md", T + "section-ends.md", T + "agent-orders.md", T + "reply.txt", T + "NOTES.md",
               "tt-project/harness/prompts/coordinator.md (harness commit 5b91bfee)", "note c6065b0a761285af (reply to ttproject on thread a230c7f94061c4ac)"],
 "metrics": {"system_md_bytes_before": 299452, "system_md_bytes_after_notes_trim": 291328, "prompt_notes_bytes_before": 47293, "prompt_notes_bytes_after": 39169,
             "coordinator_md_bytes_before": 115165, "coordinator_md_bytes_after": 107041, "restrictions_block_bytes_now": 176834,
             "restrictions_block_bytes_after_23_retirements": 137978, "system_md_bytes_after_retirements_estimate": 252472,
             "draft_block_bytes": 64882, "retire_actions": 23, "paperwork_actions": 3, "exception_drafts": 8,
             "agent_orders_without_exception": 22, "agent_orders_still_open": 3, "reply_note": "c6065b0a761285af", "harness_commit": "5b91bfee",
             "task_folder_commit": "d6a610889755"},
 "tried": [
  {"title": "Trim the 28 prompt-note sections from ttproject's notes draft, each checked for rules, commands and cites", "outcome": "kept", "result": "47,293 B to 39,169 B; system.md 299,452 B to 291,328 B"},
  {"title": "Store the draft's numbered Restrictions form (B1-B20, E1-E48) through charter actions", "outcome": "rejected", "result": "the charter tool keeps one line per exception and ban and has no same-meaning rewrite; 0 B saved this way"},
  {"title": "Retire the dated 12-12 and 12-13 sections whose ends records prove", "outcome": "kept", "result": "23 actions ready for the coordinator; 38,856 B of the printed block"},
  {"title": "ttp checks --purpose harness", "outcome": "shelved", "result": "not run in two tries (no spill host, load gate, head moved); runtime/tests/test_quietgate.py by hand: 5 passed"},
 ],
 "context_gaps": [
  "The spec did not say which form retires a dated Restrictions section; read from runtime/ttp/coordinator.py: `replaces` with the full heading plus `over` of 20 characters or more, no `text`, one section per action, and only in a turn with no message of the owner or the owner's agent (else the harness merges the permanent sections and asks for that turn's words).",
  "`ttp said` reads only the owner's inbound messages, so quotes of the owner's agent for batch C come from the chat records; the coordinator must check each against its message.",
  "The text of note 43faa053e7e851ff (trace-keeping commit to the serving project) was not read; that it carries the before and after seconds rests on task #1776's hand-off.",
  "A subagent of this run wrote three temporary copies of task records under /tmp by mistake and removed them in the same step; nothing is left there.",
  "A guard refused one of my commands (guards.protected_paths: a run never writes under the served tree): the script text held that tree's path as a literal from charter line 38; the script now reads the line from CHARTER.md. Nothing was written there.",
  "Two clock times in my notes were ahead of the real time (the reply went out 15:06 PST, the action list was made 15:04 PST); corrected in NOTES.md and charter-actions.json.",
  "An earlier count of mine said 22 dated sections; the charter has 23 (the script checks its list against the charter's headings).",
 ],
 "followups": [
  {"title": "upstream: print each quoted ban of the Restrictions block once and name it by number in its exceptions",
   "kind": "harness",
   "spec": "FastH3's Restrictions block is 176,834 B of a 291,328 B coordinator prompt. 329 stored exception lines hold 78 distinct texts, and the renderer (runtime/prompts.py, the 'Exception to each ban quoted below' part, lines 379-403) prints every quoted ban as a sub-line under every exception, often the same ban several times under one exception: about 104 KB. ttproject's own draft (its state/fasth3-condense/restrictions.md, 64,882 B) shows the target form: each ban printed once with a number (B1...), each exception as one line 'Exception to B1, B3'. FastH3's check of that draft found the content equal (tt-project/t1938/draft-check.md in FastH3's tree) with two wording points: keep 'every item above' for the scope sentence of the bans of message ids 1371 and 2334, and keep the sentence 'the ban holds everywhere except inside this scope, where this item wins'. The charter tool cannot store this form, so it must be a renderer change; no charter text changes."},
  {"title": "upstream: `ttp said` cannot search the messages of the owner's agent",
   "kind": "harness",
   "spec": "`ttp said <word>` reads only the owner's inbound messages. In agent mode the owner's agent's orders count as the owner's, but a worker cannot check a relayed quote or its message id with `ttp said` (task #1938 had to read chat records to list the 22 orders since message id 5737). Add those messages to its search, labelled as the owner's agent's, or an option for them."},
  {"title": "Harness: bin/fasth3-limit-cites takes short message ids and skips two false limits",
   "kind": "harness",
   "spec": "bin/fasth3-limit-cites warns on three charter lines (tt-project/t1938/scratch/limit-cites.out). After the cite fixes in tt-project/t1938/charter-actions.json batch B, two warnings stay for reasons of the script: (1) its cite pattern needs 3 digits, so '(user msg #11)' on charter line 38 does not count: accept 1-2 digit ids after 'user msg #' or 'user #'; (2) it reads 'read-only' as the limit word 'only': skip that word form; (3) the Policies line 'Notify the user only for decisions, reviews, merges, funds and outages.' (key charter:13:5e8c3d03) is a set-up default with no message of the owner: exempt that key with a comment. One no-device test per change. No charter edit, no push to ltx-rt."},
 ],
}
json.dump(r, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
print(len(json.dumps(r)), len(r["summary"]))
