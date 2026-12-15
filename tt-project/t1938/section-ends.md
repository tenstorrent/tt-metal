# CHARTER.md Restrictions sections 362-478: has each 'Until:' end happened?

Read 2026-12-15 from task records (`ttp task FastH3 show`), coordinator run records (tt-project/state/runs/<N>/turn-summary.txt and prompt.md) and `git log origin/ltx-rt`. The `Until:` lines at 366-478 give exactly the 11 distinct ends below; none was missed. All times PST.

| # | End (Until) | Charter lines | Verdict | Evidence |
|---|---|---|---|---|
| 1 | the three audio-ref cuts are measured | 362-366 | ENDED 12-12 about 20:30 | Run 6780 turn-summary: "Three cuts measured, so counted workers back to 4." Cut 1: task #1709 done, chat msg 5071 (18:43, device before/after), ltx-rt a23a4f6660ac. Cut 2: #1716 done, msg 5075 (18:57), ltx-rt 2e1ce1686eb7. Cut 3: #1717 done, msg 5083 (19:08, device pair), ltx-rt a03c58046a92, note 2adf67caf4f5df03 to sulphur. |
| 2 | the wider scorer trial's table is delivered | 368-378 | ENDED 12-13 10:02 | Task #1758 done (20 of 20 rows inside tolerance; table tt-project/t1758/table.txt). Delivered in chat msg 5364; run 7013 turn-summary: "scorer trial posted and closed". |
| 3 | the device route is in the scoring script and its first job is read | 380-386 | ENDED 12-13 10:38 | Task #1774 done: `fasth3-score --device`, harness commit b4fbcf48; first job 100 s rc 0, read against CPU on clips a and b, all inside tolerance. Chat msg 5383. |
| 4 | the trace-keeping change is landed and the serving project has the commit with the before and after seconds | 388-398 | ENDED 12-13 13:47 | Task #1776 done, review #1787 pass. ltx-rt b5fe2096ada7 (on origin/ltx-rt; `ttp landed --task 1776` exit 0 at 13:47). Note 43faa053e7e851ff to sulphur (spec: commit plus before/after seconds; rows 1.0-1.8 s before, 0.044-0.058 s after). Note text itself not read. |
| 5 | the brightness constant is landed behind its switch and the serving project has the switch's key with its rows | 400-410 | ENDED by withdrawal 12-13 11:25 (never built) | Msg 5405 (owner's agent, in runs/7036/prompt.md line 463): "Decision on task 1778: drop it. ... Close the task with what it found ...; no device job." Task #1778 cancelled 11:41. Run 7041 turn-summary: "o831 settled with evidence (brightness constant ended by message 5405)". No brightness commit on ltx-rt since 12-11. |
| 6 | the rows of the four reference cells are delivered | 412-434 | ENDED 12-13 14:16 | Tasks #1785 (LightX2V + video clip, HyperFlow + voice) and #1786 (ErosMax + pictures, ErosMax + video clip) done. Final rows in chat msgs 5466 and 5467 (first rows 5461, 5462 at 14:04). Run 7068 turn-summary: "final rows of the four reference cells delivered". |
| 7 | the hardening change is landed and the serving project has the commit | 436-438 | ENDED 12-13 14:59 | Task #1788 done, review #1790 pass. ltx-rt 608e213b7de3 (on origin/ltx-rt). Note d4f2cc305e28703e to sulphur. Chat msg 5489 (15:11). |
| 8 | the rows of the sheet jobs are delivered | 440-461 | ENDED 12-13 15:40 | Task #1789 done (ErosMax, LightX2V, HyperFlow; jobs 15:07-15:28). Rows in chat msg 5506; "Task #1789, finished" msg 5515 (15:56). |
| 9 | the rows of the LightX2V start-picture-only job are delivered | 463-469 | ENDED 12-13 15:40 | Run inside task #1789 (done). Rows in chat msg 5507 (dark on 3 of 3, reference held 3 of 3); msg 5515. |
| 10 | the colour-space answer is delivered and its fix, if one follows, is on ltx-rt | 471-473 | ENDED 12-13 16:08 | Task #1795 done: "no, not a colour-space issue"; review passed. Chat msgs 5505 (15:40) and 5517 (16:08). No fix followed: fix, device-rows and landing cells marked unrunnable; follow-up 20336 dropped (run 7099 turn-summary); no colour commit on ltx-rt since 12-11. |
| 11 | the rows of the Flash reference job are delivered | 475-478 | ENDED 12-13 17:37 | Task #1793 done (jobs t1793-voice-1 and t1793-pics-1, seeds 42-44, with twins). Rows in chat msg 5538; "Task #1793, finished" msg 5546 (17:56). Note f21bb6eb2fb9eee3 to sulphur. |

Notes
- All 11 ends are over; every section in lines 362-478 can be retired. Run 7036's summary already said of end 5: "charter sections 23-25 retire at the next calm look".
- End 1: the 20:30 statement in run 6780 came before cut 1's landing commit (a23a4f6660ac, 20:57 12-12); cut 1's device before/after was already in chat (msg 5071). All three cut tasks are done now either way.
- End 4: the before/after seconds in note 43faa053e7e851ff are inferred from the task's spec and hand-off line; I did not read the note's text.
- End 10: task #1796 ("Class fix for correction #5477", queued) is a harness chore on a different point of message 5477, not a colour-space fix.
- I also wrote three temp files under /tmp by mistake (task record copies) and removed them; nothing else was written.
- `ttp said` returned nothing for these topics; chat message ids come from the "you, reply" lines in run prompts.
