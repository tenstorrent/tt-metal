#!/usr/bin/env python3
"""Build charter-actions.json for the coordinator (task 1938).

Usage: mkactions.py <CHARTER.md>   (read only; reads agent-orders.md beside this folder; writes
charter-actions.json in the task folder and nothing else).
"""
import json
import pathlib
import re
import sys

here = pathlib.Path(__file__).resolve().parent.parent
charter = pathlib.Path(sys.argv[1]).read_text().split("\n")
L22, L38 = charter[21], charter[37]
assert L22.startswith("(2026-10-20) The blx03 data location"), L22[:60]
assert L38.startswith("(2026-09-30) LTX code: the tt-metal ltx-rt branch"), L38[:60]

ENDS = {
 1: "Its Until is met: the three audio-ref cuts were measured on 12-12 about 20:30 PST (tasks 1709, 1716 and 1717; coordinator run 6780: 'Three cuts measured, so counted workers back to 4.'). The worker count is back at 4.",
 2: "Its Until is met: the wider scorer trial's table was delivered on 12-13 10:02 PST (task 1758, message id 5364).",
 3: "Its Until is met: the device route is in the scoring script and its first job was read on 12-13 10:38 PST (task 1774, harness commit b4fbcf48, message id 5383).",
 4: "Its Until is met: the trace-keeping change landed on ltx-rt as b5fe2096ada7 on 12-13 13:47 PST (task 1776, review 1787) and the serving project got the commit in note 43faa053e7e851ff.",
 5: "Its work was withdrawn: the owner's agent dropped the brightness constant on 12-13 (message id 5405: 'Decision on task 1778: drop it.'; task 1778 cancelled 11:41 PST). Nothing was built, so this permission is no longer needed.",
 6: "Its Until is met: the rows of the four reference cells were delivered on 12-13 14:16 PST (tasks 1785 and 1786, message ids 5466 and 5467).",
 7: "Its Until is met: the hardening change landed on ltx-rt as 608e213b7de3 on 12-13 14:59 PST (task 1788, review 1790) and the serving project got the commit in note d4f2cc305e28703e (message id 5489).",
 8: "Its Until is met: the rows of the sheet jobs were delivered on 12-13 15:40 PST (task 1789, message ids 5506 and 5515).",
 9: "Its Until is met: the rows of the LightX2V start-picture-only job were delivered on 12-13 15:40 PST (inside task 1789, message id 5507).",
 10: "Its Until is met: the colour-space answer was delivered on 12-13 16:08 PST (task 1795, message ids 5505 and 5517): not a colour-space issue, so no fix followed.",
 11: "Its Until is met: the rows of the Flash reference job were delivered on 12-13 17:37 PST (task 1793, message ids 5538 and 5546, note f21bb6eb2fb9eee3).",
}
# Newest first: stored exceptions of turns 7083.10, 7072.5 and 7072.4 quote sentences of older sections here.
ORDER = [("7083.10", 11), ("7074.12", 10), ("7074.11", 9), ("7072.5", 8), ("7072.4", 8), ("7072.3", 8),
         ("7064.2", 7), ("7054.8", 6), ("7054.7", 6), ("7054.6", 6), ("7054.5", 6), ("7032.4", 5),
         ("7032.3", 5), ("7032.2", 5), ("7026.9", 4), ("7026.8", 4), ("7026.7", 4), ("7013.5", 3),
         ("7013.4", 3), ("6938.7", 2), ("6938.6", 2), ("6938.5", 2), ("6692.2", 1)]
heads = {m.group(1) for line in charter if (m := re.match(r"## (Restrictions \(added 2026-12-1[23], turn [\d.]+\))", line))}
retire = []
for turn, end in ORDER:
    date = "2026-12-12" if turn == "6692.2" else "2026-12-13"
    head = f"Restrictions (added {date}, turn {turn})"
    assert head in heads, head
    retire.append({"type": "charter_update", "section": "Restrictions", "replaces": head, "over": ENDS[end],
                   "_end": end})
assert {a["replaces"] for a in retire} == heads, sorted(heads - {a["replaces"] for a in retire})

BAN = {
 "B1": "Nothing else starts: no new tasks, follow-ups, continuations or fix rounds, and no device jobs, except as the exception below allows.",
 "B2": "Pause all optimization work until the user says to resume it, except as the exception allows: porting speed gains this project already measured to tt-metal main, with no speed measurement, profiling, tuning or A/B.",
 "B3": "No task starts or continues the Sol-H3-VAE port, the missing-time search, further profiling tables or any other study that no landing in serving within a day needs.",
 "B5": "No 10Eros-Max, Turbo, Mystic or other sulphur-variant clip is rendered, read or measured, and no task starts or continues on making those variants work, until LightX2V (4 forwards) and HyperFlow (8 forwards) on base H3 render correctly, checked against tt-metal main and against a CPU reference made with the authors' code, and the user says to go back to the variants.",
}
flat = " ".join(charter)
for k, v in BAN.items():
    assert v in flat, k

rows, user_rows, part = {}, {}, 0
for line in (here / "agent-orders.md").read_text().split("\n"):
    if line.startswith("## "):
        part = int(line[3]) if line[3].isdigit() else 9
    c = [x.strip() for x in line.split("|")]
    if len(c) >= 7 and re.match(r"\d{4}", c[1]) and part in (1, 2):
        m = re.search(r'"(.+)"\s*$', c[3])
        (rows if part == 1 else user_rows)[c[1]] = {
            "time_pst": c[2], "line": re.sub(r':\s*".+"\s*$', "", c[3]),
            "quote": m.group(1) if m else "", "tasks": c[4], "bans": c[5]}

TAIL = " Device jobs take the route the charter gives for the box they run on and never run on a box serving users."
OPEN = [
 ("5889", ["B1", "B2", "B3"],
  "Exception: one task, its follow-ups, fix rounds, device jobs and CPU renders may start or continue for the acceptance of Flash arm A by the list ltx-rt-mac gives: the cohort renders, their flicker rows, the seconds of each arm beside dense from that work's own jobs, and the authors' fp32 renders they are read against. No other speed measurement, profiling, tuning or A/B starts under it. The owner's agent's words (verbatim): '{q}'" + TAIL + " It ends when the acceptance rows of Flash arm A are delivered. It loosens nothing else: the LTX stop and the ban on 1200 still hold.",
  "the acceptance rows of Flash arm A are delivered"),
 ("6302", ["B1", "B2", "B3", "B5"],
  "Exception: one task, its follow-ups, fix rounds and device jobs may start or continue for the next arms of ErosMax fast for teeth, lips and knit at no or little cost in seconds: the ErosMax clips and same-noise pairs of each arm (they may be rendered, read and measured), their measures and the seconds of each arm from that work's own jobs, as broker jobs on yyz2-c21u08. No other speed measurement, profiling, tuning or A/B starts under it. The owner's agent's words (verbatim): '{q}'" + TAIL + " It ends when the rows of those arms are delivered. It loosens nothing else: the LTX stop and the ban on 1200 still hold.",
  "the rows of the ErosMax fast arms for teeth, lips and knit are delivered"),
 ("6345", ["B1"],
  "Exception: two tasks and their follow-ups may start or continue to clear FastH3's own stale data on the data disk of yyz2-c21u08. They start no device job. The owner's agent's words (verbatim): '{q}' It ends when that disk has the free room the order names. It loosens nothing else: the LTX stop and the optimization pause still hold.",
  "the data disk of yyz2-c21u08 has the free room the order names"),
]
exceptions, missing = [], []
for msg, bans, text, until in OPEN:
    key = next((k for k in rows if k.split()[0].startswith(msg)), "")
    q = rows.get(key, {}).get("quote", "")
    if not q:
        missing.append(msg)
    for b in bans:
        exceptions.append({"type": "charter_update", "section": "Restrictions", "text": text.format(q=q),
                           "excepts": BAN[b], "until": until,
                           "source": json.dumps({"msg": int(msg), "quote": q}, ensure_ascii=False), "_ban": b})

prodia = {"type": "charter_update", "section": "Resources",
          "text": "(2026-12-15) yyz2-d30u08 and yyz2-d35u02 were handed to Prodia on 12-15 and are no longer FastH3's: no job, check, copy or login there (the owner's order, message id 6293; the rule of message id 6290). This loosens no Restriction."}
cites = [
 {"type": "charter_update", "section": "Resources", "quote": L22, "text": L22 + " (user #363)",
  "_why": "bin/fasth3-limit-cites key charter:22:fc09f6d8. CHARTER.history.md: 'Added to Resources (2026-10-20, user message #363, turn 2060.4)'."},
 {"type": "charter_update", "section": "Resources (added 2026-09-30)", "quote": L38, "text": L38 + " (user msg #11)",
  "_why": "key charter:38:5afe3097. The owner's message 11 of 2026-09-30 02:49 PDT says the box serves live LTX traffic from those checkouts and 'Never touch those'. The checker's cite form needs 3 digits, so its warning stays until the checker takes short ids (follow-up of task 1938)."},
]
doc = {
 "task": 1938,
 "made": "2026-12-15 15:10 PST",
 "for": "FastH3's coordinator: only its charter_update actions change the charter; a worker cannot send these",
 "read_first": "tt-project/t1938/risk-list.md",
 "how_to_use": "Send the batches in order. Fields that start with _ are notes for the reader: leave them out of the action. Each `source` is already a JSON string.",
 "batches": [
  {"id": "A",
   "title": f"Retire the {len(retire)} dated Restrictions sections of 2026-12-12 and 2026-12-13 whose ends records prove",
   "evidence": "tt-project/t1938/section-ends.md (the end 1-11 of each action is in `_end`)",
   "send": "Newest first, as listed. In a turn that carries no message of the owner or of the owner's agent, so each goes by `over` alone. A few per turn; read each result before the next.",
   "form_checked": "runtime/ttp/coordinator.py: `replaces` takes the full heading; an action with `replaces` needs no `text`; outside a turn of the owner a Restrictions section is retired when `over` has 20 characters or more. One `replaces` retires one section, so this is the fewest actions the tool takes.",
   "actions": retire},
  {"id": "B", "title": "Paperwork: the Prodia boxes in Resources, and the cites bin/fasth3-limit-cites misses",
   "actions": [prodia] + cites},
  {"id": "C",
   "title": "Scoped exceptions for the orders of the owner's agent whose work is still open (one action per ban, same text)",
   "send": "Only for an order whose task is still open at sending time (14:25 PST 12-15: task 1895 queued, task 1936 queued, task 1937 running, task 1939 queued). Check each quote against its message first. Message id 6339 (broker jobs on yyz2-c21u08) is inside the text of 6302.",
   "form_checked": "`excepts` goes with new Restrictions `text` only and names a clause of one standing item; an `until` gives the text a dated section of its own. Not checked: the scope test the harness runs on the quoted words; on a refusal follow its message.",
   "actions": exceptions},
 ],
 "not_actions": {
  "undated_restrictions": "No action rewrites an item of the undated Restrictions section or of the permanent dated ones (2026-10-14, 11-02, 11-11, 11-27, 11-28, 12-02). The draft's content equals them (draft-check.md), but its form (bans numbered B1-B20 and one 'Exception to Bx, By' line per exception) cannot be stored: the charter keeps one line per exception and ban, and the harness prints the quoted bans under each. Rewording an item would need `over` or the owner's word per item and would not shorten what is printed. The saving there (about 104 KB of quoted-ban lines) needs a change of the renderer.",
  "limit_cites": [
   {"key": "charter:13:5e8c3d03", "line": "- Notify the user only for decisions, reviews, merges, funds and outages.",
    "finding": "A Policies line from the project's set-up; no message of the owner carries it (`ttp said notify`: 0 messages). It bounds notifications, not work.",
    "proposal": "Keep the line; no charter action. bin/fasth3-limit-cites skips this key instead (a change of our own script, in the follow-ups of task 1938). Dropping the line is the other way out; not my pick, since no other charter line bounds notifications."},
   {"key": "charter:22:fc09f6d8", "proposal": "Fix the cite: batch B, second action (user #363)."},
   {"key": "charter:38:5afe3097", "proposal": "Fix the cite: batch B, third action (user msg #11); the warning stays until the checker takes cites of 1-2 digits and stops reading 'read-only' as a limit (same follow-up)."},
  ],
  "agent_orders_without_exception": {
   "source": "tt-project/t1938/agent-orders.md: orders of the owner's agent since message id 5737 that started work; the charter cites none of them",
   "note": "Work that has ended needs no exception now: it would permit nothing. Each row names the bans it touched and the text it would have needed. The open ones are batch C.",
   "rows": [],
  },
 },
}
for k, r in rows.items():
    msg = k.split()[0][:4]
    bans = sorted(set(re.findall(r"B[1-7]", r["bans"])))
    if msg in ("5889", "6302", "6345"):
        state, need = "open: batch C", "see batch C"
    elif msg == "6339":
        state, need = "open: batch C", "inside the batch C text of message id 6302 (broker jobs on yyz2-c21u08)"
    else:
        state = "work ended: record only"
        need = (f"Exception: the work this message ordered may start ({r['line'].rstrip('.')}). The owner's agent's words "
                f"(verbatim): '{r['quote']}' It ends when its rows or its answer are delivered. It loosens nothing else. "
                f"One stored line per ban: {', '.join(bans)}.")
    doc["not_actions"]["agent_orders_without_exception"]["rows"].append(
        {"msg": k, "time_pst": r["time_pst"], "line": r["line"], "tasks": r["tasks"], "bans": bans, "state": state,
         "exception_text_needed": need})
doc["not_actions"]["user_labelled_messages_without_cite"] = {
    "note": "Messages labelled 'user' since message id 5737 that the charter does not cite. 6293: its work is done (task 1935) and its paperwork is the first action of batch B. 5928 came through the command line and reads as passed on by another agent; its work is done (task 1899): record only.",
    "rows": [{"msg": k, "time_pst": r["time_pst"], "line": r["line"], "quote": r["quote"], "tasks": r["tasks"],
              "bans": sorted(set(re.findall(r"B[1-7]", r["bans"])))} for k, r in user_rows.items()]}
doc["counts"] = {"retire": len(retire), "paperwork": 1 + len(cites), "exceptions": len(exceptions),
                 "orders_listed": len(rows), "user_labelled": len(user_rows), "quotes_missing": missing}
(here / "charter-actions.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
print(json.dumps(doc["counts"]), "shortest over:", min(len(a["over"]) for a in retire))
