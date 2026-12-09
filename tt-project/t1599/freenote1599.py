#!/usr/bin/env python3
"""t1599: does a note of sulphur say, in its own body, that f302 is free for guest (FastH3) jobs?

  freenote1599.py <id of the newest note read> < the JSON of `ttp said --notes --json f302`
      prints how many newer notes of sulphur say so
  freenote1599.py --selftest
      the samples below; exit 1 if one reads wrong

Only the body counts: the text before the `[facts at send time` suffix the sender's harness adds, without the reply header
and the `[note <id>] Reply:` trailer. Message 17584 (note a74d5d1f2ffa3f10, about sulphur's tree roll) woke a run for
nothing on `outage_route --clear` inside that suffix. One sentence must name f302 and say free (or go ahead, may submit),
with no negation, expected time, condition, question or disk size in it. A miss costs no more than the wait's late time,
when a run reads the notes itself.
"""
import json
import re
import sys

FREE = re.compile(r"\bfree\b|\bgo ahead\b|\bmay (?:submit|send|run|use)\b", re.I)
BOX = re.compile(r"\bf302\b|\bom-f3-gbh02\b|\bboth boxes\b", re.I)
NEG = re.compile(
    r"(?:\b(?:not|never|no|cannot)\b|n['’]t\b)[^.!?;]{0,60}\b(?:free|go ahead|may)\b"  # not free, isn't free
    r"|\bnot yet\b"
    r"|\bf302\b[\s,:]+(?:(?:is|stays|remains)\s+)?(?:not|still|booked|busy|held)\b"  # f202 is free, f302 not
    r"|\b(?:once|when|until|if|before|whether|as soon as)\b[^.!?;]{0,60}\bfree\b"  # once f302 is free
    r"|\b(?:will|should|would|to)\s+be\s+free\b|\bexpect\w*\s+(?:\w+\s+){0,3}free\b"  # will be free, expected free
    r"|\bfree\b[^.!?;]{0,12}\b(?:about|around|by)\s+\d"  # free about 10:30
    r"|\d\s*(?:[GT]i?B?|%)\s+free\b|\bfree\s+(?:disk|space|memory|ram|hugepages|of)\b",  # 310 G free
    re.I,
)


def body(text):
    t = re.sub(r"^\s*\[reply to note [0-9a-f]+\]\s*", "", text or "")
    t = t.split("[facts at send time", 1)[0]
    return re.sub(r"\[note [0-9a-f]{8,}\]\s*Reply:.*$", "", t, flags=re.S)


def frees(text):
    for s in re.split(r"(?<=[.!?;])\s+", body(text)):
        if BOX.search(s) and FREE.search(s) and not NEG.search(s) and not s.rstrip().endswith("?"):
            return True
    return False


SAMPLES = [
    (True, "f302 is free for FastH3 guest jobs now. [Authored by AI]"),
    (True, "[reply to note ad847eee1e7785a3] Proofs ended 16:20 EST; f302 is free for your jobs until a user job arrives. [note 0123456789abcdef] Reply: `ttp note`"),
    (True, "Go ahead on f302: one preemptable job at a time."),
    (True, "You may submit on f302 now, no stream holds it."),
    (False, "[reply to note 3d9a69326d59e7ab] sulphur: thanks. a3bcb6465 joins our next H3 tree roll (task #9706), one box at a time, after f302's Flash proof (#9870) and the f301/f302 updates. [facts at send time from sulphur's records: machine change #8701 on cs04 (closed: outage_route --clear): h3 jobs held off f202; f302 is free.] [note a74d5d1f2ffa3f10] Reply: `ttp note --reply a74d5d1f2ffa3f10`"),
    (False, "[reply to note ad847eee1e7785a3] f302 is not free yet. New expected time: 16:30 EST 12-09; I'll send a note then with free or a new time."),
    (False, "f302 isn't free."),
    (False, "f302: expected free about 10:30 EST 12-09."),
    (False, "f302 will be free at about 19:00 EST."),
    (False, "Once f302 is free we send a note."),
    (False, "f302 has 310 G free on /mnt/sulphur."),
    (False, "Is f302 free for FastH3 device jobs now?"),
    (False, "f202 is free for guest jobs, f302 not."),
    (False, "Flash serves on blx04 today; f302 and f202 after their proofs. The web list is clear and open."),
]

if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        bad = [t for want, t in SAMPLES if frees(t) != want]
        for t in bad:
            print("reads wrong:", t[:120])
        print("selftest", len(SAMPLES) - len(bad), "of", len(SAMPLES))
        sys.exit(1 if bad else 0)
    try:
        seen = int(sys.argv[1])
        d = json.load(sys.stdin)
        items = d if isinstance(d, list) else d.get("items", d.get("results", []))
        print(sum(1 for it in items if it.get("sender") == "sulphur" and str(it.get("id", "")).isdigit()
                  and int(it["id"]) > seen and frees(it.get("text"))))
    except Exception:
        print(0)
