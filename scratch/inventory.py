#!/usr/bin/env python3
"""Build scratch/INVENTORY.md: every ref of the last 21 days off origin/ltx-rt and every finished code
task whose landing record does not read as on ltx-rt, each with its class.  Inputs: classify.jsonl,
classify2.jsonl, landed.tsv, tasks.json (all made earlier in this task)."""
import json
import re

MAIN = {
    66680: [711, 717, 719, 735, 757, 797, 834, 917, 1005, 1237, 1242, 1246],
    66703: [726, 798, 833, 842, 934],
    66861: [730, 745, 752, 754, 756, 1221],
}
LTX = {
    630: 65339,
    676: 65339,
    680: 65339,
    666: 65293,
    672: 65293,
    667: 60209,
    670: 60209,
    673: 60209,
    674: 65294,
    683: 65294,
    675: 65295,
    686: 65295,
    688: 65295,
    689: 66518,
    692: 66518,
    694: 66518,
}
NOTES = [
    712,
    714,
    729,
    737,
    768,
    773,
    806,
    808,
    820,
    837,
    847,
    891,
    892,
    895,
    912,
    963,
    993,
    994,
    1008,
    1014,
    1018,
    1044,
    1046,
    1091,
    1124,
    1135,
    1159,
    1181,
    1196,
    1204,
    1224,
    1227,
    1257,
    1408,
]
A = {
    647: "landed as 48aa8e0d444d; own head c06bef22682a is the earlier version of the same fix",
    701: "landed as 284b9abc0a3c (same patch as its head 80f95488283d)",
    702: "landed as 3fc308b8b8e4 (same patch as its head f54355e39aa6)",
    706: "5da8a9af63ee is on ltx-rt; no landing was recorded",
    708: "landed as 62b9774ca86f (the landed form of 151ba4c56f28)",
    720: "abandoned record; code landed as 837397d5d01e (51 of its 56 lines)",
    722: "landed as 6d1c59388101 (same patch as 2aa2c934a839 of branch ttp/t725-land-torch-thread-cap)",
    769: "landed as 048cb852138d and 006e48b30d37; the rest of its stack was cut by review #852",
    822: "its commits 08faf0b67c0, d6365b59f89 and 6c2990900b6 are on ltx-rt",
    858: "landed as 048cb852138d and 006e48b30d37",
    884: "on ltx-rt under another sha",
    900: "landed through #946",
    908: "landed through #971",
    933: "on ltx-rt under another sha",
    972: "on ltx-rt under another sha",
    974: "on ltx-rt under another sha",
    979: "on ltx-rt under another sha",
    1003: "on ltx-rt under another sha",
    1006: "on ltx-rt under another sha",
    1039: "landed as 0447200545",
    1071: "duplicate of #1070's prompt-encode reuse (9e567e88e474, a851b7656b8b), which is on ltx-rt",
    1104: "landed through #1106 as 1e65a37d3ef8 (and 2c54fa19e0)",
    1136: "on ltx-rt under another sha",
    1140: "code on ltx-rt; the rest of the branch is notes",
    1151: "on ltx-rt under another sha",
    1165: "on ltx-rt under another sha",
    1187: "code on ltx-rt; the rest of the branch is drafts",
    1290: "on ltx-rt under another sha",
    1355: "landed as 5a0f0eada81f; the archive tag is the copy before the landing",
    1385: "on ltx-rt; the archive tag is the copy before the rebase",
    1388: "landed as 8f7435b42188, 1b602d8126be, 71afe9c2c8b1; the 18 commits left are notes files",
    1405: "part A landed as f0920c13c067",
}
C = {
    721: "FF-up LoFi flag shelved by its stop rule; no review pass",
    732: "to_qkv LoFi flag shelved by its stop rule; no review pass",
    767: "failed: 2.4% gain, under its minimum",
    840: "study on #767's head 43c58ec30684; no review",
    791: "row-parallel to_out: review #809 failed, no verdict",
    809: "landing try of #791; its review failed",
    901: "stopped study (ship-don't-study, message id 1371)",
    924: "stopped study (message id 1371)",
    925: "stopped study (message id 1371)",
    926: "stopped study (message id 1371)",
    913: "368a2b431739 is not bit-identical (max diff 12, PSNR 57.8 dB); no pass",
    916: "LightX2V LoFi ring default 54ca1fdc397: text cells fail the VBench background verdict",
    932: "6 s default landed (cc5324750d, 2a13c065d65); its 10 s text default failed the camera VBench gate",
    977: "abandoned; the user dropped the cell (message id 1532)",
    1013: "no cell holds on 20 seeds",
    1161: "review round 2 failed",
    1189: "proposal; its rule part (a) missed",
    1202: "landing copy of #1189 (9974ce83830d, 390 lines); rule part (a) missed",
    1327: "real change landed (91179de6a1, 97b1dfc1ca); the head left, switch MINIMAX_H3_FIRST_LATENT_HOLD=full "
    "(08197d982817), fails R1 on 5 seeds (#1369)",
    1369: "arm A 9c0abb1b68b5 fails R1 on 5 seeds; coordinator 16:34 PST 12-05: nothing of arm A goes to ltx-rt",
    1356: "MINIMAX_H3_LOWRES_KEYFRAME_CLEAN (1d3c33f775a9, a6f25277db89): 3 of 10 seeds duck",
    865: "work-in-progress copy, never reviewed",
}
D = {
    1022: "landed part is 4dd5215c52; the head left, bd77b126e2a7 (Sol on the last forward, 10Eros-Max v1.0 "
    "low-step 10 s text), is held by message id 1701"
}
REF_OVERRIDE = {
    "archive/t1405-lengths-narrowing": (
        "c",
        "f1bfedcc79a4 (14 lines): ErosMax 8+3 text-only default narrowed to 5, 10, 15 s; "
        "held by the coordinator's decision of 05:15 PST 12-06, never reviewed",
    ),
    "ttp/t1039-held-v1t-8f-default": ("c", "held default, no pass"),
    # corrected after the self-check (23:25 PST 12-06): these four are not decision items
    "ttp/t916-lightx2v-full-h3-at-10-s-lofi-ring-atten": (
        "a",
        "LightX2V LoFi ring default 54ca1fdc3976: a narrower form landed as c5ee48578d76 (11-29) and ltx-rt withdrew "
        "every LoFi default on 12-02 (e1d48ddcc360, 8b988449e157): nothing to land",
    ),
    "ttp/t1003-lightx2v-image-jobs-lofi-ring-attention-": (
        "a",
        "same head as ttp/t916: a narrower form landed as c5ee48578d76 (11-29) and ltx-rt withdrew every LoFi default "
        "on 12-02 (e1d48ddcc360, 8b988449e157): nothing to land",
    ),
    "ttp/t916-measure-tree": ("notes", "notes, drivers or marks only: no code to land"),
    "archive/t932-4625c3e968c": ("a", "its one code commit is on ltx-rt (same patch)"),
    "ttp/t1327-default-on-of-video-decode-tile-overlap-": (
        "a",
        "its code commit 108694ac626c is on ltx-rt (same patch; landed as 91179de6a1, 97b1dfc1ca)",
    ),
    "archive/t900-candidate-with-904-c1": ("c", "sparse-ring candidate that did not land; no review pass"),
    "archive/t900-measured-head": ("c", "sparse-ring candidate that did not land; no review pass"),
    "archive/t974-draft": ("c", "draft copy; the reviewed version is on ltx-rt"),
    "archive/t1385-taskbranch-pre": ("a", A[1385]),
    "archive/t1355-upscaler-trace": (
        "c",
        "a7c3172462d0 (177 lines), the learned upscaler as a trace: rejected by its own task, "
        "no gain measured (clip 6.81 to 6.87 s); its other commit landed as 5a0f0eada81f",
    ),
}


def cls_of(task, ref=None):
    if ref in REF_OVERRIDE:
        return REF_OVERRIDE[ref]
    if ref and task == 932 and ref.startswith("archive/t932"):
        return "c", C[932]
    for pr, ids in MAIN.items():
        if task in ids:
            return "main", f"branch of draft PR {pr} to main; this task changes no PR"
    if task in LTX:
        return "d", f"LTX (draft PR {LTX[task]}); LTX stop, message id 978: not touched"
    if task in D:
        return "d", D[task]
    if task in C:
        return "c", C[task]
    if task in A:
        return "a", A[task]
    if task in NOTES:
        return "notes", "notes, drivers or marks only: no code to land"
    return "?", ""


def main():
    first = {json.loads(l)["ref"]: json.loads(l) for l in open("scratch/classify.jsonl")}
    second = {json.loads(l)["ref"]: json.loads(l) for l in open("scratch/classify2.jsonl")}
    out = [
        "# Landing inventory (task #1421), against origin/ltx-rt 74d30a3909cd",
        "",
        "Classes: a = code is on ltx-rt under other shas; b = reviewed pass, code not on ltx-rt (land);",
        "c = no review, failed review or rows that missed their rule (coordinator decides); d = held;",
        "main = branch of a draft PR to tt-metal main (not for ltx-rt); notes = no code.",
        "",
        "## Refs of the last 21 days whose head is not on origin/ltx-rt",
        "",
        "| ref | head | code lines off ltx-rt | class | why |",
        "|---|---|---|---|---|",
    ]
    unknown = []
    tally = {}
    for ref, r in sorted(first.items(), key=lambda kv: (kv[1].get("task") or 0, kv[0])):
        if r["cls"] == "on-ltx-rt":
            continue
        s = second.get(ref)
        off = r.get("code_added_off", 0)
        if s:
            off = max(off, s.get("net_added", 0)) if "commits" in s else off
        c, why = cls_of(r.get("task"), ref)
        if c == "?" and r["cls"] == "notes-only":
            c, why = "notes", "notes, drivers or marks only: no code to land"
        if c == "?" and r["cls"] == "code-on-ltx-rt":
            c, why = "a", "every code commit is on ltx-rt (same patch)"
        if c == "?":
            unknown.append(ref)
        tally[c] = tally.get(c, 0) + 1
        out.append(f"| {ref} | {r['sha'][:12]} | {off} | {c} | {why} |")
    out += [
        "",
        "tally: " + ", ".join(f"{k} {v}" for k, v in sorted(tally.items())),
        "",
        "## Finished code tasks whose landing record does not read as on ltx-rt",
        "",
        "| task | record | class | why |",
        "|---|---|---|---|",
    ]
    t2 = {}
    for line in open("scratch/landed.tsv"):
        tid, _, msg = line.rstrip("\n").partition("\t")
        tid = int(tid)
        if (
            re.search(r"is on origin/ltx-rt|landed on|on the push branch", msg)
            and "not on" not in msg
            and "dropped" not in msg
        ):
            continue
        kind = (
            "dropped"
            if "dropped" in msg
            else "abandoned"
            if "abandon" in msg
            else "no landing, no branch"
            if "no branch" in msg
            else "no commits"
            if "no commits" in msg
            else "branch not on ltx-rt"
            if "not on origin" in msg
            else msg[:40]
        )
        c, why = cls_of(tid)
        if c == "?":
            unknown.append(f"task {tid}: {msg[:80]}")
        t2[c] = t2.get(c, 0) + 1
        out.append(f"| #{tid} | {kind} | {c} | {why} |")
    out += ["", "tally: " + ", ".join(f"{k} {v}" for k, v in sorted(t2.items()))]
    open("scratch/INVENTORY.md", "w").write("\n".join(out) + "\n")
    print("refs", tally, "tasks", t2)
    print("unknown", len(unknown))
    for u in unknown:
        print("  ", u)


main()
