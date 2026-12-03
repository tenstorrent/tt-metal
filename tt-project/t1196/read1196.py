"""Task 1196: apply RULE.txt (a) and (c) to the arms' reader output and print ARMS.txt. Reads json only (no torch).

  python3 -I read1196.py [--out F]

Inputs: left-<arm>.json of fwd1196.py and rows.json of rows1196.py under /home/smarton/fasth3/data/t1196/cpu-left, and
the device's record of each arm (<label>-c4-s42-<arm>.json or .refused.json). Blocks are 0-based in the files and
1-based in the text (block n = k + 1). The margin is task 1190's: above when D > 2.0 x A and D > 0.005. Where arm 0's
rows equal job 274's bit for bit (rows.json), the blocks this task did not read again for arm 0 are task 1190's figures
on job 274's rows, and the table says so."""
import argparse
import datetime
import hashlib
import json
import zoneinfo
from pathlib import Path

W = Path("/home/smarton/fasth3/data/t1196")
P = Path("/home/smarton/fasth3/private/lightx2v-text-fwd1/attention-arms")
ap = argparse.ArgumentParser()
ap.add_argument("--left", default=str(W / "cpu-left"))
ap.add_argument("--dev", default=str(W / "out/lx.d"))
ap.add_argument("--label", default="lx.d")
ap.add_argument("--left274", default="/home/smarton/fasth3/data/t1190/cpu-left/left.json")
ap.add_argument("--rule", default=str(P / "RULE.txt"))
ap.add_argument("--out", default="")
ap.add_argument("--verdicts", default="", help="write the per-arm verdicts of (a) here as json (stage1196.sh reads it)")
a = ap.parse_args()

RATIO, FLOOR = 2.0, 0.005
KINDS = ("video", "audio", "text")
ARMS = {"arm0": "as job 274", "arm1": "to_out at HiFi4, math_approx_mode off", "arm2": "the SDPA op with fp32_dest_acc_en on",
        "arm3": "both"}
ATT = (0, 36, 48)            # RULE.txt (a) 1: attention of blocks 1, 37, 49
BLOCKS = range(29, 49)       # RULE.txt (a) 2: blocks 30 to 49
lines = []


def out(s=""):
    lines.append(s)


def above(d, av):
    return d > RATIO * av and d > FLOOR


def ratio(d, av):
    return d / av if av > 0 else float("inf")


def f4(v):
    return f"{v:6.4f}"


def load(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


rows = load(Path(a.left) / "rows.json") or {}
same = rows.get("same_as_274") or {}
arm0_is_274 = bool(same) and same.get("files", 0) > 0 and not same.get("differ")
left274 = load(a.left274)
by274 = {i: b for i, b in enumerate(left274["blocks"])} if left274 else {}

arms = {}
for arm in ARMS:
    stem = Path(a.dev) / f"{a.label}-c4-s42-{arm}"
    rec, ref = load(str(stem) + ".json"), load(str(stem) + ".refused.json")
    left = load(Path(a.left) / f"left-{arm}.json")
    blocks = {b["block"]: b for b in (left or {}).get("blocks", [])}
    stages = dict((left or {}).get("stages", {}))
    filled = []
    if arm == "arm0" and arm0_is_274:
        for k in list(ATT) + list(BLOCKS) + [49]:
            if k not in blocks and k in by274:
                blocks[k] = by274[k]
                filled.append(k)
        for k in ATT:
            if f"{k:02d}" not in stages and f"{k:02d}" in left274["stages"]:
                stages[f"{k:02d}"] = left274["stages"][f"{k:02d}"]
    arms[arm] = {"rec": rec, "refused": ref, "left": left, "blocks": blocks, "stages": stages, "filled": sorted(set(filled))}

now = datetime.datetime.now(zoneinfo.ZoneInfo("America/Los_Angeles")).strftime("%H:%M PST %m-%d")
out("TASK 1196: ATTENTION'S PRECISION ARMS ON THE DEVICE")
out(f"LightX2V text clip (case c4, seed 42, 448x256, base H3), forward 1. Written {now} by tt-project/t1196/read1196.py.")
out(f"Rule: {a.rule} (sha256 {hashlib.sha256(Path(a.rule).read_bytes()).hexdigest()}), written before any job.")
out("D: the device against the authors' fp32, each block given the device's own input rows. A: the authors' bf16 against")
out("their fp32 on the same rows. Both are rms of the difference over the rms of the fp32 update. Above the margin: D > 2.0 x A")
out("and D > 0.005. Blocks are numbered from 1.")
out()

out("THE ARMS ON THE DEVICE")
for arm, what in ARMS.items():
    r = arms[arm]
    if r["rec"]:
        rec = r["rec"]
        out(f"  {arm} ({what}): ran in blx04 job {rec.get('job')}; its clip of {rec.get('forwards')} forwards took {rec.get('render_s')} s in the job's log.")
        out(f"       to_out in force: {json.dumps(rec.get('to_out_seen'))}")
        forced = rec.get("sdpa_chunks_forced")
        if "sdpa" in (rec.get("settings") or []):
            chunks = "q %s, k %s (forced: the kernel refused the tree's q 256, k 512)" % tuple(forced) if forced else "the tree's"
            out("       the blocks' SDPA (from the driver's code, not recorded per call): HiFi4 in the compute config, "
                f"fp32_dest_acc_en on, chunk sizes {chunks}.")
        else:
            out("       the blocks' SDPA (from the tree's code, not recorded per call): HiFi2 in the compute config, matmul "
                "fidelity HiFi4 in the program config (the switch), fp32_dest_acc_en off, q 256, k 512 (2368 rows a device).")
        out(f"       first ring attention call of the clip (the prompt encoder's, by its settings; not a block's): {json.dumps(rec.get('sdpa_seen'))}")
        if rec.get("warnings") or rec.get("errors"):
            out(f"       warnings: {rec.get('warnings') or 'none'}; errors: {rec.get('errors') or 'none'}")
    elif r["refused"]:
        out(f"  {arm} ({what}): NOT RUNNABLE. {r['refused'].get('why')}")
        err = (r["refused"].get("error") or "").strip().splitlines()
        if err:
            out(f"       first error line: {err[0][:300]}")
    else:
        out(f"  {arm} ({what}): no record (not run).")
out()

if rows:
    out("THE ROWS (rows1196.py)")
    if same:
        out(f"  arm 0 against job 274, file by file: {same.get('equal')} of {same.get('files')} equal bit for bit"
            + ("." if not same.get("differ") else f"; differ (rms of the difference over job 274's): {json.dumps(same['differ'])[:600]}"))
    for arm, row in (rows.get("from_arm0") or {}).items():
        pick = {k: round(v, 5) for k, v in row.items() if k in ("b00", "b12", "b36", "b48", "b49", ".fwd.pt", ".afwd.pt")}
        out(f"  {arm} against arm 0 (rms of the difference over arm 0's; block outputs, then the forward's video and audio): {json.dumps(pick)}")
    out()

verdicts, worst = {}, {}
out("RULE (a) 1: ATTENTION OF BLOCKS 1, 37 AND 49 (the update of norm1's output through attention, to_out and the gate add)")
out("  arm   block  rows      D       A     D / A")
for arm in ARMS:
    r = arms[arm]
    miss, have, top = [], 0, 0.0
    for k in ATT:
        st = r["stages"].get(f"{k:02d}", {}).get("attention")
        if not st:
            continue
        have += 1
        for kind in KINDS:
            d, av = st["D"][kind]["rel"], st["A"][kind]["rel"]
            up = above(d, av)
            top = max(top, ratio(d, av))
            if up:
                miss.append(f"block {k + 1} {kind}")
            out(f"  {arm}  {k + 1:5d}  {kind:5s}  {f4(d)}  {f4(av)}  {ratio(d, av):5.2f}  {'above' if up else 'within'}")
    verdicts[arm] = {"a1": None if have < len(ATT) else not miss, "a1_miss": miss, "a1_read": have}
    worst[arm] = top
out()

out("RULE (a) 2: BLOCKS 30 TO 49, THE WHOLE BLOCK (D / A per kind of row; * above the margin)")
out("  block  " + "  ".join(f"{arm + ' v/a/t':20s}" for arm in ARMS))
counts = {arm: [] for arm in ARMS}
for k in list(BLOCKS) + [49]:
    cells = []
    for arm in ARMS:
        b = arms[arm]["blocks"].get(k)
        if not b:
            cells.append(f"{'-':20s}")
            continue
        parts = []
        for kind in KINDS:
            d, av = b["own"]["D"][kind]["rel"], b["own"]["A"][kind]["rel"]
            up = above(d, av)
            if up and k in BLOCKS:
                counts[arm].append(f"{k + 1} {kind}")
            parts.append(f"{ratio(d, av):4.2f}{'*' if up else ' '}")
        cells.append(f"{' '.join(parts):20s}")
    out(f"  {k + 1:5d}  " + "  ".join(cells) + ("   (block 50: listed, not judged)" if k == 49 else ""))
for arm in ARMS:
    read = [k for k in BLOCKS if k in arms[arm]["blocks"]]
    verdicts[arm]["a2"] = None if len(read) < len(BLOCKS) else not counts[arm]
    verdicts[arm]["a2_miss"] = counts[arm]
    verdicts[arm]["a2_read"] = len(read)
if arms["arm0"]["filled"]:
    out(f"  arm 0's figures of the {len(arms['arm0']['filled'])} blocks not read again here, in (a) 1 too, are task 1190's on job 274's rows, which arm 0's rows equal bit for bit.")
out()

out("RULE (a): THE VERDICT PER ARM")
passing, open_arms = [], []
for arm, what in ARMS.items():
    v, r = verdicts[arm], arms[arm]
    if r["refused"] and not r["rec"]:
        out(f"  {arm}: not runnable on the device; no verdict.")
        continue
    if v["a1"] is False and v["a2"] is None:
        out(f"  {arm} ({what}): MISSES (a) on (a) 1 alone. Attention above the margin: {', '.join(v['a1_miss'])}."
            f" Largest D / A over (a) 1's rows: {worst[arm]:.2f}. ({v['a2_read']} of {len(BLOCKS)} blocks of 30 to 49 read: (a) 2 is not needed.)")
        continue
    if v["a1"] is None or v["a2"] is None:
        open_arms.append(arm)
        out(f"  {arm}: not decided (attention read for {v['a1_read']} of {len(ATT)} blocks, {v['a2_read']} of {len(BLOCKS)} blocks of 30 to 49 read).")
        continue
    ok = v["a1"] and v["a2"]
    if ok and arm != "arm0":
        passing.append(arm)
    out(f"  {arm} ({what}): {'PASSES' if ok else 'MISSES'} (a)."
        + ("" if v["a1"] else f" Attention above the margin: {', '.join(v['a1_miss'])}.")
        + ("" if v["a2"] else f" Blocks of 30 to 49 above the margin on some kind of row: {len({m.split()[0] for m in v['a2_miss']})} of 20"
           f" ({', '.join(sorted({m.split()[0] for m in v['a2_miss']}, key=int))}).")
        + f" Largest D / A over (a) 1's rows: {worst[arm]:.2f}.")
if passing:
    few = [x for x in passing if x in ("arm1", "arm2")]
    pick = min(few, key=lambda x: worst[x]) if few else passing[0]
    out(f"  The fix by RULE.txt: {pick} ({ARMS[pick]}), if (b) and (c) pass.")
elif open_arms:
    out(f"  Not decided yet: {', '.join(open_arms)}.")
else:
    out("  No arm passes (a): no default changes, no clip is rendered, no second round of arms (RULE.txt).")
forced = [x for x in ARMS if (arms[x]["rec"] or {}).get("sdpa_chunks_forced")]
if forced:
    out(f"  By RULE.txt's letter {' and '.join(forced)} as defined (at the tree's SDPA chunk sizes) are not runnable: the kernel refused "
        "them. The figures here are for the same setting at the forced chunk sizes, judged by the same rule.")
out()

f1 = rows.get("forward1") or {}
if f1:
    out("RULE (c): THE WHOLE FORWARD (forward 1's update of the rows against the authors' fp32 reference r3; task 1161's figure)")
    out("  arm      video   audio")
    for name, v in f1.items():
        note = ""
        if name not in ("job274", "arm0") and "arm0" in f1:
            ok = v["video"] <= f1["arm0"]["video"] and v["audio"] <= f1["arm0"]["audio"] + 0.005
            note = "  (c) holds" if ok else "  (c) misses"
        out(f"  {name:7s}  {f4(v['video'])}  {f4(v['audio'])}{note}")
    out("  (c): a passing arm's video figure not above arm 0's, its audio figure not above arm 0's by more than 0.005.")
    out()

ex = (arms["arm0"]["left"] or {}).get("extras") or {}
if ex:
    out("ARM 0'S EXTRA ROWS: THE ATTENTION'S PARTS, EACH GIVEN THE DEVICE'S ROWS BEFORE IT (listed; they decide nothing in (a))")
    out("  q, k: after the projection, the per-head RMS norm and RoPE. sdpa: the attention op's output before to_out, from the")
    out("  device's q and k (the device's v was not kept: its projection error counts here). to_out: to_out and the gate add.")
    out("  block  part             rows      D       A     D / A")
    for key in sorted(ex):
        e = ex[key]
        if "error" in e:
            out(f"  {int(key) + 1:5d}  not read: {e['error'][:300]}")
            continue
        for part in ("q", "k", "sdpa", "to_out", "gate"):
            if part not in e:
                continue
            for kind in KINDS:
                d, av = e[part]["D"][kind]["rel"], e[part]["A"][kind]["rel"]
                out(f"  {int(key) + 1:5d}  {part:15s}  {kind:5s}  {f4(d)}  {f4(av)}  {ratio(d, av):5.2f}")
        if "to_out_dev_gate" in e:
            out(f"  {int(key) + 1:5d}  to_out with the device's gate rows in the fp32 reference (D only): "
                + ", ".join(f"{kind} {f4(e['to_out_dev_gate'][kind]['rel'])}" for kind in KINDS))
        rest = {k: e[k] for k in ("shapes", "dev_bf16_exact", "sd_copies_equal", "res_against_x") if k in e}
        if "gate" in e:
            rest["gate_bf16_exact"] = e["gate"].get("bf16_exact")
        out(f"  {int(key) + 1:5d}  layout: {json.dumps(rest)[:700]}")
    out()

out("NOT CHECKED")
out("  Blocks 2 to 29 of arms 1 to 3 (not read again unless an arm passes); attention's op rows exist for blocks 1, 2, 13, 25,")
out("  37, 49 and 50 only; one clip, one seed, forward 1 only; the arms ran with job 274's switches (every optimization off).")
if a.verdicts:
    Path(a.verdicts).write_text(json.dumps({"verdicts": verdicts, "worst": worst, "passing": passing, "open": open_arms}, indent=1))
text = "\n".join(lines) + "\n"
if a.out:
    tmp = Path(a.out + ".tmp")
    tmp.write_text(text)
    tmp.rename(a.out)
print(text, end="")
