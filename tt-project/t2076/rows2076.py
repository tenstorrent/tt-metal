"""Task 2076: reads of the per-forward sound dumps (signal reads, not a listen).

  rows2076.py <out dir of the device job> <task 1870's dump dir> <save dir>

Arms: control (dense, c0-f00..f05), coarse (c0-f00..f01 on the coarse grid, c1-f00..f03 on the full grid), audio4
(candidate: sound rows held in the coarse forwards, c1-f00..f03 only). xa = [510 voice rows | 810 target rows] x 32,
va = 810 x 32; one target row = 12.5 ms. Convention: next x = x + (sigma_i - sigma_i+1) * v; x0 estimate = x + sigma_i * v.

WRONG word rows: the 810 target rows are [left 405 | right 405], 25 ms a row, not 810 frames of 12.5 ms. The word columns
this script prints are void; words2076.py has the right mapping. The all-rows, input and hand-off reads stand.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

OUT, REF, SAVE = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
VOICE = 510
WORDS = {"make": (504, 526), "carrots": (526, 554), "instantly": (581, 635), "all": (0, 810)}
R = {"arms": {}}
L = []


def say(s=""):
    L.append(s)
    print(s)


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def ld(p):
    return np.load(p).astype(np.float32)


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-9))


def corr(a, b):
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9))


def arm(folder, seq, final, prefix_meta=True):
    """seq: list of file prefixes, one per forward the sound rows were stepped in."""
    f = {"xa": [], "va": [], "names": seq}
    for s in seq:
        xa = ld(folder / f"{s}-xa.npy")
        f["xa"].append(xa[-810:])
        f["voice"] = f.get("voice", xa[:-810]) if len(xa) > 810 else None
        f["va"].append(ld(folder / f"{s}-va.npy"))
    f["final"] = ld(folder / final)[-810:]
    # steps from the data: x_next - x = step * v
    nxt = f["xa"][1:] + [f["final"]]
    f["step"] = [float(((n - x) * v).sum() / (v * v).sum()) for x, v, n in zip(f["xa"], f["va"], nxt)]
    f["step_resid"] = [rel(x + s * v, n) for x, v, n, s in zip(f["xa"], f["va"], nxt, f["step"])]
    sig = np.cumsum(f["step"][::-1])[::-1]
    f["sigma"] = [float(s) for s in sig]
    f["x0"] = [x + s * v for x, v, s in zip(f["xa"], f["va"], f["sigma"])]
    return f


D = OUT / "dump"
A = {}
A["control"] = arm(D / "control", [f"c0-f{i:02d}" for i in range(6)], "c0-final-audio.npy")
A["coarse"] = arm(D / "coarse", ["c0-f00", "c0-f01"] + [f"c1-f{i:02d}" for i in range(4)], "c1-final-audio.npy")
A["t1870"] = arm(REF, [f"f{i:02d}" for i in range(6)], "final-audio.npy")
if (D / "audio4" / "c1-f03-va.npy").exists():
    A["audio4"] = arm(D / "audio4", [f"c1-f{i:02d}" for i in range(4)], "c1-final-audio.npy")

say("== steps and sigmas of the sound rows, from the data (step = <x_next - x, v>/<v, v>; resid = fit error)")
for k, f in A.items():
    say(f"{k:8s} sigma " + " ".join(f"{s:.4f}" for s in f["sigma"]) + "  resid max %.4f" % max(f["step_resid"]))
    R["arms"][k] = {"sigma": f["sigma"], "step": f["step"], "step_resid": f["step_resid"]}

say("\n== metas: errors, notes, levels per forward (t = 1 - sigma per slot)")
for k in ("control", "coarse", "audio4"):
    p = D / k / "meta.json"
    if not p.exists():
        continue
    m = json.loads(p.read_text())
    R["arms"].setdefault(k, {})["candidate"] = m.get("candidate")
    for n, c in enumerate(m.get("denoise") or []):
        say(f"{k} call {n}: first_stage={c.get('first_stage')} forwards={c.get('forwards')} traced={c.get('traced')} "
            f"errors={len(c.get('errors') or [])} notes={(c.get('notes') or [])[:2]} roles={c.get('slot_roles')}")
        for e in (c.get("errors") or [])[:3]:
            say("   error: " + str(e)[:200])
        for lc in c.get("level_calls") or []:
            say(f"   before forward {lc['before_forward']}: t {[round(v, 4) for v in lc['t']]} "
                f"r {None if lc['r'] is None else [round(v, 4) for v in lc['r']]}")
        ck = c.get("checks") or {}
        for kk, vv in list(ck.items())[:6]:
            say(f"   check {kk}: {vv}")
    if m.get("candidate"):
        say(f"{k} candidate: {json.dumps(m['candidate'])[:400]}")

say("\n== (a) inputs of the first forward, control against coarse")
for name in ("c0-start-audio.npy", "c0-f00-xa.npy", "c0-prompt-embeds.npy", "c0-layout-audio_indices.npy",
             "c0-layout-text_indices.npy", "c0-layout-video_indices.npy", "c0-layout-position_ids.npy",
             "c0-layout-token_tags.npy"):
    a, b = D / "control" / name, D / "coarse" / name
    if not (a.exists() and b.exists()):
        say(f"{name}: missing ({a.exists()}, {b.exists()})")
        continue
    x, y = np.load(a), np.load(b)
    same = x.shape == y.shape
    d = float(np.abs(x.astype(np.float64) - y.astype(np.float64)).max()) if same else None
    say(f"{name}: control {x.shape} {sha(x)} | coarse {y.shape} {sha(y)} | max abs diff {d}")
    R.setdefault("inputs", {})[name] = {"control": [list(x.shape), sha(x)], "coarse": [list(y.shape), sha(y)], "max_abs": d}
xc, xk = np.load(D / "control" / "c0-f00-xa.npy"), np.load(D / "coarse" / "c0-f00-xa.npy")
say(f"voice rows max abs diff {float(np.abs(xc[:VOICE].astype(np.float32) - xk[:VOICE].astype(np.float32)).max())}; "
    f"target rows {float(np.abs(xc[VOICE:].astype(np.float32) - xk[VOICE:].astype(np.float32)).max())}")
r0 = np.load(REF / "f00-xa.npy")
say(f"control against task 1870's dump, forward 1 input: voice rows max abs "
    f"{float(np.abs(xc[:VOICE].astype(np.float32) - r0[:VOICE].astype(np.float32)).max())}, target rows "
    f"{float(np.abs(xc[VOICE:].astype(np.float32) - r0[VOICE:].astype(np.float32)).max())}")
for k in ("control", "coarse"):
    try:
        pos, ai, vi = (np.load(D / k / f"c0-layout-{n}.npy") for n in ("position_ids", "audio_indices", "video_indices"))
        pa, pv = pos.reshape(-1, pos.shape[-1])[ai.ravel()], pos.reshape(-1, pos.shape[-1])[vi.ravel()]
        say(f"{k}: positions {pos.shape}; audio rows {pa.shape} min {pa.min(0).tolist()} max {pa.max(0).tolist()} sha {sha(pa)}; "
            f"video rows {pv.shape} min {pv.min(0).tolist()} max {pv.max(0).tolist()}")
        R.setdefault("positions", {})[k] = {"audio_sha": sha(pa), "audio_max": pa.max(0).tolist(),
                                            "video_rows": int(pv.shape[0]), "video_max": pv.max(0).tolist()}
    except Exception as e:  # noqa: BLE001
        say(f"{k}: positions not read: {e}")

say("\n== (b, c) per forward: coarse against control, beside the floor (control against task 1870's dense dump)")
say("fwd | sigma d/c | in rel c-d (floor) | v rel c-d (floor) v cos | x0 corr c-d: make carrots instantly all (floor all)")
rows = []
for i in range(6):
    c, d, t = A["coarse"], A["control"], A["t1870"]
    row = {"forward": i + 1, "sigma_control": d["sigma"][i], "sigma_coarse": c["sigma"][i],
           "in_rel": rel(c["xa"][i], d["xa"][i]), "in_rel_floor": rel(d["xa"][i], t["xa"][i]),
           "v_rel": rel(c["va"][i], d["va"][i]), "v_rel_floor": rel(d["va"][i], t["va"][i]),
           "v_cos": corr(c["va"][i], d["va"][i]),
           "x0_corr": {w: corr(c["x0"][i][a:b], d["x0"][i][a:b]) for w, (a, b) in WORDS.items()},
           "x0_corr_floor": {w: corr(d["x0"][i][a:b], t["x0"][i][a:b]) for w, (a, b) in WORDS.items()},
           "v_rel_words": {w: rel(c["va"][i][a:b], d["va"][i][a:b]) for w, (a, b) in WORDS.items()},
           "v_rel_words_floor": {w: rel(d["va"][i][a:b], t["va"][i][a:b]) for w, (a, b) in WORDS.items()}}
    rows.append(row)
    x0 = row["x0_corr"]
    say(f"{i + 1}   | {row['sigma_control']:.4f}/{row['sigma_coarse']:.4f} | {row['in_rel']:.4f} ({row['in_rel_floor']:.4f}) | "
        f"{row['v_rel']:.4f} ({row['v_rel_floor']:.4f}) {row['v_cos']:.3f} | {x0['make']:.3f} {x0['carrots']:.3f} "
        f"{x0['instantly']:.3f} {x0['all']:.3f} ({row['x0_corr_floor']['all']:.4f})")
R["per_forward"] = rows
say("v rel over the words' frames, coarse-control (floor): " + "; ".join(
    f"fwd {r['forward']} " + " ".join(f"{w} {r['v_rel_words'][w]:.3f} ({r['v_rel_words_floor'][w]:.3f})"
                                       for w in ("make", "carrots", "instantly")) for r in rows))
fin = {w: corr(A["coarse"]["final"][a:b], A["control"]["final"][a:b]) for w, (a, b) in WORDS.items()}
finf = {w: corr(A["control"]["final"][a:b], A["t1870"]["final"][a:b]) for w, (a, b) in WORDS.items()}
say(f"final sound latent corr coarse-control {json.dumps({k: round(v, 3) for k, v in fin.items()})}; "
    f"floor {json.dumps({k: round(v, 4) for k, v in finf.items()})}")
R["final_corr"], R["final_corr_floor"] = fin, finf
early = next((r["forward"] for r in rows if r["v_rel"] > 3 * max(r["v_rel_floor"], 1e-4)), None)
say(f"earliest forward whose predicted sound velocity parts by more than 3x the floor: {early}")
R["earliest_forward"] = early
pf = np.stack([np.linalg.norm(A["coarse"]["va"][i] - A["control"]["va"][i], axis=1)
               / np.maximum(np.linalg.norm(A["control"]["va"][i], axis=1), 1e-9) for i in range(6)])
np.save(SAVE / "v-rel-per-frame-coarse-control.npy", pf.astype(np.float32))
say("per-frame v rel, forward 1: median %.3f, p10 %.3f, p90 %.3f; frames 0-80 %.3f, 81-809 %.3f" % (
    np.median(pf[0]), np.percentile(pf[0], 10), np.percentile(pf[0], 90), pf[0][:81].mean(), pf[0][81:].mean()))

say("\n== when each arm's words are fixed: corr of the x0 estimate at forward i with the arm's own final latent")
for k, f in A.items():
    say(f"{k:8s} " + " | ".join(w + " " + " ".join(f"{corr(x[a:b], f['final'][a:b]):.2f}" for x in f["x0"])
                               for w, (a, b) in WORDS.items()))
    R["arms"][k]["x0_to_final"] = {w: [corr(x[a:b], f["final"][a:b]) for x in f["x0"]] for w, (a, b) in WORDS.items()}

say("\n== (e) the return to the full grid and the sound rows (coarse arm)")
try:
    a, b = ld(D / "coarse" / "c0-final-audio.npy")[-810:], ld(D / "coarse" / "c1-start-audio.npy")[-810:]
    c1 = A["coarse"]["xa"][2]
    say(f"coarse: sound rows out of the coarse stage against into the full stage: max abs {float(np.abs(a - b).max())} "
        f"({sha(a)} / {sha(b)}); against the first full forward's input: max abs {float(np.abs(b - c1).max())}")
    R["handoff"] = {"max_abs_final_to_start": float(np.abs(a - b).max()), "max_abs_start_to_input": float(np.abs(b - c1).max())}
    v0 = ld(D / "coarse" / "c0-f00-xa.npy")[:VOICE]
    v2 = ld(D / "coarse" / "c1-f00-xa.npy")[:VOICE]
    say(f"coarse: voice rows, coarse forward 1 against full forward 1: max abs {float(np.abs(v0 - v2).max())}")
except Exception as e:  # noqa: BLE001
    say(f"hand-off read failed: {e}")
if "audio4" in A:
    try:
        s0, s1 = ld(D / "audio4" / "c0-start-audio.npy")[-810:], ld(D / "audio4" / "c1-start-audio.npy")[-810:]
        say(f"audio4: start noise held over the coarse stage: max abs {float(np.abs(s0 - s1).max())}; against control's "
            f"start: {float(np.abs(s0 - ld(D / 'control' / 'c0-start-audio.npy')[-810:]).max())}")
        fa = {w: corr(A["audio4"]["final"][a:b], A["control"]["final"][a:b]) for w, (a, b) in WORDS.items()}
        say(f"audio4: final sound latent corr with control {json.dumps({k: round(v, 3) for k, v in fa.items()})}")
        R["audio4_final_corr"] = fa
    except Exception as e:  # noqa: BLE001
        say(f"audio4 read failed: {e}")

say("\n== picture rows per forward (d)")
for k in ("control", "coarse", "audio4"):
    xs = sorted((D / k).glob("c*-f*-x.npy"))
    say(f"{k}: " + ", ".join(f"{p.name[:6]} {np.load(p, mmap_mode='r').shape}" for p in xs))
(SAVE / "rows2076.json").write_text(json.dumps(R, indent=1))
(SAVE / "rows2076.txt").write_text("\n".join(L) + "\n")
