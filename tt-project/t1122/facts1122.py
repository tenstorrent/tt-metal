"""facts1122.py: what a clip ran with, copied by script from its job's own records, never typed (update of 23:50 PST 12-01).

Read for a clip <name> of label <label>, job <job>, under /home/smarton/fasth3/data/t1122/out/<label>/:
  renders.jsonl  the clip's record: forwards as they ran (pattern_ran), the request's switches (arm_env), shifts and sigma grids,
                 LoFi ring matmuls, the tree (main's driver names it)
  setup.jsonl    the job's load record: every MINIMAX_H3_/H3_/LTX_/TT_DIT_ switch in its environment, the shifts it loaded with
  run.log        the tree copy pytest ran in (its rootdir line), for records that do not name a tree
Used by post1122.py (index rows), table1122.py and early1122.py. A value no record holds is given as None, never filled in."""
import json
import re
from pathlib import Path

R = Path("/home/smarton/fasth3/data/t1122/out")
# ltx-rt's speed settings that a load switch turns back (the ones run1122.sh sets for a ".d" label). The list only names which
# switches count; whether a clip's job set one is read from that job's load record
BACK = ("MINIMAX_H3_AGMM_MODE", "MINIMAX_H3_QKV_MM_FIDELITY", "MINIMAX_H3_FF_UP_MM_FIDELITY", "MINIMAX_H3_SDPA_MM_FIDELITY",
        "MINIMAX_H3_STEP_CACHE", "MINIMAX_H3_ADALN_PRECOMPUTE", "H3_VAE_DECODER_MM_FIDELITY")
PLUMBING = ("T1122_", "TT_DIT_CACHE_DIR", "MINIMAX_H3_MODEL_PATH", "H3_TRANSFORMER_FILE")  # where files are, how the job is driven
_labels = {}


def _jsonl(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def _label(label):
    if label not in _labels:
        d = R / label
        log = d / "run.log"
        roots = sorted(set(re.findall(r"^rootdir: (\S+)", log.read_text(errors="replace"), re.M))) if log.exists() else []
        _labels[label] = ({r["name"]: r for r in _jsonl(d / "renders.jsonl") if "name" in r},
                          [r for r in _jsonl(d / "setup.jsonl") if r.get("kind") == "load"], roots)
    return _labels[label]


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def facts(row):
    """row: an index row or a clip's marker record. The fields below go into index.jsonl beside it."""
    clips, loads, roots = _label(row.get("label") or "")
    own = clips.get(row["name"], {})
    rec = {**row, **own}
    job = str(rec.get("job"))
    load = next((r for r in reversed(loads) if str(r.get("job")) == job), None) or (loads[-1] if loads and rec.get("job") is None else {})
    sw = load.get("switches")
    # only the driver of tt-metal main names its tree in the clip record (an index row filled earlier says where its tree came from)
    main = own.get("tree") or (row.get("tree") if row.get("tree_from", "clip record") == "clip record" else None)
    tree = main or ", ".join(Path(x).name.removeprefix("tree-") for x in roots) or None
    p = rec.get("pattern_ran") or ""
    load_vs = _num(load.get("video_shift", (load.get("arm") or {}).get("video_shift")))
    load_as = _num(load.get("audio_shift", (load.get("arm") or {}).get("audio_shift")))
    vs, au = _num(rec.get("video_shift")), _num(rec.get("audio_shift"))
    m = re.search(r"tau=([\d.]+), dense_steps=(\d+).*?sinks=(\w+)", rec.get("sol_schedule") or "")
    on = []
    if "s" in p:
        on.append(f"Sol-Attn on {p.count('s')} of {len(p)} forwards" + (f" (tau {m.group(1)}, dense steps {m.group(2)}, sinks {m.group(3)})" if m else ""))
    if "L" in p:
        on.append(f"low-res first {p.count('L')} forwards (latent {rec.get('lowres_latent')})")
    if rec.get("ring_matmul_lofi"):
        on.append("LoFi ring matmuls")
    if main:
        on.append(f"none of ltx-rt's: the tree is {str(main)[:12]}" + "".join(f" ({x})" for x in (rec.get("attention_log") or [])[:1]))
    elif sw is None:
        on.append("load switches: no load record of this job")
    else:
        left = [k for k in BACK if k not in sw]
        if left:
            on.append(f"the tree's default left at load for {len(left)} of {len(BACK)} speed switches: {', '.join(left)}")
    return {
        "tree": tree, "tree_from": "clip record" if main else ("rootdir of the label's run.log" if tree else None),
        "video_shift": vs if vs is not None else load_vs, "audio_shift": au if au is not None else load_as,
        "shift_from": "clip record" if vs is not None else ("job load record" if load_vs is not None else None),
        "load_video_shift": load_vs if load_vs is not None else _num(rec.get("load_video_shift")),
        "video_sigmas": rec.get("video_sigmas"), "audio_sigmas": rec.get("audio_sigmas"),
        "arm_env": rec.get("arm_env"), "load_env": rec.get("load_env"),
        "load_switched_back": None if sw is None else {k: sw[k] for k in BACK if k in sw},
        "load_switches_other": None if sw is None else {k: v for k, v in sw.items() if k not in BACK and not k.startswith(PLUMBING)},
        "speed_defaults": on, "facts_from": "facts1122.py: renders.jsonl, setup.jsonl and run.log of the job's label folder",
    }


def shift_text(f):
    if f.get("video_shift") is None:
        return "not recorded"
    t = f"{f['video_shift']:g}/{f['audio_shift']:g}" if f.get("audio_shift") is not None else f"{f['video_shift']:g}/?"
    if f.get("load_video_shift") not in (None, f["video_shift"]):
        t += f" (set for this request; the job loaded at {f['load_video_shift']:g})"
    return t


def kv(d):
    return "not recorded" if d is None else (", ".join(f"{k}={v}" for k, v in d.items()) or "none")


# serving's per-request switches by job kind (sulphur's ltx_server/h3.py request_env at its release 6c2e4e1e; the same cells as
# drive_t1122.py SERVED_DENSE): the ErosMax file gets the dense-job switch on text jobs only, the Mystic file on 8-forward start-frame jobs too
_SERVED_DENSE = {"v1t": {("text", 6): 6, ("text", 8): 6},
                 "v1tm025": {("image", 8): None, ("text", 8): 6, ("text", 4): 6}}


def served_switches(row):
    """What serving sends with a request of this clip's file, kind, length and forwards (a table row or record of clips/index.jsonl)."""
    label = row["label"].partition(".")[0]
    kind = "text" if row["kind"] == "text" else "image"
    env = {}
    if label == "v1t" and (kind, row["seconds"], row["forwards"]) == ("text", 10, 4):
        env["MINIMAX_H3_LOWRES_STEPS"] = "0"
    cells = _SERVED_DENSE.get(label, {})
    cell = (kind, row["forwards"])
    if cell in cells and (cells[cell] is None or row["seconds"] > cells[cell]):
        env["H3_SOL_DENSE_JOB"] = "1"
    return env


NOT_AS_SERVED = ("not as served: the driver sent {sent} where serving sends {served} for a job of this kind (driver fault, fixed in a888e71e17d0); "
                 "what ran is in the forwards column")


def arm_a_fault(row, arm_env):
    """Empty when an arm a clip of a variant file got serving's own switches; else the text that says it is not as served."""
    served = served_switches(row)
    if dict(arm_env or {}) == served:
        return ""
    return NOT_AS_SERVED.format(sent=kv(arm_env) or "none", served=kv(served) or "none")
