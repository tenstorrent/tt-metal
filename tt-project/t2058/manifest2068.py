"""Task 2068: what a pair manifest must say about one clip's inputs, per-call settings and sound (CPU only, no device).

Used by pair2058.py (new pair folders) and by tt-project/t2068/fixmanifests.py (the earlier folders).
The earlier manifests took `switches` from setup.jsonl, which is the process env at load time, and called it the
arm's settings: wrong for task 2065 (its Sol keys are set per request: row `sol_keys` / `sol`), and the voice case
`vo` was looked up in cases1762t.json (it is in cases2064.json) with the hedgehog pictures named for every picture kind.
Where a record does not prove a value this writes "not recorded".
"""
import hashlib
import json
import re
from pathlib import Path

NR = "not recorded"
VO = Path("/home/smarton/fasth3/data/flash-voice-authors/in/voice")
EX4 = Path("/home/smarton/fasth3/data/exabox/stage-b03u08-1210T085607")
JOBDIR = Path("/home/smarton/fasth3/tt-metal/tt-project/t2058")
SOL_LINE = re.compile(
    r"Sol-Attn \(tau ([\d.]+), dense steps (\d+), dense layers (\d+), (\d+) rows/device, logical (\d+), sink (\d+)\)"
)
SCHEDULE = re.compile(r"(\w+)=(\([^)]*\)|[^,]+)")
KIND_ROLES = {
    "text": [],
    "start picture": [("first", "start picture (anchor, first frame)")],
    "first+last": [("first", "first picture (anchor)"), ("last", "last picture (anchor)")],
    "picture references": [("first", "reference picture 1 (plain reference, no anchor)"), ("last", "reference picture 2 (plain reference, no anchor)")],
    "first+last with a voice": [("first", "first picture (anchor)"), ("last", "last picture (anchor)")],
}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def inputs(case, kind):
    """prompt, pictures and voice the driver bound for a (case, kind): drive2058.py _clip/_refs, job2058.sh."""
    out = {}
    cases_file = JOBDIR / ("cases2064.json" if case == "vo" else "cases1762t.json")
    c = json.loads(cases_file.read_text())[case]
    prompt = c["video_prompt"]
    out["prompt"] = prompt
    out["prompt_sha256"] = hashlib.sha256(prompt.encode()).hexdigest()
    out["prompt_source"] = f"{cases_file} [{case!r}][video_prompt]"
    pics = {}
    d, names = (VO, {"first": "first.png", "last": "last.png"}) if case == "vo" else (EX4, {"first": "ex4-first.png", "last": "ex4-last.png"})
    for key, role in KIND_ROLES[kind]:
        p = d / names[key]
        pics[names[key]] = {"path": str(p), "sha256": sha(p), "role": role}
    out["pictures"] = pics
    if kind == "first+last with a voice":
        p = VO / "voice.wav"
        out["voice"] = {"path": str(p), "sha256": sha(p), "bytes": p.stat().st_size,
                        "role": "sound reference (MiniMaxH3Reference(audio=..)), job2058.sh VOICE=$VO/voice.wav",
                        "recorded_in_cases2064_json": c.get("voice")}
    else:
        out["voice"] = None
    return out


def _sol_line(row, arm_rows):
    for r in [row] + arm_rows:
        for line in r.get("sol_lines") or []:
            m = SOL_LINE.search(line)
            if m:
                return m, line, r.get("name")
    return None, None, None


def effective(row, setup, arm_rows=()):
    """The settings the call ran with, and where each value comes from."""
    sw = (setup or {}).get("switches") or {}
    pins = (setup or {}).get("pins") or {}
    e = {
        "tree_commit": row.get("sha"),
        "stack": row.get("stack"),
        "model": row.get("model"),
        "task": row.get("task"),
        "forwards": row.get("forwards"),
        "sigmas": row.get("sigmas"),
        "job": row.get("job"),
        "pipeline_class": pins.get("pipeline_class"),
        "pipeline_file": pins.get("pipeline_file"),
        "ttnn_file": pins.get("ttnn_file"),
        "weights": {
            "model_path": sw.get("MINIMAX_H3_MODEL_PATH", NR),
            "flash_path": sw.get("MINIMAX_H3_FLASH_PATH", NR),
            "lora_strength": sw.get("MINIMAX_H3_LORA_STRENGTH", NR),
            "dit_cache_dir": sw.get("TT_DIT_CACHE_DIR", NR),
        },
    }
    if row.get("stack") == "his":  # the proxy tree: tt-metal main a1a797985f28 (+ the 5712 switches)
        on = sw.get("MINIMAX_H3_SOL_ATTN") == "1"
        e["sol_on"] = on
        e["sol_source"] = "process env of the job (job2058.sh sets MINIMAX_H3_SOL_* per arm; no per-request keys in this tree) and setup.jsonl sol_config"
        if on:
            e["tau"] = sw.get("MINIMAX_H3_SOL_TAU", NR)
            e["sol_config"] = setup.get("sol_config", NR)
            e["dense_steps"] = e["dense_layers"] = e["dense_blocks"] = e["sinks"] = "not a key of the proxy tree's Sol config"
            e["keep_video_reference_dense"] = sw.get("MINIMAX_H3_SOL_KEEP_REFERENCE_DENSE", "unset (tree default; sol_config above shows its value)")
            e["length_tensor"] = sw.get("MINIMAX_H3_SOL_LENGTH_TENSOR", NR)
        e["tree_note"] = "proxy: tt-metal main a1a797985f28 + tt-inference-server PR 5712 switches; Console deployed identity unverified"
        return e
    sk = row.get("sol_keys")
    if sk is not None:  # task 2065: keys set per request by drive2065.py
        e["sol_on"] = sk.get("H3_SOL_ATTN") == "1"
        e["sol_source"] = "row sol_keys (per-request keys) and row sol (the schedule the tree built); process env at load is not the setting"
        e["request_keys"] = sk
        if row.get("sol"):
            e["schedule_as_built"] = row["sol"]
            kv = dict(SCHEDULE.findall(row["sol"][row["sol"].index("(") + 1 : row["sol"].rindex(")")]))
            e["tau"] = kv.get("tau", NR)
            e["dense_steps"] = kv.get("dense_steps", NR)
            e["dense_layers"] = kv.get("dense_layers", NR)
            e["dense_blocks"] = kv.get("dense_blocks", NR)
            e["sinks"] = kv.get("sinks", NR)
        return e
    # task 2058/2064, our tree 0f426385c2fe: the job env is the arm's setting (job2058.sh), the tree logs a Sol line
    on = sw.get("H3_SOL_ATTN") == "1"
    e["sol_on"] = on
    e["sol_source"] = "process env of the job = the arm's setting (job2058.sh exports H3_SOL_* per arm, nothing per request) and the tree's own Sol-Attn log line"
    if on:
        m, line, src = _sol_line(row, list(arm_rows))
        e["tau"] = sw.get("H3_SOL_TAU", "unset: tree default" if not m else m.group(1))
        e["dense_steps"] = sw.get("H3_SOL_DENSE_STEPS", NR)
        e["dense_layers"] = sw.get("H3_SOL_DENSE_LAYERS", NR)
        e["dense_blocks"] = "unset in the job env (job2058.sh unsets H3_SOL_DENSE_BLOCKS)"
        if m:
            e["tree_log_line"] = {"line": line, "from_row": src, "tau": m.group(1), "dense_steps": m.group(2), "dense_layers": m.group(3),
                                  "rows_per_device": int(m.group(4)), "logical_rows": int(m.group(5)), "sink_field": int(m.group(6))}
            e["tau"], e["dense_steps"], e["dense_layers"] = m.group(1), m.group(2), m.group(3)
        else:
            e["tree_log_line"] = NR
        e["sinks"] = "no key in this tree (H3_SOL_SINKS landed in 11f4a10239ba); the tree's log field 'sink' is in tree_log_line"
    return e


def sound(npy, row, mp4=None):
    """The raw sound array of a clip bound to its arm, and what the playable file carries."""
    out = {"raw_file": str(npy) if npy else NR, "raw_sha256": NR, "shape": row.get("audio_shape"), "sampling_rate": row.get("sampling_rate")}
    if npy and Path(npy).exists():
        out["raw_sha256"] = sha(npy)
        out["raw_bytes"] = Path(npy).stat().st_size
    if mp4 and Path(mp4).exists():
        import av

        with av.open(str(mp4)) as c:
            out["mp4_audio_streams"] = len(c.streams.audio)
    out["note"] = "the mp4 carries an AAC encode of the raw array (pair2058.py write_x264); the raw array is the arm's own sound"
    return out
