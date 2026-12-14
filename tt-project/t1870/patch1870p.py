"""Applies ltx-rt-mac's contract (note 9309bb51d2fda920) to tt-project/t1870/drive1870p.py: exact-string edits."""
from pathlib import Path

P = Path("/home/smarton/fasth3/tt-metal/tt-project/t1870/drive1870p.py")
s = P.read_text()


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:90])
    s = s.replace(old, new)


def before(anchor, block):
    global s
    assert s.count(anchor) == 1, (s.count(anchor), anchor[:90])
    s = s.replace(anchor, block + anchor)


# --- 1. docstring, cap, arms, switches
i = s.index('"""\n\nimport hashlib')
s = r'''"""t1870p rig driver: the bound D and R pair at forward 0 (contract: ltx-rt-mac note 9309bb51d2fda920).

Flash first + last + voice (ref2va), hedgehog seed 42, 243 frames 1344x768, six-forward schedule; a child of
drive1896.py (jobs 259 and 265, whose six-forward ledger stays as it is). The request's one `_denoise` call is
replaced by one call per arm with the same arguments (host rows cloned, keep_prompt=True); each arm runs exactly ONE
transformer forward (forward 0), the velocities are read back and a private exception stops the loop before any
scheduler write. After the last arm the base driver's Stop ends the request: no decode, no clip.

Arms: exactly D (production rows untouched) then R (the authors' rows, R.npy, in the 510 voice rows).
New against the parent: the prompt tensor is read back from every device at the bind (before `_denoise0`, so before
forward 0) with its shapes, dtype, layout, storage, memory config, all device ids and digests, and each distinct copy
is saved as float32 with the round trip to the original bfloat16 bits checked; the text token tags are captured where
the request encodes its prompt (`_encode_request_prompt`), so a reused encode cannot go around the capture; the
request rows, the layout arrays, the sources, the loaded libraries and module files are bound before any forward;
both arms read every device; an arm's inputs are sealed (a file, its sha256 in the ledger line) before its ledger
line, arm R only when everything outside the voice slot equals arm D's. A mandatory read that fails raises before the
forward: no forward, no ledger line, no placeholder in the record.
Every forward is written to the ledger T1870P_LEDGER first; the rig refuses a forward past 2 in total.
Equal hashes with jobs 259 / 265 are a regression cross-check only, never proof of those jobs' prompt bytes.
Rig only: nothing of this goes on ltx-rt. T1870P_SELFTEST=1 + `python drive1870p.py`: the flow with stand-ins, no
device (T1870P_SELFBREAK=1|2|3: a changed prompt, an unreadable buffer, arm R differing: each must be refused).
''' + s[i:]

rep(
    "CAP = 6  # single forwards in total, over every job of this task",
    'CAP = 2  # single forwards in total: the new D and R pair, one forward each\n'
    'CONTRACT = "ltx-rt-mac note 9309bb51d2fda920"\n'
    'K_DIGS = "sha256 per device (original bits)"',
)
rep('FIRST, SECOND = ("D", "sham", "R", "Z"), ("R0", "Z0")', 'FIRST, SECOND = ("D", "R"), ()')
rep('    "MINIMAX_H3_STEP_CACHE": None,\n}', '    "MINIMAX_H3_STEP_CACHE": None,\n    "MINIMAX_H3_PROMPT_REUSE": None,\n}')
rep(
    '''if not ARMS or len(set(ARMS)) != len(ARMS) or not (set(ARMS) <= set(FIRST) or set(ARMS) <= set(SECOND)):
    raise RuntimeError(f"T1870P refused: arms {ARMS}")
if set(ARMS) <= set(FIRST) and ARMS[0] != "D":
    raise RuntimeError("T1870P refused: the first job starts with arm D (the denominator)")
''',
    '''if ARMS != ["D", "R"]:
    raise RuntimeError(f"T1870P refused: arms {ARMS}: exactly D,R (the denominator first)")
''',
)
rep(
    '''d.SWITCHES = sorted(
    k for k in os.environ if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "T1809_", "T1842_", "T1870_", "T1870P_"))
)
''',
    '''# named, non-sensitive variables only: the environment is never listed
d.SWITCHES = (
    "MINIMAX_H3_MODEL_PATH",
    "MINIMAX_H3_FLASH_PATH",
    "MINIMAX_H3_DYNAMIC_LENGTH",
    "MINIMAX_H3_LOWRES_STEPS",
    "MINIMAX_H3_AUDIO_T_SHARD",
    "MINIMAX_H3_WARMUP_SKIP_DECODE_WARM",
    "MINIMAX_H3_STEP_CACHE",
    "MINIMAX_H3_PROMPT_REUSE",
    "H3_SOL_ATTN",
    "LTX_TRACED",
    "T1809_FLASH",
    "T1809_CELL",
    "T1809_MODE",
    "T1809_FORWARDS",
    "T1809_ROOT",
    "T1809_IN",
    "T1809_ARM",
    "T1809_OVR",
    "T1809_DEADLINE",
    "T1809_SHA",
    "T1809_JOB",
    "T1809_CMP",
    "T1842_RUNG",
    "T1842_PROMPT",
    "T1870_BASE",
    "T1870P_OUT",
    "T1870P_ARMS",
    "T1870P_ROWS",
    "T1870P_LEDGER",
    "T1870P_TREE",
    "T1870P_TREE_PARENT",
    "T1870P_OLD_LEDGER",
    "T1870P_SELFTEST",
    "T1870P_SELFBREAK",
)
''',
)
rep(
    '''    "t0": time.time(),
    "saved": set(),
}''',
    '''    "t0": time.time(),
    "saved": set(),
    "encodes": [],
    "prompt": None,
    "bound": None,
    "files": {},
    "seals": {},
}''',
)

# --- 2. helpers of the contract
before(
    "def _used():\n",
    r'''def _must(cond, text):
    """A mandatory read or equality of the contract: when it fails no forward runs and nothing stands in for it."""
    if not cond:
        ST["notes"].append(f"refused: {text}")
        raise RuntimeError(f"T1870P refused before the forward: {text}")


def _raw(p):
    """A host tensor's original bits as numpy (bfloat16 as int16)."""
    p = p.detach().cpu().contiguous()
    return np.ascontiguousarray((p.view(torch.int16) if p.dtype == torch.bfloat16 else p).numpy())


def _stored(p, raw):
    """The array a copy is stored as (bfloat16 as float32) and whether it returns the original bits."""
    p = p.detach().cpu().contiguous()
    if p.dtype != torch.bfloat16:
        return raw, True
    f32 = np.ascontiguousarray(p.float().numpy())
    back = torch.from_numpy(f32).to(torch.bfloat16).view(torch.int16).numpy()
    return f32, bool(np.array_equal(raw, back))


def _facts(t):
    """What binds a tensor as consumed: logical and padded shape, dtype, layout, storage and memory config."""
    if isinstance(t, torch.Tensor):
        return {"host": True, "shape": [int(v) for v in t.shape], "dtype": str(t.dtype)}
    mc = t.memory_config()
    sharded = mc.is_sharded
    return {
        "host": False,
        "shape": [int(v) for v in t.shape],
        "padded_shape": [int(v) for v in t.padded_shape],
        "dtype": str(t.dtype),
        "layout": str(t.layout),
        "storage_type": str(t.storage_type()),
        "allocated": bool(t.is_allocated()),
        "memory_layout": str(mc.memory_layout),
        "buffer_type": str(mc.buffer_type),
        "shard_spec": str(mc.shard_spec),
        "sharded": bool(sharded() if callable(sharded) else sharded),
        "memory_config": str(mc),
    }


def _mesh_ids(pipe):
    mesh = getattr(pipe, "mesh_device", None)
    return None if mesh is None else [int(v) for v in mesh.get_device_ids()]


def _savef(name, array):
    """Saves an array and binds the file: its sha256, the sha256 of the array bytes, shape and dtype."""
    _save(name, array)
    out = {
        "file": name,
        "file_sha256": _fsha(OUT / name),
        "sha256": _sha(array),
        "shape": [int(v) for v in array.shape],
        "dtype": str(array.dtype),
    }
    ST["files"][name] = out
    return out


def _copies(prefix, tensor, save=True):
    """Every device's copy of a tensor: a digest of the original bits per device (mesh order), and each DISTINCT
    copy stored (bfloat16 as float32, the round trip to the original bits checked)."""
    parts = _parts(tensor)
    digs, distinct, ok = [], {}, True
    for p in parts:
        raw = _raw(p)
        dig = _sha(raw)
        if dig not in distinct:
            arr, rt = _stored(p, raw)
            ok = ok and rt
            distinct[dig] = {
                "variant": len(distinct),
                "read dtype": str(p.dtype),
                "read shape": [int(v) for v in p.shape],
                "sha256 of the stored array": _sha(arr),
                "stored dtype": str(arr.dtype),
            }
            if save:
                distinct[dig]["file"] = _savef(f"{prefix}-v{distinct[dig]['variant']}.npy", arr)
        digs.append(dig)
    return {
        "facts": _facts(tensor),
        "devices": len(parts),
        K_DIGS: digs,
        "variant per device": [distinct[g]["variant"] for g in digs],
        "distinct": distinct,
        "stored copies return the original bits": ok,
    }


def _argrec(k, v):
    """A denoise argument for the record: a value, a tensor bound with its copies, or what it is."""
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if _is_dev(v):
        return _copies(f"denoise-{k}", v)
    if isinstance(v, (list, tuple, dict)):
        return {"type": type(v).__name__, "len": len(v), "repr": repr(v)[:2000]}
    return f"<{type(v).__name__}>"


''',
)
rep(
    '''def _ledger(arm):
    with open(LEDGER, "a") as f:
        f.write(f"{int(time.time())} {os.environ.get('T1809_JOB', '?')} {arm}\\n")''',
    '''def _ledger(arm, seal):
    with open(LEDGER, "a") as f:
        f.write(f"{int(time.time())} {os.environ.get('T1809_JOB', '?')} {arm} {seal}\\n")''',
)

# --- 3. the encode capture and the bind at the driver boundary
before(
    "_denoise0 = MiniMaxH3FlashPipeline._denoise\n",
    r'''_encode0 = MiniMaxH3FlashPipeline._encode_request_prompt


def _encode1870p(self, *args, **kw):
    """Captures the prompt tensor and the text token tags where the request gets them, so a reused encode cannot go
    around the capture. The prompt text is never written: only its sha256."""
    info = {"at_s": round(time.time() - ST["t0"], 2), "warming": bool(getattr(self, "_warming", False))}
    try:
        a = inspect.signature(_encode0).bind(self, *args, **kw).arguments
        info["flavor"] = str(a.get("flavor"))
        info["prompt text sha256 (utf-8; the text is not written)"] = hashlib.sha256(
            str(a.get("prompt")).encode()
        ).hexdigest()
        info["keyframes"], info["references"] = len(a.get("keyframes") or ()), len(a.get("references") or ())
        info["MINIMAX_H3_PROMPT_REUSE"] = os.environ.get("MINIMAX_H3_PROMPT_REUSE")
        store = getattr(self, "_prompt_reuse", None)
        info["kept encodes before the call"] = None if store is None else len(store)
        if store is not None and not SELF:
            key = pm.prompt_reuse_key(a.get("flavor"), a.get("prompt"), a.get("keyframes"), a.get("references", ()))
            info["key seen before"] = bool(key in store)
            info["a kept host copy is uploaded instead of a new encode"] = bool(store.get(key) is not None)
    except Exception as e:  # noqa: BLE001 - the bind refuses a record with an error
        info["error"] = _err(e)
    out = _encode0(self, *args, **kw)
    embeds, tags = out
    ST["encodes"].append({"info": info, "embeds": embeds, "tags": tags.detach().clone()})
    return out


MiniMaxH3FlashPipeline._encode_request_prompt = _encode1870p


def _bind(pipe, a, layout, video0, audio0, req):
    """The contract's bind at the driver boundary, before `_denoise0` and so before forward 0: every shared input is
    read, hashed and saved. A read that fails raises here: no forward, no ledger line."""
    encs = ST["encodes"]
    _must(len(encs) == 1, f"{len(encs)} prompt encodes captured, exactly 1 wanted")
    enc = encs[0]
    _must("error" not in enc["info"], f"the encode record failed: {enc['info'].get('error')}")
    prompt = a["prompt_embeds"]
    _must(prompt is enc["embeds"], "the denoise's prompt tensor is not the object the request's encode returned")
    ids = _mesh_ids(pipe)
    _must(SELF or (ids is not None and len(ids) == 32 and len(set(ids)) == 32), f"device ids {ids}: 32 wanted")
    rec = _copies("prompt-embeds", prompt)
    _must(rec["stored copies return the original bits"], "a stored prompt copy does not return the original bits")
    if not SELF:
        _must(rec["devices"] == 32, f"{rec['devices']} device copies of the prompt, 32 wanted")
        _must(rec["facts"]["allocated"], "the prompt tensor is not allocated at the bind")
        _must(
            "BFLOAT16" in rec["facts"]["dtype"].upper()
            and all(v["read dtype"] == "torch.bfloat16" for v in rec["distinct"].values()),
            f"the prompt is not consumed and read as bfloat16: {rec['facts']['dtype']}",
        )
    rec["device ids (mesh order)"] = ids
    rec["sha256 by device id"] = None if ids is None else {str(i): g for i, g in zip(ids, rec[K_DIGS])}
    rec["encode"] = enc["info"]
    rec["cast state"] = (
        "bfloat16 on the devices as the request's encode returned it; stored copies are float32 of the same bits"
    )
    rec["text token tags"] = _savef("text-token-tags.npy", _np(enc["tags"]))
    ST["prompt"] = rec
    req["denoise_args"]["prompt_embeds"] = "bound: see `prompt` (read back from every device, each distinct copy saved)"
    lay = {
        "type": type(layout).__name__,
        "sequence_length": int(layout.sequence_length),
        "num_condition_video_rows": int(layout.num_condition_video_rows),
        "num_condition_audio_rows": int(layout.num_condition_audio_rows),
        "digest": layout.digest().hex(),
    }
    for k in ("position_ids", "token_tags", "video_indices", "audio_indices", "text_indices"):
        v = getattr(layout, k)
        lay[k] = None if v is None else _savef(f"layout-{k}.npy", _np(v))
    _must(lay["token_tags"] and lay["position_ids"], "the layout has no token tags or position ids")
    try:
        at_text = _np(layout.token_tags)[_np(layout.text_indices).reshape(-1)]
        lay["token tags at the text indices equal the encode's text token tags"] = bool(
            np.array_equal(at_text.reshape(-1), _np(enc["tags"]).reshape(-1))
        )
    except Exception as e:  # noqa: BLE001 - a reading aid, the arrays themselves are saved
        lay["token tags at the text indices equal the encode's text token tags"] = _err(e)
    bound = {
        "request rows": {
            "video": _copies("request-video-rows", video0),
            "audio": _copies("request-audio-rows", audio0),
        },
        "layout": lay,
        "sources": _sources(),
        "libraries": _libs(),
        "identities": _identities(),
        "inputs": _inputs(),
    }
    _must("error" not in bound["libraries"], f"loaded libraries: {bound['libraries'].get('error')}")
    _must("error" not in bound["identities"], f"identities: {bound['identities'].get('error')}")
    if not SELF:
        _must(bound["libraries"], "no loaded library of the build was found")
        _must(bound["sources"]["drive1896.py"], "the parent driver is not beside this driver")
        _must(bound["sources"]["count"] > 0, "no loaded module file of the tree was found")
        bad = [k for k, v in bound["inputs"].items() if len(str(v)) != 64]
        _must(not bad, f"input files without a hash: {bad}")
    ST["bound"] = bound


''',
)
rep(
    '''        "denoise_args": {
            k: (v if v is None or isinstance(v, (bool, int, float, str)) else f"<{type(v).__name__}>")
            for k, v in a.items()
            if k not in ("self", "video_rows", "audio_rows")
        },''',
    '''        "denoise_args": {
            k: _argrec(k, v)
            for k, v in a.items()
            if k not in ("self", "video_rows", "audio_rows", "prompt_embeds")
        },''',
)
rep(
    '''        raise RuntimeError(f"T1870P refused: not the control's layout: {req}")
    d_rows = audio0[:VOICE].clone()
''',
    '''        raise RuntimeError(f"T1870P refused: not the control's layout: {req}")
    _bind(self, a, layout, video0, audio0, req)
    d_rows = audio0[:VOICE].clone()
''',
)
rep(
    '''        ST["order"].append(arm)
        _save(f"{arm}-voice-fed.npy", _np(audio[:VOICE].float()))''',
    '''        ST["order"].append(arm)
        _must(rec["fed rows outside the voice slot equal the request's"], f"arm {arm}: fed rows differ outside the voice")
        again = _copies("prompt-embeds", a["prompt_embeds"], save=False)
        _must(
            again[K_DIGS] == ST["prompt"][K_DIGS] and again["facts"] == ST["prompt"]["facts"],
            f"arm {arm}: the prompt on the devices at the arm's start is not the bound one",
        )
        rec["prompt at the arm's start equals the bound prompt on every device"] = True
        _save(f"{arm}-voice-fed.npy", _np(audio[:VOICE].float()))''',
)
rep(
    '''"forwards": 0, "video": video, "audio": audio, "first": n == 0}''',
    '''"forwards": 0, "video": video, "audio": audio, "first": n == 0}
        live["prompt"] = a["prompt_embeds"]''',
)
rep(
    '''            break
    raise d.Stop()''',
    '''            break
    for e in ST["encodes"]:  # no device tensor is held past the request
        e["embeds"] = None
    raise d.Stop()''',
)

# --- 4. reads before the forward: every device for both arms, no placeholder
rep(
    '''        rec["files"].append(_save(f"{arm}-in-a.npy", ta))
        if first:
            rec["files"].append(_save(f"{arm}-in-v.npy", tv))''',
    '''        rec["files"].append(_save(f"{arm}-in-a.npy", ta))
        rec["files"].append(_save(f"{arm}-in-v.npy", tv))''',
)
rep("                info, last = _dev_info(v, full=first or not big)\n", "                info, last = _dev_info(v)  # every device, both arms\n")
rep(
    '''        except Exception as e:  # noqa: BLE001
            args[k] = f"<read failed: {_err(e)}>"
            rec["errors"].append(f"forward argument {k}: {_err(e)}")''',
    '''        except Exception as e:  # noqa: BLE001 - no placeholder: the error entry stops the arm at its seal
            rec["errors"].append(f"forward argument {k}: {_err(e)}")''',
)
rep(
    "            info, last = _dev_info(seg, full=j == len(pend) - 1 or not big)  # a big segment: first + last device\n",
    "            info, last = _dev_info(seg)  # every device, both arms\n",
)
rep("            big = int(np.prod([int(x) for x in seg.shape])) > 4_000_000\n", "")

# --- 5. the seal before the ledger line
before(
    "_forward0 = MiniMaxH3Transformer3DModel.forward\n",
    r'''def _seal(tr, live, kw):
    """Seals an arm's inputs before its ledger line: no failed read, the prompt still the bound bits, every consumed
    tensor bound (saved once), arm R equal to arm D outside the voice slot. Raises: then no forward and no line."""
    rec, pipe, arm, first = live["rec"], live["pipe"], live["arm"], live["first"]
    _must(not rec["errors"], f"arm {arm}: a read before the forward failed: {rec['errors'][:3]}")
    _must(rec.get("levels"), f"arm {arm}: no t / r level was recorded before the forward")
    prompt = live["prompt"]
    if isinstance(prompt, torch.Tensor) or prompt.is_allocated():
        now = _copies("prompt-embeds", prompt, save=False)
        _must(now[K_DIGS] == ST["prompt"][K_DIGS], f"arm {arm}: the prompt at the forward is not the bound one")
        rec["prompt at the forward"] = "read again on every device: the bound bits"
    else:
        rec["prompt at the forward"] = "released by the pipeline before the forward; read again at the arm's start"
    cons = {}
    for k, v in kw.items():
        if _is_dev(v):
            c = _copies(f"arg-{k}", v, save=first)
            _must(c["stored copies return the original bits"], f"arm {arm}: argument {k} does not store exactly")
            cons[k] = c
        else:
            cons[k] = v if v is None or isinstance(v, (bool, int, float, str)) else f"<{type(v).__name__}>"
    rec["forward arguments bound"] = cons
    bufs = {}
    for name in ("_tt_cond_video_short", "_tt_cond_video"):
        val = getattr(getattr(pipe, name, None), "value", None)
        bufs[name] = None if val is None else _copies(f"cond{name[8:].replace('_', '-')}", val, save=first)
    rec["condition video buffers bound"] = bufs
    voice = _copies(f"{arm}-cond-audio", pipe._tt_cond_audio.value)
    rec["voice buffer bound"] = voice
    segs = rec.get(K_SEGS) or []
    _must(len(segs) == 3, f"arm {arm}: {len(segs)} prefix segments, 3 wanted")
    pair = lambda c: None if c is None else ([c["facts"], c[K_DIGS]] if isinstance(c, dict) else c)  # noqa: E731
    shared = {
        "prompt": ST["prompt"][K_DIGS],
        "text token tags": ST["prompt"]["text token tags"]["sha256"],
        "request rows": {k: v[K_DIGS] for k, v in ST["bound"]["request rows"].items()},
        "layout digest": ST["bound"]["layout"]["digest"],
        "fed endpoint rows": rec["endpoint rows fed after the bfloat16 cast sha256"],
        "forward arguments": {k: pair(c) for k, c in cons.items()},
        "forward arguments, the parent's digests": rec["forward arguments"],
        "condition video buffers": {k: pair(c) for k, c in bufs.items()},
        "target rows in": [rec.get("target video rows in: sha256"), rec.get("target audio rows in: sha256")],
        "prefix segments 0 and 1": segs[:2],
        "t and r": {k: rec["levels"][-1].get(k) for k in ("t", "r")},
    }
    _must(all(shared["target rows in"]), f"arm {arm}: target rows in were not read")
    if not first:
        ref = ST["seals"][ARMS[0]]["shared"]
        diff = [k for k in shared if shared[k] != ref.get(k)]
        _must(not diff, f"arm {arm}: inputs outside the voice slot differ from arm {ARMS[0]}'s: {diff}")
        rec["inputs outside the voice slot equal the first arm's"] = True
        rec["layout record equals the first arm's"] = bool(rec.get("layout") == ST["arms"][ARMS[0]].get("layout"))
    seal = {
        "contract": CONTRACT,
        "arm": arm,
        "job": os.environ.get("T1809_JOB"),
        "tree": os.environ.get("T1870P_TREE"),
        "device ids (mesh order)": ST["prompt"]["device ids (mesh order)"],
        "shared": shared,
        "voice": {
            "fed (host float32) sha256": rec["voice rows fed sha256 (host float32)"],
            "fed after the bfloat16 cast sha256": rec["voice rows fed after the bfloat16 cast sha256"],
            "consumed (device, as float32) sha256": rec["consumed voice rows sha256 (device, as float32)"],
            "buffer": pair(voice),
            "projection per device (first 510 rows)": rec.get("voice projection rows sha256 per device (first 510)"),
            "prefix segment 2": segs[2],
        },
        "bound files (sha256 of each file)": {n: f["file_sha256"] for n, f in sorted(ST["files"].items())},
        "arm files (sha256 of each file)": {n: _fsha(OUT / n) for n in sorted(set(rec["files"]))},
        "sources sha256": hashlib.sha256(
            json.dumps(ST["bound"]["sources"], sort_keys=True, default=str).encode()
        ).hexdigest(),
        "libraries": ST["bound"]["libraries"],
    }
    text = json.dumps(seal, sort_keys=True, indent=1, default=str)
    name = f"{arm}-inputs-seal.json"
    tmp = OUT / (name + ".tmp")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, OUT / name)
    sha = _fsha(OUT / name)
    ST["seals"][arm] = {"file": name, "sha256": sha, "shared": shared}
    rec["inputs seal"] = {"file": name, "sha256": sha, "in the ledger line": True}
    return sha


''',
)
rep(
    '''        raise RuntimeError("T1870P refused: a forward that is not an arm's one forward (or past 6 in total)")
    rec = live["rec"]
    t0 = time.time()
    _before(self, live, kw)
    _ledger(live["arm"])''',
    '''        raise RuntimeError("T1870P refused: a forward that is not an arm's one forward (or past 2 in total)")
    rec = live["rec"]
    t0 = time.time()
    _before(self, live, kw)
    _ledger(live["arm"], _seal(self, live, kw))  # the seal raises before any ledger line''',
)

# --- 6. sources
before(
    "def _inputs():\n",
    r'''def _sources():
    """sha256 of this driver, its parent, the base driver, the wrapper, and of every loaded module file under the
    tree and the build: the driver and model source as this process imported them."""
    here = Path(__file__).resolve()
    out = {"driver": {"path": str(here), "sha256": _fsha(here)}, "base driver": {"path": BASE_FILE, "sha256": _fsha(BASE_FILE)}}
    for n in ("drive1896.py", "arm1870p.sh"):
        p = here.parent / n
        out[n] = {"path": str(p), "sha256": _fsha(p)} if p.is_file() else None
    roots = [os.environ.get(k) for k in ("TT_METAL_KERNEL_PATH", "TT_METAL_HOME")]
    roots = [str(Path(r).resolve()) + os.sep for r in roots if r]
    mods = {}
    for name, m in sorted(list(sys.modules.items())):
        f = getattr(m, "__file__", None)
        if f and roots and str(Path(f).resolve()).startswith(tuple(roots)) and os.path.isfile(f):
            mods[name] = {"path": f, "sha256": _fsha(f)}
    out["loaded modules under the tree and the build"] = mods
    out["count"] = len(mods)
    out["tree commit"], out["tree parent commit"] = os.environ.get("T1870P_TREE"), os.environ.get("T1870P_TREE_PARENT")
    return out


''',
)

# --- 7. the record
rep(
    '''        "what": "t1870p voice-row substitution control, one forward per arm at forward 0; no verdict in this file",''',
    '''        "what": "t1870p: the bound D and R pair, one forward each at forward 0; no verdict in this file",
        "contract": CONTRACT,
        "reading": "equal hashes with jobs 259 / 265 are a regression cross-check, never proof of their prompt bytes",
        "old ledger (kept as it is)": os.environ.get("T1870P_OLD_LEDGER"),
        "prompt": ST["prompt"],
        "bound": ST["bound"],
        "files": ST["files"],
        "seals": {k: {"file": v["file"], "sha256": v["sha256"]} for k, v in ST["seals"].items()},
        "encodes": [e["info"] for e in ST["encodes"]],''',
)
rep(
    '''        meta["inputs_sha256"] = _inputs()
        meta["loaded_libraries"] = _libs()
        meta["identities"] = _identities()''',
    '''        meta["inputs_sha256"] = _inputs()
        meta["loaded_libraries"] = _libs()
        meta["identities"] = _identities()
        try:
            meta["loaded modules at the end equal the bound sources"] = bool(
                ST["bound"] and _sources() == ST["bound"]["sources"]
            )
        except Exception as e:  # noqa: BLE001
            meta["loaded modules at the end equal the bound sources"] = _err(e)''',
)

# --- 8. the self-test: a stand-in encode and prompt, the layout arrays, three break modes
rep("    global _denoise0, _forward0, _tsr0\n    bf = torch.bfloat16\n", '''    global _denoise0, _forward0, _tsr0, _encode0
    bf = torch.bfloat16
    brk = os.environ.get("T1870P_SELFBREAK", "")
''')
rep(
    '''        self._timestep_rows(torch.tensor([0.0, 0.0, 0.999, 1.0]), torch.tensor([0.017, 0.066, 0.999, 1.0]))
        tv = torch.zeros(4000, CH_V)
        tv[: video_rows.shape[0] - ENDPOINT] = video_rows[ENDPOINT:]''',
    '''        self._timestep_rows(torch.tensor([0.0, 0.0, 0.999, 1.0]), torch.tensor([0.017, 0.066, 0.999, 1.0]))
        tv = torch.zeros(4000, CH_V)
        tv[: video_rows.shape[0] - ENDPOINT] = video_rows[ENDPOINT:]
        if brk == "1":  # the prompt changes after the bind: the seal must refuse the forward
            bits = prompt_embeds.view(torch.int16)
            bits[0, 0, 0] = bits[0, 0, 0] ^ 1
        if brk == "2":  # a buffer that cannot be read: no forward, no placeholder
            self._tt_cond_video_short = SimpleNamespace(value=object())
        if brk == "3" and ST["live"]["arm"] != "D":  # arm R with another shared input: refused after D's forward
            tv[3999, 0] += 1.0''',
)
rep(
    '''        _denoise = _denoise1870p
        _timestep_rows = _tsr1870p

    _denoise0, _forward0, _tsr0 = fake_denoise, fake_forward, (lambda self, t, e: None)''',
    '''        _denoise = _denoise1870p
        _timestep_rows = _tsr1870p
        _encode_request_prompt = _encode1870p
        _prompt_reuse = {}

    def fake_encode(self, flavor, prompt, keyframes, references=()):
        return torch.randn(1, 64, 16, generator=torch.Generator().manual_seed(2)).to(bf), tags.clone()

    _denoise0, _forward0, _tsr0, _encode0 = fake_denoise, fake_forward, (lambda self, t, e: None), fake_encode''',
)
rep(
    '''        video_indices=torch.arange(nv),
        audio_indices=torch.arange(nv, nv + na),
    )
    try:
        sch = [SimpleNamespace(step_coefficient=lambda i: 1.0) for _ in range(2)]
        Pipe()._denoise(Tr(), layout, None, video, audio, sch[0], sch[1], num_latent_frames=31)
    except d.Stop:
        pass
''',
    '''        video_indices=torch.arange(nv),
        audio_indices=torch.arange(nv, nv + na),
        text_indices=torch.arange(nv + na, nv + na + 64),
        token_tags=torch.arange(nv + na + 64) % 7,
        position_ids=torch.zeros(nv + na + 64, 3, dtype=torch.long),
        digest=lambda: bytes(32),
    )
    tags = layout.token_tags[layout.text_indices]
    want = {"1": 0, "2": 0, "3": 1}
    try:
        sch = [SimpleNamespace(step_coefficient=lambda i: 1.0) for _ in range(2)]
        pipe = Pipe()
        prompt, _ = pipe._encode_request_prompt("ref2va", "a stand-in prompt", [], [])
        pipe._denoise(Tr(), layout, prompt, video, audio, sch[0], sch[1], num_latent_frames=31)
    except d.Stop:
        pass
    except RuntimeError as e:
        if not brk:
            raise
        ok = "refused before the forward" in str(e) and _used() == want.get(brk)
        print("SELFBREAK", brk, json.dumps({"ok": ok, "ledger": _used(), "want": want.get(brk), "refusal": str(e)[:260]}))
        sys.exit(0 if ok else 1)
    if brk:
        print("SELFBREAK", brk, json.dumps({"ok": False, "ledger": _used(), "refusal": None}))
        sys.exit(1)
''',
)
rep(
    '''                "notes": meta["notes"],
                "errors": {a: r["errors"] for a, r in meta["arms"].items()},''',
    '''                "notes": meta["notes"],
                "errors": {a: r["errors"] for a, r in meta["arms"].items()},
                "prompt": [meta["prompt"]["devices"], meta["prompt"]["stored copies return the original bits"]],
                "seals": meta["seals"],
                "files": len(meta["files"]),
                "ledger lines": meta.get("ledger"),''',
)
P.write_text(s)
print("patched", len(s.splitlines()), "lines")
