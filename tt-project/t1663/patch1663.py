#!/usr/bin/env python3
"""patch1663.py: writes tt-project/t1663/drive1663.py, the device driver of task 1663.

    cd /home/smarton/fasth3/tt-metal && python3 -I tt-project/t1663/patch1663.py

Sources (read only): tt-project/t1524/drive_t1524.py (the base: arms, noise, anchors, decode hook) and
tt-project/t1588/drive_flash1588.py (stop path, resumable leaf writer, gate fixture and test body). Every replacement
asserts that its old text occurs exactly once; the blocks of the 1588 driver are found by marker lines.
Edits, in order: a) job j2 runs arm lxr-fl only; b) stop path; c) no sheet picture needed; d) leaf writer, on by
default; e) a transformer cache miss converts and writes, and that job renders nothing; f) tensor dumps (text-state.pt,
xNN.pt, vNN.pt); g) an arm skipped for time ends the job as stopped; h) gate fixture and test body; i) names and paths.
"""
import re
from pathlib import Path

H = Path(__file__).resolve().parent
P = H.parent
t = (P / "t1524" / "drive_t1524.py").read_text()
f88 = (P / "t1588" / "drive_flash1588.py").read_text()


def sub(text, old, new, what):
    n = text.count(old)
    assert n == 1, f"{what}: the old text occurs {n} times, not once"
    return text.replace(old, new)


def block(text, first, last, what, prefix=False):
    """The lines from the one equal to `first` through the one equal to `last` (prefix: starting with `last`)."""
    lines = text.split("\n")
    a = [i for i, line in enumerate(lines) if line == first]
    b = [i for i, line in enumerate(lines) if (line.startswith(last) if prefix else line == last)]
    assert len(a) == 1 and len(b) == 1 and a[0] < b[0], f"{what}: the markers occur {len(a)} and {len(b)} times"
    return "\n".join(lines[a[0]:b[0] + 1]) + "\n"


def to1663(text):
    for old in ("T1588", "T1205"):
        text = text.replace(old, "T1663")
    for old in ("t1588", "t1205"):
        text = text.replace(old, "t1663")
    return text


# a) job j2: arm lxr-fl only
t = sub(t, 'arms=(("lxr-rfl", "rfl", 120), ("lxr-fl", "fl", 100), ("lxr-rf", "rf", 100))', 'arms=(("lxr-fl", "fl", 130),)', "a: arms of j2")

# b) the stop path of the 1588 driver in place of the SIGTERM handler
stop = block(f88, "import _thread  # noqa: E402", "threading.Thread(target=_watch_stop_file", "b: stop path", prefix=True)
stop = sub(stop, "        DEADLINE = 0.0\n",
           "        DEADLINE = 1.0  # t1663: 0 means `no deadline` in this driver; 1.0 leaves no time at every deadline check\n",
           "b: the deadline after a stop")
STOP_HEAD = '''# Stop path (task 1663: the block of task 1588's drive_flash1588.py, proven on a galaxy by task 1639). A stop must
# end in the device close of the fixture's teardown, never in a kill: the handlers are set at import and only record
# until the test body arms them; the first stop also collapses the deadline; the job body's stop file is read by a
# thread and handed to the main thread without a kernel signal; SIGUSR1 dumps every thread's stack to the log.
_Term = KeyboardInterrupt
'''
t = sub(t, 'class _Term(KeyboardInterrupt):\n    pass\n\n\ndef _term(signum, frame):\n    raise _Term(f"signal {signum}")\n',
        STOP_HEAD + stop, "b: _Term and _term")
assert t.index("\nROOT = ") < t.index("_Term = KeyboardInterrupt") and t.index("\nDEADLINE = ") < t.index("_Term = KeyboardInterrupt")

# c) the sheet picture is opened only by an arm that has one; it is not a required file
t = sub(t, '    first, last, sheet = (Image.open(EX / n).convert("RGB") for n in ("first.jpg", "last.jpg", "sheet.jpg"))\n',
        '    first, last = (Image.open(EX / n).convert("RGB") for n in ("first.jpg", "last.jpg"))\n'
        '    sheet = Image.open(EX / "sheet.jpg").convert("RGB") if "r" in layout else None\n', "c: the pictures of an arm")
t = sub(t, '("first.jpg", "last.jpg", "sheet.jpg", "prompt.txt")', '("first.jpg", "last.jpg", "prompt.txt")', "c: required files")

# d) the resumable leaf writer of the 1588 driver, after _append; on unless T1663_BUILD=0
leaf = block(f88, 'BUILD = os.environ.get("T1588_BUILD") == "1"', "    cache._publish_cache = _publish_resumable", "d: leaf writer")
leaf = sub(leaf, 'BUILD = os.environ.get("T1588_BUILD") == "1"', 'BUILD = os.environ.get("T1663_BUILD", "1") != "0"', "d: BUILD")
LEAF_HEAD = '''# Task 1663 (the block of task 1588's drive_flash1588.py, task 1467's resumable leaf writer). T1663_BUILD (on unless
# it is 0), for a lane whose weight cache has no transformer leaf: a missing leaf is converted and written here instead
# of refused. Each tensor goes to <leaf>.t1663-staging by a rename, a tensor already there is kept, and the write stops
# before the job's deadline (T1663_DEADLINE must be set), so the job ends by itself; the next job converts the weights
# again and goes on. The manifest and the leaf's rename are the tree's.
cache = pm.cache
'''
APPEND = ('def _append(name, rec):\n    _out().mkdir(parents=True, exist_ok=True)\n    with open(_out() / name, "a") as f:\n'
          '        f.write(json.dumps({"t": time.strftime("%F %T"), "job": JOB, "broker_job": BROKER_JOB, **rec}) + "\\n")\n')
t = sub(t, APPEND, APPEND + "\n\n" + LEAF_HEAD + leaf, "d: after _append")

# e) the load guard: under BUILD a miss converts and the tree's load writes the leaf; that job renders nothing
t = sub(t, '            _append("setup.jsonl", {"kind": "transformer cache miss", **entry})\n            raise RuntimeError(',
        '            _append("setup.jsonl", {"kind": "transformer cache miss", **entry})\n'
        '            if BUILD:  # t1663: convert; load_model then writes the leaf through the resumable writer\n'
        '                return get0()\n'
        '            raise RuntimeError(', "e: get")
t = sub(t, '        kw["get_torch_state_dict"], kw["create_cache"] = get, False\n',
        '        kw["get_torch_state_dict"] = get\n        if not BUILD:\n            kw["create_cache"] = False\n', "e: create_cache")
WRONG = '''        raise RuntimeError(f"T1524 the loaded pipeline is not {job['model']}: {wrong}")\n'''
t = sub(t, WRONG, WRONG + '''    built = [c["subfolder"] for c in cached if c.get("cache") == "miss"]
    if built:  # t1663: a job that converted renders nothing; the clip is always made from a cache hit
        why = "the transformer leaf was converted and written in this job: nothing rendered, the next job loads it as a cache hit"
        _write_json(out / "stopped", {"when": time.strftime("%F %T"), "built": built, "load_s": setup["load_s"], "note": why})
        logger.warning(f"T1663 {JOB} stopped: {built} after {setup['load_s']} s: {why}")
        return
''', "e: after the load")
# e, second part: a transformer that loads only inside an arm (a pipeline that is not coresident) and converts there
# ends the job the same way, before any forward
t = sub(t, "    cached = []\n    load0 = pm.cache.load_model\n",
        "    cached = []\n    created = []  # t1663: not empty once create_pipeline has returned\n    load0 = pm.cache.load_model\n", "e: created")
t = sub(t, "        cached.append(entry)\n        return res\n",
        "        cached.append(entry)\n"
        '        if BUILD and created and entry["cache"] == "miss":  # t1663: converted by a load inside an arm\n'
        '            raise KeyboardInterrupt(f"T1663 {sub} was converted and written inside an arm: nothing rendered, the next job loads it as a cache hit")\n'
        "        return res\n", "e: a miss inside an arm")
t = sub(t, "    pipeline._warming_audio_trace, pipeline.trace_audio = True, False",
        "    created.append(True)\n    pipeline._warming_audio_trace, pipeline.trace_audio = True, False", "e: created is set")

# f) the dump hooks: set right before the arm loop, taken off in its finally
HOOKS = '''    # --- task 1663: tensor dumps for the compare with the CPU reference (hooks on this side; taken off in the finally) ---
    #   text-state.pt   what encode_prompt returned: prompt_embeds, text_token_tags (a later call: text-state-2.pt, ...)
    #   xNN.pt          the state right before forward NN, read after _before_step: x (video rows), xa (audio rows)
    #   vNN.pt          what forward NN returned: v, va, read before the pipeline's in-place Euler step scales them; and
    #                   the forward's keyword inputs: shape and dtype, the host value of those up to 200k elements
    # Tensors are saved whole: bfloat16 where that holds every value exactly, else float32. A dump that fails is a note.
    hooked = []  # (object, attribute, the object's own instance attribute or _ABSENT)
    _ABSENT = object()

    def hook(obj, name, fn):
        hooked.append((obj, name, vars(obj).get(name, _ABSENT)))
        vars(obj)[name] = fn

    def unhook():
        while hooked:
            obj, name, own = hooked.pop()
            if own is _ABSENT:
                vars(obj).pop(name, None)
            else:
                vars(obj)[name] = own

    def raw(x):
        """Host copy in the tensor's own dtype."""
        if not isinstance(x, torch.Tensor):
            x = pm.local_device_to_torch(x)
        return x.detach().cpu().clone()

    def full(x):
        if x is None:
            return None
        h = _host_tensor(x)
        b = h.to(torch.bfloat16)
        return b if torch.equal(b.float(), h) else h

    def dump(name, obj):
        _save_pt(obj, st["dir"] / name)
        st.setdefault("dumps", []).append(name)
        shapes = {k: [list(v.shape), str(v.dtype).replace("torch.", "")] for k, v in obj.items() if isinstance(v, torch.Tensor)}
        logger.info(f"T1663 dump {st.get('arm')}/{name} {shapes}")

    def describe(val):
        if isinstance(val, (bool, int, float, str, type(None))):
            return {"value": val}
        if isinstance(val, (torch.Tensor, ttnn.Tensor)):
            d = {"kind": "torch" if isinstance(val, torch.Tensor) else "ttnn", "shape": [int(s) for s in val.shape], "dtype": str(val.dtype)}
            if math.prod(d["shape"]) <= 200_000:
                try:
                    d["value"] = raw(val)
                except Exception as e:
                    d["value_error"] = repr(e)
            return d
        if isinstance(val, (list, tuple)):
            return {"type": type(val).__name__, "len": len(val), "items": [describe(v) for v in val[:16]]}
        return {"type": type(val).__name__}

    encp0, before0 = pipeline.encode_prompt, pipeline._before_step

    def encode_prompt(*a, **k):
        res = encp0(*a, **k)
        try:
            n = st["text_calls"] = st.get("text_calls", 0) + 1
            tags = res[1]
            dump("text-state.pt" if n == 1 else f"text-state-{n}.pt",
                 {"prompt_embeds": full(res[0]), "text_token_tags": tags if tags is None else raw(tags), "call": n})
        except Exception as e:
            note(f"text state not dumped: {e!r}")
        return res

    def forward_hook(fwd0):
        def forward(*a, **kw):
            f = st.get("fwd")
            if f is None:  # not inside a step of an arm
                return fwd0(*a, **kw)
            inputs = {}
            for name, val in kw.items():  # read before the call
                try:
                    inputs[name] = describe(val)
                except Exception as e:
                    inputs[name] = {"error": repr(e)}
            res = fwd0(*a, **kw)
            try:
                f["calls"] += 1
                name = f"v{f['step']:02d}.pt" if f["calls"] == 1 else f"v{f['step']:02d}-c{f['calls']}.pt"
                dump(name, {"v": full(res[0]), "va": full(res[1]), "step": f["step"], "call": f["calls"],
                            "traced": bool(kw.get("traced", False)), "inputs": inputs})
            except Exception as e:
                note(f"v of forward {f['step']} not dumped: {e!r}")
            return res

        return forward

    def before_step(transformer, step, *a, **k):
        res = before0(transformer, step, *a, **k)
        n = st["x_calls"] = st.get("x_calls", 0) + 1
        st["fwd"] = {"step": n - 1, "calls": 0}
        try:  # the pipeline calls transformer(**inputs); Module.__call__ goes to self.forward, an instance attribute here
            target = transformer
            while not hasattr(type(target), "forward") and vars(target).get("module") is not None:
                target = vars(target)["module"]  # an UnregisteredModule: its call goes to the module inside
            if not any(obj is target and name == "forward" for obj, name, _ in hooked):
                hook(target, "forward", forward_hook(target.forward))
        except Exception as e:
            note(f"forward hook not set at step {step}: {e!r}")
        try:
            dump(f"x{n - 1:02d}.pt", {"x": full(pipeline._tt_video.value), "xa": full(pipeline._tt_audio.value), "step": int(step)})
        except Exception as e:
            note(f"x before forward {n - 1} not dumped: {e!r}")
        return res

    hook(pipeline, "encode_prompt", encode_prompt)
    hook(pipeline, "_before_step", before_step)
'''
t = sub(t, "    skipped = []\n", HOOKS + "    skipped = []\n", "f: before the arm loop")
t = sub(t, "        pm.draw_request_latents, pm.encode_references = draw0, encref0\n        logger.remove(sink)\n",
        "        pm.draw_request_latents, pm.encode_references = draw0, encref0\n        logger.remove(sink)\n        unhook()\n",
        "f: the finally")
t = sub(t, '"wall_s": wall, "marks": st.get("marks"),',
        '"wall_s": wall, "wall_s_note": "includes dump time: not a timing", "dumps": list(st.get("dumps", [])),\n'
        '                   "marks": st.get("marks"),', "f: the arm record")

# g) under BUILD an arm skipped for lack of time ends the job as stopped (the next job renders), not as a failure
FIRST = '''        raise RuntimeError(f"T1524 {JOB}: the first arm {job['arms'][0][0]} was not kept (skipped: {skipped})")\n'''
t = sub(t, FIRST, '''        if BUILD and skipped:  # t1663: no time was left after the load
            why = "the first arm was skipped for lack of time: nothing rendered, send the job again"
            _write_json(out / "stopped", {"when": time.strftime("%F %T"), "skipped": skipped, "note": why})
            logger.warning(f"T1663 {JOB} stopped: {skipped}: {why}")
            return
''' + FIRST, "g: the first arm")

# h) the gate fixture and the test body of the 1588 driver in place of the test entry
PAR = '@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])\n'
assert t.count(PAR) == 1 and t.count("@pytest.mark.parametrize(") == 1 and t.count("\ndef test_") == 1
tail = f88[f88.index("@pytest.fixture(autouse=True)\ndef _stop_gate():\n"):]
assert f88.count("@pytest.fixture(autouse=True)\ndef _stop_gate():\n") == 1 and tail.count(PAR) == 1 and tail.count("\ndef test_") == 1
tail = sub(tail, '        ROOT.mkdir(parents=True, exist_ok=True)\n        (ROOT / "stopped").write_text(f"stop before the device open: {why}\\n")\n',
           '        _out().mkdir(parents=True, exist_ok=True)\n        (_out() / "stopped").write_text(f"stop before the device open: {why}\\n")\n',
           "h: the gate")
tail = sub(tail, 'def test_t1205(mesh_device):\n    ROOT.mkdir(parents=True, exist_ok=True)\n    (ROOT / "stopped").unlink(missing_ok=True)\n',
           'def test_t1205(mesh_device):\n    if COLLECT:\n        return\n    _out().mkdir(parents=True, exist_ok=True)\n'
           '    (_out() / "stopped").unlink(missing_ok=True)\n    load_was = pm.cache.load_model\n', "h: the body's head")
tail = sub(tail, '        except (OutOfTime, KeyboardInterrupt) as e:\n            _STOP["armed"] = False\n            (ROOT / "stopped").write_text(',
           '        except KeyboardInterrupt as e:\n            _STOP["armed"] = False\n            (_out() / "stopped").write_text(', "h: the stop")
tail = sub(tail, '        finally:\n            _STOP["armed"] = False\n',
           '        finally:\n            _STOP["armed"] = False\n            pm.cache.load_model = load_was\n', "h: the finally")
tail = sub(tail, '        (ROOT / "stopped").write_text(f"KeyboardInterrupt: {e}\\n")\n',
           '        (_out() / "stopped").write_text(f"KeyboardInterrupt: {e}\\n")\n', "h: the second raise")
assert "ROOT" not in tail and "OutOfTime" not in tail, "h: the 1588 tail still names ROOT or OutOfTime"
t = t[:t.index(PAR)] + tail

# i) names, then the constants of the lane
t = to1663(t).replace("READY1524", "READY1663").replace("T1524", "T1663")
t = re.sub(r"(?<![a-z])t1524", "t1663", t)  # not the `fit1524.py` of a docstring
assert not re.search(r"T1524|T1588|T1205|t1588|t1205|(?<![a-z])t1524|READY1524", t)
T = "/mnt/raid/smarton/fasth3-d30u08"
t = sub(t, 'ROOT = Path(os.environ.get("T1663_ROOT", "/home/smarton/fasth3/data/t1663"))', f'ROOT = Path(os.environ.get("T1663_ROOT", "{T}/out/t1663"))', "i: ROOT")
t = sub(t, 'JOB = os.environ.get("T1663_JOB", "j1")', 'JOB = os.environ.get("T1663_JOB", "j2")', "i: JOB")
t = sub(t, 'SWAP = os.environ.get("T1663_SWAP", "1") != "0"', 'SWAP = os.environ.get("T1663_SWAP", "0") != "0"', "i: SWAP")
t = sub(t, 'EX = Path("/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4")', f'EX = Path(os.environ.get("T1663_EX", "{T}/in/t1663"))', "i: EX")
t = sub(t, 'A = "/home/smarton/models/lightx2v-h3-turbo/"', f'A = os.environ.get("T1663_ADAPTERS", "{T}/models/lightx2v-h3-turbo/")', "i: A")
t = sub(t, '"""drive_t1663.py: task 1524\'s device jobs (run1524.sh starts it; one job = one model load, arms in priority order).\n',
        '"""drive1663.py: task 1663\'s device job on lane yyz2-d30u08 (job1663.sh starts it; one job = one model load).\n'
        "MADE BY tt-project/t1663/patch1663.py from tt-project/t1524/drive_t1524.py and tt-project/t1588/drive_flash1588.py:\n"
        "edit the patch, not this file. Against task 1524's driver: job j2 runs arm lxr-fl only; the stop path, the resumable\n"
        "leaf writer and the test body are task 1588's; with T1663_BUILD on (the default) a transformer cache miss converts\n"
        "and writes the leaf, and that job renders nothing (file `stopped`); each arm also saves text-state.pt, xNN.pt (the\n"
        "state before forward NN) and vNN.pt (that forward's velocity and inputs). Done and stopped files: <root>/job-<job>/.\n"
        "Below: task 1524's own description.\n\n", "i: the docstring")

# checks on the merged text: line 1, the order of definitions, the names the ported blocks use
assert t.startswith("# READY1663\n")
at = {n: t.index(s) for n, s in (("ROOT", "\nROOT = "), ("DEADLINE", "\nDEADLINE = "), ("stop", "\nimport _thread"), ("_out", "\ndef _out("),
                                 ("_append", "\ndef _append("), ("cache", "\ncache = pm.cache\n"), ("BUILD", "\nBUILD = "),
                                 ("_write_json", "\ndef _write_json("), ("_run", "\ndef _run("), ("gate", "\ndef _stop_gate("),
                                 ("test", "\ndef test_t1663("))}
order = ["ROOT", "DEADLINE", "stop", "_out", "_append", "cache", "BUILD", "_write_json", "_run", "gate", "test"]
assert [n for n in sorted(at, key=at.get)] == order, sorted(at, key=at.get)
for name in ("os", "time", "json", "signal", "math"):
    assert re.search(rf"^import {name}$", t, re.M), f"no import of {name}"
for name in ("logger", "Path", "pytest", "torch", "ttnn", "pm", "GALAXY_MESHES"):
    assert re.search(rf"^(from \S+ import .*\b{name}\b|import {name}\b|from \S+ import \S+ as {name}$)", t, re.M), f"no import of {name}"
for name in ("JOB", "COLLECT", "_STOP", "STOP_FILE", "_PUBLISH_TREE", "_Term"):
    assert re.search(rf"^{name} = ", t, re.M), f"{name} is not defined"
compile(t, "drive1663.py", "exec")
(H / "drive1663.py").write_text(t)
print(f"wrote {H / 'drive1663.py'}: {t.count(chr(10))} lines")
