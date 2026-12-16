"""Task 1940: makes box/drive1940.py from task 1936's driver (tt-project/t1936/box/drive_flash1936.py).

Two changes, nothing else: the clip length comes from T1940_FRAMES (243 as served, 121 for the 5 s twin), and with
T1940_SAVE=1 a recorder writes the host tensors that pass the pipeline's stage boundaries (start noise, small-pass
noise, the learned upscale's input and output, the hand-off rows, the full-size pass's noise, the rows that are
decoded; and the device's rows before each step after the first of a denoise loop, as step-NN-before<i>-*.npy) to <ROOT>/lat/<clip>/ as float32 .npy with an index. The recorder only reads: a clip must keep its hash.
"""
import sys
from pathlib import Path

src = Path(sys.argv[1]).read_text()
out = Path(sys.argv[2])


def swap(text, old, new, count=1):
    assert text.count(old) == count, (old, text.count(old))
    return text.replace(old, new)


REC = r'''
SAVE = os.environ.get("T1940_SAVE") == "1"
_REC = {"dir": None, "n": 0, "clips": 0, "index": [], "seen": {}, "steps": 0}


def _rec_open(arm, seed):
    if not SAVE:
        return
    _REC["clips"] += 1
    _REC.update(dir=ROOT / "lat" / f"{arm}-s{seed}-f{FRAMES}-j{JOB}-c{_REC['clips']}", n=0, index=[], seen={}, steps=0)
    _REC["dir"].mkdir(parents=True, exist_ok=True)


def _rec_close():
    if _REC["dir"] is not None:
        (_REC["dir"] / "index.json").write_text(json.dumps(_REC["index"], indent=1))
        logger.info(f"T1940 saved {_REC['n']} tensors, {len(_REC['index'])} calls -> {_REC['dir']}")
    _REC["dir"] = None


def _rec_value(value, tag, depth=0):
    """A host tensor goes to a file (once per content), a plain value into the index, anything else by type name."""
    import torch

    if isinstance(value, torch.Tensor):
        array = np.ascontiguousarray(value.detach().to(torch.float32).cpu().numpy())
        sha = hashlib.sha256(array.tobytes()).hexdigest()[:16]
        entry = {"tensor": list(array.shape), "dtype": str(value.dtype), "sha": sha}
        if sha not in _REC["seen"]:
            _REC["n"] += 1
            name = f"{_REC['n']:02d}-{tag}.npy"
            np.save(_REC["dir"] / name, array)
            _REC["seen"][sha] = name
        entry["file"] = _REC["seen"][sha]
        return entry
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (tuple, list)) and depth < 3:
        return [_rec_value(v, f"{tag}.{i}", depth + 1) for i, v in enumerate(value)]
    if isinstance(value, dict) and depth < 3:
        return {str(k): _rec_value(v, f"{tag}.{k}", depth + 1) for k, v in value.items()}
    return f"<{type(value).__name__}>"


def _rec_wrap(name, function):
    def recorded(*args, **kwargs):
        result = function(*args, **kwargs)
        if _REC["dir"] is not None:
            try:
                call = len(_REC["index"])
                _REC["index"].append(
                    {
                        "call": call,
                        "name": name,
                        "args": _rec_value(list(args), f"{call:02d}{name}.a"),
                        "kwargs": _rec_value(dict(kwargs), f"{call:02d}{name}.k"),
                        "out": _rec_value(result, f"{call:02d}{name}.o"),
                    }
                )
            except Exception as error:  # a save that fails never fails the clip
                logger.warning(f"T1940 save of {name} failed: {error!r}")
        return result

    return recorded


def _rec_step_wrap(pipeline, function):
    """Before step i > 0 of a denoise loop: the device's video and audio rows as they stand (after forward i)."""

    def before_step(transformer, i, *args, **kwargs):
        if _REC["dir"] is not None and i > 0:
            try:
                _REC["steps"] += 1
                for kind, held in (("video", pipeline._tt_video), ("audio", pipeline._tt_audio)):
                    rows = pme.local_device_to_torch(held.value).float()
                    array = np.ascontiguousarray(rows.reshape(-1, rows.shape[-1]).cpu().numpy(), dtype=np.float32)
                    np.save(_REC["dir"] / f"step-{_REC['steps']:02d}-before{i}-{kind}.npy", array)
            except Exception as error:  # a save that fails never fails the clip
                logger.warning(f"T1940 save before step {i} failed: {error!r}")
        return function(transformer, i, *args, **kwargs)

    return before_step


def _rec_install(pipeline):
    if not SAVE:
        return
    pipeline._before_step = _rec_step_wrap(pipeline, pipeline._before_step)
    for name in ("_decode_video", "_learned_upscale", "_refine_noise", "_denoise_lowres", "_denoise_refine"):
        setattr(pipeline, name, _rec_wrap(name, getattr(pipeline, name)))
    for name in ("draw_request_latents", "lowres_noise_rows", "lowres_handoff_rows"):
        setattr(pme, name, _rec_wrap(name, getattr(pme, name)))
    logger.info("T1940 recorder on")


def _clip('''

text = swap(src, "FRAMES, H, W = 243, 768, 1344", 'FRAMES, H, W = int(os.environ.get("T1940_FRAMES", "243")), 768, 1344')
text = swap(text, "\ndef _clip(", REC.rstrip("\n").removesuffix("def _clip(") + "def _clip(")
head, tail = text.split("\ndef _clip(", 1)
body, rest = tail.split("\ndef _wrap(", 1)
body = swap(body, "        t0 = time.perf_counter()\n        result = pipeline(", "        _rec_open(arm, seed)\n        t0 = time.perf_counter()\n        result = pipeline(")
body = swap(body, "    finally:\n        logger.remove(handle)\n", "    finally:\n        logger.remove(handle)\n        _rec_close()\n")
text = head + "\ndef _clip(" + body + "\ndef _wrap(" + rest
text = swap(text, "            _wrap(pipeline)\n", "            _wrap(pipeline)\n            _rec_install(pipeline)\n")
for mark in ("# READY1205", "_stop_gate", "T1205_STOP_FILE"):
    assert mark in text, mark
out.write_text(text)
print("wrote", out, len(text.splitlines()), "lines")
