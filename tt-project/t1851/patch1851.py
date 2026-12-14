#!/usr/bin/env python3
"""patch1851.py <drive1801.py> <out.py>: task 1851's changes to the Flash timing driver of task 1801.

1. The noise copy leaves the timed clip: the first draw only clones the drawn rows (row field `noise_clone_s`); the
   sha256 and the .npy copy (`_save_noise`) are made from that clone after the clip's end mark (`call_s`; row field
   `noise_save_s`). The clone is taken at the draw, so the hash is the draw's: a hash of the kept reference read
   after the clip differed from task 1844's row and between arms (the clip changes the rows in place, job 032).
   The next Flash timing job checks that the seed 42 video row reads 3fde982783 (sha256 prefix).
2. Arm tokens in the plan (xs, xs2, xs3, xs4: served; xq6, xq4, xo8): each sets or clears the trial key T1851_AGMM
   (read by the staged tree's patched agmm_config.py) for the clips that follow and releases the denoise traces, so
   the arm's warm-up clip captures them with the arm's block sizes. Clip names carry the arm (`<label>-<arm>-<clip>`).
3. New row fields: t1851_arm, t1851_env, agmm_blocks (the block sizes the all-gather matmul ops were called with at
   warm-up / trace capture, per rows x K x N; attribute reads only, no device sync and no op timer), aiclk, aiclk_mid,
   aiclk_end (chip clock [lowest, highest, chips read] at the clip's start, at its second forward, at the row).
"""
import sys

src, dst = sys.argv[1], sys.argv[2]
text = open(src).read()

# The constants go before plan_clips: the module plans its clips at import (`_REFUSED = _arm_refusal()`), long
# before _render (job 027 of 12-13 ended at collection on a NameError when they stood with the helpers).
CONSTS = '''
ARMS1851 = {"xs": None, "xs2": None, "xs3": None, "xs4": None,
            "xq6": "5376:5376:12=6,6,16", "xq4": "5376:5376:12=4,6,20", "xo8": "7168:1344:12=8,8,8"}
ARM1851 = {"tok": None}
BLOCKS1851 = {}

'''

HELPERS = '''


def _aiclk1851():
    import glob

    v = []
    for p in glob.glob("/sys/class/tenstorrent/*/tt_aiclk"):
        try:
            v.append(int(open(p).read().split()[0]))
        except Exception:  # noqa: BLE001
            pass
    return [min(v), max(v), len(v)] if v else None


def _arm1851(pipeline, tok):
    """t1851: the trial key for the clips that follow. The denoise traces are released (a replay would keep the old
    block sizes); the arm's warm-up clip captures them again."""
    if ARMS1851[tok] is None:
        os.environ.pop("T1851_AGMM", None)
    else:
        os.environ["T1851_AGMM"] = ARMS1851[tok]
    ARM1851["tok"] = tok
    BLOCKS1851.clear()
    t0, err = time.perf_counter(), None
    try:
        if getattr(pipeline, "trace_denoise", False):
            pipeline._release_denoise_traces()
    except Exception as e:  # noqa: BLE001 - an empty agmm_blocks in the arm's rows shows a release that failed
        err = f"{type(e).__name__}: {e}"[:300]
    rec = {"kind": "arm1851", "token": tok, "env": os.environ.get("T1851_AGMM"),
           "release_s": round(time.perf_counter() - t0, 2), "error": err}
    _append("setup.jsonl", rec)
    logger.info(f"T1851 arm {json.dumps(rec)}")


def _wrap1851(opname):
    import ttnn

    f0 = getattr(ttnn.experimental, opname, None)
    if f0 is None:
        return False

    def f1(*a, **kw):
        try:
            x = kw["input_tensor"] if "input_tensor" in kw else (a[0] if a else None)
            w = kw["weight_tensor"] if "weight_tensor" in kw else (a[1] if len(a) > 1 else None)
            cfg = kw.get("config")
            rows = tuple(x.padded_shape)[-2] if x is not None else "?"
            kn = tuple(w.padded_shape)[-2:] if w is not None else ("?", "?")
            key = f"{opname[:3]}:{rows}x{kn[0]}x{kn[1]}"
            val = None
            if cfg is not None:
                val = [getattr(cfg, n, None) for n in
                       ("M_block_size", "K_block_size", "N_block_size", "subblock_h", "subblock_w")]
                val = [v if isinstance(v, int) else str(v) for v in val]
            d = BLOCKS1851.setdefault(key, {"n": 0, "cfg": val})
            d["n"] += 1
            if d["cfg"] != val and len(d.setdefault("other", [])) < 4 and val not in d["other"]:
                d["other"].append(val)
        except Exception as e:  # noqa: BLE001 - the clip matters more than the record
            BLOCKS1851.setdefault("error", f"{type(e).__name__}: {e}"[:200])
        return f0(*a, **kw)

    try:
        setattr(ttnn.experimental, opname, f1)
    except Exception:  # noqa: BLE001
        return False
    return True


def _hook1851(pipeline, req, mesh_device):
    on = [n for n in ("all_gather_minimal_matmul_async", "strided_all_gather_minimal_matmul_async") if _wrap1851(n)]
    b0 = pipeline._before_step

    def b1(*a, **k):
        out = b0(*a, **k)
        if len(req.get("forward_start_t") or []) == 2:
            req["aiclk_mid"] = _aiclk1851()
        return out

    pipeline._before_step = b1
    print("T1851 hooks:", ",".join(on), flush=True)


'''


def once(anchor, new, after=True):
    global text
    assert text.count(anchor) == 1, f"anchor not found once: {anchor!r} ({text.count(anchor)})"
    text = text.replace(anchor, anchor + new if after else new + anchor)


def swap(old, new):
    global text
    assert text.count(old) == 1, f"line not found once: {old!r} ({text.count(old)})"
    text = text.replace(old, new)


once("\ndef _render(pipeline, c, req, image, first, last):\n", HELPERS, after=False)
once("\ndef plan_clips(plan, label, flash_forwards):\n", CONSTS, after=False)
# the import-time arm check of task 1700 lets the trial's own tokens through (it refused them: seen in the CPU import
# check after job 027, before any second job was sent)
swap('        if c["swap"] and c["swap"] != "block":\n',
     '        if c["swap"] and c["swap"] != "block" and c["swap"] not in ARMS1851:\n')
# 1. the noise copy after the clip's end mark
swap('                req["noise_sha256"] = _save_noise(req["seed"], out, kw, req["kind"])\n',
     '                _tc = time.perf_counter()  # t1851: the rows are cloned here (the clip changes them in place);\n'
     '                # the sha256 and the .npy copy are made from the clone after the clip\n'
     '                req["noise_out"] = ((out[0], out[1].detach().clone(), out[2].detach().clone()), dict(kw))\n'
     '                req["noise_sha256"], req["noise_clone_s"] = None, round(time.perf_counter() - _tc, 4)\n')
once("    call_s = time.perf_counter() - t\n",
     "    _t1851 = time.perf_counter()  # t1851: the noise copy and its sha256, after the clip's end mark\n"
     '    if req.get("noise_out") is not None:\n'
     "        try:\n"
     '            req["noise_sha256"] = _save_noise(req["seed"], *req.pop("noise_out"), req["kind"])\n'
     "        except Exception as e:  # noqa: BLE001 - the clip matters more than the copy\n"
     '            req["noise_error"] = f"{type(e).__name__}: {e}"[:300]\n'
     '    req["noise_save_s"] = round(time.perf_counter() - _t1851, 4)\n')
# 2. the arm tokens
once('        if tok in ("ov32", "ov64"):  # t1633: the decode\'s tile overlap from here on; the clips after it carry the arm\n',
     "        if tok in ARMS1851:  # t1851: the trial key from here on; the clips after it carry the arm\n"
     '            arm = "-" + tok\n'
     '            todo.append(dict(swap=tok, name=f"{label}{arm}-{tok}"))\n'
     "            continue\n", after=False)
once('                if c["swap"] in ("ov32", "ov64"):\n                    _overlap(pipeline, c["swap"])\n',
     '                if c["swap"] in ARMS1851:\n'
     '                    _arm1851(pipeline, c["swap"])\n'
     "                    seen.clear()  # the denoise traces were released\n"
     "                    continue\n", after=False)
# 3. the row
once('    req["seed"] = seed\n', '    req["aiclk"] = _aiclk1851()\n')
once('        "forward_start_t": list(req.get("forward_start_t") or []),',
     '\n        "t1851_arm": ARM1851["tok"], "t1851_env": os.environ.get("T1851_AGMM"),\n'
     '        "agmm_blocks": json.loads(json.dumps(BLOCKS1851, default=str)), "noise_clone_s": req.get("noise_clone_s"), "noise_save_s": req.get("noise_save_s"),\n'
     '        "aiclk": req.get("aiclk"), "aiclk_mid": req.get("aiclk_mid"), "aiclk_end": _aiclk1851(),\n        #')
once("    pm.draw_request_latents = draw\n    rendered, fresh = 0, False\n", "    _hook1851(pipeline, req, mesh_device)\n")
for mark in ("# READY1205", "# READY1739C", "\n# END1739C"):
    assert mark in text, mark
open(dst, "w").write(text)
print("patched", dst, len(text.splitlines()), "lines")
