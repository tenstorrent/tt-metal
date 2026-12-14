#!/usr/bin/env python3
"""patch1844.py <drive1801.py> <out.py>: task 1844's set-up timers on the Flash driver of task 1801 (no tree change).

Adds to each row of results.jsonl:
  setup_calls  [name, depth, start s after the clip's t0, seconds, shape tag] of every hooked call made between the
               clip's start and its first `_before_step` (the reader keeps those after the prompt encode's end)
  aiclk, aiclk_mid, aiclk_end  chip clock [lowest, highest, chips read] at the clip's start, at the start of its
               second forward and when the row is written
  sync1844     true on seeds 46: there a `ttnn.synchronize_device` follows each hooked device call, as a row of its
               own (`sync:<name>`), so the device time of a part is seen where it is queued
The hooks wrap functions by name; nothing in the pipeline files is edited.
"""
import sys

src, dst = sys.argv[1], sys.argv[2]
text = open(src).read()

HELPERS = '''
# T1844 helpers (task 1844: the set-up split)
SYNC1844 = {46}
_DEV1844 = {"StateTensor.update", "prepare_static_sources", "_device_metadata", "_adaln_segment", "_encode_request_keyframes",
            "_row_indices", "_assembly_indices", "_output_indices", "_logical_length", "_timestep_rows", "_timestep_inputs",
            "_replicated_indices", "scale_noise", "write_adaln_tables"}


def _aiclk1844():
    v = []
    for p in sorted(Path("/sys/class/tenstorrent").glob("*/tt_aiclk")):
        try:
            v.append(int(p.read_text().split()[0]))
        except Exception:
            pass
    return [min(v), max(v), len(v)] if v else None


def _hook1844(pipeline, req, mesh_device):
    sync0 = ttnn.synchronize_device
    depth = [0]

    def timed(name, fn):
        def call(*args, **kw):
            if "t0" not in req or req.get("forward_start_t"):
                return fn(*args, **kw)
            t0_ = time.perf_counter()
            depth[0] += 1
            try:
                return fn(*args, **kw)
            finally:
                depth[0] -= 1
                t1_ = time.perf_counter()
                tag = ""
                try:
                    for a in args[:3]:
                        s = getattr(a, "shape", None)
                        if s is not None:
                            tag = "x".join(str(int(d)) for d in s)
                            break
                except Exception:
                    tag = "?"
                rows = req.setdefault("setup_calls", [])
                rows.append([name, depth[0], round(t0_ - req["t0"], 5), round(t1_ - t0_, 5), tag])
                if req.get("sync1844") and name in _DEV1844:
                    sync0(mesh_device)
                    rows.append(["sync:" + name, depth[0], round(t1_ - req["t0"], 5), round(time.perf_counter() - t1_, 5), ""])

        return call

    names = ("_encode_request_keyframes", "_prepare_transformer", "_refine_schedulers", "_first_pass", "_denoise_lowres",
             "_denoise", "_set_sol_attention", "_device_metadata", "_row_indices", "_assembly_indices", "_output_indices",
             "_logical_length", "_adaln_segment", "_pad_host_rows", "_timestep_rows", "_timestep_inputs", "_step_cache",
             "_replicated_indices", "_release_traces_for_recapture", "_pdd_device_heads", "_lowres_weights", "_vsa_geometry",
             "_before_denoise", "_select_bucket")
    at = [(pipeline, n, n) for n in names]
    at += [(pm, n, n) for n in ("draw_request_latents", "hold_first_keyframe", "scale_noise", "build_packed_sequence",
                                "build_slot_routing", "adaln_indices", "tilerow_remap", "write_adaln_tables",
                                "set_balanced_rows_pins")]
    at += [(getattr(pm, "StateTensor", None), "update", "StateTensor.update"),
           (getattr(pm, "MiniMaxH3Transformer3DModel", None), "prepare_static_sources", "prepare_static_sources"),
           (ttnn, "synchronize_device", "synchronize_device"), (ttnn, "from_torch", "from_torch")]
    on = []
    for o, n, label in at:
        f = getattr(o, n, None) if o is not None else None
        if callable(f):
            setattr(o, n, timed(label, f))
            on.append(label)
    g = globals()
    if callable(g.get("_save_noise")):
        g["_save_noise"] = timed("driver:_save_noise", g["_save_noise"])
        on.append("driver:_save_noise")
    b0 = pipeline._before_step

    def b1(*a, **k):
        out = b0(*a, **k)
        if len(req.get("forward_start_t") or []) == 2:
            req["aiclk_mid"] = _aiclk1844()
        return out

    pipeline._before_step = b1
    print("T1844 hooks:", ",".join(on), flush=True)


'''


def once(anchor, new, after=True):
    global text
    assert text.count(anchor) == 1, f"anchor not found once: {anchor!r} ({text.count(anchor)})"
    text = text.replace(anchor, anchor + new if after else new + anchor)


once("\ndef _render(pipeline, c, req, image, first, last):\n", HELPERS, after=False)
once('    req["seed"] = seed\n', '    req["aiclk"] = _aiclk1844()\n    req["sync1844"] = seed in SYNC1844\n')
once('        "forward_start_t": list(req.get("forward_start_t") or []),',
     '\n        "setup_calls": list(req.get("setup_calls") or []),\n        "aiclk": req.get("aiclk"), '
     '"aiclk_mid": req.get("aiclk_mid"), "aiclk_end": _aiclk1844(), "sync1844": bool(req.get("sync1844")),\n        #')
once("    pm.draw_request_latents = draw\n    rendered, fresh = 0, False\n", "    _hook1844(pipeline, req, mesh_device)\n")
for mark in ("# READY1205", "# READY1739C", "\n# END1739C"):
    assert mark in text, mark
open(dst, "w").write(text)
print("patched", dst, len(text.splitlines()), "lines")
