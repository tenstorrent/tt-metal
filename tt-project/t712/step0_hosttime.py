# t712 step 0 (CPU only): host time of each preamble builder at the served shapes, and how each depends on
# the prompt token count L. No device, no ttnn calls.
import json, statistics, sys, threading, time
import torch
from models.tt_dit.pipelines.minimax_h3 import packing as P
import ast, importlib.util
_D = "models/tt_dit/models/transformers/minimax_h3/"
# the worktree has no ttnn build for this file's imports: take the two pure-torch functions from its source
_ns = {"torch": torch}
_tree = ast.parse(open(_D + "attention_minimax_h3.py").read())
_fns = [n for n in _tree.body if isinstance(n, ast.FunctionDef) and n.name in ("rope_channel_permutation", "prepare_rope_tables")]
assert len(_fns) == 2, [n.name for n in _fns]
exec(compile(ast.Module(body=_fns, type_ignores=[]), _D + "attention_minimax_h3.py", "exec"), _ns)
prepare_rope_tables = _ns["prepare_rope_tables"]
_spec = importlib.util.spec_from_file_location("adaln_tilerow", _D + "adaln_tilerow.py")
_m = importlib.util.module_from_spec(_spec); sys.modules["adaln_tilerow"] = _m; _spec.loader.exec_module(_m)
tilerow_remap = _m.tilerow_remap

cfg = json.load(open("/home/smarton/models/minimax-h3/transformer/config.json"))
PATCH = tuple(cfg["patch_size"]); FREQ = cfg["rope_freq_dim"]; THETA = cfg["rope_theta"]; HEAD = cfg["attention_head_dim"]
RATIO, SP = 16, 8
LADDER = (63488, 73728)

def med(fn, n=9):
    ts = []
    for _ in range(n):
        t = time.perf_counter(); out = fn(); ts.append(time.perf_counter() - t)
    return statistics.median(ts), out

def build(L, frames, anchors, w=1344, h=768):
    frames = P.align_num_frames(frames) if hasattr(P, "align_num_frames") else frames
    tags = torch.zeros(L, dtype=torch.long)
    lh, lw = h // RATIO, w // RATIO
    args = (tags, P.video_latent_num_frames(frames), lh, lw, P.audio_latent_num_frames(frames), PATCH, anchors)
    t = {}
    t["build_packed_sequence"], lay = med(lambda: P.build_packed_sequence(*args))
    rung = next((r for r in LADDER if r >= lay.sequence_length), P.padded_sequence_length(lay.sequence_length, SP))
    t["digest"], _ = med(lay.digest)
    pad = rung - lay.sequence_length
    pos = torch.cat([lay.position_ids, torch.zeros(pad, 3, dtype=lay.position_ids.dtype)])
    t["build_rope_tables"], (cos, sin) = med(lambda: P.build_rope_tables(pos, rope_freq_dim=FREQ, rope_theta=THETA))
    t["prepare_rope_tables"], (cos, sin) = med(lambda: prepare_rope_tables(cos, sin, HEAD))
    roles = ("video", "audio", "condition_video")
    t["build_slot_routing"], (slot, roles) = med(lambda: P.build_slot_routing(lay, roles=roles))
    t["adaln_indices"], adaln = med(lambda: P.adaln_indices(lay.token_tags, slot))
    adaln_p = torch.cat([adaln, torch.zeros(pad, dtype=adaln.dtype)])
    t["tilerow_remap"], (tmap, exp) = med(lambda: tilerow_remap(adaln_p, num_rows=len(roles) * P.MINIMAX_H3_MODALITY_NUM, sp_factor=SP))
    return lay, rung, t, dict(cos=cos, sin=sin, adaln=adaln_p, tsi=torch.cat([slot, torch.zeros(pad, dtype=slot.dtype)]), tile_map=tmap, expanded=exp)

def run(label, frames, anchors, L0, dL):
    a_lay, rung, ta, a = build(L0, frames, anchors)
    b_lay, rung_b, tb, b = build(L0 + dL, frames, anchors)
    print(f"\n== {label}: L={L0} -> seq {a_lay.sequence_length}, L={L0+dL} -> seq {b_lay.sequence_length}, rung {rung}/{rung_b}")
    for k in ta:
        print(f"  host {k:24s} {ta[k]*1e3:7.2f} ms")
    print(f"  host sum                     {sum(ta.values())*1e3:7.2f} ms")
    n = a_lay.sequence_length - L0  # media rows
    for k in ("cos", "sin", "adaln", "tsi"):
        x, y = a[k], b[k]
        same_pos = (x.reshape(rung, -1) != y.reshape(rung, -1)).any(-1).float().mean().item()
        xm, ym = x.reshape(rung, -1)[L0:L0 + n], y.reshape(rung, -1)[L0 + dL:L0 + dL + n]
        shifted = (xm != ym).any(-1).float().mean().item()
        same_n = int((x.reshape(rung, -1) != y.reshape(rung, -1)).any(-1).sum())
        print(f"  {k:9s} rows that differ at the same row: {same_n} = {same_pos*100:5.2f}%   media rows that differ after shifting by dL: {shifted*100:5.1f}%")
    for k in ("tile_map", "expanded"):
        print(f"  {k:9s} entries that differ: {(a[k] != b[k]).float().mean().item()*100:5.1f}%")
    return ta

L0 = int(sys.argv[1]) if len(sys.argv) > 1 else 0
shapes = [("1344x768 10s t2va (243f)", 243, ()), ("1344x768 10s fl2va first+last (243f)", 243, ("first", "last")), ("1344x768 6s t2va (141f)", 141, ())]
if not L0:
    lay = build(1, 243, ())[0]
    L0 = 73419 - (lay.sequence_length - 1)
import os
if os.environ.get("T1"): torch.set_num_threads(1)
print("loadavg", os.getloadavg(), "cpus", os.cpu_count())
print("torch", torch.__version__, "threads", torch.get_num_threads(), "prompt tokens of t701 shape A:", L0)
quiet = [run(lbl, f, an, L0, 8) for lbl, f, an in shapes]

stop = False
def hog():
    x = 0
    while not stop:
        x += 1
th = threading.Thread(target=hog, daemon=True); th.start()
print("\n#### with one CPU-bound Python thread running (GIL contention)")
t0 = build(L0, 243, ())[2]
stop = True; th.join()
for k in t0:
    print(f"  host {k:24s} {t0[k]*1e3:7.2f} ms   (quiet {quiet[0][k]*1e3:.2f})")
print(f"  host sum                     {sum(t0.values())*1e3:7.2f} ms   (quiet {sum(quiet[0].values())*1e3:.2f})")
