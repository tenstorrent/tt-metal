# t714 step 1 (CPU only, no ttnn): the preamble's pure-torch builders, each called once in the preamble's
# order, at several torch thread counts. Passes are 0.5 s apart, as requests are.
import ast, importlib.util, json, os, statistics, sys, time
import torch
from models.tt_dit.pipelines.minimax_h3 import packing as P
_D = "models/tt_dit/models/transformers/minimax_h3/"
_ns = {"torch": torch}
_tree = ast.parse(open(_D + "attention_minimax_h3.py").read())
_fns = [n for n in _tree.body if isinstance(n, ast.FunctionDef) and n.name in ("rope_channel_permutation", "prepare_rope_tables")]
exec(compile(ast.Module(body=_fns, type_ignores=[]), _D + "attention_minimax_h3.py", "exec"), _ns)
prepare_rope_tables = _ns["prepare_rope_tables"]
_spec = importlib.util.spec_from_file_location("adaln_tilerow", _D + "adaln_tilerow.py")
_m = importlib.util.module_from_spec(_spec); sys.modules["adaln_tilerow"] = _m; _spec.loader.exec_module(_m)
cfg = json.load(open(sys.argv[1]))
PATCH = tuple(cfg["patch_size"]); FREQ = cfg["rope_freq_dim"]; THETA = cfg["rope_theta"]; HEAD = cfg["attention_head_dim"]
tags = torch.zeros(40, dtype=torch.long)
lay = P.build_packed_sequence(tags, P.video_latent_num_frames(243), 48, 84, P.audio_latent_num_frames(243), PATCH, ())
RUNG = 73728; pad = RUNG - lay.sequence_length
pos = torch.cat([lay.position_ids, torch.zeros(pad, 3, dtype=lay.position_ids.dtype)])
roles = ("video", "audio", "condition_video")
def one_pass():
    t = {}
    def T(k, fn):
        s = time.perf_counter(); out = fn(); t[k] = (time.perf_counter() - s) * 1e3; return out
    slot, r = T("bsr", lambda: P.build_slot_routing(lay, roles=roles))
    cos, sin = T("brt", lambda: P.build_rope_tables(pos, rope_freq_dim=FREQ, rope_theta=THETA))
    T("prt", lambda: prepare_rope_tables(cos, sin, HEAD))
    adaln = T("adi", lambda: P.adaln_indices(lay.token_tags, slot))
    ap = torch.cat([adaln, torch.zeros(pad, dtype=adaln.dtype)])
    T("trm", lambda: _m.tilerow_remap(ap, num_rows=len(roles) * P.MINIMAX_H3_MODALITY_NUM, sp_factor=8))
    T("cast5", lambda: [ap.to(torch.int32).reshape(1, -1) for _ in range(5)])
    return t
print("threads default", torch.get_num_threads(), "affinity", len(os.sched_getaffinity(0)), "loadavg", os.getloadavg(),
      "running", open("/proc/loadavg").read().split()[3], flush=True)
ref = None
for n in [int(x) for x in sys.argv[2].split(",")]:
    torch.set_num_threads(n); one_pass(); rows = []
    for _ in range(7):
        time.sleep(0.5); rows.append(one_pass())
    med = {k: statistics.median(r[k] for r in rows) for k in rows[0]}
    sums = sorted(sum(r.values()) for r in rows)
    print(f"threads {n:2d}: sum ms min {sums[0]:6.1f} med {sums[3]:6.1f} max {sums[-1]:6.1f} | med " +
          " ".join(f"{k} {v:.2f}" for k, v in med.items()), flush=True)
