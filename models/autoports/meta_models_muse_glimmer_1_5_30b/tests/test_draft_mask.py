"""Stage B of the drafter must not depend on what lies in the context's masked places: the cache's rows from the anchor on hold keys whose
exp overflows, and drafts and last residual must be, bit for bit, those with ordinary numbers there. An inf that the mask multiplies by 0
is NaN (kernels/draft/mask.hpp). Prints a hash of each result, to compare builds. args: [cases]"""
import hashlib, sys
import torch, ttnn
from safetensors.torch import load_file
from models.autoports.meta_models_muse_glimmer_1_5_30b.tests.test_draft import REF, Rig, check, golden, rows_of, verdict
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import draft as DR
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import layout as L
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh

if __name__ == "__main__":
    cases = sys.argv[1].split(",") if len(sys.argv) > 1 else ["a16", "c8", "d4", "c8.0", "d4.23"]; mesh = open_mesh(); res, bad = [], []
    try:
        ck = L.Checkpoint(); ctx = load_file(f"{REF}tt_goldens/ctx_agent_requests.safetensors"); feats = load_file(f"{REF}fp32/agent_requests.safetensors")["feats"].float()
        a = Rig(mesh, ck); b = Rig(mesh, ck, rows=8, beside=a); shared = DR.Shared(mesh); rig = {16: a, 8: b}
        prog = {R: r.draft("B5H", shared=shared) for R, r in rig.items()}
        for case in cases:
            R = rows_of(case); r, dr, g, seen = rig[R], prog[R], golden(case), []
            for junk in (1.0, 1e4):
                r.load(g, ctx, feats, True, junk=junk); dr.set_starts(r.starts); dr.run(); ttnn.synchronize_device(mesh)
                print(f"OUT {case}, masked keys {junk:g} x", flush=True); res.append(check(r, dr, "B5H", g, ctx))
                seen.append((r.record_now(), dr.peek(r.st, 464, 8 * R * 128)))
            same = seen[0][0] == seen[1][0] and torch.equal(seen[0][1], seen[1][1]); bad += [case] * (not same)
            h = hashlib.sha256(str(seen[0][0]).encode() + seen[0][1].contiguous().numpy().tobytes()).hexdigest()[:16]
            print(f"OUT {case}: hash {h}, {'the same with both' if same else 'DIFFERS'}", flush=True)
        rc = verdict(res) or int(bool(bad)); print(f"OUT cases that depend on masked keys: {bad}")
    finally:
        close_mesh(mesh)
    print("OUT", "FAIL" if rc else "PASS"); sys.exit(rc)
