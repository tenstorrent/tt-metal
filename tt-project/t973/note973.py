"""t973: print the note to sulphur for the landed low-res warm-up from the device proof.
  python3 -I note973.py <proof.json> <landed sha> <job ids>"""
import json
import sys

proof, sha, jobs = json.load(open(sys.argv[1])), sys.argv[2][:12], sys.argv[3]
eros, hf = proof["eros"], proof["hyperflow"]
add = lambda m: round(sum(m["added_s"].values()))
first = lambda m, tag: next(r["wall_s"] for r in m["served"] if r["tag"] == tag)
twice = lambda m: "twice" if any(x.get("trace_denoise") for x in m["load"]) else "once"
print(
    f"{sha} is on ltx-rt: H3 warm-up now runs the default low-res cells, so their first request no longer compiles "
    f"(about 25 s on a fresh worker before). Which video shift, audio shift and adapter strength do you serve "
    f"HyperFlow at? Its two low-res rows were judged at 12.0, 3.0 and 1.0, and they apply only at adapter strength 1.0. "
    f"What changed: the tree's warmup() ends by running each default low-res cell of the loaded weights (10Eros-Max "
    f"beta7_fix1: 6 s at 4 forwards; HyperFlow v1.0: 6 s and 10 s at 8 forwards); it runs none while "
    f"MINIMAX_H3_LOWRES_STEPS is set. Your worker calls the tree's warmup() only when it starts with H3_WARMUP=full "
    f"(worker.py passes warmup=full). On your default path, either call "
    f"`for r in pipeline.lowres_default_requests(): pipeline(prompt, seed=0, **r)` after your own warm requests "
    f"(once per request is enough, also on a traced denoise), or keep the stopgap request per cell. The helper's requests change clip "
    f"length (HyperFlow: 6 s, then 10 s), so run them with your audio trace guard installed, like your other warm "
    f"requests. Your HyperFlow 9-point warm requests "
    f"already run its low-res cell at the shape they use; a 3-step warm request does not cover 10Eros-Max 6 s at 4 "
    f"forwards. Cost on blx04 (jobs {jobs}), after full-resolution warm requests of the same shapes: about "
    f"{add(eros)} s more warm-up for 10Eros-Max (the cell runs {twice(eros)}) and {add(hf)} s for HyperFlow (each "
    f"cell runs {twice(hf)}). After it the first request of each cell added 0 programs and captured no trace: "
    f"10Eros-Max 6 s {first(eros, 'eros-b7-6s-4f'):.1f} s, HyperFlow 6 s {first(hf, 'hf-6s-8f'):.1f} s and 10 s "
    f"{first(hf, 'hf-10s-8f'):.1f} s. 10Eros-Max 10 s at 4 forwards stays at full resolution. [Authored by AI]"
)
