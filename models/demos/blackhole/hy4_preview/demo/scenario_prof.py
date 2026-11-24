# hy4prof (2026-11-24): prefill cost / occupancy probes for the Hy4 engine, in-process (no vLLM). Scenarios: pfprof, occ.
import json
import os
import tempfile
import time

from models.demos.blackhole.hy4_preview.demo import scenario_chunked as SC
from models.demos.blackhole.hy4_preview.demo import scenarios as S

R = S.R


def _hyb(ctx, cap):
    if getattr(ctx, "hybrid_file", None) is None:
        ctx.hybrid_file = tempfile.NamedTemporaryFile("w", suffix=".hybrid", delete=False).name
    with open(ctx.hybrid_file, "w") as f:
        f.write(f"{cap}\n")
    os.environ["HY4_PF_HYBRID_FILE"] = ctx.hybrid_file


def pfprof(ctx, cases=None, seed=21):
    """DEMO_PFPROF='hyb:rows:len,...' (hyb = hybrid cap written to the live file: 0 = pool path, 12288 = chain for prompts <= cap).
    One cold prefill call per case (prefix cache off); prints DEMO_PFPROF json with wall seconds and ms/token (per computed token over all rows and per longest row).
    """
    eng = ctx.eng
    S.set_pfx(ctx, False)
    cases = cases or os.environ.get("DEMO_PFPROF", "0:1:16384,0:4:16384").split(",")
    for c in cases:
        hyb, rows, L = (int(x) for x in c.split(":"))
        _hyb(ctx, hyb)
        S.release_all(eng)
        pr = {r: S.prompt(seed + r, L) for r in range(rows)}
        f, _, dt, _ = S.prefill(ctx, pr)
        d = dict(
            hyb=hyb,
            rows=rows,
            len=L,
            wall=round(dt, 3),
            ms_per_tok_total=round(1e3 * dt / (L * rows), 3),
            ms_per_tok_row=round(1e3 * dt / L, 3),
        )
        print("DEMO_PFPROF " + json.dumps(d), flush=True)
        ctx.perf.append(dict(kind="pfprof", **d))
        S.release_all(eng)
    ctx.gate("pfprof", "done", True, str(len(cases)))


def occ(ctx, L=32768, arms=None, dec_len=2048, seed=31):
    """3 short decoders (rows 0-2) + one long cold prompt on row 3. arms 'mono' (one blocking prefill call) or 'n:m' (n chunks then m decode rounds: the interleave unit).
    Reports prefill wall, decode-active fraction of the window, decode tokens/s over the window and per-token prefill cost.
    """
    eng = ctx.eng
    S.set_pfx(ctx, False)
    SC._hybrid_off(ctx)
    arms = arms or os.environ.get("DEMO_OCC", "mono,4:8,1:8").split(",")
    short = {r: S.prompt(seed + r, dec_len) for r in range(3)}
    L3 = S.prompt(seed + 9, L)
    for a in arms:
        S.release_all(eng)
        f, _, _, _ = S.prefill(ctx, short)
        dec = {r: [f[r]] for r in range(3)}
        # decode alone reference for this arm (rate of the 3 decoders, no prefill)
        t = time.perf_counter()
        n0 = sum(SC._round(eng, dec, [0, 1, 2]) for _ in range(16))
        alone = n0 / (time.perf_counter() - t)
        if a == "mono":
            t = time.perf_counter()
            fm, _, dt, _ = S.prefill(ctx, {3: L3})
            wall = time.perf_counter() - t
            d = dict(
                arm=a,
                L=L,
                wall=round(wall, 2),
                prefill_s=round(dt, 2),
                chunk_wall=round(dt, 2),
                round_wall=0.0,
                rounds=0,
                dec_tokens=0,
                active_frac=0.0,
                dec_tok_s_window=0.0,
            )
        else:
            n, m = (int(x) for x in a.split(":"))
            h = eng.prefill_begin({3: L3})
            r = SC._drive(ctx, [h], n, m, dec, [0, 1, 2])
            eng.prefill_end(h)
            d = dict(
                arm=a,
                L=L,
                wall=round(r["wall"], 2),
                chunk_wall=round(r["chunk_wall"], 2),
                round_wall=round(r["round_wall"], 2),
                rounds=r["rounds"],
                dec_tokens=r["dec_tokens"],
                active_frac=round(r["round_wall"] / r["wall"], 3),
                dec_tok_s_window=round(r["dec_tokens"] / r["wall"], 2),
            )
        d["prefill_ms_per_tok"] = round(1e3 * d["chunk_wall"] / L, 3)
        d["dec_alone_tok_s"] = round(alone, 2)
        print("DEMO_OCC " + json.dumps(d), flush=True)
        ctx.perf.append(dict(kind="occ", **d))
    S.release_all(eng)
    ctx.gate("occ", "done", True, str(arms))


SCENARIOS = {"pfprof": pfprof, "occ": occ}
