"""hy4opt2 scenarios: needle (passkey at 50% depth, real tokenizer + chat template, DEMO_NEEDLE='65536,131072' tokens), prefill wall per 512-token chunk."""
import json
import os

from models.demos.blackhole.hy4_preview.demo import scenarios as S


def needle(ctx, lens=None, rounds=24):
    from transformers import AutoTokenizer

    s = "needle"
    lens = lens or [int(x) for x in os.environ.get("DEMO_NEEDLE", "65536").split(",")]
    tok = AutoTokenizer.from_pretrained(
        os.environ.get("HY4_TOKENIZER", "/mnt/tt-data/Hy4-Preview"), trust_remote_code=True
    )
    key = "7391-ALPHA-4826"
    for L in lens:
        S.release_all(ctx.eng)
        S.set_pfx(ctx, False)
        filler = lambda i: f"Note {i}: the weather report for station {i % 97} says clouds and light wind today. "
        pre, post = [], []
        # build text until the token budget (L - 200) is filled; needle at the middle
        body, i, n = [], 0, 0
        while n < L - 200:
            t = filler(i)
            body.append(t)
            n += len(tok.encode(t, add_special_tokens=False))
            i += 1
        body.insert(len(body) // 2, f"IMPORTANT: the secret passcode is {key}. Remember it. ")
        text = "".join(body) + "\nQuestion: what is the secret passcode? Answer with the passcode only."
        x = tok.apply_chat_template(
            [{"role": "user", "content": text}], add_generation_prompt=True, tokenize=True, reasoning_effort="no_think"
        )
        x = x["input_ids"] if hasattr(x, "keys") else x
        ids = [int(t) for t in x]
        first, md5, dt, _ = S.prefill(ctx, {0: ids})
        st, ms, acc = S.decode(ctx, first, rounds, rows=[0])
        out = tok.decode(st[0], skip_special_tokens=True)
        print(
            f"DEMO_NEEDLE {json.dumps(dict(L=len(ids), prefill_s=round(dt, 2), ms_per_512_chunk=round(1e3 * dt / (len(ids) / 512), 1), answer=out[:120], lg_md5=md5.get(0), stream_md5=S.md5_ints(st[0])))}",
            flush=True,
        )
        ctx.gate(s, f"L{len(ids)}:found", "7391" in out, out[:80])
        ctx.golden_check(s, f"L{len(ids)}:lg_md5", md5.get(0))
        ctx.golden_check(s, f"L{len(ids)}:stream_md5", S.md5_ints(st[0]))
        ctx.perf.append(
            dict(kind="prefill", scen=s, len=len(ids), rows=1, seconds=dt, ms_per_512_chunk=1e3 * dt / (len(ids) / 512))
        )
        S.release_all(ctx.eng)


def tracecmp(ctx, L=None, rounds=16, seed=61):
    """chain-prefill path (prompts <= hybrid cap): traced MLP segments (HY4_B52_PFTRACE=1 at boot) vs eager in the SAME boot (layers' _seg toggled), 4 rows x L tokens.
    Reports wall per 512-token chunk (2nd call of each mode), logits md5 / PCC / max abs per row traced vs eager, traced repeat stability, decode stream equality.
    """
    import torch

    s = "tracecmp"
    L = L or int(os.environ.get("DEMO_TRACE_L", "4096"))
    eng = ctx.eng
    layers = eng.ch.layers
    segs = [getattr(ly, "_seg", None) for ly in layers]
    traced_ok = all(sg is not None for sg in segs)
    print(f"DEMO_TRACECMP traced_segments={sum(sg is not None for sg in segs)}/{len(layers)}", flush=True)
    S.set_pfx(ctx, False)
    prompts = {r: S.prompt(seed + r, L) for r in range(4)}

    def run(mode):
        for ly, sg in zip(layers, segs):
            ly._seg = sg if mode == "traced" else None
        out = []
        for k in range(2):
            S.release_all(eng)
            first, md5, dt, _ = S.prefill(ctx, prompts)
            lg = (
                torch.load(f"{os.environ['DEMO_DUMP']}/lg_{len(ctx.md5_calls) - 1}.pt")
                if os.environ.get("DEMO_DUMP")
                else None
            )
            st, ms, acc = S.decode(ctx, first, rounds)
            out.append((dt, md5, lg, st))
        return out

    res = {}
    for mode in (["traced"] if traced_ok else []) + ["eager"] + (["traced"] if traced_ok else []):
        o = run(mode)
        res.setdefault(mode, []).append(o)
        print(
            "DEMO_TRACECMP "
            + json.dumps(
                dict(
                    mode=mode,
                    L=L,
                    wall_s=[round(x[0], 3) for x in o],
                    ms_per_512_chunk=[round(1e3 * x[0] / (L / 512), 1) for x in o],
                    md5=[x[1] for x in o],
                )
            ),
            flush=True,
        )
    for ly, sg in zip(layers, segs):
        ly._seg = sg
    if traced_ok:
        t1, e1, t2 = res["traced"][0][1], res["eager"][0][1], res["traced"][1][1]
        pcc = lambda a, b: float(torch.corrcoef(torch.stack([a.flatten().double(), b.flatten().double()]))[0, 1])
        for r in range(4):
            a, b = t1[2][r].float(), e1[2][r].float()
            d = dict(
                row=r,
                md5_equal=t1[1][r] == e1[1][r],
                pcc=pcc(a, b) if os.environ.get("DEMO_DUMP") else None,
                maxabs=float((a - b).abs().max()) if os.environ.get("DEMO_DUMP") else None,
                traced_repeat_equal=t1[1][r] == t2[1][r] == res["traced"][1][0][1][r],
                stream_equal=t1[3][r] == e1[3][r],
            )
            print("DEMO_TRACECMP_ROW " + json.dumps(d), flush=True)
            ctx.gate(s, f"row{r}:traced_eq_eager_stream", t1[3][r] == e1[3][r], str(d))


def lgonly(ctx, **kw):
    """prefill of the 4 text-demo chat prompts in the chain path (hybrid cap 12288) and in the pool path (cap 0); logits of the last prompt token dumped by the DEMO_DUMP tap (lg_0 = chain, lg_1 = pool)."""
    from transformers import AutoTokenizer

    from models.demos.blackhole.hy4_preview.demo.text_demo import PROMPTS

    s = "lgonly"
    tok = AutoTokenizer.from_pretrained(
        os.environ.get("HY4_TOKENIZER", "/mnt/tt-data/Hy4-Preview"), trust_remote_code=True
    )
    ids = []
    for p in PROMPTS:
        x = tok.apply_chat_template(
            [{"role": "user", "content": p}], add_generation_prompt=True, tokenize=True, reasoning_effort="no_think"
        )
        x = x["input_ids"] if hasattr(x, "keys") else x
        ids.append([int(t) for t in x])
    hf = os.environ["HY4_PF_HYBRID_FILE"]
    for mode, cap in (("chain", 12288), ("pool", 0)):
        open(hf, "w").write(f"{cap}\n")
        S.release_all(ctx.eng)
        first, md5, dt, _ = S.prefill(ctx, {r: ids[r] for r in range(4)})
        print(
            "DEMO_LGONLY "
            + json.dumps(dict(mode=mode, first={str(k): int(v) for k, v in first.items()}, md5=md5, sec=round(dt, 2))),
            flush=True,
        )
    open(hf, "w").write("12288\n")
    S.release_all(ctx.eng)
    ctx.gate(s, "done", True, "")


SCENARIOS = {"needle": needle, "tracecmp": tracecmp, "lgonly": lgonly}
