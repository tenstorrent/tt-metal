# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Does the served model find what stands far back in a very long prompt? Four facts of our own invention, each with a name and a number that nobody can guess, stand at
5, 35, 65 and 95 % of a prompt of repository files (ref/long_text.py makes the text); each is asked for in a request of its own behind the same prefix, which the
first request puts into the prefix cache. A fifth question asks for a fact of the same kind that is not in the text: the answer must say so.

  python -m models.autoports.tencent_hy4_1_flash.serve.checks.needles --port N [--tokens 131072 1040384] [--seed 1]

Per length: how many were found, where, tokens taken from the cache, times. Exit 1 if a fact is missed, a number is invented for the fifth, or a question did not
start at the cached prefix. About 5 minutes at 1,040,384 tokens, most of it the first reading. Run it alone."""
import asyncio
import json
import random
import sys

import numpy as np
import tokenizers

from .client import WORK, args, complete, get, report, session

NAMES = ("Varnholt", "Ostrelle", "Quimbary", "Tessoway", "Marrowick", "Ildenfoss", "Corvane", "Brathmoor", "Yselind", "Pellucar")
THINGS = ("lighthouse", "seed vault", "clock tower", "ferry landing", "weather station", "paper mill", "tram depot", "salt works", "observatory", "grain exchange")
END = "\n\n[The files end here.]\n\n{q}<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>"
ASK = "Somewhere between these files stands a note about the {thing} of {name}. What is the entry code written there? If there is no such note, answer: no such note. Answer in one sentence."


def build(tok, body, n, seed):
    """-> (n prompt ids that all questions share, [(name, thing, code, position)], the one that is not there)"""
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    rng = random.Random(f"{seed} {n}")
    pick = [(a, b, f"{rng.choice('BDFGKLMNPRTV')}{rng.choice('AEIOU')}{rng.choice('BDFGKLMNPRTV')}-{rng.randrange(10000, 99999)}") for a, b in zip(rng.sample(NAMES, 5), rng.sample(THINGS, 5))]
    out, facts, src = [], [], 0
    for share, (name, thing, code) in zip((0.05, 0.35, 0.65, 0.95), pick):
        at = src + int(share * n) - len(out)
        while "===" not in tok.decode([int(body[at])]) and at < len(body) - 1:  # in front of the next file
            at += 1
        out += [int(x) for x in body[src:at]]
        facts.append((name, thing, code, len(out)))
        out += enc(f"Note: the entry code for the {thing} of {name} is {code}.\n\n")
        src = at
    out += [int(x) for x in body[src : src + n - len(out)]]
    assert len(out) == n and all(f[3] < 0.99 * n for f in facts), (len(out), n, facts)
    return out, facts, pick[4]


async def run(a, tok, body):
    result, bad = {}, []
    tail = lambda name, thing: tok.encode(END.format(q=ASK.format(name=name, thing=thing)), add_special_tokens=False).ids
    async with session() as http:
        for n in a.tokens:
            assert n % 2048 == 0 and n + 4096 <= a.context, f"{n} tokens: a multiple of 2048, with 4096 left for question and answer of {a.context}"
            ids, facts, absent = build(tok, body, n, a.seed)
            first = await complete(http, a.port, ids + tail("Nowhere", "gate")[-16:], 1, temperature=0.0)  # ends in the block behind the prefix: its snapshot is at n
            rows = []
            for name, thing, code, at in facts + [(*absent, None)]:
                r = await complete(http, a.port, ids + tail(name, thing), a.reply, temperature=0.0)
                said = r.text.split("</think:opensource>")[-1]
                good = code in said if at is not None else "no such note" in said.lower() and not any(f[2] in said for f in facts)
                rows.append(dict(at=at, share=None if at is None else round(at / n, 3), code=code, found=good, cached=r.cached, first_token_s=round(r.ttft, 2), tokens=len(r.ids), finish=r.finish, said=said.strip()[-200:]))
                bad += [] if good and r.cached >= n else [(n, at)]
                print(f"{n} tokens, {'not in the text' if at is None else f'at {at}'}: {'ok' if good else 'WRONG'}, {r.cached} from the cache, first token {r.ttft:.2f} s, {len(r.ids)} tokens at {r.rate:.0f}/s: {said.strip()[-120:]!r}", flush=True)
            result[n] = dict(read_s=round(first.ttft, 1), found=sum(r["found"] for r in rows[:4]), of=4, absent_ok=rows[4]["found"], rows=rows)
            print(f"{n} tokens read in {first.ttft:.1f} s; {result[n]['found']} of 4 found", flush=True)
    return result, bad


def main():
    ap = args(__doc__)
    ap.add_argument("--tokens", type=int, nargs="+", default=[131072, 1040384])
    ap.add_argument("--reply", type=int, default=3000, help="most tokens of an answer, thinking included")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--dry", metavar="SNAPSHOT", help="no server: only build the prompts, with this snapshot's tokenizer, and show the notes in their places")
    a = ap.parse_args()
    body = np.load(WORK / "own/long1m.npz")["body"]
    cfg = None if a.dry else json.loads(get(a.port, "/server_info?config_format=json"))["vllm_config"]["model_config"]
    tok, a.context = tokenizers.Tokenizer.from_file(f"{a.dry or cfg['model']}/tokenizer.json"), 1 << 20 if a.dry else cfg["max_model_len"]
    if a.dry:
        for n in a.tokens:
            ids, facts, absent = build(tok, body, n, a.seed)
            for f in facts:
                print(n, f, repr(tok.decode(ids[f[3] - 12 : f[3] + 40], skip_special_tokens=False)))
            print(n, "absent", absent, "in the text:", absent[2] in tok.decode(ids), "; each code once:", all(tok.decode(ids).count(f[2]) == 1 for f in facts))
        return
    result, bad = asyncio.run(run(a, tok, body))
    report(a, dict(result={str(k): v for k, v in result.items()}, bad=bad))
    print("RES", f"FAIL {bad}" if bad else "PASS")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
