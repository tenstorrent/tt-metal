"""One running user's tokens from speculative rounds, behind the real server and plugin (host only, stand-in backend): the same requests to a plain server and to one
with HY41_SPEC must give the same ids. The stand-in's text depends on seed and history alone, so every reply can be compared, also those sampled on the host.

  tests/spec_serve.sh                                  starts both servers one after the other, runs everything (about 3 minutes)
  python -m ...tests.spec_serve --port N --save FILE   the requests; --against FILE compares

What it aims at: one request that is sampled on the device, on the host, and on the device again (a companion that forces host sampling comes and goes, structured
output behind the reasoning, logprobs, penalties), joining, leaving, hanging up, replies across block edges, the prefix cache after a stream."""
import asyncio
import json
import sys
from pathlib import Path

from models.autoports.tencent_hy4_1_flash.serve.checks.client import MODEL, adapter_stats, args, complete, prompt, session
from models.autoports.tencent_hy4_1_flash.serve.checks.stress import HOST_ONLY

SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "string", "maxLength": 12}}, "required": ["a", "b"]}


async def chat(http, port, **body):
    r = await http.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=dict(model=MODEL, **body))
    d = await r.json()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {str(d)[:300]}")
    m = d["choices"][0]
    return [m.get("token_ids"), m["message"].get("reasoning"), m["message"].get("reasoning_content"), m["message"]["content"], m["finish_reason"]]


async def requests(port):
    out, dev = {}, lambda seed: dict(temperature=0.9, seed=seed, ignore_eos=True)
    async with session() as http:

        async def put(name, r):
            r = await r
            out[name] = r if isinstance(r, list) else r.ids

        for i, n in enumerate((1, 3, 250, 256, 700, 2047)):
            await put(f"alone {n}", complete(http, port, prompt(n, i), 300 + 40 * i, **(dict(temperature=0.0, ignore_eos=True) if i % 3 == 0 else dev(i))))
        for i, how in enumerate(HOST_ONLY):  # alone, on the host throughout
            await put(f"host {how}", complete(http, port, prompt(90 + i, 50 + i), 40, temperature=0.9, seed=60 + i, **how))
        for i, how in enumerate(HOST_ONLY + [{}, dict(ignore_eos=True)]):  # a companion comes and goes three times
            # greedy beside one that forces the host: there a seed gives other tokens than on the devices, and which tokens these are depends on the moment
            how_main = dict(temperature=0.0, ignore_eos=True) if i < len(HOST_ONLY) else dev(i)
            main = asyncio.create_task(complete(http, port, prompt(200 + i, 100 + i), 700, **how_main))
            for k in range(3):
                await asyncio.sleep(0.25)
                await put(f"companion {i}.{k} {how}", complete(http, port, prompt(30 + 200 * k, 300 + 3 * i + k), 15 + 10 * k, temperature=0.9, seed=70 + k, **how))
            await put(f"beside {i} {how}", main)
        for i in range(8):  # hung up in the middle, and the next one takes the slot and the blocks
            gone = asyncio.create_task(complete(http, port, prompt(300, 500), 900, **dev(1)))
            await asyncio.sleep(0.15 + 0.07 * i)
            gone.cancel()
            await put(f"behind one that hung up {i}", complete(http, port, prompt(300, 500) + [7, 8, i], 260, **dev(i)))
        many = [asyncio.create_task(complete(http, port, prompt(100 + 30 * i, 700 + i), 60 + 50 * i, **dev(i))) for i in range(8)]  # 8 users, then fewer, one at the end
        for i, t in enumerate(many):
            await put(f"together {i}", t)
        for i in range(10):  # two for long (rounds in turns with HY41_SPEC_USERS); a third comes and goes, one of the two ends first or hangs up, another takes its place
            two = [asyncio.create_task(complete(http, port, prompt(120 + 37 * i + 300 * k, 1200 + 2 * i + k), 500 + 150 * k, **dev(80 + 2 * i + k))) for k in range(2)]
            await asyncio.sleep(0.8 + 0.1 * i)
            if i % 3 == 1:
                await put(f"third {i}", complete(http, port, prompt(200 + 90 * i, 1300 + i), 40, **dev(120 + i)))
            if i % 3 == 2:
                two.pop(0).cancel()
                two.append(asyncio.create_task(complete(http, port, prompt(2100 + 100 * i, 1300 + i), 300, **dev(120 + i))))
            for k, t in enumerate(two):
                await put(f"pair {i}.{k}", t)
        said = prompt(400, 900)
        for turn in range(5):  # a conversation: the prefix comes from a snapshot taken behind a stream
            r = await complete(http, port, said, 330, **dev(turn))
            out[f"turn {turn}"] = r.ids
            said = said + r.ids + prompt(20, 950 + turn)
        form = dict(type="json_schema", json_schema=dict(name="x", schema=SCHEMA))
        say = [dict(role="user", content="Say something.")]
        for i in range(6):
            think = dict(chat_template_kwargs=dict(reasoning_effort="high" if i % 2 else "no_think"))
            base = dict(messages=say, max_tokens=500, temperature=0.9, seed=20 + i, return_token_ids=True)
            await put(f"chat {i}", chat(http, port, **base, **think))
            await put(f"chat {i}, structured", chat(http, port, **base, **think, response_format=form))
            await put(f"chat {i}, logprobs", chat(http, port, **base, **think, logprobs=True, top_logprobs=2))
            await put(f"chat {i}, penalty", chat(http, port, **base, **think, frequency_penalty=0.4))
        await asyncio.sleep(1.2)
        await complete(http, port, [1, 2, 3], 5)
    return out


def main():
    ap = args(__doc__)
    ap.add_argument("--save")
    ap.add_argument("--against")
    a = ap.parse_args()
    out = asyncio.run(requests(a.port))
    s = adapter_stats(a.port)
    b, c = s.get("backend", {}), s
    print("RES", len(out), "replies,", sum(len(v[0] or []) if v and isinstance(v[0], (list, type(None))) else len(v) for v in out.values()), "ids; backend:", {k: b[k] for k in b if k.startswith(("spec", "decodes", "reloads", "snapshot"))})
    if a.save:
        Path(a.save).write_text(json.dumps(out))
    bad = 0
    if a.against:
        ref = json.loads(Path(a.against).read_text())
        for k in ref:
            if out.get(k) != ref[k]:
                bad += 1
                x, y = out.get(k) or [], ref[k]
                print(f"RES WRONG {k}: differs from the plain server at {next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))} of {len(y)}")
        print(f"RES {'PASS' if not bad else 'FAIL'}: {len(ref)} replies compared, {bad} differ")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
