# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Token files for `make_goldens.py ids` from replies the served model wrote, taken from the eval proxy's log.

  python own_texts.py list    LOG                                     # conversations, tokens, whether ids were recorded
  python own_texts.py reply   LOG NAME=ITEM[:MAX_TOKENS] ...          # one-turn replies, optionally only their head
  python own_texts.py session LOG NAME=ITEM --total 33152             # an agent's conversation, cut at --total tokens
  python own_texts.py served  LOG NAME --total 36864                  # as session, for logs with served ids: every reply as generated
  python own_texts.py prompt  NAME --total 131072 --reply 640         # a long prompt of repository files, <work>/own/NAME_prompt.json
  python own_texts.py ask     NAME --port 8000                        # sends it to the server; the end is then the model's
  python own_texts.py calib   LOG ITEM[:MAX_TOKENS] ... --out DIR     # calibration set for gptq.py; the own_* goldens go along, held out
  python own_texts.py pair    DIR ID=NAME                             # one calib_prompts.py reply twice: ids as served, and tokenised again

Writes <work>/own/NAME.json: ids, mask (1 = written by the model), source. A mask covers what the model generated: from after the
template's <think> to its closing token, never the template, the user, or tool output. An assistant turn that no logged reply matches is
not masked. Ids are the served ones where the log has them (proxy.py). Otherwise the text is tokenised again: the
prompt must have the served number of tokens and everything must decode to the same text. The model does not always split words as the
tokeniser does, so a reply may then have fewer tokens than were served; `source` says how many.
"""
import argparse
import json
import os
import subprocess
import sys
import urllib.request

import numpy as np

import texts

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "evals"))
import proxy  # noqa: E402

OUT = "/home/ttuser/bringup-hy41-opus56/work/own"
THINK, UNTHINK, END = "<think:opensource>", "</think:opensource>", "<｜hy_end:opensource｜>"


class Tok(texts.Tok):
    def enc(self, s):
        return self.t.encode(s, add_special_tokens=False)

    def dec(self, ids):
        return self.t.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def text(self, messages, tools, start):
        return self.t.apply_chat_template(messages, tools=tools, chat_template=self.template, tokenize=False,
                                          add_generation_prompt=start)  # fmt: skip


def args_of(call):
    f = call.get("function", call)
    a = f.get("arguments")
    try:
        a = json.loads(a) if isinstance(a, str) else a
    except ValueError:
        pass
    return f.get("name"), a


def message(m):
    """The template wants parsed arguments, as the server passes them."""
    calls = [{**c, "function": {"name": args_of(c)[0], "arguments": args_of(c)[1]}} for c in m.get("tool_calls") or []]
    return {**m, "tool_calls": calls} if calls else {k: v for k, v in m.items() if k != "tool_calls"}


def key(m):
    return json.dumps([(m.get("content") or "").strip(), [args_of(c) for c in m.get("tool_calls") or []]], sort_keys=True)


def reasoning(m):
    return m.get("reasoning") or m.get("reasoning_content") or ""


def one_turn(tok, r):
    """(ids, mask, note) of the prompt and the reply of one record."""
    q, y = r["request"], r["reply"]
    u = y["usage"]
    if y.get("token_ids") and y.get("prompt_token_ids"):
        p, o = y["prompt_token_ids"], y["token_ids"]
        assert (len(p), len(o)) == (u["prompt_tokens"], u["completion_tokens"])
        note = "ids as served"
    else:
        s = tok.text([message(m) for m in q["messages"]], q.get("tools"), True)
        a = tok.text([message(m) for m in q["messages"]] + [message({"role": "assistant", **y})], q.get("tools"), False)
        assert a.startswith(s), "the reply does not continue the prompt"
        p, o = tok.enc(s), tok.enc(a[len(s) :])
        assert len(p) == u["prompt_tokens"], ("prompt tokens", len(p), u["prompt_tokens"])
        assert tok.dec(p) == s and tok.dec(o) == a[len(s) :], "decoding does not give the text back"
        if y["finish_reason"] == "length":
            o = o[:-1]  # cut off by the cap: the closing token is the template's
        note = f"tokenised again: reply {len(o)} tokens, served {u['completion_tokens']}; prompt equal, text equal"
    return np.array(p + o), np.array([0] * len(p) + [1] * len(o)), note


def session(tok, recs, total):
    """The longest conversation among one item's records: (ids, mask, note). Turns are the model's where a reply matches."""
    said = {key(r["reply"]): reasoning(r["reply"]) for r in recs}
    last = max(recs, key=lambda r: r["reply"]["usage"]["prompt_tokens"])
    ids, mask, note = one_turn(tok, last)
    n = last["reply"]["usage"]["prompt_tokens"]
    turns = [m for m in last["request"]["messages"] if m["role"] == "assistant"]
    roles, marks = tok.roles(ids[:n]), []
    think, unthink = tok.enc(THINK)[0], tok.enc(UNTHINK)[0]
    edges = np.flatnonzero(np.diff(np.concatenate([[0], roles == 2, [0]]).astype(int)))
    spans = list(zip(edges[::2], edges[1::2]))
    if spans and spans[-1][1] == n and ids[n - 1] == think:
        spans.pop()  # the open turn: the reply itself
    assert len(spans) == len(turns), (len(spans), len(turns))
    foreign = dropped = 0
    for (a, b), m in zip(spans, turns):
        assert ids[a] == think
        if key(m) not in said:
            foreign += 1
            continue
        a += 1
        if ids[a] == unthink:  # the agent did not send the reasoning back: the empty tags are the template's
            dropped += bool(said[key(m)])
            a += 1
        mask[a:b] = 1
        marks.append((int(a), int(b)))
    ids, mask = ids[:total], mask[:total]
    return ids, mask, (f"{note}; {len(turns) + 1} assistant turns, {foreign} not by the model (unmasked), "
                       f"{dropped} without their reasoning; cut at {len(ids)}")  # fmt: skip


def served(tok, recs, total, lo=16384):
    """Of a log with served ids, the conversation with the most tokens of the model between `lo` and `total`: (ids, mask, note). The agent sends
    earlier replies back as text, which the server tokenises again, often differently. Here every reply stands with the ids the model generated,
    everything else as in the last prompt; a reply whose text is not equal is left as it is and not masked."""
    talks, best = {}, None
    for r in recs:
        talks.setdefault(json.dumps(next(m for m in r["request"]["messages"] if m["role"] == "user")), []).append(r)
    think = tok.enc(THINK)[0]
    for rs in talks.values():
        last = max(rs, key=lambda r: r["reply"]["usage"]["prompt_tokens"])
        said, p = {key(r["reply"]): r["reply"]["token_ids"] for r in rs}, np.array(last["reply"]["prompt_token_ids"])
        edges = np.flatnonzero(np.diff(np.concatenate([[0], tok.roles(p) == 2, [0]]).astype(int)))
        spans, turns = list(zip(edges[::2], edges[1::2]))[:-1], [m for m in last["request"]["messages"] if m["role"] == "assistant"]
        assert len(spans) == len(turns) and p[-1] == think, (len(spans), len(turns))
        ids, mask, at, other, again = [], [], 0, 0, 0
        for (a, b), m in zip(spans, turns):
            assert p[a] == think
            old, new = p[a + 1 : b].tolist(), said.get(key(m))
            mine = new is not None and tok.dec(new) == tok.dec(old)
            other, again = other + (not mine), again + (mine and new != old)
            ids += p[at : a + 1].tolist() + (new if mine else old)
            mask += [0] * (a + 1 - at) + [int(mine)] * (len(ids) - len(mask) - (a + 1 - at))
            at = b
        ids += p[at:].tolist() + last["reply"]["token_ids"]
        mask += [0] * (len(p) - at) + [1] * len(last["reply"]["token_ids"])
        n = sum(mask[lo:total])
        if best is None or n > best[0]:
            best = n, np.array(ids), np.array(mask), (f"last request {last['uid']}, {len(turns) + 1} replies, {other} not matched (unmasked), the others with the ids "
                                                      f"as generated, {again} of them tokenised otherwise in the later prompts")  # fmt: skip
    _, ids, mask, note = best
    return ids[:total], mask[:total], f"{note}; cut at {min(total, len(ids))} of {len(ids)}, temperature 0.9"


PROMPTS = {  # folders, endings, seed, question
    "": (["tech_reports", "docs", "tt_metal/api"], (".md", ".rst", ".hpp", ".h"), 20261226,
         "The files above come from one repository. Name the three places where a document and a header disagree or leave out something a "
         "kernel author must know, quote the lines, and say what you would change."),
    "own_131k_b": (["ttnn/cpp/ttnn/operations", "tt_metal/programming_examples", "tt_metal/hw/inc", "ttnn/tutorials"], (".cpp", ".hpp", ".h", ".md", ".py"), 20261227,
                   "The files above come from one repository. In the style of the operations shown there, write a new device operation for interleaved "
                   "tensors in tile layout: `masked_scale(input, mask, factor)`, which returns input * factor where the mask is not zero and input "
                   "elsewhere. Give the complete code of every file: the reader, compute and writer kernels, the program factory with several cores, "
                   "the operation's checks and output spec, the Python binding, and a pytest file with at least five cases. After each file explain which "
                   "of the files above you followed and why, and name the mistakes that are easiest to make there."),
    # only if the reply to own_131k_b has fewer than 1500 tokens
    "own_131k_b2": (["ttnn/cpp/ttnn/operations", "tt_metal/programming_examples", "tt_metal/hw/inc", "ttnn/tutorials"], (".cpp", ".hpp", ".h", ".md", ".py"), 20261228,
                    "The files above come from one repository. Write a tool in Python, with the complete code, that reads the kernels among these files and "
                    "checks for each circular buffer that what is reserved, pushed, waited for and popped fits together. Explain the parser, the rules and "
                    "their limits, show its output for six of the kernels above, and add unit tests for every rule."),
}  # fmt: skip


def long_prompt(tok, name, total, reply):
    """One user turn: files of the base commit, then the question. Exactly total - reply tokens, <think> included. No file twice: what an
    earlier prompt or long32k used is left out."""
    where, ends, seed, ask = PROMPTS.get(name, PROMPTS[""])
    names = subprocess.run(["git", "-C", texts.REPO, "ls-tree", "-r", "--name-only", texts.BASE, *where],
                           capture_output=True, text=True, check=True).stdout.splitlines()  # fmt: skip
    old = {f[0] for f in texts.LONG_FILES} | ({f for n in ("own_131k", "own_131k_b") if n != name and os.path.exists(f"{OUT}/{n}_prompt.json") for f in json.load(open(f"{OUT}/{n}_prompt.json"))["files"]} if name != "own_131k" else set())
    names = [n for n in names if n.endswith(ends) and (name == "own_131k" or n not in old)]
    marks = {"open": "Read these files.\n\n", "close": "\n\n" + ask}
    wrap = lambda body: tok.text([{"role": "user", "content": marks["open"] + body + marks["close"]}], None, True)
    want, parts, used, n = total - reply, [], [], len(tok.enc(wrap("")))
    for f in np.random.default_rng(seed).permutation(names):
        t = texts.repo_file(str(f))
        if t and 1500 < len(t) < 60000:
            parts.append(f"=== {f}\n{t.rstrip()}\n\n")
            used.append(str(f))
            n += len(tok.enc(parts[-1]))
            if n > want + 200:
                break
    assert n > want + 200, f"only {n} tokens"
    body = "".join(parts)
    lo, hi = 0, len(body)  # the longest head of the files that still fits, then single characters to the exact count
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if len(tok.enc(wrap(body[:mid]))) <= want else (lo, mid - 1)
    ids = tok.enc(wrap(body[:lo]))
    for k in range(200):
        ids = tok.enc(wrap(body[:lo] + "\n" + " x" * k)) if len(ids) != want else ids
    assert len(ids) == want, (len(ids), want)
    os.makedirs(OUT, exist_ok=True)
    json.dump({"ids": ids, "reply": reply, "files": used}, open(f"{OUT}/{name}_prompt.json", "w"))
    print(f"{name}_prompt: {len(ids)} tokens, {len(used)} files; {reply} tokens left for the reply")


def ask(tok, name, port):
    assert not os.path.exists(f"{OUT}/{name}.json"), f"{name} has its reply already: one run, no second draw"
    z = json.load(open(f"{OUT}/{name}_prompt.json"))
    body = dict(model="tencent/Hy4.1-flash", prompt=z["ids"], max_tokens=z["reply"], temperature=0.9, top_p=1.0, return_token_ids=True)
    q = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    c = json.load(urllib.request.urlopen(q, timeout=3600))["choices"][0]
    o = c["token_ids"]
    assert c["prompt_token_ids"] in (None, z["ids"]) and o, "the server used other prompt ids"
    ids, mask = np.array(z["ids"] + o), np.array([0] * len(z["ids"]) + [1] * len(o))
    write(tok, name, f"{OUT}/{name}_prompt.json", "-", ids, mask, f"ids as served; finish_reason {c['finish_reason']}, temperature 0.9")
    print(f"reply {len(o)} tokens, {c['finish_reason']}")


def calib(tok, log, by, items, out):
    """<out>/NN/{tokens,roles}.npy and sources.json as calib_texts.py writes them. No item of an own_* golden is taken."""
    from goldens import ROOT, Golden

    held = {t: json.load(open(f"{ROOT}/{t}/source.json"))["source"] for t in sorted(os.listdir(ROOT)) if t.startswith("own_")}
    os.makedirs(out)
    seqs = []

    def add(ids, roles, kind, source, held_out):
        d = f"{out}/{len(seqs):02d}"
        os.makedirs(d)
        np.save(f"{d}/tokens.npy", ids)
        np.save(f"{d}/roles.npy", roles)
        seqs.append({"seq": len(seqs), "kind": kind, "T": len(ids), "source": source, "held_out": held_out})
        print(seqs[-1])

    for n in items:
        item, _, top = n.partition(":")
        assert not any(item in v for v in held.values()), f"{item} belongs to a golden"
        assert len(by[item]) == 1
        ids, mask, note = one_turn(tok, by[item][0])
        k = int(top) if top else len(ids)
        add(ids[:k], np.where(mask[:k], 2, 1).astype(np.int8), "reply", f"{os.path.abspath(log)} item {item}, {min(k, len(ids))} of {len(ids)} tokens: {note}", False)
    for t in held:
        g = Golden(t)
        add(g.tokens, g.roles, "golden", t, True)
    json.dump({"sequences": seqs}, open(f"{out}/sources.json", "w"), indent=1)


def pair(tok, d, named):
    """The same reply as two token files: the ids the server returned, and the ids of its text tokenised again. The fp32
    excess (sampled.py) of the two differs by what re-tokenising costs, the share of the 0.032 nats that is not the formats."""
    for n in named:
        item, _, name = n.partition("=")
        z = json.load(open(f"{d}/replies/{item}/source.json"))
        ids = np.load(f"{d}/replies/{item}/tokens.npy")
        assert len(ids) == z["T"] and z["reply"] == len(ids) - z["prompt"]
        p, o = ids[: z["prompt"]].tolist(), ids[z["prompt"] :].tolist()
        text = tok.dec(o)
        again = tok.enc(text)
        if z["finish_reason"] == "length":
            again = again[: len(o)]  # cut off by the cap: no closing token to find
        note = f"{z['kind']}, thinking {'on' if z['think'] else 'off'}, {z['finish_reason']}"
        write(tok, f"{name}_served", f"{d}/replies/{item}", item, np.array(p + o), np.array([0] * len(p) + [1] * len(o)),
              f"ids as served; {note}")  # fmt: skip
        write(tok, f"{name}_retok", f"{d}/replies/{item}", item, np.array(p + again),
              np.array([0] * len(p) + [1] * len(again)),
              f"reply tokenised again: {len(again)} tokens, served {len(o)}, text {'equal' if tok.dec(again) == text else 'DIFFERENT'}; {note}")  # fmt: skip


def write(tok, name, log, item, ids, mask, note):
    assert mask.any() and len(ids) == len(mask)
    os.makedirs(OUT, exist_ok=True)
    src = f"{os.path.abspath(log)} item {item}: {note}"
    json.dump({"ids": ids.tolist(), "mask": mask.astype(int).tolist(), "source": src}, open(f"{OUT}/{name}.json", "w"))
    open(f"{OUT}/{name}.txt", "w").write(tok.dec(ids.tolist()))
    after = int(mask[2049:].sum())
    print(f"{name}: {len(ids)} tokens, the model's {int(mask.sum())}, of them past 2048: {after}, in the last 512: "
          f"{int(mask[-512:].sum())} | {src}")  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["list", "reply", "session", "prompt", "ask", "calib", "pair", "served"])
    ap.add_argument("log", help="the proxy's log; for prompt and ask: NAME")
    ap.add_argument("named", nargs="*")
    ap.add_argument("--total", type=int, default=33152)
    ap.add_argument("--out", help="calib: folder, new")
    ap.add_argument("--reply", type=int, default=640)
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    if a.what == "prompt":
        return long_prompt(Tok(), a.log, a.total, a.reply)
    if a.what == "ask":
        return ask(Tok(), a.log, a.port)
    if a.what == "pair":
        return pair(Tok(), a.log, a.named)
    by = {}
    prompts = proxy.prompt_ids(a.log) if hasattr(proxy, "prompt_ids") else {}
    for r in proxy.read_log(a.log):
        if r["status"] == 200 and r["reply"] and r["reply"]["usage"]:
            r["reply"]["prompt_token_ids"] = prompts.get(r["uid"])
            by.setdefault(r["item"] or r["first_user"][:60], []).append(r)
    if a.what == "list":
        for k, v in by.items():
            u = max((r["reply"]["usage"] for r in v), key=lambda u: u["total_tokens"])
            print(k, "requests", len(v), "longest", u["prompt_tokens"], "+", u["completion_tokens"],
                  "ids recorded" if v[0]["reply"].get("token_ids") else "text only")  # fmt: skip
        return
    tok = Tok()
    if a.what == "served":
        return write(tok, a.named[0], a.log, "-", *served(tok, [r for v in by.values() for r in v], a.total))
    if a.what == "calib":
        return calib(tok, a.log, by, a.named, a.out)
    for n in a.named:
        name, item = n.split("=", 1)
        if a.what == "session":
            write(tok, name, a.log, item, *session(tok, by[item], a.total))
        else:
            item, _, top = item.partition(":")
            assert len(by[item]) == 1, "several replies: which one?"
            ids, mask, note = one_turn(tok, by[item][0])
            if top and int(top) < len(ids):
                ids, mask, note = ids[: int(top)], mask[: int(top)], f"{note}; first {top} of {len(ids)} tokens"
            write(tok, name, a.log, item, ids, mask, note)


if __name__ == "__main__":
    main()
