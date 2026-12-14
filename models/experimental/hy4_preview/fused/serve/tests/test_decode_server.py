# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The decode-only server (decode_server.py) over HTTP on the scripted chat model: chat and raw completions,
streaming and not, usage, max_tokens / max_completion_tokens, stop strings and ids, reasoning / content split,
refusals (logprobs, n, echo, too long, bad template arguments), concurrent requests on few rows, a client that
goes away, a model that fails. CPU only."""

import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from models.experimental.hy4_preview.fused.serve.decode_server import TextStream, load_factory
from models.experimental.hy4_preview.fused.serve.prompt import PromptEncoder
from models.experimental.hy4_preview.fused.serve.scripted_model import ScriptedChatModel, gpqa_letter, gpqa_reply
from models.experimental.hy4_preview.fused.serve.tests.serving import MODEL_DIR, Running

Q = "Which planet is the largest?\n\nA) Mars\nB) Jupiter\nC) Venus\nD) Mercury"
USER = [{"role": "user", "content": Q}]
END = "</think:opensource>"


@pytest.fixture(scope="module")
def srv():
    with Running(lambda: ScriptedChatModel(MODEL_DIR, rows=4, max_positions=512)) as s:
        yield s


@pytest.fixture(scope="module")
def enc():
    return PromptEncoder(MODEL_DIR)


def expected(enc, messages, **kw):
    """(prompt ids, reasoning text, content text, reply ids) of the scripted model for a chat body."""
    body = {"messages": messages, **kw}
    text = enc.render(body)
    ids = enc.encode_whole(text).tolist()
    reply = gpqa_reply(text)
    reasoning, sep, content = reply.partition(END)
    if not sep:
        reasoning, content = "", reply
    return ids, reasoning, content, enc.tokenizer.encode(reply, add_special_tokens=False).ids


def test_chat_thinking_not_streamed(srv, enc):
    ids, reasoning, content, reply_ids = expected(enc, USER)
    r = srv.chat(USER, return_token_ids=True)
    assert r.status_code == 200 and r.headers["X-Hy4-Sampling"] == "greedy"
    d = r.json()
    assert d["object"] == "chat.completion" and d["model"] == "hy4-test" and len(d["choices"]) == 1
    c = d["choices"][0]
    assert c["finish_reason"] == "stop" and c["message"]["role"] == "assistant"
    assert c["message"]["content"] == content and content.endswith(
        "Answer: " + gpqa_letter(enc.render({"messages": USER}))
    )
    assert c["message"]["reasoning"] == reasoning == c["message"]["reasoning_content"] and reasoning.startswith(
        "Scripted"
    )
    assert d["prompt_token_ids"] == ids and c["token_ids"] == reply_ids  # what went in and what came out, id for id
    n_reasoning = reply_ids.index(enc.tokenizer.token_to_id(END))
    assert d["usage"] == {
        "prompt_tokens": len(ids), "completion_tokens": len(reply_ids) + 1, "total_tokens": len(ids) + len(reply_ids) + 1,
        "prompt_tokens_details": {"cached_tokens": 0}, "completion_tokens_details": {"reasoning_tokens": n_reasoning},
    }  # fmt: skip


def test_chat_thinking_streamed(srv, enc):
    ids, reasoning, content, reply_ids = expected(enc, USER)
    body = {"model": "x", "messages": USER, "stream_options": {"include_usage": True}, "return_token_ids": True}
    chunks, done, headers = srv.stream("/v1/chat/completions", body)
    assert done and headers["x-hy4-sampling"] == "greedy"
    assert all(c["object"] == "chat.completion.chunk" and c["id"] == chunks[0]["id"] for c in chunks)
    first, *middle, last, usage = chunks
    assert first["choices"][0]["delta"] == {"role": "assistant", "content": ""} and first["prompt_token_ids"] == ids
    assert last["choices"][0] == {"index": 0, "delta": {}, "finish_reason": "stop"}
    assert usage["choices"] == [] and usage["usage"]["completion_tokens"] == len(reply_ids) + 1
    assert usage["usage"]["prompt_tokens"] == len(ids)
    got_r = "".join(c["choices"][0]["delta"].get("reasoning", "") for c in middle)
    got_c = "".join(c["choices"][0]["delta"].get("content", "") for c in middle)
    assert (got_r, got_c) == (reasoning, content)
    assert all(c["choices"][0]["finish_reason"] is None for c in middle)
    # reasoning comes first, content after, never mixed; the think token is not text
    kinds = ["r" if "reasoning" in c["choices"][0]["delta"] else "c" for c in middle]
    assert kinds == sorted(kinds, reverse=True) and END not in got_r + got_c
    assert [t for c in middle for t in c["choices"][0].get("token_ids", [])] == reply_ids
    # without include_usage there is no usage chunk
    chunks, done, _ = srv.stream("/v1/chat/completions", {"messages": USER})
    assert done and all("usage" not in c for c in chunks) and chunks[-1]["choices"][0]["finish_reason"] == "stop"


def test_chat_no_think(srv, enc):
    for kw in ({"reasoning_effort": "no_think"}, {"chat_template_kwargs": {"reasoning_effort": "no_think"}}):
        ids, reasoning, content, reply_ids = expected(enc, USER, **kw)
        assert reasoning == "" and enc.render({"messages": USER, **kw}).endswith("<think:opensource>" + END)
        d = srv.chat(USER, **kw).json()
        m = d["choices"][0]["message"]
        assert m == {"role": "assistant", "content": content} and d["usage"]["prompt_tokens"] == len(ids)
        assert d["usage"]["completion_tokens_details"] == {"reasoning_tokens": 0}


def test_max_tokens_and_cut_inside_reasoning(srv, enc):
    ids, reasoning, content, reply_ids = expected(enc, USER)
    n_reasoning = reply_ids.index(enc.tokenizer.token_to_id(END))
    # cut inside the think block: reasoning so far, no content (None, as vLLM's parser gives it)
    d = srv.chat(USER, max_tokens=5).json()
    c = d["choices"][0]
    assert c["finish_reason"] == "length" and c["message"]["content"] is None
    assert c["message"]["reasoning"] == enc.tokenizer.decode(reply_ids[:5]) and d["usage"]["completion_tokens"] == 5
    # max_completion_tokens wins over max_tokens; cut inside the content
    d = srv.chat(USER, max_completion_tokens=n_reasoning + 4, max_tokens=2).json()
    c = d["choices"][0]
    assert c["finish_reason"] == "length" and d["usage"]["completion_tokens"] == n_reasoning + 4
    assert c["message"]["reasoning"] == reasoning and c["message"]["content"] == enc.tokenizer.decode(
        reply_ids[n_reasoning + 1 : n_reasoning + 4]
    )
    # exactly as long as the reply: every token, finish "length" (EOS would have been the next one)
    d = srv.chat(USER, max_tokens=len(reply_ids)).json()
    assert d["choices"][0]["finish_reason"] == "length" and d["choices"][0]["message"]["content"] == content
    # ignore_eos: runs on to max_tokens; EOS is not text
    d = srv.chat(USER, max_tokens=len(reply_ids) + 3, ignore_eos=True).json()
    assert d["choices"][0]["finish_reason"] == "length" and d["usage"]["completion_tokens"] == len(reply_ids) + 3
    assert d["choices"][0]["message"]["content"] == content


def test_stop_strings_and_ids(srv, enc):
    ids, reasoning, content, reply_ids = expected(enc, USER, reasoning_effort="no_think")
    kw = {"reasoning_effort": "no_think"}
    assert content.count("Answer:") == 1 and " by a hash" in content
    d = srv.chat(USER, stop="\n\nAnswer:", **kw).json()
    assert d["choices"][0] == {
        "index": 0,
        "message": {"role": "assistant", "content": content.split("\n\nAnswer:")[0]},
        "finish_reason": "stop",
    }
    d = srv.chat(USER, stop=["zzz", " by a hash"], **kw).json()
    assert d["choices"][0]["message"]["content"] == "The scripted model picks an option"
    assert d["usage"]["completion_tokens"] < len(reply_ids)  # the row was given back at the match
    # streamed: nothing of the stop string, or of a beginning of it, is sent
    chunks, done, _ = srv.stream("/v1/chat/completions", {"messages": USER, "stop": [" by a hash"], **kw})
    sent = [c["choices"][0]["delta"].get("content", "") for c in chunks[1:-1]]
    assert (
        done
        and "".join(sent) == "The scripted model picks an option"
        and chunks[-1]["choices"][0]["finish_reason"] == "stop"
    )
    # a stop string that begins like text that is not it: the held text is given out when it turns out not to match
    d = srv.chat(USER, stop=[" by a hat"], **kw).json()
    assert d["choices"][0]["message"]["content"] == content and d["choices"][0]["finish_reason"] == "stop"
    # in thinking mode the stop string is looked for in the reasoning too
    d = srv.chat(USER, stop=["nothing is computed"]).json()
    m = d["choices"][0]["message"]
    assert (
        m["reasoning"] == "Scripted reasoning: " and m["content"] is None and d["choices"][0]["finish_reason"] == "stop"
    )
    # stop_token_ids: the id ends the text and is not part of it
    stop_id = reply_ids[3]
    d = srv.chat(USER, stop_token_ids=[stop_id], **kw).json()
    assert (
        d["choices"][0]["message"]["content"] == enc.tokenizer.decode(reply_ids[:3])
        and d["choices"][0]["finish_reason"] == "stop"
    )
    assert d["usage"]["completion_tokens"] == 4


def test_text_stream_holds_back_partial_stops():
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(MODEL_DIR + "/tokenizer.json")
    ids = tok.encode("alpha beta gamma delta", add_special_tokens=False).ids
    t = TextStream(tok, False, (120029, 120030), ["gamma del", "zeta"])
    out = []
    for i in ids:
        out += t.push(i)
        assert "gamma" not in "".join(p for _, p in out)
    assert t.stopped and "".join(p for _, p in out) == "alpha beta "
    t = TextStream(tok, False, (120029, 120030), ["gamma delta epsilon"])
    out = [p for i in ids for _, p in t.push(i)]
    assert "".join(out) == "alpha beta " and not t.stopped  # " gamma delta" is held: it could still become the stop
    assert "".join(out + [p for _, p in t.finish()]) == "alpha beta gamma delta"


def test_sampling_fields_are_ignored_and_said_so(srv, enc):
    _, _, content, _ = expected(enc, USER)
    r = srv.chat(USER, temperature=0.9, top_p=0.95, seed=3)
    assert r.status_code == 200 and r.headers["X-Hy4-Sampling"] == "greedy; ignored=temperature,top_p,seed"
    assert r.json()["choices"][0]["message"]["content"] == content
    _, _, headers = srv.stream("/v1/chat/completions", {"messages": USER, "temperature": 0.5})
    assert headers["x-hy4-sampling"] == "greedy; ignored=temperature"


@pytest.mark.parametrize(
    "path, extra, param",
    [
        ("/v1/chat/completions", {"logprobs": True}, "logprobs"),
        ("/v1/chat/completions", {"top_logprobs": 5}, "logprobs"),
        ("/v1/chat/completions", {"n": 2}, "n"),
        ("/v1/chat/completions", {"max_tokens": 0}, "max_tokens"),
        ("/v1/chat/completions", {"stop": 5}, "stop"),
        ("/v1/chat/completions", {"reasoning_effort": "low"}, "messages"),
        ("/v1/chat/completions", {"messages": []}, "messages"),
        ("/v1/completions", {"logprobs": 1}, "logprobs"),
        ("/v1/completions", {"echo": True}, "echo"),
        ("/v1/completions", {"prompt": [[1, 2], [3]]}, "prompt"),
        ("/v1/completions", {"prompt": [5, 999999999]}, "prompt"),
    ],
)
def test_refused_cleanly(srv, path, extra, param):
    before = srv.server.loop_.stats()["submitted"]
    body = {"messages": USER, "prompt": "hello", "stream": True, **extra}
    r = srv.client.post(path, json=body)
    assert r.status_code == 400 and r.headers["content-type"].startswith("application/json")
    e = r.json()["error"]
    assert e["type"] == "invalid_request_error" and e["param"] == param and e["message"]
    assert srv.server.loop_.stats()["submitted"] == before  # nothing reached the loop


def test_too_long_is_refused(srv, enc):
    ids, *_ = expected(enc, USER)
    before = srv.server.loop_.stats()["submitted"]
    r = srv.chat(USER, max_tokens=512 - len(ids) + 1)
    assert r.status_code == 400
    e = r.json()["error"]
    assert (
        e["code"] == "context_length_exceeded"
        and f"prompt ({len(ids)} tokens)" in e["message"]
        and "512 positions" in e["message"]
    )
    r = srv.client.post("/v1/completions", json={"prompt": list(range(600))})
    assert r.status_code == 400 and r.json()["error"]["code"] == "context_length_exceeded"
    assert srv.client.post("/v1/chat/completions", content=b"{not json").status_code == 400
    assert srv.server.loop_.stats()["submitted"] == before
    # exactly what fits is served; without max_tokens a request may use what is left of the row
    assert srv.chat(USER, max_tokens=512 - len(ids)).status_code == 200
    d = srv.client.post("/v1/completions", json={"prompt": list(range(500))}).json()
    assert d["usage"] == {
        "prompt_tokens": 500,
        "completion_tokens": 12,
        "total_tokens": 512,
        "prompt_tokens_details": {"cached_tokens": 0},
    }
    assert d["choices"][0]["finish_reason"] == "length"


def test_completions(srv, enc):
    model = srv.model
    prompt = "The capital of France is"
    ids = enc.encode_whole(prompt).tolist()
    want, _ = model.expected(ids, 9)  # no assistant header in a raw prompt: the scripted model's hash tokens
    r = srv.client.post(
        "/v1/completions", json={"model": "x", "prompt": prompt, "max_tokens": 9, "return_token_ids": True}
    )
    d = r.json()
    assert r.status_code == 200 and d["object"] == "text_completion" and d["id"].startswith("cmpl-")
    c = d["choices"][0]
    assert c["token_ids"] == want and d["prompt_token_ids"] == ids and c["finish_reason"] == "length"
    assert c["text"] == enc.tokenizer.decode(want) and c["logprobs"] is None
    assert d["usage"] == {
        "prompt_tokens": len(ids),
        "completion_tokens": 9,
        "total_tokens": len(ids) + 9,
        "prompt_tokens_details": {"cached_tokens": 0},
    }
    # the same prompt as token ids, and as a list of one string
    for p in (ids, [prompt]):
        assert (
            srv.client.post("/v1/completions", json={"prompt": p, "max_tokens": 9}).json()["choices"][0]["text"]
            == c["text"]
        )
    # streamed
    body = {"prompt": prompt, "max_tokens": 9, "stream_options": {"include_usage": True}}
    chunks, done, _ = srv.stream("/v1/completions", body)
    assert done and "".join(ch["choices"][0]["text"] for ch in chunks[:-1]) == c["text"]
    assert chunks[-2]["choices"][0]["finish_reason"] == "length" and chunks[-1]["usage"]["completion_tokens"] == 9
    assert all(ch["object"] == "text_completion" for ch in chunks)


def test_concurrent_requests_keep_their_rows(srv, enc):
    """24 different questions at once on 4 rows, half of them streamed: each gets the letter of its own prompt."""
    questions = [f"Question {i}: which option?\n\nA) a{i}\nB) b{i}\nC) c{i}\nD) d{i}" for i in range(24)]

    def ask(i):
        messages = [{"role": "user", "content": questions[i]}]
        if i % 2:
            chunks, done, _ = srv.stream("/v1/chat/completions", {"messages": messages})
            return "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
        return srv.chat(messages).json()["choices"][0]["message"]["content"]

    with ThreadPoolExecutor(24) as pool:
        answers = list(pool.map(ask, range(24)))
    letters = []
    for q, a in zip(questions, answers):
        letter = gpqa_letter(enc.render({"messages": [{"role": "user", "content": q}]}))
        assert a.endswith("Answer: " + letter)
        letters.append(letter)
    assert len(set(letters)) == 4  # the questions do not all share one answer


def test_multi_turn_prompt_is_the_template(srv, enc):
    """System + two turns: the ids the row was fed are the ids of the rendered template, the reply is its hash's."""
    messages = [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "First question?"},
        {"role": "assistant", "content": "First answer.", "reasoning_content": "earlier thoughts"},
        {"role": "user", "content": Q},
    ]
    ids, reasoning, content, reply_ids = expected(enc, messages)
    d = srv.chat(messages, return_token_ids=True).json()
    assert d["prompt_token_ids"] == ids and d["choices"][0]["token_ids"] == reply_ids
    text = enc.render({"messages": messages})
    assert text.startswith(
        "<｜hy_start:opensource｜>system<｜hy_middle:opensource｜>You are terse.<｜reasoning_mode:opensource｜>reasoning_effort:high<｜hy_end:opensource｜>"
    )
    assert text.endswith("<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>")
    assert "earlier thoughts" not in text  # the template drops the reasoning of turns before the last user turn


def test_client_that_goes_away_frees_its_row():
    with Running(lambda: ScriptedChatModel(MODEL_DIR, rows=1, max_positions=100000, pass_s=0.002)) as s:
        body = {"prompt": "never ends", "max_tokens": 50000, "stream": True}
        with s.client.stream("POST", "/v1/completions", json=body) as r:
            lines = r.iter_lines()
            for _ in range(20):
                next(lines)
        # a request that is not streamed, dropped by a client timeout
        with pytest.raises(Exception):  # allow-pytest.raises: host-side check
            s.client.post("/v1/completions", json={"prompt": "never ends either", "max_tokens": 50000}, timeout=0.3)
        deadline = time.time() + 20
        while time.time() < deadline:
            st = s.client.get("/stats").json()
            if st["cancelled"] == 2 and st["rows_bound"] == 0:
                break
            time.sleep(0.05)
        assert st["cancelled"] == 2 and st["rows_bound"] == 0 and st["generated"] < 20000, st
        # the one row serves the next request
        assert (
            s.client.post("/v1/completions", json={"prompt": "x", "max_tokens": 3}).json()["usage"]["completion_tokens"]
            == 3
        )


def test_model_failure_and_health():
    def on_step(k):
        if k == 6:
            raise RuntimeError("device is unrecoverable")

    with Running(lambda: ScriptedChatModel(MODEL_DIR, rows=2, on_step=on_step)) as s:
        assert s.client.get("/health").json() == {"status": "ok"}
        m = s.client.get("/v1/models").json()["data"][0]
        assert m["id"] == "hy4-test" and m["max_model_len"] == 16384
        r = s.client.post("/v1/completions", json={"prompt": "a b c", "max_tokens": 50})
        assert r.status_code == 500 and "device is unrecoverable" in r.json()["error"]["message"]
        h = s.client.get("/health")
        assert h.status_code == 503 and "device is unrecoverable" in h.json()["error"]
        assert s.client.post("/v1/completions", json={"prompt": "a", "max_tokens": 5}).status_code == 503
        assert s.model.passes == 6


def test_factory_spec():
    f = load_factory("scripted", {"rows": 3, "max_positions": 99, "model_dir": MODEL_DIR})
    m = f()
    assert isinstance(m, ScriptedChatModel) and (m.rows, m.max_positions) == (3, 99)
    assert f.spec == "models.experimental.hy4_preview.fused.serve.scripted_model:ScriptedChatModel"
    g = load_factory("models.experimental.hy4_preview.fused.serve.scripted_model:ScriptedModel", {"rows": 2})
    assert g().rows == 2


def test_a_chats_next_turn_reuses_the_row_when_the_model_can_rewind(enc):
    """Two turns of one conversation on a one-row model with reset_row(row, keep=): the second request is fed only
    what follows the first turn's prompt (usage.prompt_tokens_details.cached_tokens), and answers as it must."""
    with Running(lambda: ScriptedChatModel(MODEL_DIR, rows=1, max_positions=2048, rewind=True)) as s:
        d1 = s.chat(USER).json()
        answer = d1["choices"][0]["message"]["content"]
        turn2 = USER + [{"role": "assistant", "content": answer}, {"role": "user", "content": "And the smallest?"}]
        ids1, ids2 = expected(enc, USER)[0], expected(enc, turn2)[0]
        # the first prompt, think-start token included, is how the second begins; the row went on with the reasoning,
        # the second prompt goes on with the think-end token: the row is cut back to the first prompt's length
        shared = len(ids1)
        assert ids2[:shared] == ids1 and ids2[shared] == enc.tokenizer.token_to_id(END)
        d2 = s.chat(turn2, return_token_ids=True).json()
        assert d2["prompt_token_ids"] == ids2 and d2["choices"][0]["token_ids"] == expected(enc, turn2)[3]
        assert d2["usage"]["prompt_tokens_details"] == {"cached_tokens": shared} and shared > 30
        assert d1["usage"]["prompt_tokens_details"] == {"cached_tokens": 0}
        st = s.client.get("/stats").json()
        assert st["rewinds"] == 1 and st["resets"] == 1 and st["prompt_tokens_fed"] == len(ids1) + len(ids2) - shared
