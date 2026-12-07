# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Drafter attention window against acceptance and round time on a long real-text prompt (scratch probe): the batch-1
DFlash runner on a book prompt of PROBE_ISL tokens, 512 new tokens, for each window in PROBE_WINDOWS (0: the
checkpoint's full attention)."""

import os

import pytest
from loguru import logger

from models.demos.gpt_oss.demo.dflash_demo import book_prompt, build_dflash, fetch_books, parametrize_dflash_mesh

ISL = int(os.environ.get("PROBE_ISL", "8192"))
WINDOWS = [int(x) for x in os.environ.get("PROBE_WINDOWS", "1024,2048,4096,0").split(",")]
NEW = int(os.environ.get("PROBE_NEW", "512"))


@pytest.mark.timeout(7200)
@parametrize_dflash_mesh()
def test_draft_window(mesh_device, device_params):
    fetch_books(ISL)
    runner, tokenizer = build_dflash(mesh_device, max(4096, 1 << (ISL + NEW + 15).bit_length()))
    prompt_ids = book_prompt(tokenizer, ISL)
    for w in WINDOWS:
        runner.release_traces()
        runner.set_draft_window(w)
        first = runner.prefill(prompt_ids)
        runner.generate(prompt_ids, 16, first=first)
        runner.capture_traces()
        toks, accept, timing = runner.generate(prompt_ids, NEW, first=first)
        s = sum(sum(r) for r in timing["rounds"])
        if os.environ.get("PROBE_OUT"):
            open(f"{os.environ['PROBE_OUT']}_{w}.txt", "w").write(tokenizer.decode(toks))
        logger.info(f"WINDOW {w}: ISL {ISL}, {len(toks)} tokens, {sum(accept) / len(accept):.2f} tokens per round, "
                    f"{s / len(accept) * 1e3:.3f} ms per round, {len(toks) / s:.0f} tok/s/user")  # fmt: skip
    runner.release_traces()


N_PROMPTS = int(os.environ.get("PROBE_PROMPTS", "16"))


@pytest.mark.timeout(7200)
@parametrize_dflash_mesh()
def test_many_prompts(mesh_device, device_params):
    """N_PROMPTS different ISL-token book prompts (the question, the book from a different offset each), window 1024:
    mean tokens per round and tok/s/user over all of them; the prompt ids go to PROBE_IDS (json) for a served run."""
    import json

    import models.demos.gpt_oss.demo.dflash_demo as demo

    fetch_books(ISL)
    runner, tokenizer = build_dflash(mesh_device, max(4096, 1 << (ISL + NEW + 15).bit_length()))
    (question,) = [u["prompt"] for u in json.load(open(demo.PROMPT_FILE))]
    (text,), _ = demo.load_inputs(str(demo.PROMPT_FILE), 1, instruct=True)
    book_ids = tokenizer.encode(text[len("```") : text.rindex("```")], add_special_tokens=False)
    mark = "XQXSENTINELXQX"
    chat = tokenizer.apply_chat_template([{"role": "user", "content": "```" + mark + "```\n\n" + question}],
                                         add_generation_prompt=True, tokenize=False,
                                         strftime_now=lambda fmt: demo.PROMPT_DATE.strftime(fmt))  # fmt: skip
    pre, post = (tokenizer.encode(t, add_special_tokens=False) for t in chat.split(mark))
    n_book = ISL - len(pre) - len(post)
    prompts = []
    for k in range(N_PROMPTS):
        off = (k * 3000) % max(1, len(book_ids) - n_book)
        prompts.append(pre + book_ids[off : off + n_book] + post)
    if os.environ.get("PROBE_IDS"):
        json.dump(prompts, open(os.environ["PROBE_IDS"], "w"))
    runner.set_draft_window(1024)
    tot_tok = tot_s = tot_rounds = tot_acc = 0
    for k, ids in enumerate(prompts):
        runner.release_traces()
        first = runner.prefill(ids)
        if k == 0:
            runner.generate(ids, 16, first=first)
        runner.capture_traces()
        toks, accept, timing = runner.generate(ids, NEW, first=first)
        s = sum(sum(r) for r in timing["rounds"])
        tot_tok, tot_s, tot_rounds, tot_acc = tot_tok + len(toks), tot_s + s, tot_rounds + len(accept), tot_acc + sum(accept)
        logger.info(f"PROMPT {k}: {sum(accept) / len(accept):.2f} tokens per round, {len(toks) / s:.0f} tok/s/user")
    logger.info(f"MANY {N_PROMPTS} prompts: {tot_acc / tot_rounds:.2f} tokens per round, {tot_s / tot_rounds * 1e3:.3f} ms "
                f"per round, {tot_tok / tot_s:.0f} tok/s/user")  # fmt: skip
    runner.release_traces()
