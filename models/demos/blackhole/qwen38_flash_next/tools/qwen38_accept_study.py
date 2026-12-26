# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""MTP acceptance study for measurement runs, off unless ``QWEN38_MEAS_ACCEPT_STUDY`` is set (with
``QWEN38_MEAS_MTP_PASS``, whose acceptance meter it reads).

Before READY, an MTP sampled server runs sampled requests through its session and prints one ``MTPSTUDY`` line per
request: tokens per pass and, per draft position over the rows the acceptance evaluated, p(draft), the largest kept
probability and the draft's agreement with the target's argmax. The value lists the prompts, comma-separated: a token
count N is the first N tokens of the reference corpus item ``long-moby-dick-32704`` followed by the 16K wall row's
summarize instruction (the kit's long prompt at N = 16000); ``json`` is the corpus item ``acceptance-json`` (the short
wall prompt). Each prompt runs once per seed in ``SEEDS`` with the wall rows' sampling settings.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

SWITCH = "QWEN38_MEAS_ACCEPT_STUDY"
SEEDS = (101, 102, 103, 104)
MAX_TOKENS = 128
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0}
LONG_ITEM = "long-moby-dick-32704"
SHORT_ITEM = "acceptance-json"
INSTRUCTION = "\n\nSummarize the passage above in three sentences."
CORPUS = Path(__file__).resolve().parent / "reference" / "corpus-q38-ref-v1.jsonl"


def requested(environ=os.environ) -> str:
    return environ.get(SWITCH, "").strip()


def _corpus_items(names: set[str]) -> dict[str, list[int]]:
    items = {}
    for line in CORPUS.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        if item.get("item_id") in names:
            items[item["item_id"]] = item["token_ids"]
    return items


def run(session) -> None:
    """Every prompt of the switch's list once per seed; one ``MTPSTUDY`` line each (stderr)."""

    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_mtp_meter
    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_sampling as sampling_step
    from models.demos.blackhole.qwen38_flash_next.ttnn.sampling import Qwen38SamplingParameters

    spec = requested()
    if not spec or getattr(session, "mtp", None) is None:
        return
    if not qwen38_mtp_meter.ACTIVE:
        print(f"MTPSTUDY error {SWITCH} needs {qwen38_mtp_meter.SWITCH}", file=sys.stderr, flush=True)
        return
    items = _corpus_items({LONG_ITEM, SHORT_ITEM})
    for entry in (part.strip() for part in spec.split(",") if part.strip()):
        if entry == "json":
            prompt_ids = list(items[SHORT_ITEM])
        else:
            text = session.template.tokenizer.decode(items[LONG_ITEM][: int(entry)])
            prompt_ids = session.render([{"role": "user", "content": text + INSTRUCTION}], enable_thinking=False)
        for seed in SEEDS:
            session.reset()
            qwen38_mtp_meter.take_acceptance()
            request = sampling_step.Qwen38SamplingRequest(Qwen38SamplingParameters(seed=seed, **SAMPLING))
            session.complete(prompt_ids, MAX_TOKENS, stop_ids=(), sampling=request)
            stats = request.mtp.as_dict()
            positions = qwen38_mtp_meter.take_acceptance()
            print(
                f"MTPSTUDY prompt={entry} prompt_tokens={len(prompt_ids)} seed={seed} passes={stats['passes']} "
                f"tpp={stats['tokens_per_pass']} p_accept_mean={stats['acceptance_probability_mean']} {positions}",
                file=sys.stderr,
                flush=True,
            )
    session.reset()
