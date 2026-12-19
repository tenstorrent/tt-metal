# SPDX-License-Identifier: Apache-2.0
"""Rebuild the eight-row MRCR comparison from pinned public files offline."""

import argparse
import hashlib
import json
import os
from pathlib import Path

DATASET_REVISION = "f4c69fae7cf81f7ca26b9fee34b392a50f6b8a1d"
INKLING_REVISION = "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"
VOCAB = "enc/fb374d419588a4632f3f557e76b4b70aebbca790"
FILES = {
    "8needle_0.parquet": "65df601a2e0ae4a3cfb56920a6ef99f26c0de37c6b1018695e8aed684e6a94c1",
    "8needle_1.parquet": "c80b19573bff1d38e1c157d6a0bdf9cfd1a8ab6372296174c9a7015e164189e3",
    VOCAB: "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d",
    "tokenizer.json": "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
    "chat_template.jinja": "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc",
}


def verify_files(root):
    for name, expected in FILES.items():
        digest = hashlib.sha256()
        with (root / name).open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Public file checksum mismatch for {name}")


def rows(root):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    for shard in range(2):
        with pq.ParquetFile(root / f"8needle_{shard}.parquet") as f:
            batches = f.iter_batches(batch_size=4, use_threads=False)
            for row, record in enumerate(r for b in batches for r in b.to_pylist()):
                yield (shard, row), record


def eligible(root):
    # The verified encoding file uses tiktoken's SHA-1 URL cache key.
    os.environ["TIKTOKEN_CACHE_DIR"] = str(root / "enc")
    import tiktoken

    enc = tiktoken.get_encoding("o200k_base")
    pool = []
    for key, record in rows(root):
        if record["n_needles"] != 8:
            raise ValueError(f"Unexpected needle count in {key}")
        messages = json.loads(record["prompt"])
        prompt = sum(len(enc.encode(m["content"])) for m in messages)
        answer = len(enc.encode(record["answer"]))
        if not 262144 < prompt + answer <= 524288:
            continue
        target = record["desired_msg_index"]
        query = messages[target]["content"]
        repeats = [i for i, m in enumerate(messages) if m["role"] == "user" and m["content"] == query]
        if len(repeats) != 8 or target not in repeats:
            raise ValueError(f"Unexpected retrieval structure in {key}")
        pool.append(
            dict(
                key=key,
                prompt_tokens=prompt,
                answer_tokens=answer,
                ordinal=repeats.index(target) + 1,
                date_added=record["date_added"],
            )
        )
    if len(pool) != 100:
        raise ValueError(f"Expected 100 eligible examples, found {len(pool)}")
    return sorted(pool, key=lambda r: (r["prompt_tokens"] + r["answer_tokens"], r["key"]))


def select(pool):
    """One per length octile and ordinal, matching the rounded replacement share."""
    n = len(pool)
    corrected = "12-05-2025"
    goal = round(8 * sum(r["date_added"] == corrected for r in pool) / n)
    groups = [[] for _ in range(8)]
    for rank, row in enumerate(pool):
        group = (2 * rank + 1) * 8 // (2 * n)
        # Rank percentile vs octile midpoint, scaled by 16*n for exact ties.
        distance = abs((2 * rank + 1) * 8 - (2 * group + 1) * n)
        groups[group].append((rank, distance, row["ordinal"], row["date_added"] == corrected))
    # At each octile keep the cheapest partial assignment per used ordinals
    # and correction count. Ties break by the lexicographically smallest ranks.
    states = {(0, 0): (0, ())}
    for group in groups:
        candidates = {}
        for (used, count), (cost, ranks) in states.items():
            for rank, distance, ordinal, replaced in group:
                bit = 1 << (ordinal - 1)
                if used & bit or count + replaced > goal:
                    continue
                key = used | bit, count + replaced
                candidate = cost + distance, (*ranks, rank)
                if key not in candidates or candidate < candidates[key]:
                    candidates[key] = candidate
        states = candidates
    _, ranks = states[255, goal]
    return [dict(pool[i], rank=i) for i in ranks]


def materialize(root, selection):
    import tokenizers
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    tokenizer = tokenizers.Tokenizer.from_file(str(root / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    template = (root / "chat_template.jinja").read_text(encoding="utf-8")
    # These HF annotations mark generated spans and emit no text on their own.
    template = template.replace("{%- generation -%}", "").replace("{%- endgeneration -%}", "")
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    render = env.from_string(template).render

    def size(text):
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    keys = {row["key"] for row in selection}
    records = {k: r for k, r in rows(root) if k in keys}
    for row in selection:
        key = row["key"]
        record = records[key]
        messages = json.loads(record["prompt"])
        prefix = record["random_string_to_prepend"]
        answer = record["answer"]
        target = record["desired_msg_index"]
        if any(
            set(m) != {"role", "content"} or m["role"] not in ("user", "assistant") or not isinstance(m["content"], str)
            for m in messages
        ):
            raise ValueError(f"Expected plain user/assistant messages in {key}")
        if not prefix or messages[-1]["role"] != "user" or messages[target + 1]["role"] != "assistant":
            raise ValueError(f"Unexpected response structure in {key}")
        if answer != prefix + messages[target + 1]["content"]:
            raise ValueError(f"Reference mismatch in {key}")
        rendered = render(messages=messages, tools=None, add_generation_prompt=True)
        prompt_length = size(rendered)
        target_length = size(answer)
        if prompt_length + target_length > 1_000_000:
            raise ValueError(f"Input plus reference exceeds budget in {key}")
        yield dict(
            id=f"mrcr-v2-8n-256k-512k-{key[0]}-{key[1]}",
            suite="mrcr",
            messages=messages,
            answer=answer,
            random_string_to_prepend=prefix,
            prompt_tokens=row["prompt_tokens"],
            answer_tokens=row["answer_tokens"],
            inkling_prompt_tokens=prompt_length,
            inkling_target_tokens=target_length,
            ordinal=row["ordinal"],
            date_added=row["date_added"],
            rank=row["rank"],
        )


def build(root):
    verify_files(root)
    selection = select(eligible(root))
    print(selection, flush=True)
    data = b"".join(
        (json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        for item in materialize(root, selection)
    )
    digest = hashlib.sha256(data).hexdigest()
    print("JSONL SHA-256", digest)
    output = root / "mrcr.jsonl"
    if output.exists() and output.read_bytes() != data:
        raise ValueError(f"Refusing to overwrite different data in {output}")
    if not output.exists():
        with output.open("xb") as f:
            f.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    build(parser.parse_args().root.resolve())
