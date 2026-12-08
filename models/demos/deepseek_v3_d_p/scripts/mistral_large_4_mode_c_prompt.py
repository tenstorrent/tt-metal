# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Mode C client for Mistral Large 4: one prompt through the running prefill runner, and its KV compared with Mode R's.

The runner (scripts/run_mistral_large_4_mode_c.sh: tt-run discovery on the 2x4x4 intragalaxy descriptor, the
mistral_large_4_4x4.json manifest, no overrides) serves two 36-layer stages, one a tray half. This process feeds it as
the producer does (prefill_producer's own H2D payload, layer-completion drain and KV-table reads):

1. pushes the prompt (BOS + "The capital of France is", the tokens test_ml4_prompt_through_stages uses) as one
   request in slot 0 and waits for every layer's completion;
2. reads every layer's KVPE cache rows of the prompt, raw, through the runner's KV chunk table (the bytes the
   migration path would copy), and saves them;
3. with ``--mode-r`` (the record test_ml4_prompt_through_stages[mode-r-2x36] saves under RELOAD_KV_RECORD_OUT),
   compares them layer by layer, byte for byte, and reports each layer that differs (bytes and rows that differ);
4. sends the runner its SHUTDOWN sentinel.

Exit status 0 when every layer equals Mode R's (or no record was given), 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from loguru import logger

from models.demos.common.prefill.runners.kv_bank_alignment import NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK

MANIFEST = Path(__file__).parents[1] / "tt" / "runners" / "manifests" / "mistral_large_4_4x4.json"
PROMPT = "The capital of France is"
KVPE_CONFIG = 0  # the table's first config is the KVPE cache (TtPrefillRuntime.kv_migration_stages)


def _apply_manifest() -> None:
    """The runner's manifest env, so the producer helpers size the payload as the runner reads it."""
    for key, value in json.loads(MANIFEST.read_text())["env"].items():
        os.environ.setdefault(key, str(value))


def _prompt_tokens() -> list:
    from transformers import AutoTokenizer

    from models.demos.deepseek_v3_d_p.tt.runners.adapters.mistral_large_4 import MistralLarge4Adapter

    tokenizer = AutoTokenizer.from_pretrained(MistralLarge4Adapter().hf_model_path)
    return [tokenizer.bos_token_id] + tokenizer(PROMPT, add_special_tokens=False)["input_ids"]


def _run_prompt(pp, service, tokens: list, kv_table, timeout_s: int) -> None:
    from models.demos.common.prefill.runners.layer_completion_ring_reader import (
        connect_layer_completion_channel,
        start_layer_completion_drain,
        wait_for_layer_completions,
    )

    channel = connect_layer_completion_channel(timeout_s)
    if channel is None:
        raise RuntimeError("no layer-completion channel: the runner is not serving")
    chunk_layers = pp._completion_layers_per_chunk(kv_table)
    drain = start_layer_completion_drain(
        channel, num_layers=pp._completion_layer_bound(chunk_layers), chunk_layers=chunk_layers
    )
    try:
        push = pp.ChunkPush(0, 0, 0, len(tokens), len(tokens))
        logger.info(f"[mode-c] push slot 0 tokens [0, {len(tokens)}): {tokens}")
        pp._push(service, service.payload_size_bytes(), *pp._forward_payload([push], lambda slot_id: tokens))
        service.barrier()
        done = wait_for_layer_completions(drain, chunk_layers, timeout_s=timeout_s)
    finally:
        drain.stop()
    if done != chunk_layers:
        raise RuntimeError(f"layer completions: {done} of {chunk_layers}")
    logger.info(f"[mode-c] all {chunk_layers} layers completed the prompt")


def _read_kvpe_rows(pp, kv_table, num_layers: int, rows: int, timeout_s: int) -> dict:
    """{layer: uint8 [rows, row bytes]}: the first 32-token block of slot 0, every layer, raw."""
    device_map = pp._read_device_map(timeout_s)  # every rank's map: one host, every chip visible here
    out = {}
    for layer in range(num_layers):
        (raw,) = pp._read_chunks(kv_table, device_map, KVPE_CONFIG, layer, 0, [0])
        block = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        out[layer] = block.view(-1, block.numel() // NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK)[:rows].clone()
    return out


def _compare(mode_c: dict, record: dict, tokens: list) -> list:
    """Per layer that differs: (layer, differing bytes, differing rows). Mode R's rows are viewed as raw bytes."""
    if record["tokens"] != tokens:
        raise ValueError(f"Mode R record holds tokens {record['tokens']}, this run pushed {tokens}")
    diffs = []
    for layer, c in sorted(mode_c.items()):
        r = record["kvpe"][layer].contiguous().view(torch.uint8).reshape(c.shape[0], -1)
        # A table block holds each row in a DRAM page, which may be wider than the row: compare the row's bytes.
        if r.shape[0] != c.shape[0] or r.shape[1] > c.shape[1]:
            raise ValueError(f"layer {layer}: Mode R rows {tuple(r.shape)}, Mode C rows {tuple(c.shape)}")
        c = c[:, : r.shape[1]]
        ne = r != c
        if ne.any():
            diffs.append((layer, int(ne.sum()), ne.any(dim=1).nonzero().flatten().tolist()))
    return diffs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="where to save the Mode C KVPE rows (torch.save)")
    parser.add_argument("--mode-r", type=Path, help="the Mode R record (RELOAD_KV_RECORD_OUT) to compare with")
    parser.add_argument("--timeout", type=int, default=600, help="seconds to wait for the runner")
    args = parser.parse_args()

    _apply_manifest()
    from models.demos.common.prefill.runners import prefill_producer as pp

    pp._load_env_config()
    tokens = _prompt_tokens()
    assert len(tokens) <= NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK, tokens

    import ttnn

    service = ttnn.H2DStreamService.connect(
        os.environ.get("PREFILL_H2D_SERVICE_ID", "ds_prefill"), timeout_ms=args.timeout * 1000
    )
    kv_table = pp._read_kv_chunk_table(args.timeout)
    if kv_table is None:
        raise RuntimeError("no KV chunk table: start the runner with PREFILL_MIGRATION_TABLE_PATH set")
    rc = 1
    try:
        _run_prompt(pp, service, tokens, kv_table, args.timeout)
        mode_c = _read_kvpe_rows(pp, kv_table, pp.NUM_LAYERS, len(tokens), args.timeout)
        torch.save({"tokens": tokens, "kvpe": mode_c}, args.out)
        logger.info(f"[mode-c] KVPE rows of tokens [0, {len(tokens)}) of {len(mode_c)} layers -> {args.out}")
        if args.mode_r is None:
            rc = 0
        else:
            diffs = _compare(mode_c, torch.load(args.mode_r), tokens)
            for layer, nbytes, rows in diffs:
                logger.error(f"[mode-c] layer {layer}: {nbytes} bytes differ from Mode R, in rows {rows}")
            logger.info(
                f"[mode-c] KV vs Mode R ({args.mode_r}): {len(mode_c) - len(diffs)} of {len(mode_c)} layers "
                f"bit-identical"
            )
            rc = 0 if not diffs else 1
    finally:
        rows, mtp_rows, sentinel = pp._shutdown_payload()
        pp._push(service, service.payload_size_bytes(), rows, mtp_rows, sentinel)
        service.barrier()
        logger.info("[mode-c] SHUTDOWN sent")
    return rc


if __name__ == "__main__":
    sys.exit(main())
