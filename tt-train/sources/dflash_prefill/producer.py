"""tt-metal's prefill producer with a training schedule: ``PREFILL_PRODUCER_SEQUENCES=<dir>``. Run it where the prefill
harness runs ``models.demos.common.prefill.runners.prefill_producer``::

    python3 -m dflash_prefill.producer

Request m prefills training sequence m of ``<dir>/seqs.json`` (``[{"seq_id", "length"}, ...]``) with its tokens, row m
of ``<dir>/tokens.npy`` (int32, zeros past its length), as ``dflash_taps.schedule --shards`` writes them. Every request
started, and the warm-up, is appended to ``PREFILL_PRODUCER_SEQUENCE_LOG`` as ``{"slot", "req", "seq_id", "length"}``
(``seq_id`` null for the warm-up) before its first chunk is pushed; the tap export stamps each frame with it.

The schedule sets every request's tokens and length, so it excludes ``PREFILL_PRODUCER_MULTI_TURN_PROB > 0`` and
``PREFILL_PRODUCER_SLOT_LENGTHS``; ``PREFILL_PRODUCER_MAX_REQUESTS`` defaults to the schedule's length. With
``PREFILL_PRODUCER_CHECK_PCC=1`` (multi-rank needs it) the layer completions are still drained and counted, but no KV
cache is compared: training sequences have no reference prefill.

Without ``PREFILL_PRODUCER_SEQUENCES`` this is tt-metal's producer, unchanged.
"""

from __future__ import annotations

import json
import os

import numpy as np
from loguru import logger

import models.demos.common.prefill.runners.prefill_producer as pp


class Sequences:
    def __init__(self, directory: str, log_path: str):
        with open(os.path.join(directory, "seqs.json")) as f:
            self.seqs = json.load(f)
        self.tokens = np.load(os.path.join(directory, "tokens.npy"), mmap_mode="r")
        if len(self.tokens) < len(self.seqs):
            raise ValueError(f"{directory}: {len(self.seqs)} sequences but {len(self.tokens)} token rows")
        self.log = open(log_path, "a") if log_path else None
        self.current = {}  # slot -> its request's tokens

    def __len__(self) -> int:
        return len(self.seqs)

    def _write(self, entry: dict) -> None:
        if self.log is not None:
            self.log.write(json.dumps(entry) + "\n")
            self.log.flush()

    def start(self, slot_id: int, req_id: int) -> int:
        """Log request ``req_id`` on ``slot_id`` and return its length."""
        seq = self.seqs[req_id]
        n = int(seq["length"])
        self.current[slot_id] = self.tokens[req_id, :n].tolist()
        self._write({"slot": slot_id, "req": req_id, "seq_id": int(seq["seq_id"]), "length": n})
        return n

    def pool(self, slot_id: int) -> list:
        """The tokens of ``slot_id``'s request. A push before any request on the slot is the warm-up: logged as one,
        with no tokens."""
        if slot_id not in self.current:
            self.current[slot_id] = []
            self._write({"slot": slot_id, "req": -1, "seq_id": None, "length": pp.MAX_SEQ_LEN})
        return self.current[slot_id]


class _SchedulePools(dict):
    """``_resolve_slot_prompts``' (slot -> trace) and (trace -> pool) maps under a schedule: each slot is its own trace,
    whose pool is its current request's tokens."""

    def __init__(self, sequences: Sequences, num_users: int):
        super().__init__({s: s for s in range(num_users)})
        self.sequences = sequences

    def __missing__(self, slot_id):
        return slot_id

    def pool(self, slot_id):
        return self.sequences.pool(slot_id)


class _PoolView:
    def __init__(self, pools: _SchedulePools):
        self.pools = pools

    def __getitem__(self, slot_id):
        return self.pools.pool(slot_id)


def _sequences_from_env():
    directory = os.environ.get("PREFILL_PRODUCER_SEQUENCES", "").strip()
    if not directory:
        return None
    seqs = Sequences(directory, os.environ.get("PREFILL_PRODUCER_SEQUENCE_LOG", "").strip())
    limit = (pp.MAX_SEQ_LEN // pp.CHUNK_SIZE) * pp.CHUNK_SIZE  # the last chunk is padded to CHUNK_SIZE
    too_long = [s for s in seqs.seqs if not 0 < int(s["length"]) <= limit]
    if too_long:
        raise ValueError(
            f"PREFILL_PRODUCER_SEQUENCES: {len(too_long)} sequences outside [1, {limit}] tokens, e.g. {too_long[0]}"
        )
    logger.info(f"[producer] {len(seqs)} training sequences from {directory}")
    return seqs


def install() -> None:
    config_from_env, new_request = pp._config_from_env, pp._new_request
    resolve_slot_prompts, verify_resident_slots = pp._resolve_slot_prompts, pp._verify_resident_slots

    def _config_from_env():
        cfg = config_from_env()
        cfg.sequences = _sequences_from_env()
        if cfg.sequences is not None:
            if cfg.multi_turn_prob > 0 or cfg.slot_lengths is not None:
                raise ValueError(
                    "PREFILL_PRODUCER_SEQUENCES sets every request's tokens and length: it can't be combined with "
                    "PREFILL_PRODUCER_MULTI_TURN_PROB>0 or PREFILL_PRODUCER_SLOT_LENGTHS"
                )
            cfg.max_requests = min(
                int(os.environ.get("PREFILL_PRODUCER_MAX_REQUESTS", len(cfg.sequences))), len(cfg.sequences)
            )
        return cfg

    def _new_request(slot, req_id, cfg, rng, *, prefix_len=0, turn_idx=0):
        if getattr(cfg, "sequences", None) is None:
            return new_request(slot, req_id, cfg, rng, prefix_len=prefix_len, turn_idx=turn_idx)
        slot.req_id, slot.next_chunk, slot.prefix_len, slot.turn_idx = req_id, 0, prefix_len, turn_idx
        if req_id >= cfg.max_requests:  # more slots than requests: this one stays idle
            slot.target_chunks = 0
            return
        slot.actual_isl = cfg.sequences.start(slot.slot_id, req_id)
        slot.target_chunks = (slot.actual_isl + pp.CHUNK_SIZE - 1) // pp.CHUNK_SIZE

    def _resolve_slot_prompts(cfg):
        if getattr(cfg, "sequences", None) is None:
            return resolve_slot_prompts(cfg)
        slots = _SchedulePools(cfg.sequences, cfg.num_users)
        return slots, None, _PoolView(slots)

    def _verify_resident_slots(kv_table, stats, pcc_threshold, slot_traces, **kwargs):
        if isinstance(slot_traces, _SchedulePools):
            logger.info("[producer] sequence schedule: no reference prefill, KV caches not compared")
            return True
        return verify_resident_slots(kv_table, stats, pcc_threshold, slot_traces, **kwargs)

    pp._config_from_env = _config_from_env
    pp._new_request = _new_request
    pp._resolve_slot_prompts = _resolve_slot_prompts
    pp._verify_resident_slots = _verify_resident_slots


if __name__ == "__main__":
    install()
    pp.main()
