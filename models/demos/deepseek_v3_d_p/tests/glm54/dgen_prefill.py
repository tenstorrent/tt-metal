# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""One real TT-DGen prefill runtime in the interpreter that owns its bindings."""

import json
import socket
import sys
import time

import tt_engine as te


def serve(channel: socket.socket, config: dict) -> None:
    cfg = te.RuntimeConfig()
    cfg.role = te.RuntimeRole.PREFILL
    cfg.max_slots = config["slots"]
    cfg.max_seq_len = config["max_seq"]
    cfg.chunk_size = config["chunk"]
    cfg.kv_block_size = config["block"]
    pipe = te.device_prefill_pipeline(config["service"], config["acks"], sp_factor=config["sp"])
    with te.BackendRuntime(cfg, pipe) as runtime, channel.makefile("r") as requests:
        runtime.event_handle()
        for line in requests:
            request = te.InferenceRequest()
            request.token_ids = json.loads(line)
            rid = runtime.admit(request)
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                worked = runtime.tick()
                for event in runtime.drain():
                    if event.request_id != rid or event.kind not in (te.EventKind.ADMITTED, te.EventKind.PREFILL_DONE):
                        raise RuntimeError(f"unexpected request {event.request_id} {event.kind} {event.reject_detail}")
                    record = [event.kind.name, rid, event.slot_id, event.position_id, event.reused_tokens]
                    channel.sendall((json.dumps(record) + "\n").encode())
                    if event.kind == te.EventKind.PREFILL_DONE:
                        break
                else:
                    if not worked:
                        time.sleep(0.0005)
                    continue
                break
            else:
                raise TimeoutError(f"TT-DGen prefill request {rid} stalled")


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[1])) as connection:
        serve(connection, json.loads(sys.argv[2]))
