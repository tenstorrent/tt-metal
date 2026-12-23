#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""
Usage:
    check_noc_responses

Description:
    Requests a Blackhole Tensix or Ethernet tile issued on the NoC that did not complete, one row per tile
    and NoC that has any:
      * Requests Not Started: request slots, of the NIU's four, that hold a request the NIU has not started.
      * Requests Not Sent: requests the NIU started that never left the tile.
      * Read Responses, Write Acks and Atomic Responses Missing: requests sent minus responses received.
      * Unrequested Read Responses: read responses received beyond the read requests sent.

    The script reads hardware registers of the tile's NIU only and compares them with each other.
    check_noc_status checks something else: hardware counters against the firmware's own counts.

    Everything is read twice and used only if it did not move, so only an idle NoC is reported.

Owner:
    onenezicTT
"""

from dataclasses import dataclass

from ttexalens.context import Context, NocId
from ttexalens.coordinate import OnChipCoordinate

from run_checks import run as get_run_checks
from triage import ScriptConfig, log_check_location, run_script, triage_field

script_config = ScriptConfig(depends=["run_checks"])

# Bit 0 of NOC_CMD_CTRL is set while a request slot holds a request the NIU has not started.
REQUEST_SLOTS = tuple(f"NOC_CMD_CTRL_CB{slot}" for slot in range(4))
# Kind of request, the NIU counter of the requests started and the counter of the requests that left the tile.
STARTED_AND_SENT = (
    ("read", "NIU_MST_RD_REQ_STARTED", "NIU_MST_RD_REQ_SENT"),
    ("write", "NIU_MST_NONPOSTED_WR_REQ_STARTED", "NIU_MST_NONPOSTED_WR_REQ_SENT"),
    ("atomic", "NIU_MST_NONPOSTED_ATOMIC_STARTED", "NIU_MST_NONPOSTED_ATOMIC_SENT"),
    ("posted write", "NIU_MST_POSTED_WR_REQ_STARTED", "NIU_MST_POSTED_WR_REQ_SENT"),
)
# Kind of response, the NIU counter of the requests sent and the counter of their responses. A posted write has none.
SENT_AND_RESPONSES = (
    ("read responses", "NIU_MST_RD_REQ_SENT", "NIU_MST_RD_RESP_RECEIVED"),
    ("write acks", "NIU_MST_NONPOSTED_WR_REQ_SENT", "NIU_MST_WR_ACK_RECEIVED"),
    ("atomic responses", "NIU_MST_NONPOSTED_ATOMIC_SENT", "NIU_MST_ATOMIC_RESP_RECEIVED"),
)
REGISTERS = sorted({name for _, *names in STARTED_AND_SENT + SENT_AND_RESPONSES for name in names} | set(REQUEST_SLOTS))
# The counters are 32 bits wide and wrap around.
COUNTER_RANGE = 1 << 32


@dataclass
class NocResponsesRow:
    noc: int = triage_field("NoC")
    requests_not_started: int = triage_field("Requests Not Started")
    requests_not_sent: int = triage_field("Requests Not Sent")
    read_responses_missing: int = triage_field("Read Responses Missing")
    write_acks_missing: int = triage_field("Write Acks Missing")
    atomic_responses_missing: int = triage_field("Atomic Responses Missing")
    unrequested_read_responses: int = triage_field("Unrequested Read Responses")


def read_registers(location: OnChipCoordinate, noc_id: NocId) -> dict[str, int]:
    register_store = location.device.get_block(location).get_register_store(noc_id)
    return {name: register_store.read_register(name) for name in REGISTERS}


def difference(minuend: int, subtrahend: int) -> int:
    return (minuend - subtrahend + COUNTER_RANGE // 2) % COUNTER_RANGE - COUNTER_RANGE // 2


def check_noc(location: OnChipCoordinate, noc_id: NocId) -> NocResponsesRow | None:
    values = read_registers(location, noc_id)
    values_again = read_registers(location, noc_id)
    row = NocResponsesRow(noc_id.value, 0, 0, 0, 0, 0, 0)
    problems: list[str] = []

    # A busy NIU reuses its request slots all the time, so they are looked at only if nothing on this NoC moved.
    if values == values_again:
        row.requests_not_started = sum(values[slot] & 1 for slot in REQUEST_SLOTS)
        if row.requests_not_started:
            problems.append(f"requests not started: {row.requests_not_started}")

    for kind, started, sent in STARTED_AND_SENT:
        if (values[started], values[sent]) != (values_again[started], values_again[sent]):
            continue  # requests of this kind are in flight
        not_sent = difference(values[started], values[sent])
        if not_sent > 0:
            row.requests_not_sent += not_sent
            problems.append(f"{kind} requests not sent: {not_sent} ({values[started]} started, {values[sent]} sent)")

    for kind, sent, responses in SENT_AND_RESPONSES:
        if (values[sent], values[responses]) != (values_again[sent], values_again[responses]):
            continue  # requests of this kind are in flight
        missing = difference(values[sent], values[responses])
        counts = f"({values[sent]} sent, {values[responses]} received)"
        if missing > 0:
            problems.append(f"{kind} missing: {missing} {counts}")
            if kind == "read responses":
                row.read_responses_missing = missing
            elif kind == "write acks":
                row.write_acks_missing = missing
            else:
                row.atomic_responses_missing = missing
        elif missing < 0 and kind == "read responses":
            # More write acks or atomic responses than requests is what a multicast gives. Reads have no multicast.
            row.unrequested_read_responses = -missing
            problems.append(f"unrequested read responses: {-missing} {counts}")

    log_check_location(location, not problems, f"NoC{noc_id.value}: [error]" + "; ".join(problems) + "[/].")
    return row if problems else None


def check_noc_responses(location: OnChipCoordinate) -> list[NocResponsesRow] | None:
    if not location.device.is_blackhole():
        return None
    rows = [row for noc_id in (NocId.NOC0, NocId.NOC1) if (row := check_noc(location, noc_id)) is not None]
    return rows or None


def run(args, context: Context):
    run_checks = get_run_checks(args, context)
    return run_checks.run_per_block_check(check_noc_responses, block_filter=["tensix", "eth"])


if __name__ == "__main__":
    run_script()
