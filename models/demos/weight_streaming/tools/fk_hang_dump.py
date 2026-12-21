# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Read a Blackhole full-K WS_DBG map while the expert op is stalled, before reset.

Run in the same container as the stalled program. For a quick sample use
python3 tools/fk_hang_dump.py /path/to/map.json state.jsonl --devices 2 3
The file has one record per core per sample. A changing brisc or ncrisc counter
means the corresponding polling loop ran between reads. Queue state is sampled
asynchronously. Use this alongside tt-triage to identify the executing op.
"""

import argparse
import json
import time
from pathlib import Path

from tt_umd import NocId
from ttexalens import tt_exalens_init
from ttexalens import tt_exalens_lib as lib
from ttexalens.coordinate import OnChipCoordinate


def read_core(ctx, addr, dev, x, y):
    loc = OnChipCoordinate.create(f"{x},{y}", device=ctx.devices[dev])

    def read(address, n):
        return lib.read_words_from_device(loc, address, device_id=dev, word_count=n, context=ctx, noc_id=NocId.NOC0)

    w = read(addr, 17)
    r = read(addr + 128 * 4, 18)
    return dict(
        brisc=w[0],
        ncrisc=r[0],
        expert=w[1],
        gather_row=w[2],
        gather_state=w[3],
        send_row=w[4],
        h_sent=w[6],
        x_consumed=w[7],
        rows=w[9],
        writer_id=w[10],
        read_limit=w[12],
        issued_in_block=w[13],
        row_in_expert=w[14],
        pending_reads=w[15],
        counts_ready=w[16],
        h_published=r[5],
        x_sent=r[8],
        reader_rows=r[16],
        reader_id=r[17],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--devices", nargs="+", type=int)
    args = parser.parse_args()
    mapping = json.loads(args.map.read_text())
    cores = [c for c in mapping["cores"] if args.devices is None or c[0] in args.devices]
    if not cores:
        parser.error("no requested devices in this map")
    ctx = tt_exalens_init.init_ttexalens(noc_id=NocId.NOC0)
    failures = 0
    with args.output.open("x", buffering=1) as out:
        for sample in range(2):
            if sample:
                time.sleep(1)
            for dev, group, j, x, y in cores:
                record = dict(sample=sample, device=dev, group=group, j=j, x=x, y=y)
                try:
                    record.update(read_core(ctx, mapping["dbg"], dev, x, y))
                except Exception as exc:
                    record["error"] = str(exc)[:300]
                    failures += 1
                print(json.dumps(record), file=out)
    print(f"{2 * len(cores)} samples, {failures} read errors")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
