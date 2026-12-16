# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

from result_parser import TestRun, process_logs, parse_file, parse_logs_stream
import result_parser

from typing import Optional, TextIO
from argparse import ArgumentParser
from sys import stdout
from queue import Queue, Empty
from threading import Thread
import requests
import asyncio
import json
import os


def runs_to_json(runs: list[TestRun], *, detailed: bool = False, **kwargs) -> str:
    return json.dumps([r.to_dict(detailed=detailed) for r in runs], **kwargs)


def runs_to_jsonf(fname: str, runs: list[TestRun], *, detailed: bool = False, **kwargs) -> None:
    with open(fname, "w") as f:
        json.dump([r.to_dict(detailed=detailed) for r in runs], f, **kwargs)


def batch_worker(q: Queue, http_post_url: str):
    with requests.Session() as session:
        done = False
        while not done:
            data = q.get()
            batch = []
            while True:
                if data == "DONE":
                    done = True
                    break
                batch.append(data)
                try:
                    data = q.get_nowait()
                except Empty:
                    break
            if batch:
                try:
                    session.post(http_post_url, json=batch, timeout=5).raise_for_status()
                except requests.RequestException as error:
                    print(f"Batch request failed: {error}")


def table(title: str, headers: list[str], rows: list[list], *, color_status: bool = False) -> str:
    rows_str = [[str(x) for x in row] for row in rows]
    all_rows = [headers] + rows_str
    widths = [max(len(row[i]) for row in all_rows) for i in range(len(headers))]
    status_colors = (
        {"PASS": "\033[32m", "OK": "\033[32m", "FAIL": "\033[31m", "FAILED": "\033[31m"}
        if color_status and not os.getenv("NO_COLOR")
        else {}
    )

    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    out = []
    out.append("")
    out.append(title)
    out.append(sep)
    out.append("| " + " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))) + " |")
    out.append(sep)
    for row in rows_str:
        cells = []
        for value, width in zip(row, widths):
            color = status_colors.get(value)
            text = f"{color}{value}\033[39m" if color else value
            cells.append(text + " " * (width - len(value)))
        out.append("| " + " | ".join(cells) + " |")
    out.append(sep)
    return "\n".join(out)


def shortname(n: str) -> str:
    return n if "_" not in n else n.split("_")[1]


def print_summary(runs: list[TestRun], outf: TextIO = stdout):
    headers = ["test name", "status"]
    rows = []
    for r in runs:
        rows.append([shortname(r.name), r.status])

    print(table("Test summary", headers, rows, color_status=outf is stdout), file=outf)


def print_test_summary(r: TestRun, bdfs: dict[str, str], outf: TextIO = stdout):
    bank_ids = sorted({int(bank) for chip in r.chips.values() for bank in chip.banks})
    header = ["chip id", "bdf"] + [f"D{i}" for i in bank_ids]
    rows = []
    for chipid, chip in r.chips.items():
        row = [chipid, chip.bdf]
        for bank_id in bank_ids:
            bank = chip.banks.get(bank_id)
            row.append("--" if bank is None or bank.passed is None else "PASS" if bank.passed else "FAIL")
        rows.append(row)

    rows.sort(key=lambda x: x[1])

    print(table(f"{shortname(r.name)} summary", header, rows, color_status=outf is stdout), file=outf)


def print_test_summaries(runs: list[TestRun], bdfs: dict[str, str], outf: TextIO = stdout):
    for r in runs:
        print_test_summary(r, bdfs, outf)


def print_results(runs: list[TestRun], bdfs: dict[str, str], outf: TextIO = stdout):
    print_test_summaries(runs, bdfs, outf)
    print_summary(runs, outf)


def parse_filter(input: str, parser: ArgumentParser) -> str:
    filter = ""
    for part in input.lower().split(","):
        part = part.strip()
        if "persistentoptimalworkersalldrambanks" in part:
            filter += "*PersistentOptimalWorkersAllDramBanks:"
        elif "persistentallworkerssingledramsequentialsweep" in part:
            filter += "*PersistentAllWorkersSingleDramSequentialSweep:"
        elif "persistentpartitionedworkersalldrambanks" in part:
            filter += "*PersistentPartitionedWorkersAllDramBanks:"
        else:
            parser.error(
                f"Invalid test selection: {part}. Valid test names:\nPersistentOptimalWorkersAllDramBanks\nPersistentAllWorkersSingleDramSequentialSweep\nPersistentPartitionedWorkersAllDramBanks"
            )
            exit(1)
    return filter.removesuffix(":")


async def main():
    parser = ArgumentParser()
    parser.add_argument("-t", type=str, help="Tests to be executed")
    parser.add_argument("-q", action="store_true", help="Don't print the logs as the tests run")
    parser.add_argument("-n", action="store_true", help="Don't print the summary")
    parser.add_argument("-v", action="store_true", help="Verbose output")
    parser.add_argument("-i", type=str, help="Input file to parse instead of running the tests")
    parser.add_argument("-o", type=str, help="Output path for the json file")
    parser.add_argument("-l", type=str, help="File path to output logs to")
    parser.add_argument("-d", action="store_true", help="Include individual mismatch records")
    parser.add_argument("-u", type=str, help="Optional HTTP URL to post completed bank results to")
    opts = parser.parse_args()

    filter = parse_filter(opts.t, parser) if opts.t is not None else "*DramDeployment_*"

    logpath = opts.l if opts.l else None
    logf = open(logpath, "w") if logpath else None
    exit_status = 0

    if opts.q:
        result_parser.print_logs = False

    logfile = opts.o if opts.o else "out.json"
    print(f"Writing results to '{logfile}'")
    if logf:
        print(f"Writing logs to '{logpath}'")

    bdfs = {}
    q = Queue() if opts.u else None
    worker = None
    if opts.u:
        print("Sending data to:", opts.u)
        worker = Thread(target=batch_worker, daemon=True, args=(q, opts.u))
        worker.start()

    try:
        if opts.i:
            runs = await process_logs(parse_file(opts.i, logf), bdfs, q, opts.d)
        else:
            program = "build/test/tt_metal/unit_tests_deployment"
            args = [f"--gtest_filter={filter}"]

            env = os.environ
            if not opts.v:
                env["TT_LOGGER_TYPES"] = "Test"

            proc = await asyncio.create_subprocess_exec(program, *args, stdout=asyncio.subprocess.PIPE, env=env)

            exit_status, runs = await asyncio.gather(
                proc.wait(), process_logs(parse_logs_stream(proc.stdout, logf), bdfs, q, opts.d)
            )

    finally:
        if worker is not None:
            q.put("DONE")
            worker.join()

    # pprint.pp(evs)
    # pprint.pp(runs)
    # pprint.pp(bdfs)
    # print(runs_to_json(runs, sort_keys=True, indent=4))

    if not opts.n:
        print_results(runs, bdfs)

    if logf:
        print_results(runs, bdfs, logf)

    runs_to_jsonf(logfile, runs, detailed=opts.d, sort_keys=True, indent=4)

    if logf:
        logf.close()

    exit(exit_status)


if __name__ == "__main__":
    asyncio.run(main())
