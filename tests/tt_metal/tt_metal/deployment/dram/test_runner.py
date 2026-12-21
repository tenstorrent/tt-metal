# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

from typing import Optional, AsyncIterator, TextIO
from dataclasses import dataclass
from argparse import ArgumentParser
from enum import Enum, auto
from sys import stdout
from queue import Queue, Empty
from threading import Thread
import requests
import asyncio
import json
import os
import re

timeregex = r"[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]+"
logprefix = rf"{timeregex} [ \t]*\|[ \t]*(?:trace|debug|info|warning|error|critical)[ \t]*\|[ \t]*Test[ \t]*\| "
logsuffix = r" \([^()\r\n]+:[0-9]+\)"
logline = re.compile(logprefix + r"(\|[^()\r\n]*\|)" + logsuffix)
bdf_pattern = r"[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]"
ansi_escape = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
teststart = re.compile(r"^\[[ \t]*RUN[ \t]*\][ \t]+([^\s]+)$")
testend = re.compile(r"^\[[ \t]*(OK|FAILED|SKIPPED)[ \t]*\][ \t]+([^\s]+)[ \t]+\([^()\r\n]*\)$")
testbdf = re.compile(
    logprefix + rf"(?:Starting chip [0-9]+/[0-9]+ )?\[?bdf=({bdf_pattern})(?:\]\[| )device_id=([0-9]+)\]?(?: [^\r\n]*)?"
)
testbankerror = re.compile(
    logprefix + rf"bdf=({bdf_pattern}) device_id=([0-9]+) bank_id=([0-9]+) checked_bytes=([0-9]+) "
    r"write_err=([0-9]+) read_err=([0-9]+)" + logsuffix
)
testmismatch = re.compile(
    logprefix + rf"\[bdf=({bdf_pattern})\]\[device_id=([0-9]+)\]"
    r" Mismatch on dram_controller=([0-9]+) core ([0-9]+-[0-9]+|\([^()\r\n]*\)) pattern=([^\s]+) repeat=([0-9]+)"
    r" pass=([0-9]+): failures=([0-9]+), first_fail_classified_as=([a-zA-Z_]+),"
    r" write_failures=([0-9]+), read_failures=([0-9]+)(?:, words_checked=([0-9]+))?" + logsuffix
)


def strip_ansi(text: str) -> str:
    return ansi_escape.sub("", text)


def is_bdf(text: str) -> bool:
    return re.fullmatch(bdf_pattern, text) is not None


print_logs = True


@dataclass
class TestedBank:
    checked_bytes: Optional[int]
    write_errors: Optional[int]
    read_errors: Optional[int]
    passed: Optional[bool] = None

    def to_dict(self):
        return self.__dict__.copy()


@dataclass
class TestedChips:
    bdf: str
    banks: dict[str, TestedBank]

    def to_dict(self):
        return {
            "bdf": self.bdf,
            "banks": {i: self.banks[i].to_dict() for i in self.banks},
        }


@dataclass
class TestRun:
    name: str
    errors: list[dict]
    chips: dict[str, TestedChips]
    status: str

    def to_dict(self, *, detailed: bool = False):
        chips = {i: self.chips[i].to_dict() for i in self.chips}
        for error in self.errors:
            bank = chips[error["dev_id"]]["banks"][error["bank"]]
            patterns = bank.setdefault("patterns", {})
            pattern = patterns.setdefault(
                error["pattern"],
                {
                    "failed_jobs": 0,
                    "failures": 0,
                    "write_failures": 0,
                    "read_failures": 0,
                    "affected_cores": set(),
                },
            )
            pattern["failed_jobs"] += 1
            for key in ("failures", "write_failures", "read_failures"):
                pattern[key] += error[key]
            pattern["affected_cores"].add(error["core"])

        for chip in chips.values():
            for bank in chip["banks"].values():
                for pattern in bank.get("patterns", {}).values():
                    pattern["affected_cores"] = sorted(pattern["affected_cores"])

        report = {
            "name": self.name,
            "status": self.status,
            "chips": chips,
        }
        if detailed:
            report["errors"] = self.errors
        return report


def runs_to_json(runs: list[TestRun], *, detailed: bool = False, **kwargs) -> str:
    return json.dumps([r.to_dict(detailed=detailed) for r in runs], **kwargs)


def runs_to_jsonf(fname: str, runs: list[TestRun], *, detailed: bool = False, **kwargs) -> None:
    with open(fname, "w") as f:
        json.dump([r.to_dict(detailed=detailed) for r in runs], f, **kwargs)


class EventType(Enum):
    TESTSTART = auto()
    TESTEND = auto()
    MISMATCH = auto()
    BDF = auto()
    BANKERROR = auto()
    BANKTABLE = auto()


@dataclass
class Event:
    typ: EventType
    extra: dict

    def to_dict(self):
        return {"typ": self.typ.name, "extra": self.extra}


def parse_teststart(l: str) -> Optional[Event]:
    m = teststart.fullmatch(l)
    if m is None:
        return None

    testname = m.group(1)
    # print(f"\tTESTSTART '{testname}'")

    return Event(EventType.TESTSTART, {"name": testname})


def parse_testend(l: str) -> Optional[Event]:
    m = testend.fullmatch(l)
    if m is None:
        return None

    status = m.group(1)
    testname = m.group(2)
    # print(f"\tTESTEND '{testname}' '{status}'")

    return Event(EventType.TESTEND, {"name": testname, "status": status})


def parse_mismatch(l: str) -> Optional[Event]:
    m = testmismatch.fullmatch(l)
    if m is None:
        return None

    extra = {
        "bdf": m.group(1),
        "dev_id": m.group(2),
        "bank": int(m.group(3)),
        "core": m.group(4),
        "pattern": m.group(5),
        "repeat": int(m.group(6)),
        "pass": int(m.group(7)),
        "failures": int(m.group(8)),
        "first_fail_classified_as": m.group(9),
        "write_failures": int(m.group(10)),
        "read_failures": int(m.group(11)),
        "words_checked": int(m.group(12)) if m.group(12) is not None else None,
    }
    # print(f"\tMISMATCH '{extra}'")

    return Event(EventType.MISMATCH, extra)


def parse_bdf(l: str) -> Optional[Event]:
    m = testbdf.fullmatch(l)
    if m is None:
        return None

    extra = {
        "bdf": m.group(1),
        "dev_id": m.group(2),
    }
    # print(f"\tBDF '{extra}'")

    return Event(EventType.BDF, extra)


def parse_bankerror(l: str) -> Optional[Event]:
    m = testbankerror.fullmatch(l)
    if m is None:
        return None

    extra = {
        "bdf": m.group(1),
        "dev_id": m.group(2),
        "bank": int(m.group(3)),
        "checked_bytes": int(m.group(4)),
        "write_err": int(m.group(5)),
        "read_err": int(m.group(6)),
    }
    # print(f"\tBANKERROR '{extra}'")

    return Event(EventType.BANKERROR, extra)


def parse_banktable(l: str) -> Optional[Event]:
    m = logline.fullmatch(l)
    if m is None:
        return None
    message = m.group(1)
    if not message.startswith("|") or not message.endswith("|"):
        return None
    cells = [cell.strip() for cell in message.split("|")]
    if len(cells) < 6 or not is_bdf(cells[1]):
        return None
    banks = cells[4:-1]
    if not banks or any(status not in {"OK", "NO", "--"} for status in banks):
        return None
    return Event(EventType.BANKTABLE, {"bdf": cells[1], "banks": banks})


def parse_line(l: str, outf: Optional[TextIO]) -> Optional[Event]:
    if print_logs:
        print(f"l: {l}")

    if outf:
        print(f"l: {l}", file=outf)

    l = strip_ansi(l).removeprefix("l: ")
    parsers = [
        parse_banktable,
        parse_teststart,
        parse_bankerror,
        parse_mismatch,
        parse_testend,
        parse_bdf,
    ]

    for p in parsers:
        if r := p(l):
            return r

    return None


async def parse_logs_stream(inf: asyncio.StreamReader, outf: Optional[TextIO]) -> AsyncIterator[Event]:
    while True:
        l = await inf.readline()
        if l == b"":
            break

        r = parse_line(l.decode("utf-8").strip(), outf)
        if r is not None:
            yield r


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


def publish_bank(
    test: str, chipid: str, bank_id: int, chips: dict, errors: list[dict], q: Optional[Queue], detailed: bool
):
    if q is None:
        return
    chip = chips[chipid]
    bank_errors = [error for error in errors if error["dev_id"] == chipid and error["bank"] == bank_id]
    run = TestRun(test, bank_errors, {chipid: TestedChips(chip.bdf, {bank_id: chip.banks[bank_id]})}, "")
    report = run.to_dict(detailed=detailed)
    payload = {
        "test": test,
        "dev_id": chipid,
        "bdf": chip.bdf,
        "bank": bank_id,
        **report["chips"][chipid]["banks"][bank_id],
    }
    if detailed:
        payload["errors"] = report["errors"]
    q.put(payload)


async def process_logs(
    events: AsyncIterator[Event], bdfs: dict[str, str], q: Optional[Queue], detailed: bool
) -> list[TestRun]:
    return [run async for run in parse_evs(events, bdfs, q, detailed)]


async def parse_evs(
    evs: AsyncIterator[Event], bdfs: dict[str, str], q: Optional[Queue], detailed: bool
) -> AsyncIterator[TestRun]:
    test: str = ""
    runs: list[TestRun] = []
    errors: list[dict] = []
    chips: dict[str, TestedChips] = {}

    def ensure_chip(extra: dict):
        chipid = extra["dev_id"]
        if chipid not in chips:
            chips[chipid] = TestedChips(extra["bdf"], {})

    async for e in evs:
        if e.typ == EventType.TESTSTART:
            test = e.extra["name"]
            errors = []
            chips = {}
        elif e.typ == EventType.TESTEND:
            runs.append(TestRun(test, errors, chips, e.extra["status"]))
            errors = []
            chips = {}
            test = ""
        elif e.typ == EventType.MISMATCH:
            errors.append(e.extra)
            ensure_chip(e.extra)
            bank = chips[e.extra["dev_id"]].banks.setdefault(e.extra["bank"], TestedBank(None, 0, 0))
            bank.write_errors = (bank.write_errors or 0) + 4 * e.extra["write_failures"]
            bank.read_errors = (bank.read_errors or 0) + 4 * e.extra["read_failures"]
            bank.passed = False
            bdfs[e.extra["dev_id"]] = e.extra["bdf"]
        elif e.typ == EventType.BDF:
            bdfs[e.extra["dev_id"]] = e.extra["bdf"]
        elif e.typ == EventType.BANKERROR:
            ensure_chip(e.extra)
            b = TestedBank(e.extra["checked_bytes"], e.extra["write_err"], e.extra["read_err"])
            chips[e.extra["dev_id"]].banks[e.extra["bank"]] = b
            b.passed = b.write_errors == 0 and b.read_errors == 0
            # print(chips)
            publish_bank(test, e.extra["dev_id"], e.extra["bank"], chips, errors, q, detailed)
        elif e.typ == EventType.BANKTABLE:
            chipid = next((dev_id for dev_id, bdf in bdfs.items() if bdf == e.extra["bdf"]), None)
            if chipid is None:
                continue
            ensure_chip({"dev_id": chipid, "bdf": e.extra["bdf"]})
            for bank_id, status in enumerate(e.extra["banks"]):
                if status == "--":
                    continue
                bank = chips[chipid].banks.setdefault(bank_id, TestedBank(None, None, None))
                bank.passed = status == "OK" and bank.passed is not False
                if bank.passed:
                    bank.write_errors = bank.read_errors = 0
                publish_bank(test, chipid, bank_id, chips, errors, q, detailed)

    for run in runs:
        yield run


def table(title: str, headers: list[str], rows: list[list], *, color_status: bool = False) -> str:
    rows_str = [[str(x) for x in row] for row in rows]
    all_rows = [headers] + rows_str
    widths = [max(len(row[i]) for row in all_rows) for i in range(len(headers))]
    status_colors = (
        {"PASS": "\033[32m", "OK": "\033[32m", "FAIL": "\033[31m", "FAILED": "\033[31m"} if color_status else {}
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


async def parse_file(file: str, outf: Optional[TextIO]) -> AsyncIterator[Event]:
    with open(file, encoding="utf-8") as stream:
        for line in stream:
            event = parse_line(line.strip(), outf)
            if event is not None:
                yield event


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
        global print_logs
        print_logs = False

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
