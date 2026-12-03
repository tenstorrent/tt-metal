"""cs_parse.py <sweep prefix> <out.json>: sweep JSON + CORE COUNT from the CSV -> {id: [median, cores, ok]}."""
import csv, json, re, sys


def main():
    pre, out = sys.argv[1], sys.argv[2]
    js = json.load(open(pre + ".json"))
    cores = {}
    for r in csv.DictReader(open(pre + ".csv")):
        if r.get("DEVICE KERNEL DURATION [ns]"):
            cores[int(r["GLOBAL CALL COUNT"]) >> 10] = r.get("CORE COUNT")
    log = open(pre + ".log", errors="replace").read()
    res = {}
    for m in re.finditer(
        r"^BENCH_LAUNCHES case=p(\d+) call=1 launches=\d+ keep=\S+ programs_per_launch=\d+ first_op=(\d+)", log, re.M
    ):
        i, first = m.group(1), int(m.group(2))
        v = js.get("p" + i, {})
        res[i] = [v.get("median"), cores.get(first + 1), v.get("ok")]
    json.dump(res, open(out, "w"))
    print(" ".join(f"{i}:{v[0]:.0f}/{v[1]}{'' if v[2] else '!'}" for i, v in res.items() if v[0]))


if __name__ == "__main__":
    main()
