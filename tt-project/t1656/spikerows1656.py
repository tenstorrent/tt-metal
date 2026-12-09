"""t1656: the result rows of the op-level spike (test_t1656_spike.py) as a table.
Usage: python3 -I spikerows1656.py <spike.jsonl> [<note>]   ->  stdout (chain1656.sh writes it to post/SPIKE.txt)"""
import json
import sys
from pathlib import Path


def main(argv):
    path = Path(argv[0])
    print(
        f"SPIKE (task 1656): dense layer, factored layer, factored layer with the wide intermediate; {' '.join(argv[1:])}"
    )
    print(
        "Per-device rows of the 10 s first + last request (rung 77824, 9728 rows a device), real Flash weights of the"
    )
    print(
        "block named. Reference = torch float32 on the same (bfloat16-rounded) input and the unrounded weights; compared"
    )
    print("on the first 512 rows of TP chips 0..3 at SP shard 0. rel = |got - ref| / |ref| (Frobenius). ms = best of 3")
    print("rounds of 8 calls, one device sync a round.\n")
    if not path.exists():
        print(f"NO ROWS: {path} is not there (the job did not run or was not fetched)")
        return
    last, order = {}, []
    for line in path.read_text().splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("started"):
            continue
        if r["arm"] not in last:
            order.append(r["arm"])
        last[r["arm"]] = r
    f = lambda v, n=6: "    -    " if v is None else f"{v:.{n}f}"
    print(
        f"{'layer':5} {'blk':>3} {'rank':>5} {'R':>5} {'arm':6} {'ms/call':>8} {'host ms':>8} {'rel float':>10} {'PCC float':>10} {'rel dense':>10} {'PCC dense':>10} {'load1':>6}  note"
    )
    wide = []
    for name in order:
        r = last[name]
        arm = name.rsplit("_", 1)[-1]
        if "error" in r:
            print(
                f"{r.get('kind', '?'):5} {r.get('block', 0):3} {r.get('rank', 0):5} {r.get('R', 0):5} {arm:6} {'RAISED':>8}  {r['error'][:200]}"
            )
        else:
            print(
                f"{r['kind']:5} {r['block']:3} {r['rank']:5} {r['R']:5} {arm:6} {f(r.get('ms'), 3):>8} {f(r.get('host_ms'), 3):>8} "
                f"{f(r.get('rel_float')):>10} {f(r.get('pcc_float'), 7):>10} {f(r.get('rel_dense')):>10} {f(r.get('pcc_dense'), 7):>10} "
                f"{r.get('load1', 0):6.1f}  ref {r.get('ref', '-')}, pipeline limit {r.get('limit')}{'' if r.get('in_limit', True) else ' (rank over it: not kept factored by the pipeline)'}"
            )
        if arm == "wide":
            wide.append((name, r))
    print()
    if not wide:
        print("wide=True: NO ROW (the spike did not reach a wide arm)")
    for name, r in wide:
        if "error" in r:
            print(f"wide=True did NOT run ({name}): {r['error'][:300]}")
        else:
            print(
                f"wide=True ran ({name}): {r.get('ms')} ms a call, rel float {r.get('rel_float')}, PCC float {r.get('pcc_float')}"
            )
    extra = [r for r in last.values() if r["arm"].endswith("group_error")]
    for r in extra:
        print(f"GROUP ERROR {r['arm']}: {r['error'][:300]}")


if __name__ == "__main__":
    main(sys.argv[1:])
