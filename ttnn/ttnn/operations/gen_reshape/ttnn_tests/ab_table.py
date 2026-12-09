"""ab_table.py <ops csv>: the A/B table of test_model_call_forms_perf.py (native rows then two g6 generic_op rows per
case, in parametrize order; relabel cases have no native rows). Prints case, native ns (second call), g6 ns (second
call), ratio."""
import csv
import sys

sys.path.insert(0, "tests/ttnn/unit_tests/operations/gen_reshape")
import ast

src = open("tests/ttnn/unit_tests/operations/gen_reshape/test_model_call_forms_perf.py").read()
ids = [l.split('"')[1] for l in src.splitlines() if l.strip().startswith('("')]
rows = [(r["OP CODE"], int(r["DEVICE KERNEL DURATION [ns]"])) for r in csv.DictReader(open(sys.argv[1]))]
out, i, k = [], 0, 0
while i < len(rows) and k < len(ids):
    native = []
    while i < len(rows) and rows[i][0] != "GenericOpDeviceOperation":
        native.append(rows[i][1])
        i += 1
    g6 = [rows[i][1], rows[i + 1][1]]
    i += 2
    nat = sum(native[len(native) // 2 :]) if native else 0
    out.append((ids[k], nat, g6[1]))
    k += 1
for name, nat, g in out:
    print(f"{name:32s} native {nat:8d}  g6 {g:8d}  g6/native {g / nat if nat else float('inf'):6.2f}")
