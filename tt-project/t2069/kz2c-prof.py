# kz2c-prof.py <target tree> <base tree (ce7d111b5cdd)> <t767_prof.hpp>: t840's prof840.py, run unchanged but for its
# streaming-kernel table re-picked for land2d a1a289ce44fa (= the kernels of build 91b739f8f40b). Profiling only.
# On that head S2 and S2b sit in a loop (`for (bool with_stored = false;; with_stored = true)`, 5cb1f0c2f2ef) that
# may run twice, so base line 688 (end of S2) has no counterpart outside the loop and a mark inside it would be out
# of scope at base line 748. Re-pick: drop the 688 mark; the 748 mark (after the loop) closes slot 22 instead of 23.
# Slot 22 is then S2 + S2b of every round, slot 23 stays 0; both are in table840.py's "math" (slots 21-26), so the
# buckets do not change.
import sys

P840 = "/home/smarton/fasth3/tt-metal/tt-project/t840/prof840.py"
src = open(P840).read()
EDITS = [
    (
        '    (688, "CircularBuffer(cb_exp_max_diff).wait_front(stats_cap);", "a", "T767_ADD(22, s2); T767_T0(s2b);"),\n',
        "",
    ),
    ('(748, "}", "a", "T767_ADD(23, s2b); T767_T0(s3);")', '(748, "}", "a", "T767_ADD(22, s2); T767_T0(s3);")'),
]
for old, new in EDITS:
    assert src.count(old) == 1, old
    src = src.replace(old, new)
sys.argv = [P840] + sys.argv[1:]
exec(compile(src, P840 + " (kz2c table)", "exec"), {"__name__": "__main__"})
