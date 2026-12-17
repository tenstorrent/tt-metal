# t2080: shared parts of readA2080.sh and readB2080.sh (sourced). Every heavy step goes through fasth3-cpu, one at a
# time, so the read scripts themselves must NOT be started under fasth3-cpu (its lock is per task and would wait forever).
S=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
Q=/home/smarton/fasth3/data/t2080
P=/home/smarton/fasth3/private/t2080-phase17b
CPU=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
TREE=/home/smarton/fasth3/data/t2069/tree-2e7c94ca15d4
FS=$((1344 * 768 * 3 / 2))
mkdir -p "$Q/out" "$Q/tmp/read" "$P"

die() { echo "$(basename "$0"): $*" >&2; exit 1; }

check_name() { [[ $1 =~ ^[A-Za-z0-9._-]+$ ]] || die "bad name '$1' (letters, digits, . _ - only)"; }

check_yuv() { # whole 1344x768 yuv420 frames, and not growing
    [ -s "$1" ] || die "no raw frames: $1"
    local n
    n=$(stat -c %s "$1")
    [ $((n % FS)) -eq 0 ] || die "$1: $n bytes is not a whole number of 1344x768 frames (still being written?)"
}

# rows17 <yuv>: phase17 --brief as "rail: peaks, lag17, d2@17k/elsewhere; reel: ... (243f)"
rows17() {
    "$CPU" "$PY" "$S/phase17.py" "$1" --size 1344x768 --brief | awk '
        { for (i = 1; i <= NF; i++) {
              if ($i == "on17") { r = $(i - 1); f = $(i - 2); split($(i + 1), a, "/"); k = a[1] }
              if ($i == "lag17") l = $(i + 1)
              if ($i == "d2@17k") d = $(i + 1)
              if ($i == "other") o = $(i + 1)
          }
          s = s sprintf("%s%s: %d, %s, %s/%s", (NR > 1 ? "; " : ""), r, k, l, d, o) }
        END { if (NR != 2) exit 1; print s " (" f ")" }'
}

# crops <yuv> <tag>: the difference crops of frames 15-19 and 32-36, rail and reel, as task 2075 made them
crops() { "$CPU" "$PY" "$S/crops2075.py" "$1" "$2" "$P" > /dev/null || die "crops failed: $2"; }

# put_rows <rows file> <name> <file of new lines>: the name's old lines out, the new ones in
put_rows() {
    (
        flock 9
        { [ -e "$1" ] && awk -v n="$2" '$1 != n' "$1"; cat "$3"; } > "$1.new" && mv "$1.new" "$1"
    ) 9>> "$1.lock"
}
