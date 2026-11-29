# t1007: where sulphur's Mystic 0.25 file is on blx04 (read only; sourced by prepq1007.sh at the starter's poll and by
# run1007.sh at each job start). Sulphur put it in v1/staging-m025/ and may move it to v1/ (coordinator update 00:31
# PST 11-29): the served folder if the final name is there, else the staging one. A folder that holds a .part of the
# file is skipped: that copy is still being written (a .part is only listed, never opened).
#   file025: 0 with FILE025 set; 4 with PART025 set to what a .part shows, or empty
file025() {
  local d n=v1tm025.safetensors p
  FILE025=; PART025=
  for d in ${T1007_025_DIRS:-/home/sulphur/models/v1 /home/sulphur/models/v1/staging-m025}; do
    p=$(ls -la $d/.$n.part* $d/$n.part* 2> /dev/null | awk -v d=$d '{printf "%.2f GB so far in %s", $5 / 1e9, d; exit}')
    if [ -n "$p" ]; then PART025=$p; continue; fi
    if [ -s $d/$n ]; then FILE025=$d/$n; return 0; fi
  done
  return 4
}
# header025 <file>: the safetensors header hash policy.py keys its defaults by
header025() {
  /home/smarton/fasth3/tt-metal/python_env/bin/python -c "
import hashlib, sys
with open(sys.argv[1], 'rb') as h:
    print(hashlib.sha256(h.read(int.from_bytes(h.read(8), 'little'))).hexdigest())" "$1"
}
