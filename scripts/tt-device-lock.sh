# tt-device-lock.sh: the device lock shared by run_safe_pytest.sh, tt-probe.sh and eval_test_runner.sh (source me).
#
# Without TT_VISIBLE_DEVICES a run owns the whole host: an exclusive flock on /tmp/tt-device.lock, as before.
# With TT_VISIBLE_DEVICES (one host's chips split between jobs, e.g. the two 2x2 halves of a 2x4 box) a run takes a
# SHARED flock on /tmp/tt-device.lock, so whole-host runs and resets wait for it and it waits for them, plus an
# exclusive flock per chip, lowest id first, so overlapping chip sets (0,1 and 0,1,2,3) exclude each other and two
# runs cannot deadlock. Its dirty flag is per chip set (ids sorted, so 1,0 and 0,1 are the same set) and its resets
# touch only its own boards (UMD ids, as TT_VISIBLE_DEVICES names them; tt-smi runs without the variable so the ids
# are not renumbered).
#
# tt_device_lock_setup   sets TT_DEVICE_LOCK_FILE, TT_DEVICE_LOCK_MODE (-x | -s), DIRTY flag TT_DEVICE_DIRTY_FLAG,
#                        TT_SMI_RESET_TARGETS (empty = every board) and TT_DEVICE_CHIPS
# tt_device_lock_chips   after the caller holds fd 9 on TT_DEVICE_LOCK_FILE: takes the per-chip locks (fds 20+);
#                        no-op without TT_VISIBLE_DEVICES. Prints what it waits for; returns non-zero on failure.
# tt_device_reset        tt-smi -r of this run's boards
#
# Device regions: with TT_DEVICE_REGIONS=<regions.json> and TT_VISIBLE_DEVICES unset, the machine is a pool of
# regions (chip sets, each with the env that opens it: mesh graph descriptor, mesh shape; see scripts/tt_regions.py).
# tt_device_lock_chips then LEASES one free region: it tries each region's chip locks without waiting, starting at a
# pid-derived offset so concurrent runs spread out, keeps the first region whose chips are all free, and exports
# that region's TT_VISIBLE_DEVICES and env (children inherit them and lease nothing). While every region is busy it
# waits. TT_DEVICE_REGION=<name>[,<name>...] narrows the pool. A region marked reset=host (boards that only reset as
# a whole host) resets the whole host, after every other region's run has finished. A region marked reset=none (a
# Galaxy: no agent may reset it; recovery is the site's recover-hosts) is never reset: a clean run releases it as it
# is, and a run that left it dirty (a hang) QUARANTINES it -- leasing skips it until it is recovered (its
# /tmp/tt-device.dirty.<chips> flag removed), and fails once every region of the pool is quarantined (unless a machine
# reset is pending: then it waits for it).
#
# Machine reset (opt-in: a regions file with "machine_reset": "<command>", a Galaxy whose owner allows
# "tt-smi -glx_reset"): a quarantined region is reset as soon as it is lost, not left for recover-hosts.
#   tt_device_machine_reset <reason>       resets the whole machine: it takes the reset marker (new leases hold off),
#                        waits for every running region job (the host lock, exclusive; at most
#                        TT_DEVICE_RESET_DRAIN_MAX_S), runs the command, checks every chip came back and clears the
#                        quarantine flags. One reset at a time: the marker names its owner, every change to it happens
#                        under its own lock, only the owner removes it, and a second caller waits for the first one's
#                        reset. A failed reset keeps the flags and writes TT_DEVICE_RESET_FAILED: no new reset for
#                        TT_DEVICE_RESET_RETRY_S after it (remove the file after recovering the machine by hand).
#   Called by: tt_device_recover_lost_region (the exit of a run that left its region dirty, once it has given its
#   locks back), leasing (a quarantined region found: a run killed halfway, a reset that never happened) and
#   tt_device_machine_reset_if_quarantined (eval_test_runner.sh, the start of a golden run).
#
# Repeat-hang guard (any reset=none region in the pool: there a hang costs a region or a machine reset):
#   tt_device_record_hang <key> <label>    after a hang; tt_device_hang_key builds the key (checkout + test selection)
#   tt_device_hang_guard <key> <label>     before a run: refuses (1, message on stderr) a key that hung
#                        TT_DEVICE_HANG_LIMIT times (2) in the last TT_DEVICE_HANG_WINDOW_S (1800 s)

# Where the lock, flag and marker files live: /tmp, shared with every user of the machine. On a machine where another
# user left a tt-device file there that we cannot read (seen on a LoudBox: /tmp/tt-device.lock mode 660 of another
# user), every process of ours uses /tmp/tt-device-$USER instead: the same choice for all of them, so our runs still
# coordinate (other users could not read our files either way). TT_DEVICE_LOCK_DIR overrides it.
_tt_device_pick_lock_dir() {
    local f
    for f in /tmp/tt-device.lock /tmp/tt-device.lock.chip* /tmp/tt-device.reset-pending.lock; do
        if [[ -e "$f" && ! -r "$f" ]]; then
            TT_DEVICE_LOCK_DIR="/tmp/tt-device-${USER:-$(id -un)}"
            mkdir -p "$TT_DEVICE_LOCK_DIR" 2>/dev/null
            return
        fi
    done
    TT_DEVICE_LOCK_DIR=/tmp
}
# The pick is per host: a directory picked on another host and inherited through the environment (a login node's
# runner starting its children on reserved nodes through xrun / srun) is that host's choice, not this one's: pick again
# (12-15: a LoudBox's /tmp/tt-device.lock belonged to another user, and the golden shards there inherited /tmp from the
# login node, failed to lock, and their tests went unrun). A directory set by the caller (no TT_DEVICE_LOCK_DIR_HOST) stays.
if [[ -n "${TT_DEVICE_LOCK_DIR_HOST:-}" && "$TT_DEVICE_LOCK_DIR_HOST" != "$(hostname)" ]]; then
    unset TT_DEVICE_LOCK_DIR
fi
if [[ -z "${TT_DEVICE_LOCK_DIR:-}" ]]; then
    _tt_device_pick_lock_dir
    TT_DEVICE_LOCK_DIR_HOST="$(hostname)"
    export TT_DEVICE_LOCK_DIR_HOST
fi
export TT_DEVICE_LOCK_DIR

tt_device_lock_setup() {
    TT_DEVICE_LOCK_FILE="${TT_DEVICE_LOCK_DIR}/tt-device.lock"
    TT_DEVICE_DIRTY_FLAG="${TT_DEVICE_LOCK_DIR}/tt-device.dirty"
    TT_DEVICE_LOCK_MODE="-x"
    TT_SMI_RESET_TARGETS=()
    TT_DEVICE_CHIPS=()
    TT_DEVICE_RESET_SCOPE="boards"
    TT_DEVICE_REGION_POOL=()
    TT_DEVICE_MACHINE_RESET_CMD=""
    if [[ -n "${TT_VISIBLE_DEVICES:-}" ]]; then
        _tt_device_use_chips "$TT_VISIBLE_DEVICES"
    elif [[ -n "${TT_DEVICE_REGIONS:-}" ]]; then
        local helper
        helper="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/tt_regions.py"
        if ! mapfile -t TT_DEVICE_REGION_POOL < <(python3 -I "$helper" shell "$TT_DEVICE_REGIONS" "${TT_DEVICE_REGION:-}") \
            || [[ ${#TT_DEVICE_REGION_POOL[@]} -eq 0 ]]; then
            echo "tt-device-lock: no usable region in TT_DEVICE_REGIONS=$TT_DEVICE_REGIONS${TT_DEVICE_REGION:+ (TT_DEVICE_REGION=$TT_DEVICE_REGION)}" >&2
            exit 2
        fi
        # A split run: share the whole-host lock with the other regions' runs.
        TT_DEVICE_LOCK_MODE="-s"
        TT_DEVICE_MACHINE_RESET_CMD="$(python3 -I "$helper" machine-reset "$TT_DEVICE_REGIONS" 2>/dev/null)" \
            || TT_DEVICE_MACHINE_RESET_CMD=""
    fi
}

# Per-chip-set lock bookkeeping for the chips in $1 (comma separated).
_tt_device_use_chips() {
    mapfile -t TT_DEVICE_CHIPS < <(tr ', ' '\n\n' <<< "$1" | grep . | sort -n -u)
    local key
    key="$(IFS=-; echo "${TT_DEVICE_CHIPS[*]}")"
    TT_DEVICE_DIRTY_FLAG="${TT_DEVICE_LOCK_DIR}/tt-device.dirty.${key}"
    TT_DEVICE_LOCK_MODE="-s"
    TT_SMI_RESET_TARGETS=("${TT_DEVICE_CHIPS[@]}")
}

# Open chip $1's lock file on fd $2.
_tt_device_open_chip() {
    local path="${TT_DEVICE_LOCK_DIR}/tt-device.lock.chip$1"
    # Several users can share a node: create the file world-writable and open it read-only (flock needs no
    # write access), so a file another user created still works.
    [[ -e "$path" ]] || (umask 000 && : >> "$path") 2>/dev/null
    eval "exec $2<\"\$path\""
}

# Lock every chip in "$@" now or none of them: 0 = all held on fds 20+, 1 = one was busy (all released).
_tt_device_try_chips() {
    local chip fd=20 f
    for chip in "$@"; do
        if ! _tt_device_open_chip "$chip" "$fd" || ! flock -n "$fd"; then
            for ((f = 20; f <= fd; f++)); do eval "exec ${f}<&-"; done
            return 1
        fi
        fd=$((fd + 1))
    done
}

# Release the chip locks _tt_device_try_chips took for "$@" (fds 20+).
_tt_device_release_chips() {
    local f
    for ((f = 20; f < 20 + $#; f++)); do eval "exec ${f}<&-"; done
}

# A process waiting to reset the whole host (a reset=host region, a machine reset) owns this marker (it holds its pid);
# new leases hold off until it is done, so busy neighbours cannot starve it (flock gives a waiting exclusive lock no
# priority over new shared ones).
TT_DEVICE_RESET_PENDING="${TT_DEVICE_LOCK_DIR}/tt-device.reset-pending"
# Written by a failed machine reset (when, why, what): no new one for TT_DEVICE_RESET_RETRY_S after it.
TT_DEVICE_RESET_FAILED="${TT_DEVICE_LOCK_DIR}/tt-device.reset-failed"
# One line per hang on a reset=none region: epoch, key, region, label (tt_device_record_hang).
TT_DEVICE_HANG_LOG="${TT_DEVICE_LOCK_DIR}/tt-device.hangs"
# The pids of hung runs a machine reset waits for: while one of them is alive no machine reset starts (each one's exit
# handler asks for it), so leases on healthy regions are not held off by a drain that cannot end.
TT_DEVICE_RESET_DEFERRED="${TT_DEVICE_LOCK_DIR}/tt-device.reset-deferred"

# Several users can share a node: create shared files world-writable.
_tt_device_touch_shared() {
    [[ -e "$1" ]] || (umask 000 && : >> "$1") 2>/dev/null
}

# A live process (any user's: kill -0 fails on another user's pid).
_tt_device_pid_alive() {
    [[ "$1" =~ ^[0-9]+$ ]] && [[ -d "/proc/$1" ]]
}

_tt_device_reset_pending() {
    _tt_device_pid_alive "$(cat "$TT_DEVICE_RESET_PENDING" 2>/dev/null)"
}

# claim | release the reset marker, under the marker's own lock so two resets never share it or remove each other's.
# claim: 0 when this process owns it now (it was free, its owner is gone, or it was already ours); 1 when another live
# process owns it. release: removes it only when this process owns it.
_tt_device_reset_marker() {
    local op="$1" fd owner rc=1
    _tt_device_touch_shared "${TT_DEVICE_RESET_PENDING}.lock"
    exec {fd}<"${TT_DEVICE_RESET_PENDING}.lock" || return 1
    flock -x "$fd"
    owner="$(cat "$TT_DEVICE_RESET_PENDING" 2>/dev/null)"
    if [[ "$op" == claim ]]; then
        if [[ "$owner" == "$$" ]] || ! _tt_device_pid_alive "$owner"; then
            (umask 000 && echo "$$" > "$TT_DEVICE_RESET_PENDING") 2>/dev/null && rc=0
        fi
    else
        [[ "$owner" == "$$" ]] && rm -f "$TT_DEVICE_RESET_PENDING"
        rc=0
    fi
    exec {fd}<&-
    return $rc
}

# The dirty flag of chip list $1 (comma separated), as _tt_device_use_chips names it.
_tt_device_dirty_flag_of() {
    echo "${TT_DEVICE_LOCK_DIR}/tt-device.dirty.$(tr ', ' '\n\n' <<< "$1" | grep . | sort -n -u | paste -sd-)"
}

# 0 when a dirty flag names any chip of comma-separated list $1 (any chip set: regions of other files overlap).
_tt_device_dirty_overlap() {
    local f set chip
    for f in ${TT_DEVICE_LOCK_DIR}/tt-device.dirty.*; do
        [[ -e "$f" ]] || continue
        set="-${f#${TT_DEVICE_LOCK_DIR}/tt-device.dirty.}-"
        for chip in ${1//,/ }; do
            [[ "$set" == *"-${chip}-"* ]] && return 0
        done
    done
    return 1
}

_tt_device_lease_region() {
    local n=${#TT_DEVICE_REGION_POOL[@]} start i name chips scope exports waited=0 quarantined lost
    start=$(($$ % n))
    while :; do
        quarantined=()
        # A quarantine nobody is resetting (a run killed halfway, a reset that never ran), anywhere in the machine:
        # reset the machine first, holding no lock (the reset waits for every running region job), then lease.
        if _tt_device_machine_reset_allowed && lost="$(_tt_device_leftover_flags)" && [[ -n "$lost" ]]; then
            flock -u 9
            tt_device_machine_reset "quarantined chips $(sed "s|${TT_DEVICE_LOCK_DIR}/tt-device.dirty.||" <<< "$lost" | paste -sd' ') found while leasing"
            flock -s 9 || return 1
            continue
        fi
        if ! _tt_device_reset_pending; then
            for ((i = 0; i < n; i++)); do
                IFS=$'\t' read -r name chips scope exports <<< "${TT_DEVICE_REGION_POOL[$(((start + i) % n))]}"
                if _tt_device_try_chips ${chips//,/ }; then
                    # reset=none: a run keeps its chips' dirty flag while it runs and removes it when it ends clean.
                    # Holding every chip here, no run holds any of them, so a flag that names one of them (this
                    # region's, or an overlapping region's from another regions file) was left by a hang or a killed
                    # run, and nothing here may reset it: release the chips and skip the region.
                    if [[ "$scope" == none ]] && _tt_device_dirty_overlap "$chips"; then
                        _tt_device_release_chips ${chips//,/ }
                        quarantined+=("$name")
                        continue
                    fi
                    eval "$exports"
                    _tt_device_use_chips "$chips"
                    TT_DEVICE_RESET_SCOPE="$scope"
                    [[ "$scope" == host ]] && TT_SMI_RESET_TARGETS=()
                    echo "tt-device-lock: leased region ${name} (chips ${chips}${TT_DEVICE_REGION_MESH_SHAPE:+, mesh ${TT_DEVICE_REGION_MESH_SHAPE}})" >&2
                    return 0
                fi
            done
        fi
        if ((${#quarantined[@]} == n)); then
            echo "tt-device-lock: every region of ${TT_DEVICE_REGIONS} is quarantined after a hang (${quarantined[*]}); recover the machine (recover-hosts), then remove ${TT_DEVICE_LOCK_DIR}/tt-device.dirty.*${TT_DEVICE_MACHINE_RESET_CMD:+ and ${TT_DEVICE_RESET_FAILED}}" >&2
            return 1
        fi
        if ((waited % 60 == 0)); then
            ((${#quarantined[@]})) && echo "tt-device-lock: quarantined after a hang, skipped: ${quarantined[*]}" >&2
            if _tt_device_reset_pending; then
                echo "tt-device-lock: a whole-host reset is pending (pid $(cat "$TT_DEVICE_RESET_PENDING" 2>/dev/null)), waiting (${waited}s)" >&2
            else
                echo "tt-device-lock: all ${n} regions of ${TT_DEVICE_REGIONS} busy, waiting (${waited}s)" >&2
            fi
        fi
        # Wait without the shared host lock, so a region waiting to reset the whole host (it holds its own chips and
        # needs the host lock exclusive) is never blocked by a run that is only queueing.
        flock -u 9
        sleep 2
        waited=$((waited + 2))
        flock -s 9 || return 1
    done
}

# After a lease: keep this run's outputs apart from the other regions' runs, which may share this checkout. A
# region runs one job at a time, so generated/region-<name>/ is this run's own: inspector + watcher logs
# (TT_METAL_LOGS_PATH), profiler logs + reports (TT_METAL_PROFILER_DIR), and TT_DEVICE_REGION_OUT for the
# caller's triage report. Values the caller already set win. No-op outside a leased region.
tt_device_region_dirs() {
    local repo="$1"
    [[ -n "${TT_DEVICE_REGION_NAME:-}" ]] || return 0
    TT_DEVICE_REGION_OUT="${repo}/generated/region-${TT_DEVICE_REGION_NAME}"
    mkdir -p "$TT_DEVICE_REGION_OUT"
    export TT_METAL_LOGS_PATH="${TT_METAL_LOGS_PATH:-$TT_DEVICE_REGION_OUT}"
    export TT_METAL_PROFILER_DIR="${TT_METAL_PROFILER_DIR:-$TT_DEVICE_REGION_OUT/profiler}"
}

tt_device_lock_chips() {
    if [[ ${#TT_DEVICE_REGION_POOL[@]} -gt 0 ]]; then
        _tt_device_lease_region
        return
    fi
    local chip fd=20 path
    for chip in "${TT_DEVICE_CHIPS[@]}"; do
        path="${TT_DEVICE_LOCK_DIR}/tt-device.lock.chip${chip}"
        _tt_device_open_chip "$chip" "$fd" || return 1
        if ! flock -n "$fd"; then
            echo "tt-device-lock: waiting for chip ${chip} (${path})" >&2
            flock "$fd" || return 1
        fi
        fd=$((fd + 1))
    done
}

# Quarantine flags (left-over dirty flags: no run holds any of their chips), one per line.
_tt_device_leftover_flags() {
    local f c
    for f in ${TT_DEVICE_LOCK_DIR}/tt-device.dirty.*; do
        [[ -e "$f" ]] || continue
        if ( for c in $(tr '-' ' ' <<< "${f#${TT_DEVICE_LOCK_DIR}/tt-device.dirty.}"); do
                 [[ "$c" =~ ^[0-9]+$ ]] || exit 1
                 _tt_device_touch_shared "${TT_DEVICE_LOCK_DIR}/tt-device.lock.chip$c"  # no lock file yet: nobody holds the chip
                 exec {fd}<"${TT_DEVICE_LOCK_DIR}/tt-device.lock.chip$c" 2>/dev/null || exit 1
                 flock -n "$fd" || exit 1
             done ); then
            echo "$f"
        fi
    done
}

# 0 while a failed machine reset is younger than TT_DEVICE_RESET_RETRY_S (default 1800 s).
_tt_device_reset_failed_recently() {
    local at
    at="$(stat -c %Y "$TT_DEVICE_RESET_FAILED" 2>/dev/null)" || return 1
    (( $(date +%s) - at < ${TT_DEVICE_RESET_RETRY_S:-1800} ))
}

# 0 when this process may start a machine reset now: the regions file has a machine_reset command, no reset is
# pending and the last one did not fail recently.
_tt_device_machine_reset_allowed() {
    [[ -n "${TT_DEVICE_MACHINE_RESET_CMD:-}" ]] || return 1
    _tt_device_reset_pending && return 1
    _tt_device_reset_deferred && return 1
    ! _tt_device_reset_failed_recently
}

# Live hung runs: run_safe_pytest.sh / tt-probe.sh sessions (pid = the name of their triage log) whose dispatch-timeout
# triage log is written; this shell excluded.
_tt_device_hung_runs() {
    local f p
    for f in /tmp/safe-pytest-triage-*.log /tmp/tt-probe-triage-*.log; do
        [[ -s "$f" ]] || continue
        p=${f##*-}
        p=${p%.log}
        [[ "$p" =~ ^[0-9]+$ && "$p" != "$$" ]] && kill -0 "$p" 2>/dev/null && echo "$p"
    done | sort -u
}

# How many locks are held on the host lock file: one per region job (blocked waiters, such as a draining reset, are
# not counted). From /proc/locks: lslocks lists nothing on some nodes, and the pid there is the flock helper's.
_tt_device_lock_entries() {
    local dev ino key
    dev=$(stat -c %D "${TT_DEVICE_LOCK_DIR}/tt-device.lock" 2>/dev/null) && ino=$(stat -c %i "${TT_DEVICE_LOCK_DIR}/tt-device.lock" 2>/dev/null) \
        || { echo 0; return; }
    dev=$((16#$dev))  # /proc/locks names the file as major:minor:inode, major and minor in hex
    key=$(printf '%02x:%02x:%d' $(( (dev >> 8) & 0xfff )) $(( (dev & 0xff) | ((dev >> 12) & 0xfff00) )) "$ino")
    awk -v key="$key" '$2 != "->" && $6 == key { n++ } END { print n + 0 }' /proc/locks 2>/dev/null
}

# The hung runs' pids when they are all that still holds the host lock; status 1 otherwise. Their regions are dead
# already, and each one's exit handler asks for the machine reset.
_tt_device_only_hung_holders() {
    local hung n
    hung=$(_tt_device_hung_runs)
    [[ -n "$hung" ]] || return 1
    n=$(_tt_device_lock_entries)
    (( n > 0 && n <= $(wc -l <<< "$hung") )) || return 1
    echo $hung
}

# A machine reset deferred to the end of hung runs (TT_DEVICE_RESET_DEFERRED): true while one of them, other than
# this shell, is alive; the file goes once none is.
_tt_device_reset_deferred() {
    local p
    [[ -f "$TT_DEVICE_RESET_DEFERRED" ]] || return 1
    for p in $(cat "$TT_DEVICE_RESET_DEFERRED" 2>/dev/null); do
        [[ "$p" != "$$" ]] && kill -0 "$p" 2>/dev/null && return 0
    done
    rm -f "$TT_DEVICE_RESET_DEFERRED"
    grep -q "machine reset deferred" "$TT_DEVICE_RESET_FAILED" 2>/dev/null && rm -f "$TT_DEVICE_RESET_FAILED"
    return 1
}

# Who holds or waits for the host lock (pid and command), for the reset's progress lines.
_tt_device_lock_holders() {
    local p out=""
    for p in $(lslocks --noheadings --raw --output PID,PATH 2>/dev/null \
            | awk -v f="${TT_DEVICE_LOCK_DIR}/tt-device.lock" '$2 == f && $1 != "0" {print $1}' | sort -u | head -8); do
        [[ "$p" == "$$" ]] && continue
        out+="${p} ($(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | cut -c1-100)); "
    done
    echo "${out:-$(_tt_device_lock_entries) region job(s)}"
}

# One machine_reset record in the run's device timing log: ok, drain s, reset s, devices, reason.
_tt_device_reset_event() {
    [[ -n "${TT_DEVICE_TIMING_LOG:-}" ]] || return 0
    local reason="${5//\\/\\\\}"
    reason="${reason//\"/\\\"}"
    local tag="${TT_DEVICE_TIMING_TAG:-}"
    tag="${tag//\"/}"
    printf '{"event":"machine_reset","at_ms":%s,"ok":%s,"drain_s":%d,"seconds":%d,"devices":%d,"reason":"%s","tag":"%s"}\n' \
        "$(date +%s%3N)" "$1" "$2" "$3" "$4" "$reason" "$tag" >> "$TT_DEVICE_TIMING_LOG" 2>/dev/null || true
}

# A failed machine reset: $1 what failed, $2 why the reset ran. The quarantine stays.
_tt_device_reset_failed() {
    echo "tt-device-lock: machine reset FAILED ($1): the quarantine stays; no new machine reset for ${TT_DEVICE_RESET_RETRY_S:-1800} s (remove ${TT_DEVICE_RESET_FAILED} after recovering the machine by hand)" >&2
    (umask 000 && printf '%s pid %s: %s (reset for: %s)\n' "$(date '+%F %T')" "$$" "$1" "$2" > "$TT_DEVICE_RESET_FAILED") 2>/dev/null
}

# Reset the whole machine for reason $1 with the regions file's machine_reset command. Call it holding no device lock.
# Returns 0 when no quarantine is left. See the header.
tt_device_machine_reset() {
    local reason="$1" cmd="${TT_DEVICE_MACHINE_RESET_CMD:-}" fd t0 drain n0 n1 rc=0 hung
    [[ -n "$cmd" ]] || return 1
    if ! _tt_device_reset_marker claim; then
        echo "tt-device-lock: a machine reset is already pending (pid $(cat "$TT_DEVICE_RESET_PENDING" 2>/dev/null)); waiting for it" >&2
        while _tt_device_reset_pending; do sleep 2; done
        [[ -z "$(_tt_device_leftover_flags)" ]]
        return
    fi
    if _tt_device_reset_deferred; then
        _tt_device_reset_marker release
        echo "tt-device-lock: no machine reset yet: hung run(s) $(paste -sd' ' "$TT_DEVICE_RESET_DEFERRED") still hold their regions; it runs when they end (their exit asks for it)" >&2
        return 1
    fi
    if _tt_device_reset_failed_recently; then
        _tt_device_reset_marker release
        echo "tt-device-lock: no machine reset: the last one failed less than ${TT_DEVICE_RESET_RETRY_S:-1800} s ago ($(head -c 300 "$TT_DEVICE_RESET_FAILED" 2>/dev/null)); remove ${TT_DEVICE_RESET_FAILED} after recovering the machine by hand" >&2
        return 1
    fi
    echo "tt-device-lock: machine reset (${reason}): new leases wait; waiting for the running region jobs to finish, then '${cmd}'" >&2
    _tt_device_touch_shared "${TT_DEVICE_LOCK_DIR}/tt-device.lock"
    exec {fd}<"${TT_DEVICE_LOCK_DIR}/tt-device.lock"
    t0=$SECONDS
    until flock -x -w "${TT_DEVICE_RESET_POLL_S:-60}" "$fd"; do
        # Only hung runs left: they may never end (a --run-all session going on against its dead device held a Galaxy
        # row for 4 hours), and holding new leases off for them stops the healthy regions too. Defer to their exit.
        if hung=$(_tt_device_only_hung_holders); then
            (umask 000 && echo "$hung" > "$TT_DEVICE_RESET_DEFERRED") 2>/dev/null
            # Also as a failed reset: a run started before this code knows only that marker, and without it would start
            # its own drain at once (12-12 04:13). Cleared with the deferral (_tt_device_reset_deferred).
            _tt_device_reset_failed "machine reset deferred to hung run(s) ${hung}" "$reason" 2>/dev/null
            echo "tt-device-lock: machine reset deferred after $((SECONDS - t0)) s: only hung run(s) hold regions ($(_tt_device_lock_holders)); it runs when they end" >&2
            _tt_device_reset_event false "$((SECONDS - t0))" 0 0 "deferred to hung run(s) ${hung}: ${reason}"
            exec {fd}<&-
            _tt_device_reset_marker release
            return 1
        fi
        if ((SECONDS - t0 >= ${TT_DEVICE_RESET_DRAIN_MAX_S:-1800})); then
            _tt_device_reset_failed "region jobs still running after $((SECONDS - t0)) s: $(_tt_device_lock_holders)" "$reason"
            _tt_device_reset_event false "$((SECONDS - t0))" 0 0 "$reason"
            exec {fd}<&-
            _tt_device_reset_marker release
            return 1
        fi
        echo "tt-device-lock: machine reset: still waiting for running region jobs ($((SECONDS - t0)) s): $(_tt_device_lock_holders)" >&2
    done
    drain=$((SECONDS - t0))
    # Holding the host lock exclusively, no region job runs: every dirty flag left is a quarantine.
    if compgen -G "${TT_DEVICE_LOCK_DIR}/tt-device.dirty.*" > /dev/null; then
        n0=$(ls /dev/tenstorrent 2>/dev/null | wc -l)
        t0=$SECONDS
        # Its own session, with the stop signals ignored: a caller's timeout or Ctrl-C must not stop a reset halfway.
        ( trap '' HUP INT TERM; exec env -u TT_VISIBLE_DEVICES setsid -w bash -c "$cmd" ) >&2
        rc=$?
        n1=$(ls /dev/tenstorrent 2>/dev/null | wc -l)
        if [[ $rc -eq 0 && $n1 -ge $n0 ]]; then
            rm -f ${TT_DEVICE_LOCK_DIR}/tt-device.dirty.* "$TT_DEVICE_RESET_FAILED"
            echo "tt-device-lock: machine reset done in $((SECONDS - t0)) s, after waiting ${drain} s for the running jobs ($n1 devices); quarantine cleared" >&2
            _tt_device_reset_event true "$drain" "$((SECONDS - t0))" "$n1" "$reason"
            rc=0
        else
            _tt_device_reset_failed "exit $rc, devices $n0 -> $n1" "$reason"
            _tt_device_reset_event false "$drain" "$((SECONDS - t0))" "$n1" "$reason"
            rc=1
        fi
    else
        echo "tt-device-lock: machine reset: nothing quarantined any more after the ${drain} s wait; no reset" >&2
    fi
    flock -u "$fd"
    exec {fd}<&-
    _tt_device_reset_marker release
    return $rc
}

# eval_test_runner.sh, at the start of a golden run (before any lease): reset when a region is quarantined.
tt_device_machine_reset_if_quarantined() {
    [[ -n "${TT_DEVICE_MACHINE_RESET_CMD:-}" ]] || return 0
    local flags
    flags="$(_tt_device_leftover_flags | sed "s|${TT_DEVICE_LOCK_DIR}/tt-device.dirty.||" | paste -sd' ')"
    [[ -n "$flags" ]] || return 0
    tt_device_machine_reset "chips ${flags} quarantined at the start of a golden run"
}

# A run's exit handler, once the run is over: a run that left its reset=none region dirty (a hang, stuck Ethernet
# cores, a failed health check) lost the region. With a machine_reset command, give the chip and host locks back and
# reset the machine now: the caller returns once it is done. No-op otherwise, and for a run stopped by a signal
# (TT_DEVICE_SIGNALLED set: the next lease resets instead). $1: what happened, for the log.
tt_device_recover_lost_region() {
    [[ "${TT_DEVICE_RESET_SCOPE:-}" == none && -n "${TT_DEVICE_MACHINE_RESET_CMD:-}" && -z "${TT_DEVICE_SIGNALLED:-}" ]] \
        || return 0
    [[ -n "${TT_DEVICE_DIRTY_FLAG:-}" && -e "$TT_DEVICE_DIRTY_FLAG" ]] || return 0
    _tt_device_release_chips "${TT_DEVICE_CHIPS[@]}"
    { flock -u 9; exec 9>&-; } 2>/dev/null
    tt_device_machine_reset "region ${TT_DEVICE_REGION_NAME:-?} (chips $(IFS=,; echo "${TT_DEVICE_CHIPS[*]}")) lost: ${1:-its run left it dirty}"
}

# --- A hang ends the session ---

# tt_device_end_on_hang <pid> <triage log> [stable seconds] [poll seconds]
# Run in the background next to a test session (pid). A dispatch timeout writes the triage log from inside the
# session (TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE), then the session goes on: with --run-all every later test
# fails slowly opening the dead device (2026-12-11: a golden shard held a hung Galaxy row for over 4 hours, and the
# hang was recorded, and the machine reset requested, only when it ended). Once the log is non-empty and has not
# grown for <stable> seconds (the triage is done), kill the session; the caller then classifies the run as a hang.
tt_device_end_on_hang() {
    local pid=$1 log=$2 stable=${3:-60} poll=${4:-15} prev=-1 since=$SECONDS size
    while kill -0 "$pid" 2>/dev/null; do
        sleep "$poll"
        size=$(stat -c %s "$log" 2>/dev/null || echo 0)
        if (( size != prev )); then
            prev=$size since=$SECONDS
        elif (( size > 0 && SECONDS - since >= stable )); then
            echo "SAFE_PYTEST: dispatch timeout (triage written): ending the session, the device needs a reset" >&2
            pkill -KILL -P "$pid" 2>/dev/null || true
            kill -KILL "$pid" 2>/dev/null || true
            return 0
        fi
    done
    return 1
}

# --- A pending reset preempts long sessions ---

# tt_device_preempt_on_reset <pid> <preempt file> [after seconds] [poll seconds]
# Run in the background next to a session (pid). A machine (or host) reset waits for every running region job. So
# that it never waits more than about <after> seconds (TT_DEVICE_PREEMPT_S, default 300; 0 = never) for any of them,
# a session that has run that long while a reset is pending is stopped, and the preempt file records it: the caller
# reports PREEMPTED (run it again), not a hang, and the reset clears the session's region with the rest. A session is
# never stopped while no reset is pending, however long it runs.
tt_device_preempt_on_reset() {
    local pid=$1 mark=$2 after=${3:-${TT_DEVICE_PREEMPT_S:-300}} poll=${4:-10} t0=$SECONDS
    (( after > 0 )) || return 1
    while kill -0 "$pid" 2>/dev/null; do
        sleep "$poll"
        if (( SECONDS - t0 >= after )) && _tt_device_reset_pending; then
            echo "SAFE_PYTEST: preempted after $((SECONDS - t0)) s: a reset (pid $(cat "$TT_DEVICE_RESET_PENDING" 2>/dev/null)) is waiting for the running jobs" >&2
            echo "$(date +%s) $(cat "$TT_DEVICE_RESET_PENDING" 2>/dev/null)" > "$mark"
            pkill -KILL -P "$pid" 2>/dev/null || true
            kill -KILL "$pid" 2>/dev/null || true
            return 0
        fi
    done
    return 1
}

# --- Repeat-hang guard (see the header) ---

# Any reset=none region in the pool, or a leased one.
_tt_device_hang_guarded() {
    local line
    for line in "${TT_DEVICE_REGION_POOL[@]}"; do
        [[ "$(cut -f3 <<< "$line")" == none ]] && return 0
    done
    [[ "${TT_DEVICE_RESET_SCOPE:-}" == none ]]
}

# A short key for "the same run": the checkout and the words that select what it runs.
tt_device_hang_key() {
    printf '%s\0' "$@" | sha1sum | cut -c1-16
}

tt_device_record_hang() {
    _tt_device_hang_guarded || return 0
    _tt_device_touch_shared "$TT_DEVICE_HANG_LOG"
    printf '%s\t%s\t%s\t%s\n' "$(date +%s)" "$1" "${TT_DEVICE_REGION_NAME:-?}" "${2//$'\t'/ }" \
        >> "$TT_DEVICE_HANG_LOG" 2>/dev/null || true
}

tt_device_hang_guard() {
    _tt_device_hang_guarded || return 0
    local key="$1" label="$2" limit="${TT_DEVICE_HANG_LIMIT:-2}" window="${TT_DEVICE_HANG_WINDOW_S:-1800}"
    local now hangs h seen="" again
    now=$(date +%s)
    mapfile -t hangs < <(awk -F'\t' -v k="$key" -v t="$((now - window))" '$2 == k && $1 >= t {print $1 "\t" $3}' \
        "$TT_DEVICE_HANG_LOG" 2>/dev/null | sort -n)
    ((${#hangs[@]} >= limit)) || return 0
    for h in "${hangs[@]}"; do seen+="${seen:+, }$(date -d "@${h%%$'\t'*}" +%H:%M) on ${h#*$'\t'}"; done
    again=$(( ${hangs[${#hangs[@]} - limit]%%$'\t'*} + window ))
    echo "tt-device-lock: REFUSED: ${label} hung ${#hangs[@]} times in the last $((window / 60)) min (${seen}). On this machine every hang takes a device region out of service and resets the whole machine, stalling every other run. Find the cause in those runs' triage reports and fix it before running this again; it is accepted again at $(date -d "@${again}" +%H:%M)." >&2
    return 1
}

# reset=none: this machine is never reset by an agent (tt_device_reset refuses; a clean run is released as it is).
tt_device_no_reset() {
    [[ "${TT_DEVICE_RESET_SCOPE:-boards}" == none ]]
}

tt_device_reset() {
    if tt_device_no_reset; then
        if [[ -n "${TT_DEVICE_MACHINE_RESET_CMD:-}" ]]; then
            echo "tt-device-lock: region ${TT_DEVICE_REGION_NAME:-?} (chips ${TT_DEVICE_CHIPS[*]}): no region reset on this machine (reset=none); it stays quarantined (${TT_DEVICE_DIRTY_FLAG}) and the whole machine resets when this run ends (machine_reset), once the other regions' running jobs finish" >&2
        else
            echo "tt-device-lock: region ${TT_DEVICE_REGION_NAME:-?} (chips ${TT_DEVICE_CHIPS[*]}): no agent reset on this machine (reset=none); it stays quarantined (${TT_DEVICE_DIRTY_FLAG}) until it is recovered (recover-hosts)" >&2
        fi
        return 1
    fi
    if [[ "${TT_DEVICE_RESET_SCOPE:-boards}" == host && "$TT_DEVICE_LOCK_MODE" == "-s" ]]; then
        # These boards only reset as a whole host: wait for every other split run to finish (they hold fd 9's
        # lock shared), reset everything, then share the host again.
        echo "tt-device-lock: region ${TT_DEVICE_REGION_NAME:-?} needs a whole-host reset; waiting for the other regions" >&2
        # Another whole-host reset pending: let it run (it needs this run's shared lock gone), then take the marker.
        while ! _tt_device_reset_marker claim; do flock -u 9; sleep 2; flock -s 9; done
        flock -x 9 || { _tt_device_reset_marker release; return 1; }
        env -u TT_VISIBLE_DEVICES tt-smi -r
        local rc=$?
        rm -f ${TT_DEVICE_LOCK_DIR}/tt-device.dirty.* 2>/dev/null  # every board was reset: other regions' flags are stale
        _tt_device_reset_marker release
        flock -s 9
        return $rc
    fi
    env -u TT_VISIBLE_DEVICES tt-smi -r "${TT_SMI_RESET_TARGETS[@]}"
}
