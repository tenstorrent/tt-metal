# chainlib.sh: reboot-resumable job steps for chain drivers (bash; source it from the driver).
#
# A chain driver submits device jobs (tt-device-mcp broker or Slurm) and waits on them. A host
# reboot kills the driver but not the job, so a plain rerun would submit a duplicate. chain_job
# records each submission in a state file before it waits; rerun the same driver with the same
# CHAIN_STATE and every step already submitted is adopted (still queued or running: wait on it;
# ended: take its recorded result) instead of submitted again.
#
# Launch drivers with `ttp detach --remote <host>` where the whole chain can run on that host (it
# survives a reboot here). A driver that needs this host's tools (ttp lock, blx01-submit.sh,
# fasth3-box-health) runs under local `ttp detach`; after a reboot, relaunch it unchanged.
#
# Driver settings (set before calling chain_job):
#   CHAIN_STATE    state file; must outlive the run folder (the driver's own task folder, not $TTP_RUN_DIR)
#   CHAIN_BACKEND  broker (default) or slurm
#   CHAIN_SSH      command prefix that reaches the job's host, e.g. "ssh -o BatchMode=yes g15blx01"; empty: local
#   CHAIN_LOG      log file (default: stderr only)
#   CHAIN_POLL     seconds between status polls (30)
#   CHAIN_LOST_MAX status polls in a row that may fail to reach the host before giving up (240)
#   CHAIN_SUBMIT_TRIES, CHAIN_SUBMIT_WAIT  refused submissions retried this often, this far apart (40, 300 s)
#   CHAIN_FIND     optional command printing the id of a job a killed driver may have submitted
#                  without recording it (see 'pending' below); gets the step key as $1
#
# chain_job <key> <submit command...>
#   key names one submission: give each retry its own key (d1.1, d1.2) so a rerun replays the same
#   decisions. The submit command prints the id as 'job=<id>', 'Submitted batch job <id>' or 'Job <id>'.
#   Sets CHAIN_JOB_ID, CHAIN_JOB_STATUS, CHAIN_JOB_EXIT. Returns 0 when the job ended with exit 0,
#   1 when it ended otherwise (or the broker no longer knows it), 11 when every submission was
#   refused, 14 when an earlier driver died inside the submit call and the job cannot be found
#   (resolve by hand: never guessed, since guessing wrong submits a duplicate), 255 when the host
#   stayed unreachable.
#
# State file: one tab-separated line per event, the last line of a key wins:
#   <key> pending            submit call started (a driver killed here leaves the outcome unknown)
#   <key> refused            submit call returned no job
#   <key> job <id>           submitted, not yet seen ending
#   <key> end <id> <status> <exit>

_chain_log() {
  local m="[chain] $(date -u '+%F %T') $*"
  if [ -n "${CHAIN_LOG:-}" ]; then echo "$m" | tee -a "$CHAIN_LOG" >&2; else echo "$m" >&2; fi
}

# The append is synced so a reboot right after it cannot lose the job id.
_chain_put() {
  printf '%s\n' "$*" | tr ' ' '\t' >> "$CHAIN_STATE"
  sync -- "$CHAIN_STATE" 2>/dev/null || sync
}

_chain_last() { awk -F'\t' -v k="$1" '$1 == k { l = $0 } END { print l }' "$CHAIN_STATE" 2>/dev/null; }

_chain_parse_id() {
  local id
  id=$(printf '%s\n' "$CHAIN_OUT_TEXT" | sed -n 's/^job=\([0-9][0-9]*\).*/\1/p' | head -1)
  [ -n "$id" ] || id=$(printf '%s\n' "$CHAIN_OUT_TEXT" | sed -n 's/.*Submitted batch job \([0-9][0-9]*\).*/\1/p' | head -1)
  [ -n "$id" ] || id=$(printf '%s\n' "$CHAIN_OUT_TEXT" | grep -oE 'Job [0-9]+' | head -1 | tr -dc 0-9)
  echo "$id"
}

# Prints "active", "ended <status> <exit>" or "unknown" (the scheduler has no record); returns 255
# when the host cannot be reached.
_chain_status() {
  local id=$1 out st ex
  if [ "${CHAIN_BACKEND:-broker}" = slurm ]; then
    # sacct, not squeue: squeue forgets a finished job, so its error cannot be told from a lost host.
    out=$(${CHAIN_SSH:-} sacct -n -X -P -j "$id" -o State,ExitCode 2>/dev/null) || return 255
    out=$(echo "$out" | head -1)
    [ -n "$out" ] || { echo unknown; return 0; }
    st=${out%%|*}; st=${st%% *}; ex=${out#*|}; ex=${ex%%:*}
    case $st in PENDING|RUNNING|CONFIGURING|COMPLETING|REQUEUED|REQUEUE_HOLD|RESIZING|SUSPENDED) echo active ;;
      *) echo "ended $st $ex" ;; esac
    return 0
  fi
  out=$(${CHAIN_SSH:-} tt-device-mcp status -j "$id" 2>&1)
  local rc=$?
  if echo "$out" | grep -qi 'job not found'; then echo unknown; return 0; fi
  st=$(echo "$out" | sed -n 's/^Status: *//p' | head -1 | awk '{print $1}')
  [ "$rc" = 0 ] && [ -n "$st" ] || return 255
  ex=$(echo "$out" | sed -n 's/^Exit: *//p' | head -1 | awk '{print $1}')
  case $st in running|queued|pending|Running|Queued|Pending|RUNNING|QUEUED|PENDING) echo active ;;
    *) echo "ended $st ${ex:--}" ;; esac
}

_chain_result() {
  CHAIN_JOB_STATUS=$1; CHAIN_JOB_EXIT=$2
  _chain_log "$CHAIN_KEY: job $CHAIN_JOB_ID ended: status $1 exit $2"
  [ "$2" = 0 ]
}

_chain_wait() {
  local id=$1 s lost=0
  while :; do
    if s=$(_chain_status "$id"); then
      lost=0
      case $s in
        active) ;;
        unknown) _chain_put "$CHAIN_KEY end $id unknown -"; _chain_result unknown -; return ;;
        ended*) set -- $s; _chain_put "$CHAIN_KEY end $id $2 $3"; _chain_result "$2" "$3"; return ;;
      esac
    else
      lost=$((lost + 1))
      if [ $lost -ge "${CHAIN_LOST_MAX:-240}" ]; then
        _chain_log "$CHAIN_KEY: job $id: host unreachable for $lost polls; the job id stays recorded"
        return 255
      fi
    fi
    sleep "${CHAIN_POLL:-30}"
  done
}

chain_job() {
  CHAIN_KEY=${1:?chain_job <key> <submit command...>}; shift
  : "${CHAIN_STATE:?set CHAIN_STATE to a file that outlives the run}"
  CHAIN_JOB_ID=; CHAIN_JOB_STATUS=; CHAIN_JOB_EXIT=
  local last t
  last=$(_chain_last "$CHAIN_KEY" || true)
  case $(echo "$last" | cut -f2) in
    end)
      CHAIN_JOB_ID=$(echo "$last" | cut -f3)
      _chain_log "$CHAIN_KEY: job $CHAIN_JOB_ID already ended (recorded); not submitting again"
      _chain_result "$(echo "$last" | cut -f4)" "$(echo "$last" | cut -f5)"; return ;;
    job)
      CHAIN_JOB_ID=$(echo "$last" | cut -f3)
      _chain_log "$CHAIN_KEY: adopting job $CHAIN_JOB_ID submitted by an earlier driver"
      _chain_wait "$CHAIN_JOB_ID"; return ;;
    pending)
      CHAIN_JOB_ID=$([ -n "${CHAIN_FIND:-}" ] && $CHAIN_FIND "$CHAIN_KEY" 2>/dev/null | grep -oE '[0-9]+' | head -1 || true)
      if [ -z "$CHAIN_JOB_ID" ]; then
        _chain_log "$CHAIN_KEY: an earlier driver died inside its submit call and the job was not found; not submitting (resolve by hand: append '$CHAIN_KEY<TAB>job<TAB><id>' or '$CHAIN_KEY<TAB>refused' to $CHAIN_STATE)"
        return 14
      fi
      _chain_put "$CHAIN_KEY job $CHAIN_JOB_ID"
      _chain_log "$CHAIN_KEY: found job $CHAIN_JOB_ID an earlier driver submitted; adopting it"
      _chain_wait "$CHAIN_JOB_ID"; return ;;
  esac
  for t in $(seq "${CHAIN_SUBMIT_TRIES:-40}"); do
    _chain_put "$CHAIN_KEY pending"
    if CHAIN_OUT_TEXT=$("$@" 2>&1); then
      CHAIN_JOB_ID=$(_chain_parse_id)
    else
      CHAIN_JOB_ID=
    fi
    if [ -n "$CHAIN_JOB_ID" ]; then
      _chain_put "$CHAIN_KEY job $CHAIN_JOB_ID"
      _chain_log "$CHAIN_KEY: submitted job $CHAIN_JOB_ID"
      _chain_wait "$CHAIN_JOB_ID"; return
    fi
    _chain_put "$CHAIN_KEY refused"
    _chain_log "$CHAIN_KEY: submit refused (try $t): $(printf '%s\n' "$CHAIN_OUT_TEXT" | tail -2 | tr '\n' ' ')"
    [ "$t" -lt "${CHAIN_SUBMIT_TRIES:-40}" ] && sleep "${CHAIN_SUBMIT_WAIT:-300}"
  done
  return 11
}
