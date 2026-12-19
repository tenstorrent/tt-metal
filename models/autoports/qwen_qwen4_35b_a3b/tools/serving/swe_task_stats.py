"""Per-task serving share for DeepSWE runs (deepswe_run.py output): calls, output tokens, max context, the share of the
task's agent wall time spent waiting on the server (sum of request seconds / agent seconds), and the last calls'
tool commands, to judge whether a task cut by its time limit was still making progress.
  python swe_task_stats.py <run dir> [--exit TimeExceeded] [--tasks a,b] [--last 6]"""
import argparse
import ast
import glob
import json
import os


def parse(v):
    if isinstance(v, (dict, list)) or v is None:
        return v
    try:
        return json.loads(v)
    except Exception:  # noqa: BLE001
        try:
            return ast.literal_eval(v)
        except Exception:  # noqa: BLE001
            return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--exit", default="TimeExceeded", help="exit status to select ('' = all)")
    ap.add_argument("--tasks", default=None)
    ap.add_argument("--last", type=int, default=6)
    a = ap.parse_args()
    res = {}
    for f in glob.glob(os.path.join(a.run, "*", "result.json")):
        r = json.load(open(f))
        res[r["task_id"]] = r
    sel = a.tasks.split(",") if a.tasks else [t for t, r in res.items() if not a.exit or r.get("exit_status") == a.exit]
    calls = {}
    for line in open(os.path.join(a.run, "replies.jsonl")):
        r = json.loads(line)
        if r.get("task") in sel:
            calls.setdefault(r["task"], []).append(r)
    for t in sorted(sel):
        r, cs = res.get(t, {}), calls.get(t, [])
        # a task rerun after a cut attempt: keep the calls of the attempt that produced result.json (started time)
        st = r.get("started")
        if st:
            cs = [c for c in cs if c.get("ts", "") >= st]
        sec = sum(float(c.get("seconds") or 0) for c in cs)
        us = [parse(c.get("usage")) or {} for c in cs]
        out = sum(int(u.get("completion_tokens") or 0) for u in us)
        mx = max((int(u.get("total_tokens") or 0) for u in us), default=0)
        ag = float(r.get("agent_seconds") or 0)
        print(
            f"[swe] {t}: status {r.get('status')} exit {r.get('exit_status')} calls {len(cs)} (result {r.get('n_calls')}) "
            f"output tokens {out} max context {mx} server s {sec:.0f} / agent s {ag:.0f} = {100 * sec / max(ag, 1):.0f}%"
        )
        traj = os.path.join(a.run, t, "traj.json")
        msgs = []
        if os.path.exists(traj):
            try:
                tj = json.load(open(traj))
                msgs = tj.get("messages", tj) if isinstance(tj, dict) else tj
            except Exception as e:  # noqa: BLE001
                print(f"[swe]   traj unreadable: {e}")
        acts = []
        for m in msgs if isinstance(msgs, list) else []:
            if m.get("role") == "assistant":
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function", {})
                    acts.append(f"{fn.get('name')}: {str(fn.get('arguments'))[:220]}")
                if not m.get("tool_calls") and m.get("content"):
                    acts.append("text: " + str(m.get("content"))[:220])
        for x in acts[-a.last :] if a.last > 0 else []:
            print("[swe]   last> " + x.replace("\n", " "))


if __name__ == "__main__":
    main()
