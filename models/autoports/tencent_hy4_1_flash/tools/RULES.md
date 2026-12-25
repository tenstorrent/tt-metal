# Working rules (all agents of this run)
- Checkout: /home/ttuser/bringup-hy41-opus56/tt-metal (branch bringup). Model folder M = models/autoports/tencent_hy4_1_flash.
  HF snapshot: $HF_HOME/hub/models--tencent--Hy4.1-flash/snapshots/e08355106a4203e212bc512c809912a28d2509ff (HF_HOME=/home/ttuser/bringup-hy41-opus56/hf).
  HF modeling code (reference): /home/ttuser/bringup-hy41-opus56/ref/transformers-pr (PR 50903, not installed in python_env; never replace python_env's transformers/vllm/torch).
  Large outputs (goldens, caches, logs): /home/ttuser/bringup-hy41-opus56/work/... , never in git.
- Devices: ONLY through M/tools/djob.sh (a queue with a lock, timeout, watchdog and reset). Importing ttnn opens the boards: that goes through djob.sh too.
  Never run tt-smi -r yourself. Keep device jobs short (< 3 min where possible), others wait in the same queue.
- Host: 16 threads, ~200 GB RAM shared by everyone. Cap torch threads (torch.set_num_threads) at what your brief says; watch free RAM; never push the host out of memory. Run long jobs with nice -n 10, in the background, logging to work/logs.
- Git: local commits only, no push. Commit only your own paths: `git add <paths> && git commit --no-verify -m msg -- <paths>`; if index.lock exists, wait and retry.
  End commit messages with: Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>
- Never read or print token or auth files. Do not read other bring-ups' folders (/data/*/..., ~/bringup-* other than this one, other users' work). Do not touch processes, containers, files you did not create.
- No posts, PRs or uploads anywhere. Never put the user's name, email or project details in requests to outside services.
- Scripts that check or measure something should finish in about a minute unless a longer run is needed for a reliable answer; split independent slow parts and run them at the same time where that cannot overload the host.
- Never loosen or delete a check to pass. Report failures with their output.
