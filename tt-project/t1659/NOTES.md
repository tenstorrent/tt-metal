# Task 1659: CPU reference of HyperFlow 8 steps on the references transformer (twin of device arm hfr-fl)

Continues task 1542 (the LightX2V twin, arm lxr-fl). Obligation o569, due 2026-12-10 15:00 EST.

## The rule, written before the clip is opened

The CPU clip of the authors' code passes as "the same as ours" when its brightness offset against the
start picture is within 2 levels of the device arm hfr-fl's at frames 0, 8 and 24 (measure: `read1659.py`,
mean of Y - (0.859 P + 16) less a 16 px border, over 0.859). The device arm (task 1524) reads -3.1, -4.3,
-5.0, -5.7 and stays flat at -5.8. Within 2 levels at all three frames: those 3 to 6 levels are the
authors' too. Outside at any of the three: ours differs from the authors' code, and `cmp1659.py` (latents
per forward) says from which forward on.

## Decisions (2026-12-09)

- The urgent block of the spec (leave yyz2-d26u02) was already carried out by task 1542 and task 1548:
  chain stopped 18:19 EST 12-08, folder removed, ledger entry 8278 closed. Nothing of ours runs there.
- "Only if the per-forward compare leaves it open": that device compare of arm lxr-fl was proposed by task
  1542 but never queued, so the question is open and this render starts now. It costs no model time while
  it runs (about 18 h: 8 forwards x 125 min plus load and decode).
- HyperFlow is loaded the authors' way, not as a plain adapter: their repo at commit 1dd2f342aba5
  (`/home/smarton/fasth3/data/t1124/src-gh-hyperflow/repo`, clean tree), `hyperflow_blocks("ref2va")` and
  `load_hyperflow_lora(pipe, weights)`: unmerged adapter on transformer_ref, two-time embedder with gate
  0.25, the file's 9-point grid shifted by the pipeline's schedulers (12 video, 3 sound), no
  `num_inference_steps`. Task 1420's records prove this path on fl2va and give the same sigma grids as
  `/home/smarton/fasth3/data/t1524/hfr-fl/arm.json`. The adapter file's header lists transformer_ref and
  ref2va as compatible. Adapter sha256 9297f4505bfdef59c3014d11274411809c19b0abfe26161cab2b425a696df447.
- `ref1659.py` stops before forward 1 if the sigma grids differ from arm.json's by more than 2e-5, and
  saves each forward's endpoint timesteps in `forwardNN.pt`.

## Files

- `ref1659.py`, `anchor1659.py`: the render (from task 1542's, HyperFlow part as task 1420's).
- `bean/`: stage, job, chain, status, look, guard scripts for a Beanfield CPU host.
- `read1659.py`, `cmp1659.py`: the read against `/home/smarton/fasth3/data/t1524/hfr-fl/`.

## State

See the bottom section; it is rewritten at each step.

## Now

- Done (11:10 EST 12-09): `ref1659.py`, the six `bean/` scripts and `cmp1659.py` are adapted to HyperFlow
  (arm hfr-fl, 8 forwards, output `ref-hfr-fl-s44`, the authors' repo staged as `src-hyperflow/repo`, the
  adapter fetched from VideoRebirthAI/hyperflow when the lane has no copy). All pass `bash -n`,
  `ttp killscan` and `py_compile`. `hyperflow_blocks("ref2va")` builds in venv-ref on blx04 (no weights).
- Host: yyz2-c21u08 (a FastH3 lane; Quad's row free, look at about 11:05 EST: raid=1 mem=497 disk=320 otherref=0
  soak=0 chip=0 load=11; `ttp occupancy` free). Box folder `/mnt/raid/smarton/fasth3-c21u08/cpu1659`, CPUs
  40-63, 24 threads, nice 19. yyz2-c31u02 holds three other renders; yyz2-d26u08 holds one.
- Launched 11:12 EST 12-09: stage built (`/home/smarton/fasth3/data/t1659/stage/fasth3-t1659`, 41 files in
  the manifest), then `ttp detach bean1659 --resumable --idle-ok "waits on the CPU host and the render" --
  env LOOK_GAP_S=60 bash tt-project/t1659/bean/go1659.sh` from run 6325 (pid 2424067; rc file
  `tt-project/state/runs/6325/bean1659.rc`). Chain log `/home/smarton/fasth3/data/t1659/go1659.log`,
  markers `/home/smarton/fasth3/data/t1659/started/` (host, told, ledger, staged, launched, noted, fetched,
  FAILED, DEADLINE). The chain tells Quad, records the ledger entry (undo: remove the box folder), stages,
  launches, notes each forward and fetches to `/home/smarton/fasth3/data/t1659/ref-hfr-fl-s44`.
  Wake check: `ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/6325/bean1659.rc`.
  Expected end about 06:00-08:00 EST 12-10 (weights fetch about 140 G, 8 forwards x 125 min, decode 1 h).
- After the fetch: `read1659.py <clip> --out ...` for the offsets at frames 0, 8, 24 against the rule above,
  `cmp1659.py /home/smarton/fasth3/data/t1659/ref-hfr-fl-s44 /home/smarton/fasth3/data/t1524/hfr-fl
  /home/smarton/fasth3/data/t1542/layout/layout-tree-<N>.pt` (N = the text rows the box's layout.pt
  shows), then the ledger's undo on the box folder and its close, o569 progress, the hand-off.
- 11:14 EST 12-09: the chain took yyz2-c21u08 after two free looks, queued the note to Quad
  (52c4d963be21f8aa), recorded ledger entry 8728 (undo: remove `/mnt/raid/smarton/fasth3-c21u08/cpu1659`),
  staged and launched. 11:16 EST: the job on the box is fetching the 60 weight files (tokenless).
  Run 6325 handed off `waiting` on the chain's rc file, standard tier for the read.
- At the wake: if `started/fetched` exists, do the "After the fetch" step above; if `started/FAILED` or
  `DEADLINE` exists, read the last lines of `go1659.log` and of the job log in `go1659.status` first.
