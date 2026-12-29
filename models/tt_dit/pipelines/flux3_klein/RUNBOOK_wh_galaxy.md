# Runbook: FLUX.3 Image klein endpoint on a Wormhole Galaxy

> Copy of `tt-media-server/RUNBOOK_flux3_klein_wh_galaxy.md` in tt-inference-server branch
> `tvardhineni/flux3-klein-wh-galaxy`. Paths below are relative to that repo; the scripts live there.

Stands up the public FLUX.3 klein endpoint (1K / 2K / 4K, square, zero or one reference image, 4K step caching on)
on one Wormhole Galaxy (32 chips, 4x8 mesh), the way it runs on UF-EV-A11-GWH01 at
`https://tt-flux3-klein-wh.ngrok.app`. Everything needed is in two branches:

| Repo | Branch | Commit |
|---|---|---|
| `github.com/tenstorrent-metal/tt-metal` | `tvardhineni/flux3-klein-wh-endpoint` | code at `5f74cf91` (the tip only adds a copy of these docs) |
| `github.com/tenstorrent/tt-inference-server` | `tvardhineni/flux3-klein-wh-galaxy` | this commit |

The deploy kit (values, ngrok ingress, scripts) is in `tt-media-server/deploy/flux3-klein-wh-galaxy/`. What every
flag and fix is for: `tt-media-server/NOTES_flux3_klein_wh_galaxy.md`. A copy of this runbook and the notes is in the
tt-metal branch under `models/tt_dit/pipelines/flux3_klein/`; the tt-inference-server copy is the one to keep current.

Known limitation on UF-EV-A11-GWH01: chip 7 freezes rarely (NOTES, "Hangs"); a freeze needs `./restore.sh`.

---

## 0. What the host needs

| | Version on GWH01 | Notes |
|---|---|---|
| Hardware | Wormhole Galaxy (TG), 32 chips | the model uses the whole 4x8 mesh |
| OS | Ubuntu 22.04, kernel 6.8 | |
| Tenstorrent driver (tt-kmd) | 2.5.0 (`/sys/module/tenstorrent/version`) | |
| tt-smi | 5.2.0 | used for the chip reset (`tt-smi -glx_reset_auto`) on every restart |
| Hugepages | 32 x 1 GiB free | one per chip; the chart requests them |
| Kubernetes | RKE2 v1.35, containerd | any k8s works; the scripts assume RKE2's `ctr` for the image import |
| Helm | v4.2 | |
| Docker | 29.x | to build the image |
| ngrok operator | helm chart `ngrok/ngrok-operator` 0.24 | for the public URL; any ingress works |
| Disk | ~150 GB free under `/opt/cache` | weights 20 GB, converted weights 18 GB, kernel cache, image ~40 GB |
| RAM / CPU | 128 GiB and 16 cores requested by the Pod | |

Check the chips before anything else:

```bash
tt-smi -ls                       # 32 Wormhole chips listed
sudo tt-smi -glx_reset_auto      # resets all 32; must finish with "Re-initialized 32 boards"
grep HugePages_ /proc/meminfo    # HugePages_Total: 32, HugePages_Free: 32 (Hugepagesize 1048576 kB)
```

If hugepages are missing: `default_hugepagesz=1G hugepagesz=1G hugepages=32` on the kernel command line
(`/etc/default/grub`, `update-grub`, reboot), or Tenstorrent's `tt-installer`, which sets this up.

---

## 1. Get the code

```bash
mkdir -p ~/flux3-klein-deploy && cd ~/flux3-klein-deploy
git clone -b tvardhineni/flux3-klein-wh-galaxy https://github.com/tenstorrent/tt-inference-server.git
cd tt-inference-server/tt-media-server/deploy/flux3-klein-wh-galaxy   # the kit; every step below runs from here
```

tt-metal is not cloned by hand: the image build fetches commit `$METAL` (default `5f74cf91`, set in `env.sh`) from
`github.com/tenstorrent-metal/tt-metal`. That commit must be pushed there first.

All scripts read `env.sh`. Defaults you may want to override (export before running):

| Variable | Default | |
|---|---|---|
| `STATE` | `~/flux3-klein-deploy` | logs, `STATUS.txt` (one line per step), test images |
| `METAL` | `5f74cf91...` | tt-metal commit to build |
| `URL` | `https://tt-flux3-klein-wh.ngrok.app` | public URL the checks call |
| `AUTH` | `~/.flux3-klein-auth.yaml` | the API key file |
| `CACHE` | `/opt/cache/flux-3-image-klein-galaxy-tt_transformers` | the chart's hostPath for this model |

Every script appends a status line to `$STATE/STATUS.txt`; `tail -f ~/flux3-klein-deploy/STATUS.txt` follows along.
Run the long ones in `tmux` so they survive a disconnect.

---

## 2. Weights (once per host, ~20 GB)

The Hugging Face repo `black-forest-labs/flux-3-image-klein` is gated: the account must have accepted its license.

```bash
install -m 600 /dev/null ~/.hf-flux3-token && nano ~/.hf-flux3-token   # paste a read token
./weights.sh                                                          # deletes the token file when done
```

Already have the weights on another host? Copy `/opt/cache/flux-3-image-klein-galaxy-tt_transformers/huggingface`
instead (owner uid/gid 1000). Copying `tt_dit_cache` too (converted weights, 18 GB) saves ~30 min on the first start.

---

## 3. Build and import the image (~1-1.5 h)

```bash
./build.sh      # -> localhost/tt-media-inference-server:flux3-klein-wh-5f74cf9, then checks the fixes are in it
./import.sh     # docker -> RKE2 containerd
```

`build.sh` uses an empty docker config on purpose: a stale `ghcr.io` login makes the public base image pull fail.
If you change `METAL`, the tag follows it (`flux3-klein-wh-<first 7>`); set the same tag in `values.yaml`.

To use a registry instead of the local import: `docker tag`/`docker push` the image, then set `image.repository`
and `image.tag` in `values.yaml` to it.

---

## 4. API key and public URL (once per host)

```bash
cp auth.example.yaml ~/.flux3-klein-auth.yaml && chmod 600 ~/.flux3-klein-auth.yaml
nano ~/.flux3-klein-auth.yaml     # the key customers send as "Authorization: Bearer <key>"
```

Never put the key in `values.yaml`, on the command line (`--set`) or in chat.

Public URL through ngrok: install the operator once with the ngrok account's credentials (from the ngrok dashboard;
keep them out of shell history):

```bash
helm repo add ngrok https://charts.ngrok.com && helm repo update
helm install ngrok-operator ngrok/ngrok-operator -n ngrok-operator --create-namespace \
  -f ~/.ngrok-operator-credentials.yaml   # credentials: {apiKey: ..., authtoken: ...}, chmod 600
```

The `ngrok.app` domain must be reserved in that ngrok account. Moving the endpoint to a new host: stop the ingress on
the old host first (`kubectl delete -n flux3-klein -f ingress-ngrok.yaml`) or the two hosts share the domain's traffic.
Then on the new host, after step 5:

```bash
kubectl apply -n flux3-klein -f ingress-ngrok.yaml     # edit the host in it for a different domain
```

---

## 5. Start the endpoint (~16-18 min; first ever start up to ~2 h)

```bash
./restore.sh    # scale 0, chip reset, helm upgrade --install (values.yaml + auth), scale 1, wait for ready
```

Startup warms every size, the reference sizes, long prompts and 4K step caching, so the first customer request is
not slow. The first start on a host also converts the weights into `tt_dit_cache` and compiles every kernel into
`kernel_cache` under the cache hostPath; later starts reuse both.

`RESTORE ready` in `STATUS.txt` means the Pod is 1/1. If it says `startup failed`, the server log is in
`$STATE/restore-fail-server.log`.

---

## 6. Check it (~45 min)

```bash
./make-refs.sh            # once: synthetic 1 MP / 1600x1600 / 2 MP / 4 MP test references into $STATE/refs
./verify.sh               # 18 public requests: 1K/2K/4K x no ref / data-URI ref / URL ref, twice
./soak.sh 4K 21           # large references at 4K (the case that ran out of memory, then froze)
./soak.sh 2K 30           # large references at 2K (the case that hung)
```

Expected on GWH01 (with 4K step caching): 1K 2 s, 2K 5 s, 4K 27 s with no reference; 2K ~10 s and 4K ~42 s with a
large reference. The first request with a new reference shape after a fresh host takes ~60 s more (encoder compile;
cached on disk after that).

For a clean hand-off, run `./restore.sh` once more after the checks so the customer starts on a fresh server.

---

## 7. The customer's call

```bash
curl -sS -X POST "https://tt-flux3-klein-wh.ngrok.app/v1/generations/black-forest-labs/flux-3-image-klein?wait=true" \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"prompt": "a red fox in fresh snow at sunrise", "size": "2K", "seed": 1}' -o out.jpg
```

- `size`: `"1K"`, `"2K"` or `"4K"` (square). Width/height fields are not accepted (422).
- Reference: `"images": ["https://..."]` or `["data:image/jpeg;base64,..."]`, one image, referred to in the prompt as
  `<ref_image_0>`.
- `?wait=true` returns the JPEG directly (200, with `X-Job-Id` and `X-Seed` headers). Still running after 300 s:
  202 with the job to poll. Failed: 500 with the job's error.
- One request at a time on the device; others queue.

---

## 8. Operating it

| Situation | Do |
|---|---|
| Any restart, config change, new image | `./restore.sh` (never just delete the Pod: without the chip reset the Galaxy hangs) |
| Requests time out, Pod still "Running" | a device hang: `./restore.sh` |
| Change a flag | edit `values.yaml`, `./restore.sh` |
| New code | push, set `METAL` / pull the server branch, `./build.sh`, `./import.sh`, set the tag in `values.yaml`, `./restore.sh` |
| Server log | `kubectl logs -n flux3-klein deploy/flux3-klein-tt-inference-server -c inference-server` |
| Status of the scripts | `tail ~/flux3-klein-deploy/STATUS.txt` |

Diagnosing a hang (before restarting): run tt-triage inside the Pod and keep the output.

```bash
P=$(kubectl get pod -n flux3-klein -o name | head -1)
kubectl exec -n flux3-klein $P -c inference-server -- bash -c 'source $TT_METAL_HOME/python_env/bin/activate &&
  python $TT_METAL_HOME/tools/triage/triage.py --disable-colors --disable-progress' > hang-triage.out 2>&1
```

Look for the op that is `RUNNING` on only some devices and the core whose stack differs from the rest
(NOTES, "Hangs"). If triage fails with a Cap'n Proto message size error, at least save the host stack:
`sudo py-spy dump --pid <server python pid>`.
