#!/bin/bash
# t339 one broker job on blx01: conv3d residual unit test, then the 4x8 1088x1920/145f decode A/B,
# each arm (LTX_VAE_FUSE_RESIDUAL=0, then 1) in its own pytest process; then md5/PCC per seed.
if [ -z "$INNER" ]; then
  INNER=1 setsid bash "$0" "$@" & PG=$!
  trap 'kill -TERM -- -$PG 2>/dev/null; sleep 5; kill -KILL -- -$PG 2>/dev/null' EXIT
  trap 'exit 143' TERM; trap 'exit 130' INT
  wait $PG; exit $?
fi
F=/var/tmp/fasth3; D=$F/t339; B=$D/b; OUT=$D/out
use=$(df --output=pcent / | tail -1 | tr -dc 0-9); [ "$use" -le 70 ] || { echo "[t339] / at $use%"; exit 5; }
gb=$(timeout 120 du -sxBG $F | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 150 ] || { echo "[t339] $F ${gb}G"; exit 5; }
cd $B; source $F/t48/python_env/bin/activate
export TT_METAL_HOME=$B PYTHONPATH=$B:$B/ttnn:$B/tools HF_HUB_OFFLINE=1 TT_METAL_CACHE=$D/jit AB_OUT_DIR=$OUT/yuv
mkdir -p $OUT; R=$OUT/run.log
echo "[t339] host=$(hostname) commit=$(git rev-parse HEAD) $(date -u '+%F %T')" | tee $R
T0=$(date +%s)
python -u -m pytest -sv --timeout=150 models/tt_dit/tests/unit/test_conv3d_residual.py > $OUT/unit.log 2>&1; r=$?
echo "[t339] unit rc=$r wall=$(( $(date +%s) - T0 )) s" | tee -a $R
grep -E '^residual |PASSED|FAILED|Error' $OUT/unit.log | tee -a $R
rc=0
for arm in 0 1; do
  T0=$(date +%s)
  LTX_VAE_FUSE_RESIDUAL=$arm python -u -m pytest -sv --timeout=200 \
    models/tt_dit/tests/models/ltx/test_vae_ltx_fuse_residual_ab.py > $OUT/arm$arm.log 2>&1; r=$?
  echo "[t339] arm=$arm rc=$r wall=$(( $(date +%s) - T0 )) s" | tee -a $R
  grep -E '^AB |PASSED|FAILED|Error' $OUT/arm$arm.log | tee -a $R
  [ $r -ne 0 ] && { rc=$r; break; }
done
if [ $rc -eq 0 ]; then
  python - $OUT/yuv <<'PY' 2>&1 | tee -a $R
import sys, torch
d = sys.argv[1]
for s in range(5):
    a = torch.load(f"{d}/yuv_r0_s{s}.pt").double().flatten(); b = torch.load(f"{d}/yuv_r1_s{s}.pt").double().flatten()
    same = torch.equal(a, b); pcc = torch.corrcoef(torch.stack([a, b]))[0, 1].item() if not same else 1.0
    mse = (a - b).pow(2).mean().item(); rng = (a.max() - a.min()).item()
    psnr = float("inf") if mse == 0 else 10 * torch.log10(torch.tensor(rng * rng / mse)).item()
    print(f"[t339] seed={s} identical={same} pcc={pcc:.6f} psnr={psnr:.2f} maxabs={(a - b).abs().max().item():.4g}")
PY
fi
rm -rf $OUT/yuv
echo "T339_EXIT=$rc" | tee -a $R
exit $rc
