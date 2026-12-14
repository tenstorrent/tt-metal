#!/bin/bash
# t1870, project host (blx04): the voice-likeness environment, so the ECAPA read does not wait on yyz2-c31u02.
#   fasth3-cpu bash ecapa-env.sh     builds /home/smarton/fasth3/data/ecapa/{venv,dl-ecapa} (a second call only checks)
# venv: torch + torchaudio (CPU wheels), speechbrain, soundfile, scipy. Model: speechbrain/spkrec-ecapa-voxceleb, a
# public Hugging Face repo, fetched with NO token (a fresh HF_HOME, implicit token off, token variables unset).
# No device. Other tasks may point at it: ECAPA_PY=$E/venv/bin/python ECAPA_DIR=$E/dl-ecapa (tt-project/t1886/rows1886.sh).
set -u
E=/home/smarton/fasth3/data/ecapa
PY=$E/venv/bin/python
mkdir -p $E/hf-home $E/tmp || exit 1
[ -x $PY ] || python3 -m venv $E/venv || exit 1
if ! $PY -I -c "import torch, torchaudio, speechbrain, soundfile, scipy" 2> /dev/null; then
  TMPDIR=$E/tmp $PY -m pip install -q --no-input --index-url https://download.pytorch.org/whl/cpu torch torchaudio || exit 1
  TMPDIR=$E/tmp $PY -m pip install -q --no-input speechbrain soundfile scipy huggingface_hub || exit 1
fi
if [ ! -s $E/dl-ecapa/embedding_model.ckpt ] || [ ! -s $E/dl-ecapa/hyperparams.yaml ]; then
  env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN -u HF_HUB_OFFLINE HF_HOME=$E/hf-home HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
    HF_HUB_DISABLE_TELEMETRY=1 $PY -I -c "
from huggingface_hub import snapshot_download
print(snapshot_download('speechbrain/spkrec-ecapa-voxceleb', local_dir='$E/dl-ecapa', token=False,
      allow_patterns=['hyperparams.yaml', '*.ckpt', 'label_encoder.txt']))" || exit 1
fi
$PY -I -c "
import torch, torchaudio, speechbrain, scipy, soundfile, numpy
print('ecapa env: torch', torch.__version__, 'torchaudio', torchaudio.__version__, 'speechbrain', speechbrain.__version__, 'numpy', numpy.__version__)" || exit 1
(cd $E/dl-ecapa && sha256sum hyperparams.yaml *.ckpt label_encoder.txt) | tee $E/dl-ecapa.sha256
echo "ecapa env: ready"
