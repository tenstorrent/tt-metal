#!/bin/bash
# Chatterbox voice-conversion service on chip 0 of this box. Listens on 127.0.0.1:8090 (host loopback).
# The API key is created once in ~/jgeilich/cb/secrets/api_key (mode 600); clients send it as `Authorization: Bearer <key>`.
# Code comes from ~/jgeilich/cb/repo/chatterbox_vc (synced from the tt-metal branch jgeilich/chatterbox-vc).
set -e
IMG=ghcr.io/tenstorrent/tt-shield/tt-media-inference-server:0.26.1-ef6940062c78b4eb8ec9937c31508dd4ed29845b-11de78d-138555374621
W=/home/ubuntu/jgeilich/cb
mkdir -p $W/work/ttcache $W/secrets
[ -s $W/secrets/api_key ] || (umask 077; python3 -c 'import secrets;print(secrets.token_urlsafe(32))' > $W/secrets/api_key)
chmod 600 $W/secrets/api_key
docker rm -f chatterbox-vc >/dev/null 2>&1 || true
docker run -d --name chatterbox-vc --restart unless-stopped --ipc host \
  --device /dev/tenstorrent:/dev/tenstorrent \
  --mount type=bind,src=/dev/hugepages-1G,dst=/dev/hugepages-1G \
  -v $W/work:/work \
  -v $W/repo/chatterbox_vc:/home/container_app_user/tt-metal/models/demos/audio/chatterbox_vc:ro \
  -e HOST=0.0.0.0 -e PORT=8090 -e ENVIRONMENT=development -e API_KEY=$(cat $W/secrets/api_key) -e CB_DEVICE=0 -e TT_VISIBLE_DEVICES=0 -e CB_LOG=1 -e CB_STEPS=${CB_STEPS:-3} \
  -e HF_HOME=/work/hf -e TT_METAL_CACHE=/work/ttcache \
  -e PYTHONPATH=/home/container_app_user/tt-metal:/work/extra:/work/asr_extra -e PYTHONWARNINGS=ignore \
  -p 127.0.0.1:8090:8090 \
  --workdir /work --entrypoint /home/container_app_user/tt-metal/python_env/bin/python \
  $IMG -m models.demos.audio.chatterbox_vc.server
echo started chatterbox-vc
