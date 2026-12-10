#!/bin/bash
# Cloudflare quick tunnel to the Chatterbox service (127.0.0.1:8090). The URL changes whenever this container restarts;
# the container writes it to ~/jgeilich/cb/tunnel/url each time (scripts/staging.sh in tt-metal-apps reads it from there).
set -e
IMG=ghcr.io/tenstorrent/tt-shield/tt-media-inference-server:0.26.1-ef6940062c78b4eb8ec9937c31508dd4ed29845b-11de78d-138555374621
W=/home/ubuntu/jgeilich/cb
mkdir -p $W/bin $W/tunnel
[ -x $W/bin/cloudflared ] || { cp $W/bin/dl/cloudflared $W/bin/cloudflared && chmod 755 $W/bin/cloudflared; }
docker rm -f chatterbox-tunnel >/dev/null 2>&1 || true
docker run -d --name chatterbox-tunnel --restart unless-stopped --network host \
  -v $W/bin/cloudflared:/cloudflared:ro -v $W/tunnel:/out --entrypoint bash $IMG -c '
    rm -f /out/url
    /cloudflared tunnel --no-autoupdate --url http://127.0.0.1:8090 2>&1 | while read -r line; do
      echo "$line"
      url=$(grep -o "https://[a-z0-9-]*\.trycloudflare\.com" <<<"$line" | head -1) || true
      [ -z "$url" ] || echo "$url" > /out/url
    done'
echo started chatterbox-tunnel
