# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
FROM node:22-bookworm-slim

# opencode is baked in, so Harbor's agent setup finds it instead of installing it per game.
ARG OPENCODE_VERSION=1.18.29
RUN apt-get update && apt-get install -y --no-install-recommends python3 ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && npm i -g opencode-ai@${OPENCODE_VERSION}

ENV TTT_STATE_FILE=/var/lib/ttt/state.json \
    OPENCODE_DISABLE_AUTOUPDATE=1 \
    OPENCODE_DISABLE_MODELS_FETCH=1 \
    OPENCODE_DISABLE_LSP_DOWNLOAD=1 \
    DO_NOT_TRACK=1

WORKDIR /app
COPY play.py /app/play.py
