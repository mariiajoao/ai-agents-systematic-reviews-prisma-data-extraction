#!/usr/bin/env bash
# Reuse an installed Python image; Ollama performs inference in its own container.
set -euo pipefail
BASELINE_FOLDER="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BASELINE_UID="${SUDO_UID:-$(id -u)}"
BASELINE_GID="${SUDO_GID:-$(id -g)}"
BASELINE_NETWORK="${BASELINE_DOCKER_NETWORK:-thesis_network}"
BASELINE_SERVER="${BASELINE_OLLAMA_URL:-http://ollama:11434}"
BASELINE_IMAGE="${BASELINE_CLIENT_IMAGE:-}"
if ! docker info >/dev/null 2>&1; then
    echo 'Não foi possível aceder ao Docker. Executa: sudo bash executar_docker.sh' >&2
    exit 1
fi
if ! docker network inspect "$BASELINE_NETWORK" >/dev/null 2>&1; then
    echo "A rede $BASELINE_NETWORK não existe. Inicia o Ollama do projeto antes do teste." >&2
    exit 1
fi
if [[ -z "$BASELINE_IMAGE" ]]; then
    for candidate in master_thesis-backend:latest master_thesis-app:latest python:3.12-slim; do
        if docker image inspect "$candidate" >/dev/null 2>&1; then
            BASELINE_IMAGE="$candidate"
            break
        fi
    done
fi
if [[ -z "$BASELINE_IMAGE" ]]; then
    echo 'Não encontrei uma imagem Python já instalada. Define BASELINE_CLIENT_IMAGE com uma imagem existente.' >&2
    exit 1
fi
if [[ ! -f "$BASELINE_FOLDER/execucao_preparada/manifest.json" ]]; then
    echo 'Falta execucao_preparada/manifest.json. Usa o pacote completo ou prepara os inputs primeiro.' >&2
    exit 1
fi
printf 'Cliente: %s | Servidor: %s | Rede: %s\n' "$BASELINE_IMAGE" "$BASELINE_SERVER" "$BASELINE_NETWORK"
exec docker run --rm --init --stop-timeout 15 \
    --network "$BASELINE_NETWORK" \
    --user "$BASELINE_UID:$BASELINE_GID" \
    -v "$BASELINE_FOLDER:/baseline" \
    -w /baseline \
    --entrypoint python \
    "$BASELINE_IMAGE" baseline_mesma_ingestao.py run \
    --output execucao_preparada --base-url "$BASELINE_SERVER" "$@"
