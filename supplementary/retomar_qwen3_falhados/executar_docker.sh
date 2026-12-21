#!/usr/bin/env bash
# Use the installed research environment; do not rebuild ingestion or indexes.
set -euo pipefail
RETOMA_FOLDER="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RETOMA_PROJECT="$(cd -- "$RETOMA_FOLDER/.." && pwd)"
RETOMA_ACTION="${1:-executar}"
if (($#)); then shift; fi
RETOMA_CONTAINER="${RETOMA_CONTAINER:-thesis_app}"
RETOMA_SERVER="${RETOMA_OLLAMA_URL:-http://ollama:11434}"
RETOMA_UID="${SUDO_UID:-$(id -u)}"
RETOMA_GID="${SUDO_GID:-$(id -g)}"

if [[ ! -f "$RETOMA_PROJECT/agents/crew_pipeline.py" ]]; then
    echo 'Extrai retomar_qwen3_falhados/ diretamente dentro de master_thesis/.' >&2
    exit 1
fi

# Prefer the existing app, but only when /app is this exact project.
RETOMA_RUNNING="$(docker inspect --format '{{.State.Running}}' "$RETOMA_CONTAINER" 2>/dev/null || true)"
RETOMA_MOUNT="$(docker inspect --format '{{range .Mounts}}{{if eq .Destination "/app"}}{{.Source}}{{end}}{{end}}' "$RETOMA_CONTAINER" 2>/dev/null || true)"
if [[ "$RETOMA_RUNNING" == true && "$RETOMA_MOUNT" == "$RETOMA_PROJECT" ]]; then
    exec docker exec -i --user "$RETOMA_UID:$RETOMA_GID" -w /app \
        -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 \
        -e TOKENIZERS_PARALLELISM=false -e CREWAI_TELEMETRY_DISABLED=true \
        -e OTEL_SDK_DISABLED=true -e XDG_CACHE_HOME=/tmp/qwen3_retoma_cache \
        "$RETOMA_CONTAINER" python3 /app/retomar_qwen3_falhados/retomar.py \
        "$RETOMA_ACTION" --project-root /app --base-url "$RETOMA_SERVER" "$@"
fi

RETOMA_IMAGE="${RETOMA_IMAGE:-master_thesis-backend:latest}"
RETOMA_NETWORK="${RETOMA_NETWORK:-thesis_network}"
docker image inspect "$RETOMA_IMAGE" >/dev/null
docker network inspect "$RETOMA_NETWORK" >/dev/null
exec docker run --rm --init --stop-timeout 30 --gpus all \
    --network "$RETOMA_NETWORK" --user "$RETOMA_UID:$RETOMA_GID" \
    -v "$RETOMA_PROJECT:/app" -w /app \
    -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 \
    -e TOKENIZERS_PARALLELISM=false -e CREWAI_TELEMETRY_DISABLED=true \
    -e OTEL_SDK_DISABLED=true -e XDG_CACHE_HOME=/tmp/qwen3_retoma_cache \
    --entrypoint python3 "$RETOMA_IMAGE" \
    /app/retomar_qwen3_falhados/retomar.py "$RETOMA_ACTION" \
    --project-root /app --base-url "$RETOMA_SERVER" "$@"
