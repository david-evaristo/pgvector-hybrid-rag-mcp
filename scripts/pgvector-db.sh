#!/usr/bin/env bash
set -euo pipefail

IMAGE="${RAG_PGIMAGE:-docker.io/pgvector/pgvector:pg17}"

# Persistent daily-use database profile (volume preserved across restarts)
DB_CONTAINER="${RAG_PGCONTAINER:-pgvector-hybrid-rag-db}"
DB_VOLUME="${RAG_PGVOLUME:-pgvector-hybrid-rag-data}"
DB_PORT="${RAG_PGPORT:-5434}"
DB_USER="${RAG_PGUSER:-rag_mcp}"
DB_PASSWORD="${RAG_PGPASSWORD:-rag_mcp_local_only}"
DB_NAME="${RAG_PGDATABASE:-rag_mcp}"

# Ephemeral benchmark / integration-test profile (--rm, isolated port)
BENCH_CONTAINER="${RAG_BENCH_CONTAINER:-pgvector-hybrid-rag-bench}"
BENCH_PORT="${RAG_BENCH_PORT:-5433}"

usage() {
  echo "Usage: $0 {start|stop|status|psql|bench-start|bench-stop}" >&2
  exit 1
}

wait_ready() {
  local name="$1"
  echo -n "Waiting for PostgreSQL readiness (${name})"
  for _ in $(seq 1 60); do
    if podman exec "${name}" pg_isready -U "${DB_USER}" -d "${DB_NAME}" >/dev/null 2>&1; then
      echo " ready."
      return 0
    fi
    echo -n "."
    sleep 1
  done
  echo " timed out!" >&2
  podman logs "${name}" >&2 || true
  exit 1
}

cmd_start() {
  if podman container exists "${DB_CONTAINER}" 2>/dev/null; then
    local state
    state="$(podman inspect --format '{{.State.Status}}' "${DB_CONTAINER}")"
    if [[ "${state}" == "running" ]]; then
      echo "Container ${DB_CONTAINER} is already running on 127.0.0.1:${DB_PORT}."
      return 0
    fi
    echo "Starting existing persistent container ${DB_CONTAINER}..."
    podman start "${DB_CONTAINER}" >/dev/null
    wait_ready "${DB_CONTAINER}"
    return 0
  fi

  podman volume exists "${DB_VOLUME}" 2>/dev/null || podman volume create "${DB_VOLUME}" >/dev/null
  echo "Creating persistent rootless container ${DB_CONTAINER} (${IMAGE}) on 127.0.0.1:${DB_PORT}..."
  podman run -d \
    --name "${DB_CONTAINER}" \
    -p "127.0.0.1:${DB_PORT}:5432" \
    -v "${DB_VOLUME}:/var/lib/postgresql/data" \
    -e "POSTGRES_USER=${DB_USER}" \
    -e "POSTGRES_PASSWORD=${DB_PASSWORD}" \
    -e "POSTGRES_DB=${DB_NAME}" \
    "${IMAGE}" >/dev/null
  wait_ready "${DB_CONTAINER}"
}

cmd_stop() {
  if podman container exists "${DB_CONTAINER}" 2>/dev/null; then
    echo "Stopping persistent container ${DB_CONTAINER} (volume ${DB_VOLUME} preserved)..."
    podman stop "${DB_CONTAINER}" >/dev/null
    echo "Stopped."
  else
    echo "Container ${DB_CONTAINER} does not exist."
  fi
}

cmd_status() {
  echo "=== Persistent DB ==="
  podman ps -a --filter "name=^${DB_CONTAINER}$"
  echo "=== Ephemeral Bench DB ==="
  podman ps -a --filter "name=^${BENCH_CONTAINER}$"
}

cmd_psql() {
  exec podman exec -it "${DB_CONTAINER}" psql -U "${DB_USER}" -d "${DB_NAME}"
}

cmd_bench_start() {
  if podman container exists "${BENCH_CONTAINER}" 2>/dev/null; then
    echo "Benchmark container ${BENCH_CONTAINER} is already running."
    podman ps --filter "name=^${BENCH_CONTAINER}$"
    return 0
  fi

  echo "Starting ephemeral benchmark container ${BENCH_CONTAINER} (${IMAGE}) on 127.0.0.1:${BENCH_PORT}..."
  podman run -d --rm \
    --name "${BENCH_CONTAINER}" \
    -p "127.0.0.1:${BENCH_PORT}:5432" \
    -e "POSTGRES_USER=${DB_USER}" \
    -e "POSTGRES_PASSWORD=${DB_PASSWORD}" \
    -e "POSTGRES_DB=${DB_NAME}" \
    "${IMAGE}" >/dev/null
  wait_ready "${BENCH_CONTAINER}"
}

cmd_bench_stop() {
  if podman container exists "${BENCH_CONTAINER}" 2>/dev/null; then
    echo "Stopping ephemeral benchmark container ${BENCH_CONTAINER}..."
    podman stop "${BENCH_CONTAINER}" >/dev/null
    echo "Stopped and removed (--rm)."
  else
    echo "Benchmark container ${BENCH_CONTAINER} is not running."
  fi
}

case "${1:-}" in
  start) cmd_start ;;
  stop) cmd_stop ;;
  status) cmd_status ;;
  psql) cmd_psql ;;
  bench-start) cmd_bench_start ;;
  bench-stop) cmd_bench_stop ;;
  *) usage ;;
esac
