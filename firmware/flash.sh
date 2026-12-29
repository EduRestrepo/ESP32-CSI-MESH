#!/usr/bin/env bash
set -euo pipefail

# Build, USB-flash, or OTA-flash any of the 3 ESP32 mesh nodes via Docker PlatformIO.
# Usage:
#   ./flash.sh build  [esp32s3_master|esp32s3_node2|esp32c3_node3|all]
#   ./flash.sh upload <esp32s3_master|esp32s3_node2|esp32c3_node3> [/dev/ttyACM0]
#   ./flash.sh ota    <esp32s3_master|esp32s3_node2|esp32c3_node3> [hostname_or_ip]

ACTION="${1:-build}"
ENV_NAME="${2:-all}"
TARGET="${3:-}"

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$DIR/.pio_cache"

IMAGE="ghcr.io/esphome/esphome:stable"

run_pio() {
    docker run --rm \
        -u "$(id -u):$(id -g)" \
        -e PLATFORMIO_CORE_DIR=/pio_cache \
        -e HOME=/tmp \
        -v "$DIR:/project" \
        -v "$DIR/.pio_cache:/pio_cache" \
        -w /project \
        --entrypoint pio \
        "$IMAGE" "$@"
}

if [[ "$ACTION" == "build" ]]; then
    if [[ "$ENV_NAME" == "all" ]]; then
        run_pio run -e esp32s3_master -e esp32s3_node2 -e esp32c3_node3
    else
        run_pio run -e "$ENV_NAME"
    fi
elif [[ "$ACTION" == "upload" ]]; then
    PORT="${TARGET:-/dev/ttyACM0}"
    if [[ ! -e "$PORT" ]]; then
        echo "Error: serial port $PORT not found" >&2
        exit 1
    fi
    DEV_GID="$(stat -c '%g' "$PORT")"
    docker run --rm \
        --device="$PORT:$PORT" \
        -u "$(id -u):$(id -g)" \
        --group-add "$DEV_GID" \
        -e PLATFORMIO_CORE_DIR=/pio_cache \
        -e HOME=/tmp \
        -v "$DIR:/project" \
        -v "$DIR/.pio_cache:/pio_cache" \
        -w /project \
        --entrypoint pio \
        "$IMAGE" run -e "$ENV_NAME" -t upload --upload-port "$PORT"
elif [[ "$ACTION" == "ota" ]]; then
    OTA_ENV="${ENV_NAME}_ota"
    EXTRA_ARGS=()
    if [[ -n "$TARGET" ]]; then
        EXTRA_ARGS+=(--upload-port "$TARGET")
    fi
    docker run --rm \
        --network host \
        -u "$(id -u):$(id -g)" \
        -e PLATFORMIO_CORE_DIR=/pio_cache \
        -e HOME=/tmp \
        -v "$DIR:/project" \
        -v "$DIR/.pio_cache:/pio_cache" \
        -w /project \
        --entrypoint pio \
        "$IMAGE" run -e "$OTA_ENV" -t upload "${EXTRA_ARGS[@]}"
else
    echo "Usage: $0 <build|upload|ota> <esp32s3_master|esp32s3_node2|esp32c3_node3|all> [port_or_host]" >&2
    exit 1
fi
