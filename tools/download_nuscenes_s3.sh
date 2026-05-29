#!/bin/bash
# ============================================================================
# Download nuScenes dataset from AWS S3 (public, no login required)
# ============================================================================
#
# Source: https://registry.opendata.aws/motional-nuscenes/
# Bucket: s3://motional-nuscenes  (ap-northeast-1)
#
# This downloads CAMERA-ONLY blobs (no lidar/radar) — sufficient for
# StreamPETR + LaneATT which are camera-based models.
#
# Total download: ~166 GB  (camera blobs + meta + maps)
# Total after extract: ~300 GB
#
# Usage:
#   bash tools/download_nuscenes_s3.sh          # camera-only (recommended)
#   bash tools/download_nuscenes_s3.sh --all    # full blobs including lidar+radar (~300GB)
#   bash tools/download_nuscenes_s3.sh --mini   # mini split only (~4GB)
# ============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
DATA_DIR="$PROJECT_ROOT/data/nuscenes"
MODE="${1:---camera}"

S3_BASE="https://motional-nuscenes.s3.ap-northeast-1.amazonaws.com/public/v1.0"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'

log()  { echo -e "${GREEN}[$(date +%H:%M:%S)]${NC} $*"; }
warn() { echo -e "${YELLOW}[WARN]${NC} $*"; }
sep()  { echo -e "${CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"; }

download() {
    local url="$1"
    local dest="$2"
    local fname=$(basename "$dest")

    if [ -f "$dest" ]; then
        log "  [SKIP] $fname already exists"
        return 0
    fi

    log "  [DOWNLOADING] $fname ..."
    wget -c --progress=bar:force:noscroll -q "$url" -O "${dest}.part" && \
        mv "${dest}.part" "$dest" && \
        log "  [DONE] $fname" || \
        warn "  [FAIL] $fname — retrying may help"
}

mkdir -p "$DATA_DIR"
cd "$DATA_DIR"

sep
log "nuScenes Download — mode: $MODE"
log "Target directory: $DATA_DIR"
log "Free disk space: $(df -h "$DATA_DIR" | tail -1 | awk '{print $4}')"
sep

# ── Always download metadata + maps ──────────────────────────────────────── #
log "=== Metadata + Maps ==="
download "$S3_BASE/v1.0-trainval_meta.tgz"       "$DATA_DIR/v1.0-trainval_meta.tgz"
download "$S3_BASE/nuScenes-map-expansion-v1.3.zip" "$DATA_DIR/nuScenes-map-expansion-v1.3.zip"

if [ "$MODE" = "--mini" ]; then
    # ── Mini only ──────────────────────────────────────────────────────── #
    sep
    log "=== Mini Split (~4GB) ==="
    download "$S3_BASE/v1.0-mini.tgz" "$DATA_DIR/v1.0-mini.tgz"

elif [ "$MODE" = "--all" ]; then
    # ── Full blobs (camera + lidar + radar) ──────────────────────────── #
    sep
    log "=== Full Blobs (ALL sensors, ~300GB) ==="
    for i in $(seq -w 1 10); do
        download "$S3_BASE/v1.0-trainval${i}_blobs.tgz" \
                 "$DATA_DIR/v1.0-trainval${i}_blobs.tgz"
    done

else
    # ── Camera-only blobs (~165GB) ────────────────────────────────────── #
    sep
    log "=== Camera Blobs (camera-only, ~165GB) ==="
    log "  Downloading 10 parts in sequence..."
    for i in $(seq -w 1 10); do
        download "$S3_BASE/v1.0-trainval${i}_blobs_camera.tgz" \
                 "$DATA_DIR/v1.0-trainval${i}_blobs_camera.tgz"
    done
fi

# ── Extract ───────────────────────────────────────────────────────────────── #
sep
log "=== Extracting ==="

for f in "$DATA_DIR"/*.tgz; do
    [ ! -f "$f" ] && continue
    fname=$(basename "$f")
    # Check if already extracted by looking for the marker
    if [ -f "${f}.extracted" ]; then
        log "  [SKIP] $fname (already extracted)"
        continue
    fi
    log "  [EXTRACTING] $fname ..."
    tar -xzf "$f" -C "$DATA_DIR" && \
        touch "${f}.extracted" && \
        log "  [DONE] $fname" || \
        warn "  [FAIL] $fname extraction failed"
done

# Extract maps zip
if [ -f "$DATA_DIR/nuScenes-map-expansion-v1.3.zip" ]; then
    if [ ! -f "$DATA_DIR/nuScenes-map-expansion-v1.3.zip.extracted" ]; then
        log "  [EXTRACTING] nuScenes-map-expansion-v1.3.zip ..."
        mkdir -p "$DATA_DIR/maps"
        unzip -o -q "$DATA_DIR/nuScenes-map-expansion-v1.3.zip" -d "$DATA_DIR/maps/" && \
            touch "$DATA_DIR/nuScenes-map-expansion-v1.3.zip.extracted"
    fi
fi

# ── Symlinks ──────────────────────────────────────────────────────────────── #
sep
log "=== Setting up symlinks ==="

STREAMPETR_DATA="$PROJECT_ROOT/StreamPETR/data"
mkdir -p "$STREAMPETR_DATA"
if [ ! -e "$STREAMPETR_DATA/nuscenes" ]; then
    ln -sf "$DATA_DIR" "$STREAMPETR_DATA/nuscenes"
    log "StreamPETR/data/nuscenes → data/nuscenes"
fi

# ── Summary ───────────────────────────────────────────────────────────────── #
sep
log "DONE! nuScenes data at: $DATA_DIR"
echo ""
log "Directory contents:"
ls -lh "$DATA_DIR"/ 2>/dev/null | head -30
echo ""
log "Disk usage:"
du -sh "$DATA_DIR" 2>/dev/null
sep
