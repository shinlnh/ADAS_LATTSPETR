#!/bin/bash
# ============================================================================
# LATTStreamPETR — Download & Setup ALL Datasets
# ============================================================================
#
# Usage:
#   bash tools/download_all_data.sh          # download everything
#   bash tools/download_all_data.sh --mini   # nuScenes mini only (quick test)
#   bash tools/download_all_data.sh --full   # nuScenes full trainval (~300GB)
#
# Datasets:
#   1. nuScenes (mini or full)    — 3D object detection
#   2. OpenLaneV2 (subset A)      — lane annotations on nuScenes images
#   3. nuscenes-devkit             — Python API for nuScenes
#   4. OpenLaneV2 devkit           — Python API for OpenLaneV2
#
# ============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
DATA_DIR="$PROJECT_ROOT/data"

# Default: mini
MODE="${1:---mini}"

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'

log()  { echo -e "${GREEN}[INFO]${NC} $*"; }
warn() { echo -e "${YELLOW}[WARN]${NC} $*"; }
err()  { echo -e "${RED}[ERROR]${NC} $*"; exit 1; }
sep()  { echo -e "${CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"; }

# ============================================================================
# 0. Prerequisites
# ============================================================================
sep
log "Checking prerequisites..."

for cmd in wget tar git; do
    command -v "$cmd" >/dev/null 2>&1 || err "'$cmd' not found. Please install it first."
done

# Find pip/python (optional — only needed for devkit install)
PIP_CMD=""
if command -v pip >/dev/null 2>&1; then
    PIP_CMD="pip"
elif command -v pip3 >/dev/null 2>&1; then
    PIP_CMD="pip3"
elif python3 -m pip --version >/dev/null 2>&1; then
    PIP_CMD="python3 -m pip"
fi

mkdir -p "$DATA_DIR"
cd "$DATA_DIR"

# ============================================================================
# 1. nuScenes Dataset
# ============================================================================
sep
log "=== STEP 1: nuScenes Dataset ==="

NUSCENES_DIR="$DATA_DIR/nuscenes"
mkdir -p "$NUSCENES_DIR"

if [ "$MODE" = "--full" ]; then
    # ── Full trainval (~300GB) ──────────────────────────────────────────
    log "Downloading nuScenes FULL trainval (this will take a while ~300GB)..."
    warn "nuScenes full requires login. If wget fails, download manually from:"
    warn "  https://www.nuscenes.org/nuscenes#download"
    warn ""
    warn "Required files:"
    warn "  - v1.0-trainval_meta.tgz"
    warn "  - v1.0-trainval01_blobs.tgz  through  v1.0-trainval10_blobs.tgz"
    warn ""
    warn "Place all .tgz files in: $NUSCENES_DIR"
    warn "Then run: cd $NUSCENES_DIR && ls *.tgz | xargs -I{} tar -xzf {}"
    warn ""

    # Try direct download (may fail without auth cookie)
    NUSCENES_BASE="https://www.nuscenes.org/data"
    cd "$NUSCENES_DIR"

    # Metadata
    if [ ! -f "v1.0-trainval_meta.tgz" ] && [ ! -d "v1.0-trainval" ]; then
        wget -c "${NUSCENES_BASE}/v1.0-trainval_meta.tgz" || \
            warn "Download failed — nuScenes full requires manual login at nuscenes.org"
    fi

    # Blobs (10 parts)
    for i in $(seq -w 1 10); do
        BLOB="v1.0-trainval${i}_blobs.tgz"
        if [ ! -f "$BLOB" ]; then
            wget -c "${NUSCENES_BASE}/${BLOB}" || \
                warn "Failed to download $BLOB — try manual download"
        fi
    done

    # Extract all
    log "Extracting nuScenes full..."
    for f in v1.0-trainval*.tgz; do
        [ -f "$f" ] && tar -xzf "$f" && log "  Extracted $f"
    done

    # Map expansion
    if [ ! -f "nuScenes-map-expansion-v1.3.zip" ]; then
        wget -c "${NUSCENES_BASE}/nuScenes-map-expansion-v1.3.zip" || true
    fi
    [ -f "nuScenes-map-expansion-v1.3.zip" ] && unzip -o -q nuScenes-map-expansion-v1.3.zip -d maps/ 2>/dev/null || true

else
    # ── Mini split (~4GB) ────────────────────────────────────────────────
    log "Downloading nuScenes MINI (~4GB)..."
    cd "$NUSCENES_DIR"

    if [ ! -d "v1.0-mini" ]; then
        if [ ! -f "v1.0-mini.tgz" ]; then
            wget -c "https://www.nuscenes.org/data/v1.0-mini.tgz"
        fi
        log "Extracting nuScenes mini..."
        tar -xzf v1.0-mini.tgz
        log "nuScenes mini extracted."
    else
        log "nuScenes mini already exists, skipping."
    fi

    # Map expansion (needed for OpenLaneV2)
    if [ ! -d "maps" ]; then
        log "Downloading map expansion..."
        wget -c "https://www.nuscenes.org/data/nuScenes-map-expansion-v1.3.zip" || true
        [ -f "nuScenes-map-expansion-v1.3.zip" ] && unzip -o -q nuScenes-map-expansion-v1.3.zip -d maps/ 2>/dev/null || true
    fi
fi

cd "$DATA_DIR"
log "nuScenes directory: $NUSCENES_DIR"

# ============================================================================
# 2. nuScenes Python devkit
# ============================================================================
sep
log "=== STEP 2: nuscenes-devkit ==="

if [ -n "$PIP_CMD" ]; then
    $PIP_CMD install nuscenes-devkit 2>/dev/null && log "nuscenes-devkit installed." || \
        warn "nuscenes-devkit install failed — install manually: pip install nuscenes-devkit"
else
    warn "pip not found — skip nuscenes-devkit install. Install manually later."
fi

# ============================================================================
# 3. OpenLaneV2 — Lane annotations on nuScenes
# ============================================================================
sep
log "=== STEP 3: OpenLaneV2 ==="

OPENLANEV2_DIR="$DATA_DIR/OpenLane-V2"

if [ ! -d "$OPENLANEV2_DIR" ]; then
    log "Cloning OpenLaneV2 repo..."
    git clone https://github.com/OpenDriveLab/OpenLane-V2.git "$OPENLANEV2_DIR"
else
    log "OpenLaneV2 repo already cloned."
fi

# Install devkit
log "Installing OpenLaneV2 devkit..."
cd "$OPENLANEV2_DIR"
if [ -n "$PIP_CMD" ]; then
    $PIP_CMD install -r requirements.txt 2>/dev/null || warn "Some OpenLaneV2 requirements failed"
    python3 setup.py develop 2>/dev/null || warn "OpenLaneV2 setup.py develop failed — install manually"
else
    warn "pip not found — skip OpenLaneV2 devkit install. Install manually later."
fi
cd "$DATA_DIR"

# Download sample data (Subset A = nuScenes-based)
sep
log "=== STEP 3b: OpenLaneV2 Sample Data (Subset A — nuScenes) ==="

OPENLANEV2_DATA="$OPENLANEV2_DIR/data/OpenLane-V2"
mkdir -p "$OPENLANEV2_DATA"
cd "$OPENLANEV2_DATA"

# Google Drive file ID for the sample
SAMPLE_ID="1Ni-L6u1MGKJRAfUXm39PdBIxdk_ntdc6"

if [ ! -f "OpenLane-V2_sample.tar" ] && [ ! -d "train" ]; then
    log "Downloading OpenLaneV2 sample data..."
    # Method 1: gdown (pip install gdown)
    if command -v gdown >/dev/null 2>&1; then
        gdown "https://drive.google.com/uc?id=${SAMPLE_ID}" -O OpenLane-V2_sample.tar
    else
        # Method 2: wget from Google Drive
        wget --load-cookies /tmp/cookies.txt \
            "https://docs.google.com/uc?export=download&confirm=$(wget --quiet \
            --save-cookies /tmp/cookies.txt --keep-session-cookies --no-check-certificate \
            'https://docs.google.com/uc?export=download&id=${SAMPLE_ID}' -O- | \
            sed -rn 's/.*confirm=([0-9A-Za-z_]+).*/\1\n/p')&id=${SAMPLE_ID}" \
            -O OpenLane-V2_sample.tar || {
            warn "Google Drive download failed. Install gdown and retry:"
            warn "  pip install gdown"
            warn "  gdown https://drive.google.com/uc?id=${SAMPLE_ID}"
        }
    fi
fi

# Extract
if [ -f "OpenLane-V2_sample.tar" ]; then
    log "Extracting OpenLaneV2 sample..."
    tar -xf OpenLane-V2_sample.tar
    log "OpenLaneV2 sample extracted."
fi

cd "$DATA_DIR"

# ============================================================================
# 4. Install gdown (Google Drive downloader) for future full downloads
# ============================================================================
sep
log "=== STEP 4: Install helper tools ==="

if [ -n "$PIP_CMD" ]; then
    $PIP_CMD install gdown 2>/dev/null && log "gdown installed (for Google Drive downloads)." || \
        warn "gdown install failed — install manually: pip install gdown"
    $PIP_CMD install opendatalab 2>/dev/null && log "opendatalab SDK installed." || \
        warn "opendatalab install failed — not critical"
else
    warn "pip not found — skip gdown/opendatalab install."
    warn "  Install later: pip install gdown opendatalab nuscenes-devkit"
fi

# ============================================================================
# 5. Create symlinks for project data structure
# ============================================================================
sep
log "=== STEP 5: Setting up project data symlinks ==="

# StreamPETR expects data/nuscenes/
STREAMPETR_DATA="$PROJECT_ROOT/StreamPETR/data"
mkdir -p "$STREAMPETR_DATA"
if [ ! -e "$STREAMPETR_DATA/nuscenes" ]; then
    ln -sf "$NUSCENES_DIR" "$STREAMPETR_DATA/nuscenes"
    log "Symlinked: StreamPETR/data/nuscenes → data/nuscenes"
fi

# LATTStreamPETR also expects data/nuscenes/
if [ ! -e "$DATA_DIR/nuscenes" ]; then
    log "nuScenes data already at: $NUSCENES_DIR"
fi

# ============================================================================
# 6. Summary
# ============================================================================
sep
echo ""
log "Download & setup complete!"
echo ""
echo "  Data directory:  $DATA_DIR"
echo ""
echo "  nuScenes:        $NUSCENES_DIR"
if [ -d "$NUSCENES_DIR/v1.0-mini" ]; then
    echo "    └── v1.0-mini ($(du -sh "$NUSCENES_DIR" 2>/dev/null | cut -f1))"
fi
if [ -d "$NUSCENES_DIR/v1.0-trainval" ]; then
    echo "    └── v1.0-trainval (full)"
fi
echo ""
echo "  OpenLaneV2:      $OPENLANEV2_DIR"
echo ""
echo "  Symlinks:"
echo "    StreamPETR/data/nuscenes → data/nuscenes"
echo ""

sep
log "NEXT STEPS:"
echo "  1. Preprocess nuScenes for StreamPETR:"
echo "     cd $PROJECT_ROOT"
echo "     python StreamPETR/tools/create_data_nusc.py"
echo ""
echo "  2. Preprocess OpenLaneV2:"
echo "     cd $OPENLANEV2_DIR/data"
echo "     python ../preprocess.py"
echo ""
echo "  3. Set PYTHONPATH and start training:"
echo "     export PYTHONPATH=\$PWD/StreamPETR:\$PWD/LaneATT:\$PWD:\$PYTHONPATH"
echo ""
sep
