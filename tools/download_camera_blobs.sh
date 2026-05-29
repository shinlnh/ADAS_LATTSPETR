#!/bin/bash
# Download all 10 camera blob parts from AWS S3 sequentially
# Each part is 13-25 GB, total ~165 GB
# Run: nohup bash tools/download_camera_blobs.sh > download.log 2>&1 &

set -euo pipefail

DATA_DIR="/home/helios/Robotics/ADAS/LaneObject/LATTSPETR/data/nuscenes"
S3="https://motional-nuscenes.s3.ap-northeast-1.amazonaws.com/public/v1.0"
LOG="$DATA_DIR/download_progress.log"

mkdir -p "$DATA_DIR"

echo "$(date): Starting camera blob downloads" | tee -a "$LOG"

for i in $(seq -w 1 10); do
    FILE="v1.0-trainval${i}_blobs_camera.tgz"
    DEST="$DATA_DIR/$FILE"

    if [ -f "$DEST" ]; then
        SIZE=$(stat -c%s "$DEST" 2>/dev/null || echo 0)
        echo "$(date): [SKIP] $FILE already exists ($(echo "scale=1; $SIZE/1024/1024/1024" | bc)GB)" | tee -a "$LOG"
        continue
    fi

    echo "$(date): [START] Downloading $FILE ..." | tee -a "$LOG"
    wget -c --progress=dot:giga "$S3/$FILE" -O "${DEST}.part" 2>&1 | tee -a "$LOG"

    if [ -f "${DEST}.part" ]; then
        mv "${DEST}.part" "$DEST"
        SIZE=$(stat -c%s "$DEST" 2>/dev/null || echo 0)
        echo "$(date): [DONE] $FILE ($(echo "scale=1; $SIZE/1024/1024/1024" | bc)GB)" | tee -a "$LOG"
    else
        echo "$(date): [FAIL] $FILE" | tee -a "$LOG"
    fi
done

echo "$(date): All camera blob downloads complete!" | tee -a "$LOG"
echo "" | tee -a "$LOG"
echo "Files:" | tee -a "$LOG"
ls -lh "$DATA_DIR"/v1.0-trainval*_blobs_camera.tgz 2>/dev/null | tee -a "$LOG"
echo "" | tee -a "$LOG"
echo "Total size:" | tee -a "$LOG"
du -sh "$DATA_DIR" | tee -a "$LOG"
