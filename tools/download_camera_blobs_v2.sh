#!/bin/bash
set -euo pipefail

DATA="/home/helios/Robotics/ADAS/LaneObject/LATTSPETR/data/nuscenes"
S3="https://motional-nuscenes.s3.ap-northeast-1.amazonaws.com/public/v1.0"
LOG="$DATA/download_progress_v2.log"

mkdir -p "$DATA"

# Expected sizes in bytes (from S3 listing)
declare -A EXPECTED
EXPECTED[01]=17617078272
EXPECTED[02]=16527663104
EXPECTED[03]=16625721344
EXPECTED[04]=17825677312
EXPECTED[05]=14816292864
EXPECTED[06]=14496317440
EXPECTED[07]=16106127360
EXPECTED[08]=16747560960
EXPECTED[09]=19327352832
EXPECTED[10]=27262976000

echo "$(date): Starting clean camera blob downloads" | tee -a "$LOG"

for i in $(seq -w 1 10); do
    FILE="v1.0-trainval${i}_blobs_camera.tgz"
    DEST="$DATA/$FILE"
    EXP=${EXPECTED[$i]}

    # Skip if file exists AND matches expected size
    if [ -f "$DEST" ]; then
        ACTUAL=$(stat -c%s "$DEST" 2>/dev/null || echo 0)
        if [ "$ACTUAL" -eq "$EXP" ]; then
            echo "$(date): [SKIP] $FILE OK (size matches)" | tee -a "$LOG"
            continue
        else
            echo "$(date): [REDOWNLOAD] $FILE wrong size ($ACTUAL vs $EXP)" | tee -a "$LOG"
            rm -f "$DEST"
        fi
    fi

    echo "$(date): [START] $FILE ..." | tee -a "$LOG"
    wget --progress=dot:giga "$S3/$FILE" -O "$DEST" 2>&1 | tee -a "$LOG"

    # Verify size
    ACTUAL=$(stat -c%s "$DEST" 2>/dev/null || echo 0)
    if [ "$ACTUAL" -eq "$EXP" ]; then
        echo "$(date): [DONE] $FILE verified OK" | tee -a "$LOG"
    else
        echo "$(date): [WARN] $FILE size mismatch ($ACTUAL vs $EXP)" | tee -a "$LOG"
    fi
done

echo "$(date): All downloads complete!" | tee -a "$LOG"
