#!/bin/bash
# Usage: bash tools/check_progress.sh

DATA="/home/helios/Robotics/ADAS/LaneObject/LATTSPETR/data/nuscenes"

echo "============================================"
echo "  nuScenes Camera Blobs Download Progress"
echo "============================================"

total=0
done_count=0
for i in $(seq -w 1 10); do
    FILE="v1.0-trainval${i}_blobs_camera.tgz"
    if [ -f "$DATA/$FILE" ]; then
        SIZE=$(stat -c%s "$DATA/$FILE" 2>/dev/null || echo 0)
        GB=$(awk "BEGIN{printf \"%.1f\", $SIZE/1024/1024/1024}")
        printf "  [DONE]         Part %s: %s GB\n" "$i" "$GB"
        total=$((total + SIZE))
        done_count=$((done_count + 1))
    elif [ -f "$DATA/${FILE}.part" ]; then
        SIZE=$(stat -c%s "$DATA/${FILE}.part" 2>/dev/null || echo 0)
        GB=$(awk "BEGIN{printf \"%.1f\", $SIZE/1024/1024/1024}")
        printf "  [DOWNLOADING]  Part %s: %s GB\n" "$i" "$GB"
        total=$((total + SIZE))
    else
        printf "  [PENDING]      Part %s: -\n" "$i"
    fi
done

TOTAL_GB=$(awk "BEGIN{printf \"%.1f\", $total/1024/1024/1024}")
echo "============================================"
printf "  Total: %s GB / ~165 GB  (%d/10 done)\n" "$TOTAL_GB" "$done_count"
echo ""
echo "  Last log line:"
tail -1 /home/helios/Robotics/ADAS/LaneObject/LATTSPETR/download_v2.log 2>/dev/null || tail -1 /home/helios/Robotics/ADAS/LaneObject/LATTSPETR/download.log 2>/dev/null || echo "    (no log)"
echo "============================================"
