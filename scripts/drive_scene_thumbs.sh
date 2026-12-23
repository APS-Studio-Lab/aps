#!/usr/bin/env bash
# Scene thumbnails with the presenter's real face locked in, for one inbox folder (thumbs.yaml + gemini/).
# Public logs: no names or paths. Results: 02_Renders/<job>/thumbnails_scene/ in Drive.
set -euo pipefail
ROOT="gdrive:${STUDIO_ROOT:?set the STUDIO_ROOT secret to your Drive folder name}"
JOB="${1:?job folder name required}"
echo "::add-mask::$JOB"
SRC="$ROOT/01_Inbox/$JOB"
mkdir -p "inbox/$JOB" refs/cut refs/raw models
rclone copy "$SRC" "inbox/$JOB" --exclude "_*.txt" -q
rclone copy "$ROOT/00_Brand" "00_Brand" --exclude "photos/**" -q
rclone copy "$ROOT/00_Brand/photos/cutouts" refs/cut --include "*.png" -q
rclone copy "$ROOT/00_Brand/photos/raw" refs/raw -q
curl -sSfL -o models/sface.onnx \
  https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx
test "$(stat -c %s models/sface.onnx)" -gt 30000000 || { echo "STOPPED: identity model download failed"; exit 1; }
set +e
python -u -m studio_post.scene_thumbs "inbox/$JOB" --refs refs/cut --refs refs/raw \
  --out "work/$JOB" --sface models/sface.onnx > scene_thumbs.log 2>&1
code=$?
set -e
grep -E '^\[[0-9]+\]|^done|^STOPPED' scene_thumbs.log || true
rclone copy "work/$JOB" "$ROOT/02_Renders/$JOB/thumbnails_scene" -q || true
rclone copyto scene_thumbs.log "$ROOT/02_Renders/$JOB/thumbnails_scene/scene_thumbs.log" -q || true
exit $code
