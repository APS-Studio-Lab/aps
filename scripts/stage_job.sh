#!/usr/bin/env bash
# One machine's work for the stage short (see .github/workflows/stage_short.yml). Output goes to the log only.
set -euo pipefail
IN="gdrive:$STUDIO_ROOT/01_Inbox/$J"; OUT="gdrive:$STUDIO_ROOT/02_Renders/$J"
rclone copy "$IN" jobin -q; mkdir -p src out
val() { python3 -c "import json,sys;print(json.load(open('jobin/spec.json'))[sys.argv[1]])" "$1"; }
fetch() { mkdir -p "$2"; rclone backend copyid gdrive: "$1" "$2/" -q; }
case "$M" in
  scan)
    fetch "$(val source_id)" src; F="$(ls src/* | head -1)"
    ffprobe -v error -show_entries stream=codec_name,width,height,r_frame_rate,duration,color_transfer -of compact "$F"
    [ "$FR" = "words" ] ||     ffmpeg -v error -y -i "$F" -vn -ac 1 -ar 48000 -c:a aac -b:a 96k out/voice.m4a
    [ "$FR" = "words" ] ||     ffmpeg -v error -y -i "$F" -vf "scale=-2:360,fps=15" -an -c:v libx264 -crf 30 -preset medium out/proxy.mp4
    rclone copy out "$OUT/source" -q
    python3 scripts/stage_words.py "$F" out/words.json "$(val spans)"
    rclone copy out "$OUT/source" -q ;;
  clips)
    fetch "$(val source_id)" src; F="$(ls src/* | head -1)"
    python3 scripts/stage_clips.py jobin/spec.json "$F" out
    rclone copy out "$OUT/source" -q ;;
  render)
    python3 scripts/stage_render.py --shots "$SH" --frames "$FR" --part "$K/$N" --out out
    rclone copy out "$OUT/frames" -q ;;
  comp)
    rclone copy "$OUT/source" source -q; rclone copy "$OUT/frames" frames -q
    fetch "$(val music_id)" music
    python3 scripts/stage_comp.py jobin/spec.json --shots "$SH" --tag "$O" --out out
    rclone copy out "$OUT/$O" -q ;;
  *) echo "unknown mode"; exit 1 ;;
esac
