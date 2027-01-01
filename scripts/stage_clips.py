"""The chosen pieces of the source: sound (48 kHz wav), presenter clips (full size, near lossless) and single frames.

spec: "voice": {name: [from, to]}, "clips": {name: [from, to]}, "faces": {name: seconds}
"""
import json, subprocess, sys
from pathlib import Path

spec, src, out = json.load(open(sys.argv[1])), sys.argv[2], Path(sys.argv[3])
ff = lambda *a: subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, a)], check=True)
out.mkdir(exist_ok=True)
for n, (a, b) in spec.get("voice", {}).items():     # a little air on both sides; the mix cuts exactly
    ff("-ss", a - .25, "-to", b + .25, "-i", src, "-vn", "-ac", 1, "-ar", 48000, "-c:a", "pcm_s24le", out / f"v_{n}.wav")
for n, (a, b) in spec.get("clips", {}).items():
    ff("-ss", a, "-to", b, "-i", src, "-an", "-c:v", "libx264", "-crf", 8, "-preset", "fast", "-pix_fmt", "yuv420p", out / f"c_{n}.mp4")
for n, t in spec.get("faces", {}).items():
    ff("-ss", t, "-i", src, "-frames:v", 1, "-q:v", 1, "-pix_fmt", "yuvj444p", out / f"s_{n}.jpg")
# evenly spread frames, to model the green screen
dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", src], check=True, capture_output=True, text=True).stdout)
for i in range(12):
    ff("-ss", dur * (i + .5) / 12, "-i", src, "-frames:v", 1, "-vf", "scale=640:360:flags=area", out / f"g_{i:02d}.png")
