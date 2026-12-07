"""Cover candidates for a short: sharp frames where the presenter faces the camera, taken in pauses (mouth at rest).

python scripts/cover_frames.py in.mp4 out_dir [--keep 6] [--step 0.5] [--spacing 4]

Writes out_dir/cand_<n>_<t>.jpg at full resolution (untouched frames of the real video) and out_dir/sheet.jpg,
a numbered contact sheet with timestamps, for a human to pick from. Stops loudly if no face is ever found.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np


def probe(video: Path) -> tuple[int, int, float]:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:format=duration",
        "-of", "default=nw=1", str(video)], text=True)
    kv = dict(line.split("=", 1) for line in out.strip().splitlines() if "=" in line)
    return int(kv["width"]), int(kv["height"]), float(kv["duration"])


def frames(video: Path, step: float, w: int, h: int):
    sw = 540
    sh = int(round(h * sw / w / 2) * 2)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"fps={1/step},scale={sw}:{sh}",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    n, size = 0, sw * sh * 3
    while True:
        buf = p.stdout.read(size)
        if len(buf) < size:
            break
        yield n * step, np.frombuffer(buf, np.uint8).reshape(sh, sw, 3)
        n += 1
    p.wait()


def quiet_times(video: Path, step: float) -> np.ndarray:
    """Per sample: True when the voice is near the room tone, so the mouth is at rest."""
    rate = 16000
    pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", str(rate),
                          "-f", "s16le", "-"], capture_output=True, check=True).stdout
    x = np.frombuffer(pcm, np.int16).astype(np.float64)
    hop, win = int(rate * step), int(rate * 0.12)
    db = np.array([20 * np.log10(np.sqrt(np.mean(x[max(0, i * hop - win):i * hop + win] ** 2)) + 1e-9)
                   for i in range(len(x) // hop)])
    return db < np.percentile(db, 10) + 9


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--keep", type=int, default=6)
    ap.add_argument("--step", type=float, default=0.5)
    ap.add_argument("--spacing", type=float, default=4.0)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)

    model = Path(__file__).resolve().parent.parent / "studio_post" / "face_detection_yunet_2023mar.onnx"
    w, h, dur = probe(a.video)
    quiet = quiet_times(a.video, a.step)
    det = None
    cands = []
    for i, (t, f) in enumerate(frames(a.video, a.step, w, h)):
        if det is None:
            det = cv2.FaceDetectorYN.create(str(model), "", (f.shape[1], f.shape[0]), 0.7)
        if t < 0.5 or t > dur - 6:  # skip the very first frame and the outro card
            continue
        _, fs = det.detect(f)
        if fs is None or len(fs) != 1:  # one presenter on screen, nothing else
            continue
        fc = fs[0]
        x, y, fw, fh = fc[:4]
        (rex, rey), (lex, ley), (nx, ny) = fc[4:6], fc[6:8], fc[8:10]
        eye_d = max(abs(lex - rex), 1)
        eye_y, mouth_y = (rey + ley) / 2, (fc[11] + fc[13]) / 2
        pitch = (ny - eye_y) / max(1.0, mouth_y - eye_y)
        if pitch > 0.62 or fc[14] < 0.85 or fw < f.shape[1] * 0.12:  # looking down, unsure, or too small
            continue
        frontal = 1 - min(1, abs((nx - (rex + lex) / 2) / eye_d) * 1.6) - min(1, abs(ley - rey) / eye_d)
        crop = cv2.cvtColor(f[int(max(y, 0)):int(y + fh), int(max(x, 0)):int(x + fw)], cv2.COLOR_BGR2GRAY)
        if crop.size == 0:
            continue
        sharp = cv2.Laplacian(crop, cv2.CV_64F).var()
        rest = bool(i < len(quiet) and quiet[i])
        cands.append([sharp, max(frontal, 0), rest, t])
    if cands:
        top = np.percentile([c[0] for c in cands], 90) + 1e-6
        cands = [(0.55 * min(c[0] / top, 1.2) + 0.45 * c[1] + (0.6 if c[2] else 0), c[3]) for c in cands]
    if not cands:
        sys.exit("no frame with the presenter's face found")

    picks = []
    for s, t in sorted(cands, reverse=True):
        if all(abs(t - p) >= a.spacing for _, p in picks):
            picks.append((s, t))
        if len(picks) == a.keep:
            break
    picks.sort(key=lambda p: p[1])

    tiles = []
    for i, (_, t) in enumerate(picks, 1):
        jpg = a.out / f"cand_{i}_{t:06.2f}.jpg"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", str(a.video), "-frames:v", "1",
                        "-q:v", "1", str(jpg)], check=True)
        im = cv2.imread(str(jpg))
        tw = 360
        tile = cv2.resize(im, (tw, int(im.shape[0] * tw / im.shape[1])))
        cv2.rectangle(tile, (0, 0), (150, 44), (0, 0, 0), -1)
        cv2.putText(tile, f"{i}  {t:.1f}s", (8, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        tiles.append(tile)
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]
    cv2.imwrite(str(a.out / "sheet.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"{len(cands)} face frames, {len(picks)} kept")


if __name__ == "__main__":
    main()
