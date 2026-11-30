"""Render a 9:16 "split" short: graphics layer behind, the presenter cut out from green screen with a white
sticker outline, graphics layer in front (graphics/shorts/split.html, content and times from a spec JSON).

  python scripts/split_short.py spec.json source.mp4 out.mp4 [--work DIR] [--preview SECONDS]

spec: {"start": s, "end": s, "evidence": {"url": ..., "source": ...} | {"image": path, ...}, ...template fields}
Evidence is always a screenshot of the real page (taken here by Chromium from evidence.url), never a recreation.
Fails loudly if the source, the green screen or the evidence page is missing.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from studio_post.ingest import TONEMAP  # noqa: E402
from studio_post.keyer import Keyer, despill, grade  # noqa: E402
from studio_post.util import FPS, REPO, Browser  # noqa: E402

W, H = 1080, 1920
TEMPLATE = REPO / "graphics" / "shorts" / "split.html"


def die(msg: str):
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def probe_transfer(src: Path) -> str:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=color_transfer",
                          "-of", "csv=p=0", str(src)], capture_output=True, text=True).stdout.strip()
    return out


def read_segment(src: Path, start: float, dur: float) -> np.ndarray:
    chain = [TONEMAP[t] for t in [probe_transfer(src)] if t in TONEMAP]
    vf = ",".join(chain + [f"fps={FPS}", "scale=1920:1080:flags=lanczos", "format=bgr24"])
    p = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-i", str(src), "-t", f"{dur:.3f}",
                        "-vf", vf, "-f", "rawvideo", "-"], capture_output=True)
    if p.returncode:
        die(f"could not read the source: {p.stderr.decode(errors='replace')[-300:]}")
    fr = np.frombuffer(p.stdout, np.uint8)
    n = fr.size // (1920 * 1080 * 3)
    if n == 0:
        die("no frames in the requested window")
    return fr[: n * 1920 * 1080 * 3].reshape(n, 1080, 1920, 3)


def page_for(spec: dict, layer: str, work: Path) -> Path:
    data = {k: v for k, v in spec.items() if k not in ("start", "end", "evidence")}
    if spec.get("evidence"):
        data["evidence"] = {**spec["evidence"], "image": Path(spec["evidence"]["image"]).resolve().as_uri()}
    data["layer"] = layer
    html = TEMPLATE.read_text(encoding="utf-8")
    html = html.replace("<head>", f'<head><base href="{TEMPLATE.parent.resolve().as_uri()}/">', 1)
    html = html.replace("/*DATA*/", "window.D = " + json.dumps(data, ensure_ascii=False) + ";", 1)
    out = work / f"split_{layer}.html"
    out.write_text(html, encoding="utf-8")
    return out


def screenshot_evidence(br: Browser, ev: dict, work: Path) -> None:
    if ev.get("image"):
        if not Path(ev["image"]).exists():
            die(f"evidence image not found: {ev['image']}")
        return
    if not ev.get("url"):
        die("evidence needs a url (or an image of the real page)")
    page = br.browser.new_page(viewport={"width": 940, "height": 1400}, device_scale_factor=1.6)
    try:
        page.goto(ev["url"], wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(4000)
        for sel in ev.get("dismiss", []):          # cookie / newsletter banners, if any
            try:
                page.click(sel, timeout=1500)
            except Exception:
                pass
        if ev.get("scroll_to"):
            page.evaluate(f"window.scrollTo(0,{int(ev['scroll_to'])})")
            page.wait_for_timeout(800)
        out = work / "evidence.png"
        page.screenshot(path=str(out))
    except Exception as e:  # noqa: BLE001
        die(f"could not capture the evidence page: {e}")
    finally:
        page.close()
    ev["image"] = str(out)


def frames_of(br: Browser, html: Path, n: int, transparent: bool, t0: float = 0.0):
    page = br.browser.new_page(viewport={"width": W, "height": H})
    page.goto(html.as_uri())
    page.wait_for_timeout(900)
    for i in range(n):
        page.evaluate(f"window.render({t0 + i / FPS})")
        buf = page.screenshot(type="png", omit_background=transparent)
        yield cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_UNCHANGED)
    page.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec"); ap.add_argument("source"); ap.add_argument("out")
    ap.add_argument("--work", default="work_split"); ap.add_argument("--preview", type=float, default=0)
    ap.add_argument("--gfx-offset", type=float, default=0, help="local look-dev only: graphics time offset")
    a = ap.parse_args()
    spec = json.loads(Path(a.spec).read_text(encoding="utf-8"))
    src = Path(a.source)
    if not src.exists():
        die(f"source not found: {src}")
    work = Path(a.work).resolve(); work.mkdir(parents=True, exist_ok=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    start, end = float(spec["start"]), float(spec["end"])
    dur = end - start if not a.preview else a.preview
    frames = read_segment(src, start, dur)
    n = len(frames)
    print(f"{n} frames")

    samples = np.stack([cv2.resize(frames[i], (640, 360), interpolation=cv2.INTER_AREA)
                        for i in np.linspace(0, n - 1, min(n, 12)).astype(int)])
    try:
        keyer = Keyer(samples)
    except ValueError as e:
        die(f"green screen: {e}")

    # presenter placement: fixed crop for the whole clip (no jumping), from the matte of a few frames
    acc = np.zeros((1080, 1920), np.float32)
    for i in np.linspace(0, n - 1, min(n, 10)).astype(int):
        acc = np.maximum(acc, keyer.alpha(frames[i]))
    ys, xs = np.nonzero(acc > 0.5)
    if len(xs) < 1000:
        die("no presenter found in the green-screen matte")
    cx = int(np.median(xs)); top = int(np.percentile(ys, 0.5))
    pl = spec.get("presenter", {})
    scale = float(pl.get("scale", 1.0))
    head_y = int(pl.get("head_y", 900))               # where the top of the head lands in the 1080x1920 frame
    cw = int(round(W / scale))                         # crop width in source pixels
    x0 = int(np.clip(cx - cw // 2, 0, 1920 - cw))
    ring = int(pl.get("outline", 12))
    k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring + 1, 2 * ring + 1))

    with Browser() as br:
        if spec.get("evidence"):
            screenshot_evidence(br, spec["evidence"], work)
        back = frames_of(br, page_for(spec, "back", work), n, False, a.gfx_offset)
        front = frames_of(br, page_for(spec, "front", work), n, True, a.gfx_offset)
        raw = work / "video.mp4"
        ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                               "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "16",
                               "-pix_fmt", "yuv420p", str(raw)], stdin=subprocess.PIPE)
        for i in range(n):
            fr = frames[i]
            al = keyer.alpha(fr)
            fg = grade(despill(fr.astype(np.float32) / 255), exposure=float(pl.get('exposure', 1.1))) * 255
            crop = fg[:, x0:x0 + cw]; ac = al[:, x0:x0 + cw]
            sh = int(round(1080 * scale))
            crop = cv2.resize(crop, (W, sh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
            ac = cv2.resize(ac, (W, sh), interpolation=cv2.INTER_LINEAR)
            dy = head_y - int(round(top * scale))
            canvas_a = np.zeros((H, W), np.float32); canvas_c = np.zeros((H, W, 3), np.float32)
            y0, y1 = max(0, dy), min(H, dy + sh)
            canvas_a[y0:y1] = ac[y0 - dy:y1 - dy]; canvas_c[y0:y1] = crop[y0 - dy:y1 - dy]
            # anything cut by the bottom of the frame stays solid down to the edge
            if dy + sh < H:
                die(f"presenter does not reach the bottom of the frame: raise presenter.scale or head_y")
            outer = cv2.dilate((canvas_a > 0.5).astype(np.uint8), k_ring).astype(np.float32)
            outer = cv2.GaussianBlur(outer, (0, 0), 1.2)
            shadow = cv2.GaussianBlur(outer, (0, 0), 22) * 0.55
            b = next(back)[..., :3].astype(np.float32)
            b *= 1 - np.roll(shadow, 14, axis=0)[..., None]
            b = b * (1 - outer[..., None]) + 255 * outer[..., None]
            b = b * (1 - canvas_a[..., None]) + canvas_c * canvas_a[..., None]
            f = next(front).astype(np.float32)
            fa = f[..., 3:4] / 255
            o = b * (1 - fa) + f[..., :3] * fa
            ff.stdin.write(np.clip(o, 0, 255).astype(np.uint8).tobytes())
            if i % 60 == 0:
                print(f"frame {i}/{n}", flush=True)
        ff.stdin.close()
        if ff.wait():
            die("encoding failed")

    p = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-ss", f"{start:.3f}", "-t", f"{n / FPS:.3f}",
                        "-i", str(src), "-map", "0:v", "-map", "1:a",
                        "-af", "loudnorm=I=-14:TP=-1.5:LRA=11,afade=t=in:d=0.05,"
                               f"afade=t=out:st={n / FPS - 0.25:.3f}:d=0.25",
                        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest", a.out],
                       capture_output=True)
    if p.returncode:
        die(f"muxing failed: {p.stderr.decode(errors='replace')[-300:]}")
    print("done")


if __name__ == "__main__":
    main()
