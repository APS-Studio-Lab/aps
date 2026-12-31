"""Render a 9:16 "case file" short: the archive set behind, the presenter cut out from green screen and lit into it
(back glow, warm rim, light wrap, matched grade), paper/ink objects in front, camera punch-ins, film finish and a
synthesised sound bed (graphics/shorts/case.html; content and times from a spec JSON).

  python scripts/case_short.py spec.json source.mp4 out.mp4 [--work DIR] [--preview S] [--gfx-offset S]

Evidence is always a screenshot of the real page (Chromium opens evidence.url), never a recreation.
Fails loudly if the source, the green screen, a plate or the evidence page is missing.
"""
from __future__ import annotations

import argparse
import json, shutil
import os
import subprocess
import sys
import wave
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from studio_post.ingest import TONEMAP  # noqa: E402
from studio_post.keyer import Keyer, despill, grade  # noqa: E402
from studio_post.look import Finisher, relight  # noqa: E402
from studio_post.util import FPS, REPO, Browser  # noqa: E402

W, H = 1080, 1920
S = 1.0   # output scale over the 1080x1920 layout: 2 = a true 2160x3840 (4K) render, set by spec "out_scale"
TEMPLATE = REPO / "graphics" / "shorts" / "case.html"
SR = 48000


def die(msg: str):
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


# ---------------------------------------------------------------- source
def _probe(src: Path, k: float = 1.0, crop=None):
    """Decode size: the 1080x1920 (or 1920x1080) working frame times k. With k > 1 a 4K source keeps the detail
    that the presenter's framing would otherwise upscale. crop=(w, x0) cuts the frame to his column after scaling."""
    pr = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                    "stream=color_transfer,width,height:stream_side_data=rotation", "-of", "json",
                                    str(src)], capture_output=True, text=True).stdout or "{}")
    st = (pr.get("streams") or [{}])[0]
    tr = st.get("color_transfer", "")
    w, h = int(st.get("width", 1920)), int(st.get("height", 1080))
    rot = abs(int(float(next((d.get("rotation", 0) for d in st.get("side_data_list", []) if "rotation" in d), 0))))
    if rot in (90, 270):
        w, h = h, w
    fw, fh = (1080, 1920) if h > w else (1920, 1080)
    k = min(k, min(w, h) / min(fw, fh))                      # never upscale the source itself
    fw, fh = int(round(fw * k / 2)) * 2, int(round(fh * k / 2)) * 2
    steps = [f"fps={FPS}", f"scale={fw}:{fh}:flags=lanczos"]
    if crop:
        steps.append(f"crop={crop[0]}:{fh}:{crop[1]}:0"); fw = crop[0]
    vf = ",".join(([TONEMAP[tr]] if tr in TONEMAP else []) + steps + ["format=bgr24"])
    return fw, fh, vf


def read_segment(src: Path, start: float, dur: float, k: float = 1.0, crop=None):
    """Frames at 30 fps, tone-mapped, at 1920x1080, or 1080x1920 for a portrait (9:16) source, streamed one at a
    time (a full short does not fit in memory). Yields (fw, fh) first."""
    fw, fh, vf = _probe(src, k, crop)
    yield fw, fh
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-i", str(src), "-t", f"{dur:.3f}",
                          "-vf", vf, "-f", "rawvideo", "-"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    size = fw * fh * 3
    while True:
        buf = p.stdout.read(size)
        if len(buf) < size:
            break
        yield np.frombuffer(buf, np.uint8).reshape(fh, fw, 3)
    p.stdout.close(); p.wait()


def room_match(fg, al, back, x0, cw, W, sh, dy, m, look):
    """Pull his brightness, contrast, saturation and hue toward the room's light. The room is measured once (the
    plate band beside his head and shoulders). He is measured continuously: the montage cuts between takes lit a
    little differently, so at each cut (a jump in the picture) he is measured afresh over the take's first
    frames, then held for the rest of the take (no flicker). He stays a little brighter than the room (lift) so he reads as the subject."""
    Hb = back.shape[0]
    y0, y1 = max(0, dy + int(sh * 0.02)), min(Hb, dy + int(sh * 0.45))
    band = cv2.cvtColor((back[y0:y1] / 255).astype(np.float32), cv2.COLOR_BGR2Lab).reshape(-1, 3)
    B = band[band[:, 0] > np.percentile(band[:, 0], 35)]          # lit surfaces, not the dark gaps
    bL, ba, bb = B[:, 0].mean(), B[:, 1].mean(), B[:, 2].mean()
    bc = np.hypot(ba, bb)
    lift = float(look.get("lift", 6.0))
    state = {"s": None, "cuts": 0}

    def skin(f, a):
        k = 6
        fs = cv2.resize(f.astype(np.float32), None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA)
        As = cv2.resize(a, (fs.shape[1], fs.shape[0]), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(fs, cv2.COLOR_BGR2Lab).reshape(-1, 3)
        P = lab[(As > 0.9).reshape(-1)]
        if len(P) < 200:
            return None
        P = P[P[:, 0] > np.percentile(P[:, 0], 60)]                 # his lit skin and face, not the black shirt
        return np.array([P[:, 0].mean(), P[:, 1].mean(), P[:, 2].mean()], np.float32)

    def apply(f, a):
        # a take change is a jump in the picture, not a change of pose: compare tiny greyscale thumbnails
        th = cv2.resize(cv2.cvtColor(f.astype(np.float32), cv2.COLOR_BGR2GRAY), (36, 64), interpolation=cv2.INTER_AREA)
        prev = state.get("th"); state["th"] = th
        s0 = state["s"]
        if prev is not None and float(np.abs(th - prev).mean()) > 0.06:
            state["cuts"] += 1; state["n"] = 0                       # a new take: measure it afresh
        if state.get("n", 0) < 12:                                    # average the first 12 frames of each take, then hold
            cur = skin(f, a)
            if cur is not None:
                nn = state.get("n", 0)
                state["s"] = cur if nn == 0 or state["s"] is None else (state["s"] * nn + cur) / (nn + 1)
                state["n"] = nn + 1
        if state["s"] is None:
            return f
        pL, pa, pb = (float(v) for v in state["s"])
        T = look.get("target")
        if T:   # a benchmark look (his skin as approved in an earlier short): close the gap from this footage to it
            tL = float(T["L"])
            cs = float(np.hypot(T["a"], T["b"]) / max(1e-3, np.hypot(pa, pb)))
            rot = float(np.arctan2(T["b"], T["a"]) - np.arctan2(pb, pa))
        else:   # no benchmark: pull toward the room's own light
            tL = pL + m * ((bL + lift) - pL)
            cs = 1 - m * float(look.get("desat", 0.42))
            rot = m * float(look.get("hue", 0.6)) * (np.arctan2(bb, ba) - np.arctan2(pb, pa))
        cr, sr = np.cos(rot), np.sin(rot)
        if s0 is None:
            print(f"room match: him L{pL:.0f} a{pa:.0f} b{pb:.0f} -> " + (f"benchmark L{tL:.0f} a{T['a']:.1f} b{T['b']:.1f}" if T else
                  f"room L{bL:.0f} a{ba:.0f} b{bb:.0f}; target L{tL:.0f}") +
                  f", sat x{cs:.2f}, hue {np.degrees(rot):+.0f} deg (measured per take)", flush=True)
        L = cv2.cvtColor(f.astype(np.float32), cv2.COLOR_BGR2Lab)
        l, a_, bch = L[..., 0], L[..., 1], L[..., 2]
        l2 = tL + (l - pL) * (1 - 0.18 * m)                         # a touch flatter, like the set
        hi = np.clip((l2 - 55) / 30, 0, 1)                           # roll off the hot scalp
        l2 = l2 - hi * hi * 12 * m
        a2 = (a_ * cr - bch * sr) * cs; b2 = (a_ * sr + bch * cr) * cs
        lows = np.clip(1 - l2 / 30, 0, 1)                            # blacks take the room's brown, not neutral
        a2 = a2 + lows * m * ba * 0.5; b2 = b2 + lows * m * bb * 0.5
        out = cv2.cvtColor(np.dstack([np.clip(l2, 0, 100), a2, b2]).astype(np.float32), cv2.COLOR_Lab2BGR)
        return np.clip(out, 0, 1)
    apply.state = state
    return apply


def snap_end(src: Path, end: float, look_back: float = 0.15, look_ahead: float = 0.3) -> float:
    """Transcripts end words early. Listen around the planned end and move it to the first moment of near-silence
    (60 ms below a fifth of the speech level) just after the word. When the speaker runs straight into the next
    word (no pause), cut at the quietest point close to the planned end, never inside the next word."""
    a = max(0.0, end - 1.2)
    p = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{a:.3f}", "-i", str(src), "-t", f"{1.2 + look_ahead + 0.1:.3f}",
                        "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], capture_output=True)
    x = np.frombuffer(p.stdout, np.int16).astype(np.float32)
    if len(x) < 1600:
        return end
    hop = 160
    rms = np.sqrt(np.convolve(x ** 2, np.ones(hop * 3) / (hop * 3), "same")[::hop])  # 10 ms steps, 30 ms window
    t = a + np.arange(len(rms)) / 100
    speech = np.percentile(rms[t < end], 80)
    quiet = rms < speech * 0.2
    lo, hi = end - look_back, end + look_ahead
    for k in range(len(rms) - 6):
        if lo <= t[k] <= hi and quiet[k:k + 6].all():
            print(f"loop end: {end:.2f}s -> {t[k] + 0.03:.2f}s (pause)", flush=True)
            return float(t[k] + 0.03)
    w = (t >= end - 0.12) & (t <= end + 0.12)
    k = int(np.argmin(np.where(w, rms, np.inf)))
    print(f"loop end: {end:.2f}s -> {t[k]:.2f}s (quietest point near the end, no pause)", flush=True)
    return float(t[k])


def cut_source(src: Path, start: float, end: float, cuts: list, work: Path):
    """The source with the dropped ranges removed (picture and sound together), as one intermediate file.
    Each join gets a 12 ms audio fade so it never clicks."""
    keep, t = [], start
    for a, b in sorted(cuts):
        if a > t:
            keep.append((t, min(a, end)))
        t = max(t, b)
    if t < end:
        keep.append((t, end))
    if not keep:
        die("cuts remove the whole short")
    parts = []
    for k, (a, b) in enumerate(keep):
        d = b - a
        parts.append(f"[0:v]trim={a:.3f}:{b:.3f},setpts=PTS-STARTPTS[v{k}];"
                     f"[0:a]atrim={a:.3f}:{b:.3f},asetpts=PTS-STARTPTS,"
                     f"afade=t=in:d=0.012,afade=t=out:st={max(0, d - 0.012):.3f}:d=0.012[a{k}]")
    cat = "".join(f"[v{k}][a{k}]" for k in range(len(keep))) + f"concat=n={len(keep)}:v=1:a=1[v][a]"
    out = work / "cut_source.mp4"
    p = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-filter_complex", ";".join(parts) + ";" + cat,
                        "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "fast", "-crf", "12",
                        "-pix_fmt", "yuv420p10le", "-c:a", "aac", "-b:a", "256k", str(out)], capture_output=True, text=True)
    if p.returncode:
        die(f"could not cut the source: {p.stderr[-400:]}")
    total = sum(b - a for a, b in keep)
    print(f"source cut: {len(keep)} parts, {total:.2f}s", flush=True)
    return out, 0.0, total


def frame_at(src: Path, t: float, k: float = 1.0) -> np.ndarray:
    fw, fh, vf = _probe(src, k)
    p = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(src), "-frames:v", "1", "-vf", vf,
                        "-f", "rawvideo", "-"], capture_output=True)
    if len(p.stdout) < fw * fh * 3:
        die(f"could not read the source at {t:.1f}s: {p.stderr.decode(errors='replace')[-300:]}")
    return np.frombuffer(p.stdout[:fw * fh * 3], np.uint8).reshape(fh, fw, 3)


# ---------------------------------------------------------------- pages
def page_for(spec: dict, layer: str, work: Path, dur: float) -> Path:
    data = {k: v for k, v in spec.items() if k not in ("source", "start", "end")}
    data.update(layer=layer, seconds=dur)
    html = TEMPLATE.read_text(encoding="utf-8")
    html = html.replace("<head>", f'<head><base href="{TEMPLATE.parent.resolve().as_uri()}/">', 1)
    html = html.replace("/*DATA*/", "window.D = " + json.dumps(data, ensure_ascii=False) + ";", 1)
    out = work / f"case_{layer}.html"
    out.write_text(html, encoding="utf-8")
    return out


JOB_DIR = Path(".")


def _pdf_page(pdf: Path, needle: str) -> int:
    """The page of a PDF that carries the quoted words (the whole PDF is searched)."""
    from studio_post.inserts import _norm_words
    want = " ".join(_norm_words(needle))
    n = int(next((l.split()[-1] for l in subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout
                  .splitlines() if l.startswith("Pages:")), "1"))
    for pg in range(1, n + 1):
        txt = subprocess.run(["pdftotext", "-f", str(pg), "-l", str(pg), "-layout", str(pdf), "-"],
                             capture_output=True, text=True).stdout
        if want in " ".join(_norm_words(txt)):
            return pg
    from studio_post.util import StageError
    raise StageError(f"evidence: «{needle}» is on none of the {n} pages of {pdf.name} (a page break may split it)")


def evidence(br: Browser, ev: dict, work: Path, k: int = 0) -> None:
    """The real page: either an image of it, or the live url (with hl_text, the exact line is found and marked;
    alternates are tried in order). Never a recreation."""
    if ev.get("image") and ev.get("hl_box"):
        # an earlier capture of the real page (when the site now blocks the render machine): the same clipping
        # and marked line as a live capture, from the line's box [x, y, w, h] in that image's pixels
        from studio_post.inserts import _clip
        img = Path(ev["image"])
        if not img.is_absolute():
            img = JOB_DIR / img
        im = cv2.imread(str(img))
        if im is None:
            die(f"evidence image not readable: {ev['image']}")
        hl_time = ev.pop("hl_at", None)   # a time in the short, not the clipping's "hl_at" position
        _clip(im, [float(v) for v in ev.pop("hl_box")], ev, work, f"case{k}", im.shape[1] / float(ev.get("viewport", 1100)))
        if hl_time is not None:
            ev["hl_at"] = hl_time
        crop = cv2.imread(ev.pop("_crop"))
        ar = crop.shape[1] / crop.shape[0]
        ev["aspect"] = ar
        if ev.get("hl"):
            x, y, w, h = ev["hl"]
            ev["hl"] = [x, y / ar, w, h / ar]
        return
    if (ev.get("hl_text") or ev.get("pdf")) and not ev.get("image"):
        from studio_post.inserts import capture_page, capture_pdf
        from studio_post.util import StageError
        hl_time = ev.pop("hl_at", None)
        if ev.get("hl_pos") is not None:    # where the marked line sits in the clipping, 0 top - 1 bottom
            ev["hl_at"] = ev.pop("hl_pos")
        errs = []
        tries = [dict(ev)]
        for a in ev.get("alternates", []):
            t = dict(ev, **a)
            if "url" in a and "pdf" not in a:
                t.pop("pdf", None)          # a live page instead of the saved copy
            tries.append(t)
        for alt in tries:
            try:
                if alt.get("pdf"):          # a saved copy of the real page (browser "Save as PDF"), in the job folder
                    pdf = Path(alt["pdf"])
                    if not pdf.is_absolute() and not str(pdf).startswith("http"):
                        pdf = JOB_DIR / pdf
                        if not pdf.exists():
                            raise StageError(f"evidence: {alt['pdf']} is not in the job folder")
                    alt["pdf"] = str(pdf)
                    if "page" not in alt and alt.get("hl_text") and not str(pdf).startswith("http"):
                        alt["page"] = _pdf_page(pdf, alt["hl_text"])
                    capture_pdf(alt, work, f"case{k}")
                else:
                    capture_page(br, alt, work, f"case{k}")
                break
            except StageError as e:
                errs.append(str(e))
        else:
            die("evidence: " + " | ".join(errs))
        im = cv2.imread(alt["_crop"])
        ar = im.shape[1] / im.shape[0]
        ev.update(image=alt["image"], aspect=ar, source=alt.get("source", ev.get("source")))
        if alt.get("hl"):      # case.html wants y and h in units of the print's width
            x, y, w, h = alt["hl"]
            ev["hl"] = [x, y / ar, w, h / ar]
        if hl_time is not None:
            ev["hl_at"] = hl_time
        return
    img = ev.get("image")
    if not img:
        if not ev.get("url"):
            die("evidence needs a url (or an image of the real page)")
        page = br.browser.new_page(viewport={"width": 940, "height": 1400}, device_scale_factor=1.6)
        try:
            page.goto(ev["url"], wait_until="domcontentloaded", timeout=60000)
            page.wait_for_timeout(4000)
            img = str(work / f"evidence_full{k}.png")
            page.screenshot(path=img)
        except Exception as e:  # noqa: BLE001
            die(f"could not capture the evidence page: {e}")
        finally:
            page.close()
    if not str(img).startswith(("/", "file:", "http")) and (JOB_DIR / img).exists():
        img = str(JOB_DIR / img)
    im = cv2.imread(img)
    if im is None:
        die(f"evidence image not readable: {img}")
    if ev.get("crop"):                                   # [x0, y0, x1, y1] in screenshot pixels
        x0, y0, x1, y1 = ev["crop"]
        im = im[y0:y1, x0:x1]
    out = work / f"evidence{k}.png"
    cv2.imwrite(str(out), im)
    ev["image"] = out.resolve().as_uri()
    ev["aspect"] = im.shape[1] / im.shape[0]


def frames_of(br: Browser, html: Path, n: int, transparent: bool, t0: float = 0.0, only=None):
    page = br.browser.new_page(viewport={"width": int(round(W / S)), "height": int(round(H / S))}, device_scale_factor=S)
    page.goto(html.as_uri())
    page.wait_for_timeout(1200)
    for i in range(n):
        if only is not None and i not in only:      # stills: skip the frames nobody looks at
            yield None; continue
        page.evaluate(f"window.render({t0 + i / FPS})")
        buf = page.screenshot(type="png", omit_background=transparent)
        im = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_UNCHANGED)
        yield im if im.shape[:2] == (H, W) else cv2.resize(im, (W, H), interpolation=cv2.INTER_CUBIC)
    page.close()


# ---------------------------------------------------------------- paper objects
OBJECTS = {"tag": ("tag_manila.jpeg", cv2.ROTATE_90_CLOCKWISE), "card": ("index_card.jpeg", None),
           "scrap": ("scraps.png.jpeg", None), "folder": ("folder_manila.jpeg", None)}


def cutout(src: Path, rot, largest: bool) -> np.ndarray:
    """An object photographed on pure black -> BGRA, cropped to the object."""
    im = cv2.imread(str(src))
    if im is None:
        die(f"brand object not readable: {src.name}")
    if rot is not None:
        im = cv2.rotate(im, rot)
    lum = im.max(axis=2).astype(np.float32)
    a = np.clip((lum - 16) / 26, 0, 1)
    m = (a > 0.5).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        die(f"no object found on black in {src.name}")
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if largest:
        keep = cv2.dilate((lab == k).astype(np.uint8), np.ones((9, 9), np.uint8))
        a = a * keep
    x, y, w, h = st[k, :4] if largest else cv2.boundingRect(m)
    a = cv2.GaussianBlur(a, (0, 0), 0.8)
    out = np.dstack([im, (a * 255).astype(np.uint8)])[y:y + h, x:x + w]
    return out


def objects(work: Path) -> dict:
    found = {}
    for key, (name, rot) in OBJECTS.items():
        f = REPO / "00_Brand" / "archive" / name
        if f.exists():
            o = cutout(f, rot, largest=True)
            p = work / f"obj_{key}.png"
            cv2.imwrite(str(p), o)
            body = cv2.morphologyEx((o[..., 3] > 128).astype(np.uint8), cv2.MORPH_OPEN, np.ones((31, 31), np.uint8))
            bx, by, bw, bh = cv2.boundingRect(body)
            H0, W0 = o.shape[:2]
            found[key] = {"src": p.resolve().as_uri(), "aspect": W0 / H0,
                          "paper": [bx / W0, by / H0, (bx + bw) / W0, (by + bh) / H0]}
    return found


# ---------------------------------------------------------------- picture
WARM = np.float32([0.62, 0.84, 1.0])  # BGR tungsten
TINT = np.float32([0.78, 0.92, 1.0])  # BGR: pull the daylight-white key toward the set's bulb
AMBER = np.float32([0.82, 0.95, 1.08])  # BGR: highlights lean amber (cinematic look)
SKIN_PRE = np.float32([52, 86, 141]) / 255   # BGR before the film finish: lands on the E3 episode's skin (measured)
LOWS = np.float32([0.004, 0.012, 0.026])  # BGR: shadows lifted toward warm brown, never blue-black


def punch_at(t: float, punches: list[dict]) -> float:
    z = 1.0
    for p in punches:
        a, d, zz = p["at"], p.get("ease", 0.22), p["z"]
        until = p.get("until", 1e9)
        k = np.clip((t - a) / d, 0, 1) if p.get("snap") is None else float(t >= a)
        k = k * k * (3 - 2 * k)
        out = np.clip((t - until) / 0.3, 0, 1)
        z = max(z, 1 + (zz - 1) * k * (1 - out))
    return z


def zoom(img: np.ndarray, z: float, px: float, py: float) -> np.ndarray:
    if z <= 1.0005:
        return img
    M = np.float32([[z, 0, px - z * px], [0, z, py - z * py]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def finish(o: np.ndarray, i: int, vig: np.ndarray, A: np.ndarray | None = None, grain: float = 7.0) -> np.ndarray:
    o = o * vig[..., None]
    if grain > 0:
        # film grain on the set only: fresh noise every frame on his face reads as a rough, low-quality picture and
        # is the first thing the platforms' re-encode smears into blocks
        r = np.random.default_rng(1000 + i)
        g = r.normal(0, grain, (H // 2, W // 2)).astype(np.float32)
        g = cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)
        if A is not None:
            g = g * (1 - 0.92 * np.clip(A, 0, 1))
        o = o + g[..., None]
    # toe and shoulder: lifted blacks, soft highlights
    x = np.clip(o / 255, 0, 1)
    x = 0.035 + 0.94 * (x - 0.10 * x * (1 - x) * (2 * x - 1))
    return x * 255


# ---------------------------------------------------------------- sound
def _env(n, a, d):
    t = np.arange(n) / SR
    return np.minimum(1, t / max(a, 1e-4)) * np.exp(-t / d)


def _noise(n, seed, lo=None, hi=None):
    x = np.random.default_rng(seed).normal(0, 1, n)
    if lo or hi:
        X = np.fft.rfft(x); f = np.fft.rfftfreq(n, 1 / SR)
        if lo: X[f < lo] = 0
        if hi: X[f > hi] = 0
        x = np.fft.irfft(X, n)
    return x / (np.abs(x).max() + 1e-9)


def sfx(kind: str, seed: int) -> np.ndarray:
    if kind == "tick":
        n = int(SR * .05); t = np.arange(n) / SR
        return .5 * np.sin(2 * np.pi * 2300 * t) * _env(n, .0005, .006) + .4 * _noise(n, seed, 2000, 9000) * _env(n, .0002, .003)
    if kind == "type":
        n = int(SR * .06); t = np.arange(n) / SR
        return .6 * _noise(n, seed, 1200, 7000) * _env(n, .0003, .008) + .35 * np.sin(2 * np.pi * 180 * t) * _env(n, .001, .012)
    if kind == "pencil":
        n = int(SR * .3)
        return .35 * _noise(n, seed, 2500, 11000) * np.sin(np.linspace(0, np.pi, n)) ** .6 * (0.7 + 0.3 * np.sin(np.linspace(0, 40, n)))
    if kind == "paper":
        n = int(SR * .55)
        return .55 * _noise(n, seed, 300, 6000) * np.sin(np.linspace(0, np.pi, n)) ** 2.2
    if kind == "stamp":
        n = int(SR * .5); t = np.arange(n) / SR
        return 1.0 * np.sin(2 * np.pi * (95 - 40 * t) * t) * _env(n, .001, .09) + .6 * _noise(n, seed, 80, 2500) * _env(n, .0005, .02)
    if kind == "boom":
        n = int(SR * 2.2); t = np.arange(n) / SR
        return 1.0 * np.sin(2 * np.pi * (52 - 10 * t) * t) * _env(n, .005, .7) + .25 * _noise(n, seed, 30, 400) * _env(n, .01, .5)
    if kind == "whoosh":
        n = int(SR * .7)
        return .5 * _noise(n, seed, 400, 5000) * (np.linspace(0, 1, n) ** 3) * (1 - np.linspace(0, 1, n) ** 8)
    raise ValueError(kind)


def sound_bed(spec: dict, dur: float, out: Path) -> None:
    n = int(SR * dur) + SR
    bed = np.zeros(n)
    t = np.arange(n) / SR
    # low drone: two detuned low tones breathing, plus dark air
    bed += 0.06 * (np.sin(2 * np.pi * 55 * t) + 0.6 * np.sin(2 * np.pi * 82.6 * t + 1)) * (0.75 + 0.25 * np.sin(2 * np.pi * .13 * t))
    bed += 0.035 * _noise(n, 3, 40, 300)
    bed *= np.minimum(1, t / 1.2) * np.minimum(1, np.maximum(0, (dur - t) / 0.6))
    ev: list[tuple[float, str, float]] = []
    many = lambda one, lst: spec.get(lst) or ([spec[one]] if spec.get(one) else [])
    for g in many("big", "bigs"):
        ev.append((g["at"], "boom", .55))
    for c in many("card", "cards"):
        ev.append((c["at"], "paper", .5))
        if c.get("clock"):
            a, b = c["clock"]
            ev += [(x, "tick", .32) for x in np.arange(a, b, 0.5)]
        for l in c.get("lines", []):
            ev += [(l["at"] - .25 + k * .07, "type", .35) for k in range(3)]
            ev.append((l["at"] + .05, "pencil", .45))
        # sketches: the pen on each word, line and mark as it is drawn
        ev += [(x["at"], "pencil", .4) for x in c.get("nodes", []) + c.get("paths", []) + c.get("edges", []) + c.get("marks", []) + c.get("bars", [])]
        ev += [(x["cut_at"], "pencil", .45) for x in c.get("edges", []) if x.get("cut_at") is not None]
        if c.get("stamp"):
            ev.append((c["stamp"]["at"], "stamp", .7))
        for sk in c.get("strike", []):
            ev.append((sk["at"], "pencil", .45))
        if c.get("until") is not None:
            ev.append((c["until"] - .45, "whoosh", .4))
    for e in many("evidence", "evidences"):
        ev.append((e["at"] - .25, "whoosh", .5)); ev.append((e["at"] + .45, "paper", .55))
        if e.get("stamp"):
            ev.append((e["stamp"]["at"], "stamp", .7))
    for s in many("scrap", "scraps"):
        ev.append((s["at"], "paper", .45))
        if s.get("cross_at") is not None:
            ev += [(s["cross_at"] + k * .18, "pencil", .45) for k in range(2)]
    ev += [(x["at"], x["kind"], x.get("gain", .5)) for x in spec.get("sfx", [])]
    for i, (a, kind, g) in enumerate(ev):
        x = sfx(kind, 100 + i) * g
        s0 = int(a * SR)
        if s0 < 0 or s0 >= n:
            continue
        m = min(len(x), n - s0)
        bed[s0:s0 + m] += x[:m]
    bed = np.clip(bed[: int(SR * dur)], -1, 1)
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((bed * 32000).astype(np.int16).tobytes())


# ---------------------------------------------------------------- main
def mux(spec: dict, raw: Path, src: Path, start: float, n: int, work: Path, out: str) -> None:
    """Voice (levelled) over the sound bed, ducked under the voice, onto the finished picture: the delivery file.
    spec "audio_end" (source seconds, default the spec's end) lets the last word finish past the last rendered
    frame, and "tail_s" (default 0.4) adds a beat of silence after it; the picture holds its last frame meanwhile,
    and the fade-out only touches that silence, never the word."""
    vid = n / FPS
    a_end = float(spec.get("audio_end", start + vid)) - start
    tail = float(spec.get("tail_s", 0.4 if not spec.get("loop") else 0.0))
    total = max(vid, a_end) + tail
    bed = work / "bed.wav"
    sound_bed(spec, total, bed)
    voice_gain = float(spec.get("mix", {}).get("bed_db", -4))
    fo = 0.04 if spec.get("loop") else max(0.04, min(0.3, tail))
    hold = total - vid
    vf = f"tpad=stop_mode=clone:stop_duration={hold:.3f}" if hold > 0.001 else "null"
    p = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-ss", f"{start:.3f}", "-t", f"{a_end:.3f}",
                        "-i", str(src), "-i", str(bed),
                        "-filter_complex",
                        f"[0:v]{vf}[vo];"
                        "[1:a]aformat=sample_rates=48000:channel_layouts=mono,loudnorm=I=-15:TP=-2:LRA=9,aresample=48000,"
                        f"apad=whole_dur={total:.3f},asplit[v][vs];"
                        f"[2:a]volume={voice_gain}dB[b];"
                        "[b][vs]sidechaincompress=threshold=0.04:ratio=4:attack=20:release=350[bd];"
                        "[v][bd]amix=inputs=2:normalize=0:duration=first,loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000,"
                        f"afade=t=in:d=0.04,afade=t=out:st={total - fo:.3f}:d={fo}[a]",
                        "-map", "[vo]", "-map", "[a]",
                        # delivery encode: streams as it plays (faststart) at a bitrate players and YouTube expect
                        "-c:v", "libx264", "-preset", "slow", "-crf", "17" if S <= 1 else "15",
                        "-maxrate", "16M" if S <= 1 else "60M", "-bufsize", "32M" if S <= 1 else "120M",
                        "-profile:v", "high", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                        "-ac", "2", "-t", f"{total:.3f}", out], capture_output=True)
    if p.returncode:
        die(f"muxing failed: {p.stderr.decode(errors='replace')[-400:]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec"); ap.add_argument("source"); ap.add_argument("out")
    ap.add_argument("--work", default="work_case"); ap.add_argument("--job-dir", default="."); ap.add_argument("--preview", type=float, default=0)
    ap.add_argument("--gfx-offset", type=float, default=0, help="local look-dev only: graphics time offset")
    ap.add_argument("--stills", default="", help="look-dev: comma list of seconds to write as JPEGs instead of a video")
    ap.add_argument("--evidence-only", action="store_true", help="capture the evidence pages and stop (check sources early)")
    ap.add_argument("--part", default="", help="K/N: render only the K-th of N equal frame ranges, video only (a 4K short is "
                    "split across runners; --mux joins the parts)")
    ap.add_argument("--mux", default="", help="a video made by joining the parts: add the sound bed and the voice, and stop")
    a = ap.parse_args()
    spec = json.loads(Path(a.spec).read_text(encoding="utf-8"))
    global JOB_DIR, W, H, S
    S = float(os.environ.get("OUT_SCALE") or spec.get("out_scale", 1.0))
    W, H = int(round(1080 * S / 2)) * 2, int(round(1920 * S / 2)) * 2
    JOB_DIR = Path(a.job_dir).resolve()
    if a.evidence_only:
        work = Path(a.work).resolve(); work.mkdir(parents=True, exist_ok=True)
        outd = Path(a.out).parent; outd.mkdir(parents=True, exist_ok=True)
        evs = spec.get("evidences") or ([spec["evidence"]] if spec.get("evidence") else [])
        bad = []
        with Browser() as br:
            for k, e in enumerate(evs):
                try:
                    evidence(br, e, work, k)
                    img = e["image"].replace("file://", "")
                    shutil.copy(img, outd / f"evidence_{k + 1}.png")
                    print(f"evidence {k + 1}: ok", flush=True)
                except SystemExit as x:
                    bad.append(k + 1); print(f"evidence {k + 1}: FAILED {x}", flush=True)
        print(f"evidence pages that could not be captured: {bad}" if bad else "evidence pages captured"); return
    src = Path(a.source)
    if not src.exists():
        die(f"source not found: {src}")
    plate = REPO / "00_Brand" / "archive" / spec.get("plate", "archive_hall.jpeg")
    if not plate.exists():
        die(f"plate missing from the brand kit: {plate.name}")
    work = Path(a.work).resolve(); work.mkdir(parents=True, exist_ok=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    start, end = float(spec["start"]), float(spec["end"])
    if spec.get("loop"):          # end in the first real pause after the last word, never inside it
        end = snap_end(src, end)
    if spec.get("cuts"):          # [[a, b], ...] source seconds to drop; every other time in the spec is output time
        src, start, end = cut_source(src, start, end, spec["cuts"], work)
    dur = end - start
    if a.mux:                     # the parts are rendered: sound only
        n = int(round(dur * FPS))
        mux(spec, Path(a.mux), src, start, n, work, a.out)
        return
    clip = a.preview or dur
    n = int(round(clip * FPS))
    # every part keys with the same matte and framing: the probes always span the whole short
    probe_t = [start + x for x in np.linspace(0.2, max(0.2, clip - 0.2), 12)]
    part_t0 = 0.0
    if a.part:
        k, parts = (int(x) for x in a.part.split("/"))
        i0, i1 = (k - 1) * n // parts, k * n // parts
        part_t0, n = i0 / FPS, i1 - i0
        a.gfx_offset += part_t0
    print(f"{n} frames", flush=True)
    K = float(spec.get("presenter", {}).get("src_res", 1.25)) * S   # decode above 1080p so he is never upscaled
    probes = [frame_at(src, t, K) for t in probe_t]
    fh, fw = probes[0].shape[:2]
    samples = np.stack([cv2.resize(f, (640, 360) if fw > fh else (360, 640), interpolation=cv2.INTER_AREA)
                        for f in probes])
    try:
        keyer = Keyer(samples)
    except ValueError as e:
        die(f"green screen: {e}")
    # garbage matte: whatever sits above the top edge of the green screen (wall, stand) is cut, and the same
    # amount is cut from the bottom, so the frame is masked symmetrically
    med = np.median(samples.astype(np.float32), axis=0)
    gfrac = ((med[..., 1] - np.maximum(med[..., 0], med[..., 2])) > 25).mean(axis=1)
    rows = np.nonzero(gfrac > 0.5)[0]
    cut = 0
    if len(rows):
        cut = int(np.ceil((rows[0] + 1) / samples.shape[1] * fh)) + 4 if rows[0] > 0 else 0
    cut = int(spec.get("presenter", {}).get("matte_tb", cut))
    band = np.ones((fh, 1), np.float32)
    if cut > 0:
        band[:cut] = 0; band[fh - cut:] = 0
    print(f"garbage matte: {cut}px top and bottom", flush=True)
    acc = np.zeros((fh, fw), np.float32)
    for f in probes:
        acc = np.maximum(acc, keyer.alpha(f) * band)
    ys, xs = np.nonzero(acc > 0.5)
    if len(xs) < 1000:
        die("no presenter found in the green-screen matte")
    cx = int(np.median(xs)); top = int(np.percentile(ys, 0.5))
    pl = spec.get("presenter", {})
    head_y = int(round(float(pl.get("head_y", 780)) * S))
    # at least big enough that his body runs off the bottom of the frame
    kk = fh / 1920 if fh > fw else fh / 1080                    # how much bigger than the 1080p working frame
    scale = max(float(pl.get("scale", 1.25)) * S / kk, (H - head_y + 4) / (fh - cut - top))
    print(f"presenter scale {scale:.3f}", flush=True)
    cw = min(fw, int(round(W / scale))); x0 = int(np.clip(cx - cw // 2, 0, fw - cw))
    sh = int(round(fh * scale)); dy = head_y - int(round(top * scale))
    if dy + int(round((fh - cut) * scale)) < H:
        die("presenter does not reach the bottom of the frame: raise presenter.scale or head_y")
    face = (W / 2, head_y + 0.13 * sh)                  # punch-in centre: the eye line
    zmax = max([p["z"] for p in spec.get("punches", [])] + [1.0])
    safe_y = face[1] - (face[1] - head_y) * zmax - 24 * S     # paper never crosses the top of the head, even punched in
    spec["layout"] = {"eye_y": face[1] / S, "safe_y": safe_y / S}   # the page lays out in 1080-wide CSS px
    look = pl.get("look", {})
    gain = np.float32(look.get("gain", 0.92)); warmth = float(look.get("warmth", 0.05))
    glow, rim, wrap = float(pl.get("glow", 0.55)), float(pl.get("rim", 0.6)) * float(pl.get("rim_scale", 0.5)), float(pl.get("wrap", 0.35))

    # the bulb hangs above and a little in front: light falls off down the body and toward the sides
    gy, gx = np.mgrid[0:sh, 0:W].astype(np.float32)
    top_px = top * scale
    dist = np.sqrt(((gx - W / 2) / (W * 0.55)) ** 2 + (np.maximum(gy - top_px, 0) / (sh * 0.62)) ** 2)
    rl = float(look.get("falloff", 0.55))
    cine = float(look.get("cine", 0.0))
    amb = float(look.get("amber", 1.0))   # how far highlights lean amber (0 = neutral contrast only)
    kw = float(look.get("key_warm", 0.5)) # colour of the face key: 0 = white, 1 = full tungsten
    tint = (1 + float(look.get("tint", 1.0)) * (TINT - 1)).astype(np.float32)   # 1 = full tungsten pull, 0 = none
    key = float(look.get("key", 0.0))
    match = float(look.get("match", 0.0)); M = None     # a warm key pool on the face, from the bulb above
    kp = np.exp(-(((gx - face[0]) / (W * 0.30)) ** 2 + ((gy + dy - face[1] - 0.03 * sh) / (sh * 0.16)) ** 2)).astype(np.float32) if key else None
    shade = (1 - rl * np.clip(dist, 0, 1.4) ** 1.6 / 1.4 ** 1.6).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    vig = 1 - 0.55 * np.clip(((xx - W / 2) / (W * .62)) ** 2 + ((yy - H * .47) / (H * .62)) ** 2, 0, 1) ** 1.4

    stills = [float(x) for x in a.stills.split(",") if x]
    want = {int(round((s - a.gfx_offset) * FPS)) for s in stills}
    with Browser() as br:
        for k, e in enumerate(spec.get("evidences") or ([spec["evidence"]] if spec.get("evidence") else [])):
            evidence(br, e, work, k)
        spec["objects"] = objects(work)
        only = want if stills else None
        back = frames_of(br, page_for(spec, "back", work, dur), n, False, a.gfx_offset, only)
        front = frames_of(br, page_for(spec, "front", work, dur), n, True, a.gfx_offset, only)
        raw = work / "video.mp4"
        ff = None if stills else subprocess.Popen(
            ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS),
             "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "16" if S <= 1 else "12", "-pix_fmt", "yuv420p", str(raw)],
            stdin=subprocess.PIPE)
        src_frames = read_segment(src, start + part_t0, n / FPS + 0.5, K, (cw, x0)); next(src_frames)
        x0_full, x0 = x0, 0
        RS = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        ech = int(round(float(pl.get("edge_choke", 2)) * S))
        soften = float(os.environ.get("SOFTEN") or pl.get("soften", 0.0))
        # "episode" look: the same colour work as the episode renderer (skin target, lamp relight, soft set,
        # film finish), so shorts and episodes read as one photographed world
        ep = (os.environ.get("LOOK") or look.get("mode", "episode")) == "episode"
        if ep:
            fin = Finisher(W, H)
            dim = float(look.get("set_dim", 0.55)); bgb = float(look.get("set_blur", 3.0)) * S
            wrap, rim, glow = 0.08, 0.35, 0.45
            hw = []
            for r in range(top, min(fh, top + int(0.12 * fh))):
                xs_ = np.nonzero(acc[r] > 0.5)[0]
                if len(xs_): hw.append(xs_[-1] - xs_[0])
            fwf = float(np.percentile(hw, 90)) if hw else 0.08 * fh
            rcx, rcy = float(cx - x0_full), float(top + 0.75 * fwf)
            skin_g = None
        EK = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ech + 1, 2 * ech + 1)) if ech else None
        for i in range(n):
            fr = next(src_frames, None)
            if fr is None:
                n = i; break
            b = next(back); f = next(front)
            if stills and i not in want:
                continue
            b = b[..., :3].astype(np.float32)
            if ep:
                b = cv2.GaussianBlur(b, (0, 0), bgb)
                b = b * dim + 255 * (1 - dim) * (b / 255) ** 4   # darker room, but the bulb still burns
            al = keyer.alpha(fr, x0_full, fw) * band
            if ech:  # eat the phone's dark sharpening halo around the head and shoulders
                al = cv2.GaussianBlur(cv2.erode(al, EK), (0, 0), 0.8 * S)
            if ep:
                fg = despill(fr.astype(np.float32) / 255)
                fg = np.clip(relight(fg, al, rcx, rcy, fwf, "left"), 0, 1)
                if skin_g is None or i % 15 == 0:   # every take lands on the episode's skin tone (E3, measured)
                    y0_, y1_ = int(rcy - 0.45 * fwf), int(rcy + 0.45 * fwf)
                    x0_, x1_ = int(rcx - 0.32 * fwf), int(rcx + 0.32 * fwf)
                    reg = fg[max(0, y0_):y1_, max(0, x0_):x1_]
                    am = al[max(0, y0_):y1_, max(0, x0_):x1_] > 0.6
                    bb_, gg_, rr_ = reg[..., 0], reg[..., 1], reg[..., 2]
                    lum_ = 0.0722 * bb_ + 0.7152 * gg_ + 0.2126 * rr_
                    sk = am & (rr_ > gg_) & (gg_ > bb_) & (lum_ > 0.18) & (lum_ < 0.85)
                    if sk.sum() > 300:
                        med = np.median(reg[sk], 0)
                        g_new = np.clip(SKIN_PRE / np.maximum(med, 1e-3), 0.55, 1.8).astype(np.float32)
                        skin_g = g_new if skin_g is None else 0.8 * skin_g + 0.2 * g_new
                if skin_g is not None:
                    fg = np.clip(fg * skin_g, 0, 1)
            else:
                fg = grade(despill(fr.astype(np.float32) / 255), exposure=float(look.get("exposure", 1.05)), warmth=warmth)
            if soften:  # a diffusion-filter look, like a soft front light: smooths the phone's crunchy sharpening
                sm = cv2.ximgproc.guidedFilter(fg, fg, int(round(5 * S)), 2e-3)
                fg = fg + soften * (sm - fg)
                lum0 = fg.mean(axis=2, keepdims=True)
                fg = np.clip(fg + 0.10 * soften * (1 - lum0) ** 3, 0, 1)   # open the shadows under the eyes a little
            if not ep:
                fg = np.clip(fg * gain * (1 + 0.06 * (fg - 0.5)), 0, 1)
                fg = fg * tint                                    # tungsten: the set's colour on him too
                lum = fg.mean(axis=2, keepdims=True)
                fg = lum + (fg - lum) * float(look.get("sat", 0.85))
                if cine:                                          # filmic: deeper shadows, amber highlights, warm-brown lows
                    lum = fg.mean(axis=2, keepdims=True)
                    fg = 0.42 + (fg - 0.42) * (1 + 0.28 * cine)
                    fg = fg * (1 + cine * amb * lum * (AMBER - 1)) + cine * amb * (1 - lum) ** 2 * LOWS
                    fg = np.clip(fg, 0, 1)
                if match:                                         # sit him in the room's light: tone and colour from the set
                    if M is None:
                        M = room_match(fg, al, b, x0, cw, W, sh, dy, match, look)
                    fg = M(fg, al)
            crop = cv2.resize(fg[:, x0:x0 + cw], (W, sh), interpolation=RS) * 255
            if not ep:
                crop = crop * shade[:sh, :, None]
            if kp is not None and not ep:
                crop = crop * (1 + key * kp[:sh, :, None] * (WARM * kw + (1 - kw)))
            ac = np.clip(cv2.resize(al[:, x0:x0 + cw], (W, sh), interpolation=RS), 0, 1)
            A = np.zeros((H, W), np.float32); C = np.zeros((H, W, 3), np.float32)
            y0, y1 = max(0, dy), min(H, dy + sh)
            A[y0:y1] = ac[y0 - dy:y1 - dy]; C[y0:y1] = crop[y0 - dy:y1 - dy]
            # set lighting: warm glow on the wall behind him, shadow falling away under it
            small = cv2.resize(A, (W // 8, H // 8), interpolation=cv2.INTER_AREA)
            halo = cv2.resize(cv2.GaussianBlur(small, (0, 0), 10), (W, H))
            halo = np.clip(halo * 1.5, 0, 1)
            b = b * (1 + glow * 0.9 * halo[..., None] * WARM) + glow * 26 * halo[..., None] * WARM
            # light wrap: the blurred set bleeds onto his edges; rim: a thin warm edge light
            edge = cv2.GaussianBlur(1 - A, (0, 0), 1.6 * S)[..., None] * A[..., None]   # thin: a wide wrap blurs his outline
            bb = cv2.GaussianBlur(b, (0, 0), 12 * S)
            C = C * (1 - wrap * edge) + bb * wrap * edge
            inner = cv2.GaussianBlur(1 - A, (0, 0), 1.8 * S)[..., None] * A[..., None]
            C = C + inner * rim * 255 * WARM * (0.25 + C / 255)
            if ep:  # green-yellow spill that survives on thin edges (fingers, wrists): take its colour out
                eb = (cv2.GaussianBlur(1 - A, (0, 0), 2.5 * S) * A)[..., None] * 2.2
                lc = C.mean(axis=2, keepdims=True)
                C = C + np.clip(eb, 0, 1) * (lc * (SKIN_PRE / SKIN_PRE.mean()) - C)
            if ep:  # green bounce from the screen on bare arms turns yellow under warm light: calm those yellows
                hsv = cv2.cvtColor(np.clip(C, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
                yel = np.clip((hsv[..., 1] / 255 - 0.22) / 0.18, 0, 1) * np.clip((hsv[..., 0] - 15.5) / 2.5, 0, 1) \
                    * (hsv[..., 0] < 45) * np.clip((hsv[..., 2] / 255 - 0.35) / 0.2, 0, 1)
                yel = cv2.GaussianBlur(yel.astype(np.float32), (0, 0), 3 * S)[..., None] * A[..., None]
                lc = C.mean(axis=2, keepdims=True) * (SKIN_PRE / SKIN_PRE.mean())   # into the face's own skin colour
                C = C + 0.9 * yel * (lc - C)
            o = b * (1 - A[..., None]) + C * A[..., None]
            z = punch_at(i / FPS + a.gfx_offset, spec.get("punches", []))
            o = zoom(o, z, *face)
            if ep:
                o = fin.apply(o / 255, i) * 255
            fa = f[..., 3:4].astype(np.float32) / 255
            o = o * (1 - fa) + f[..., :3].astype(np.float32) * fa
            Az = zoom(A[..., None].repeat(3, 2), z, *face)[..., 0] if z > 1.0005 else A
            o = np.clip(o if ep else finish(o, i, vig, Az, float(os.environ.get("GRAIN") or spec.get("grain", 7.0))), 0, 255).astype(np.uint8)
            if stills:
                cv2.imwrite(str(work / f"still_{(i / FPS + a.gfx_offset):05.2f}.jpg"), o)
            else:
                ff.stdin.write(o.tobytes())
            if i % 60 == 0:
                print(f"frame {i}/{n}", flush=True)
        if ff:
            ff.stdin.close()
            if ff.wait():
                die("encoding failed")
    if M is not None:
        print(f"room match: re-measured at {M.state['cuts']} take changes", flush=True)
    if stills:
        print("stills written"); return

    if a.part:                    # one part of a split render: the video only; --mux adds the sound
        shutil.copy(raw, a.out); print("part done"); return
    mux(spec, raw, src, start, n, work, a.out)
    print("done")


if __name__ == "__main__":
    main()
