"""Archive inserts: fill an insert template with its data and render it to 16:9 and 9:16 clips.

Templates live in graphics/inserts/<type>.html and read their content from window.D. Plates come from the
brand kit (00_Brand/archive/*), which the render farm downloads from Drive before every job.
"""
from __future__ import annotations

import json
from pathlib import Path

from .util import REPO, StageError, vertical_on

TEMPLATES = REPO / "graphics" / "inserts"
PLATES = REPO / "00_Brand" / "archive"
TYPES = {p.stem for p in TEMPLATES.glob("*.html") if not p.stem.startswith("_")}

REQUIRED = {
    "definition": ["term", "definition"],
    "quote": ["quote", "who", "source"],
    "evidence": ["image", "source"],
    "namecard": ["name", "role"],
    "chapter": ["number", "title"],
    "explainer": ["diagram"],
}


def _page(kind: str, data: dict, work: Path, tag: str) -> Path:
    if kind not in TYPES:
        raise StageError(f"unknown insert type '{kind}' (have: {', '.join(sorted(TYPES))})")
    missing = [k for k in REQUIRED.get(kind, []) if not data.get(k)]
    if missing:
        raise StageError(f"insert '{kind}' is missing: {', '.join(missing)}")
    if not PLATES.exists():
        raise StageError(f"archive plates not found at {PLATES} (Drive: 00_Brand/archive)")
    html = (TEMPLATES / f"{kind}.html").read_text(encoding="utf-8")
    html = html.replace("<head>", f'<head><base href="{TEMPLATES.resolve().as_uri()}/">', 1)
    html = html.replace("/*DATA*/", "window.D = " + json.dumps(data, ensure_ascii=False) + ";", 1)
    out = work / f"insert_{tag}.html"
    out.write_text(html, encoding="utf-8")
    return out


# Surfaces measured in the archive plates (1376 x 768 px). Print lands inside region (u0, u1, v0, v1).
BOOK_TOP = [[826, 186], [850, 176], [905, 174], [1010, 197], [1110, 224], [1212, 252]]
BOOK_BOT = [[592, 474], [650, 487], [750, 508], [850, 530], [960, 556], [1075, 584]]
# book_open_flat.jpeg (overhead, near-flat): the right-hand page
FLAT_TOP = [[698, 90], [905, 89], [1112, 88]]
FLAT_BOT = [[698, 675], [905, 675], [1115, 674]]
PRESS_L = [[470, 378], [440, 430], [405, 490], [350, 580], [300, 670], [250, 768]]
PRESS_R = [[1040, 420], [1020, 470], [1003, 530], [990, 600], [970, 680], [948, 768]]
FONTS_URI = (REPO / "brand" / "fonts").resolve().as_uri()


def _type_png(browser, body: str, w: int, h: int, out: Path):
    """Set Arabic type with Chromium onto a transparent canvas (black ink); returns RGBA array."""
    import cv2
    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>
    @font-face{{font-family:Amiri;src:url({FONTS_URI}/Amiri-Bold.ttf);font-weight:700}}
    @font-face{{font-family:AmiriR;src:url({FONTS_URI}/Amiri-Regular.ttf)}}
    html,body{{margin:0;background:transparent;width:{w}px;height:{h}px;overflow:hidden}}
    #c{{width:{w}px;height:{h}px;display:flex;flex-direction:column;align-items:center;justify-content:center;
       direction:rtl;color:#000;padding:0 6%;box-sizing:border-box;text-align:center}}
    </style></head><body><div id="c">{body}</div></body></html>"""
    browser.render_html(html, out, w, h, transparent=True)
    return cv2.imread(str(out), cv2.IMREAD_UNCHANGED)


def _bake(browser, kind: str, data: dict, work: Path, tag: str, vertical: bool) -> str:
    """Print the insert's type/logo into its plate (old ink on old paper). Returns the baked plate's URI."""
    import cv2
    import numpy as np
    from . import printplate
    o = "v" if vertical else "h"
    if kind == "chapter":
        sub = f'<div style="font:100px/1.5 AmiriR;margin-top:44px">{data["subtitle"]}</div>' if data.get("subtitle") else ""
        body = (f'<div style="font:116px Amiri">{data.get("kicker", "الفصل")}</div>'
                f'<div style="font:700 500px/1 Amiri">{data["number"]}</div>'
                f'<div style="width:62%;height:10px;background:#000;margin-top:52px"></div>'
                f'<div style="font:700 {176 if vertical else 224}px/1.28 Amiri;margin-top:60px">{data["title"]}</div>{sub}')
        art = _type_png(browser, body, 2000, 1640, work / f"type_{tag}_{o}.png")
        region = (0.40, 0.94, 0.12, 0.86) if vertical else (0.13, 0.90, 0.10, 0.86)
        P = printplate.surface("rows", BOOK_TOP, BOOK_BOT, region)
        plate = PLATES / "bound_volume.jpeg"
    else:  # ident: the logo and the episode line on the press sheet
        logo_path = Path(data["logo"].replace("file://", "")) if str(data.get("logo", "")).startswith("file://") else None
        if not logo_path or not logo_path.exists():
            raise StageError("ident needs the brand kit logo (00_Brand/logo.png)")
        logo = cv2.imread(str(logo_path), cv2.IMREAD_UNCHANGED)
        if logo is None or logo.shape[2] != 4:
            raise StageError(f"logo must be a PNG with transparency: {logo_path}")
        cw, ch = 2000, 1500
        art = np.zeros((ch, cw, 4), np.uint8)
        lw = int(cw * .56); lh = int(logo.shape[0] * lw / logo.shape[1])
        if lh > ch - 300:
            lh = ch - 300; lw = int(logo.shape[1] * lh / logo.shape[0])
        lg = cv2.resize(logo, (lw, lh), interpolation=cv2.INTER_AREA)
        y, x = max(0, (ch - lh - 280) // 2), (cw - lw) // 2
        art[y:y + lh, x:x + lw, 3] = lg[..., 3]
        if data.get("episode"):
            ep = _type_png(browser, f'<div style="font:700 128px Amiri">{data["episode"]}</div>', cw, 260,
                           work / f"type_{tag}_{o}.png")
            y2 = min(y + lh + 20, ch - 260)
            art[y2:y2 + 260, :, 3] = np.maximum(art[y2:y2 + 260, :, 3], ep[..., 3])
        P = printplate.surface("cols", PRESS_L, PRESS_R, (0.17, 0.83, 0.10, 0.66), v_gamma=1.18)
        plate = PLATES / "press_rollers.jpeg"
    out = printplate.bake(plate, art, P, work / f"baked_{tag}_{o}.jpg")
    return out.resolve().as_uri()


def _over_video(bg: Path, layer: Path, out: Path, w: int, h: int, seconds: float, soft: float = 2.0,
                shift: float = 0.0, start: float = 0.0) -> Path:
    """Composite a transparent motion layer over a moving clip (looped if short, cover-cropped, 30 fps)."""
    import subprocess
    from .util import FPS
    # shift < 0 moves the clip left (shift > 0 right), leaving dark room on the other side for the type;
    # the seam is hidden under a feathered black gradient
    sx = int(round(abs(shift) * w))
    move, extra, grad_in = "", [], ""
    if sx:
        import cv2
        import numpy as np
        move = f",pad={w + sx}:{h}:{0 if shift < 0 else sx}:0:black,crop={w}:{h}:{sx if shift < 0 else 0}:0"
        x = np.arange(w, dtype=np.float32)
        seam = w - sx if shift < 0 else sx
        d = (x - seam) if shift < 0 else (seam - x)          # > 0 on the empty side
        a_ = np.clip((d + sx * 0.45) / (sx * 0.6), 0, 1)      # feather starts inside the clip
        g = np.zeros((h, w, 4), np.uint8)
        g[..., 3] = (a_ * 255).astype(np.uint8)[None, :]
        gp = out.with_suffix(".grad.png")
        cv2.imwrite(str(gp), g)
        extra = ["-i", str(gp)]
        grad_in = "[b0][2:v]overlay=0:0[b];"
    vf = (f"[0:v]fps={FPS},scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h},"
          f"setsar=1,gblur=sigma={soft:.1f},eq=saturation=0.92{move},format=rgb24[{'b0' if sx else 'b'}];"
          f"{grad_in}[b][1:v]overlay=0:0:format=auto,format=yuv420p[o]")
    p = subprocess.run(["ffmpeg", "-v", "error", "-y", "-stream_loop", "-1", "-ss", f"{start:.3f}", "-i", str(bg), "-i", str(layer)] + extra +
                       ["-filter_complex", vf, "-map", "[o]", "-t", f"{seconds:.3f}", "-an",
                        "-c:v", "libx264", "-preset", "medium", "-crf", "14", str(out)], capture_output=True)
    if p.returncode:
        raise StageError(f"compositing over {bg.name} failed: {p.stderr.decode(errors='replace')[-400:]}")
    return out


def capture_page(browser, data: dict, work: Path, tag: str) -> None:
    """Evidence from the live page: open data['url'], find data['hl_text'] on it, crop the real page around that line
    and mark it. Fails loudly if the page or the line is not there: evidence is never recreated."""
    import cv2
    url, needle = data.get("url"), data.get("hl_text")
    if not url:
        raise StageError("evidence needs 'image' (a screenshot of the real page) or 'url'")
    vw = int(data.get("viewport", 1100))
    page = browser.browser.new_page(viewport={"width": vw, "height": 1400}, device_scale_factor=1.5,
                                    user_agent="Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
                                               "Chrome/124.0 Safari/537.36")
    try:
        page.goto(url, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(int(data.get("wait_ms", 4000)))
        if data.get("dismiss"):   # the page's own button that declines its cookie notice, by its text
            page.get_by_text(data["dismiss"], exact=True).first.click(timeout=8000)
            page.wait_for_timeout(1500)
        box = None
        if needle:   # the exact words, not their whole paragraph
            b = page.evaluate("""(n) => {
              const norm = (x) => x.replace(/\\s+/g, ' ');
              const w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
              for (let t = w.nextNode(); t; t = w.nextNode()) {
                const i = norm(t.data).indexOf(n);
                if (i < 0 || !t.parentElement || !t.parentElement.offsetParent) continue;
                t.parentElement.scrollIntoView({block: 'center'});
                const r = document.createRange(); r.setStart(t, i); r.setEnd(t, Math.min(t.length, i + n.length));
                const q = r.getBoundingClientRect();
                return {x: q.x, y: q.y + scrollY, w: q.width, h: q.height};
              }
              return null; }""", needle)
            if not b:
                title = (page.title() or "")[:80]
                raise StageError(f"evidence: the line to highlight is not on the page ({len(needle)} chars; page title: {title!r})")
            box = (b["x"], b["y"], b["w"], b["h"])
        shot = work / f"evidence_{tag}_full.png"
        page.screenshot(path=str(shot), full_page=True)
    except StageError:
        raise
    except Exception as e:  # noqa: BLE001
        raise StageError(f"evidence: could not capture the page ({type(e).__name__})") from e
    finally:
        page.close()
    im = cv2.imread(str(shot))
    if im is None:
        raise StageError("evidence: page capture is not readable")
    k = im.shape[1] / vw                                   # css px -> image px
    _clip(im, [v * k for v in box] if box else None, data, work, tag, k)


def _clip(im, box, data: dict, work: Path, tag: str, k: float = 1.0) -> None:
    """Cut the clipping around the evidence line (box in image px) and set image, aspect and hl."""
    import cv2
    ar = float(data.get("page_aspect", 1.1 if box else 0.78))   # width / height of the clipping
    cx = data.get("crop_x")
    if cx:
        x0, x1 = int(cx[0] * k), int(cx[1] * k)
    elif box:   # a column around the marked line: big enough to read, no sidebars or ads
        cw0 = min(im.shape[1], int(float(data.get("clip_w", 720)) * k), max(int(box[2] * 1.25), 1))
        cw0 = max(cw0, min(im.shape[1], int(float(data.get("clip_w", 720)) * k)))
        mid = box[0] + box[2] / 2
        x0 = int(max(0, min(im.shape[1] - cw0, mid - cw0 / 2))); x1 = x0 + cw0
    else:
        x0, x1 = 0, im.shape[1]
    cw = x1 - x0; ch = min(int(cw / ar), im.shape[0])
    if box:
        cy = box[1] + box[3] / 2
        y0 = int(max(0, min(im.shape[0] - ch, cy - ch * float(data.get("hl_at", 0.4)))))
    else:
        y0 = int(data.get("crop_y", 0) * k)
    crop = im[y0:y0 + ch, x0:x1]
    out = work / f"evidence_{tag}.png"
    cv2.imwrite(str(out), crop)
    data["image"] = out.resolve().as_uri()
    data["_crop"] = str(out)
    data["aspect"] = (crop.shape[1] / crop.shape[0]) * 0.82 / 0.90   # print area is 90% x 82% of the sheet
    if box:
        pad = 6 * k
        data["hl"] = [max(0, (box[0] - pad - x0) / crop.shape[1]), max(0, (box[1] - pad - y0) / crop.shape[0]),
                      min(1, (box[2] + 2 * pad) / crop.shape[1]), min(1, (box[3] + 2 * pad) / crop.shape[0])]


def _norm_words(t: str) -> list[str]:
    import re
    return [w.strip(".") for w in re.sub(r"[^\w$%.]+", " ", t.lower().replace("\u2019", "'")).split() if w.strip(".")]


def capture_pdf(data: dict, work: Path, tag: str) -> None:
    """Evidence from a paper or report: render the real PDF page and find the quoted words on it (poppler)."""
    import re
    import shutil
    import subprocess
    import urllib.request
    import cv2
    src = str(data["pdf"])
    pdf = work / f"evidence_{tag}.pdf"
    if src.startswith("http"):
        try:
            req = urllib.request.Request(src, headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)"})
            with urllib.request.urlopen(req, timeout=60) as r:
                pdf.write_bytes(r.read())
        except Exception as e:  # noqa: BLE001
            raise StageError(f"evidence: could not download the PDF ({type(e).__name__})") from e
    else:
        shutil.copyfile(src, pdf)
    if pdf.read_bytes()[:4] != b"%PDF":
        raise StageError("evidence: the pdf source is not a PDF (a paywall or login page?)")
    page, dpi = int(data.get("page", 1)), int(data.get("dpi", 170))
    if not shutil.which("pdftoppm"):
        raise StageError("evidence: poppler (pdftoppm, pdftotext) is not installed")
    base = work / f"evidence_{tag}_page"
    subprocess.run(["pdftoppm", "-f", str(page), "-l", str(page), "-r", str(dpi), "-png", "-singlefile", str(pdf), str(base)],
                   check=True, capture_output=True)
    im = cv2.imread(str(base) + ".png")
    if im is None:
        raise StageError(f"evidence: page {page} of the PDF did not render")
    box = None
    if data.get("hl_text"):
        bb = work / f"evidence_{tag}_bbox.html"
        subprocess.run(["pdftotext", "-f", str(page), "-l", str(page), "-bbox", str(pdf), str(bb)], check=True, capture_output=True)
        words = [(float(a), float(b), float(c), float(d), w) for a, b, c, d, w in
                 re.findall(r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">(.*?)</word>',
                            bb.read_text(encoding="utf-8", errors="ignore"))]
        toks, owner = [], []   # a PDF word like "4,685.7" normalises to several tokens; keep each token's word
        for i, w in enumerate(words):
            for t in (_norm_words(w[4]) or [""]):
                toks.append(t); owner.append(i)
        want = _norm_words(data["hl_text"])
        hit = next((i for i in range(len(toks) - len(want) + 1) if toks[i:i + len(want)] == want), None)
        if hit is None:
            raise StageError(f"evidence: the line to highlight is not on page {page} of the PDF")
        ws = words[owner[hit]:owner[hit + len(want) - 1] + 1]
        sc = dpi / 72
        x0, y0 = min(w[0] for w in ws) * sc, min(w[1] for w in ws) * sc
        x1, y1 = max(w[2] for w in ws) * sc, max(w[3] for w in ws) * sc
        box = (x0, y0, x1 - x0, y1 - y0)
    if data.get("style") == "book":
        data.setdefault("page_aspect", im.shape[1] / im.shape[0])   # a book shows its whole page
    else:   # a paper: the text block around the line, big enough to read
        import numpy as np
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        cols = np.where((g < 160).sum(0) > 2)[0]
        if len(cols) and "crop_x" not in data:
            m = int(0.03 * im.shape[1])
            data["crop_x"] = [max(0, int(cols[0]) - m), min(im.shape[1], int(cols[-1]) + m)]
        data.setdefault("page_aspect", 1.25)
    _clip(im, box, data, work, tag)


def book_page(data: dict, work: Path, tag: str) -> None:
    """style: book: the real page's ink printed into the open volume (bound_volume plate), the line marked on it."""
    import cv2
    import numpy as np
    from . import printplate
    flat = (PLATES / "book_open_flat.jpeg").exists() and data.get("book_plate", "flat") == "flat"
    plate = PLATES / ("book_open_flat.jpeg" if flat else "bound_volume.jpeg")
    region = tuple(data.get("book_region", (0.07, 0.93, 0.06, 0.94) if flat else (0.10, 0.92, 0.07, 0.93)))
    P = printplate.surface("rows", FLAT_TOP if flat else BOOK_TOP, FLAT_BOT if flat else BOOK_BOT, region)
    data.setdefault("book_zoom", 1.35 if flat else 1.9)
    pw = np.linalg.norm(P(1, .5) - P(0, .5)); ph = np.linalg.norm(P(.5, 1) - P(.5, 0))
    im = cv2.imread(data.pop("_crop"), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    # re-cut to the page's own shape so the print is not stretched
    ar = pw / ph
    h, w = im.shape
    if w / h > ar:
        nw = int(h * ar); x = (w - nw) // 2; im = im[:, x:x + nw]
        if data.get("hl"):
            data["hl"] = [(data["hl"][0] * w - x) / nw, data["hl"][1], data["hl"][2] * w / nw, data["hl"][3]]
    else:
        nh = int(w / ar); y = int(max(0, min(h - nh, (data["hl"][1] * h if data.get("hl") else 0) - nh * .4)))
        im = im[y:y + nh]
        if data.get("hl"):
            data["hl"] = [data["hl"][0], (data["hl"][1] * h - y) / nh, data["hl"][2], data["hl"][3] * h / nh]
    paper, ink = np.percentile(im, 90), np.percentile(im, 3)
    a = np.clip((paper - im) / max(paper - ink, 1), 0, 1) ** 0.8
    rgba = np.zeros(im.shape + (4,), np.uint8); rgba[..., 3] = (a * 255).astype(np.uint8)
    scale = 2
    out = printplate.bake(plate, rgba, P, work / f"evidence_{tag}_book.jpg", scale=scale)
    data["baked"] = out.resolve().as_uri()
    pl = cv2.imread(str(out))
    data["plate_wh"] = [pl.shape[1], pl.shape[0]]
    if data.get("hl"):
        x, y, ww, hh = data.pop("hl")
        data["hl_poly"] = [list(map(float, P(u, v) * scale)) for u, v in ((x, y), (x + ww, y), (x + ww, y + hh), (x, y + hh))]


def render(browser, kind: str, data: dict, seconds: float, work: Path, tag: str) -> tuple[Path, Path]:
    data = dict(data, seconds=seconds)
    if kind == "evidence":
        if data.get("pdf"):
            capture_pdf(data, work, tag)
        elif not data.get("image"):
            capture_page(browser, data, work, tag)
        elif data.get("style") == "book":   # a photo of the real page (e.g. the presenter's own copy of the book)
            data["_crop"] = str(Path(str(data["image"]).replace("file://", "")))
        if data.get("style") == "book":
            book_page(data, work, tag)
    bg = data.pop("bg_video", None)
    if bg:  # a moving archive clip behind a transparent graphics layer
        bg = Path(str(bg).replace("file://", ""))
        if not bg.exists():
            raise StageError(f"insert '{kind}': motion clip not found: {bg}")
    outs = []
    for vertical, (w, h) in ((False, (1920, 1080)), (True, (1080, 1920))):
        if vertical and not vertical_on():
            outs.append(None)
            continue
        d = dict(data)
        o = "v" if vertical else "h"
        if kind == "chapter" and not bg:
            d["baked"] = _bake(browser, kind, data, work, tag, vertical)
        page = _page(kind, d, work, f"{tag}_{o}")
        if not vertical and kind == "explainer" and data.get("pen_sound", True):
            from . import pensfx  # the pen's scratch under each stroke and word (mixed in by the pipeline)
            ev = pensfx.events_from_page(browser, page, w, h)
            if ev:
                pensfx.render(ev, seconds, work / f"insert_{tag}_pen.wav", float(data.get("pen_db", -15)))
        if bg:
            layer = browser.capture_overlay(page, work / f"insert_{tag}_{o}_layer.mov", w, h, seconds)
            outs.append(_over_video(bg, layer, work / f"insert_{tag}_{o}.mp4", w, h, seconds,
                                    float(data.get("bg_soft", 2.0)) * w / 1920,
                                    0.0 if vertical else float(data.get("bg_shift", 0.0)),
                                    float(data.get("bg_start", 0.0))))
        else:
            outs.append(browser.capture_animation(page, work / f"insert_{tag}_{o}.mp4", w, h, seconds))
    return outs[0], outs[1]
