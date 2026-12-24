"""Thumbnails from generated scenes, with the presenter's real face locked in.

Input folder (one per episode, in the Drive inbox):
  thumbs.yaml      the designs (see jobs/example_scene_thumbs.yaml)
  gemini/          the images the presenter generated (any names; .png/.jpg)
Reference photos: 00_Brand/photos/cutouts (despilled cut-outs), falling back to 00_Brand/photos/raw.

Output: <out>/<key>.jpg (1280x720, words on), <key>_clean.png (full size, face locked, no words),
qc_sheet.jpg (generated | locked | real photo, per design) and facelock_report.json.
mode: check (default) scores the generated face against the real photo and passes the image through untouched
when it scores as the presenter; mode: swap replaces the whole head with the real one (experimental).
A design whose face does not pass is NOT output: the report says why and what to regenerate.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

from . import blackkey, brandkit, facelock
from .util import Browser, fill


def _crop_face(img, f, size=360):
    x, y, w, h = f[:4]
    c = np.array([x + w / 2, y + h / 2])
    r = max(w, h) * 0.9
    x0, y0 = int(max(0, c[0] - r)), int(max(0, c[1] - r))
    x1, y1 = int(min(img.shape[1], c[0] + r)), int(min(img.shape[0], c[1] + r))
    crop = img[y0:y1, x0:x1, :3]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


LAYOUTS = {
    # presenter position -> where the title and the wordmark go
    "left":   dict(host="left:-10px", copy="right:52px;top:{top}px;width:660px", align="right",
                   mark="right:44px", mark_align="right", maxw=640, box=(600, 90, 1250, 420), mark_box=(1040, 16, 1240, 60)),
    "right":  dict(host="right:-10px", copy="left:52px;top:{top}px;width:660px", align="right",
                   mark="left:44px", mark_align="left", maxw=640, box=(30, 90, 680, 420), mark_box=(40, 16, 240, 60)),
    "center": dict(host="left:50%;transform:translateX(-50%)", copy="left:60px;right:60px;bottom:96px",
                   align="center", mark="right:40px", mark_align="right", maxw=1120, box=(80, 470, 1200, 690), mark_box=(1040, 16, 1240, 60)),
}


def _cover(img, w=1280, h=720):
    s = max(w / img.shape[1], h / img.shape[0])
    r = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    y0, x0 = (r.shape[0] - h) // 2, (r.shape[1] - w) // 2
    return r[y0:y0 + h, x0:x0 + w]


def pick_scheme(scene_img, box) -> str:  # noqa: D401
    """Light scenes get dark text; dark and mid scenes get white + gold. Measured where the title will sit."""
    x0, y0, x1, y1 = box
    L = cv2.cvtColor(_cover(scene_img)[y0:y1, x0:x1], cv2.COLOR_BGR2LAB)[..., 0]
    return "light" if float(np.median(L)) > 165 else "dark"


def _find(folder: Path, stem: str) -> Path | None:
    for p in folder.iterdir():
        if p.stem == stem and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
            return p
    return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--refs", type=Path, action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sface", type=Path, default=None)
    a = ap.parse_args(argv)
    a.out = a.out.resolve()
    spec = yaml.safe_load((a.folder / "thumbs.yaml").read_text(encoding="utf-8"))
    gen = a.folder / "gemini"
    a.out.mkdir(parents=True, exist_ok=True)
    refs: dict = {}
    for r in a.refs:
        if r.exists():
            for k, v in facelock.load_refs(r).items():
                refs.setdefault(k, v)
    if not refs:
        print("STOPPED: no reference photos found")
        return 1
    ident = facelock.Identity(a.sface)
    if ident.rec is None:
        print("STOPPED: identity model missing; refusing to lock faces without the check")
        return 1
    report, rows, done = [], [], 0
    brand = brandkit.name() if spec.get("brand", True) else ""
    with Browser() as br:
        for i, d in enumerate(spec.get("designs") or [], 1):
            key = str(d.get("key") or i)
            lines = list(d.get("lines") or ["", ""]) + [""]
            scene_src = _find(gen, str(d.get("scene") or d.get("image")))
            host_src = _find(gen, str(d["host"])) if d.get("host") else None
            face_src = host_src or scene_src
            if scene_src is None or (d.get("host") and host_src is None):
                rep = {"key": key, "error": "generated image not found"}
            else:
                img, rep = facelock.lock(face_src, refs, ident, d.get("ref"), swap=spec.get("mode") == "swap")
                rep["key"] = key
                if img is not None:
                    lay = LAYOUTS[d.get("layout", "left")]
                    scene_img = cv2.imread(str(scene_src))
                    scheme = d.get("scheme", "auto")
                    if scheme == "auto":
                        scheme = pick_scheme(scene_img, lay["box"])
                    rep.update(layout=d.get("layout", "left"), scheme=scheme)
                    host_html, host_h, host_x = "", int(720 * float(d.get("host_height", 1.0))), 0
                    maxw, copy_pos = lay["maxw"], lay["copy"].format(top=int(d.get("top", 130)))
                    if host_src is not None:
                        # skin clean-up (thumbnail retouch rule): the green-screen spill on the chin, colour only
                        f0 = facelock.detect(img)
                        if f0 is not None:
                            skin = facelock.face_mask(img.shape, f0)
                            fixed = facelock.clean_spill(img, skin)
                            w = np.clip(cv2.GaussianBlur(skin, (0, 0), 6) * 1.4, 0, 1)[..., None]
                            img = (fixed * w + img * (1 - w)).astype(np.uint8)
                        cut = blackkey.cutout(img)
                        ys, xs = np.nonzero(cut[..., 3] > 10)
                        cut = cut[ys.min():ys.max() + 1, max(0, xs.min() - 4):xs.max() + 5]
                        hp = a.out / f"{key}_host.png"
                        cv2.imwrite(str(hp), cut)
                        sc = host_h / cut.shape[0]
                        f = facelock.detect(cut[..., :3])
                        fcx = (f[0] + f[2] / 2) * sc if f is not None else cut.shape[1] * sc / 2
                        fw = (f[2] if f is not None else cut.shape[1] * 0.25) * sc
                        target = {"left": 330, "right": 950, "center": 640}[d.get("layout", "left")]
                        host_x = int(target - fcx)
                        # the title takes the side away from the face; it may run over an arm, never the face
                        if d.get("layout", "left") == "left":
                            edge = target + 0.95 * fw
                            maxw = int(min(660, 1280 - 52 - edge))
                            copy_pos = f"right:52px;top:{int(d.get('top', 130))}px;width:{maxw + 20}px"
                        elif d.get("layout") == "right":
                            edge = target - 0.95 * fw
                            maxw = int(min(660, edge - 52))
                            copy_pos = f"left:52px;top:{int(d.get('top', 130))}px;width:{maxw + 20}px"
                        host_html = f'<img class="host" src="{hp.as_uri()}">'
                        scene_uri = scene_src.resolve().as_uri()
                    else:
                        clean = a.out / f"{key}_clean.png"
                        cv2.imwrite(str(clean), img)
                        scene_uri = clean.as_uri()
                    logo = None
                    try:
                        logo = brandkit.logo(on_dark=False) if spec.get("brand", True) else None
                    except Exception:
                        logo = None
                    if logo is not None:
                        mark_html = f'<div class="logo"><img src="{Path(logo).resolve().as_uri()}"></div>'
                    elif brand:
                        mark_html = (f'<div class="mark {{ms}}"><div class="brand">{brand}</div>'
                                     '<span class="bar"></span></div>')
                    else:
                        mark_html = ""
                    lay_name = d.get("layout", "left")
                    top = int(d.get("top", 130))
                    if lay_name == "center":
                        scrim_pos = "left:40px;right:40px;bottom:40px;height:300px"
                    elif lay_name == "right":
                        scrim_pos = f"left:-60px;top:{top - 90}px;width:{maxw + 240}px;height:440px"
                    else:
                        scrim_pos = f"right:-60px;top:{top - 90}px;width:{maxw + 240}px;height:440px"
                    mark_html = mark_html.replace("{ms}", pick_scheme(scene_img, lay["mark_box"]))
                    html = fill("thumb_scene.html", SCRIM_POS=scrim_pos, SCRIM=str(d.get("scrim", ".62" if scheme == "dark" else "0")), SCENE=scene_uri, FOCUS=d.get("focus", "center"),
                                SCHEME=scheme, EDGE=".70", WASH="none",
                                HOST_HTML=host_html, HOST_H=host_h, HOST_X=host_x,
                                PLATED="plated" if d.get("layout") == "center" else "",

                                HOST_SHADOW=".55" if scheme == "dark" else ".30",
                                COPY_POS=copy_pos, COPY_ALIGN=lay["align"],
                                MARK_POS=d.get("logo_pos", lay["mark"]), MARK_ALIGN=lay["mark_align"], MAXW=maxw,
                                SIZE=int(d.get("size", 100 if lay["maxw"] < 1000 else 92)),
                                LINE1=lines[0], LINE2=lines[1], LOGO_H=int(d.get("logo_height", 104)),
                                MARK_HTML=mark_html)
                    png = br.render_html(html, a.out / f"{key}.png", 1280, 720, workdir=a.out)
                    jpg = a.out / f"{key}.jpg"
                    cv2.imwrite(str(jpg), cv2.imread(str(png)), [cv2.IMWRITE_JPEG_QUALITY, 95])
                    png.unlink()
                    (a.out / f"{key}.html").unlink(missing_ok=True)
                    fs = facelock.detect(img)
                    r = refs[rep["ref"]]
                    if r.get("face") is None:
                        r["face"] = facelock.detect(r["img"])
                    rows.append(np.hstack([_crop_face(img, fs), _crop_face(r["img"], r["face"])]))
                    done += 1
            report.append(rep)
            status = "ok" if rep.get("ok") else "REFUSED"
            print(f"[{i}] {status} identity before={rep.get('before')} after={rep.get('after')}")
    if rows:
        cv2.imwrite(str(a.out / "qc_sheet.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    (a.out / "facelock_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"done {done}/{len(report)}")
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())
