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

from . import brandkit, facelock
from .util import Browser, fill


def _crop_face(img, f, size=360):
    x, y, w, h = f[:4]
    c = np.array([x + w / 2, y + h / 2])
    r = max(w, h) * 0.9
    x0, y0 = int(max(0, c[0] - r)), int(max(0, c[1] - r))
    x1, y1 = int(min(img.shape[1], c[0] + r)), int(min(img.shape[0], c[1] + r))
    crop = img[y0:y1, x0:x1, :3]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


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
            src = _find(gen, str(d["image"]))
            if src is None:
                rep = {"key": key, "error": "generated image not found"}
            else:
                img, rep = facelock.lock(src, refs, ident, d.get("ref"), swap=spec.get("mode") == "swap")
                rep["key"] = key
                if img is not None:
                    clean = a.out / f"{key}_clean.png"
                    cv2.imwrite(str(clean), img)
                    side = d.get("side", "right")
                    lines = list(d.get("lines") or ["", ""]) + [""]
                    html = fill("thumb_scene.html", SCENE=clean.as_uri(), FOCUS=d.get("focus", "center"),
                                SIDE=side, AWAY="left" if side == "right" else "right",
                                ALIGN=side, TOP=int(d.get("top", 70)),
                                LINE1=lines[0], LINE2=lines[1], BRAND=brand)
                    png = br.render_html(html, a.out / f"{key}.png", 1280, 720, workdir=a.out)
                    jpg = a.out / f"{key}.jpg"
                    cv2.imwrite(str(jpg), cv2.imread(str(png)), [cv2.IMWRITE_JPEG_QUALITY, 95])
                    png.unlink()
                    (a.out / f"{key}.html").unlink(missing_ok=True)
                    scene = cv2.imread(str(src))
                    fs = facelock.detect(scene)
                    r = refs[rep["ref"]]
                    rows.append(np.hstack([_crop_face(scene, fs), _crop_face(img, fs), _crop_face(r["img"], r["face"])]))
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
