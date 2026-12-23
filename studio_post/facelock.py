"""Face lock for generated thumbnail scenes.

An image model may restyle the presenter (costume, prop, scene) but it redraws the face a little differently every
time. This stage puts the presenter's REAL face back: the face from the photo the scene was made from is aligned on
the generated head and blended in, so the face in every thumbnail is a real photo, never a drawing.

Steps per generated image:
  1. detect the face (YuNet) in the scene and in the reference photos;
  2. pick the reference: the one named in the spec, else the real photo whose head pose is closest;
  3. score identity (SFace cosine) of the generated face against the reference, before and after the restore;
  4. align the real face by its 5 landmarks (similarity transform), match its colour to the scene's skin,
     and blend it inside a feathered face mask (brows to chin, cheek to cheek; ears, scalp and hat stay generated);
  5. refuse the image (loudly, in the report) when the pose is too far from the reference to align cleanly,
     or when the restored face still does not score as the reference.

Nothing here generates or alters a face: the face pixels come from the reference photo; only their position,
scale, colour balance and edge are adapted.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
YUNET = HERE / "face_detection_yunet_2023mar.onnx"

# SFace: cosine >= 0.363 is OpenCV's "same person" threshold; we demand more of the final image.
SAME_PERSON = 0.363
FINAL_MIN = 0.60
MAX_ALIGN_ERR = 0.12    # mean landmark residual after alignment, as a share of the eye distance
MAX_YAW_GAP = 0.18
MAX_MOUTH_GAP = 0.12     # mouth width difference in eye distances: the expression must stay the photo one      # head-turn difference (nose offset / eye distance) between scene and reference


def _det(size):
    d = cv2.FaceDetectorYN.create(str(YUNET), "", size, 0.6, 0.3, 50)
    return d


def detect(img: np.ndarray) -> np.ndarray | None:
    """Largest face: [x, y, w, h, re_x, re_y, le_x, le_y, nose_x, nose_y, rm_x, rm_y, lm_x, lm_y, score]."""
    h, w = img.shape[:2]
    s = min(1.0, 1600 / max(h, w))
    small = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
    d = _det((small.shape[1], small.shape[0]))
    _, faces = d.detect(small[:, :, :3].copy())
    if faces is None or not len(faces):
        return None
    f = max(faces, key=lambda r: r[2] * r[3]).astype(np.float64)
    f[:14] /= s
    return f


def pts(f: np.ndarray) -> np.ndarray:
    return f[4:14].reshape(5, 2)


def yaw(f: np.ndarray) -> float:
    """Signed head turn: nose offset from the eye midpoint, in eye distances."""
    p = pts(f)
    mid = (p[0] + p[1]) / 2
    eye = np.linalg.norm(p[1] - p[0]) + 1e-6
    return float((p[2, 0] - mid[0]) / eye)


class Identity:
    """SFace embeddings; None when the model file is not present (local runs)."""

    def __init__(self, model: Path | None):
        self.rec = cv2.FaceRecognizerSF.create(str(model), "") if model and Path(model).exists() else None

    def feat(self, img: np.ndarray, f: np.ndarray):
        if self.rec is None:
            return None
        crop = self.rec.alignCrop(img[:, :, :3].copy(), f.astype(np.float32))
        return self.rec.feature(crop)

    def score(self, a, b) -> float | None:
        if self.rec is None or a is None or b is None:
            return None
        return float(self.rec.match(a, b, cv2.FaceRecognizerSF_FR_COSINE))


def mouth_width(f: np.ndarray) -> float:
    """Mouth-corner distance in eye distances: a smile is wider than a surprised 'oh'."""
    p = pts(f)
    return float(np.linalg.norm(p[4] - p[3]) / (np.linalg.norm(p[1] - p[0]) + 1e-6))


def face_mask(shape, f: np.ndarray) -> np.ndarray:
    """Soft mask of the face proper: from just above the brows to under the chin, inside the cheeks."""
    p = pts(f)
    re, le, nose, rm, lm = p
    eye_mid = (re + le) / 2
    mouth_mid = (rm + lm) / 2
    ed = np.linalg.norm(le - re)
    up = eye_mid - mouth_mid
    up /= np.linalg.norm(up) + 1e-6
    right = np.array([up[1], -up[0]])
    if np.dot(right, le - re) < 0:
        right = -right
    centre = (eye_mid + mouth_mid) / 2 - up * 0.10 * ed
    half_w = 0.98 * ed
    half_h = 1.30 * ed
    ang = math.degrees(math.atan2(right[1], right[0]))
    m = np.zeros(shape[:2], np.float32)
    cv2.ellipse(m, (int(centre[0]), int(centre[1])), (int(half_w), int(half_h)), ang, 0, 360, 1.0, -1, cv2.LINE_AA)
    k = int(ed * 0.35) | 1
    return cv2.GaussianBlur(m, (k, k), 0)


def _mblur(x: np.ndarray, m: np.ndarray, sigma: float) -> np.ndarray:
    """Masked Gaussian blur (normalised convolution): the average of x near each pixel, using masked pixels only."""
    k = int(sigma * 6) | 1
    num = cv2.GaussianBlur(x * m[..., None], (k, k), sigma)
    den = cv2.GaussianBlur(m, (k, k), sigma)[..., None]
    return num / np.maximum(den, 1e-4)


def match_light(src: np.ndarray, dst: np.ndarray, mask: np.ndarray, ed: float) -> np.ndarray:
    """Relight the real face with the scene's light, the way a retoucher grades a pasted photo.

    The real face keeps all of its detail (everything finer than about a third of the eye distance: features,
    skin, glasses); only the broad shading and colour cast (the studio's green spill, the set's light) are
    replaced by the scene's. The large blur cannot carry the generated face's features across."""
    m = (mask > 0.02).astype(np.float32)
    s = cv2.cvtColor(src, cv2.COLOR_BGR2LAB).astype(np.float32)
    d = cv2.cvtColor(dst, cv2.COLOR_BGR2LAB).astype(np.float32)
    sig_l, sig_c = 0.40 * ed, 0.07 * ed
    out = s.copy()
    lo_s, lo_d = _mblur(s, m, sig_l), _mblur(d, m, sig_l)
    out[..., 0] = s[..., 0] + (lo_d[..., 0] - lo_s[..., 0])
    lo_s, lo_d = _mblur(s, m, sig_c), _mblur(d, m, sig_c)
    out[..., 1:] = s[..., 1:] + (lo_d[..., 1:] - lo_s[..., 1:])
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def despill(img: np.ndarray) -> np.ndarray:
    """Remove green-screen spill from the photo (green never above the brighter of red and blue)."""
    b, g, r = cv2.split(img)
    return cv2.merge([b, np.minimum(g, np.maximum(r, b)), r])


def restore(scene: np.ndarray, fs: np.ndarray, ref: np.ndarray, fr: np.ndarray):
    """Put the reference face on the scene's head. Returns (image, info)."""
    src_p, dst_p = pts(fr).astype(np.float32), pts(fs).astype(np.float32)
    M, _ = cv2.estimateAffinePartial2D(src_p, dst_p, method=cv2.LMEDS)
    moved = cv2.transform(src_p[None], M)[0]
    ed = float(np.linalg.norm(dst_p[1] - dst_p[0]))
    err = float(np.linalg.norm(moved - dst_p, axis=1).mean() / ed)
    h, w = scene.shape[:2]
    ref_rgb = despill(ref[:, :, :3])
    warped = cv2.warpAffine(ref_rgb, M, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
    mask = face_mask(scene.shape, fs)
    if ref.shape[2] == 4:  # never take pixels from outside the cut-out
        a = cv2.warpAffine(ref[:, :, 3], M, (w, h), flags=cv2.INTER_LINEAR).astype(np.float32) / 255
        mask *= a
    warped = match_light(warped, scene, mask, ed)
    m3 = mask[..., None]
    out = (warped.astype(np.float32) * m3 + scene.astype(np.float32) * (1 - m3)).astype(np.uint8)
    return out, {"align_err": round(err, 4), "scale": round(float(math.hypot(M[0, 0], M[1, 0])), 3)}


def load_refs(folder: Path) -> dict[str, dict]:
    refs = {}
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() not in (".png", ".jpg", ".jpeg") or p.stem.endswith("_grey"):
            continue
        key = p.stem
        if key in refs and p.suffix.lower() != ".png":
            continue  # prefer the despilled cut-out over the raw green-screen photo
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        refs[key] = {"path": p, "img": img}
    return refs


def lock(scene_path: Path, refs: dict, ident: Identity, ref_name: str | None = None) -> tuple[np.ndarray | None, dict]:
    scene = cv2.imread(str(scene_path), cv2.IMREAD_COLOR)
    rep: dict = {"scene": scene_path.name}
    if scene is None:
        rep["error"] = "cannot read image"
        return None, rep
    fs = detect(scene)
    if fs is None:
        rep["error"] = "no face found in the generated image"
        return None, rep
    cands = [ref_name] if ref_name else list(refs)
    best = None
    for name in cands:
        r = refs.get(name)
        if r is None:
            rep["error"] = f"reference photo {name} not found"
            return None, rep
        if "face" not in r:
            r["face"] = detect(r["img"])
            r["feat"] = ident.feat(r["img"], r["face"]) if r["face"] is not None else None
        if r["face"] is None:
            continue
        gap = abs(yaw(r["face"]) - yaw(fs))
        if best is None or gap < best[0]:
            best = (gap, name)
    if best is None:
        rep["error"] = "no usable reference face"
        return None, rep
    gap, name = best
    r = refs[name]
    rep.update(ref=name, yaw_gap=round(gap, 3), before=ident.score(ident.feat(scene, fs), r["feat"]))
    if gap > MAX_YAW_GAP:
        rep["error"] = f"head turned differently from {name} (gap {gap:.2f}); regenerate from that photo"
        return None, rep
    mgap = abs(mouth_width(fs) - mouth_width(r["face"]))
    rep["mouth_gap"] = round(mgap, 3)
    if mgap > MAX_MOUTH_GAP:
        rep["error"] = f"expression changed from {name} (mouth gap {mgap:.2f}); regenerate keeping the photo's expression"
        return None, rep
    out, info = restore(scene, fs, r["img"], r["face"])
    rep.update(info)
    if info["align_err"] > MAX_ALIGN_ERR:
        rep["error"] = f"face shape does not line up with {name} (error {info['align_err']:.3f})"
        return None, rep
    fo = detect(out)
    rep["after"] = ident.score(ident.feat(out, fo), r["feat"]) if fo is not None else None
    if rep["after"] is not None and rep["after"] < FINAL_MIN:
        rep["error"] = f"restored face scores {rep['after']:.2f} against {name} (need {FINAL_MIN})"
        return None, rep
    rep["ok"] = True
    return out, rep


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("scenes", type=Path, help="folder of generated images")
    ap.add_argument("refs", type=Path, help="folder of the real photos (cut-outs preferred)")
    ap.add_argument("out", type=Path)
    ap.add_argument("--sface", type=Path, default=None)
    ap.add_argument("--spec", type=Path, default=None, help="optional JSON {image stem: reference photo stem}")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    refs = load_refs(a.refs)
    ident = Identity(a.sface)
    spec = json.loads(a.spec.read_text()) if a.spec and a.spec.exists() else {}
    report = []
    for p in sorted(a.scenes.iterdir()):
        if p.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            continue
        img, rep = lock(p, refs, ident, spec.get(p.stem))
        if img is not None:
            cv2.imwrite(str(a.out / f"{p.stem}_locked.png"), img)
        report.append(rep)
        print(json.dumps(rep, ensure_ascii=False))
    (a.out / "facelock_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    bad = [r for r in report if not r.get("ok")]
    return 1 if bad and len(bad) == len(report) else 0


if __name__ == "__main__":
    raise SystemExit(main())
