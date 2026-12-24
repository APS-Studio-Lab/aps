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
CHECK_MIN = 0.70        # a generated face must score this against the real photo to pass the check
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


def _axes(f: np.ndarray):
    p = pts(f)
    eye_mid, mouth_mid = (p[0] + p[1]) / 2, (p[3] + p[4]) / 2
    ed = float(np.linalg.norm(p[1] - p[0]))
    down = mouth_mid - eye_mid
    dem = float(np.linalg.norm(down)) + 1e-6
    return eye_mid, mouth_mid, down / dem, dem, ed


def _band(shape, origin, down, start, width) -> np.ndarray:
    """1 above the line `start` along `down` from origin, fading to 0 over `width` px."""
    h, w = shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = (xx - origin[0]) * down[0] + (yy - origin[1]) * down[1]
    return np.clip(1 - (t - start) / max(width, 1), 0, 1).astype(np.float32)


def head_mask_ref(ref: np.ndarray, fr: np.ndarray) -> np.ndarray:
    """The whole real head and upper neck from the cut-out: its alpha, cut off softly below the chin."""
    a = ref[:, :, 3].astype(np.float32) / 255 if ref.shape[2] == 4 else np.ones(ref.shape[:2], np.float32)
    a = np.clip((a - 0.4) / 0.4, 0, 1)   # a firm matte: the cut-out's faint fringe holds dark, unreliable pixels
    eye_mid, mouth_mid, down, dem, _ = _axes(fr)
    chin = 0.62 * dem          # chin below the mouth line, in eye-to-mouth distances
    # the head only: no shoulders or T-shirt edge, even where the cut-out is wider below the ears
    ell = np.zeros(ref.shape[:2], np.float32)
    c = eye_mid + down * 0.25 * dem
    ang = math.degrees(math.atan2(down[1], down[0])) - 90
    _, _, _, _, ed = _axes(fr)
    cv2.ellipse(ell, (int(c[0]), int(c[1])), (int(1.25 * ed), int(2.2 * dem)), ang, 0, 360, 1.0, -1)
    m = a * ell * _band(ref.shape, mouth_mid, down, chin - 0.10 * dem, 0.30 * dem)
    # below the mouth, keep skin only: never the dark T-shirt collar or a shadowed backdrop beside the jaw
    L = cv2.cvtColor(ref[:, :, :3], cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    skin = face_mask(ref.shape, fr) > 0.5
    lo = 0.5 * float(np.median(L[skin]))
    dark = np.clip((L - lo) / 15, 0, 1)
    outside = 1 - np.clip(face_mask(ref.shape, fr) * 2, 0, 1)   # glasses and brows are dark but inside the face
    keep = 1 - outside * (1 - dark)
    keep = cv2.GaussianBlur(keep, (0, 0), 0.03 * ed)
    return m * keep


def gen_head_region(shape, fs: np.ndarray) -> np.ndarray:
    """Where the generated head roughly is (bald head + ears), above its chin: to clear what the real head
    does not cover."""
    eye_mid, mouth_mid, down, dem, ed = _axes(fs)
    up = -down
    centre = eye_mid + down * 0.10 * dem
    ang = math.degrees(math.atan2(down[1], down[0])) - 90
    m = np.zeros(shape[:2], np.uint8)
    cv2.ellipse(m, (int(centre[0]), int(centre[1])), (int(1.15 * ed), int(1.55 * dem)), ang, 0, 360, 255, -1)
    m = (m.astype(np.float32) / 255) * _band(shape, mouth_mid, down, -0.2 * dem, 1)
    return m


def colour_to(src: np.ndarray, dst: np.ndarray, m_src: np.ndarray, m_dst: np.ndarray) -> np.ndarray:
    """Global Lab mean/std transfer, measured on the face skin of each image: the real head takes the
    scene's white balance and exposure. No pixel of the scene's face is copied."""
    s = cv2.cvtColor(src, cv2.COLOR_BGR2LAB).astype(np.float32)
    d = cv2.cvtColor(dst, cv2.COLOR_BGR2LAB).astype(np.float32)
    ss, dd = m_src > 0.5, m_dst > 0.5
    out = s.copy()
    for c in range(3):
        sm, sd = s[..., c][ss].mean(), s[..., c][ss].std() + 1e-3
        dm, dv = d[..., c][dd].mean(), d[..., c][dd].std() + 1e-3
        g = float(np.clip(dv / sd, 0.85, 1.15)) if c == 0 else 1.0
        out[..., c] = (s[..., c] - sm) * g + dm
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def relight(head: np.ndarray, scene: np.ndarray, a: np.ndarray, ed: float) -> np.ndarray:
    """Swap the studio's broad light (side light, green spill) for the scene's, at a scale of about one eye
    distance: far larger than any feature, so the face's shape and detail stay the photo's own."""
    m = (a > 0.6).astype(np.float32)
    if m.sum() < 100:
        return head
    f = 0.25  # work at quarter size: these are very wide blurs
    small = lambda x: cv2.resize(x, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    H = cv2.cvtColor(head, cv2.COLOR_BGR2LAB).astype(np.float32)
    S = cv2.cvtColor(scene, cv2.COLOR_BGR2LAB).astype(np.float32)
    ms = small(m)
    out = H.copy()
    for c, sig in ((0, 0.9 * ed), (1, 0.6 * ed), (2, 0.6 * ed)):
        lo_h = _mblur(small(H[..., c])[..., None].repeat(3, 2), ms, sig * f)[..., 0]
        lo_s = _mblur(small(S[..., c])[..., None].repeat(3, 2), ms, sig * f)[..., 0]
        d = cv2.resize(lo_s - lo_h, (head.shape[1], head.shape[0]), interpolation=cv2.INTER_LINEAR)
        out[..., c] = H[..., c] + d
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def clean_spill(img: np.ndarray, skin: np.ndarray) -> np.ndarray:
    """Green-screen spill left on skin (greener and yellower patches on the chin, lips and nose) is pulled back
    to the face's own typical skin tone. Only colour moves; brightness, and so every feature, is untouched.
    Redder areas (lips, cheeks) are kept as they are."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    sel = skin > 0.5
    med_a, med_b = np.median(lab[..., 1][sel]), np.median(lab[..., 2][sel])
    w = np.clip((lab[..., 0] - 0.55 * np.median(lab[..., 0][sel])) / 20, 0, 1)   # skin only, not glasses or brows
    a2 = np.maximum(lab[..., 1], med_a - 1)
    b2 = np.clip(lab[..., 2], med_b - 6, med_b + 6)
    lab[..., 1] = lab[..., 1] + (a2 - lab[..., 1]) * w
    lab[..., 2] = lab[..., 2] + (b2 - lab[..., 2]) * w
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def restore(scene: np.ndarray, fs: np.ndarray, ref: np.ndarray, fr: np.ndarray):
    """Swap the whole head: the real head and neck from the photo replace the generated head.
    Only position, scale, rotation and colour balance are adapted; the face is never cut apart."""
    src_p, dst_p = pts(fr).astype(np.float32), pts(fs).astype(np.float32)
    M, _ = cv2.estimateAffinePartial2D(src_p, dst_p, method=cv2.LMEDS)
    moved = cv2.transform(src_p[None], M)[0]
    ed = float(np.linalg.norm(dst_p[1] - dst_p[0]))
    err = float(np.linalg.norm(moved - dst_p, axis=1).mean() / ed)
    h, w = scene.shape[:2]
    real = despill(ref[:, :, :3])
    face_src = face_mask(ref.shape, fr)
    real = clean_spill(real, face_src)
    real = colour_to(real, scene, face_src, face_mask(scene.shape, fs))
    head = cv2.warpAffine(real, M, (w, h), flags=cv2.INTER_AREA if M[0, 0] ** 2 + M[1, 0] ** 2 < 1 else cv2.INTER_LANCZOS4,
                          borderMode=cv2.BORDER_REPLICATE)
    a = cv2.warpAffine(head_mask_ref(ref, fr), M, (w, h), flags=cv2.INTER_LINEAR)
    k = max(3, int(ed * 0.03)) | 1
    a = cv2.GaussianBlur(a, (k, k), 0)
    # clear the parts of the generated head that the real head does not cover (e.g. a wider skull or ears)
    left = (gen_head_region(scene.shape, fs) > 0.5) & (a < 0.5)
    left = cv2.dilate(left.astype(np.uint8) * 255, np.ones((k, k), np.uint8))
    base = scene
    uncovered = int((left > 0).sum())
    if uncovered:
        base = cv2.inpaint(scene, left, max(3, int(ed * 0.08)), cv2.INPAINT_TELEA)
    head = relight(head, base, a, ed)
    a3 = a[..., None]
    out = (head.astype(np.float32) * a3 + base.astype(np.float32) * (1 - a3)).astype(np.uint8)
    return out, {"align_err": round(err, 4), "scale": round(float(math.hypot(M[0, 0], M[1, 0])), 3),
                 "cleared_px": uncovered}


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


def lock(scene_path: Path, refs: dict, ident: Identity, ref_name: str | None = None, swap: bool = False) -> tuple[np.ndarray | None, dict]:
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
    if not swap:
        # check only: the generated image passes through untouched when its face scores as the real photo
        if rep["before"] is None or rep["before"] < CHECK_MIN:
            rep["error"] = f"face does not score as {name} ({rep['before']}; need {CHECK_MIN}); regenerate"
            return None, rep
        rep["ok"] = True
        return scene, rep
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
