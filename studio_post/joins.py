"""Joins: find every cut in the programme and plan how to hide it.

A join is any point where two pieces of the presenter's footage meet: a cut made by this pipeline
(non-consecutive source frames) or a cut already inside a pre-edited export (Filmora), found by a
spike in frame difference.

Each join gets:
- alternating framing (wide / close punch-in, anchored on the face) so the jump reads as a camera change;
- a severity from the pose difference, so large jumps can be covered by an insert;
- a short audio dip-crossfade so no cut clicks.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

from .util import FPS, StageError


def frame_scan(mezz: Path, w: int = 192, h: int = 108) -> tuple[np.ndarray, np.ndarray]:
    """Per source frame: luma difference to the previous frame, and the share of the frame that is green screen.

    The green share tells presenter shots (key them) from anything else already inside a pre-edited export
    (logo cards, graphics, B-roll, fades): those pass through untouched.
    """
    import cv2
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(mezz), "-vf", f"scale={w}:{h}", "-f", "rawvideo",
                          "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    size, prev, diff, green = w * h * 3, None, [], []
    while True:
        b = p.stdout.read(size)
        if len(b) < size:
            break
        f = np.frombuffer(b, np.uint8).reshape(h, w, 3)
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
        diff.append(0.0 if prev is None else float(np.abs(g - prev).mean()))
        prev = g
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        green.append(float(((hsv[..., 0] > 35) & (hsv[..., 0] < 90) & (hsv[..., 1] > 60) & (hsv[..., 2] > 40)).mean()))
    p.wait()
    if not diff:
        raise StageError("could not decode the mezzanine for cut detection")
    return np.array(diff, np.float32), np.array(green, np.float32)


def screen_frames(green: np.ndarray, on: float = 0.25, hold: int = 3) -> np.ndarray:
    """True where the frame is a green-screen presenter shot. Short flickers are smoothed out."""
    raw = green > on
    out = raw.copy()
    for i in range(len(raw)):  # a frame counts only if the frames around it agree (no single-frame flips)
        lo, hi = max(0, i - hold), min(len(raw), i + hold + 1)
        out[i] = raw[lo:hi].mean() > 0.5
    return out


def source_cuts(diff: np.ndarray, track: np.ndarray, min_gap: int = 6) -> list[int]:
    """Frames where a hard cut starts inside the source: an isolated diff spike or a face-position jump."""
    n = len(diff)
    cuts = []
    for i in range(1, n - 1):
        lo, hi = max(0, i - 15), min(n, i + 16)
        local = np.median(diff[lo:hi]) + 1e-3
        neigh = max(diff[i - 1], diff[i + 1])
        spike = diff[i] > max(3.5 * local, 2.0) and diff[i] > 1.8 * neigh
        jump = False
        if i < len(track) and track[i, 4] > 0 and track[i - 1, 4] > 0:
            fw = max(track[i, 2], 1.0)
            d = (abs(track[i, 0] - track[i - 1, 0]) + abs(track[i, 1] - track[i - 1, 1])) / fw
            jump = d > 0.12 and diff[i] > 1.5 * local
        if (spike or jump) and (not cuts or i - cuts[-1] >= min_gap):
            cuts.append(i)
    return cuts


def plan(frames: list[int], track: np.ndarray, diff: np.ndarray | None, cfg: dict) -> tuple[np.ndarray, list[dict]]:
    """Return per-output-frame framing [zoom, cx, cy] (source pixels) and the list of joins.

    frames: source frame for each output frame, in order.
    """
    n = len(frames)
    inner = set(source_cuts(diff, track)) if diff is not None else set()
    joins = []
    for k in range(1, n):
        a, b = frames[k - 1], frames[k]
        if b != a + 1 or b in inner:
            joins.append(k)

    if cfg.get("style", "drift") == "drift":
        return _drift(frames, track, joins, cfg)

    # Framing ("cuts" style): a straight cut by default. A small punch-in (or back out) only at a cut where the
    # body really jumps, and never sooner than min_gap_s after the previous framing change.
    z_close = float(cfg.get("punch_in", 1.06))
    min_gap = int(float(cfg.get("min_gap_s", 12)) * FPS)
    big = float(cfg.get("jump_threshold", 0.15))
    min_seg = int(float(cfg.get("min_segment_s", 0.8)) * FPS)
    bounds = [0] + joins + [n]
    framing = np.zeros((n, 3), np.float32)
    zoom, last_change = 1.0, -10 ** 9
    for s, e in zip(bounds, bounds[1:]):
        src = [frames[k] for k in range(s, e)]
        ok = [f for f in src if track[f, 4] > 0]
        cx = float(np.median(track[ok, 0])) if ok else 960.0
        cy = float(np.median(track[ok, 1])) if ok else 400.0
        if s > 0:
            a, b = frames[s - 1], frames[s]
            if track[a, 4] > 0 and track[b, 4] > 0:
                fw = max((track[a, 2] + track[b, 2]) / 2, 1.0)
                d = (abs(track[a, 0] - track[b, 0]) + abs(track[a, 1] - track[b, 1]) + abs(track[a, 2] - track[b, 2])) / fw
                if d >= big and s - last_change >= min_gap and e - s >= min_seg:
                    zoom = z_close if zoom == 1.0 else 1.0
                    last_change = s
        framing[s:e] = (zoom, cx, cy)
    out = []
    for k in joins:
        a, b = frames[k - 1], frames[k]
        sev, d = "unknown", None
        if track[a, 4] > 0 and track[b, 4] > 0:
            fw = max((track[a, 2] + track[b, 2]) / 2, 1.0)
            d = (abs(track[a, 0] - track[b, 0]) + abs(track[a, 1] - track[b, 1]) + abs(track[a, 2] - track[b, 2])) / fw
            sev = "small" if d < 0.06 else "medium" if d < 0.15 else "large"
        i = bounds.index(k)
        seg_before, seg_after = k - bounds[i - 1], bounds[i + 1] - k
        out.append({"t": round(k / FPS, 2), "k": k, "severity": sev, "pose_delta": None if d is None else round(d, 3),
                    "short_segment": bool(min(seg_before, seg_after) < min_seg),
                    "treatment": ("framing change" if framing[k][0] != framing[k - 1][0] else "straight cut")
                    + (" + overlay cover suggested" if sev == "large" and framing[k][0] == framing[k - 1][0] else "")})
    return framing, out


def _pose_delta(track: np.ndarray, a: int, b: int) -> float | None:
    if track[a, 4] > 0 and track[b, 4] > 0:
        fw = max((track[a, 2] + track[b, 2]) / 2, 1.0)
        return float((abs(track[a, 0] - track[b, 0]) + abs(track[a, 1] - track[b, 1])
                      + abs(track[a, 2] - track[b, 2])) / fw)
    return None


def _drift(frames: list[int], track: np.ndarray, joins: list[int], cfg: dict) -> tuple[np.ndarray, list[dict]]:
    """"Drift" framing: the camera is never quite still, so hard jump cuts read as camera movement.

    Every push_every_s or so (and at any time in push_at_s), a quick eased push-in (push_zoom over push_s),
    then a slow ease back to the wide shot over drift_back_s, then wide until the next push. A push starts on
    a cut when one is near, preferring the cut with the biggest body jump. The zoom is anchored on the face,
    held steady through each push/drift cycle so the anchor never jumps.
    """
    n = len(frames)
    zp = float(cfg.get("push_zoom", 1.12))
    push = max(1, int(float(cfg.get("push_s", 0.33)) * FPS))
    back = max(1, int(float(cfg.get("drift_back_s", 15)) * FPS))
    every = int(float(cfg.get("push_every_s", 22)) * FPS)
    first = int(float(cfg.get("first_push_s", 2.0)) * FPS)
    forced = sorted(int(float(t) * FPS) for t in cfg.get("push_at_s", []) or [])
    jset = sorted(joins)

    starts, k = [], first
    while k < n - push:
        f = [x for x in forced if k - every // 2 <= x < k + every // 2]
        if f:
            s = f[0]
        else:  # the best cut within ±3 s of the planned time, else the planned time itself
            near = [j for j in jset if abs(j - k) <= 3 * FPS]
            s = max(near, key=lambda j: _pose_delta(track, frames[j - 1], frames[j]) or 0) if near else k
        if starts and s - starts[-1] < push + back // 2:
            s = starts[-1] + push + back // 2
        starts.append(s)
        k = s + every
    for x in forced:
        if all(abs(x - s) > push + FPS for s in starts):
            starts.append(x)
    starts = sorted(starts)

    ok = track[:, 4] > 0
    zoom = np.ones(n, np.float32)
    cx = np.full(n, 960.0, np.float32)
    cy = np.full(n, 400.0, np.float32)
    for i, s in enumerate(starts):
        e = min(n, starts[i + 1] if i + 1 < len(starts) else n)
        ramp_end = min(e, s + push)
        for q in range(s, e):
            if q < ramp_end:
                u = (q - s + 1) / push
                zoom[q] = 1 + (zp - 1) * (u * u * (3 - 2 * u))
            else:
                u = min(1.0, (q - ramp_end) / back)
                zoom[q] = 1 + (zp - 1) * (1 - u * u * (3 - 2 * u))
        src = [frames[q] for q in range(s, min(e, s + 3 * FPS)) if ok[frames[q]]]
        if src:
            cx[s:e], cy[s:e] = float(np.median(track[src, 0])), float(np.median(track[src, 1]))
    framing = np.stack([zoom, cx, cy], 1).astype(np.float32)

    bounds = [0] + joins + [n]
    min_seg = int(float(cfg.get("min_segment_s", 0.8)) * FPS)
    out = []
    for k in joins:
        d = _pose_delta(track, frames[k - 1], frames[k])
        sev = "unknown" if d is None else "small" if d < 0.06 else "medium" if d < 0.15 else "large"
        i = bounds.index(k)
        out.append({"t": round(k / FPS, 2), "k": k, "severity": sev, "pose_delta": None if d is None else round(d, 3),
                    "short_segment": bool(min(k - bounds[i - 1], bounds[i + 1] - k) < min_seg),
                    "treatment": "push-in" if k in starts else ("cut in drift" if zoom[k] > 1.001 else "cut wide")})
    return framing, out


def steady(mezz: Path, frames: list[int], track: np.ndarray, joins: list[int], screen: np.ndarray, cfg: dict,
           report: dict) -> np.ndarray:
    """Keep the presenter where he was across every cut. He sways while he talks, so each cut joins two moments
    where he stands in slightly different places; against a set that never moves, that reads as a glitch.

    At each cut the new piece's head and shoulders are matched to the last frame before it, and the presenter's
    layer (not the set) is moved by the difference, so the body carries on from where it was. The offset then
    eases slowly to the spot that keeps him centred, too slowly to be noticed. Returns [dx, dy] per output frame."""
    n = len(frames)
    off = np.zeros((n, 2), np.float32)
    ok = track[:, 4] > 0
    good = lambda f: 0 <= f < len(track) and ok[f] and (f >= len(screen) or screen[f])   # noqa: E731
    cutset = set(joins)
    for k in range(2, n - 2):    # small cuts the scene detector passes over still move the face in a single frame
        a, b = frames[k - 1], frames[k]
        if good(a) and good(b) and good(frames[k - 2]) and good(frames[k + 1]) and k not in cutset:
            step = abs(track[b, 0] - track[a, 0])
            around = max(abs(track[a, 0] - track[frames[k - 2], 0]), abs(track[frames[k + 1], 0] - track[b, 0]))
            if step > 14 and step > 3 * around + 4 and not {k - 1, k - 2, k + 1, k + 2} & cutset:
                cutset.add(k)
    cuts = sorted(cutset)
    need = {frames[k - 1] for k in cuts} | {frames[k] for k in cuts}
    W, H = 640, 360
    R = 1920 / W
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(mezz), "-vf", f"scale={W}:{H}", "-f", "rawvideo",
                          "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    keep, i = {}, 0
    while True:
        b = p.stdout.read(W * H * 3)
        if len(b) < W * H * 3:
            break
        if i in need:
            f = np.frombuffer(b, np.uint8).reshape(H, W, 3)
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
            g[(hsv[..., 0] > 35) & (hsv[..., 0] < 90) & (hsv[..., 1] > 60) & (hsv[..., 2] > 40)] = 255   # the green: one flat tone
            keep[i] = cv2.GaussianBlur(g, (3, 3), 0)
        i += 1
    p.wait()

    def match(a: int, b: int):
        """How far piece b must move (px at 1920) for its head and shoulders to sit on frame a's."""
        cx, cy, fw, fh = (float(v) / R for v in track[b, :4])
        x0, x1 = int(max(0, cx - 1.9 * fw)), int(min(W, cx + 1.9 * fw))
        y0, y1 = int(max(0, cy - .9 * fh)), int(min(H, cy + 1.7 * fh))
        tpl = keep[b][y0:y1, x0:x1]
        mx, my = 50, 16
        big = cv2.copyMakeBorder(keep[a], my, my, mx, mx, cv2.BORDER_REPLICATE)
        r = cv2.matchTemplate(big[y0:y1 + 2 * my, x0:x1 + 2 * mx], tpl, cv2.TM_SQDIFF)
        _, _, (px, py), _ = cv2.minMaxLoc(r)

        def sub(v, q):   # parabola through the best score and its neighbours
            if 0 < q < len(v) - 1 and (v[q - 1] + v[q + 1] - 2 * v[q]) > 0:
                return q + .5 * (v[q - 1] - v[q + 1]) / (v[q - 1] + v[q + 1] - 2 * v[q])
            return float(q)
        return (sub(r[py], px) - mx) * R, (sub(r[:, px], py) - my) * R

    bounds = [0] + cuts + [n]
    base = [float(np.median([track[frames[q], 0] for q in range(s, e) if good(frames[q])] or [np.nan])) for s, e in zip(bounds, bounds[1:])]
    home = float(np.nanmedian([track[f, 0] for f in frames if good(f)]))
    tau, vmax = float(cfg.get("steady_ease_s", 2.0)) * FPS, float(cfg.get("steady_speed", 36)) / FPS
    lim_x, lim_y = float(cfg.get("steady_max_x", 130)), 24.0
    cur = np.zeros(2)
    moved, left = [], []
    for i, (s, e) in enumerate(zip(bounds, bounds[1:])):
        a, b = frames[s - 1], frames[s]
        if s and good(a) and good(b) and a in keep and b in keep:
            d = np.array(match(a, b))
            new = np.clip(cur + d, [-lim_x, -lim_y], [lim_x, lim_y])
            moved.append(abs(d[0])); left.append(abs((cur + d - new)[0]))
            cur = new
        elif s:
            cur = np.zeros(2)     # back from a graphic: nothing to carry on from
        goal = np.array([0.0 if np.isnan(base[i]) else np.clip(home - base[i], -lim_x, lim_x), 0.0])
        v = np.zeros(2)
        for q in range(s, e):
            off[q] = cur
            want = np.clip((goal - cur) / tau, -vmax, vmax)
            v += (want - v) * .12          # eases into the move, no sudden start
            cur = cur + v
    if moved:
        report["steady"] = {"cuts_matched": len(moved), "sideways_jump_before_px": f"median {np.median(moved):.0f}, max {np.max(moved):.0f}",
                            "left_after_px": f"max {np.max(left):.0f}"}
    return off


def soften_audio(wav: Path, join_times: list[float], ms: float = 12.0) -> None:
    """Dip the level for a few ms around every join so a hard audio cut never clicks."""
    import wave
    if not join_times:
        return
    with wave.open(str(wav), "rb") as r:
        params = r.getparams()
        data = np.frombuffer(r.readframes(params.nframes), np.int16).reshape(-1, params.nchannels).astype(np.float32)
    sr, half = params.framerate, int(params.framerate * ms / 1000)
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, half))
    env = np.ones(len(data), np.float32)
    for t in join_times:
        c = int(t * sr)
        lo, hi = max(0, c - half), min(len(data), c + half)
        if hi - lo < 2 * half:
            continue
        env[lo:c] = np.minimum(env[lo:c], ramp[::-1] * 0.85 + 0.15)
        env[c:hi] = np.minimum(env[c:hi], ramp * 0.85 + 0.15)
    out = np.clip(data * env[:, None], -32768, 32767).astype(np.int16)
    with wave.open(str(wav), "wb") as w:
        w.setparams(params)
        w.writeframes(out.tobytes())


def tighten(program_wav: Path, n_frames: int, cuts: list[int], cfg: dict) -> tuple[list[tuple[int, int]], float]:
    """Shorten the dead pause around each existing cut of a pre-edited export, so sentences run on into a
    paragraph. Only silences that contain a cut are touched: trimming inside a continuous take would add a jump."""
    import wave
    max_pause = float(cfg.get("max_pause_s", 0.35))
    keep = float(cfg.get("keep_pause_s", 0.16))
    with wave.open(str(program_wav), "rb") as r:
        sr, ch = r.getframerate(), r.getnchannels()
        x = np.frombuffer(r.readframes(r.getnframes()), np.int16).reshape(-1, ch).astype(np.float32).mean(1) / 32768
    hop = sr // FPS
    m = min(n_frames, len(x) // hop)
    rms = np.sqrt((x[:m * hop].reshape(m, hop) ** 2).mean(1) + 1e-12)
    db = 20 * np.log10(rms)
    floor = np.percentile(db, 10)
    quiet = db < max(floor + 10, np.percentile(db, 35) - 6)
    drop = np.zeros(n_frames, bool)
    removed = 0
    # flash frames: a sliver of 1-2 frames between two cuts of the export reads as a glitch; drop it
    for c0, c1 in zip(cuts, cuts[1:]):
        if 0 < c1 - c0 <= 2:
            drop[c0:c1] = True
            removed += c1 - c0
    for c in cuts:
        if c >= m or not quiet[min(c, m - 1)] and not quiet[max(c - 1, 0)]:
            continue
        lo = c
        while lo > 0 and quiet[lo - 1]:
            lo -= 1
        hi = c
        while hi < m - 1 and quiet[hi]:
            hi += 1
        span = hi - lo
        if span / FPS <= max_pause:
            continue
        keep_n = int(keep * FPS)
        # keep a little air on both sides of the cut; drop the middle of the silence
        a0, a1 = lo + keep_n // 2, hi - (keep_n - keep_n // 2)
        # the dropped span must swallow the cut itself, or the edit shows two jumps a few frames apart
        a0, a1 = min(a0, c), max(a1, c + 1)
        if a1 > a0:
            drop[a0:a1] = True
            removed += a1 - a0
    takes, start = [], None
    for f in range(n_frames):
        if not drop[f] and start is None:
            start = f
        if drop[f] and start is not None:
            takes.append((start, f - 1)); start = None
    if start is not None:
        takes.append((start, n_frames - 1))
    return takes, removed / FPS


def word_times(program_wav: Path, t0: float, t1: float, model_size: str = "large-v3") -> list[tuple[float, float]]:
    """Word start/end times (source seconds) in [t0, t1], from Whisper's word timestamps. Runs on the
    render machine, no API quota. Only the timing is used here, never the text."""
    import subprocess
    from faster_whisper import WhisperModel
    pcm = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t0:.3f}", "-to", f"{t1:.3f}", "-i", str(program_wav),
                          "-ac", "1", "-ar", "16000", "-f", "f32le", "-"], capture_output=True, check=True).stdout
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segs, _ = model.transcribe(np.frombuffer(pcm, np.float32), language="ar", word_timestamps=True,
                               vad_filter=True, vad_parameters={"min_silence_duration_ms": 250, "speech_pad_ms": 150},
                               condition_on_previous_text=False)
    out = []
    for s in segs:
        for w in (s.words or []):
            if w.word.strip():
                out.append((t0 + float(w.start), t0 + float(w.end)))
    return out


def _vad_gaps(x: np.ndarray, sr: int, t0: float, t1: float, min_len: float):
    """Pauses between speech, from the Silero voice detector that ships with faster-whisper. It tells speech
    from room tone, breaths and background music, which a loudness threshold cannot. None if unavailable."""
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps
    except Exception:
        return None
    a, b = max(0, int(t0 * sr)), min(len(x), int(t1 * sr))
    seg = x[a:b]
    if sr % 16000 == 0:
        k = sr // 16000
        y = seg[:len(seg) // k * k].reshape(-1, k).mean(1)
    else:
        y = np.interp(np.arange(0, len(seg) / sr, 1 / 16000), np.arange(len(seg)) / sr, seg)
    try:
        opts = VadOptions(threshold=0.45, min_silence_duration_ms=int(min_len * 1000), speech_pad_ms=30,
                          min_speech_duration_ms=60)
        sp = get_speech_timestamps(y.astype(np.float32), opts)
    except Exception as e:  # the report shows "energy" as the detector when this happens
        print(f"note: voice detector unavailable ({e}); pauses found from loudness", flush=True)
        return None
    t_a = a / sr
    spans = [(t_a + d["start"] / 16000, t_a + d["end"] / 16000) for d in sp]
    gaps = [(e0, s1) for (_, e0), (s1, _) in zip(spans, spans[1:]) if s1 - e0 >= min_len]
    if spans:
        if spans[0][0] - t_a >= min_len:
            gaps.insert(0, (t_a, spans[0][0]))
    return gaps, None


def silence_runs(program_wav: Path, t0: float, t1: float, min_len: float = 0.2,
                 above: float = 9.0) -> tuple[list[tuple[float, float]], float]:
    """Stretches (seconds) that stay within `above` dB of the room's noise floor for at least min_len."""
    import wave
    with wave.open(str(program_wav), "rb") as r:
        sr, ch = r.getframerate(), r.getnchannels()
        x = np.frombuffer(r.readframes(r.getnframes()), np.int16).reshape(-1, ch).astype(np.float32).mean(1) / 32768
    vad = _vad_gaps(x, sr, t0, t1, min_len)
    if vad is not None:
        return vad
    hop = sr // 100  # 10 ms analysis, finer than a video frame
    m = len(x) // hop
    db = 20 * np.log10(np.sqrt((x[:m * hop].reshape(m, hop) ** 2).mean(1) + 1e-12))
    lo, hi = max(0, int(t0 * 100)), min(m, int(t1 * 100))
    seg = db[lo:hi]
    floor = float(np.percentile(seg, 5)) if len(seg) else -60.0
    quiet = seg < floor + above
    runs, k = [], 0
    while k < len(quiet):
        if quiet[k]:
            s = k
            while k < len(quiet) and quiet[k]:
                k += 1
            if (k - s) / 100 >= min_len:
                runs.append(((lo + s) / 100, (lo + k) / 100))
        else:
            k += 1
    return runs, floor


def tighten_words(program_wav: Path, n_frames: int, words: list[tuple[float, float]], cfg: dict,
                  t0: float = 0.0, t1: float | None = None,
                  cuts: list[int] | None = None) -> tuple[list[tuple[int, int]], float, dict]:
    """Remove the dead air between words and sentences without ever cutting into a word.

    Whisper's word times are good at saying WHERE words are but tend to stretch each word over the pause that
    follows it, so the pauses themselves are found from the sound: a stretch counts as silence only if it stays
    near the room's noise floor for a while. Short dips (stop consonants, a breath inside a word) are never cut.
    """
    import wave
    pad_pre, pad_post = float(cfg.get("word_pre_s", 0.04)), float(cfg.get("word_post_s", 0.07))
    in_gap = float(cfg.get("word_gap_s", 0.06))         # pause kept between words of one sentence
    sent_gap = float(cfg.get("sentence_gap_s", 0.20))   # pause kept between sentences
    sent_min = float(cfg.get("sentence_break_s", 0.6))  # a pause this long marks a sentence break
    min_cut = float(cfg.get("min_cut_s", 0.20))         # silences shorter than this are left alone
    above = float(cfg.get("floor_db", 9.0))             # silence = within this many dB of the noise floor
    f0 = int(t0 * FPS)
    f1 = n_frames - 1 if t1 is None else min(n_frames - 1, int(t1 * FPS))
    runs, floor = silence_runs(program_wav, t0, t1 if t1 is not None else n_frames / FPS, min_cut, above)
    drop = np.zeros(n_frames, bool)
    removed = 0.0
    for s, e in runs:
        if s <= t0 + 0.05 or (t1 is not None and e >= t1 - 0.05):
            continue  # leave the window's own ends alone
        gap = e - s
        want = sent_gap if gap >= sent_min else in_gap
        keep_before = pad_post + want / 2   # air after the last word
        keep_after = pad_pre + want / 2     # air before the next word
        c0, c1 = s + keep_before, e - keep_after
        if c1 - c0 < 1.5 / FPS:
            continue
        a0, a1 = int(np.ceil(c0 * FPS)), int(np.floor(c1 * FPS))
        # a cut already in the video inside this pause: the removed stretch must swallow it, or the viewer
        # sees two jumps a few frames apart
        for c in cuts or []:
            if s * FPS <= c <= e * FPS:
                a0, a1 = min(a0, c), max(a1, c + 1)
        if a1 > a0:
            drop[a0:a1] = True
            removed += (a1 - a0) / FPS
    takes, start = [], None
    for f in range(f0, f1 + 1):
        if not drop[f] and start is None:
            start = f
        if drop[f] and start is not None:
            takes.append((start, f - 1)); start = None
    if start is not None:
        takes.append((start, f1))
    # slivers: a few frames left between two removed pauses (e.g. either side of a cut between takes) would
    # flash on screen; they hold no word, so they go too
    sliver = int(float(cfg.get("min_piece_s", 0.3)) * FPS)
    kept = [t for k, t in enumerate(takes) if not (0 < k < len(takes) - 1 and t[1] - t[0] + 1 < sliver)]
    removed += sum(t[1] - t[0] + 1 for t in takes if t not in kept) / FPS
    takes = kept
    return takes, removed, {"words": len(words), "cuts": len(takes) - 1, "silences": len(runs),
                            "noise_floor_db": None if floor is None else round(floor, 1), "detector": "silero" if floor is None else "energy"}


def snap_window(program_wav: Path, t0: float, t1: float, min_pause: float = 0.4) -> tuple[float, float]:
    """Move a preview window's ends into pauses, so it never starts or ends in the middle of a word."""
    gaps, _ = silence_runs(program_wav, max(0.0, t0 - 1), t1 + 12, min_pause)
    s = next(((a + b) / 2 for a, b in gaps if t0 <= (a + b) / 2 <= t0 + 10), t0)
    e = next(((a + b) / 2 for a, b in gaps if t1 <= (a + b) / 2 <= t1 + 10), t1)
    return s, max(e, s + 5)
