"""Cut guard: no piece of a short may start or end inside a word.

Pre-edited exports have almost no pauses: the end of one word touches the start of the next, and a cut placed
by eye (or from a transcript that runs a little early or late) shaves the tail of the last word. This stage runs
on every job that is cut from hand-measured pieces (preview.segments), before anything is rendered:

  1. word edges: Whisper word timestamps around every in- and out-point of every piece (source time);
  2. snap: an out-point that falls inside a word moves to that word's end, an in-point to its start
     (never further than max_move_s); then to the quietest 10 ms in a small window around that edge, and onto
     a video-frame boundary inside the quiet part;
  3. test: at every final boundary the audio must be at the room's quiet level (10 ms before an out-point,
     10 ms after an in-point), and no Whisper word may run across it. Anything that fails stops the job with
     the boundary, the word and what to change: never a silent pass.

After the render, check_output() runs the same test on the finished short's own audio: its last word must end
before the file does, and the file must end quiet.
"""
from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import numpy as np

from .util import FPS, StageError

_MODEL = {}


def _model(size: str):
    if size not in _MODEL:
        from faster_whisper import WhisperModel
        _MODEL[size] = WhisperModel(size, device="cpu", compute_type="int8")
    return _MODEL[size]


def _pcm(wav: Path, t0: float, t1: float) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(0.0, t0):.3f}", "-to", f"{t1:.3f}", "-i", str(wav),
                          "-ac", "1", "-ar", "16000", "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32)


def words(wav: Path, t0: float, t1: float, size: str = "medium") -> list[tuple[float, float, str]]:
    """(start, end, text) in seconds of `wav`, from Whisper word timestamps."""
    t0 = max(0.0, t0)
    segs, _ = _model(size).transcribe(_pcm(wav, t0, t1), language="ar", word_timestamps=True,
                                      condition_on_previous_text=False, vad_filter=False)
    return [(t0 + float(w.start), t0 + float(w.end), w.word.strip()) for s in segs for w in (s.words or []) if w.word.strip()]


class Envelope:
    """10 ms loudness (dB) of a wav, with the room's quiet level measured around any point."""

    def __init__(self, wav: Path):
        with wave.open(str(wav), "rb") as r:
            sr, ch = r.getframerate(), r.getnchannels()
            x = np.frombuffer(r.readframes(r.getnframes()), np.int16).reshape(-1, ch).astype(np.float32).mean(1) / 32768
        hop = sr // 100
        m = len(x) // hop
        self.db = 20 * np.log10(np.sqrt((x[:m * hop].reshape(m, hop) ** 2).mean(1) + 1e-12))
        self.dur = m / 100

    def at(self, t: float) -> float:
        k = int(np.clip(round(t * 100), 0, len(self.db) - 1))
        return float(self.db[k])

    def levels(self, t: float, span: float = 2.5) -> tuple[float, float]:
        lo, hi = max(0, int((t - span) * 100)), min(len(self.db), int((t + span) * 100))
        seg = self.db[lo:hi]
        return float(np.percentile(seg, 8)), float(np.percentile(seg, 75))

    def quiet_line(self, t: float, frac: float = 0.30) -> float:
        floor, speech = self.levels(t)
        return floor + frac * max(6.0, speech - floor)

    def side(self, t: float, out: bool, ms: int = 20) -> float:
        """Loudness on the kept side of a cut: just before an out-point, just after an in-point."""
        n = max(1, ms // 10)
        k = int(round(t * 100))
        sl = self.db[max(0, k - n):k] if out else self.db[k:k + n]
        return float(sl.max()) if len(sl) else -120.0


def _straddle(ws, t: float, margin: float = 0.04):
    """The word that runs across t (more than `margin` on both sides), if any."""
    for a, b, w in ws:
        if a + margin < t < b - margin:
            return a, b, w
    return None


def _valley(env: Envelope, t: float, lo: float, hi: float) -> float:
    """The quietest 10 ms in [lo, hi], preferring the one nearest t."""
    a, b = max(0, int(lo * 100)), min(len(env.db), int(hi * 100) + 1)
    if b <= a:
        return t
    seg = env.db[a:b]
    best = np.where(seg <= seg.min() + 1.5)[0]
    k = best[np.argmin(np.abs((a + best) / 100 - t))]
    return (a + k) / 100 + 0.005


def _on_frame(env: Envelope, t: float, out: bool, line: float) -> float:
    """The video-frame boundary nearest t where the kept side is quiet."""
    cands = sorted({np.floor(t * FPS) / FPS, np.ceil(t * FPS) / FPS}, key=lambda f: abs(f - t))
    for f in cands + [cands[0] - 1 / FPS, cands[-1] + 1 / FPS]:
        if env.side(f, out) <= line:
            return f
    return cands[0]


def guard_segments(program_wav: Path, segs: list[tuple[float, float]], cfg: dict, report: dict) -> list[list[float]]:
    """Snap every in/out point of the pieces onto a word edge in a quiet spot, then test it. Returns the pieces."""
    env = Envelope(program_wav)
    size = cfg.get("model", "medium")
    max_move = float(cfg.get("max_move_s", 0.45))
    out_segs, log, bad = [], [], []
    for i, (a, b) in enumerate(segs):
        new = []
        for t, out in ((float(a), False), (float(b), True)):
            ws = words(program_wav, t - 3.0, t + 3.0, size)
            hit = _straddle(ws, t)
            edge = t
            if hit:
                edge = hit[1] if out else hit[0]
                if abs(edge - t) > max_move:  # the nearer edge of that word is too far: take the other side
                    alt = hit[0] if out else hit[1]
                    if abs(alt - t) <= max_move:
                        edge = alt
            v = _valley(env, edge, edge - 0.06, edge + 0.10) if out else _valley(env, edge, edge - 0.10, edge + 0.06)
            line = env.quiet_line(v)
            f = _on_frame(env, v, out, line)
            moved = f - t
            hit2 = _straddle(ws, f)
            quiet = env.side(f, out) <= line
            entry = {"piece": i + 1, "point": "out" if out else "in", "asked_s": round(t, 2), "cut_s": round(f, 3),
                     "moved_s": round(moved, 3), "kept_side_db": round(env.side(f, out), 1), "quiet_db": round(line, 1)}
            if hit:
                entry["was_inside"] = f"{hit[2]} ({hit[0]:.2f}-{hit[1]:.2f})"
            log.append(entry)
            if abs(moved) > max_move or hit2 or not quiet:
                why = (f"runs into the word «{hit2[2]}» ({hit2[0]:.2f}-{hit2[1]:.2f} s)" if hit2 else
                       f"is not quiet ({entry['kept_side_db']} dB, needs ≤ {entry['quiet_db']} dB)" if not quiet else
                       f"would have to move {moved:+.2f} s")
                bad.append(f"piece {i + 1} {entry['point']}-point at {t:.2f} s {why}")
            new.append(f)
        out_segs.append([round(new[0], 3), round(new[1], 3)])
    report["cut_guard"] = {"pieces": out_segs, "boundaries": log}
    if bad:
        raise StageError("cut guard: a piece starts or ends inside a word. " + "; ".join(bad) +
                         ". Move that cut point to a pause (or to the other side of the word) in preview.segments.")
    return out_segs


def check_takes(program_wav: Path, takes: list[tuple[int, int]], report: dict) -> None:
    """Every boundary the picture and sound are cut at (piece edges and tightened pauses) must be quiet."""
    env = Envelope(program_wav)
    bad = []
    for k, (f0, f1) in enumerate(takes):
        t_in, t_out = f0 / FPS, (f1 + 1) / FPS
        for t, out in ((t_in, False), (t_out, True)):
            if (not out and k > 0 and takes[k - 1][1] + 1 == f0) or (out and k + 1 < len(takes) and takes[k + 1][0] == f1 + 1):
                continue  # not a cut: the next take carries straight on
            line = env.quiet_line(t)
            if env.side(t, out) > line + 3.0:
                bad.append(f"{'out' if out else 'in'}-point {t:.2f} s ({env.side(t, out):.1f} dB > {line + 3:.1f} dB)")
    report.setdefault("cut_guard", {})["takes_checked"] = len(takes)
    if bad:
        raise StageError("cut guard: speech is cut mid-sound at " + "; ".join(bad))


def check_output(audio: Path, report: dict, size: str = "medium") -> None:
    """The finished short must end after a complete word: its last word ends before the file, and the file ends quiet."""
    env = Envelope(audio)
    ws = words(audio, max(0.0, env.dur - 6.0), env.dur, size)
    tail = float(env.db[-3:].max()) if len(env.db) >= 3 else -120.0
    line = env.quiet_line(env.dur - 0.5) + 3.0
    last = ws[-1] if ws else None
    res = {"last_word": last[2] if last else None, "last_word_end_s": round(last[1], 2) if last else None,
           "duration_s": round(env.dur, 2), "end_db": round(tail, 1), "quiet_db": round(line, 1)}
    report.setdefault("cut_guard", {})["output"] = res
    problems = []
    if tail > line:
        problems.append(f"the file ends loud ({tail:.1f} dB > {line:.1f} dB): a word is cut at the end")
    if last and last[1] > env.dur - 0.02:
        problems.append(f"the last word «{last[2]}» runs to the very end of the file")
    if problems:
        raise StageError("cut guard (finished short): " + "; ".join(problems))
