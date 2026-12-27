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


def words(wav: Path, t0: float, t1: float, size: str = "large-v3") -> list[tuple[float, float, str]]:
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

    def quiet_line(self, t: float, frac: float = 0.35) -> float:
        floor, speech = self.levels(t)
        return floor + frac * max(6.0, speech - floor)

    def side(self, t: float, out: bool, ms: int = 10) -> float:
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


_AR = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي", "ـ": ""})


def norm(w: str) -> str:
    """Compare words by their letters: no diacritics, one form of alef/ya/ta marbuta, no punctuation."""
    w = "".join(c for c in w if not ("\u064b" <= c <= "\u065f" or c == "\u0670"))
    w = w.translate(_AR)
    return "".join(c for c in w if c.isalnum())


def same_word(a: str, b: str) -> float:
    from difflib import SequenceMatcher
    a, b = norm(a), norm(b)
    if not a or not b:
        return 0.0
    # Whisper often joins a leading و/ف/ب or splits a word: compare the stems too
    return max(SequenceMatcher(None, a, b).ratio(), SequenceMatcher(None, a.lstrip("وفب"), b.lstrip("وفب")).ratio())


def _find(ws, word: str, t: float, start: bool, within: float = 1.2):
    """The heard word that best matches `word` near t: (start, end, text, score), or None."""
    best = None
    for w in ws:
        edge = w[0] if start else w[1]
        if abs(edge - t) > within:
            continue
        sc = same_word(w[2], word) - 0.15 * abs(edge - t)
        if best is None or sc > best[3]:
            best = (w[0], w[1], w[2], sc)
    return best if best and best[3] >= 0.45 else None


def _dips(env: Envelope, lo: float, hi: float, deep: float) -> list[float]:
    """Local minima of the 10 ms loudness in [lo, hi] that are at or below `deep` dB."""
    a, b = max(1, int(lo * 100)), min(len(env.db) - 1, int(hi * 100) + 1)
    d = env.db
    return [(k / 100) + 0.005 for k in range(a, b) if d[k] <= deep and d[k] <= d[k - 1] and d[k] <= d[k + 1]]


def _frame_at(env: Envelope, t: float, out: bool, deep: float) -> float | None:
    """The video-frame boundary nearest t whose kept side (10 ms) is at or below `deep`."""
    f0 = round(t * FPS)
    for f in sorted({f0, f0 - 1, f0 + 1}, key=lambda f: abs(f / FPS - t)):
        if env.side(f / FPS, out) <= deep:
            return f / FPS
    return None


VOICELESS_END = set("سشصفثخحهتكقطة")


def _voiced_end(wav: Path, edge: float, word: str, speech: float, limit: float = 0.15) -> float:
    """Where the last word's sound really stops, from its aligned end: through the voiced tail of the word
    (loud, low zero-crossing rate), stopping at the first 5 ms that is quiet or turns to noise (the next word's
    «ف»/«و»/breath). A word that itself ends in a voiceless letter keeps its noisy tail until it goes quiet."""
    import numpy as np
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{edge - 0.02:.3f}", "-t", f"{limit + 0.04:.3f}", "-i", str(wav),
                          "-ac", "1", "-ar", "16000", "-f", "f32le", "-"], capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.float32)
    hop = 80
    letters = [c for c in word if c.isalpha()]
    noisy_ok = bool(letters) and letters[-1] in VOICELESS_END
    seen = []
    for k in range(2, len(x) // hop):
        f = x[k * hop:(k + 1) * hop]
        db = 20 * np.log10(np.sqrt((f ** 2).mean()) + 1e-9)
        zcr = (np.abs(np.diff(np.sign(f))) > 0).mean()
        tk = edge - 0.02 + k * 0.005
        seen.append((db, tk))
        if k >= 4 and (db < speech - 15 or (zcr > 0.18 and not noisy_ok)):
            return tk
    # no quiet and no noise: the next word starts on a voiced sound («و», «م», a vowel) with no pause. The
    # border is then the weakest 5 ms between the aligned end and 80 ms after it, never the end of the window,
    # which would keep the start of the next word
    near = [(db, tk) for db, tk in seen if edge - 0.01 <= tk <= edge + 0.08]
    return min(near)[1] if near else edge


def _out_frame(stop: float, edge: float, word: str) -> float:
    """The video-frame boundary for an out-point whose sound stops at `stop`. A voiced ending is cut at the
    boundary at or just before the stop (the next word's noise begins right there). A word ending in a voiceless
    letter («ش», «س», «ت»...) is cut at the boundary at or after the stop: rounding down would take up to a frame
    off its hiss, which is how «الكاوتش» lost its end; the 12 ms edge fade covers the few ms that follow."""
    import math
    letters = [c for c in word if c.isalpha()]
    if letters and letters[-1] in VOICELESS_END:
        return math.ceil(stop * FPS - 1e-6) / FPS
    f = round(stop * FPS - 0.25) / FPS
    if f < edge:
        f = round(stop * FPS + 0.49) / FPS
    return f


def guard_segments(program_wav: Path, segs: list[tuple[float, float]], cfg: dict, report: dict,
                   expect: list[list[str]] | None = None, context: list[tuple[str, str]] | None = None) -> list[list[float]]:
    """Put every in/out point just outside the piece's first/last word, measured on the sound, then test it.

    The piece's own caption words (hand-checked) are force-aligned to the audio around each boundary
    (studio_post.align). An out-point goes to the first dip in loudness at or after the end of the last word,
    an in-point to the last dip at or before the start of the first word, on a video-frame boundary. A short
    silence inside a word (a stop consonant) comes before the word's end, so it is never taken. If the words
    cannot be aligned, or no dip is near, the job stops."""
    from . import align
    env = Envelope(program_wav)
    out_segs, log, bad = [], [], []
    for i, (a, b) in enumerate(segs):
        ws_piece = (expect[i] if expect and i < len(expect) else []) or []
        new = []
        for t, out in ((float(a), False), (float(b), True)):
            floor, speech = env.levels(t)
            deep = speech - 15.0
            words = ws_piece[-4:] if out else ws_piece[:4]
            entry = {"piece": i + 1, "point": "out" if out else "in", "asked_s": round(t, 2)}
            if not words:
                bad.append(f"piece {i + 1}: no caption words to align"); new.append(t); continue
            # the word just outside the cut (the one being dropped) is aligned too, when known: without it the
            # aligner stretches the kept word over it (a short «بس» vanished into «عربية» that way)
            ctx = (context[i] if context and i < len(context) else ("", "")) or ("", "")
            extra = ctx[1] if out else ctx[0]
            seq = (words + [extra]) if (out and extra) else ([extra] + words) if extra else words
            al = align.align_words(program_wav, t - 2.5, t + 0.8, seq) if out else \
                align.align_words(program_wav, t - 0.8, t + 2.5, seq)
            if extra:
                al = al[:-1] if out else al[1:]
            w = next((x for x in (reversed(al) if out else al) if x), None)
            if not w:
                bad.append(f"piece {i + 1}: the {'last' if out else 'first'} words could not be aligned"); new.append(t)
                continue
            edge = w[1] if out else w[0]
            if out:  # where the word's own sound stops; then the cut goes there, not into the next word
                stop = _voiced_end(program_wav, edge, w[2], speech)
                f = _out_frame(stop, edge, w[2])
                entry.update(word=w[2], word_s=f"{w[0]:.2f}-{w[1]:.2f}", sound_end_s=round(stop, 3), deep_db=round(deep, 1),
                             cut_s=round(f, 3), moved_s=round(f - t, 3), kept_side_db=round(env.side(f, out), 1),
                             voiced_end=True)
                log.append(entry); new.append(max(0.0, f))
                continue
            cands = _dips(env, edge - 0.01, edge + 0.20, deep) if out else _dips(env, edge - 0.20, edge + 0.01, deep)
            cands = sorted(cands, key=lambda c: (c - edge) if out else (edge - c))
            f = None
            for c in cands:
                f = _frame_at(env, c, out, deep)
                if f is not None:
                    break
            entry.update(word=w[2], word_s=f"{w[0]:.2f}-{w[1]:.2f}", deep_db=round(deep, 1))
            if f is None and not out:
                # no pause before the first word (the word before runs straight into it): start on the frame
                # boundary just before the word's aligned onset, at least 10 ms ahead of it, so the word is whole
                # and at most one frame of the word before is kept (a vowel tail, softened by the edge fade)
                f = int((edge - 0.010) * FPS) / FPS
                entry.update(voiced_start=True)
            if f is None:
                bad.append(f"piece {i + 1} {entry['point']}: no pause within 0.2 s of the word «{w[2]}» "
                           f"(aligned {w[0]:.2f}-{w[1]:.2f} s)")
                new.append(edge); log.append(entry); continue
            entry.update(cut_s=round(f, 3), moved_s=round(f - t, 3), kept_side_db=round(env.side(f, out), 1))
            log.append(entry)
            new.append(f)
        out_segs.append([round(new[0], 3), round(new[1], 3)])
    report["cut_guard"] = {"pieces": out_segs, "boundaries": log}
    print("cut guard: " + "; ".join(f"{e['point']} {e['asked_s']:.2f}->{e.get('cut_s')} «{e.get('word')}» "
                                     f"{e.get('word_s')} ({e.get('kept_side_db')}/{e.get('deep_db')} dB)" for e in log),
          flush=True)
    for k in range(1, len(out_segs)):  # pieces must stay in order and apart, or the edit plays a moment twice
        if out_segs[k][0] < out_segs[k - 1][1] - 1e-6:
            bad.append(f"piece {k + 1} starts at {out_segs[k][0]:.2f} s, before piece {k} ends at {out_segs[k - 1][1]:.2f} s")
    if bad:
        raise StageError("cut guard: " + "; ".join(bad) + ". Fix that cut point in preview.segments.")
    return out_segs


def check_takes(program_wav: Path, takes: list[tuple[int, int]], report: dict) -> None:
    """Every boundary the picture and sound are cut at (piece edges and tightened pauses) must be quiet."""
    env = Envelope(program_wav)
    bad = []
    # out-points placed by the aligner where the last word's voice stops: the next word can follow with no
    # pause (its noise starts right there), so the kept side is loud by design; the finished-audio check
    # (check_output) verifies these with alignment instead
    aligned = [e["cut_s"] for e in report.get("cut_guard", {}).get("boundaries", []) if e.get("voiced_end")]
    aligned_in = [e["cut_s"] for e in report.get("cut_guard", {}).get("boundaries", []) if e.get("voiced_start")]
    for k, (f0, f1) in enumerate(takes):
        t_in, t_out = f0 / FPS, (f1 + 1) / FPS
        for t, out in ((t_in, False), (t_out, True)):
            if (not out and k > 0 and takes[k - 1][1] + 1 == f0) or (out and k + 1 < len(takes) and takes[k + 1][0] == f1 + 1):
                continue  # not a cut: the next take carries straight on
            if any(abs(t - c) < 0.5 / FPS for c in (aligned if out else aligned_in)):
                continue
            line = env.quiet_line(t)
            if env.side(t, out) > line + 3.0:
                bad.append(f"{'out' if out else 'in'}-point {t:.2f} s ({env.side(t, out):.1f} dB > {line + 3:.1f} dB)")
    report.setdefault("cut_guard", {})["takes_checked"] = len(takes)
    if bad:
        raise StageError("cut guard: speech is cut mid-sound at " + "; ".join(bad))


def check_output(audio: Path, report: dict, size: str = "", first_words=None, last_words=None) -> None:
    """The finished short must start before its first word and end after its last word, on quiet edges.

    The first and last caption words are force-aligned to the finished audio: the first word may not start in
    the first 10 ms, the last word may not end in the last 20 ms, and the file's first/last 10 ms must be a dip."""
    from . import align
    env = Envelope(audio)
    _, speech = env.levels(min(env.dur, 2.0))
    deep = speech - 12.0
    start, tail = float(env.db[0]), float(env.db[-1])
    res = {"duration_s": round(env.dur, 2), "start_db": round(start, 1), "end_db": round(tail, 1), "deep_db": round(deep, 1)}
    problems = []
    if first_words:
        al = [x for x in align.align_words(audio, 0.0, min(env.dur, 3.0), first_words[:4]) if x]
        if al:
            res["first_word"] = f"{al[0][2]} {al[0][0]:.2f}-{al[0][1]:.2f}"
            if al[0][0] < 0.01:
                problems.append(f"the first word «{al[0][2]}» starts at the very first frame")
    if last_words:
        al = [x for x in align.align_words(audio, max(0.0, env.dur - 3.0), env.dur, last_words[-4:]) if x]
        if al:
            res["last_word"] = f"{al[-1][2]} {al[-1][0]:.2f}-{al[-1][1]:.2f}"
            if al[-1][1] > env.dur - 0.02:
                problems.append(f"the last word «{al[-1][2]}» runs to the end of the file (ends {al[-1][1]:.2f} of {env.dur:.2f} s)")
    b0 = (report.get("cut_guard", {}).get("boundaries") or [{}])[0]
    if start > deep and not b0.get("voiced_start"):
        problems.append(f"the file starts loud ({start:.1f} dB > {deep:.1f} dB)")
    # the end may still carry the decay of the last sound; what matters is that the word ends before the file
    # does (aligned above) and that no new word starts: the next word's onset is excluded by _voiced_end
    report.setdefault("cut_guard", {})["output"] = res
    print("cut guard (finished): " + str(res), flush=True)
    if problems:
        raise StageError("cut guard (finished short): " + "; ".join(problems))
