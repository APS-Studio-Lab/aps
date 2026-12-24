"""The cut guard must move a cut out of a word onto the word's edge, and refuse a cut it cannot fix."""
import sys, types, wave
from pathlib import Path
import numpy as np
import pytest

sys.modules.setdefault("faster_whisper", types.ModuleType("faster_whisper"))
from studio_post import cutguard  # noqa: E402
from studio_post.util import StageError  # noqa: E402

SR = 48000
WORDS = [(1.00, 1.59, "a"), (1.64, 2.30, "b"), (2.90, 3.50, "c")]  # a and b nearly touch (50 ms)


def _wav(tmp: Path) -> Path:
    x = np.random.default_rng(1).normal(0, 0.0008, int(SR * 5)).astype(np.float32)
    t = np.arange(len(x)) / SR
    for a, b, _ in WORDS:
        m = (t >= a) & (t < b)
        x[m] += 0.3 * np.sin(2 * np.pi * 180 * t[m])
    p = tmp / "p.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
    return p


def test_snaps_out_of_a_word(tmp_path, monkeypatch):
    monkeypatch.setattr(cutguard, "words", lambda *a, **k: WORDS)
    p, rep = _wav(tmp_path), {}
    segs = cutguard.guard_segments(p, [(1.30, 2.20)], {}, rep, [("a", "b")])  # starts inside "a", ends inside "b"
    a, b = segs[0]
    assert a <= 1.01 and b >= 2.29 and b <= 2.45


def test_refuses_when_the_word_is_not_heard(tmp_path, monkeypatch):
    monkeypatch.setattr(cutguard, "words", lambda *a, **k: WORDS)
    p = _wav(tmp_path)
    with pytest.raises(StageError):
        cutguard.guard_segments(p, [(1.0, 3.2)], {}, {}, [("a", "zzz")])  # not heard, and t is inside a word


def test_out_point_between_touching_words(tmp_path, monkeypatch):
    """a and b nearly touch (50 ms): the out-point after a must land in that gap, not inside b."""
    monkeypatch.setattr(cutguard, "words", lambda *a, **k: WORDS)
    p = _wav(tmp_path)
    a, b = cutguard.guard_segments(p, [(0.9, 1.55)], {}, {}, [("a", "a")])[0]
    assert 1.59 <= b <= 1.645


def test_misheard_last_word_is_kept(tmp_path, monkeypatch):
    """The caption says the piece ends on «b», Whisper heard it as «x»: the cut goes after it, never before it."""
    ws = [(1.00, 1.59, "a"), (1.64, 2.95, "x"), (2.95, 3.50, "c")]  # "b" missed, merged into the next word
    monkeypatch.setattr(cutguard, "words", lambda *a, **k: ws)
    p = _wav(tmp_path)
    a, b = cutguard.guard_segments(p, [(0.9, 2.2)], {}, {}, [("a", "b")])[0]
    assert b >= 2.29
