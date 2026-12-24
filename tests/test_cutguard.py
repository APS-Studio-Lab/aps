"""The cut guard must move a cut out of a word onto the word's edge, and refuse a cut it cannot fix."""
import sys, types, wave
from pathlib import Path
import numpy as np
import pytest

sys.modules.setdefault("faster_whisper", types.ModuleType("faster_whisper"))
from studio_post import cutguard  # noqa: E402
from studio_post.util import StageError  # noqa: E402

SR = 48000
WORDS = [(1.00, 1.60, "a"), (1.62, 2.30, "b"), (2.90, 3.50, "c")]  # b and c: a real pause between them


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
    segs = cutguard.guard_segments(p, [(1.30, 2.20)], {}, rep)  # starts inside "a", ends inside "b"
    a, b = segs[0]
    assert a <= 1.01 and b >= 2.29 and b <= 2.45


def test_refuses_when_no_quiet_edge(tmp_path, monkeypatch):
    monkeypatch.setattr(cutguard, "words", lambda *a, **k: WORDS)
    p = _wav(tmp_path)
    with pytest.raises(StageError):
        cutguard.guard_segments(p, [(1.0, 2.0)], {"max_move_s": 0.1}, {})
