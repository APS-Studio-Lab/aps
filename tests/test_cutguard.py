"""The cut guard must never end a piece inside its last word or start it inside its first word.

The audio here is synthetic: words are tones, and «akter» has a 60 ms silent stop closure in the middle
(like the «ت» of «أكتر»), followed by its last syllable. The aligner is mocked with the true word edges."""
import sys
import types
import wave
from pathlib import Path

import numpy as np
import pytest

sys.modules.setdefault("faster_whisper", types.ModuleType("faster_whisper"))
from studio_post import cutguard  # noqa: E402
from studio_post.util import StageError  # noqa: E402

SR = 48000
# word: (start, end, [silent gaps inside the word])
WORDS = {"a": (1.00, 1.59, []), "akter": (1.64, 2.20, [(1.86, 1.92)]), "c": (2.24, 2.80, [])}


def _wav(tmp: Path) -> Path:
    x = np.random.default_rng(1).normal(0, 0.0008, int(SR * 4)).astype(np.float32)
    t = np.arange(len(x)) / SR
    for a, b, gaps in WORDS.values():
        m = (t >= a) & (t < b)
        for g0, g1 in gaps:
            m &= ~((t >= g0) & (t < g1))
        x[m] += 0.3 * np.sin(2 * np.pi * 180 * t[m])
    p = tmp / "p.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
    return p


def _mock_align(monkeypatch):
    from studio_post import align
    monkeypatch.setattr(align, "align_words",
                        lambda wav, t0, t1, ws: [(WORDS[w][0], WORDS[w][1], w) if w in WORDS else None for w in ws])


def test_out_point_after_the_stop_closure(tmp_path, monkeypatch):
    """Asked to end at 1.88 (inside the closure of «akter»): the cut must land after the word's real end."""
    _mock_align(monkeypatch)
    a, b = cutguard.guard_segments(_wav(tmp_path), [(0.95, 1.88)], {}, {}, [["a", "akter"]])[0]
    assert 2.19 <= b <= 2.245
    assert a <= 1.0


def test_in_point_before_the_first_word(tmp_path, monkeypatch):
    _mock_align(monkeypatch)
    a, b = cutguard.guard_segments(_wav(tmp_path), [(1.70, 2.78)], {}, {}, [["akter", "c"]])[0]
    assert 1.59 <= a <= 1.645


def test_refuses_when_words_cannot_be_aligned(tmp_path, monkeypatch):
    _mock_align(monkeypatch)
    with pytest.raises(StageError):
        cutguard.guard_segments(_wav(tmp_path), [(1.0, 2.2)], {}, {}, [["zzz"]])


def test_out_point_stops_before_the_next_words_noise(tmp_path):
    """Voiced «akter» runs into the next word's «ف» (noise) with no pause: cut where the noise begins."""
    t = np.arange(int(16000 * 1.0)) / 16000
    x = np.where(t < 0.50, 0.3 * np.sin(2 * np.pi * 150 * t), 0.0)
    noise = np.random.default_rng(2).normal(0, 0.06, len(t))
    x = np.where((t >= 0.50) & (t < 0.60), noise, x)
    x = np.where(t >= 0.60, 0.3 * np.sin(2 * np.pi * 160 * t), x)
    p = tmp_path / "v.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
    end = cutguard._voiced_end(p, 0.42, "أكتر", -12.0)
    assert 0.49 <= end <= 0.52


def test_take_check_accepts_an_aligned_out_point_with_no_pause(tmp_path):
    """A cut placed at the end of a word's voice is loud on the kept side; check_takes must not refuse it,
    but must still refuse an unguarded loud cut."""
    p = _wav(tmp_path)
    f1 = int(round(2.20 * cutguard.FPS)) - 1          # out at 2.20 s, the end of «akter», loud on the kept side
    rep = {"cut_guard": {"boundaries": [{"point": "out", "cut_s": (f1 + 1) / cutguard.FPS, "voiced_end": True}]}}
    cutguard.check_takes(p, [(int(0.5 * cutguard.FPS), f1)], rep)
    with pytest.raises(StageError):
        cutguard.check_takes(p, [(int(0.5 * cutguard.FPS), f1)], {})


def test_in_point_with_no_pause_starts_just_before_the_word(tmp_path, monkeypatch):
    """«akter» follows «a» with only 50 ms between; force «a» to run into it: the cut starts the piece on the
    frame boundary before «akter»'s onset, never inside it, and the take check accepts it."""
    global WORDS
    old = dict(WORDS)
    WORDS = {"a": (1.00, 1.64, []), "akter": (1.64, 2.20, [(1.86, 1.92)]), "c": (2.24, 2.80, [])}
    try:
        p = _wav(tmp_path)
        _mock_align(monkeypatch)
        rep = {}
        segs = cutguard.guard_segments(p, [[1.64, 2.80]], {}, rep, [["akter", "c"]])
        assert 1.64 - 0.045 <= segs[0][0] <= 1.64 - 0.010
        assert rep["cut_guard"]["boundaries"][0].get("voiced_start")
    finally:
        WORDS = old


def test_voiceless_ending_is_never_rounded_into_its_hiss():
    """«الكاوتش» ends in «ش»: its hiss runs to the stop, so the frame boundary must be at or after it."""
    stop = 332.23
    f = cutguard._out_frame(stop, 332.18, "الكاوتش.")
    assert f >= stop and f - stop < 1 / cutguard.FPS
    g = cutguard._out_frame(270.935, 270.86, "أكتر.")      # voiced «ر»: at or before the next word's noise
    assert g <= 270.935


def test_voiced_into_voiced_stops_at_the_dip_not_in_the_next_word(tmp_path):
    """«إكلينيكيًا» runs into «وطبعًا» with no pause and no noise: the out-point is the dip between them."""
    import numpy as np, wave
    sr = 16000; t = np.arange(int(1.0 * sr)) / sr
    env = np.where(t < 0.5, 1.0, 1.0); env[(t > 0.52) & (t < 0.535)] = 0.25      # a small dip at 0.52-0.535
    x = (0.3 * env * np.sin(2 * np.pi * 140 * t)).astype(np.float32)
    p = tmp_path / "vv.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes((x * 32767).astype(np.int16).tobytes())
    stop = cutguard._voiced_end(p, 0.50, "إكلينيكيًا", -10.0)
    assert 0.515 <= stop <= 0.54
