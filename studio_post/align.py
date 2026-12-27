"""Forced alignment: where exactly each known word starts and ends in the audio.

Whisper's word times are guesses from a language model and land ~0.1-0.3 s off; on Arabic they often end a word
at a stop consonant's closure (the silent "t" of «أكتر») and drop the last syllable. Here the hand-checked caption
words are aligned to the sound itself with a CTC acoustic model (torchaudio MMS_FA, 1,100+ languages, romanized
with uroman). Speech around the words that is not in the text is absorbed by star tokens, so a window may start
or end inside other words.
"""
from __future__ import annotations

import re
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np

SR = 16000


@lru_cache(maxsize=1)
def _bundle():
    import torch
    import torchaudio
    torch.set_num_threads(max(1, (torch.get_num_threads() or 2)))
    b = torchaudio.pipelines.MMS_FA
    return b.get_model(with_star=True).eval(), b.get_tokenizer(), b.get_aligner(), b.get_dict(star="*")


@lru_cache(maxsize=1)
def _uroman():
    import uroman
    return uroman.Uroman()


def romanize(word: str) -> str:
    """One word as MMS_FA characters (a-z and apostrophe)."""
    s = _uroman().romanize_string(word)
    s = s.lower().replace("’", "'")
    s = re.sub(r"[^a-z']", "", s)
    return s


def _pcm(wav: Path, t0: float, t1: float) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(0.0, t0):.3f}", "-to", f"{t1:.3f}", "-i", str(wav),
                          "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def align_words(wav: Path, t0: float, t1: float, words: list[str]) -> list[tuple[float, float, str] | None]:
    """(start, end, word) in seconds of `wav` for each word, None for a word with no romanizable letters."""
    import torch
    model, tok, aligner, dic = _bundle()
    t0 = max(0.0, t0)          # a piece that starts at the top of the file: ffmpeg cannot read before 0
    x = _pcm(wav, t0, t1)
    rom = [romanize(w) for w in words]
    keep = [i for i, r in enumerate(rom) if r and all(c in dic for c in r)]
    if not keep:
        return [None] * len(words)
    text = ["*"] + [rom[i] for i in keep] + ["*"]
    with torch.inference_mode():
        em, _ = model(torch.from_numpy(x)[None])
    spans = aligner(em[0], tok(text))
    sec = x.shape[0] / em.shape[1] / SR
    out: list = [None] * len(words)
    for k, i in enumerate(keep):
        sp = spans[k + 1]
        out[i] = (t0 + sp[0].start * sec, t0 + sp[-1].end * sec, words[i])
    return out
