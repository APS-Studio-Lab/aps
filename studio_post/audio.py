"""Cut the program audio on the same frame boundaries as the picture, then master it."""
from __future__ import annotations

from pathlib import Path

from .util import FPS, run


def cut_and_master(program: Path, takes: list[tuple[int, int]], work: Path, lufs: float = -14.0,
                   edge_fade: float = 0.0) -> tuple[Path, Path]:
    parts = "+".join(f"between(t,{f0 / FPS:.5f},{(f1 + 1) / FPS - 1e-5:.5f})" for f0, f1 in takes)
    script = work / "aselect.txt"
    # aselect keeps or drops whole audio frames (about 1024 samples, ~21 ms): a cut could carry the first sound of
    # the next word. Split into 96-sample frames first (2 ms at 48 kHz), so the sound is cut where the picture is.
    script.write_text(f"asetnsamples=n=96:p=0,aselect='{parts}',asetpts=N/SR/TB")
    cut = work / "voice_cut.wav"
    run(["ffmpeg", "-v", "error", "-y", "-i", str(program), "-/filter:a", str(script), str(cut)])
    master = work / "voice_master.wav"
    run(["ffmpeg", "-v", "error", "-y", "-i", str(cut), "-af",
         f"highpass=f=80,acompressor=threshold=-20dB:ratio=3:attack=5:release=120:makeup=2,"
         f"loudnorm=I={lufs}:TP=-1.5:LRA=7" + _edges(takes, edge_fade), "-ar", "48000", "-c:a", "pcm_s16le", str(master)])
    return cut, master


def _edges(takes: list[tuple[int, int]], f: float) -> str:
    """A window cut out of a longer talk (a short): fade its first and last few hundredths of a second, so the
    cut lands on silence instead of clicking."""
    if f <= 0:
        return ""
    dur = sum(b - a + 1 for a, b in takes) / FPS
    return f",afade=t=in:d={f:.3f},afade=t=out:st={max(0.0, dur - f):.3f}:d={f:.3f}"
