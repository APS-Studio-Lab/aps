"""Cut stretches out of a FINISHED render, without re-rendering from the source (minutes, not half an hour).

python scripts/trim_finished.py <in.mp4> <out.mp4> "A-B,C-D" [--force]

A-B are seconds of <in.mp4> to remove ("A-B!" accepts that one cut at its least loud spot, no pause needed) (as read off its word transcript). Each edge is moved to the quietest
video-frame boundary near it (A: up to 0.25 s earlier or 0.10 s later; B: up to 0.10 s earlier or 0.25 s later),
measured on the file's own sound, so no word is cut in half. If an edge has no quiet spot near it (one word runs
straight into the next), the script stops and says where, unless --force. Picture and sound are cut at the same
frame boundaries, joined with 12 ms sound fades, and encoded at CRF 16 (visually lossless). A report and the
word transcript of the result are written next to <out.mp4>, so the result can be checked word by word.

With an empty cut list it only writes the word transcript of <in.mp4> (to plan the cut).
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
FPS = 30
SR = 16000


def pcm(path: Path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", str(SR),
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32)


def db_at(x: np.ndarray, t: float, half: float = 0.010) -> float:
    a, b = max(0, int((t - half) * SR)), min(len(x), int((t + half) * SR))
    f = x[a:b]
    return float(20 * np.log10(np.sqrt((f ** 2).mean()) + 1e-9)) if len(f) else -120.0


def speech_level(x: np.ndarray) -> float:
    hop = SR // 100
    d = np.array([20 * np.log10(np.sqrt((x[k:k + hop] ** 2).mean()) + 1e-9) for k in range(0, len(x) - hop, hop)])
    return float(np.percentile(d[d > -60], 70)) if (d > -60).any() else -20.0


def snap(x: np.ndarray, t: float, lo: float, hi: float, quiet: float) -> tuple[float, float]:
    """A frame boundary in [lo, hi] for an edge asked at t: the quiet one nearest to t (so no neighbouring word
    is swallowed), else the least loud one; and its level in dB."""
    cands = [k / FPS for k in range(int(lo * FPS), int(hi * FPS) + 2) if lo - 1e-6 <= k / FPS <= min(hi, len(x) / SR)]
    if not cands:
        return t, db_at(x, t)
    lv = {c: db_at(x, c) for c in cands}
    q = [c for c in cands if lv[c] <= quiet]
    best = min(q, key=lambda c: abs(c - t)) if q else min(cands, key=lambda c: (lv[c], abs(c - t)))
    return best, lv[best]


def transcript(media: Path, out_prefix: Path) -> list[dict]:
    import os
    if os.environ.get("TRIM_NO_WORDS"):   # local tests without the speech model
        return []
    from studio_post.captions import phrases, transcribe
    words = transcribe(media, Path(f"{out_prefix}.words.json"))
    lines = [f"{p[0]['start']:8.2f} {p[-1]['end']:8.2f}  " + " ".join(w["w"] for w in p)
             for p in phrases(words, max_words=10, max_s=6.0, gap_s=0.5)]
    Path(f"{out_prefix}.words.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return words


def main() -> None:
    src, dst, spec = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3].strip()
    force = "--force" in sys.argv[4:]
    if not spec:
        transcript(src, dst.with_suffix(""))
        print("transcript only")
        return
    # "A-B!" = this cut is accepted at its least loud spot even with no real pause (words that run together)
    cuts = sorted((float(c.strip().rstrip("!").split("-")[0]), float(c.strip().rstrip("!").split("-")[1]),
                   c.strip().endswith("!")) for c in spec.split(",") if c.strip())
    x = pcm(src)
    dur = len(x) / SR
    speech = speech_level(x)
    quiet = speech - 15.0
    report, bad, keep, t = {"speech_db": round(speech, 1), "cuts": []}, [], [], 0.0
    for a, b, ok in cuts:
        if not (0 <= a < b <= dur + 0.05):
            bad.append(f"{a}-{b}: outside the file (0-{dur:.2f} s)")
            continue
        # a forced cut has no pause to find: it stays within 40 ms of the times asked (read off the word timings),
        # at the least loud frame boundary there, so it never reaches into the neighbouring word
        wa, wb = (0.04, 0.04) if ok else (0.25, min(0.10, (b - a) / 3))
        a2, da = snap(x, a, max(t, a - wa), a + (0.04 if ok else wb), quiet)
        b2, dbb = snap(x, b, max(a2 + 1 / FPS, b - (0.04 if ok else wb)), b + (0.04 if ok else 0.25), quiet)
        entry = {"asked": [a, b], "forced": ok, "cut": [round(a2, 3), round(b2, 3)], "edge_db": [round(da, 1), round(dbb, 1)]}
        for name, v, lvl in (("start", a2, da), ("end", b2, dbb)):
            if lvl > quiet and not ok:
                bad.append(f"{a}-{b}: no pause near the {name} ({v:.2f} s is {lvl:.0f} dB, speech {speech:.0f} dB)")
        report["cuts"].append(entry)
        if a2 > t:
            keep.append((t, a2))
        t = max(t, b2)
    keep.append((t, dur))
    if bad and not force:
        raise SystemExit("STOPPED: " + "; ".join(bad) + ". Move that cut, or pass --force.")
    report["warnings"] = bad
    parts, fc = [], []
    for i, (a, b) in enumerate(keep):
        fc.append(f"[0:v]trim=start={a:.4f}:end={b:.4f},setpts=PTS-STARTPTS[v{i}]")
        fade = f",afade=t=in:d=0.012,afade=t=out:st={max(0.0, b - a - 0.012):.4f}:d=0.012"
        fc.append(f"[0:a]atrim=start={a:.4f}:end={b:.4f},asetpts=PTS-STARTPTS{fade}[a{i}]")
        parts.append(f"[v{i}][a{i}]")
    fc.append("".join(parts) + f"concat=n={len(keep)}:v=1:a=1[v][a]")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-filter_complex", ";".join(fc), "-map", "[v]",
                    "-map", "[a]", "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p",
                    "-r", str(FPS), "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(dst)], check=True)
    y = pcm(dst)
    report["kept"] = [[round(a, 3), round(b, 3)] for a, b in keep]
    report["seconds"] = [round(dur, 2), round(len(y) / SR, 2)]
    words = transcript(dst, dst.with_suffix(""))
    report["first_words"] = " ".join(w["w"] for w in words[:4])
    report["last_words"] = " ".join(w["w"] for w in words[-4:])
    dst.with_suffix(".trim.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"trimmed {len(cuts)} cut(s): {dur:.2f} s -> {len(y) / SR:.2f} s; warnings: {len(bad)}")


if __name__ == "__main__":
    main()
