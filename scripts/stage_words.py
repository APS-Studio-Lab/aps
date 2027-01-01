"""Word times of stretches of a media file (Whisper large-v3), as JSON [{w,start,end,p}] in the file's own seconds.

python scripts/stage_words.py <media> <out.json> [a-b,a-b,...]   (no stretches: the whole file)
"""
import json, subprocess, sys
import numpy as np
from faster_whisper import WhisperModel

media, out = sys.argv[1:3]; spans = [tuple(map(float, s.split('-'))) for s in sys.argv[3].split(',')] if len(sys.argv) > 3 and sys.argv[3] else [(0, None)]
m = WhisperModel("large-v3", device="cpu", compute_type="int8"); res = []
for a, b in spans:
    cut = ["-ss", str(a)] + (["-to", str(b)] if b else [])
    pcm = subprocess.run(["ffmpeg", "-v", "error", *cut, "-i", media, "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"], check=True, capture_output=True).stdout
    segs, _ = m.transcribe(np.frombuffer(pcm, np.float32), language="ar", word_timestamps=True, condition_on_previous_text=False)
    res += [{"w": w.word.strip(), "start": round(a + w.start, 3), "end": round(a + w.end, 3), "p": round(w.probability, 2)} for s in segs for w in s.words]
json.dump(res, open(out, "w"), ensure_ascii=False)
