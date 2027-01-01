"""Word times of a media file (Whisper large-v3), as JSON [{w,start,end,p}]."""
import json, sys
from faster_whisper import WhisperModel

m = WhisperModel("large-v3", device="cpu", compute_type="int8")
segs, _ = m.transcribe(sys.argv[1], language="ar", word_timestamps=True, condition_on_previous_text=False, vad_filter=True)
json.dump([{"w": w.word.strip(), "start": round(w.start, 3), "end": round(w.end, 3), "p": round(w.probability, 2)}
           for s in segs for w in s.words], open(sys.argv[2], "w"), ensure_ascii=False)
