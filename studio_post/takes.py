"""Raw phone clips -> chosen takes -> one assembled video.

    python -m studio_post.takes plan     <clips_dir> <script> <out_dir> [--max-minutes N]
    python -m studio_post.takes assemble <clips_dir> <plan.json> <out.mp4>

plan: transcribes every clip with word timings (Whisper, on this machine), matches each utterance to the
script loosely, and decides per utterance: keep, retake (an earlier attempt of a line said again later),
fragment (false start), meta ("again", "wait") or unscripted (kept, flagged). Writes plan.json and plan.md for
the presenter to approve. Nothing is cut until he does.

assemble: cuts the kept utterances out of the clips (with a little air) and joins them into one file at full
quality, which then goes through the normal pipeline (edit.mode: keep).
"""
from __future__ import annotations

import os
import argparse
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np

from .util import StageError

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv"}
AUDIO_EXT = {".m4a", ".wav", ".mp3", ".aac", ".flac"}
META = {"تاني", "تانى", "استنى", "استني", "معلش", "ثانية", "ثانيه", "كت", "cut", "اعيد", "هعيد", "نعيد", "اعيدها",
        "مرة", "غلط", "لا لا"}


# ---------- text ----------

def norm(w: str) -> str:
    w = re.sub(r"[ً-ْـ]", "", w)
    w = w.translate(str.maketrans("أإآىةؤئ", "اااىهوي")).replace("ى", "ي")
    w = re.sub(r"[^\w]", "", w.lower())
    for p in ("وال", "بال", "فال", "لل", "ال"):
        if w.startswith(p) and len(w) > len(p) + 2:
            w = w[len(p):]
            break
    if len(w) > 3 and w[0] in "وفب":
        w = w[1:]
    return w[:5]


def script_tokens(path: Path) -> tuple[list[str], list[str], list[int]]:
    """Spoken Arabic lines of the script (stage directions dropped). Returns normalized tokens, raw tokens and
    the line number of each token."""
    if path.suffix.lower() == ".docx":
        import docx  # python-docx
        text = "\n".join(p.text for p in docx.Document(str(path)).paragraphs)
    else:
        text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    # the spoken part starts at the script heading when the document also holds research notes
    for i, ln in enumerate(lines):
        if re.match(r"^\s*(Script|السكريبت|سكريبت)\b", ln.strip(), re.I):
            lines = lines[i + 1:]
            break
    nt, rt, li = [], [], []
    for k, ln in enumerate(lines):
        s = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", ln)  # (Visual: ...) and [notes]
        if not re.search(r"[؀-ۿ]", s):
            continue
        for tok in s.split():
            n = norm(tok)
            if n:
                nt.append(n); rt.append(tok); li.append(k)
    if len(nt) < 50:
        raise StageError(f"script looks empty or unreadable: {path.name}")
    return nt, rt, li


# ---------- audio / transcription ----------

def clip_list(d: Path) -> list[Path]:
    clips = [p for p in d.iterdir() if p.suffix.lower() in VIDEO_EXT]
    if not clips:
        raise StageError(f"no video clips in {d}")

    def when(p: Path):
        try:
            tags = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags=creation_time",
                                              "-of", "json", str(p)], capture_output=True, text=True).stdout)
            return (tags.get("format", {}).get("tags", {}).get("creation_time") or "", p.name)
        except Exception:
            return ("", p.name)
    return sorted(clips, key=when)


def voice_file(d: Path) -> Path | None:
    """A separately recorded voice (lapel/phone recorder) in the clips folder, if any."""
    a = sorted(p for p in d.iterdir() if p.suffix.lower() in AUDIO_EXT)
    return a[0] if a else None


def sync_any(clip: Path, voice: Path) -> tuple[float, float]:
    """Offset so that voice time = clip time + offset. Handles partial overlap (either recording may start or
    stop first): normalised cross-correlation over every lag with at least 90 s of shared audio, scored on
    the overlap only. Fails loudly when the match is weak."""
    from scipy.signal import fftconvolve
    from .ingest import _envelope, _pcm
    cam, vo = _envelope(_pcm(clip, 1000)), _envelope(_pcm(voice, 1000))
    full = fftconvolve(vo, cam[::-1], "full")            # lag k: cam[j] vs vo[j + k - (len(cam)-1)]
    ov = fftconvolve(np.ones(len(vo)), np.ones(len(cam)), "full")
    minov = min(9000, len(cam), len(vo))
    corr = np.where(ov >= minov - 0.5, full / np.maximum(ov, 1), -1.0)
    i = int(np.argmax(corr)); score = float(corr[i])
    far = np.abs(np.arange(len(corr)) - i) > 200       # runner-up at least 2 s away from the peak
    runner = float(corr[far].max()) if far.any() else 0.0
    if score < 0.45 or score - runner < 0.15:
        raise StageError(f"voice sync is unreliable (match {score:.2f}, runner-up {runner:.2f}, "
                         f"overlap {ov[i]/100:.0f}s)")
    off = (i - (len(cam) - 1)) / 100
    return off, score


def duration(p: Path) -> float:
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                 str(p)], capture_output=True, text=True, check=True).stdout.strip())


def clip_audio_cmd(c: Path, sync: dict, limit: float | None) -> list[str]:
    """ffmpeg input args giving the audio for clip c on the clip's own timeline: the separate voice recording
    when it was synced to this clip, otherwise the camera's sound."""
    lim = ["-t", f"{limit:.3f}"] if limit else []
    if c.name in sync and sync[c.name][1] >= 0:
        v, off = sync[c.name]
        return ["-ss", f"{off:.4f}", *lim, "-i", str(v)]
    return [*lim, "-i", str(c)]


def transcribe_clips(clips: list[Path], work: Path, sync: dict | None = None,
                     limit: float | None = None) -> list[dict]:
    """One audio file for all clips (faster than one model pass each), then words mapped back to clips."""
    from faster_whisper import WhisperModel
    work.mkdir(parents=True, exist_ok=True)
    offs, t = [], 0.0
    pcm = []
    for c in clips:
        a = subprocess.run(["ffmpeg", "-v", "error", *clip_audio_cmd(c, sync or {}, limit), "-vn", "-ac", "1",
                            "-ar", "16000", "-f", "f32le", "-"], capture_output=True, check=True).stdout
        x = np.frombuffer(a, np.float32)
        offs.append((t, c))
        pcm.append(x); pcm.append(np.zeros(16000, np.float32))  # 1 s of silence between clips
        t += len(x) / 16000 + 1.0
    audio = np.concatenate(pcm)
    try:
        model = WhisperModel("large-v3-turbo", device="cpu", compute_type="int8")
    except Exception:
        model = WhisperModel("large-v3", device="cpu", compute_type="int8")
    segs, _ = model.transcribe(audio, language="ar", word_timestamps=True, vad_filter=True,
                               vad_parameters={"min_silence_duration_ms": 300, "speech_pad_ms": 120},
                               condition_on_previous_text=False, beam_size=5)
    words = []
    for s in segs:
        for w in s.words or []:
            if not w.word.strip():
                continue
            ci = max(i for i, (o, _) in enumerate(offs) if o <= w.start)
            o, c = offs[ci]
            words.append({"w": w.word.strip(), "clip": c.name, "ci": ci, "s": round(w.start - o, 3),
                          "e": round(w.end - o, 3), "p": round(w.probability, 3)})
    return words


_LAST_CALL = 0.0


def _gemini_texts(audio: np.ndarray, k: int, glossary: list[str]) -> list[str]:
    """Text of k separate stretches of speech (each followed by 1 s of silence) in one request, in order."""
    import base64
    import io
    import wave
    from .thumbs import _gemini_json
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
    q = (f"This audio holds exactly {k} separate stretches of speech by one Egyptian presenter. Each stretch "
         "ends with a short BEEP tone: the beep is the only boundary, a pause inside a stretch is not a boundary. "
         "Transcribe EACH stretch exactly as spoken: Egyptian Arabic in Arabic script as "
         "said (no Modern Standard Arabic, no fixing), English words in Latin script, keep false starts, "
         "repetitions and unfinished sentences. Write [unclear] for a stretch you cannot make out. "
         f'Return JSON {{"segments": [{k} strings, in order]}}. Names that may occur: ' + ", ".join(glossary))
    import time
    global _LAST_CALL
    wait = 7.0 - (time.time() - _LAST_CALL)  # pace requests: the free tier allows only a few per minute
    if wait > 0:
        time.sleep(wait)
    _LAST_CALL = time.time()
    r = _gemini_json([{"text": q}, {"inline_data": {"mime_type": "audio/wav",
                                                    "data": base64.b64encode(buf.getvalue()).decode()}}],
                     "gemini-3.5-flash", timeout=180, tries=5)
    segs = [str(x).strip() for x in r.get("segments", [])]
    if len(segs) != k:
        raise StageError(f"Gemini returned {len(segs)} texts for {k} stretches")
    return segs


def gemini_takes(clips: list[Path], work: Path, sync: dict, limit: float | None, gap: float = 0.55,
                 join: float = 0.9) -> list[dict]:
    """Attempts (takes) per clip. The voice detector finds every stretch of speech (exact start and end, so
    cuts land in pauses); stretches closer than `join` seconds are one take (a breath inside a sentence).
    Gemini then writes the text of each take, several takes per request, told exactly how many to expect,
    so no stretch of speech can be lost or get another take's text."""
    if not os.environ.get("GEMINI_API_KEY", "").strip():
        raise StageError("no GEMINI_API_KEY (Whisper is used)")
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    from . import transcribe, brandkit
    gloss = transcribe.GLOSSARY + brandkit.glossary()
    work.mkdir(parents=True, exist_ok=True)
    out = []
    for ci, c in enumerate(clips):
        raw = subprocess.run(["ffmpeg", "-v", "error", *clip_audio_cmd(c, sync, limit), "-vn", "-ac", "1", "-ar",
                              "16000", "-f", "f32le", "-"], capture_output=True, check=True).stdout
        x = np.frombuffer(raw, np.float32)
        spans = [[d["start"] / 16000, d["end"] / 16000] for d in get_speech_timestamps(
            x, VadOptions(threshold=0.45, min_silence_duration_ms=int(gap * 1000), speech_pad_ms=60))]
        tk = []
        for sp in spans:
            if tk and sp[0] - tk[-1][1] < join:
                tk[-1][1] = sp[1]
            else:
                tk.append(list(sp))
        t = np.arange(int(0.3 * 16000)) / 16000
        sil = np.concatenate([np.zeros(4000, np.float32), (0.25 * np.sin(2 * np.pi * 880 * t)).astype(np.float32),
                              np.zeros(4000, np.float32)])  # silence, beep, silence: an unmistakable boundary
        # Whisper's words (exact timing, rougher text) check that Gemini's texts landed on the right takes
        wh = transcribe_clips([c], work / f"w{ci}", sync, limit)
        wtext = [" ".join(w["w"] for w in wh if a - 0.2 <= w["s"] <= b + 0.2) for a, b in tk]
        def ok(texts: list[str], idx: list[int]) -> bool:
            sims = [_overlap([norm(w) for w in wtext[j].split()], [norm(w) for w in texts[q].split()])
                    for q, j in enumerate(idx)]
            slid = 0
            for q, j in enumerate(idx):
                nb = [_overlap([norm(w) for w in wtext[j].split()], [norm(w) for w in texts[q + d].split()])
                      for d in (-1, 1) if 0 <= q + d < len(idx)]
                if nb and sims[q] < 0.25 and max(nb) > sims[q] + 0.2:
                    slid += 1
            return slid == 0

        def texts_for(idx: list[int]) -> list[str]:
            """Gemini texts for these takes; a batch whose texts slid onto neighbours is split and redone."""
            audio = np.concatenate([np.concatenate([x[int(tk[j][0] * 16000):int(tk[j][1] * 16000)], sil]) for j in idx])
            try:
                got = _gemini_texts(audio, len(idx), gloss)
            except Exception:
                got = None
            if got is not None and (len(idx) == 1 or ok(got, idx)):
                return got
            if len(idx) == 1:  # one take Gemini could not do: Whisper's rough text, flagged
                return [f"{wtext[idx[0]]} [CHECK: rough text]"]
            h = len(idx) // 2
            return texts_for(idx[:h]) + texts_for(idx[h:])

        i = 0
        while i < len(tk):
            idx, dur = [], 0.0
            while i < len(tk) and len(idx) < 6 and (dur + tk[i][1] - tk[i][0] <= 25 or not idx):
                idx.append(i); dur += tk[i][1] - tk[i][0]; i += 1
            batch = [tk[j] for j in idx]
            texts = texts_for(idx)
            for (a, b), t in zip(batch, texts):
                ws = [{"w": w, "ci": ci, "clip": c.name, "s": a, "e": b} for w in t.split()]
                timed = [[w["w"], round(w["s"], 2), round(w["e"], 2)] for w in wh if a - 0.2 <= w["s"] <= b + 0.2]
                out.append({"clip": c.name, "ci": ci, "s": round(a, 2), "e": round(b, 2), "text": t, "words": ws,
                            "timed_words": timed})
    return out


def utterances(words: list[dict], gap: float = 0.55) -> list[dict]:
    out, cur = [], []
    for w in words:
        if cur and (w["ci"] != cur[-1]["ci"] or w["s"] - cur[-1]["e"] >= gap):
            out.append(cur); cur = []
        cur.append(w)
    if cur:
        out.append(cur)
    return [{"clip": u[0]["clip"], "ci": u[0]["ci"], "s": u[0]["s"], "e": u[-1]["e"],
             "text": " ".join(w["w"] for w in u), "words": u} for u in out]


# ---------- matching and choosing ----------

def match(utts: list[dict], snt: list[str]) -> None:
    """For each utterance: where in the script it starts (token index), how much of it matches, and the script
    span it covers. Voting on offsets makes this fast and tolerant of skipped or changed words."""
    pos = defaultdict(list)
    for i, t in enumerate(snt):
        pos[t].append(i)
    for u in utts:
        toks = [norm(w["w"]) for w in u["words"]]
        toks = [t for t in toks if t]
        u["n"] = len(toks)
        votes = defaultdict(int)
        for j, t in enumerate(toks):
            for p in pos.get(t, ()):
                votes[p - j] += 1
        if not votes:
            u.update(score=0.0, at=-1, span=(-1, -1)); continue
        # smooth: a skipped or added word shifts the offset by one or two
        best_off, best = max(((o, sum(votes.get(o + d, 0) for d in (-2, -1, 0, 1, 2))) for o in votes),
                             key=lambda x: x[1])
        hit = sorted(p for j, t in enumerate(toks) for p in pos.get(t, ()) if abs(p - j - best_off) <= 2)
        u["score"] = round(min(1.0, best / max(1, len(toks))), 2)
        u["at"] = best_off
        u["span"] = (hit[0], hit[-1]) if hit else (-1, -1)


DANGLING = {norm(w) for w in ("لان", "لأن", "و", "كان", "اللي", "عشان", "بس", "في", "من", "على", "ان", "إن", "يعني")}


def _overlap(a: list[str], b: list[str]) -> float:
    """Share of a's words that b repeats in the same order."""
    from difflib import SequenceMatcher
    if not a:
        return 0.0
    m = SequenceMatcher(None, a, b, autojunk=False)
    return sum(bl.size for bl in m.get_matching_blocks()) / len(a)


def decide(utts: list[dict], min_score: float = 0.4) -> None:
    """Retakes are found by comparing attempts with each other (the presenter repeats a line until it is
    right, and often improvises around the script); the script only adds a hint of where a take belongs."""
    toks = [[t for t in (norm(w["w"]) for w in u["words"]) if t] for u in utts]
    for i, u in enumerate(utts):
        if "drop_by_restart" in u:
            u["decision"], u["why"] = "drop", f"part of an attempt restarted at #{u.pop('drop_by_restart') + 1}"
            continue
        u["decision"], u["why"] = "keep", ("script ~%d" % u["span"][0]) if u.get("score", 0) >= min_score else "off-script"
        ti = toks[i]
        if "unclear" in u["text"].lower() or not ti:
            u["why"] = "CHECK: speech the transcript could not make out"; continue
        if "[CHECK" in u["text"]:
            u["why"] = "CHECK: rough text"
        if "بسم الله" in u["text"]:
            u["decision"], u["why"] = "drop", "pre-roll (before the episode starts)"; continue
        if len(ti) <= 4 and any(norm(m) in set(ti) for m in META):
            u["decision"], u["why"] = "drop", "meta (instruction to self)"; continue
        if len(ti) <= 1:
            u["decision"], u["why"] = "drop", "fragment"; continue
        for j in range(i + 1, min(len(utts), i + 6)):
            if utts[j]["ci"] != u["ci"] or utts[j]["s"] - u["e"] > 60:
                break
            tj = toks[j]
            # the story moved on in between: a take unlike both means j is a new sentence, not a retake of i
            if any(_overlap(toks[k], ti) < 0.3 and _overlap(toks[k], tj) < 0.3 and len(toks[k]) > 2
                   for k in range(i + 1, j)):
                break
            r = _overlap(ti, tj)
            if r >= 0.55 and len(tj) >= 0.6 * len(ti):
                u["decision"], u["why"] = "drop", f"retake: said again at #{j + 1} ({r:.0%} the same)"
                lost = [w["w"] for w, t in zip(u["words"], [norm(x["w"]) for x in u["words"]])
                        if t and t not in set(tj) and (any(ch.isdigit() for ch in w["w"]) or len(t) >= 4)]
                if lost:
                    utts[j]["lost_from"] = (i, lost)
                break
            # same opening: the first words of this attempt start the later one too (a word like "كان" may be
            # added in front of the restart)
            same_start = len(ti) >= 2 and len(tj) >= 2 and ti[0] in tj[:2] and _overlap(ti[:3], tj[:5]) >= 0.67
            if same_start and utts[j]["s"] - u["e"] < 25:
                u["decision"], u["why"] = "drop", f"restarted at #{j + 1} (same opening)"
                for k in range(i + 1, j):  # what was said between the abandoned attempt and the restart
                    utts[k]["drop_by_restart"] = j
                break
            if j == i + 1 and ti and ti[-1] in DANGLING and tj[:1] == ti[:1]:
                u["decision"], u["why"] = "drop", f"cut off mid-sentence, restarted at #{j + 1}"
                break
            if 0.35 <= r < 0.55 and u["decision"] == "keep":
                u["why"] = f"CHECK: may repeat #{j + 1} ({r:.0%} the same)"
        if u["decision"] == "keep" and "lost_from" in u:
            k, lost = u.pop("lost_from")
            u["why"] = f"CHECK: the dropped take #{k + 1} also said «{' '.join(lost[:4])}», missing here"
        if u["decision"] == "keep":
            grams = [tuple(ti[k:k + 3]) for k in range(len(ti) - 2)]
            if len(grams) != len(set(grams)):
                u["why"] = "CHECK: repeats itself inside the take (said twice without a pause)"
        if u["decision"] == "keep" and re.search(r"[ـ\-–…]\s*$", u["text"].replace("[CHECK: rough text]", "").strip()):
            u["why"] = "CHECK: stops mid-word; the next take may repeat its ending"


def plan(clips_dir: Path, script: Path, out: Path, max_minutes: float | None = None) -> dict:
    clips = clip_list(clips_dir)
    limit = None
    if max_minutes:
        sel, tot = [], 0.0
        for c in clips:
            if tot >= max_minutes * 60:
                break
            sel.append(c); tot += duration(c)
        clips = sel
        if len(clips) == 1:  # one long recording: only its first minutes
            limit = max_minutes * 60
    # a separate voice recording is synced to each clip it covers; the camera's sound is the fallback
    voice, sync, notes = voice_file(clips_dir), {}, []
    if voice:
        for c in clips:
            try:
                off, score = sync_any(c, voice)
                sync[c.name] = (voice, off)
                notes.append(f"{c.name}: separate voice recording synced (offset {off:+.2f} s, match {score:.2f})")
            except StageError as e:
                notes.append(f"{c.name}: camera sound used ({e})")
    snt, srt, sli = script_tokens(script)
    try:
        utts = gemini_takes(clips, out / "_work", sync, limit)
        notes.append("text: Gemini (Ammia), timing: voice detector")
    except StageError as e:
        notes.append(f"text: Whisper (Gemini unavailable: {str(e)[:120]})")
        utts = utterances(transcribe_clips(clips, out / "_work", sync, limit))
    match(utts, snt)
    decide(utts)
    out.mkdir(parents=True, exist_ok=True)
    plan = {"clips": [c.name for c in clips], "voice": voice.name if voice else None,
            "sync": {k: v[1] for k, v in sync.items()}, "notes": notes, "utterances": [
        {k: v for k, v in u.items() if k != "words"} | {"num": i + 1} for i, u in enumerate(utts)]}
    (out / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
    kept = [u for u in utts if u["decision"] == "keep"]
    lines = ["# Takes plan", "",
             f"{len(clips)} clips, {len(utts)} utterances: {len(kept)} kept "
             f"({sum(u['e'] - u['s'] for u in kept):.0f} s), {len(utts) - len(kept)} dropped.", *notes,
             "Reply with changes like: keep 12, drop 30, use 41 instead of 44. Lines marked CHECK are the unsure ones.", "",
             "| # | clip | time | decision | why | what was said |", "|---|---|---|---|---|---|"]
    for i, u in enumerate(utts):
        lines.append(f"| {i + 1} | {u['clip']} | {u['s']:.1f}–{u['e']:.1f} | {u['decision']} | {u['why']} | "
                     f"{u['text']} |")
    (out / "plan.md").write_text("\n".join(lines), encoding="utf-8")
    return plan


# ---------- assembly ----------

def assemble(clips_dir: Path, plan_file: Path, out: Path, pre: float = 0.15, post: float = 0.25) -> Path:
    p = json.loads(plan_file.read_text(encoding="utf-8"))
    keep = [u for u in p["utterances"] if u["decision"] == "keep"]
    if not keep:
        raise StageError("the plan keeps nothing")
    # merge kept utterances that follow each other in the same clip into one piece (no cut between them)
    pieces = []
    for u in keep:  # a take trimmed at a word carries its own tighter pad ("pre"/"post")
        s, e = max(0.0, u["s"] - u.get("pre", pre)), u["e"] + u.get("post", post)
        if pieces and pieces[-1][0] == u["clip"] and s <= pieces[-1][2] + 0.6:
            pieces[-1][2] = e
        else:
            pieces.append([u["clip"], s, e])
    first = clips_dir / pieces[0][0]
    hdr = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                     "stream=color_transfer,color_primaries,color_space,pix_fmt", "-of", "json",
                                     str(first)], capture_output=True, text=True).stdout)["streams"][0]
    hdr10 = hdr.get("color_transfer") in ("arib-std-b67", "smpte2084")
    tmp = out.parent / "_pieces"
    tmp.mkdir(parents=True, exist_ok=True)
    lst = []
    for k, (clip, s, e) in enumerate(pieces):
        f = tmp / f"p{k:04d}.mov"
        venc = ["-c:v", "libx264", "-preset", "medium", "-crf", "12", "-pix_fmt",
                "yuv420p10le" if hdr10 else "yuv420p"]
        if hdr10:
            venc += ["-color_primaries", hdr.get("color_primaries", "bt2020"), "-color_trc", hdr["color_transfer"],
                     "-colorspace", hdr.get("color_space", "bt2020nc")]
        if clip in p.get("sync", {}) and s + p["sync"][clip] >= 0:  # sound from the separate voice recording
            off = p["sync"][clip]
            ins = ["-ss", f"{s:.3f}", "-to", f"{e:.3f}", "-i", str(clips_dir / clip),
                   "-ss", f"{s + off:.3f}", "-to", f"{e + off:.3f}", "-i", str(clips_dir / p["voice"])]
            amap = ["-map", "0:v:0", "-map", "1:a:0"]
        else:
            ins = ["-ss", f"{s:.3f}", "-to", f"{e:.3f}", "-i", str(clips_dir / clip)]
            amap = ["-map", "0:v:0", "-map", "0:a:0"]
        subprocess.run(["ffmpeg", "-v", "error", "-y", *ins, *amap, "-r", "30", *venc,
                        "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2", str(f)], check=True)
        lst.append(f"file '{f.resolve()}'")
    (tmp / "list.txt").write_text("\n".join(lst))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(tmp / "list.txt"),
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "320k", "-movflags", "+faststart", str(out)], check=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("plan"); a1.add_argument("clips"); a1.add_argument("script"); a1.add_argument("out")
    a1.add_argument("--max-minutes", type=float, default=None)
    a2 = sub.add_parser("assemble"); a2.add_argument("clips"); a2.add_argument("plan"); a2.add_argument("out")
    a3 = sub.add_parser("sync"); a3.add_argument("clips"); a3.add_argument("out")
    a = ap.parse_args(argv)
    if a.cmd == "sync":   # only the voice-to-camera offsets (voice time = clip time + offset), for a hand-made plan
        d, voice = Path(a.clips), voice_file(Path(a.clips))
        res = {"voice": voice.name if voice else None, "sync": {}, "score": {}, "duration": {}}
        for c in clip_list(d):
            res["duration"][c.name] = duration(c)
            if voice:
                off, sc = sync_any(c, voice)
                res["sync"][c.name], res["score"][c.name] = off, round(sc, 3)
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "sync.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        print("plan: synced", flush=True)
        return
    if a.cmd == "plan":
        p = plan(Path(a.clips), Path(a.script), Path(a.out), a.max_minutes)
        k = sum(u["decision"] == "keep" for u in p["utterances"])
        print(f"plan: {len(p['clips'])} clips, {len(p['utterances'])} utterances, {k} kept", flush=True)
    else:
        assemble(Path(a.clips), Path(a.plan), Path(a.out))
        print("assembled", flush=True)


if __name__ == "__main__":
    main()
