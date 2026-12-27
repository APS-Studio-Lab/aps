"""Post-production job runner.

    python -m studio_post.run jobs/<job>.yaml [--work DIR]

Raw green-screen take (+ optional lapel voice) -> edited, keyed, branded 16:9 master and 9:16 short,
with a QC report. Every stage fails loudly instead of guessing.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from . import brandkit, breaks, inserts, overlays, joins, analyze, audio, captions, compose, edit, ingest, look, qc, retakes, transcribe
from .keyer import Keyer
from .util import FPS, REPO, Browser, StageError, fill, run, vertical_on


def _path(p: str | None, base: Path) -> Path | None:
    if not p:
        return None
    q = Path(p)
    return q if q.is_absolute() else (base / q).absolute()


def audio_seconds(wav: Path) -> float:
    import wave
    try:
        with wave.open(str(wav)) as w:
            return w.getnframes() / float(w.getframerate())
    except wave.Error:  # float or extensible WAV
        from .util import ffprobe
        return float(ffprobe(wav)["format"]["duration"])


def _bokeh(w: int, h: int, n: int, seed: int) -> str:
    rnd = random.Random(seed)
    out = ""
    for _ in range(n):
        r = rnd.randint(30, 90)
        out += (f'<div class="bok" style="left:{rnd.randint(0, w)}px;top:{rnd.randint(int(h * .1), int(h * .6))}px;'
                f'width:{2 * r}px;height:{2 * r}px;opacity:{rnd.uniform(.25, .7):.2f}"></div>')
    return out


def _find_image(p: Path) -> Path:
    """Accept the plate whatever extension Gemini saved it with (study_16x9.png, .webp, .png.webp, .jpg)."""
    if p.exists():
        return p
    stem = p.name.split(".")[0]
    for cand in sorted(p.parent.glob(stem + ".*")):
        if cand.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
            return cand
    raise StageError(f"background image not found: {p} (looked for {stem}.png/.jpg/.webp)")


def _cover(src: Path, w: int, h: int, out: Path, zoom: float = 1.0, anchor=(0.5, 0.5), lens_blur: float = 0.0) -> Path:
    """Fit a set plate to the frame: scale-and-crop (zoom > 1 pushes into the room), then an optical
    lens blur (disc kernel, so practical lights turn into round bokeh) to match a presenter standing
    close to the camera."""
    import cv2

    src = _find_image(src)
    im = cv2.imread(str(src))
    if im is None:
        raise StageError(f"cannot read background image {src}")
    if max(im.shape[:2]) < 1600:
        print(f"note: {src.name} is only {im.shape[1]}x{im.shape[0]}; a 2K/4K plate will look sharper", flush=True)
    s = max(w / im.shape[1], h / im.shape[0]) * max(1.0, zoom)
    im = cv2.resize(im, (round(im.shape[1] * s), round(im.shape[0] * s)), interpolation=cv2.INTER_LANCZOS4)
    x0 = int((im.shape[1] - w) * anchor[0])
    y0 = int((im.shape[0] - h) * anchor[1])
    im = im[y0:y0 + h, x0:x0 + w]
    if lens_blur > 0:
        k = int(lens_blur * 2) | 1
        ker = np.zeros((k, k), np.float32)
        cv2.circle(ker, (k // 2, k // 2), k // 2, 1, -1)
        im = cv2.filter2D(im.astype(np.float32), -1, ker / ker.sum())
    cv2.imwrite(str(out), np.clip(im, 0, 255).astype(np.uint8))
    return out


def _match_exposure(plate_v: Path, plate_h: Path, report: dict, dim: float = 1.0) -> None:
    """In the episode the presenter stands in front of a dark wall; in the short the tall plate puts lit
    bookshelves right behind his head. Bring the set behind him in the short down to the episode's level, so he
    stands out of the room instead of sitting on the same plane as it."""
    import cv2

    v, h = cv2.imread(str(plate_v)), cv2.imread(str(plate_h))
    gray = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lv = float(gray(v)[750:1600, 150:930].mean())    # behind head and shoulders in the 9:16 frame
    lh = float(gray(h)[150:800, 1000:1550].mean())   # behind him in the 16:9 frame (he stands right of centre)
    g = float(np.clip(lh / max(lv, 1.0), 0.6, 1.0)) * dim
    if g < 0.97:
        cv2.imwrite(str(plate_v), np.clip(v.astype(np.float32) * g, 0, 255).astype(np.uint8))
    report.setdefault("look", {})["tall_set_behind_presenter"] = f"{lv:.0f} -> {lv * g:.0f} (episode {lh:.0f})"


def _cards_apart(brk: list[dict], out_dir: Path, name: str, report: dict, vcodec: list[str], speed: float = 1.0) -> None:
    """Each card (intro, chapters, outro) as its own 16:9 file, plus cards.txt: where each one goes in the clean
    master (the master has the program's own cuts, so later times shift back by the time cut before them)."""
    lines, shift, n = [], 0.0, 0
    for b in brk:
        if b["kind"] == "cut" or b["h"] is None:
            if b["t"] >= 0:
                shift += max(0.0, b["back"] - b["t"])
            continue
        n += 1
        f = out_dir / f"{name}_card{n:02d}_{b['kind']}.mp4"
        vc = vcodec if vcodec[0] == "-vf" else ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p"]
        run(["ffmpeg", "-v", "error", "-y", "-i", str(b["h"])] + vc + ["-c:a", "aac", "-b:a", "192k", "-ar", "48000",
             "-ac", "2", "-movflags", "+faststart", str(f)])
        if b["t"] < 0:
            at = "after the last frame"
        else:
            m = (b["t"] - shift) / speed   # on the finished master, after output.speed
            at = f"{int(m // 60)}:{m % 60:06.3f} ({m:.3f} s)"
            shift += max(0.0, b["back"] - b["t"])
        lines.append(f"{f.name}\t{b['seconds']:.1f} s\tinsert at {at}")
    (out_dir / f"{name}_cards.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    report["cards_apart"] = lines


def _part(args):
    mezz, frames, first, samples_path, track_path, layers, out_h, out_v = args
    keyer = Keyer(np.load(samples_path))
    return compose.render_part(Path(mezz), frames, first, keyer, np.load(track_path), layers, Path(out_h), Path(out_v))


def _norm_ar(w: str) -> str:
    import re
    w = re.sub(r"[\u064B-\u0652\u0640]", "", w)                     # tashkeel, tatweel
    w = w.translate(str.maketrans("أإآىةؤئ", "اااىهوي")).replace("ى", "ي")
    return re.sub(r"[^\w]", "", w.lower())


def _find_phrase(words: list[dict], phrase: str, after: float = -1.0, end: bool = False,
                 before: float = 1e9) -> float:
    """Start (or end) time of the phrase in the transcript, first good match at or after `after` seconds.
    Tolerates small spelling differences between runs; never guesses when nothing matches well."""
    from difflib import SequenceMatcher
    target = [_norm_ar(x) for x in phrase.split() if _norm_ar(x)]
    toks = [_norm_ar(w["w"]) for w in words]
    n, best, best_i = len(target), 0.0, -1
    for i in range(len(toks) - n + 1):
        if words[i]["start"] < after:
            continue
        if words[i]["start"] > before:
            break
        r = SequenceMatcher(None, " ".join(toks[i:i + n]), " ".join(target)).ratio()
        if r > best + 1e-9:
            best, best_i = r, i
        if after >= 0 and best >= 0.85:   # beats: the first good match after the previous beat
            break
    if best < 0.8:
        raise StageError(f"anchor phrase not found in transcript (best match {best:.2f}): {phrase}")
    return words[best_i + n - 1]["end"] if end else words[best_i]["start"]


def _beat_found(words, phrase, at, end=1e9):
    try:
        return _find_phrase(words, str(phrase), after=at, before=end)
    except StageError:
        return None


def _beats(words: list[dict], beats: dict, at: float, end: float = 1e9) -> dict:
    """Graphic beats tied to the spoken words: {key: phrase} -> {key: seconds from the graphic's start}.
    Searched in order, each after the previous, so a repeated word («لأ») lands on the right occurrence.
    A beat whose words are not found waits for the next beat that is found (late, never early) and is reported."""
    out, t, missing = {}, at, []
    for k, ph in beats.items():
        try:
            t = _find_phrase(words, str(ph), after=t, before=end)
        except StageError:
            missing.append(k)
            continue
        for m in missing:
            out[m] = round(t - at, 3)
        missing = []
        out[k] = round(t - at, 3)
    if missing:
        if not out:
            raise StageError(f"none of the beats were found in the transcript: {list(beats.values())}")
        last = max(out.values())
        for m in missing:
            out[m] = last
    return out


def _gfx(task):
    """Render one graphic (both orientations) on its own browser; runs in a worker process."""
    kind, a, b, secs, work, tag = task
    work = Path(work)
    with Browser() as br:
        if kind == "overlay":
            h, v = overlays.render(br, a, b, secs, work, tag)
        elif kind == "insert":
            h, v = inserts.render(br, a, b, secs, work, tag)
        else:
            h = br.capture_animation(Path(a), work / f"cut{tag}_h.mp4", 1920, 1080, secs)
            v = br.capture_animation(Path(b), work / f"cut{tag}_v.mp4", 1080, 1920, secs) if vertical_on() else None
    return str(h), (str(v) if v else None)


def _preflight(cfg: dict, base: Path, work: Path) -> None:
    """Every namecard carries a licensed photo of the person; every evidence insert has a real source.
    Photos are fetched now and written back into the card, so a missing one stops the job before rendering."""
    from . import overlays as ov
    missing = []
    for i, c in enumerate(cfg.get("overlays", []) or []):
        if c.get("overlay") != "namecard":
            continue
        who = c.get("name_en") or f"namecard {i}"
        try:
            if c.get("commons"):
                f, credit = ov.commons_photo(c.pop("commons"), work)
            elif c.get("wikipedia"):
                f, credit = ov.wikipedia_photo(c.pop("wikipedia"), work)
            elif c.get("photo"):
                f = _path(c["photo"], base)
                credit = c.get("photo_credit")
                if not f.exists() or not credit:
                    raise StageError("photo file missing, or no photo_credit (source and licence)")
            elif c.get("no_photo"):   # said on purpose: no free photo of this person exists, a card with text only
                continue
            else:
                raise StageError("no photo: add wikipedia, commons, or photo + photo_credit")
            c["photo"], c["photo_credit"] = str(f.resolve()), credit
        except StageError as e:
            missing.append(f"{who}: {e}")
    for i, c in enumerate(cfg.get("inserts", []) or []):
        if c.get("insert") == "evidence" and not (c.get("image") or c.get("url") or c.get("pdf")):
            missing.append(f"evidence {i}: needs url, pdf or image of the real page")
        if c.get("insert") == "evidence" and c.get("image") and not _path(c["image"], base).exists():
            missing.append(f"evidence {i}: file not found: {c['image']}")
        elif c.get("insert") == "evidence" and c.get("image") and "aspect" not in c and not str(c["image"]).startswith("http"):
            import cv2  # an archive photo or scan keeps its own shape on the sheet (print area is 90% x 82%)
            im = cv2.imread(str(_path(c["image"], base)))
            if im is not None:
                c["aspect"] = (im.shape[1] / im.shape[0]) * 0.82 / 0.90
        if c.get("insert") == "evidence" and c.get("pdf") and not str(c["pdf"]).startswith("http"):
            if not _path(c["pdf"], base).exists():
                missing.append(f"evidence {i}: file not found: {c['pdf']}")
            else:
                c["pdf"] = str(_path(c["pdf"], base).resolve())
    if missing:
        raise StageError("before rendering: " + "; ".join(missing))
    # evidence pages are captured now: a page or line that is not there stops the job in seconds
    from . import inserts as ins
    ev = [(i, c) for i, c in enumerate(cfg.get("inserts", []) or []) if c.get("insert") == "evidence" and (c.get("url") or c.get("pdf"))]
    if ev:
        with Browser() as br:
            for i, c in ev:
                tries = [{k: c[k] for k in ("url", "pdf", "page", "hl_text", "source") if k in c}] + list(c.get("alternates") or [])
                errs = []
                for t in tries:
                    d = {k: v for k, v in c.items() if k not in ("url", "pdf", "page", "hl_text", "source", "alternates")}
                    d.update(t)
                    try:
                        if d.get("pdf"):
                            ins.capture_pdf(d, work, f"pre{i}")
                        else:
                            ins.capture_page(br, d, work, f"pre{i}")
                    except StageError as e:
                        errs.append(str(e)); continue
                    crop = d.pop("_crop")
                    for k in ("url", "pdf", "page", "hl_text", "alternates"):
                        d.pop(k, None)
                    d["image"] = crop
                    c.clear(); c.update(d)
                    break
                else:
                    missing.append(f"evidence {i}: " + " | ".join(errs))
    if missing:
        raise StageError("before rendering: " + "; ".join(missing))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("--work", default=None)
    ap.add_argument("--workers", type=int, default=max(1, min(4, os.cpu_count() or 1)))
    a = ap.parse_args(argv)

    job_file = Path(a.job).resolve()
    cfg = yaml.safe_load(job_file.read_text(encoding="utf-8"))
    # full episodes can skip the 9:16 version (graphics, compositing and encode for 16:9 only)
    os.environ["STUDIO_VERTICAL"] = "1" if (cfg.get("output") or {}).get("vertical", True) else "0"
    base = job_file.parent
    name = cfg["job"]
    work = Path(a.work or (REPO / "work" / name)).resolve()
    work.mkdir(parents=True, exist_ok=True)
    out_dir = _path(cfg.get("output_dir"), base) or work / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"job": name, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    t_start = time.time()

    vin = cfg["inputs"]["video"]
    parts = [_path(v, base) for v in (vin if isinstance(vin, list) else [vin])]
    voice = _path(cfg["inputs"].get("voice"), base)
    for p in parts + ([voice] if voice else []):
        if not p.exists():
            raise StageError(f"input not found: {p}")
    if len(parts) > 1:  # an episode filmed in parts: joined in order, losslessly when the parts match
        video = work / "joined_source.mp4"
        if not video.exists():
            lst = work / "parts.txt"
            lst.write_text("".join(f"file '{p}'\n" for p in parts))
            from .util import ffprobe as _probe, video_stream as _vs
            info = [_vs(_probe(p)) for p in parts]
            same = len({(i.get("codec_name"), i.get("width"), i.get("height"), i.get("r_frame_rate"), i.get("pix_fmt")) for i in info}) == 1
            if same:
                run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(video)])
            else:
                fc = "".join(f"[{k}:v:0][{k}:a:0]" for k in range(len(parts))) + f"concat=n={len(parts)}:v=1:a=1[v][a]"
                run(["ffmpeg", "-v", "error", "-y"] + sum((["-i", str(p)] for p in parts), []) + ["-filter_complex", fc,
                     "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "medium", "-crf", "14", "-pix_fmt", "yuv420p",
                     "-c:a", "pcm_s16le", str(video)])
        report["parts"] = len(parts)
    else:
        video = parts[0]
    bgc0 = cfg.get("background") or {}
    for key in ("image_h", "image_v"):
        if bgc0.get(key):
            _find_image(_path(bgc0[key], base))  # fail in seconds, not after the mezzanine

    _preflight(cfg, base, work)   # namecard photos and evidence sources: stop in seconds, not after an hour

    print("[1/7] mezzanine (tone-map, 30 fps)", flush=True)
    mezz = ingest.make_mezzanine(video, work / "mezz.mp4", report, (cfg.get("inputs") or {}).get("crop"))
    n_frames = int(ingest.ffprobe(mezz)["streams"][0]["nb_frames"])
    duration = n_frames / FPS

    print("[2/7] voice sync", flush=True)
    offset = ingest.sync_voice(video, voice, report) if voice else None
    program = ingest.program_audio(video, voice, offset, duration, work / "program.wav")

    print("[3/7] face track + screen samples", flush=True)
    track, samples = analyze.face_track(mezz)
    track = track[:n_frames]
    np.save(work / "track.npy", track)
    np.save(work / "samples.npy", samples)

    print("[4/7] edit", flush=True)
    edit_cfg = cfg.get("edit", {})
    pretrimmed = edit_cfg.get("mode") == "keep"
    scan = None
    if pretrimmed:  # already cut by hand (e.g. a Filmora export): keep the cuts, only tighten the pauses at them
        takes = [(0, n_frames - 1)]
        report["edit"] = {"mode": "keep (pre-edited export)", "seconds": round(n_frames / FPS, 1)}
        mode = edit_cfg.get("tighten", "words")
        pv = cfg.get("preview")
        if pv and pv.get("segments") and cfg.get("cut_guard", {}).get("enabled", True):
            # never start or end a piece inside a word: snap to word edges in quiet spots, test, fail loudly
            from . import cutguard
            cw = (cfg.get("captions") or {}).get("words") or []
            expect = []
            segs_ = [(float(a_), float(b_)) for a_, b_ in pv["segments"]]
            def _piece(t):  # the piece a caption word belongs to: the one it starts in. A word that starts in
                # no piece is a dropped word: it is never a piece's first or last word, only the context of a cut
                for k, (a_, b_) in enumerate(segs_):
                    if a_ - 0.15 <= t < b_ - 0.01:
                        return k
                return None
            groups = [[] for _ in segs_]
            for w in cw:  # each piece's caption words (timed on the source), never a neighbour piece's
                k = _piece(float(w["start"]))
                if k is not None:
                    groups[k].append(w["w"])
            expect = groups
            # the caption words just outside each piece (the words being dropped), to align against
            starts = [float(w["start"]) for w in cw]
            context = []
            for a_, b_ in segs_:
                before = [w["w"] for w, t in zip(cw, starts) if a_ - 1.5 <= t < a_ - 0.01]
                after = [w["w"] for w, t in zip(cw, starts) if b_ - 0.01 <= t < b_ + 1.5]
                context.append((before[-1] if before else "", after[0] if after else ""))
            if cfg.get("cut_guard", {}).get("fixed"):
                # cut points measured by hand on the sound (a word with no letters to align, a digit): kept as
                # given, and the finished audio is still checked word by word below
                report["cut_guard"] = {"fixed": True, "boundaries":
                    [{"point": "in", "cut_s": float(a), "voiced_start": True} for a, _ in pv["segments"]] +
                    [{"point": "out", "cut_s": float(b), "voiced_end": True} for _, b in pv["segments"]]}
                print("cut guard: fixed cut points " + ", ".join(f"{a}-{b}" for a, b in pv["segments"]))
            else:
                pv["segments"] = cutguard.guard_segments(program, pv["segments"], cfg.get("cut_guard", {}), report, expect, context)
            report["cut_guard"]["expect"] = expect
        if pv and pv.get("segments"):  # several hand-measured pieces of the source, joined in order
            pv.setdefault("start_s", min(float(a) for a, _ in pv["segments"]))
            pv.setdefault("end_s", max(float(b) for _, b in pv["segments"]))
            pv["snap"] = False
        w0, w1 = (float(pv.get("start_s", 0)), float(pv.get("end_s", 60))) if pv else (0.0, n_frames / FPS)
        if mode == "words":  # cut the air between words and sentences, never into a word
            if pv and w0 > 0 and pv.get("snap", True):  # snap: false = the window's ends were measured by hand
                w0, w1 = joins.snap_window(program, w0, w1)
            scan = joins.frame_scan(mezz)
            src_cuts = joins.source_cuts(scan[0], track)
            takes, removed, info = joins.tighten_words(program, n_frames, [], edit_cfg, w0, w1, src_cuts)
            report["edit"].update({"pauses_removed_s": round(removed, 1), "cuts_added": info.get("cuts", 0),
                                   "silences_found": info.get("silences"), "pause_detector": info.get("detector"),
                                   "seconds": round(sum(b - a + 1 for a, b in takes) / FPS, 1)})
        elif mode:  # older energy-only rule, only at the export's own cuts
            scan = joins.frame_scan(mezz)
            cuts = joins.source_cuts(scan[0], track)
            takes, removed = joins.tighten(program, n_frames, cuts, edit_cfg)
            report["edit"].update({"pauses_tightened_s": round(removed, 1),
                                   "seconds": round(sum(b - a + 1 for a, b in takes) / FPS, 1)})
        if pv:
            cfg["preview"] = {"start_s": w0, "end_s": w1, **({"segments": pv["segments"]} if pv.get("segments") else {})}
    else:
        takes = edit.speech_frames(program, edit_cfg, n_frames, track, report)
    pv = cfg.get("preview")
    if pv:  # render only a window of the source, for a quick look at the edit style
        f0, f1 = int(float(pv.get("start_s", 0)) * FPS), int(float(pv.get("end_s", 60)) * FPS)
        segs = [(int(round(float(a) * FPS)), int(round(float(b) * FPS)) - 1) for a, b in (pv.get("segments") or [])] or [(f0, f1)]
        takes = [(max(a, s0), min(b, s1)) for s0, s1 in segs for a, b in takes if b >= s0 and a <= s1]
        takes = [(a, b) for a, b in takes if b > a]
        report.setdefault("edit", {})["preview"] = (" + ".join(f"{float(a):.2f}–{float(b):.2f}" for a, b in pv["segments"]) if pv.get("segments")
                                                    else f"{pv.get('start_s', 0):.1f}–{pv.get('end_s', 60):.1f}") + " s of the source"
    _, master_wav = audio.cut_and_master(program, takes, work, edge_fade=0.012 if pv else 0.0)
    if pv and pv.get("segments") and cfg.get("cut_guard", {}).get("enabled", True):
        from . import cutguard
        cutguard.check_takes(program, takes, report)
        ex = report.get("cut_guard", {}).get("expect") or [[]]
        cutguard.check_output(work / "voice_cut.wav", report, first_words=ex[0], last_words=ex[-1])

    cap_cfg = cfg.get("captions", {"enabled": False})
    tr_cfg = cfg.get("transcript", {})
    words = None
    if cap_cfg.get("enabled") or tr_cfg.get("enabled", True):
        print("[5/7] transcript, retakes, captions", flush=True)
        wf = _path(cap_cfg.get("words_file"), base)
        if wf:
            words = json.loads(wf.read_text(encoding="utf-8"))
        else:
            # Transcripts are kept next to job.yaml (transcript_cache.json) so re-renders cost no Gemini calls.
            # A hand-made one (e.g. from Antigravity) in the same format is used the same way.
            cache = base / "transcript_cache.json"
            dur = round(audio_seconds(work / "voice_cut.wav"), 2)
            utts = None
            if cache.exists() and not tr_cfg.get("refresh"):
                c = json.loads(cache.read_text(encoding="utf-8"))
                if abs(float(c.get("duration_s", dur)) - dur) <= 0.5 and c.get("utterances"):
                    utts = c["utterances"]
                    report["transcript"] = {"engine": f"cached ({c.get('engine', 'manual')})", "utterances": len(utts)}
                else:
                    report.setdefault("warnings", []).append(
                        f"transcript_cache.json ignored: made for {c.get('duration_s')}s of audio, this cut is {dur}s")
            if utts is None:
                utts = transcribe.transcribe(work / "voice_cut.wav", tr_cfg, report)
                (work / "transcript_cache.json").write_text(json.dumps(
                    {"engine": report.get("transcript", {}).get("engine"), "duration_s": dur, "utterances": utts},
                    ensure_ascii=False, indent=1), encoding="utf-8")
            (work / "transcript_raw.json").write_text(json.dumps(utts, ensure_ascii=False, indent=1), encoding="utf-8")
            words = transcribe.to_words(utts)
        if cfg.get("retakes", {}).get("enabled", True) and not pretrimmed:
            cuts = retakes.find_retakes(words)
            if cuts:
                before = sum(f1 - f0 + 1 for f0, f1 in takes) / FPS
                takes = retakes.apply(takes, cuts)
                words = retakes.retime_words(words, cuts)
                _, master_wav = audio.cut_and_master(program, takes, work)
                report["retakes"] = {"removed": len(cuts), "seconds_before": round(before, 2),
                                     "seconds_after": round(sum(f1 - f0 + 1 for f0, f1 in takes) / FPS, 2),
                                     "details": [f"{c['start']:.1f}-{c['end']:.1f}s dropped: {c['dropped'][:80]}" for c in cuts]}
        (work / "transcript.json").write_text(json.dumps(words, ensure_ascii=False, indent=1), encoding="utf-8")
        (work / "transcript.txt").write_text(" ".join(w["w"] for w in words), encoding="utf-8")
    (work / "edl.txt").write_text("\n".join(f"{f0 / FPS:.3f}\t{(f1 + 1) / FPS:.3f}" for f0, f1 in takes))
    frames = [f for f0, f1 in takes for f in range(f0, f1 + 1)]
    j_cfg = cfg.get("joins", {})
    framing_path = None
    steady_path = None
    screen_path = None
    if j_cfg.get("enabled", True):
        diff, green = scan or joins.frame_scan(mezz)
        screen = joins.screen_frames(green)
        screen_path = work / "screen.npy"
        np.save(screen_path, screen)
        framing, join_list = joins.plan(frames, track, diff, j_cfg)
        if j_cfg.get("steady", True):   # the presenter carries on from the same spot across every cut
            off = joins.steady(mezz, frames, track, [j["k"] for j in join_list], screen, j_cfg, report)
            steady_path = work / "steady.npy"
            np.save(steady_path, off)
        framing_path = work / "framing.npy"
        np.save(framing_path, framing)
        passed = int((~screen[frames]).sum()) if len(screen) >= len(frames) else 0
        if passed:
            report.setdefault("edit", {})["passed_through_s"] = round(passed / FPS, 1)
        joins.soften_audio(master_wav, [j["t"] for j in join_list])
        report["joins"] = {"count": len(join_list),
                           "large": sum(j["severity"] == "large" for j in join_list),
                           "short_segments": sum(j["short_segment"] for j in join_list),
                           "list": [f"{j['t']:.2f}s {j['severity']} ({j['treatment']})" for j in join_list]}
    if cap_cfg.get("enabled") and cap_cfg.get("words"):
        # hand-checked caption words timed on the SOURCE: move them onto the program timeline through the takes
        given, words, t_prog, used = cap_cfg["words"], [], 0.0, set()
        for ta, tb in takes:
            s0, s1 = ta / FPS, (tb + 1) / FPS
            for w in given:
                if s0 - 0.05 <= float(w["start"]) < s1 and id(w) not in used:
                    used.add(id(w))
                    words.append({"w": w["w"], "start": max(0.0, float(w["start"]) - s0 + t_prog),
                                  "end": min(float(w["end"]), s1) - s0 + t_prog})
            t_prog += s1 - s0
        report.setdefault("captions", {})["source"] = f"{len(words)} hand-checked words"
    if cap_cfg.get("enabled"):
        cap_entries = captions.render_captions(words, work / "captions")
    else:
        cap_entries = []
        report.setdefault("warnings", []).append("Captions disabled for this job.")

    print("[6/7] brand layers + graphics", flush=True)
    short = cfg.get("short", {})
    bgc = cfg.get("background", {})
    seed = bgc.get("seed", 3)
    with Browser() as br:
        if bgc.get("image_h"):
            zoom, lb = float(bgc.get("zoom", 1.0)), float(bgc.get("lens_blur", 14))
            anc = (float(bgc.get("anchor_x", 0.5)), float(bgc.get("anchor_y", 0.5)))
            bg_h = _cover(_path(bgc["image_h"], base), 1920, 1080, work / "bg_h.png", zoom, anc, lb)
            # the short frames the presenter 1.42x closer, so the set sits further out of focus (stronger lens blur)
            bg_v = _cover(_path(bgc.get("image_v") or bgc["image_h"], base), 1080, 1920, work / "bg_v.png",
                          zoom, (0.5, anc[1]), lb * float(bgc.get("lens_blur_v_scale", 2.6)))
            _match_exposure(bg_v, bg_h, report, float(bgc.get("tall_set_dim", 1.0)))
        else:
            bg_h = br.render_html(fill("background.html", W=1920, H=1080, PX="62%", PY="45%", LINE_BOTTOM=160,
                                       BOKEH=_bokeh(1920, 1080, 9, seed)), work / "bg_h.png", 1920, 1080)
            bg_v = br.render_html(fill("background.html", W=1080, H=1920, PX="50%", PY="38%", LINE_BOTTOM=420,
                                       BOKEH=_bokeh(1080, 1920, 8, seed + 2)), work / "bg_v.png", 1080, 1920)
        head = short.get("headline", ["", ""]) + ["", ""]
        # headline_size: [white line, gold line] in px (default 96 each); headline_top: px from the top; tag "" hides the pill
        hs = (list(short.get("headline_size", [96, 96])) * 2)[:2]
        el = short.get("end_line")  # a line over the last seconds that sends viewers to the full episode; keeps the loop
        if el:
            txt = el["text"] if isinstance(el, dict) else str(el)
            secs = float(el.get("seconds", 3)) if isinstance(el, dict) else 3.0
            png = br.render_html(fill("end_line.html", TEXT=txt), work / "end_line.png", 1080, 140, transparent=True)
            dur = len(frames) / FPS
            cap_entries.append({"start_s": max(0.0, dur - secs), "end_s": dur + 1, "png": png, "y": 1250})
        dur = len(frames) / FPS
        lesson = short.get("lesson")  # {text, sub, seconds}: the closing lesson card over the last seconds
        l_start = max(0.0, dur - float(lesson.get("seconds", 3))) if lesson else dur
        if lesson:
            png = br.render_html(fill("lesson_card.html", KICKER=lesson.get("kicker", "الدرس"), TEXT=lesson["text"],
                                      SUB=lesson.get("sub", ""), TOP=int(lesson.get("top", 180)), STR=int(lesson.get("top", 180)) + 10),
                                 work / "lesson.png", 1080, 1920, transparent=True)
            cap_entries.append({"start_s": l_start, "end_s": dur + 1, "png": png, "y": 0})
        titles = short.get("titles") or []  # titles that move with the story: [{at_s: source s, lines: [..]}]
        if titles:
            def _prog(src):  # a source time on the short's own timeline (through the takes)
                t = 0.0
                for ta, tb in takes:
                    s0, s1 = ta / FPS, (tb + 1) / FPS
                    if src < s1:
                        return t + max(0.0, src - s0)
                    t += s1 - s0
                return t
            starts = [0.0 if k == 0 else _prog(float(ti["at_s"])) for k, ti in enumerate(titles)]
            for k, ti in enumerate(titles):
                end = starts[k + 1] if k + 1 < len(titles) else l_start
                lines = "".join(f'<div class="l">{x}</div>' for x in ti["lines"] if x)
                png = br.render_html(fill("title_v.html", LINES=lines, SIZE=int(ti.get("size", 100)),
                                          TOP=int(ti.get("top", short.get("headline_top", 150)))),
                                     work / f"title_{k}.png", 1080, 1920, transparent=True)
                cap_entries.append({"start_s": starts[k], "end_s": end, "png": png, "y": 0})
            report.setdefault("short", {})["titles"] = [f"{starts[k]:.1f}s {' / '.join(t['lines'])}" for k, t in enumerate(titles)]
            head = ["", ""]
        overlay = br.render_html(fill("short_overlay.html", TAG=short.get("tag", ""), LINE1=head[0], LINE2=head[1],
                                      SIZE1=int(hs[0]), SIZE2=int(hs[1]), TOP=int(short.get("headline_top", 150)),
                                      BRAND=brandkit.name()), work / "overlay_v.png", 1080, 1920, transparent=True)
        cutaways, slides = [], []
        for i, c in enumerate(cfg.get("cutaways", []) + cfg.get("inserts", []) + cfg.get("overlays", [])):
            if "at_phrase" in c:
                if not words:
                    raise StageError("cutaway anchored to a phrase needs captions/transcript enabled")
                try:
                    near = c.get("near_s")  # where the line roughly is: avoids a repeated phrase elsewhere
                    at = _find_phrase(words, c["at_phrase"]) if near is None else \
                        _find_phrase(words, c["at_phrase"], after=float(near) - 25, before=float(near) + 25)
                except StageError as e:  # skip only this insert, loudly; never guess a position
                    report.setdefault("inserts_skipped", []).append(f"{c.get('insert') or c.get('overlay') or 'graphic'}: {e}")
                    continue
            else:
                at = float(c["at_s"])
            at += float(c.get("offset_s", 0))
            secs = float(c.get("seconds", 6))
            try:
                if c.get("until_phrase"):  # stays until the presenter finishes that thought
                    secs = _find_phrase(words or [], c["until_phrase"], after=at, end=True) + float(c.get("hold_s", 0.5)) - at
                if c.get("beats"):
                    rb = _beats(words or [], c["beats"], at, at + secs)
                    late = [k for k in c["beats"] if _beat_found(words or [], c["beats"][k], at, at + secs) is None]
                    if late:
                        report.setdefault("warnings", []).append(
                            f"{c.get('insert') or c.get('overlay')} at {at:.1f}s: beats {late} not heard, shown with the next one")
                    c = dict(c, beats=rb)
            except StageError as e:
                report.setdefault("inserts_skipped", []).append(f"{c.get('insert') or c.get('overlay') or 'graphic'}: {e}")
                continue
            if "overlay" in c:  # over the running video (graphics/overlays/<type>.html), alpha clip
                data = {k: v for k, v in c.items() if k not in ("overlay", "at_phrase", "at_s", "seconds", "offset_s", "until_phrase", "hold_s", "near_s")}
                if data.get("photo") and not str(data["photo"]).startswith(("http", "data:", "file:")):
                    f = _path(data["photo"], base)
                    if not f.exists():
                        raise StageError(f"overlay {i} ({c['overlay']}): file not found: {f}")
                    data["photo"] = f.resolve().as_uri()
                cutaways.append({"start_s": at, "end_s": at + secs, "h": None, "v": None, "kind": c["overlay"], "overlay": True,
                                 "_task": ("overlay", c["overlay"], data, secs, str(work), str(i))})
                if c.get("slide", 150):  # cards sit on the left: the presenter steps right to make room
                    slides.append((at, at + secs, float(c.get("slide", 150)) * (1 if c.get("side", "left") == "left" else -1)))
                report.setdefault("overlays", {})[f"{at:7.2f}s"] = f"{c['overlay']} ({secs:.1f}s)"
                continue
            if "insert" in c:  # archive insert: template + data (graphics/inserts/<type>.html)
                data = {k: v for k, v in c.items() if k not in ("insert", "at_phrase", "at_s", "seconds", "offset_s", "until_phrase", "hold_s", "near_s")}
                for key in ("image", "photo", "logo", "bg_video"):  # files from the job folder or the brand kit
                    if data.get(key) and not str(data[key]).startswith(("http", "data:")):
                        f = _path(data[key], base)
                        if not f.exists():
                            raise StageError(f"insert {i} ({c['insert']}): file not found: {f}")
                        data[key] = f.resolve().as_uri()
                task = ("insert", c["insert"], data, secs, str(work), str(i))
            else:
                task = ("graphic", str(_path(c["graphic_h"], REPO)), str(_path(c["graphic_v"], REPO)), secs, str(work), str(i))
            cutaways.append({"start_s": at, "end_s": at + secs, "h": None, "v": None, "kind": c.get("insert", "graphic"),
                             "_task": task, "_pen": work / f"insert_{i}_pen.wav"})
            report.setdefault("inserts", {})[f"{at:7.2f}s"] = f"{c.get('insert', 'graphic')} ({secs:.1f}s)"
        # the graphics are independent pages: render them on several browsers at once (each frame is a screenshot)
        todo = [c for c in cutaways if c.get("_task")]
        if todo:
            with ProcessPoolExecutor(max(1, min(len(todo), int(cfg.get("graphics_workers", 3))))) as ex:
                for c, (h, v) in zip(todo, ex.map(_gfx, [c["_task"] for c in todo])):
                    c["h"], c["v"] = Path(h), (Path(v) if v else None)
                    c.pop("_task")
        for c in cutaways:
            pen = c.pop("_pen", None)
            if pen and pen.exists():  # the pen is heard under his voice while the graphic draws
                from . import pensfx
                pensfx.mix_into(master_wav, pen, c["start_s"])
        brk = breaks.prepare(br, cfg.get("breaks", []), words, _find_phrase, lambda p: _path(p, base), inserts,
                             work, report, master_wav) if cfg.get("breaks") else []
    import cv2
    target_y, tint = look.scene_match(cv2.imread(str(bg_h)).astype(np.float32) / 255)
    if not cfg.get("background", {}).get("image_h"):
        target_y, tint = 0.47, None  # branded graphic set: keep the presenter bright and neutral
    report.setdefault("look", {}).update({"face_target": round(target_y, 3), "room_tint": None if tint is None else [round(float(x), 3) for x in tint]})
    gains = look.take_gains(track, takes, target_y=target_y, tint=tint,
                            strength=cfg.get("look", {}).get("normalise_strength", 0.7))
    np.save(work / "gains.npy", gains)
    layers = compose.Layers(bg_h=bg_h, bg_v=bg_v, logo=brandkit.logo(), overlay_v=overlay,
                            cutaways=cutaways, captions=cap_entries, gains=work / "gains.npy",
                            light_side=bgc.get("light_from", "left"),
                            backlight=float(bgc.get("backlight", 0.45)), rim=float(bgc.get("rim", 0.35)),
                            bg_blur=float(bgc.get("blur", 0.5 if bgc.get("image_h") else 3.0)),
                            host_shift_x=int(cfg.get("framing", {}).get("host_shift_x", 240)), slides=slides,
                            framing=framing_path, screen=screen_path, steady=steady_path,
                            soft_cut_frames=int(j_cfg.get("soft_cut_frames", 2)))

    print(f"[7/7] composite {len(frames)} frames on {a.workers} workers", flush=True)
    chunk = -(-len(frames) // a.workers)
    jobs = []
    for w in range(a.workers):
        fs = frames[w * chunk:(w + 1) * chunk]
        if fs:
            jobs.append((str(mezz), fs, w * chunk, str(work / "samples.npy"), str(work / "track.npy"), layers,
                         str(work / f"h_{w}.mp4"), str(work / f"v_{w}.mp4")))
    if os.environ.get("STUDIO_PROFILE"):  # profile the compositor in-process (development aid)
        import cProfile, pstats
        pr = cProfile.Profile(); pr.enable(); [_part(j) for j in jobs]; pr.disable()
        pstats.Stats(pr).sort_stats("cumulative").print_stats(28)
        raise SystemExit(0)
    with ProcessPoolExecutor(len(jobs)) as ex:
        done = sum(ex.map(_part, jobs))
    if done != len(frames):
        raise StageError(f"rendered {done} of {len(frames)} frames")

    sp = float(cfg.get("output", {}).get("speed", 1) or 1)
    sped = set()   # outputs already sped up inside their final encode
    outputs = {}
    for tag, fname in (("h", "master_16x9.mp4"), ("v", "short_9x16.mp4")):
        if tag == "v" and not vertical_on():
            continue
        lst = work / f"list_{tag}.txt"
        lst.write_text("".join(f"file '{work / f'{tag}_{w}.mp4'}'\n" for w in range(len(jobs))))
        out = out_dir / f"{name}_{fname}"
        if tag == "h" and cfg.get("output", {}).get("master_4k", True):
            # Upscale the master to 2160p: crisper on 4K screens, and YouTube streams 4K uploads at a much
            # higher bitrate, so even 1080p sources look cleaner. Real detail still needs 4K recording.
            out = out_dir / f"{name}_master_4k.mp4"
            vcodec = ["-vf", "scale=3840:2160:flags=lanczos,cas=0.35", "-c:v", "libx264", "-preset", "veryfast",
                      "-crf", "20", "-pix_fmt", "yuv420p"]
        else:
            vcodec = ["-c:v", "copy"]
        sep = cfg.get("output", {}).get("breaks") == "separate" and tag == "h"
        if sep and brk:
            # the editor places the cards himself: the master keeps only the cuts (a repeated take, or the words a
            # card replaces), and every card is its own file with the time it goes at in this master
            spl = [dict(b, h=None, v=None) if b["kind"] != "cut" else b for b in brk if b["t"] >= 0 and b["back"] > b["t"]]
            if tag == "h":
                _cards_apart(brk, out_dir, name, report, vcodec, sp)
        else:
            spl = brk
        if spl:  # breaks stop the program: join the parts first, then cut each break in (picture and sound)
            joined = work / f"joined_{tag}.mp4"
            run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(joined)])
            w_, h_ = (1920, 1080) if tag == "h" else (1080, 1920)
            post = vcodec[1] if vcodec[0] == "-vf" else ""      # 4K upscale runs after the splice
            vc = vcodec[2:] if post else ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p"]
            breaks.splice(joined, master_wav, spl, tag, w_, h_, out, vc, post)
        else:
            vc_, af_ = list(vcodec), "apad"
            if sp != 1 and vc_[0] == "-vf":   # the master is encoded here anyway: speed it up in the same pass
                vc_[1] = f"setpts=PTS/{sp},fps={FPS}," + vc_[1]
                af_ = f"atempo={sp},alimiter=limit=0.7:level=false:attack=2:release=60,aresample=48000,apad"  # atempo lifts peaks
                sped.add(out)
            run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-i", str(master_wav),
                 "-map", "0:v", "-map", "1:a"] + vc_ + ["-af", af_, "-c:a", "aac", "-b:a", "192k", "-shortest",
                 "-movflags", "+faststart", str(out)])
        outputs[out.name.replace(f"{name}_", "")] = out

    if sp != 1:  # a faster cut for the short platforms: picture and sound together, voice pitch kept (atempo)
        for k, o in outputs.items():
            if o in sped:
                continue
            tmp = o.with_name(o.stem + "_sp.mp4")
            run(["ffmpeg", "-v", "error", "-y", "-i", str(o), "-map", "0:v:0", "-map", "0:a:0",
                 "-vf", f"setpts=PTS/{sp},fps=30", "-af", f"atempo={sp},aresample=48000",
                 "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                 "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(tmp)])
            tmp.replace(o)
        report["speed"] = sp

    qc.check(outputs, report)
    report["render_minutes"] = round((time.time() - t_start) / 60, 1)
    md = qc.write_report(report, work)
    for extra in (md, work / "report.json", work / "edl.txt", work / "transcript.json", work / "transcript.txt"):
        if extra.exists():
            shutil.copy(extra, out_dir / f"{name}_{extra.name}")
    print(md.read_text(encoding="utf-8"))
    if not all(e["pass"] for e in report["qc"].values()):
        sys.exit(2)


if __name__ == "__main__":
    try:
        main()
    except StageError as e:
        print(f"STOPPED: {e}", file=sys.stderr)
        sys.exit(1)
