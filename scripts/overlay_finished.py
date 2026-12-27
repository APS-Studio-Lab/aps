"""Lay cards (graphics/overlays) over a FINISHED master without re-rendering it: only the stretch around each card
is encoded again (from keyframe to keyframe, with the master's own settings); everything else is copied as it is.

python scripts/overlay_finished.py <master.mp4> <cards.yaml> <out.mp4>
cards.yaml: overlays: [{overlay: namecard, at_s: 12.3, seconds: 6, ...data}], at_s on the finished master's timeline.
A namecard needs a licensed photo (wikipedia / commons / photo + photo_credit), or no_photo: true said on purpose.
The sound is kept, with true peaks held under -1 dBTP. The original file is never changed."""
import subprocess
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio_post import overlays  # noqa: E402
from studio_post.util import Browser, StageError, ffprobe, run, video_stream  # noqa: E402


def main(src: Path, spec: Path, out: Path) -> None:
    work = out.parent / "_ov"
    work.mkdir(parents=True, exist_ok=True)
    vs = video_stream(ffprobe(src))
    w, h, total = int(vs["width"]), int(vs["height"]), int(vs["nb_frames"])
    pk = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time,flags", "-of", "csv=p=0", str(src)]).stdout
    keys = sorted(round(float(ln.split(",")[0]) * 30) for ln in pk.splitlines() if ",K" in ln)
    cards = sorted(yaml.safe_load(spec.read_text(encoding="utf-8"))["overlays"], key=lambda c: float(c["at_s"]))
    spans = []
    with Browser() as br:
        for i, c in enumerate(cards):
            d = {k: v for k, v in c.items() if k not in ("overlay", "at_s", "seconds", "no_photo")}
            if c["overlay"] == "namecard" and not c.get("no_photo") and not any(d.get(k) for k in ("wikipedia", "commons", "photo")):
                raise StageError(f"card {i}: a namecard needs a licensed photo")
            clip, _ = overlays.render(br, c["overlay"], d, float(c["seconds"]), work, str(i))
            f0 = round(float(c["at_s"]) * 30)
            f1 = f0 + round(float(c["seconds"]) * 30)
            a = max(k for k in keys if k <= f0)
            b = min([k for k in keys if k >= f1] or [total])
            if spans and a < spans[-1][1]:   # two cards inside one stretch
                spans[-1][1] = max(b, spans[-1][1]); spans[-1][2].append((clip, f0))
            else:
                spans.append([a, b, [(clip, f0)]])
    # the untouched stretches: cut on the master's own keyframes, copied bit for bit
    cuts = sorted({k for a, b, _ in spans for k in (a, b) if 0 < k < total})
    seg = work / "seg_%02d.ts"
    run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-map", "0:v:0", "-c", "copy", "-bsf:v", "h264_mp4toannexb", "-f", "segment",
         "-segment_frames", ",".join(map(str, cuts)), "-segment_format", "mpegts", "-reset_timestamps", "1", str(seg)])
    edges = [0] + cuts + [total]
    lines = []
    for k, (a, b) in enumerate(zip(edges, edges[1:])):
        p = work / f"seg_{k:02d}.ts"
        cs = next((c for x, y, c in spans if x == a), None)
        if cs:
            p = work / f"new_{k:02d}.ts"
            ins, fc, last = [], [], "0:v"
            for q, (clip, f0) in enumerate(cs):
                ins += ["-i", str(clip)]
                fc.append(f"[{q + 1}:v]scale={w}:{h}:flags=lanczos,setpts=PTS-STARTPTS+{(f0 - a) / 30:.5f}/TB[c{q}]")
                fc.append(f"[{last}][c{q}]overlay=0:0:eof_action=pass[o{q}]"); last = f"o{q}"
            run(["ffmpeg", "-v", "error", "-y", "-ss", f"{a / 30:.5f}", "-i", str(src)] + ins + ["-filter_complex", ";".join(fc),
                 "-map", f"[{last}]", "-an", "-frames:v", str(b - a), "-r", "30", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                 "-pix_fmt", "yuv420p", "-bsf:v", "h264_mp4toannexb", "-f", "mpegts", str(p)])
        got = int(run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=nb_read_packets",
                       "-of", "csv=p=0", str(p)]).stdout.split()[0].strip(","))
        if got != b - a:
            raise StageError(f"stretch {k} has {got} frames, expected {b - a}")
        lines += [f"file '{p.resolve()}'", f"duration {(b - a) / 30:.6f}"]
    lst = work / "l.txt"
    lst.write_text("\n".join(lines) + "\n")
    run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-i", str(src), "-map", "0:v", "-map", "1:a:0",
         "-c:v", "copy", "-video_track_timescale", "15360",
         "-af", "alimiter=limit=0.8:level=false:attack=2:release=60,aresample=48000", "-c:a", "aac", "-b:a", "256k",
         "-movflags", "+faststart", str(out)])
    n = int(video_stream(ffprobe(out))["nb_frames"])
    if n != total:
        raise StageError(f"the new file has {n} frames, the master {total}")
    err = run(["ffmpeg", "-v", "error", "-i", str(out), "-map", "0:v", "-f", "null", "-"]).stderr
    if err.strip():
        raise StageError("the new file does not decode cleanly: " + err[:200])
    print("done", n, "frames,", sum(b - a for a, b, _ in spans), "encoded again")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
