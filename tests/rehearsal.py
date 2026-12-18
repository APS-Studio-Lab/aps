"""Synthetic post-production rehearsal. Run with python tests/rehearsal.py on Linux."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from textwrap import dedent

import cv2 as c
import numpy as np


def presenter():
    """Draw a moving test subject's source frame for the real face tracker."""
    f = np.full((360, 640, 3), (40, 168, 36), np.uint8)

    def oval(x, y, w, h, color):
        c.ellipse(f, (x, y), (w, h), 0, 0, 360, color, -1, c.LINE_AA)

    skin = (119, 166, 211)
    dark = (30, 32, 44)
    oval(320, 354, 115, 109, (126, 72, 43))
    oval(320, 235, 32, 42, skin)
    oval(320, 150, 68, 93, dark)
    oval(320, 164, 62, 82, skin)
    for i in (-1, 1):
        oval(320 + i * 61, 167, 9, 17, skin)
        x = 320 + i * 25
        oval(x, 137, 17, 4, dark)
        oval(x, 151, 13, 6, (215, 228, 244))
        oval(x, 151, 6, 6, dark)
        oval(x - 2, 149, 2, 2, (255, 255, 255))
    oval(320, 180, 10, 5, (77, 117, 173))
    c.ellipse(f, (320, 194), (21, 11), 0, 10, 170, (52, 60, 127), 4)
    oval(314, 91, 58, 18, dark)
    return f


def main():
    if not __debug__:
        raise RuntimeError("Rehearsal requires assertions enabled")
    repo = Path(__file__).resolve().parents[1]
    root = Path(tempfile.mkdtemp(prefix="aps-rehearsal-", dir=repo.parent))
    print(root, flush=True)
    drive = root / "storage"
    job = drive / "01_Inbox" / "fixture"
    dest = drive / "02_Renders" / "fixture"
    archive = drive / "99_Archive" / "fixture"
    job.mkdir(parents=True)
    (drive / "00_Brand").mkdir()
    (job / "job.yaml").write_text(
        dedent("""\
    job: fixture
    inputs: {video: sample.mp4}
    edit: {mode: keep, tighten: false}
    transcript: {enabled: false}
    captions: {enabled: false}
    output: {master_4k: true, vertical: true}
    """)
    )
    c.imwrite(str(root / "host.png"), presenter())
    env = {
        "PATH": str(Path(sys.executable).parent) + ":" + os.environ["PATH"],
        "HOME": str(root),
        "RCLONE_CONFIG": "/dev/null",
        "RCLONE_CONFIG_GDRIVE_TYPE": "local",
        "STUDIO_ROOT": str(drive),
        "GITHUB_RUN_ID": "fixture",
        "OPENBLAS_NUM_THREADS": "1",
        "CHROME_PATH": os.environ.get("CHROME_PATH")
        or shutil.which("chromium")
        or shutil.which("google-chrome")
        or "",
    }
    # First damage a short delivery. Then replace the source and explicitly
    # retry the held job with enough audio for the integrated loudness test.
    for attempt, duration in enumerate([1, 11]):
        run = root / str(attempt)
        run.mkdir()
        for folder in ("studio_post", "graphics", "scripts", "brand"):
            (run / folder).symlink_to(repo / folder)
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-loop",
                "1",
                "-framerate",
                "30",
                "-i",
                str(root / "host.png"),
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=48000",
                "-t",
                str(duration),
                "-vf",
                "scale=1280:720,crop=1248:702:x='16+12*sin(t*4)':y=8",
                "-pix_fmt",
                "yuv420p",
                "-c:v",
                "libx264",
                "-c:a",
                "aac",
                str(job / "sample.mp4"),
            ],
            check=True,
        )
        receipt = run / "receipt"
        if not attempt:
            wrapper = run / "rclone"
            wrapper.write_text(
                dedent("""\
            #!/bin/bash
            set -eu
            if [[ "$1" == lsjson && "$2" == "gdrive:$STUDIO_ROOT/02_Renders/fixture" ]]; then
              printf 'BAD!' | dd of="$STUDIO_ROOT/02_Renders/fixture/fixture_master_4k.mp4" conv=notrunc status=none
              touch injected
            fi
            exec """)
                + shutil.which("rclone")
                + ' "$@"\n'
            )
            wrapper.chmod(0o700)
        result = subprocess.run(
            ["bash", "scripts/drive_job.sh", "fixture"],
            check=False,
            cwd=run,
            env=dict(
                env, PATH=str(run) + ":" + env["PATH"], GITHUB_OUTPUT=str(receipt)
            ),
        )
        if not attempt:
            assert (run / "injected").exists() and result.returncode != 0
            assert (
                (job / "_failed.txt").exists()
                and not archive.exists()
                and not receipt.exists()
            )
            assert not (job / "_processing.txt").exists()
            original = run / "work/fixture/out"
            master = "fixture_master_4k.mp4"
            assert (original / master).stat().st_size == (dest / master).stat().st_size
            assert (dest / master).read_bytes()[:4] == b"BAD!"
            print("PASS: corrupt delivery held", flush=True)
            # Retry the exact bytes in a separate staging directory. No job can be archived here.
            repair = root / "repair"
            shutil.copytree(dest, repair)
            subprocess.run(
                [
                    sys.executable,
                    "scripts/verify_delivery.py",
                    str(original),
                    str(job / "job.yaml"),
                    str(repair),
                ],
                cwd=run,
                env=env,
                check=True,
            )
            assert (original / master).read_bytes() == (repair / master).read_bytes()
            print("PASS: checksum retry repaired same-size damage", flush=True)
        else:
            result.check_returncode()
            assert (
                receipt.read_text().strip() == "verified=true"
                and not job.exists()
                and (archive / "job.yaml").exists()
            )
            qc = json.loads((dest / "fixture_report.json").read_text())["qc"]
            print(qc)
            for name, size in [
                ("master_4k.mp4", "3840x2160"),
                ("short_9x16.mp4", "1080x1920"),
            ]:
                assert (
                    qc[name]["resolution"] == size
                    and qc[name]["pass"]
                    and qc[name]["video_s"] >= 10
                )
                subprocess.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-xerror",
                        "-i",
                        str(dest / ("fixture_" + name)),
                        "-f",
                        "null",
                        "-",
                    ],
                    check=True,
                )
            print("PASS: retry verified and archived")


if __name__ == "__main__":
    main()
