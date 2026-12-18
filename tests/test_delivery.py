import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from scripts.verify_delivery import deliver, manifest, verify


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.out = root / "out"
        self.out.mkdir()
        self.dest = root / "dest"
        self.job = root / "job.yaml"
        self.job.write_text("job: fixture")
        self.cfg = {"job": "fixture"}
        self.qc = {n: {"pass": True} for n in ("master_4k.mp4", "short_9x16.mp4")}
        for n in list(self.qc) + ["report.md"]:
            self.file(n).write_text("example")
        self.report()

    def file(self, name):
        return self.out / ("fixture_" + name)

    def report(self):
        self.file("report.json").write_text(
            json.dumps({"job": "fixture", "qc": self.qc})
        )

    def send(self):
        deliver(self.out, self.job, str(self.dest))

    def test_success(self):
        self.send()

    def test_missing_companion(self):
        self.file("short_9x16.mp4").unlink()
        self.assertRaises(ValueError, self.send)

    def test_zero(self):
        self.file("master_4k.mp4").write_bytes(b"")
        self.assertRaises(ValueError, self.send)

    def test_failed_qc(self):
        self.qc["master_4k.mp4"]["pass"] = False
        self.report()
        self.assertRaises(ValueError, self.send)

    def test_missing_report(self):
        self.file("report.md").unlink()
        self.assertRaises(ValueError, self.send)

    def test_1080_only(self):
        self.job.write_text("job: fixture\noutput: {vertical: false, master_4k: false}")
        self.file("master_4k.mp4").rename(self.file("master_16x9.mp4"))
        self.file("short_9x16.mp4").unlink()
        self.qc = {"master_16x9.mp4": {"pass": True}}
        self.report()
        self.send()

    def test_corrupt_readback(self):
        self.send()
        (self.dest / "fixture_master_4k.mp4").write_text("corrupt")
        self.assertRaises(
            ValueError, verify, manifest(self.out, self.cfg), str(self.dest)
        )

    def test_missing_remote(self):
        self.send()
        (self.dest / "fixture_report.md").unlink()
        self.assertRaises(
            ValueError, verify, manifest(self.out, self.cfg), str(self.dest)
        )

    def test_duplicate(self):
        with patch(
            "subprocess.check_output",
            return_value=json.dumps(
                [dict(Path="a", Size=2, Hashes={"MD5": "abc"})] * 2
            ),
        ):
            self.assertRaises(ValueError, verify, {"a": (2, "abc")}, "fixture")

    def test_failed_copy(self):
        with patch("subprocess.run", side_effect=OSError("simulated copy failure")):
            self.assertRaises(OSError, self.send)

    def test_missing_hash(self):
        with patch(
            "subprocess.check_output",
            return_value=json.dumps([dict(Path="a", Size=2, Hashes={})]),
        ):
            self.assertRaises(KeyError, verify, {"a": (2, "abc")}, "fixture")

    def test_wrong_report(self):
        self.file("report.json").write_text(json.dumps({"job": "other", "qc": self.qc}))
        self.assertRaises(ValueError, self.send)

    def test_archive_gate(self):
        # Exercise the actual delivery tail without reading a Drive config.
        script = Path("scripts/drive_job.sh").resolve().read_text()
        tail = script[script.index('dest="$RENDERS/$JOB"') :]
        setup = """
        set -euo pipefail
        JOB=fixture INBOX=in ARCHIVE=archive RENDERS=out GITHUB_OUTPUT=output
        started_md5=$(printf job | md5sum | cut -d' ' -f1)
        python3() { return "$delivery"; }
        rclone() {
          case "$1" in
            cat) printf '%s' "$readback";;
            moveto) touch moved;;
            rcat) cat >/dev/null;;
          esac
        }
        """
        for render, delivery, readback, archived in [
            (0, 0, "job", True),
            (1, 0, "job", False),
            (0, 1, "job", False),
            (0, 0, "changed", False),
        ]:
            with self.subTest(render=render, delivery=delivery, readback=readback):
                with tempfile.TemporaryDirectory() as folder:
                    root = Path(folder)
                    (root / "run.log").touch()
                    settings = (
                        f"code={render} delivery={delivery} readback={readback}\n"
                    )
                    result = subprocess.run(
                        ["bash", "-c", setup + settings + tail],
                        cwd=root,
                        capture_output=True,
                    )
                    self.assertEqual(result.returncode == 0, not (render or delivery))
                    self.assertEqual((root / "moved").exists(), archived)
                    self.assertEqual((root / "output").exists(), archived)
                    if archived:
                        self.assertEqual(
                            (root / "output").read_text().strip(), "verified=true"
                        )
