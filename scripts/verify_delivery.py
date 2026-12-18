"""Check APS output completeness and rclone delivery. Keep file details private."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import yaml


def manifest(folder, config):
    name = config["job"]
    options = config.get("output") or {}
    master = "master_4k.mp4" if options.get("master_4k", True) else "master_16x9.mp4"
    required = {master}
    if options.get("vertical", True):
        required.add("short_9x16.mp4")
    files = {}
    for item in folder.rglob("*"):
        if item.is_symlink():
            raise ValueError("symlink")
        if item.is_file():
            with item.open("rb") as stream:
                files[item.relative_to(folder).as_posix()] = (
                    item.stat().st_size,
                    hashlib.file_digest(stream, "md5").hexdigest(),
                )
    for suffix in required | {"report.md", "report.json"}:
        if files.get(f"{name}_{suffix}", (0,))[0] <= 0:
            raise ValueError("missing output")
    report = json.loads((folder / f"{name}_report.json").read_text(encoding="utf8"))
    if report.get("job") != name:
        raise ValueError("report belongs to a different job")
    qc = report["qc"]
    if set(qc) != required or any(row.get("pass") is not True for row in qc.values()):
        raise ValueError("QC not passed")
    return files


def verify(files, dest):
    output = subprocess.check_output(
        ["rclone", "lsjson", dest, "-R", "--files-only", "--hash-type", "MD5"],
        stderr=subprocess.DEVNULL,
    )
    remaining = files.copy()
    for row in json.loads(output):
        path = row["Path"]
        if path not in files:
            continue
        found = (
            row["Size"],
            {k.lower(): v.lower() for k, v in row["Hashes"].items()}["md5"],
        )
        if remaining.pop(path, None) != found:
            raise ValueError("duplicate or mismatch")
    if remaining:
        raise ValueError("missing delivery")


def deliver(folder, job, dest):
    config = yaml.safe_load(job.read_text(encoding="utf8"))
    files = manifest(folder, config)
    subprocess.run(
        ["rclone", "copy", str(folder), dest, "--checksum", "-q"],
        check=True,
        stderr=subprocess.DEVNULL,
    )
    verify(files, dest)


if __name__ == "__main__":
    try:
        deliver(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
    except Exception:
        sys.exit("Delivery verification failed. Keep job in inbox.")
