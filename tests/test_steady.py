"""The presenter must not jump sideways at a cut: a drawn figure on green, cut between two places."""
import subprocess

import cv2
import numpy as np

from studio_post import joins


def test_body_carries_on_across_cuts(tmp_path):
    xs = [900 + 8 * np.sin(k / 20) for k in range(60)] + [960 + 8 * np.sin(k / 20) for k in range(60)] + [880.0] * 60
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1920x1080", "-r", "30", "-i", "-",
                          "-c:v", "libx264", "-preset", "ultrafast", "-crf", "12", "-pix_fmt", "yuv420p", str(tmp_path / "m.mp4")], stdin=subprocess.PIPE)
    for x in xs:
        f = np.full((1080, 1920, 3), (40, 200, 40), np.uint8)
        x = int(round(x))
        cv2.ellipse(f, (x, 1080), (400, 620), 0, 0, 360, (25, 20, 20), -1)
        cv2.ellipse(f, (x, 300), (110, 160), 0, 0, 360, (130, 160, 210), -1)
        cv2.circle(f, (x - 40, 280), 14, (20, 20, 20), -1); cv2.circle(f, (x + 40, 280), 14, (20, 20, 20), -1)
        p.stdin.write(f.tobytes())
    p.stdin.close(); p.wait()
    n = len(xs)
    track = np.zeros((n, 9), np.float32)
    track[:, 0], track[:, 1], track[:, 2], track[:, 3], track[:, 4] = xs, 300, 220, 320, 1
    rep = {}
    off = joins.steady(tmp_path / "m.mp4", list(range(n)), track, [60, 120], np.ones(n, bool), {}, rep)
    pos = np.array(xs) + off[:, 0]
    assert abs(pos[60] - pos[59]) < 3 and abs(pos[120] - pos[119]) < 3, (pos[58:62], pos[118:122])
    assert np.abs(np.diff(off[:, 0]))[[k for k in range(n - 1) if k not in (59, 119)]].max() < 1.4   # eases, never darts
    assert rep["steady"]["cuts_matched"] == 2
