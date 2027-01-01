"""Put a stage short together: 3D pictures + words (browser) + presenter + sound.

python scripts/stage_comp.py jobin/spec.json --shots "3 4" --tag test --out out [--still]
Reads frames/<shot>/f_*.png and m_*.png, source/ (voice, clips, faces, g_*.png) and music/. All words come from the spec.
Order, back to front: wall, pale word painted on the wall, circle, presenter, words, objects that stand in front.
"""
import argparse, glob, json, math, os, subprocess, sys
from pathlib import Path

import cv2
import numpy as np
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from studio_post.keyer import Keyer, despill  # noqa: E402

FPS, W, H = 30, 1080, 1920
hexc = lambda h: np.array([int(h[i:i + 2], 16) for i in (5, 3, 1)], np.float32) / 255
over = lambda a, rgb, m: a * (1 - m) + rgb * m


class Words:
    def __init__(self, page): self.p = page
    def load(self, d): self.p.evaluate("d=>setup(d)", d); self.cache = {}
    def at(self, t):
        self.p.evaluate("t=>render(t)", t)
        im = cv2.imdecode(np.frombuffer(self.p.screenshot(omit_background=True, type="png"), np.uint8), -1).astype(np.float32) / 255
        return im[..., :3], im[..., 3:]


class Presenter:
    def __init__(self, src, box):
        s = [cv2.imread(f) for f in sorted(glob.glob(f"{src}/g_*.png"))]
        h, w = s[0].shape[:2]; x, y, bw, bh = box; self.box = box
        c = [cv2.resize(i[round(y * h):round((y + bh) * h), round(x * w):round((x + bw) * w)], (640, 360)) for i in s]
        self.k = Keyer(np.stack(c))

    def cut(self, fr, p):
        """fr: full source frame -> light-matched colour and alpha on the page. p = {scale, x, y}: face centre and size."""
        h, w = fr.shape[:2]; x, y, bw, bh = self.box
        f = fr[round(y * h):round((y + bh) * h), round(x * w):round((x + bw) * w)]
        a = self.k.alpha(f); a = np.clip((a - .30) / .66, 0, 1)
        col = despill(f.astype(np.float32) / 255)
        # colour at the soft edge comes from inside the person, so no light or dark line is left around him
        core = cv2.erode((a > .97).astype(np.uint8), np.ones((11, 11), np.uint8)).astype(np.float32)
        b = cv2.GaussianBlur(core, (0, 0), 9) + 1e-5; fill = cv2.GaussianBlur(col * core[..., None], (0, 0), 9) / b[..., None]
        k = (1 - cv2.GaussianBlur(core, (0, 0), 1.6))[..., None] * np.clip(b[..., None] * 25, 0, 1); col = col * (1 - k) + fill * k
        M = np.float32([[p["scale"], 0, p["x"] - p["cx"] * p["scale"]], [0, p["scale"], p["y"] - p["cy"] * p["scale"]]])
        col = cv2.warpAffine(col, M, (W, H), flags=cv2.INTER_AREA if p["scale"] < .6 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        a = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR)
        # morning light: a little brighter and warmer, stronger from the left. Brightness and colour only.
        g = np.clip(.5 - (np.arange(W, dtype=np.float32) - p["x"]) / (p.get("fw", 340) * 2.2), 0, 1)[None, :, None]
        col = np.clip(col, 0, 1); col = col + (col - cv2.GaussianBlur(col, (0, 0), 1.6)) * .35      # the softness of scaling
        y = col.mean(-1, keepdims=True); lift = .90 + .22 * np.clip(y / .45, 0, 1)               # skin gains light, the black shirt stays black
        col = np.clip(col, 0, 1) ** .97 * lift * (.93 + .20 * g) * (1 + np.array([-.03, .0, .018], np.float32) * (.4 + g))
        y = col @ np.array([.07, .72, .21], np.float32); col = y[..., None] + (col - y[..., None]) * .84
        top = col.max(-1, keepdims=True); col = col * np.where(top > .86, (.86 + .12 * (1 - np.exp(-(top - .86) / .12))) / np.maximum(top, 1e-6), 1)
        return np.clip(col, 0, 1).astype(np.float32), np.clip(a, 0, 1)[..., None]


def paper(im):
    """Brighter, cleaner paper in the light and the soft shade; dark objects keep their depth."""
    k = np.clip((im.max(-1, keepdims=True) - .32) / .3, 0, 1); k = k * k * (3 - 2 * k)
    sat = 1 - im.min(-1, keepdims=True) / np.maximum(im.max(-1, keepdims=True), 1e-4); k = k * (1 - np.clip((sat - .34) / .26, 0, 1))      # gold stays gold
    return im * (1 - k) + im ** np.array([.72, .74, .74], np.float32) * k


def shadow(a, dx, dy, blur, k):
    M = np.float32([[1, 0, dx], [0, 1, dy]]); s = cv2.resize(cv2.warpAffine(a, M, (W, H)), (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    return 1 - k * cv2.resize(cv2.GaussianBlur(s, (0, 0), blur / 4), (W, H))[..., None]


class Shot:
    def __init__(self, sh, spec, src, frames, words, pres):
        self.s = spec["shots"][sh]; self.t = spec["text"][sh]; self.d = f"{frames}/{sh}"; self.src, self.words, self.pres = src, words, pres
        self.have = sorted(int(Path(f).stem[2:]) for f in glob.glob(f"{self.d}/f_*.png"))
        if not self.have: raise SystemExit(f"no pictures for shot {sh}")
        self.front = [x for x in self.t["lines"] if x["kind"] != "wall"]; self.wall = [x for x in self.t["lines"] if x["kind"] == "wall"]
        self.cap = cv2.VideoCapture(f"{src}/c_{self.s['clip']}.mp4") if "clip" in self.s else None; self.memo = {}

    def layer(self, which, t):
        if Shot.loaded is not which: self.words.load({**self.t, "lines": which}); Shot.loaded = which
        return self.words.at(t)
    loaded = None

    def base(self, n):
        k = min(self.have, key=lambda x: abs(x - n))
        if k not in self.memo: self.memo = {k: tuple(cv2.imread(f"{self.d}/{c}_{k:04d}.png").astype(np.float32) / 255 for c in "fm")}
        return self.memo[k]

    def frame(self, t, bare=False):
        n = round(t * FPS); im, m = self.base(n); m = m[..., :1]; im = paper(im) if self.s.get("paper") else im; out = im.copy()
        if self.wall and not bare:
            _, a = self.layer(self.wall, t); out = out * (1 - a * (1 - hexc(self.t["wall_tint"])))
        if "person" in self.s:
            p = self.s["person"]; c = self.s["circle"]; yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            d = np.clip(c[2] - np.hypot(xx - c[0], yy - c[1]) + .5, 0, 1)[..., None]; out = over(out, hexc("#1E7A58"), d)
            if self.cap: self.cap.set(cv2.CAP_PROP_POS_MSEC, (self.s["clip_from"] + t) * 1000); ok, fr = self.cap.read()
            else: fr = cv2.imread(f"{self.src}/s_{self.s['face']}.jpg")
            col, a = self.pres.cut(fr, p); out = out * shadow(a[..., 0], 26, 16, 26, .22); out = over(out, col, a)
            if m.max() > .1: out = out * (1 - (1 - shadow(m[..., 0], 20, 10, 30, .45)) * a)     # the object's shadow falls on him
        if self.front and not bare: rgb, a = self.layer(self.front, t); out = over(out, rgb, a)
        if not self.t.get("words_over"): out = over(out, im, m)
        return out


def grain(im, n):
    g = np.random.default_rng(n).normal(0, .0065, (H // 2, W // 2, 1)).astype(np.float32); g = cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
    return np.clip(im + g, 0, 1)


def side(old, new, u):
    """Side move: the old page leaves to the right, the new one enters from the left, with real blur."""
    e = lambda x: x * x * (3 - 2 * x); acc = 0; N = 14; du = 1 / (.4 * FPS) * .8
    strip = np.hstack([new, old])
    for i in range(N):
        x = (1 - e(min(1, max(0, u + du * (i / N - .5))))) * W
        acc = acc + cv2.warpAffine(strip, np.float32([[1, 0, -x], [0, 1, 0]]), (W, H), flags=cv2.INTER_LINEAR)
    return acc / N


# ---------- sound ----------
SR = 48000
def tone(fs, taus, amps, dur): t = np.arange(int(dur * SR)) / SR; return sum(a * np.sin(2 * np.pi * f * t + i) * np.exp(-t / tau) for i, (f, tau, a) in enumerate(zip(fs, taus, amps)))
def noise(dur, lo, hi, seed=1):
    n = int(dur * SR); X = np.fft.rfft(np.random.default_rng(seed).normal(size=n)); f = np.fft.rfftfreq(n, 1 / SR)
    x = np.fft.irfft(X * (1 / (1 + (lo / np.maximum(f, 1)) ** 4)) * (1 / (1 + (f / hi) ** 4)), n); return x / np.abs(x).max()
def env(n, a, tau): t = np.arange(n) / SR; return np.minimum(1, t / a) * np.exp(-np.maximum(0, t - a) / tau)
def sfx_snap():
    o = np.zeros(int(.8 * SR)); c = noise(.05, 1500, 9000, 2); o[:len(c)] += .9 * c * env(len(c), .0006, .007)
    o += .75 * tone([1870, 2960, 4310, 6150], [.05, .035, .025, .015], [1, .7, .5, .3], .8) * .5
    b = noise(.25, 60, 420, 3); o[:len(b)] += 1.0 * b * env(len(b), .001, .035); o += .8 * tone([128, 196], [.05, .035], [1, .6], .8)
    k = int(.045 * SR); r = noise(.03, 1200, 7000, 4); o[k:k + len(r)] += .28 * r * env(len(r), .0006, .006); return o
def sfx_fork(i):
    f = 2050 * 2 ** (i / 12 * 1.3); o = tone([f, f * 2.42, f * 4.1, f * 1.006], [.085, .05, .025, .09], [1, .55, .3, .5], .5) * .4
    c = noise(.02, 2500, 11000, 10 + i); o[:len(c)] += .5 * c * env(len(c), .0004, .004); s = noise(.06, 200, 900, 20 + i); o[:len(s)] += .35 * s * env(len(s), .001, .014); return o
def sfx_air(d=.55): x = noise(d, 250, 2600, 5); t = np.linspace(0, 1, len(x)); return x * np.sin(np.pi * t ** .8) ** 2


def mix(spec, T, pieces, marks, music, out):
    """pieces: [(voice name, source from, source to, at)]; marks: [(sound, at, level)]. Voice first, everything else under it."""
    n = int(T * SR); voice = np.zeros(n)
    for name, a, b, at in pieces:
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", f"source/v_{name}.wav", "-af", "highpass=f=80,acompressor=threshold=-20dB:ratio=3:attack=5:release=120:makeup=2", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], check=True, capture_output=True).stdout
        v = np.frombuffer(raw, np.float32); s = int((a - spec["voice"][name][0] + .25) * SR); v = v[s:s + int((b - a) * SR)].copy(); f = int(.04 * SR)
        v[:f // 2] *= np.linspace(0, 1, f // 2); v[-f:] *= np.linspace(1, 0, f); i = int(at * SR); v = v[:n - i]; voice[i:i + len(v)] += v
    sp = np.sqrt(np.mean(voice[np.abs(voice) > .01] ** 2)); voice *= 10 ** (-17 / 20) / sp
    m = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-ss", str(spec.get("music_from", 0)), "-i", music, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], check=True, capture_output=True).stdout, np.float32)[:n].copy()
    m *= 10 ** ((-17 - 18) / 20) / np.sqrt(np.mean(m ** 2)); k = int(.25 * SR); m[:k] *= np.linspace(0, 1, k); m[-k:] *= np.linspace(1, 0, k)
    fx = np.zeros(n)
    for x, at, lev in marks:
        i = max(0, int(at * SR)); x = (x / np.abs(x).max() * lev)[:n - i]; fx[i:i + len(x)] += x
    mixd = voice + fx; mixd[:len(m)] += m; raw = out.with_suffix(".f32"); raw.write_bytes(mixd.astype(np.float32).tobytes())
    base = ["ffmpeg", "-hide_banner", "-nostats", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", str(raw)]
    r = subprocess.run(base + ["-af", "ebur128=framelog=quiet", "-f", "null", "-"], capture_output=True, text=True).stderr; I = float(r.split("I:")[-1].split("LUFS")[0])
    subprocess.run(base + ["-af", f"volume={-14 - I:.2f}dB,aresample=192000,alimiter=limit={10 ** (-1.6 / 20):.4f}:level=false:attack=2:release=60,aresample=48000", "-ac", "2", str(out)], check=True, capture_output=True); raw.unlink()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("spec")
    for a, d in (("--shots", ""), ("--tag", "v1"), ("--out", "out"), ("--frames", "frames"), ("--src", "source"), ("--music", "")): ap.add_argument(a, default=d)
    a = ap.parse_args(); spec = json.load(open(a.spec)); out = Path(a.out); out.mkdir(exist_ok=True); pres = None
    with sync_playwright() as pw:
        ex = os.environ.get("CHROME_PATH"); br = pw.chromium.launch(executable_path=ex if ex else None, args=["--allow-file-access-from-files"])
        pg = br.new_page(viewport={"width": W, "height": H}); pg.goto((ROOT / "graphics/shorts/stage_words.html").as_uri()); w = Words(pg)
        mk = lambda s: Shot(s, spec, a.src, a.frames, w, pres)
        if a.tag.startswith("still"):
            for s in a.shots.split():
                if "person" in spec["shots"][s] and pres is None: pres = Presenter(a.src, spec["crop"])
                sh = mk(s); im = grain(sh.frame(spec["shots"][s]["still"]), 1); cv2.imwrite(str(out / f"shot_{int(s):02d}.png"), im * 255); cv2.imwrite(str(out / f"shot_{int(s):02d}.jpg"), im * 255, [1, 95])
            return
        T = spec["test"]; v = out / "v.mp4"; n = round(sum(spec["shots"][s]["dur"] for s in T["shots"]) * FPS)
        enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264", "-crf", "17", "-preset", "slow", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", str(v)], stdin=subprocess.PIPE)
        k = 0; prev = cv2.imread(f"{a.frames}/{T['before']}/" + sorted(os.listdir(f"{a.frames}/{T['before']}"))[0]).astype(np.float32) / 255; marks = []; t0 = 0
        for s in T["shots"]:
            sh = mk(s); d = spec["shots"][s]
            for f in range(round(d["dur"] * FPS)):
                t = f / FPS; im = sh.frame(t)
                if s == T["shots"][0] and t < .2: im = side(prev, im, .5 + t / .4)
                enc.stdin.write((grain(im, k) * 255 + .5).astype(np.uint8).tobytes()); k += 1
            if "snap" in d: marks.append((sfx_snap(), t0 + d["snap"], .42))
            for i, h in enumerate(d.get("hits", [])): marks.append((sfx_fork(i), t0 + h, .13 + .012 * i + (.05 if i == 6 else 0)))
            t0 += round(d["dur"] * FPS) / FPS
        enc.stdin.close(); enc.wait(); marks.append((sfx_air(), -.0, .07))
        mix(spec, k / FPS, T["voice"], marks, a.music or glob.glob("music/*")[0], out / "a.wav")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(v), "-i", str(out / "a.wav"), "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", str(out / f"{a.tag}.mp4")], check=True)
        v.unlink(); (out / "a.wav").unlink()


if __name__ == "__main__":
    main()
