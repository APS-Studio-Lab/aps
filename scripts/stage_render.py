"""3D pictures for the stage short (Blender as a Python module, Cycles on the processor).

python scripts/stage_render.py --shots "3 4" --frames all|0.5,1.2 --part 0/8 --out out [--timing jobin/spec.json] [--scale 50]

Each shot is a scene builder plus a pose function of time (seconds inside the shot). Poses are keyed on every half
frame so fast moves get true motion blur. Writes <out>/<shot>/f_0001.jpg (the picture, highlights rolled off so the
light never burns to plain white) and m_0001.png (mask of the objects, to slide words and the presenter behind them).
"""
import argparse, json, math, os, random, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy
import numpy as np
from mathutils import Quaternion, Vector
import stage_lib as L
from stage_lib import DG, GO, INK, LG, PA, aim, area, box, cam, cherry, fork, icing, lathe, mat, parent, plate, sponge, stage, sun, tube, tyre, window

FPS = 30
R = math.radians


def clamp(x): return max(0.0, min(1.0, x))
def out3(x): return 1 - (1 - clamp(x)) ** 3
def in2(x): return clamp(x) ** 2
def ring(t, amp, tau, period): return amp * math.exp(-t / tau) * math.sin(2 * math.pi * t / period) if t > 0 else 0.0


def steel(): return mat('steel', '#D9DAD6', .22, 1)
def white_china(): return mat('pl', '#F4EEDF', .25, coat=.6)
def cream(): return mat('ic', '#F8EFDD', .38, coat=.35, sss=.2)
def dark_cherry(): return mat('ch', DG, .15, coat=1)


def green_light(turn=0.0):
    sr = (R(51), R(8), R(-38 + turn)); sun(sr, 5.6); window((-3.2, -3.2, 6.2), sr, 3.5, 5.8)
    area((4, -5, 5), (0, 0, 1), 160, 5, (1, .95, .85)); area((-3, 3, 6), (0, 0, 1), 130, 3, (.9, 1, .95))


def paper_light(turn=0.0, e=3.3, fill=250):
    sr = (R(50), R(10), R(-40 + turn)); sun(sr, e, size=.02, col=(1, .93, .80)); window((-3.4, -3.4, 7), sr, 4.4, 8, bar=.17)
    area((5, -6, 5), (0, 0, 2), fill, 6, (1, .97, .9)); area((-3, 4, 7), (0, 0, 2), 120, 3)


def small_cake(body=None):
    sp = body or mat('sp', '#E9C58C', .85, bump=.6, scale=40)
    return [sponge(.62, 0, .52, sp), icing(.62, .52, cream(), 3, .30, .045)] + cherry(.56, dark_cherry(), mat('i', INK, .5), 1)


def dolly(k, dur, focus):
    """A very slow move towards the focus: k of the distance over the shot."""
    c = bpy.context.scene.camera; a = Vector(c.location); f = Vector(focus); d0 = c.data.dof.focus_distance

    def pose(t):
        u = clamp(t / dur) * k
        c.location = a.lerp(f, u); c.data.dof.focus_distance = d0 * (1 - u)
        return [(c, 'location'), (c.data.dof, 'focus_distance')]
    return pose


# ---------- shots ----------

def shot_tyre(tm):
    stage(PA, '#F1E7D1'); paper_light(0, 3.3, 300)
    t = tyre(.98, mat('ru', '#20202A', .62, bump=.25, scale=120), mat('wh', '#E9E4D6', .3, .55), mat('hb', GO, .3, .8))
    spin = parent(t); e = bpy.data.objects.new('roll', None); bpy.context.collection.objects.link(e); spin.parent = e
    base = Vector((1.02, -3.6, 1.0)); e.rotation_euler = (R(90), 0, R(26)); way = Vector((math.cos(R(26)), math.sin(R(26)), 0))
    cam((0, -9.6, 2.5), (0, .1, 2.35), 50, 5.6, (1.1, -3.9, 1.3)); d = tm.get('stop', .9)

    def pose(t):
        s = (1 - out3(t / d)) * .55          # the last turn of the roll: it is already in the picture on frame 0
        e.location = base + way * s; spin.rotation_euler = (0, 0, s / .98)
        return [(e, 'location'), (spin, 'rotation_euler')]
    return [pose]


def shot_trap(tm):
    stage(LG, LG); green_light(0)
    wood = mat('wood', '#C99A5B', .55, bump=.5, scale=14); st = steel()
    box((2.5, 3.5, .16), (0, .1, .08), wood, .03)
    y0, ln, hz = .15, 1.47, .215
    pt = lambda x, r: (x, r, 0)               # the bar lies along +Y and turns about the spring's axis
    bar = tube([(-1.0, 0, 0), (-1.0, 0, 0), pt(-1.0, .6), pt(-1.0, ln - .1), pt(-.95, ln), pt(0, ln), pt(.95, ln), pt(1.0, ln - .1), pt(1.0, .6), (1.0, 0, 0), (1.0, 0, 0)], .045, st)
    bar.location = (0, y0, hz)
    tube([(-1.15, y0, .22), (1.15, y0, .22)], .03, st)
    for sx in (-1, 1):
        tube([(sx * (.72 + .0048 * i), y0 + .11 * math.cos(i / 16 * 6.283), .24 + .11 * math.sin(i / 16 * 6.283)) for i in range(16 * 3)], .022, st)
    a0 = R(62); tip = (.1, y0 + math.cos(a0) * ln - 1.75, .24 + math.sin(a0) * ln - .2)
    rod = tube([(0, 0, 0), (.05, tip[1] * .55, tip[2] * .5), tip], .02, mat('brass', '#B98B4A', .3, 1)); rod.location = (0, 1.75, .2); rod.rotation_mode = 'QUATERNION'
    lie = Vector(tip).rotation_difference(Vector((.97, -.24, .0)))
    for x in (-.06, .06): box((.05, .05, .1), (x, 1.74, .2), st, .01)
    c = parent(small_cake(), (0, -.60, .17), (0, 0, .4), .93)
    cam((.9, -8.6, 3.7), (0, .1, 1.42), 58, 3.2, (0, -.9, .6))
    snap, fly = tm['snap'], .10

    def pose(t):
        u = clamp((t - (snap - fly)) / fly)
        bar.rotation_euler = (a0 + (math.pi - a0) * in2(u), 0, 0)
        v = clamp((t - (snap - fly)) / .16); rod.rotation_quaternion = Quaternion().slerp(lie, in2(v))   # the holding pin is let go
        k = t - snap
        c.rotation_euler = (ring(k, R(4.5), .07, .22), ring(k, R(2), .07, .22), .4)
        c.location = (0, -.60, .17 + (.05 * math.sin(math.pi * clamp(k / .11)) if 0 < k < .11 else 0))
        return [(bar, 'rotation_euler'), (rod, 'rotation_quaternion'), (c, 'rotation_euler'), (c, 'location')]
    return [pose, dolly(.05, tm['dur'], (0, -.7, .7))]


FORKS = [(-168, 30), (-12, 30), (158, 42), (24, 42), (122, 56), (64, 56), (92, 66)]


def shot_forks(tm):
    stage(LG, LG); green_light(3)
    c = parent(small_cake() + [plate(1.0, white_china(), -.03)], (0, 0, .06))
    st = steel(); master = fork(st, 3.0); fk = []
    hits = tm['hits']; order = [0, 1, 2, 3, 4, 5, 6]
    for i, (ax, el) in enumerate(FORKS):
        r = .36 + .1 * (i % 2); A, E = R(ax), R(el)
        tip = Vector((r * math.cos(A), r * math.sin(A), .50 + .03 * (i % 3)))
        d = Vector((math.cos(A) * math.cos(E), math.sin(A) * math.cos(E), math.sin(E)))
        o = master if i == 0 else master.copy()
        if i: bpy.context.collection.objects.link(o)
        aim(o, tip, tip + d); q = o.rotation_quaternion @ Quaternion((0, 0, 1), R(20 * (i % 3 - 1)))
        side = d.cross(Vector((0, 0, 1))).normalized()
        fk.append((o, tip, d, q, side, hits[order[i]]))
    cam((0, -9.8, 4.6), (0, 0, 2.25), 56, 4, (0, -.3, .6))

    def pose(t):
        keys = []; push = 0
        for o, tip, d, q, side, h in fk:
            u = clamp((t - (h - .2)) / .2)
            o.location = tip + d * (7.5 * (1 - u ** 1.5))
            o.rotation_mode = 'QUATERNION'; o.rotation_quaternion = Quaternion(side, ring(t - h, R(1.1), .06, .09)) @ q
            push += ring(t - h, 1, .05, .2)
            keys += [(o, 'location'), (o, 'rotation_quaternion')]
        c.scale = (1 + .008 * push, 1 + .008 * push, 1 - .03 * push); keys.append((c, 'scale'))
        return keys
    return [pose, dolly(.035, tm['dur'], (0, 0, .9))]


def shot_empty(tm):
    stage(PA, '#F1E7D1'); paper_light(-4)
    cam((0, -9.6, 2.5), (0, .1, 2.35), 50)
    g = [o for o in bpy.data.objects if o.name.startswith('Cube')]; p0 = [Vector(o.location) for o in g]; d = tm.get('dur', 1.8)

    def pose(t):                              # only the light moves
        for o, p in zip(g, p0): o.location = p + Vector((.28, 0, 0)) * (t / d)
        return [(o, 'location') for o in g]
    return [pose]


def shot_gold(tm):
    stage(PA, '#F1E7D1'); paper_light(4, 3.2)
    g = mat('g', '#F6B915', .36, metal=.25, coat=.45, bump=.18, scale=60); ic = cream()
    os_ = [lathe([(0, 0), (.55, 0), (.6, .04), (.25, .16), (.18, .4), (.35, .52), (1.75, .56), (1.78, .6), (1.75, .64), (0, .64)], white_china(), 160)]; z = .64
    for i, (r, h) in enumerate([(1.45, .78), (1.05, .70), (.66, .62)]):
        os_ += [sponge(r, z, h, g), icing(r, z + h, ic, 5 + i, h * .52, .07)]; z += h + .06
    os_ += cherry(z, dark_cherry(), mat('i', INK, .5), 1.5); big = parent(os_, (0, .2, 0))
    small = parent(small_cake(mat('m', LG, .8, bump=.5, scale=40)), (.93, -2.45, 0), (0, 0, 0), .42)
    cam((0, -9.6, 2.5), (0, .1, 2.35), 50, 4, (0, -1.0, 1.8)); land = tm['land']

    def pose(t):
        u = clamp((t - (land - .22)) / .22); k = t - land
        big.location = (0, .2, 5.2 * (1 - u ** 1.9)); s = ring(k, .03, .08, .3); big.scale = (1 + s * .5, 1 + s * .5, 1 - s)
        small.location = (.93, -2.45, .10 * math.sin(math.pi * clamp((k - .02) / .14)) if k > 0 else 0)
        return [(big, 'location'), (big, 'scale'), (small, 'location')]
    return [pose, dolly(.03, tm['dur'], (0, 0, 1.9))]


def shot_card(tm):
    """A paper card on a gold page, seen from above; the window falls across both."""
    m = mat('page', '#F5B70F', .7, bump=.12, scale=220); bpy.ops.mesh.primitive_plane_add(size=40); o = bpy.context.object; o.data.materials.append(m); o['stage'] = 1
    sr = (R(40), R(14), R(-34)); sun(sr, 2.9, col=(1, .95, .86)); window((-2.5, -3.2, 6), sr, 4.6, 7.6)
    area((4, -5, 7), (0, 0, 0), 620, 6, (1, .98, .93)); area((-5, 5, 6), (0, 0, 0), 110, 4)
    card = box((3.55, 3.3, .045), (0, .95, .06), mat('card', '#F7F0DF', .8, bump=.10, scale=300), .02); card.rotation_euler = (R(.6), 0, R(-1.6))
    t = tyre(.98, mat('ru', '#20202A', .62, bump=.25, scale=120), mat('wh', '#E9E4D6', .3, .55), mat('hb', GO, .3, .8))
    e = parent(t, (1.25, -2.35, .30), (0, 0, .3), .78)
    cam((0, -.01, 13.5), (0, 0, 0), 68, 8, (0, 0, .1))
    return [lambda t: []]


SHOTS = {'1': shot_tyre, '3': shot_trap, '4': shot_forks, '6': shot_empty, '8': shot_gold, '10': shot_card}


# ---------- writing ----------

def rolloff(lin):
    """Linear light to a picture: same colours as the display transform up to 78%, then a soft shoulder (max 97%)."""
    s = np.where(lin <= .0031308, lin * 12.92, 1.055 * np.maximum(lin, 1e-9) ** (1 / 2.4) - .055)
    k, top = .84, .985; p = s.max(-1, keepdims=True)
    q = np.where(p > k, k + (top - k) * (1 - np.exp(-(p - k) / (top - k))), p)
    scaled = s * (q / np.maximum(p, 1e-6))
    w = np.clip((p - k) / .9, 0, 1) * .15     # strong light loses a little colour, as on film
    return np.clip(scaled * (1 - w) + q * np.array([1, .975, .90]) * w, 0, 1)


def pixels(path, ch):
    im = bpy.data.images.load(path, check_existing=False); im.colorspace_settings.name = 'Non-Color'; w, h = im.size
    a = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(a); bpy.data.images.remove(im)
    return a.reshape(h, w, 4)[::-1, :, :ch]


def save(arr, path):
    """8-bit, dithered so smooth walls do not band."""
    h, w = arr.shape[:2]; n = np.random.default_rng(1).random((h, w, 1)) - .5
    a = np.clip(np.round(arr * 255 + n), 0, 255).astype(np.uint8)
    im = bpy.data.images.new('o', w, h, alpha=False); im.colorspace_settings.name = 'sRGB'
    f = np.ones((h, w, 4), np.float32); f[..., :3] = a / 255 if a.shape[2] == 3 else np.repeat(a / 255, 3, 2)
    im.pixels.foreach_set(f[::-1].ravel()); im.filepath_raw = str(path); im.file_format = 'PNG'; im.save(); bpy.data.images.remove(im)


def main():
    ap = argparse.ArgumentParser()
    for a, d in (('--shots', ''), ('--frames', 'all'), ('--part', '0/1'), ('--out', 'out'), ('--timing', 'jobin/spec.json'), ('--scale', '100'), ('--samples', '48')): ap.add_argument(a, default=d)
    a = ap.parse_args(); K, N = map(int, a.part.split('/')); timing = json.load(open(a.timing))['shots']; tmp = tempfile.mkdtemp()
    jobs = []
    for sh in a.shots.split():
        d = timing[sh]['dur']
        fr = range(round(d * FPS)) if a.frames == 'all' else [round(float(x) * FPS) for x in a.frames.split(',')]
        jobs += [(sh, f) for f in fr]
    mine = jobs[K::N]; cur = None
    for sh, f in mine:
        if sh != cur:
            s = L.reset(); random.seed(4); s.cycles.samples = int(a.samples); s.cycles.max_bounces = 5
            s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = 1080, 1920, int(a.scale)
            s.render.fps = FPS; s.render.use_persistent_data = True; s.render.image_settings.file_format = 'OPEN_EXR'
            s.render.image_settings.color_depth = '16'
            poses = SHOTS[sh](timing[sh]); cur = sh
            s.render.use_motion_blur = True; s.render.motion_blur_shutter = .55
            for h in range(-2, 2 * round(timing[sh]['dur'] * FPS) + 3):
                for p in poses:
                    for ob, path in p(h / 2 / FPS): ob.keyframe_insert(path, frame=h / 2)
            for ac in bpy.data.actions:
                for fc in curves(ac):
                    for k in fc.keyframe_points: k.interpolation = 'LINEAR'
        d = Path(a.out) / sh; d.mkdir(parents=True, exist_ok=True); s.frame_set(f); e = f'{tmp}/x.exr'
        s.render.filepath = e; bpy.ops.render.render(write_still=True); save(rolloff(pixels(e, 3)), d / f'f_{f:04d}.png')
        st = [o for o in bpy.data.objects if o.get('stage')]; n = s.cycles.samples
        for o in st: o.hide_render = True
        s.render.film_transparent = True; s.render.image_settings.color_mode = 'RGBA'; s.cycles.samples = 12
        bpy.ops.render.render(write_still=True); save(pixels(e, 4)[..., 3:], d / f'm_{f:04d}.png')
        for o in st: o.hide_render = False
        s.render.film_transparent = False; s.render.image_settings.color_mode = 'RGB'; s.cycles.samples = n
        print('picture', sh, f, flush=True)


def curves(ac):
    if hasattr(ac, 'fcurves'): return list(ac.fcurves)
    return [fc for l in ac.layers for st in l.strips for b in st.channelbags for fc in b.fcurves]


if __name__ == '__main__':
    main()
