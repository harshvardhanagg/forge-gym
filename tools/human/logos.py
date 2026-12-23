"""Draws the muscle logos: the lifter's own muscle map, cut into smooth pieces and lit like inlaid metal.

Run: uv run --no-project --with numpy --with scipy --with pillow python tools/human/logos.py [chest back ...]
Needs cwebp. Writes icons/muscles/<muscle>.webp, or to another folder with --out=folder.
"""
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.special import ndtr

from body import HUMAN, SIDES, UPRIGHT, Body, read_bin, smooth
from muscles import IDS, PARTS
from rig import align, unit

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'icons', 'muscles'))

POINTS, SIZE = 44, 132                # the widest it is shown on the page, and the saved pixels: three per point
FINE = 6                              # drawn this many times larger, then averaged down
GROOVE, CORNER, CRUMB = 0.8, 0.6, 1.4      # in points: the gap between pieces, their rounding, the smallest one worth drawing
LIGHT = unit([-0.45, 0.65, 0.62])
TONES = {'brass': ('#a4844f', '#c4a46c', '#dcc18c'), 'grey': ('#57524a', '#6f695f', '#857e72'), 'bone': ('#47433c', '#59544c', '#69635a')}
BARE, HEAD = 1000, 1001               # piece numbers for hands, feet and knees, and for the head
ABS_ROWS = (1.0945, 1.1575, 1.219)    # heights where the muscle chart divides the abs, which share one number

# Extra fullness in metres, so that shapes stay bold when tiny.
FULL = {'biceps': 0.012, 'triceps': 0.012, 'brachialis': 0.008, 'forearms': 0.008, 'frontDelts': 0.010, 'sideDelts': 0.012, 'rearDelts': 0.010, 'lats': 0.010,
        'chest': 0.009, 'quads': 0.008, 'calves': 0.008, 'abs': 0.003, 'obliques': 0.002, 'neck': 0.008, 'traps': 0.008}


def texture(name):
    return np.asarray(Image.open(os.path.join(os.path.dirname(HUMAN), name)).convert('RGB')).astype(float)


def sample(image, uv):
    side = len(image)
    row, col = ((1 - uv[..., 1]) * side).astype(int), (uv[..., 0] * side).astype(int)
    return image[row.clip(0, side - 1), col.clip(0, side - 1)]


IDENT = (texture('muscle-id.webp')[..., 0] / 6).round().astype(int)
BELLY = texture('muscles.webp')[::2, ::2, 1] / 255


class Figure(Body):
    """The lifter's whole surface, with fuller muscles and a slightly smaller head."""

    def __init__(self, head=0.92, **full):
        super().__init__()
        _, blob = read_bin(HUMAN)
        points, normals, uv, weight, tris, muscled = [], [], [], [], [], []
        for name in ('body', 'under', 'shoes', 'hair', 'eyes'):
            part = self.header['parts'][name]
            n = part['count']
            grab = lambda key, kind, width, rows=n: np.frombuffer(blob, kind, rows * width, part[key]).reshape(rows, width)  # noqa: E731,B023
            tris.append(grab('index', '<u2', 3, part['triangles']).astype(int) + sum(map(len, points)))
            points.append(np.array(part['min']) + grab('position', '<u2', 3) / 65535 * np.array(part['span']))
            normals.append(grab('normal', 'i1', 3) / 127.0)
            uv.append(grab('uv', '<u2', 2) / 65535)
            muscled.append(np.full(n, name in ('body', 'under'), float))
            weight.append(np.zeros((n, len(self.names))))
            np.add.at(weight[-1], (np.arange(n)[:, None], grab('skinIndex', 'u1', 4)), grab('skinWeight', 'u1', 4) / 255)
        self.points, normals, uv, self.weight, self.tris, muscled = map(np.concatenate, (points, normals, uv, weight, tris, muscled))
        self.weight /= self.weight.sum(axis=1, keepdims=True)
        # Points on a texture seam exist twice and have to move together.
        self.twin = np.unique((self.points * 2e4).round().astype(int), axis=0, return_inverse=True)[1].ravel()

        skull = self.share('head', 'jaw', 'eye', 'orb')
        self.maps = {'rest': self.points.copy(), 'uv': uv, 'muscled': muscled, 'skull': skull, 'neck': self.share('neck'),
                     'arm': self.along(('upperarm01', 'lowerarm01', 'wrist'), 'upperarm', 'lowerarm', 'wrist', 'finger'),
                     'leg': self.along(('upperleg01', 'lowerleg01', 'foot'), 'upperleg', 'lowerleg', 'foot', 'toe')}
        full = {**FULL, **full}
        swell = np.array([0] + [full.get(n, full.get(PARTS[n], 0.006)) for n in PARTS])
        swell = sample(ndimage.gaussian_filter(swell[IDENT] * (0.35 + 0.65 * BELLY), 14), uv) * muscled
        self.points += normals * (np.bincount(self.twin, swell) / np.bincount(self.twin))[self.twin, None]
        self.points += (head - 1) * (self.points - self['head']) * skull[:, None]

    def share(self, *bones):
        """How much each point moves with the bones whose names start like this."""
        return self.weight[:, [n.startswith(bones) for n in self.names]].sum(axis=1)

    def along(self, joints, *bones):
        """How far down a limb each point is: 0, 1 and 2 at its three joints, and -1 everywhere else on the body."""
        t = np.full(len(self.points), -1.0)
        for s, sign in SIDES:
            a, b, c = (self[f'{n}.{s}'] for n in joints)
            upper = (self.points - a) @ (b - a) / ((b - a) @ (b - a))
            lower = 1 + (self.points - b) @ (c - b) / ((c - b) @ (c - b))
            mine = (self.points[:, 0] * sign > 0) & (self.share(*bones) > 0.5)
            t[mine] = np.where(upper > 1, np.maximum(lower, 1), upper)[mine]
        return t

    def posed(self):
        pos, rot = self.matrices()
        turn = (self.weight @ rot.reshape(-1, 9)).reshape(-1, 3, 3)
        return np.einsum('vij,vj->vi', turn, self.points) + self.weight @ (pos - np.einsum('bij,bj->bi', rot, self.rest))

    def normals(self, points):
        a, b, c = (points[self.tris[:, k]] for k in range(3))
        face = np.repeat(np.cross(b - a, c - a), 3, axis=0)
        total = np.stack([np.bincount(self.twin[self.tris].ravel(), face[:, k]) for k in range(3)], axis=1)[self.twin]
        return total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-12)


# ---------------------------------------------------------------- poses

def stand(b, arms=22, ahead=0, feet=7, turn=10):
    """Tall and square to the camera. In degrees: `arms` out and `ahead`, `feet` apart, toes that `turn` out."""
    b.trunk((0, 0.935, 0), UPRIGHT)
    for s, _ in SIDES:
        b.leg_by(s, out=feet, turn=turn, knee=3)
        out, front = np.radians(arms), np.radians(ahead)
        b.bend(s, b.way(s, np.sin(out) * np.cos(front), -np.cos(out), np.sin(out) * np.sin(front)), b.way(s, 0.1, 0, 1), 12, turn=30, grip=False)
        b.open(s, 14)
    return b.posed()


def flex(b):
    """The pose everyone makes when asked to show a muscle."""
    stand(b)
    b.bend('L', b.way('L', 1, 0.035, 0.18), b.way('L', -0.15, 1, 0.6), 111, turn=20, wrist=(8, 0), radius=0.006)
    hand, (along, palm) = b.r('wrist.L'), b.hand['L']
    for k, way in enumerate(((0.62, 0.72, 0.10), (0.30, 0.60, -0.75), (-0.05, 0.10, -1)), 1):     # the thumb lies across the fingers
        name = f'finger1-{k}.L'
        tip = b[f'finger1-{k + 1}.L'] if k < 3 else b.tails[b.id[name]]
        b.set(name, hand @ align(tip - b[name], palm, np.array(way) @ np.stack([along, palm, np.cross(palm, along)]), palm))

    # A bent arm bunches up: a peak on the biceps, a fuller triceps below.
    points = b.posed()
    shoulder, elbow, wrist = (b.position(f'{n}.L') for n in ('upperarm01', 'lowerarm01', 'wrist'))
    axis = unit(elbow - shoulder)
    rel = points - shoulder
    t = rel @ axis / b.upper
    side = rel - np.outer(rel @ axis, axis)
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    facing = side @ unit(np.cross(np.cross(axis, wrist - elbow), axis))
    grow = 0.060 * np.exp(-np.abs((t - 0.48) / 0.27) ** 2.6) * facing.clip(0) ** 1.2 + 0.024 * (-facing).clip(0) + 0.010
    grow *= smooth((t + 0.05) / 0.25) * smooth((1.04 - t) / 0.22) * smooth(b.share('upperarm', 'lowerarm') * 3) * (b.maps['arm'] < 1.08) * (b.maps['rest'][:, 0] > 0)
    return points + side * grow[:, None]


# ---------------------------------------------------------------- the nine logos

CHEST, TRAPS, BLADE = ('upperChest', 'lowerChest'), ('upperTraps', 'midTraps', 'lowerTraps'), ('rotatorCuff', 'teresMajor')
WAIST, DELTS = ('obliques', 'serratus'), ('sideDelts', 'frontDelts', 'rearDelts')
UPPER_ARM, FOREARM = ('biceps', 'brachialis', 'tricepsLong', 'tricepsLateral'), ('forearmFlexors', 'brachioradialis', 'forearmExtensors')
BODY = (CHEST, TRAPS, BLADE, WAIST, DELTS, UPPER_ARM)

# view: degrees around and from above. hot: what turns brass. keep: how much of each limb (0, 1 and 2 at its joints) and which heights to show.
# join: muscles drawn as one piece. whole: ones that are not split down the middle. loose: small ones their neighbours swallow. drop: left out.
# groove: a finer gap where there are many pieces. figure: fullness that replaces FULL, and the size of the head.
LOGOS = {
    'chest': dict(pose=stand, hot=('chest',), keep=dict(arm=0.74, low=1.085, high=1.57)),
    'back': dict(pose=stand, view=(180, 90), hot=('lats', 'traps', 'teresMajor', 'rotatorCuff'), keep=dict(arm=0.74, low=1.085, high=1.57)),
    'shoulders': dict(pose=lambda b: stand(b, 22, 12), view=(0, 70), hot=(*DELTS, 'traps'), keep=dict(arm=0.66, low=1.29),
                      figure=dict(head=0.84, sideDelts=0.050, frontDelts=0.036, rearDelts=0.026, neck=0.012, traps=0.014)),
    'arms': dict(pose=flex, view=(0, 88), hot=('biceps', 'brachialis', 'triceps'), keep=dict(arm=9, low=1.37, inner=0.12),
                 join=(CHEST, DELTS, UPPER_ARM[:2], UPPER_ARM[2:], FOREARM[:2]), drop=('lats', 'traps', 'serratus', 'teresMajor'),
                 figure=dict(biceps=0.022, triceps=0.022, forearms=0.022, sideDelts=0.040, frontDelts=0.040)),
    'legs': dict(pose=lambda b: stand(b, 40, feet=11, turn=4), hot=('quads', 'adductors', 'hamstrings', 'calves', 'shins'), keep=dict(leg=1.78, high=1.10),
                 join=(WAIST, ('rectusFemoris', 'vastusLateralis', 'tfl', 'sideGlutes'), ('shins', 'peroneals'), ('gastrocnemius', 'soleus')),
                 loose=('hipFlexors',), groove=0.7,
                 figure=dict(quads=0.045, adductors=0.016, hamstrings=0.030, calves=0.045, shins=0.026)),
    'glutes': dict(pose=stand, view=(180, 102), hot=('glutes',), keep=dict(leg=0.75, high=1.17),
                   join=(*BODY, ('glutes', 'sideGlutes', 'tfl'), ('bicepsFemoris', 'semitendinosus', 'adductors', 'vastusLateralis')),
                   figure=dict(glutes=0.030, sideGlutes=0.012, hamstrings=0.014)),
    'core': dict(pose=stand, hot=('abs', 'obliques', 'serratus'), keep=dict(leg=0, low=0.93, high=1.345), join=(*BODY, ('hipFlexors', 'tfl')), drop=('lats',)),
    'cardio': dict(),       # the heart below
    'fullBody': dict(pose=lambda b: stand(b, 40, feet=12), hot=PARTS, keep=dict(arm=9, leg=9),
                     join=(CHEST, TRAPS, DELTS, UPPER_ARM, FOREARM, (*WAIST, 'lats'), ('rectusFemoris', 'vastusLateralis', 'tfl', 'sideGlutes'),
                           ('adductors', 'vastusMedialis'), ('shins', 'peroneals', 'gastrocnemius', 'soleus')),
                     whole=('abs',), loose=('hipFlexors',), groove=0.55,
                     figure=dict(head=0.90, chest=0.028, lats=0.032, sideDelts=0.045, frontDelts=0.036, rearDelts=0.036, biceps=0.045, triceps=0.040,
                                 brachialis=0.032, forearms=0.036, quads=0.045, adductors=0.016, hamstrings=0.036, calves=0.045, shins=0.028)),
}
PULSE = ((-22, 1), (-7.2, 1), (-3.2, 9.6), (1.6, -8), (5.2, 1), (22, 1))      # points from the middle


# ---------------------------------------------------------------- drawing

def camera(azimuth, polar):
    a, p = np.radians(azimuth), np.radians(polar)
    back = np.array([np.sin(p) * np.sin(a), np.cos(p), np.sin(p) * np.cos(a)])
    right = np.array([np.cos(a), 0, -np.sin(a)])
    return np.stack([right, np.cross(back, right), back])


def look(points, tris, middle, span, size):
    """Finds the nearest surface at every pixel. Returns what is covered and a function that reads any value given per point."""
    xy = (np.array([0.5, 0.5]) + (points[:, :2] - middle) / span * [1, -1]) * size - 0.5
    a, b, c = (xy[tris[:, k]] for k in range(3))
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    low = np.floor(np.minimum(np.minimum(a, b), c)).astype(int).clip(0)
    high = np.ceil(np.maximum(np.maximum(a, b), c)).astype(int).clip(max=size - 1)
    depth, which, share = np.full((size, size), -np.inf), np.zeros((size, size), int), np.zeros((size, size, 3))
    for i in np.where((area < -1e-9) & (low <= high).all(axis=1))[0]:
        (x0, y0), (x1, y1) = low[i], high[i] + 1
        x, y = np.arange(x0, x1), np.arange(y0, y1)[:, None]
        v = ((x - a[i, 0]) * (c[i, 1] - a[i, 1]) - (c[i, 0] - a[i, 0]) * (y - a[i, 1])) / area[i]
        w = ((b[i, 0] - a[i, 0]) * (y - a[i, 1]) - (x - a[i, 0]) * (b[i, 1] - a[i, 1])) / area[i]
        mix = np.stack([1 - v - w, v, w], axis=-1)
        near = mix @ points[tris[i], 2]
        hit = (mix >= -1e-6).all(axis=-1) & (near > depth[y0:y1, x0:x1])
        depth[y0:y1, x0:x1][hit], which[y0:y1, x0:x1][hit], share[y0:y1, x0:x1][hit] = near[hit], i, mix[hit]
    cover = np.isfinite(depth)
    corners, shares = tris[which[cover]], share[cover]

    def read(values):
        out = np.zeros((size, size, *values.shape[1:]))
        out[cover] = np.einsum('pk,pk...->p...', shares, values[corners])
        return out
    return cover, read


def cut(figure, cover, read, logo):
    """Numbers the piece each pixel belongs to: a muscle, or a few drawn as one, on one side of the body. -1 is empty."""
    numbers = lambda names: [i for i, n in enumerate(IDS) if n in names or PARTS.get(n) in names]  # noqa: E731
    at = {k: read(v) for k, v in figure.maps.items()}
    (x, height), arm, leg = np.moveaxis(at['rest'], -1, 0)[:2], at['arm'], at['leg']
    found = np.where(at['muscled'] > 0.5, sample(IDENT, at['uv']), 0)
    one = np.arange(len(IDS))
    for names in logo.get('join', BODY):
        one[numbers(names)] = IDS.index(names[0])
    muscle = one[found]
    piece = muscle * 10 + (x > 0) + 2 * np.where(muscle == IDS.index('abs'), np.digitize(height, ABS_ROWS), 0)
    throat = (found == 0) & (at['neck'] > 0.35)
    for n in numbers(('neck', *logo.get('whole', ()))):
        piece[(muscle == n) | (throat & (IDS[n] == 'neck'))] = n * 10
    piece[(found == 0) & ~throat] = BARE
    piece[at['skull'] > 0.5] = HEAD

    # Bare strips between muscles join their neighbours. Hands, feet and knees stay.
    loose = (piece == BARE) & (arm < 1.85) & (leg < 1.9) & (abs(leg - 1.02) > 0.05) | np.isin(found, numbers(logo.get('loose', ())))
    near = ndimage.distance_transform_edt(loose | ~cover, return_distances=False, return_indices=True)
    piece = np.where(loose, piece[tuple(near)], piece)

    keep = {'arm': -0.5, 'leg': -0.5, 'low': 0, 'high': 3, 'inner': -9, **logo['keep']}
    away = (arm > keep['arm']) | (leg > keep['leg']) | (x < keep['inner']) | ((arm < -0.5) & ((height < keep['low']) | (height > keep['high'])))
    piece[~cover | away | np.isin(found, numbers(logo.get('drop', ())))] = -1
    return piece, one[numbers(logo['hot'])]


def heart(size):
    """A heart that a pulse line splits in two, and a domed surface to light it by."""
    place = lambda x, y: [tuple(p) for p in (np.stack([x, -np.asarray(y)], axis=1) / POINTS + 0.5) * size]  # noqa: E731
    t = np.linspace(0, 2 * np.pi, 400)
    picture = Image.new('L', (size, size))
    pen = ImageDraw.Draw(picture)
    pen.polygon(place(19.2 * np.sin(t) ** 3, 1.2 * (13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t) + 2.5)), fill=255)
    pen.line(place(*np.array(PULSE).T), fill=0, width=round(1.1 * size / POINTS), joint='curve')
    y, x = np.mgrid[1:-1:size * 1j, -1:1:size * 1j]
    normal = np.stack([x * 0.55, y * 0.55, np.sqrt((1 - (x ** 2 + y ** 2) / 2).clip(0.2))], axis=-1)
    return np.where(np.asarray(picture) > 127, 0, -1), normal


def inlay(piece, groove):
    """Draws every piece back from its neighbours by the same amount and rounds its corners, which leaves clean grooves."""
    point = len(piece) / POINTS
    soft = CORNER * groove / GROOVE * point
    level, pad = ndtr(GROOVE / 2 / CORNER), int(soft * 4) + 2
    out = np.full(piece.shape, -1)
    for k in np.unique(piece[piece >= 0]):
        box = tuple(slice(max(s.start - pad, 0), s.stop + pad) for s in ndimage.find_objects((piece == k).astype(int))[0])
        found, _ = ndimage.label(ndimage.gaussian_filter((piece[box] == k).astype(float), soft) > level)
        big = np.bincount(found.ravel()) >= (CRUMB * point) ** 2
        big[0] = False
        out[box][big[found]] = k
    return out


def shine(normal, cover, piece):
    """How light each pixel is, from 0 to 1: the broad shape of the body, plus a soft raised edge on every piece."""
    point = len(piece) / POINTS
    even = lambda v: ndimage.gaussian_filter(v, 2 * point)  # noqa: E731
    n = np.stack([even(normal[..., k] * cover) for k in range(3)], axis=-1) / np.maximum(even(cover.astype(float)), 1e-3)[..., None]
    rise = (ndimage.distance_transform_edt(piece >= 0) / (3 * point)).clip(0, 1)
    down, across = np.gradient(ndimage.gaussian_filter(3 * point * np.sqrt(1 - (1 - rise) ** 2), point / 4))
    n += 0.55 * np.stack([-across, down, np.zeros_like(down)], axis=-1)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
    return ((n @ LIGHT - 0.30) / 0.65).clip(0, 1)


def paint(piece, hot, light):
    brass = np.isin(piece // 10, hot) & (piece < BARE)
    rgb = np.zeros((*piece.shape, 3))
    for name, area in (('brass', brass), ('bone', piece >= BARE), ('grey', (piece >= 0) & (piece < BARE) & ~brass)):
        tones = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in TONES[name]])
        rgb[area] = np.stack([np.interp(light[area], (0, 0.5, 1), tones[:, k]) for k in range(3)], axis=-1)
    small = lambda v: v.reshape(SIZE, FINE, SIZE, FINE, -1).mean(axis=(1, 3))  # noqa: E731
    solid = small((piece >= 0).astype(float))
    return np.concatenate([small(rgb) / np.maximum(solid, 1e-6), solid * 255], axis=-1).round().astype(np.uint8)


def draw(name):
    logo, size = LOGOS[name], SIZE * FINE
    if 'pose' in logo:
        figure = Figure(**logo.get('figure', {}))
        points = logo['pose'](figure) @ camera(*logo.get('view', (0, 90))).T
        middle, span = points[:, :2].mean(axis=0), 2.6
        for pixels in (200, 200, size):        # two rough looks find the edges, so the real one can fill the square
            cover, read = look(points, figure.tris, middle, span, pixels)
            piece, hot = cut(figure, cover, read, logo)
            if pixels < size:
                y, x = np.where(piece >= 0)
                edges = np.array([[x.min(), x.max() + 1], [y.min(), y.max() + 1]]) / pixels - 0.5
                middle, span = middle + edges.mean(axis=1) * [span, -span], span * np.ptp(edges, axis=1).max() / 0.98
        normal = read(figure.normals(points))
    else:
        piece, normal = heart(size)
        cover, hot = np.ones_like(piece, bool), (0,)
    piece = inlay(piece, logo.get('groove', GROOVE))
    return paint(piece, hot, shine(normal, cover, piece))


def save(pixels, path):
    Image.fromarray(pixels).save(path + '.png')
    subprocess.run(['cwebp', '-quiet', '-m', '6', '-q', '90', '-sharp_yuv', '-alpha_q', '100', path + '.png', '-o', path], check=True)
    os.remove(path + '.png')
    print(f'{os.path.basename(path):16s} {os.path.getsize(path) / 1024:.1f} KB')


if __name__ == '__main__':
    folder = next((a[6:] for a in sys.argv if a.startswith('--out=')), OUT)
    os.makedirs(folder, exist_ok=True)
    for key in [a for a in sys.argv[1:] if not a.startswith('--')] or LOGOS:
        save(draw(key), os.path.join(folder, f'{key}.webp'))
