"""Turns an exercise into a motion file: records every take, checks it, and writes form/data/moves/<id>.bin."""
import gzip
import json
import os
import re

import numpy as np

from animate import continuous, speed_curve
from body import SIDES, smooth
from gear import Gear, depth
from rig import to_quat

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'form', 'data', 'moves'))


class Rep:
    """The clock of one repetition. `order` is lift-first or lower-first; u runs 0 (start) to 1 (far end)."""

    def __init__(self, order='lift-first', ready=0.8, first=None, hold=0.3, second=None, dip=0.25):
        lift_first = order == 'lift-first'
        first = first or (1.2 if lift_first else 2.4)
        second = second or (2.4 if lift_first else 1.2)
        names = ('ready', 'lift', 'top', 'lower') if lift_first else ('ready', 'lower', 'bottom', 'lift')
        edges = np.cumsum([0, ready, first, hold, second])
        self.phases = [(n, round(float(a), 3), round(float(b), 3)) for n, a, b in zip(names, edges, edges[1:])]
        self.duration = self.phases[-1][2]
        lift, lower = speed_curve(0.20, 0.30, dip=dip), speed_curve(0.24, 0.30)
        self.curves = (lift, lower) if lift_first else (lower, lift)
        self.lift_first = lift_first

    def u(self, t):
        (_, a, b), (_, _, c), (_, _, d) = self.phases[1:]
        if t <= a:
            return 0.0
        if t < b:
            return float(self.curves[0]((t - a) / (b - a)))
        if t <= c:
            return 1.0
        return float(1 - self.curves[1]((t - c) / (d - c))) if t < d else 0.0

    def phase(self, t):
        return next((n for n, a, b in self.phases if a <= t < b), self.phases[-1][0])

    def effort(self, t):
        """How hard the muscles work right now: most while lifting, less on the way down."""
        u, name = self.u(t), self.phase(t)
        bell = float(np.sin(np.pi * np.clip(u, 0, 1)) ** 0.7)
        far = 0.75 if not self.lift_first else 0.95
        return {'lift': 0.70 + 0.30 * bell, 'lower': 0.42 + 0.22 * bell, 'top': far, 'bottom': far}.get(name, 0.30)

    def breath(self, t):
        """In on the way down, out on the way up."""
        name = self.phase(t)
        a, b = next((a, b) for n, a, b in self.phases if n == name)
        k = float(smooth((t - a) / (b - a)))
        if self.lift_first:
            return {'ready': 0.75 + 0.25 * k, 'lift': 1 - 0.8 * k, 'top': 0.2, 'lower': 0.2 + 0.55 * k}[name]
        return {'ready': 0.25 + 0.35 * k, 'lower': 0.6 + 0.4 * k, 'bottom': 1.0, 'lift': 1 - 0.75 * k}[name]


class Hold:
    """A still exercise: gentle breathing only."""

    def __init__(self, seconds=6.0, ready=1.6):
        self.phases = [('ready', 0.0, ready), ('hold', ready, seconds)]
        self.duration = seconds

    def u(self, t):
        return 0.0

    def phase(self, t):
        return 'ready' if t < self.phases[0][2] else 'hold'

    def effort(self, t):
        return 0.85 + 0.15 * float(np.sin(2 * np.pi * t / self.duration * 2))

    def breath(self, t):
        return 0.5 - 0.5 * float(np.cos(2 * np.pi * t / self.duration * 2))


class Cycle:
    """Repeating movement. `period` is one full cycle; the captions share the whole loop evenly unless given spans."""

    def __init__(self, names, period, cycles=1, spans=None, breaths=None):
        self.duration = round(period * cycles, 4)
        self.period = period
        edges = np.cumsum([0, *(spans or [self.duration / len(names)] * len(names))])
        self.phases = [(n, round(float(a), 3), round(float(b), 3)) for n, a, b in zip(names, edges, edges[1:])]
        self.breaths = breaths or max(1, round(self.duration / 2.2))

    def u(self, t):
        return (t / self.period) % 1.0

    def phase(self, t):
        return next((n for n, a, b in self.phases if a <= t < b), self.phases[-1][0])

    def effort(self, t):
        return 0.85

    def breath(self, t):
        return 0.5 - 0.5 * float(np.cos(2 * np.pi * self.breaths * t / self.duration))


class Exercise:
    """Subclass this. Override the class values, `setup` (build the gear) and `pose` (place the body and moving gear)."""

    id = ''
    clock = Rep()
    fps = 20
    defaults = {}
    mistakes = {}        # id: function(u, t, exercise) -> values that replace defaults
    show = {}            # id: {'view': 'side', 'mark': ['spine01']} - where to look at each mistake (ids come from the research); 'at': seconds picks the moment
    numbers = []         # ('{elbow:max}°', 'elbow bend'): facts filled in from this motion, so text and picture agree
    guides = []
    views = {}           # overrides per view name: {'quarter': {'azimuth': 40, 'polar': 78}}
    order = ('front', 'quarter', 'side', 'back')
    first_view = 'quarter'
    labels = {}          # names for the view buttons when the usual ones do not fit, such as {'front': 'Top'}
    planted = ('foot.L', 'foot.R')      # joints that must not slide
    soft = 0.03                         # how far skin may sink into padding
    hard = 0.012                        # and into steel
    skip = ()                           # gear groups the contact check ignores
    limits = {}

    def setup(self, b):
        self.gear = Gear()

    def pose(self, b, u, t, k):
        raise NotImplementedError

    def measure(self, b, u, t):
        return {}

    # Helpers most exercises need

    def start(self, b):
        """Pose the good start position while setting up, to measure the body or the cable."""
        return self.pose(b, 0.0, 0.0, Values(self.defaults))

    def pulled(self, tower, at, name='stack'):
        """The weight stack rises by however far this end of the cable has been pulled from its start."""
        out = float(np.linalg.norm(np.asarray(at) - tower['out']))
        self.rest = getattr(self, 'rest', {})
        self.rest.setdefault(name, out - 0.035)
        return {name: (np.array([0, max(out - self.rest[name], 0.0), 0]), np.eye(3))}


class Values(dict):
    __getattr__ = dict.__getitem__


def record(ex, b, take='good'):
    frames = int(round(ex.clock.duration * ex.fps))
    out = {'quats': [], 'root': [], 'tracks': {}, 'metrics': {}}
    for i in range(frames + 1):
        t = min(i / ex.fps, ex.clock.duration) if i < frames else 0.0     # the last frame is the first one again
        u = ex.clock.u(t)
        k = Values(ex.defaults)
        if take != 'good':
            k.update(ex.mistakes[take](u, t, ex))
        places = ex.pose(b, u, t, k) or {}
        numbers = {'u': u, 'effort': ex.clock.effort(t), 'breath': ex.clock.breath(t), **ex.measure(b, u, t)}
        quats, root = b.locals()
        out['quats'].append(quats)
        out['root'].append(root)
        for name, (at, R) in places.items():
            out['tracks'].setdefault(name, []).append((np.asarray(at, float), R))
        for name, value in numbers.items():
            out['metrics'].setdefault(name, []).append(float(value))
        if take == 'good':
            ex.seen.append((t, places))
    return out


def framing(ex, b, good):
    """Outer points of the lifter and the gear he moves, so the camera can always fit them in."""
    rng = np.random.RandomState(3)
    ways = rng.normal(size=(40, 3))
    ways /= np.linalg.norm(ways, axis=1, keepdims=True)
    points = []
    step = max(1, len(good['quats']) // 8)
    for i in range(0, len(good['quats']), step):
        t, places = ex.seen[i]
        ex.pose(b, ex.clock.u(t), t, Values(ex.defaults))
        b.settle()
        skin = b.skinned()
        points.append(skin[(skin @ ways.T).argmax(axis=0)])
        for solid in ex.gear.solids(places):
            if solid[4] in ('world', 'stack'):
                continue
            if solid[0] == 'box':
                corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * solid[3]
                points.append(solid[1] + corners @ solid[2].T)
            else:
                points.append(np.array([solid[1], solid[2]]))
    points = np.concatenate(points + [np.array(getattr(ex, 'include', [])).reshape(-1, 3)])
    keep = np.unique(np.concatenate([(points @ ways.T).argmax(axis=0), (points @ -ways.T).argmax(axis=0), points.argmax(axis=0), points.argmin(axis=0)]))
    return points[keep]


def check(ex, b, good):
    """Physical checks on the correct take. Returns a list of problems."""
    problems, notes = [], []
    limits = {'turn': 22.0, 'slip': 2.0, 'wrist': 48.0, 'floor': 0.022, **ex.limits}
    quats = continuous(good['quats'])
    step = 2 * np.degrees(np.arccos(np.clip(np.abs((quats[1:] * quats[:-1]).sum(axis=2)), 0, 1)))
    body = [i for i, n in enumerate(b.names) if not n.startswith(('finger', 'eye', 'orb'))]
    worst = np.unravel_index(step[:, body].argmax(), step[:, body].shape)
    fastest = step[:, body].max()
    if fastest > limits['turn']:
        problems.append(f'{b.names[body[worst[1]]]} turns {fastest:.0f} deg in one frame at {worst[0] / ex.fps:.2f} s')
    joints, sunk, floor, angles, missed = [], {}, 0.0, [], {}
    every = max(1, len(ex.seen) // 10)
    for i, (t, places) in enumerate(ex.seen):
        ex.pose(b, ex.clock.u(t), t, Values(ex.defaults))
        pos, _ = b.matrices()
        joints.append(pos.copy())
        angles.append([b.elbow_angle('L'), b.elbow_angle('R'), b.knee_angle('L'), b.knee_angle('R'), b.hip_angle('L'), b.hip_angle('R'),
                       *([b.forearm_turn('L'), b.forearm_turn('R')] if len(b.hinges) == 2 and min(b.elbow_angle('L'), b.elbow_angle('R')) > 12 else [0, 0]),
                       b.wrist_bend('L'), b.wrist_bend('R')])
        for limb, gap in getattr(b, 'missed', {}).items():
            missed[limb] = max(missed.get(limb, 0), gap)
        if i % every:
            continue
        skin = b.skinned()
        floor = min(floor, skin[:, 1].min())
        hands = np.isin(b.owner, [j for j, n in enumerate(b.names) if n.startswith(('finger', 'wrist'))])
        for solid in ex.gear.solids(places):
            if solid[4] in ex.skip or solid[5] in ('cable', 'rope', 'belt', 'mat'):
                continue
            d = depth(skin, solid)
            if solid[0] == 'rod' and solid[3] < 0.024:
                d[hands] = 0            # hands wrap round handles
            j = int(d.argmax())
            allowed = ex.soft if solid[5] == 'pad' else ex.hard
            if d[j] > allowed and d[j] > sunk.get((solid[4], solid[5]), (0,))[0]:
                sunk[(solid[4], solid[5])] = (float(d[j]), b.names[b.owner[j]], t)
    joints, angles = np.array(joints), np.array(angles)
    for name in ex.planted:
        slip = np.ptp(joints[:, b.id[name]], axis=0).max() * 1000
        if slip > limits['slip']:
            problems.append(f'{name} slides {slip:.1f} mm')
    for limb, gap in missed.items():
        if gap > 0.004:
            problems.append(f'{limb} falls {gap * 100:.1f} cm short of where it should be')
    for (group, material), (d, bone, t) in sunk.items():
        problems.append(f'{bone} is {d * 100:.1f} cm inside {group} {material} at {t:.2f} s')
    if floor < -limits['floor']:
        problems.append(f'something is {-floor * 100:.1f} cm under the floor')
    for name, col, lo, hi in (('elbow', (0, 1), -1, 155), ('knee', (2, 3), -1, 158), ('hip', (4, 5), -1, 142), ('forearm turn', (6, 7), -110, 110), ('wrist bend', (8, 9), -1, limits['wrist'])):
        low, high = angles[:, col].min(), angles[:, col].max()
        if low < lo or high > hi:
            problems.append(f'{name} runs {low:.0f} to {high:.0f} deg')
    notes.append('elbow {:.0f}-{:.0f}, knee {:.0f}-{:.0f}, hip {:.0f}-{:.0f}, fastest {} {:.0f} deg/frame'.format(
        angles[:, 0].min(), angles[:, 0].max(), angles[:, 2].min(), angles[:, 2].max(), angles[:, 4].min(), angles[:, 4].max(), b.names[body[worst[1]]], fastest))
    return problems, notes


def worst_moment(takes, name, fps):
    """When a mistake looks most different from good form."""
    good, bad = takes['good'], takes[name]
    gap = [np.abs(np.abs(a) - np.abs(b)).sum() + 2 * np.abs(p - q).sum() for a, b, p, q in zip(good['quats'], bad['quats'], np.array(good['root']), np.array(bad['root']))]
    return round(int(np.argmax(gap)) / fps, 2)


def fill(text, metrics):
    """'{elbow:max}' becomes the largest elbow value of the rep; min, start and far also work."""
    def value(match):
        key, how = match.group(1), match.group(2) or 'max'
        v = metrics[key]
        n = {'max': max(v), 'min': min(v), 'start': v[0], 'far': v[int(np.argmax(metrics['u']))]}[how]
        return f'{n:.0f}'
    return re.sub(r'\{(\w+)(?::(\w+))?\}', value, text)


def export(ex, takes, fit, folder=OUT):
    stacks = {k: continuous(v['quats']) for k, v in takes.items()}
    first = stacks['good']
    spread = np.max([np.abs(q - first[:1]).max(axis=(0, 2)) for q in stacks.values()], axis=0)
    moving = np.where(spread > 3e-4)[0]
    tracks = list(takes['good']['tracks'])
    header = {
        'v': 3, 'id': ex.id, 'fps': ex.fps, 'duration': ex.clock.duration, 'phases': ex.clock.phases, 'moving': moving.tolist(),
        'still': first[0].round(5).tolist(), 'gear': ex.gear.header(), 'tracks': tracks, 'guides': ex.guides, 'views': ex.views,
        'order': list(ex.order), 'labels': ex.labels, 'first': ex.first_view, 'fit': np.round(fit, 3).tolist(), 'takes': {},
        'mistakes': {k: {'view': 'side', 'mark': [], 'at': worst_moment(takes, k, ex.fps), **ex.show.get(k, {})} for k in takes if k != 'good'},
        'numbers': [[fill(text, takes['good']['metrics']), what] for text, what in ex.numbers],
    }

    payload = bytearray()
    for key, take in takes.items():
        columns = [np.round(stacks[key][:, moving] * 32767).reshape(len(take['quats']), -1), np.round(np.array(take['root']) * 1e4)]
        for name in tracks:
            turn = continuous([[to_quat(R)] for _, R in take['tracks'][name]])[:, 0]
            columns += [np.round(np.array([p for p, _ in take['tracks'][name]]) * 1e4), np.round(turn * 32767)]
        peaks = []
        for name, values in take['metrics'].items():
            peak = float(f'{max(float(np.abs(values).max()), 1e-4) * 1.0001:.6g}')      # a touch over, so rounding never overflows
            peaks.append([name, peak])
            columns.append(np.round(np.array(values)[:, None] / peak * 32767))
        table = np.concatenate(columns, axis=1).astype(np.int64)
        assert np.abs(table).max() < 32768, f'{ex.id}: something moves more than 3 m from the centre'
        steps = (np.diff(table, axis=0, prepend=0 * table[:1]).T & 0xffff).astype('<u2').reshape(-1).view(np.uint8).reshape(-1, 2)
        payload += steps[:, 0].tobytes() + steps[:, 1].tobytes()
        header['takes'][key] = {'frames': len(take['quats']), 'metrics': peaks}
    text = json.dumps(header, separators=(',', ':')).encode()
    text += b' ' * (-(len(text) + 8) % 4)
    os.makedirs(folder, exist_ok=True)
    target = os.path.join(folder, f'{ex.id}.bin')
    with open(target + '.part', 'wb') as handle:
        handle.write(gzip.compress(b'FRG1' + len(text).to_bytes(4, 'little') + text + bytes(payload), 9, mtime=0))
    os.replace(target + '.part', target)
    return os.path.getsize(target), len(moving)


def make(ex, b, folder=OUT, strict=False):
    b.grips, b.marks = {}, {}
    ex.seen = []
    ex.setup(b)
    takes = {'good': record(ex, b)}
    problems, notes = check(ex, b, takes['good'])
    fit = framing(ex, b, takes['good'])
    for name in ex.mistakes:
        takes[name] = record(ex, b, name)
    size, moving = export(ex, takes, fit, folder)
    numbers = {k: (round(min(v), 1), round(max(v), 1)) for k, v in takes['good']['metrics'].items() if k not in ('u', 'effort', 'breath')}
    print(f"{'OK  ' if not problems else 'LOOK'} {ex.id}: {size / 1024:.0f} KB, {moving} bones, takes {list(takes)}\n     {'; '.join(notes)}\n     {numbers}")
    for p in problems:
        print('     ! ' + p)
    return not problems
