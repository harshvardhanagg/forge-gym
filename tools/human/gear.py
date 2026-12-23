"""Equipment described as simple solid parts. The viewer draws them and the checks measure against them.

A Gear holds named groups. "world" never moves; every other group follows a track the exercise supplies
(position and rotation per frame). Materials: pad, frame, steel, chrome, rubber, iron, brass, wood, belt, plastic, mat, rope.
"""
import numpy as np

from rig import unit


def turn_to(direction, up=(0, 1, 0)):
    """A rotation whose z axis points along `direction`, keeping its y axis as close to `up` as possible."""
    z = unit(direction)
    up = np.asarray(up, float)
    if abs(z @ unit(up)) > 0.999:
        up = np.array([0, 0, 1.0]) if abs(z[1]) > 0.9 else np.array([0, 1.0, 0])
    x = unit(np.cross(up, z))
    return np.stack([x, np.cross(z, x), z], axis=1)


def pointing(origin, target, side=(1, 0, 0)):
    """A rotation whose y axis aims from origin to target, keeping its x axis near `side`. Hangs handles from cables."""
    y = unit(vec(target) - vec(origin))
    x = vec(side) - y * (vec(side) @ y)
    x = unit(x)
    return np.stack([x, y, np.cross(x, y)], axis=1)


def vec(v):
    return np.asarray(v, float)


class Group:
    def __init__(self, name):
        self.name, self.parts = name, []

    def add(self, kind, material, **data):
        self.parts.append({'k': kind, 'm': material, **data})
        return self

    def box(self, size, at, rot=None, m='pad', r=0.02, ghost=True):
        """A box with rounded edges: size is (x, y, z) before rotation."""
        return self.add('box', m, s=vec(size), p=vec(at), R=np.eye(3) if rot is None else rot, r=min(r, min(size) / 2.02), g=ghost)

    def beam(self, a, b, w=0.06, h=None, m='frame', r=0.008, up=(0, 1, 0), ghost=True):
        """Square tubing from a to b."""
        a, b = vec(a), vec(b)
        return self.box((w, h or w, np.linalg.norm(b - a)), (a + b) / 2, turn_to(b - a, up), m, r, ghost)

    def rod(self, a, b, r, m='steel', round_=False, sides=24, ghost=True):
        """A round bar from a to b. `round_` gives it domed ends, like a foam roller."""
        return self.add('rod', m, a=vec(a), b=vec(b), r=r, cap=bool(round_), n=sides, g=ghost)

    def tube(self, points, r, m='frame', bend=0.05, ghost=True):
        """A bent round tube through these points."""
        return self.add('tube', m, pts=np.array(points, float), r=r, bend=bend, g=ghost)

    def plate(self, at, axis, r=0.225, t=0.045, m='rubber', face=None, text=None, ghost=True):
        """A weight plate. `face` is the side the lettering is on (along the axis)."""
        return self.add('plate', m, p=vec(at), a=unit(axis), r=r, t=t, f=0 if face is None else face, x=text, g=ghost)

    def lathe(self, profile, at, axis=(0, 1, 0), m='iron', ghost=True):
        """A turned shape: profile is (radius, height) pairs along the axis."""
        return self.add('lathe', m, pts=np.array(profile, float), p=vec(at), a=unit(axis), g=ghost)

    def prism(self, at, axis, r, length, sides=6, m='rubber', bevel=0.006, roll=0.0, ghost=False):
        """A bevelled block with flat sides, such as a hex dumbbell head."""
        return self.add('prism', m, p=vec(at), a=unit(axis), r=r, l=length, n=sides, e=bevel, o=roll, g=ghost)


class Gear:
    def __init__(self):
        self.groups = {'world': Group('world')}
        self.cables, self.belts, self.ropes = [], [], []

    @property
    def world(self):
        return self.groups['world']

    def group(self, name):
        return self.groups.setdefault(name, Group(name))

    def cable(self, *stops, r=0.0028, m='cable'):
        """A taut line through stops: world points, or (group, local point) pairs that move with the group."""
        self.cables.append({'r': r, 'm': m, 'stops': [(s[0], vec(s[1])) if isinstance(s[0], str) else ('world', vec(s)) for s in stops]})

    def cable_length(self, places, index=0):
        points = [self.locate(s, places) for s in self.cables[index]['stops']]
        return sum(np.linalg.norm(b - a) for a, b in zip(points, points[1:]))

    @staticmethod
    def locate(stop, places):
        name, p = stop
        if name == 'world':
            return p
        at, R = places[name]
        return at + R @ p

    # Solid shapes, for contact checks

    def solids(self, places, materials=None):
        """Every part as ('box', centre, rotation, half sizes, name, material) or ('rod', a, b, radius, name, material)."""
        out = []
        for name, group in self.groups.items():
            at, R = places.get(name, (np.zeros(3), np.eye(3))) if name != 'world' else (np.zeros(3), np.eye(3))
            for q in group.parts:
                if materials and q['m'] not in materials:
                    continue
                go = lambda p: at + R @ p  # noqa: E731,B023
                if q['k'] == 'box':
                    out.append(('box', go(q['p']), R @ q['R'], q['s'] / 2, name, q['m']))
                elif q['k'] == 'rod':
                    out.append(('rod', go(q['a']), go(q['b']), q['r'], name, q['m']))
                elif q['k'] == 'tube':
                    out += [('rod', go(a), go(b), q['r'], name, q['m']) for a, b in zip(q['pts'], q['pts'][1:])]
                elif q['k'] in ('plate', 'prism'):
                    half = R @ q['a'] * (q['t'] if q['k'] == 'plate' else q['l']) / 2
                    out.append(('disc', go(q['p']) - half, go(q['p']) + half, q['r'], name, q['m']))
                elif q['k'] == 'lathe':
                    low, high = q['pts'][:, 1].min(), q['pts'][:, 1].max()
                    out.append(('disc', go(q['p'] + q['a'] * low), go(q['p'] + q['a'] * high), q['pts'][:, 0].max(), name, q['m']))
        return out

    def header(self):
        def tidy(v):
            if isinstance(v, np.ndarray):
                return np.round(v, 5).tolist()
            return round(v, 5) if isinstance(v, float) else v
        def part(q):
            data = {k: tidy(v) for k, v in q.items() if k not in ('R', 'g')}
            if 'R' in q and np.abs(q['R'] - np.eye(3)).max() > 1e-6:
                data['R'] = tidy(q['R'].T.reshape(-1))      # column by column
            if q.get('g') is False:
                data['g'] = 0
            return data
        return {
            'groups': {name: [part(q) for q in g.parts] for name, g in self.groups.items() if g.parts},
            'cables': [{'r': c['r'], 'm': c['m'], 'stops': [[n, tidy(p)] for n, p in c['stops']]} for c in self.cables],
            'belts': self.belts, 'ropes': self.ropes,
        }


def depth(points, solid):
    """How far each point is inside a solid (0 outside)."""
    kind, a, b, c = solid[:4]
    if kind == 'box':
        local = np.abs((points - a) @ b)
        return np.clip((c - local).min(axis=1), 0, None)
    line = b - a
    length = np.linalg.norm(line)
    axis = line / max(length, 1e-9)
    along = (points - a) @ axis
    radial = np.linalg.norm(points - a - along[:, None] * axis, axis=1)
    inside = np.clip(c - radial, 0, None)
    end = np.minimum(along, length - along)
    if kind == 'disc':
        return np.where(end > 0, np.minimum(inside, np.clip(end, 0, None)), 0)
    return np.where(end > -0.002, inside, 0)
