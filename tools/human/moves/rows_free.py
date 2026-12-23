"""Rows that need no loaded bar: dumbbells face down on an incline bench, and the lifter's own weight under a fixed bar."""
import numpy as np
from scipy.interpolate import PchipInterpolator

from body import FORWARD, LEFT, SIDES, UP, mix, slerp_dir, smooth
from gear import Gear
from gym import bench, dumbbell
from moves.base import on_toes
from moves.overhead import lasting, through
from rig import rx, ry, unit
from studio import Exercise, Rep, Values


def bench_to_lie_on(g, **settings):
    """The usual bench turned round, so that someone lying on it face down looks towards +z like everyone else."""
    own, half = Gear(), ry(180)
    bench(own, **settings)
    for part in own.world.parts:
        g.world.parts.append({**part, **{key: half @ part[key] for key in ('p', 'R', 'a', 'b') if key in part}})


def elbow_out(b):
    """How far the upper arm points away from the side of the trunk, in degrees."""
    upper = b.position('lowerarm01.L') - b.position('upperarm01.L')
    return np.degrees(np.arcsin(unit(upper) @ b.chest[:, 0]))


class ChestSupportedRow(Exercise):
    """Face down on an incline bench: the trunk never moves, so the shoulder blades and elbows do all the work."""

    id = 'chest-supported-row'
    clock = Rep('lift-first', ready=0.8, first=1.3, hold=0.5, second=2.5)
    views = {'quarter': {'azimuth': 116, 'polar': 73}, 'back': {'azimuth': 180, 'polar': 60}}
    slope, top, length = 37, 0.44, 0.74         # the backrest's angle above level, its lower end's height and its length
    edge = 1.41                                 # how high up the standing body the pad's top edge comes: just below the collarbones
    feet, knee, heel = 0.275, 8, 48             # wide enough to straddle the seat; knee bend; how far the feet stand up on their toes
    kg = 20
    # How the arm ends up: degrees out from the ribs, behind the trunk, and the forearm's lean forward and inward of straight down.
    # trail: how far it lags behind the elbow on the way. sway: both arms swung forward from the shoulders. yank: shoulders dragged down.
    defaults = dict(out=25.0, back=36.3, lean=13.0, tuck=4.0, trail=12.0, curl=0.0, peel=0.0, shrug=0.0, at=None, sway=0.0, yank=0.0)
    include = [(0, 1.50, 0.50)]                 # room for his head when the chest leaves the pad
    numbers = [('{bench:max}°', 'bench angle'), ('{elbow:far}°', 'elbow bend'), ('2.5 s', 'lowering')]
    show = {'peel': {'mark': ['spine01']}, 'shrug': {'view': 'back', 'mark': ['shoulder01.L', 'shoulder01.R']}, 'drop': {'mark': ['wrist.L']}}
    # Two hurried reps: the weights fall, swing out past the shoulders, and the next pull starts from that swing with the elbows still bent.
    FALL = through((0, 0), (0.5, 0), (1.5, 1), (1.7, 1), (2.15, 0.14), (2.4, 0.14), (3.0, 1), (3.15, 1), (3.6, 0), (3.8, 0.04), (4.2, 0), (5.1, 0))
    SWING = through((0, 0), (1.85, 0), (2.35, 17), (2.9, 0), (3.3, 0), (3.85, 18), (4.25, -7), (4.65, 3), (4.95, 0), (5.1, 0))
    YANK = through((0, 0), (1.95, 0), (2.25, 1), (2.65, 0), (3.4, 0), (3.7, 1), (4.1, 0.2), (4.5, 0), (5.1, 0))
    mistakes = {
        'peel': lambda u, t, ex: {'peel': smooth((u - 0.4) / 0.55)},
        'shrug': lambda u, t, ex: {'shrug': smooth(u / 0.4), 'out': 62.0, 'back': 20.0, 'lean': 17.0, 'tuck': 36.0, 'trail': 0.0, 'curl': 25 * smooth(u / 0.9)},
        'drop': lambda u, t, ex: {'at': float(ex.FALL(t)), 'sway': float(ex.SWING(t)), 'yank': float(ex.YANK(t))},
    }
    guides = [
        {'t': 'bones', 'ids': ['root', 'spine04', 'spine03', 'spine02', 'spine01', 'neck01'], 'view': 'side', 'fault': ['peel']},
        {'t': 'path', 'group': 'bellL', 'view': 'side'},
        {'t': 'bones', 'ids': ['upperarm01.*', 'lowerarm01.*', 'wrist.*'], 'both': 1, 'fault': ['shrug', 'drop']},
        {'t': 'tag', 'at': [0, 1.17, 0.23], 'text': 'Elbow {elbow}°', 'view': 'side', 'side': -1},
        {'t': 'tag', 'at': [0.95, 0.40, 0.42], 'text': 'Chest on the pad', 'view': 'side', 'side': -1, 'from': 0.5, 'tone': 'brass',
         'wrong': {'peel': 'Chest leaves the pad', 'shrug': 'Weights too high', 'drop': 'Weights swing'}},
        {'t': 'tag', 'at': [0.25, 0.34, -0.10], 'text': 'Elbows {out}° out', 'view': 'front', 'from': 0.6, 'tone': 'brass',
         'wrong': {'shrug': 'Shoulders up', 'peel': 'Back arches'}},
    ]

    def setup(self, b):
        g = self.gear = Gear()
        bench_to_lie_on(g, top=self.top, back=self.slope, back_length=self.length, seat_length=0.34)
        for s, _ in SIDES:
            dumbbell(g.group(f'bell{s}'), self.kg)
        pad = rx(90 - self.slope)                                   # y runs up the pad, z points into it
        corner = np.array([0, self.top, 0])
        self.hips = np.array([0, 1.0, 0])
        self.trunk(b, Values(self.defaults))
        b.press_onto((corner, -pad[:, 2], b.front()))
        chest = b.position('spine01') + b.chest @ (UP * (self.edge - b['spine01'][1]))
        b.shift(pad[:, 1] * ((corner - chest) @ pad[:, 1] + self.length + 0.006))
        hip = b.position('upperleg01.L')
        self.hips = hip * [0, 1, 1]
        ankle = on_toes(b, 'L', self.feet, 0, 0, self.heel)['ankle']
        reach = b.thigh ** 2 + b.shank ** 2 + 2 * b.thigh * b.shank * np.cos(np.radians(self.knee))
        self.ball = hip[2] - ankle[2] - np.sqrt(reach - (hip[1] - ankle[1]) ** 2 - (hip[0] - ankle[0]) ** 2)

    def trunk(self, b, k):
        """Chest and upper belly share the pad. `peel` arches the chest off it while the hips stay."""
        lean = 88 - self.slope
        b.trunk(self.hips, rx(lean + 1 - 4 * k.peel), rx(lean - 1 - 25 * k.peel), head=rx(lean - 2 - 52 * k.peel))

    def pose(self, b, u, t, k):
        u = u if k.at is None else k.at
        self.trunk(b, k)
        for s, sign in SIDES:
            b.leg_to(s, on_toes(b, s, self.feet, self.ball, 0, self.heel), knee=b.r('root') @ unit([sign * 0.35, 0, 1]))
        b.blades(retract=mix(0, 9, smooth(u * 1.6)) - 15 * k.yank, raise_=-3 - 3 * u + 21 * k.shrug - 5 * k.yank)
        out, back, swing = np.radians(k.out), np.radians(k.back), rx(-k.sway)
        places = {}
        for s, sign in SIDES:
            # The elbow leads. The forearm hangs from it and trails a little, which keeps the dumbbell on one straight line.
            end = b.way(s, np.sin(out), -np.cos(out) * np.cos(back), -np.cos(out) * np.sin(back))
            lag = np.sin(np.pi * u ** 0.85)
            lean, tuck = np.radians(mix(3, k.lean, u) + k.trail * lag), np.radians(mix(-2, k.tuck, u) + 3 * lag)
            upper = swing @ slerp_dir(unit([sign * 0.07, -1, -0.03]), end, u)
            fore = swing @ unit([-sign * np.tan(tuck), -1, np.tan(lean)])
            # The palms keep facing each other.
            hinge, facing = unit(np.cross(upper, fore)), np.array([-sign, 0, -0.17 * u])
            turn = np.degrees(np.arctan2(facing @ np.cross(hinge, fore), facing @ hinge * sign))
            bend = np.degrees(np.arccos(np.clip(upper @ fore, -1, 1)))
            point, _, frame = b.bend(s, upper, fore, bend, turn=turn, wrist=(k.curl, 9 - 9 * smooth(u * 1.6)), radius=0.0165)
            places[f'bell{s}'] = (point, frame)
        return places

    def measure(self, b, u, t):
        return {'elbow': b.elbow_angle('L'), 'out': elbow_out(b), 'bench': self.slope}


def low_rack(g, height, radius, half=0.60):
    """A fixed bar between two short posts. The feet and braces run out behind his head, the way he pulls on the bar."""
    w = g.world
    w.rod((-half - 0.05, height, 0), (half + 0.05, height, 0), radius, 'steel', ghost=False)
    for side in (1, -1):
        x = side * half
        w.beam((x, 0.05, 0), (x, height + 0.13, 0), 0.06, 0.06)
        w.box((0.066, 0.02, 0.066), (x, height + 0.138, 0), None, 'brass', 0.006)
        w.beam((x, 0.03, -0.62), (x, 0.03, 0.36), 0.065, 0.05)
        w.beam((x, 0.05, -0.42), (x, 0.48, -0.02), 0.045, 0.045)
        for end in (-0.62, 0.36):
            w.box((0.071, 0.056, 0.03), (x, 0.030, end), None, 'rubber', 0.006)
        for face in (1, -1):
            w.rod((x + face * 0.030, height, 0), (x + face * 0.044, height, 0), 0.030, 'chrome')        # the bar's collars
            for y in np.arange(0.55, height - 0.07, 0.08):                                             # other heights it can be set to
                w.rod((x, y, face * 0.029), (x, y, face * 0.0308), 0.0075, 'rubber')
    w.beam((-half, 0.03, -0.585), (half, 0.03, -0.585), 0.065, 0.05)


class InvertedRow(Exercise):
    """Hanging under a low bar with the heels on the floor. Hands and heels never move, so together they decide how steep the body is."""

    id = 'inverted-row'
    clock = ChestSupportedRow.clock
    planted = ()                                # the ankles swing round the heels, which are the hinge
    bar, radius, grip = 0.95, 0.015, 0.33       # height of the bar, half its thickness, and each middle finger from the midline
    stance, toes = 0.085, 9
    touch = 0.14                                # the bar meets the chest this far below the shoulder joints
    # soft: elbow bend in the hang. fold: hips sagging out of line. arch: lower back bent to reach the bar. slide: feet further from the bar.
    defaults = dict(soft=5.0, fold=0.0, arch=0.0, slide=0.0, shrug=0.0, flare=0.0, curl=0.0, nod=0.0)
    views = {'quarter': {'azimuth': 50, 'polar': 76}, 'front': {'azimuth': 0, 'polar': 72}, 'back': {'azimuth': 180, 'polar': 78}}
    include = [(x, y, z) for x in (0.64, -0.64) for y, z in ((1.10, 0), (0, 0.36), (0, -0.62))] + [(-0.14, 0.1, 1.2)]     # the rack, and feet too far away
    numbers = [('{body:start}°', 'body angle, start'), ('{body:far}°', 'body angle, top'), ('{elbow:far}°', 'elbow bend'), ('2.5 s', 'lowering')]
    show = {'sag': {'mark': ['root']}, 'arch': {'mark': ['spine04']}, 'high': {'view': 'front', 'mark': ['lowerarm01.L', 'lowerarm01.R']}}
    mistakes = {
        'sag': lambda u, t, ex: {'fold': (25 + 5 * np.sin(np.pi * u)) * lasting(ex, t, 0.7)},
        'arch': lambda u, t, ex: {'arch': 26 * smooth((u - 0.5) / 0.5), 'nod': 30 * smooth((u - 0.5) / 0.5)},
        'high': lambda u, t, ex: {'slide': 0.17, 'flare': smooth(u / 0.8), 'shrug': smooth(u / 0.6), 'curl': 27 * smooth(u / 0.9)},
    }
    guides = [
        {'t': 'line', 'a': 'foot.*', 'b': 'neck01', 'view': 'side'},
        {'t': 'bones', 'ids': ['foot.*', 'lowerleg01.*', 'upperleg01.*', 'spine04', 'spine02', 'neck01'], 'view': 'side', 'fault': ['sag', 'arch']},
        {'t': 'path', 'group': 'chest', 'view': 'side'},
        {'t': 'bones', 'ids': ['upperarm01.*', 'lowerarm01.*', 'wrist.*'], 'both': 1, 'fault': ['high']},
        {'t': 'tag', 'at': [0, 0.74, 0.34], 'text': 'Body {body}°', 'view': 'side', 'side': 1, 'wrong': {'sag': 'Hips too low', 'arch': 'Back arches'}},
        {'t': 'tag', 'at': [0, 1.12, 0.06], 'text': 'Bar to mid-chest', 'view': 'side', 'side': 1, 'from': 0.85, 'tone': 'brass', 'take': 'good'},
        {'t': 'tag', 'at': [0, 1.12, 0.06], 'text': '', 'view': 'side', 'side': 1, 'from': 0.6, 'wrong': {'high': 'Bar at your neck'}},
        {'t': 'tag', 'at': [0.16, 0.42, 0.35], 'text': 'Elbows {out}° out', 'view': 'front', 'from': 0.6, 'tone': 'brass', 'wrong': {'high': 'Elbows flare'}},
    ]

    def setup(self, b):
        self.gear = Gear()
        low_rack(self.gear, self.bar, self.radius)
        self.gear.group('chest').rod((0, -0.002, 0), (0, 0.002, 0), 0.002, 'iron')      # hidden inside him, to draw the chest's path
        # The back corner of the shoe's heel stays the lowest point at every angle of the body: that is the hinge.
        shoe = b.mesh['shoes']['position']
        shoe = shoe[shoe[:, 0] > 0]
        self.heel = shoe[(shoe @ rx(-62).T)[:, 1].argmin()] - b['foot.L']
        # How far the chest stands out at each height of the standing body, where the bar can lie across it.
        front = b.region('chest', ('spine01', 'spine02', 'spine03', 'clavicle.L', 'clavicle.R'), lambda p, n: (n[:, 2] > 0.3) & (np.abs(p[:, 0]) < 0.13))
        skin, heights = b.flesh['position'][front], np.arange(1.16, 1.50, 0.02)
        self.front = PchipInterpolator(heights, [skin[np.abs(skin[:, 1] - y) < 0.014][:, 2].max() for y in heights])
        # The feet go where the bar will meet the middle of the chest.
        self.ends, good = {}, Values(self.defaults)
        near, far = 0.75, 1.05
        for _ in range(14):
            self.away = (near + far) / 2
            self.solve(b, good, self.closed, 25, 55)
            near, far = (self.away, far) if self.across(b)[1] < b['upperarm01.L'][1] - self.touch else (near, self.away)

    def body(self, b, angle, k):
        """Built from the heels up, with the legs `angle` degrees above the floor."""
        slope, feet = rx(angle - 90), {}
        for s, sign in SIDES:
            turn = slope @ ry(sign * (self.toes - b.foot_yaw))
            ankle = np.array([sign * self.stance, 0, self.away + k.slide]) - turn @ (self.heel * [sign, 1, 1])
            feet[s] = {'ankle': ankle, 'turn': turn, 'toe': turn, 'ahead': slope @ FORWARD, 'sign': sign}
        # Hips over the ankles as they are when he stands, with the knees all but straight.
        reach, back = b.thigh ** 2 + b.shank ** 2 + 2 * b.thigh * b.shank * np.cos(np.radians(3)), (b['upperleg01.L'] - b['foot.L'])[2]
        up = np.sqrt(reach - back ** 2 - (b['upperleg01.L'][0] - self.stance) ** 2)
        hips = feet['L']['ankle'] * [0, 1, 1] + slope @ np.array([0, up, back])
        b.trunk(hips, slope @ rx(k.fold - 0.1 * k.arch), slope @ rx(k.fold - 1.1 * k.arch), head=slope @ rx(k.fold - 1.1 * k.arch + 3 - k.nod))
        for s, _ in SIDES:
            b.leg_to(s, feet[s], knee=slope @ unit([0, 0.2, 1]))

    def arms(self, b, u, k, sides=SIDES, fingers=True):
        b.blades(retract=mix(2, 12, smooth(u * 1.2)), raise_=-4 - 2 * u + 20 * k.shrug)
        for s, sign in sides:
            pole = b.chest @ unit([sign * mix(0.8, 2.6, k.flare), mix(-0.55, -0.15, k.flare), -0.6])
            b.hold(s, np.array([sign * self.grip, self.bar, 0]), LEFT, None, np.array([0, -0.5, 0.86]), pole, self.radius, fingers=fingers, wrist=-k.curl)

    def across(self, b):
        """Where the bar is on the standing body: its height, and how far in front of the spine's line."""
        return b.chest.T @ (np.array([0, self.bar, 0]) - b.position('spine01')) + b['spine01']

    def hanging(self, b, k):
        """Past the hang: the elbows have more than their last few degrees of bend."""
        self.arms(b, 0.0, k, SIDES[:1], fingers=False)
        return b.elbow_angle('L') > k.soft

    def closed(self, b, k):
        """The chest has met the bar."""
        at = self.across(b)
        return at[2] < self.front(np.clip(at[1], 1.16, 1.48)) + self.radius - 0.002

    def solve(self, b, k, test, low, high):
        """The smallest leg angle that passes the test."""
        for _ in range(16):
            angle = (low + high) / 2
            self.body(b, angle, k)
            low, high = (low, angle) if test(b, k) else (angle, high)
        self.body(b, high, k)
        return high

    def pose(self, b, u, t, k):
        key = tuple(k[n] for n in ('soft', 'fold', 'arch', 'slide', 'shrug', 'flare'))
        if key not in self.ends:
            self.ends[key] = self.solve(b, k, self.hanging, 2, 35), self.solve(b, k, self.closed, 20, 60)
        self.body(b, mix(*self.ends[key], u), k)
        self.arms(b, u, k)
        return {'chest': (b.position('spine01'), b.chest)}

    def measure(self, b, u, t):
        line = b.position('neck01') - (b.position('foot.L') + b.position('foot.R')) / 2
        return {'body': np.degrees(np.arctan2(line[1], -line[2])), 'elbow': b.elbow_angle('L'), 'out': elbow_out(b)}
