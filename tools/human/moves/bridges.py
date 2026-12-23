"""Hips driven up under a padded bar, from a bench or from the floor, and the standing cable kickback."""
import numpy as np
from scipy.interpolate import PchipInterpolator

from body import FORWARD, LEFT, SIDES, SUPINE, UP, UPRIGHT, mix, smooth
from gear import Gear
from gym import barbell, floor_mat, ring, tower
from moves.hinges import fault, part
from rig import blend, rx, ry, rz, unit
from studio import Exercise, Rep, Values


def padded_bar(group, roll, plates=(20,)):
    """A loaded bar with a thick foam roll round the middle."""
    barbell(group, plates)
    group.rod((-0.20, 0, 0), (0.20, 0, 0), roll, 'pad', round_=True, ghost=False)


def flat_bench(g, top, z, length=1.16, width=0.30):
    """A plain bench standing across the lifter's back, its front edge at `z`."""
    w, middle = g.world, z - width / 2
    w.box((length, 0.075, width), (0, top - 0.0375, middle), None, 'pad', 0.03, ghost=False)       # solid, so his back is seen resting on it
    w.beam((-0.50, top - 0.09, middle), (0.50, top - 0.09, middle), 0.06, 0.03)
    w.beam((-0.42, 0.16, middle), (0.42, 0.16, middle), 0.055, 0.055)
    for side in (1, -1):
        x = side * 0.42
        w.beam((x, 0.05, middle), (x, top - 0.08, middle), 0.055, 0.07)
        w.beam((x, 0.03, middle - 0.20), (x, 0.03, middle + 0.20), 0.06, 0.055)
        for end in (1, -1):
            w.rod((x, 0.0, middle + end * 0.185), (x, 0.012, middle + end * 0.185), 0.026, 'rubber')
        w.box((0.064, 0.02, 0.078), (x, top - 0.10, middle), None, 'brass', 0.005)


class Bridge(Exercise):
    """Shoulders supported, feet planted, a padded bar in the crease of the hips. Subclasses place the trunk."""

    clock = Rep('lift-first', ready=0.7, first=1.0, hold=1.0, second=2.0, dip=0.2)
    roll = 0.05                    # radius of the foam round the bar
    elbows = (1.0, -0.35, -0.3)    # which way they point: out, up, forward
    views = {'front': {'azimuth': 0, 'polar': 50}, 'quarter': {'azimuth': 39, 'polar': 74}, 'side': {'azimuth': 90, 'polar': 85}, 'back': {'azimuth': 180, 'polar': 62}}
    lap = ('root', 'spine05', 'spine04', 'pelvis.L', 'pelvis.R', 'upperleg01.L', 'upperleg01.R', 'upperleg02.L', 'upperleg02.R')

    def feet(self, b, ankle_z, k):
        for s, sign in SIDES:
            out = np.sin(np.radians(self.toes)) - k.knee_in
            b.leg_to(s, b.foot(s, self.stance, ankle_z, toes=self.toes, y=self.floor), knee=unit([sign * out, 1, 0.15]))

    def rest_bar(self, b, ahead=0.022, sink=0.02):
        """The roll settles into the crease of the hips: the lowest it can sit without sinking too far into the body."""
        hip = (b.position('upperleg01.L') + b.position('upperleg01.R')) / 2
        skin = b.skinned(b.limb(*self.lap))
        skin = skin[np.abs(skin[:, 0]) < 0.19]
        heights = []
        for z in hip[2] + ahead + np.array([-0.01, 0, 0.01]):
            away, r = np.abs(skin[:, 2] - z), self.roll - sink
            near = away < r
            heights.append((skin[near][:, 1] + np.sqrt(r ** 2 - away[near] ** 2)).max())
        return np.array([0, np.mean(heights), hip[2] + ahead])

    def hold_bar(self, b, bar):
        for s, sign in SIDES:
            b.hold(s, bar + LEFT * sign * self.grip, LEFT, None, unit([0, -1, 0.3]), unit(self.elbows) * [sign, 1, 1])

    def measure(self, b, u, t):
        up = b.position('neck01') - (b.position('upperleg01.L') + b.position('upperleg01.R')) / 2
        thigh = b.position('lowerleg01.L') - b.position('upperleg01.L')
        bend = np.degrees(np.arctan2(thigh[1], thigh[2]) + np.arctan2(up[1], -up[2]))        # 0 when trunk and thighs make one line
        self.folded = bend if u == 0 and t == 0 else self.folded
        return {'knee': b.knee_angle('L'), 'bend': bend, 'opens': self.folded - bend, 'rise': (self.height - self.low) * 100}


class HipThrust(Bridge):
    id = 'hip-thrust'
    first_view = 'side'
    stance, toes, grip, floor = 0.21, 12, 0.29, 0.0
    defaults = dict(slope=55.0, top=-3.0, reach=1.0, arch=0.0, drop=0.0, far=0.0, knee_in=0.0)
    numbers = [('{knee:far}°', 'knee bend at the top'), ('{rise:max} cm', 'the bar travels'), ('1 s', 'hold at the top'), ('2 s', 'lowering')]
    show = {'over-arch': {'mark': ['spine04']}, 'feet-far': {'mark': ['foot.L']}, 'half-rep': {'mark': ['upperleg01.L']}}
    mistakes = {
        'over-arch': lambda u, t, ex: part(smooth((u - 0.6) / 0.4), arch=30, drop=60),
        'feet-far': lambda u, t, ex: {'far': 0.18},
        'half-rep': lambda u, t, ex: {'reach': 0.66},
    }
    guides = [
        {'t': 'path', 'group': 'bar', 'view': 'side'},
        {'t': 'bones', 'ids': ['spine01', 'spine02', 'spine03', 'spine04', 'upperleg01.*', 'lowerleg01.*'], 'view': 'side', 'fault': ['over-arch', 'half-rep']},
        {'t': 'bones', 'ids': ['lowerleg01.*', 'foot.*'], 'both': 1, 'fault': ['feet-far']},
        {'t': 'tag', 'at': 'lowerleg01.*', 'text': 'Knee {knee}°', 'view': 'side', 'side': 1},
        {'t': 'tag', 'take': 'good', 'at': 'root', 'text': 'One flat line', 'view': 'side', 'side': -1, 'from': 0.9, 'tone': 'brass'},
        fault('over-arch', 'spine04', 'Back arches', start=0.7), fault('half-rep', 'root', 'Hips too low', start=0.5), fault('feet-far', 'foot.*', 'Feet too far', 1),
    ]
    include = [[0.0, 0.5, -0.56], [0.25, 0.0, 1.15], [-0.25, 0.0, 1.15]]      # room for his head over the bench and for feet set too far out
    bench = 0.43
    touch = 1.30                   # height on the standing body where his back meets the edge of the bench

    def setup(self, b):
        self.gear = Gear()
        flat_bench(self.gear, self.bench, 0.03)
        padded_bar(self.gear.group('bar'), self.roll)
        self.trunk(b, self.defaults['top'], Values(self.defaults))
        hip = b.position('upperleg01.L')
        knee = self.floor + b.ANKLE + b.shank
        self.ankles = hip[2] + np.sqrt(b.thigh ** 2 - (knee - hip[1]) ** 2 - (self.stance + 0.02 - hip[0]) ** 2)      # shins upright at the top
        self.low = 0.0
        self.start(b)
        self.low = self.height

    def trunk(self, b, slope, k):
        """`slope` is how far the chest leans up from level. It tips on the rounded edge of the bench, and below level on the shoulder blades."""
        lean = slope - 0.4 * k.arch
        chest, pelvis = rx(lean - 90), rx(lean - 90 + k.arch)
        tuck = 42 - 0.2 * max(lean, 0)          # chin in, eyes over the bar
        b.trunk((0, 0, 0), pelvis, chest, head=chest @ rx(tuck - k.drop))
        higher = 0.0 if lean > 0 else 0.10
        skin = b.position('spine01') + chest @ (np.array([0, self.touch + higher, -0.087]) - b['spine01'])
        b.shift(np.array([0, self.bench - 0.03, -higher]) + (chest @ FORWARD if lean > 0 else UP) * 0.018 - skin)
        b.blades(retract=6, raise_=-2)

    def pose(self, b, u, t, k):
        self.trunk(b, mix(k.slope, k.top, u * k.reach), k)
        self.feet(b, self.ankles + k.far, k)
        bar = self.rest_bar(b)
        self.height = bar[1]
        self.hold_bar(b, bar)
        return {'bar': (bar, UPRIGHT)}


class GluteBridge(Bridge):
    id = 'glute-bridge'
    first_view = 'side'
    stance, toes, grip = 0.15, 7, 0.29
    elbows = (1.0, -0.75, -0.3)    # on the floor at the bottom, lifting a little with the bar
    upper = ('neck01', 'spine01', 'spine02', 'spine03', 'spine04', 'clavicle.L', 'clavicle.R', 'shoulder01.L', 'shoulder01.R')
    defaults = dict(slope=37.0, higher=0.0, arch=0.0, far=0.0, knee_in=0.0)
    numbers = [('20 cm', 'heels to glutes'), ('{opens:max}°', 'your hips open'), ('1 s', 'hold at the top'), ('2 s', 'lowering')]
    show = {'over-arch': {'mark': ['spine04']}, 'feet-far': {'mark': ['foot.L']}, 'knees-in': {'view': 'front', 'mark': ['lowerleg01.L', 'lowerleg01.R']}}
    mistakes = {
        'over-arch': lambda u, t, ex: part(smooth((u - 0.5) / 0.5), arch=38, higher=2),
        'feet-far': lambda u, t, ex: {'far': 0.19},
        'knees-in': lambda u, t, ex: part(smooth(u / 0.8), knee_in=0.42),
    }
    guides = [
        {'t': 'path', 'group': 'bar', 'view': 'side'},
        {'t': 'bones', 'ids': ['spine01', 'spine02', 'spine03', 'spine04', 'upperleg01.*', 'lowerleg01.*'], 'view': 'side', 'fault': ['over-arch']},
        {'t': 'bones', 'ids': ['upperleg01.*', 'lowerleg01.*', 'foot.*'], 'both': 1, 'fault': ['feet-far', 'knees-in']},
        {'t': 'tag', 'at': 'lowerleg01.*', 'text': 'Knee {knee}°', 'view': 'side', 'side': 1},
        {'t': 'tag', 'take': 'good', 'at': 'root', 'text': 'One straight line', 'view': 'side', 'side': -1, 'from': 0.9, 'tone': 'brass'},
        {'t': 'tag', 'at': 'lowerleg01.*', 'text': 'Knees over feet', 'view': 'front', 'from': 0.5, 'tone': 'brass', 'wrong': {'knees-in': 'Knees fall in'}},
        fault('over-arch', 'spine04', 'Back arches', start=0.7), fault('feet-far', 'foot.*', 'Feet too far', 1),
    ]
    include = [[0.19, 0.0, 0.77], [-0.19, 0.0, 0.77]]       # room for feet set too far out

    def setup(self, b):
        self.gear = Gear()
        self.floor = floor_mat(self.gear, 1.85, 0.72, z=-0.22)
        padded_bar(self.gear.group('bar'), self.roll)
        b.lie(self.floor, 0.0, arch=8)
        self.share, _ = b.lying
        self.shoulders = b.position('upperarm01.L')[2]
        self.ankles = b.position('upperleg01.L')[2] + 0.345
        self.low = 0.0
        self.start(b)
        self.low = self.height

    def pose(self, b, u, t, k):
        # From flat on his back he peels the hips and lower back off the mat and ends up resting on the shoulder blades.
        flat = 8 * (1 - smooth(u / 0.5))
        slope = (k.slope + k.higher) * u
        chest = SUPINE @ rx(-0.8 * slope - flat * (1 - self.share) - 0.4 * k.arch)
        pelvis = SUPINE @ rx(-1.15 * slope + flat * self.share + 0.6 * k.arch)
        b.trunk((0, 0.2, 0), pelvis, chest)
        b.blades(retract=6, raise_=-3)
        b.settle()
        b.shift([0, 0, self.shoulders - b.position('upperarm01.L')[2]])
        for _ in range(2):          # how the head lies shapes the base of the neck, which carries him once he is up
            self.rest_head(b, chest)
            b.press_onto(((0, self.floor, 0), UP, b.limb(*self.upper)))
        self.rest_head(b, chest)
        self.feet(b, self.ankles + k.far, k)
        bar = self.rest_bar(b, ahead=mix(-0.095, -0.05, u))
        self.height = bar[1]
        self.hold_bar(b, bar)
        return {'bar': (bar, UPRIGHT)}

    def rest_head(self, b, chest):
        """Tilt the head until its back lies on the mat, leaving room for the hair."""
        lo, hi = -30.0, 45.0
        for _ in range(12):
            nod = (lo + hi) / 2
            for bone, share in (('neck01', 0.25), ('neck02', 0.5), ('neck03', 0.78), ('head', 1.0), ('jaw', 1.0)):
                b.set(bone, blend(chest, SUPINE @ rx(nod), share))
            lo, hi = (nod, hi) if b.touch(b.limb('head', 'neck03'), -UP) > -self.floor - 0.012 else (lo, nod)


class CableKickback(Exercise):
    """Standing on the right leg with both hands on the column; the strapped left leg swings straight back from the hip."""

    id = 'cable-kickback'
    clock = Rep('lift-first', ready=0.7, first=1.0, hold=0.5, second=2.0)
    first_view = 'side'
    planted = ('foot.R',)
    skip = ('strap',)              # it wraps right round the ankle
    defaults = dict(front=10.0, back=35.0, knee=13.0, lean=25.0, tip=0.0, rise=0.0, extra=0.0, rock=0.0, turn=0.0, out=0.0, roll=0.0, pace=None)
    include = [[0.25, 0.0, 1.15], [-0.25, 0.0, 1.15], [0.25, 1.78, 0.9], [-0.25, 1.78, 0.9], [0.1, 0.49, -0.87]]
    numbers = [('{swing:max}°', 'your leg travels'), ('{lean:max}°', 'torso lean'), ('1 s', 'kicking back'), ('2 s', 'returning')]
    show = {'over-arch': {'mark': ['spine04']}, 'swinging': {'mark': ['foot.L']}, 'hip-open': {'view': 'back', 'mark': ['upperleg01.L', 'foot.L']}}
    # Two hurried kicks in the time of one good one.
    hurried = PchipInterpolator([0, 0.35, 0.75, 0.95, 1.3, 2.1, 2.45, 2.85, 3.05, 3.4, 4.2], [0, 0, 1.12, 1.1, 0, 0, 0, 1.12, 1.1, 0, 0])
    mistakes = {
        'over-arch': lambda u, t, ex: part(smooth((u - 0.6) / 0.4), tip=18, rise=14, extra=20),
        'swinging': lambda u, t, ex: {'pace': float(ex.hurried(t)), 'rock': 14.0},
        'hip-open': lambda u, t, ex: part(u, turn=32, out=30, roll=40),
    }
    guides = [
        {'t': 'path', 'group': 'strap', 'view': 'side'},
        {'t': 'bones', 'ids': ['root', 'spine04', 'spine03', 'spine02', 'spine01', 'neck01'], 'view': 'side', 'fault': ['over-arch', 'swinging']},
        {'t': 'bones', 'ids': ['upperleg01.L', 'lowerleg01.L', 'foot.L'], 'fault': ['over-arch', 'swinging', 'hip-open']},
        {'t': 'tag', 'at': 'spine02', 'text': 'Back stays still', 'view': 'side', 'side': -1, 'tone': 'brass',
         'wrong': {'over-arch': 'Back arches', 'swinging': 'Body rocks'}},
        {'t': 'tag', 'at': 'lowerleg01.L', 'text': 'Leg {behind}° back', 'view': 'side', 'side': -1, 'from': 0.5,
         'wrong': {'over-arch': 'Kicked too high', 'swinging': 'Too fast'}},
        {'t': 'line', 'a': 'upperleg01.L', 'b': 'upperleg01.R', 'view': 'front'},
        {'t': 'tag', 'at': 'upperleg01.L', 'text': 'Hips stay square', 'view': 'front', 'tone': 'brass', 'wrong': {'hip-open': 'Hips twist open'}},
    ]
    column, bar = 0.90, 1.20       # distance to the column and height of its grab bar

    def setup(self, b):
        g = self.gear = Gear()
        self.tower = tower(g, (0, 0, self.column), -FORWARD, 0.16, 2.1)
        post, near = self.column - 0.03, self.column - 0.14
        g.world.tube([(-0.235, self.bar, post), (-0.235, self.bar, near), (0.235, self.bar, near), (0.235, self.bar, post)], 0.016, 'steel', bend=0.04, ghost=False)
        strap = g.group('strap')
        strap.lathe([(0.044, -0.036), (0.054, -0.036), (0.058, -0.028), (0.058, 0.028), (0.054, 0.036), (0.044, 0.036)], (0, 0, 0), (0, 1, 0), 'belt', ghost=False)
        strap.lathe([(0.0585, -0.008), (0.0600, -0.007), (0.0600, 0.007), (0.0585, 0.008)], (0, 0, 0), (0, 1, 0), 'brass', ghost=False)
        ring(strap, (0, -0.008, 0.078), (1, 0, 0), 0.016)
        g.cable(self.tower['out'], ('strap', (0, -0.012, 0.095)))

    def pose(self, b, u, t, k):
        u = u if k.pace is None else k.pace
        lean = k.lean + k.rock * np.clip(u, 0, 1)
        pelvis, chest = ry(k.turn) @ rx(lean + 3 + k.tip) @ rz(3.5), ry(0.2 * k.turn) @ rx(lean - 3 - k.rise)      # the free hip is held a touch higher
        foot = b.foot('R', 0.09, 0, toes=4)
        b.trunk((-0.06, 1, -0.035 - 0.001 * k.rock * u), pelvis, chest, head=rx(0.8 * lean - 0.6 * k.rise))       # weight over the standing leg
        gap = foot['ankle'] - b.position('upperleg01.R')
        reach = np.sqrt(b.thigh ** 2 + b.shank ** 2 + 2 * b.thigh * b.shank * np.cos(np.radians(8)))
        b.shift([0, gap[1] + np.sqrt(reach ** 2 - gap[0] ** 2 - gap[2] ** 2), 0])
        b.leg_to('R', foot, track=0)
        thigh = mix(k.front, -k.back - k.extra, u) + 0.5 * k.knee         # the whole leg points this far in front of vertical
        b.leg_by('L', flex=thigh + lean + 3 + k.tip, out=1 + k.out, turn=k.roll, knee=k.knee, ankle=mix(9, 2, np.clip(u, 0, 1)))
        b.blades(retract=2, raise_=-3)
        for s, sign in SIDES:
            b.hold(s, np.array([sign * 0.135 - 0.04, self.bar, self.column - 0.14]), LEFT, None, unit([0, -1, 0.2]), unit([sign * 0.7, -1, -0.2]), radius=0.016)
        knee, ankle = b.position('lowerleg01.L'), b.position('foot.L')
        up = unit(knee - ankle)
        front = b.r('lowerleg01.L') @ FORWARD
        front = unit(front - up * (front @ up))
        at = mix(ankle, knee, 0.17)
        middle = (b.surface('foot.L', 'lowerleg01.L', 0.17, front) + b.surface('foot.L', 'lowerleg01.L', 0.17, -front)) / 2
        strap = (at + front * ((middle - at) @ front), np.stack([np.cross(up, front), up, front], axis=1))
        return {'strap': strap, **self.pulled(self.tower, strap[0] + strap[1] @ np.array([0, -0.012, 0.095]))}

    def measure(self, b, u, t):
        leg = b.position('foot.L') - b.position('upperleg01.L')
        behind = np.degrees(np.arctan2(-leg[2], -leg[1]))
        self.begin = behind if u == 0 and t == 0 else self.begin
        return {'behind': behind, 'swing': behind - self.begin, 'lean': b.lean(), 'knee': b.knee_angle('L')}
