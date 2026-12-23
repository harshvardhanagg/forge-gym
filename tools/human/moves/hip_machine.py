"""The seated machines that open and close the legs, and the straight-arm pulldown."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import linprog

from body import FORWARD, LEFT, SIDES, UP, UPRIGHT, mix, smooth
from gear import Gear, pointing
from gym import Placed, pulley, stack, straight_handle, tower
from rig import rx, ry, two_bone, unit
from studio import Exercise, Rep, Values


def timeline(*points):
    """A smooth line through (second, value) points, for mistakes that keep their own time."""
    return PchipInterpolator(*np.array(points, float).T)


def bend_round(at, start, end, r, sweep, steps=8):
    """Points round a wheel: from the direction `start`, turning towards `end` (at right angles to it) by `sweep` degrees."""
    return [np.asarray(at) + r * (np.cos(a) * start + np.sin(a) * end) for a in np.radians(np.linspace(0, sweep, steps))]


class HipMachine(Exercise):
    """Sitting still while each leg swings on its own lever. The levers turn on upright pivots right under the hip joints, so thigh,
    knee pad and foot rest move as one piece."""

    planted = ('root', 'spine01', 'head', 'wrist.L', 'wrist.R')
    first_view = 'front'
    views, labels = {'front': {'azimuth': 0, 'polar': 68}, 'quarter': {'azimuth': 46, 'polar': 70}, 'back': {'azimuth': 0, 'polar': 26}}, {'back': 'Top'}
    include = [[0, 1.0, -0.62]]             # room for the weight stack behind him
    seat, recline, arch, slope, toes = 0.58, 11.0, -4.0, 3.0, 4.0
    tower = -0.53                           # the stack stands this far behind the pivots
    cam = 0.095                             # radius of the wheels that wind up the cables
    flank = 1                               # the pads press on the outsides of the knees, or on the insides (-1)
    first, last = -3.0, 42.0                # lever angles at the start and at the far end; 0 points the thighs straight ahead
    pad, pad_at, roll = np.array([0.050, 0.18, 0.15]), np.array([0.020, 0.362]), 0.08      # thickness, height, length; middle; how far it may tip
    defaults = dict(u=None, angle=None, rock=0.0, curl=0.0, slump=0.0, shrug=0.0, flare=0.0)
    in_front = {'good': 'Back on the pad'}  # label in front of the chest, by take
    knees = ['lowerleg01.L', 'lowerleg01.R']

    def setup(self, b):
        self.gear, self.fists = Gear(), {}
        b.sit(self.seat, back=((0, self.seat, 0), self.recline), arch=self.arch, seat_tilt=self.slope)
        self.hip = b.position('upperleg01.L')
        for s, _ in SIDES:
            b.leg_by(s, flex=90 + self.slope, knee=90, frame=UPRIGHT)
        self.ankle = b.position('foot.L') - self.hip * [1, 0, 1]
        self.legs(b, 0.0)
        self.build(b)
        self.guides = self.lines()

    def lines(self):
        """The opening of the legs from the front, measured from straight ahead, and the back on its pad from the side."""
        ahead = {'bone': 'upperleg01.*', 'p': [0, 0, 0.42], 'world': 1}
        return [
            {'t': 'path', 'group': 'leverL', 'p': self.knee.tolist(), 'view': 'front'},
            {'t': 'path', 'group': 'leverR', 'p': (self.knee * [-1, 1, 1]).tolist(), 'view': 'front'},
            {'t': 'line', 'a': 'upperleg01.*', 'b': ahead, 'view': 'front', 'both': 1},
            {'t': 'bones', 'ids': ['upperleg01.*', 'lowerleg01.*', 'foot.*'], 'both': 1, 'fault': list(self.leg_faults)},
            {'t': 'bones', 'ids': ['root', 'spine04', 'spine03', 'spine02', 'spine01', 'neck01'], 'view': 'side', 'fault': list(self.back_faults)},
            *({'t': 'tag', 'at': [0, 1.02, self.hip[2] + 0.22], 'text': words, 'view': 'side', 'tone': 'brass', 'take': take, 'wrong': {take: words}}
              for take, words in self.in_front.items()),
            {'t': 'tag', 'at': 'spine03', 'text': '', 'view': 'side', 'side': -1, 'wrong': self.back_faults},
            {'t': 'tag', 'at': [0.33, 0.98, 0], 'text': 'Open {open}°', 'metric': 'open', 'good': [-1, 46], 'view': 'front'},
            {'t': 'tag', 'at': [-0.27, 1.16, 0], 'text': '', 'view': 'front', 'wrong': self.leg_faults},
        ]

    # ---------------------------------------------------------------- the machine

    def rest_pad(self, b):
        """Where a flat pad comes to rest when its middle is pressed against the side of the knee: the middle of its face, and its rotation."""
        up, along = self.pad_at + [self.hip[1], 0]
        leg = b.region('left leg', [n for n in b.names if n.endswith('.L') and n.startswith(('upperleg', 'lowerleg'))])
        skin = (b.skinned(leg) - self.hip * [1, 0, 1]) * [self.flank, 1, 1]
        skin = skin[(np.abs(skin[:, 1] - up) < self.pad[1] / 2) & (np.abs(skin[:, 2] - along) < self.pad[2] / 2)]
        rows = np.stack([np.ones(len(skin)), skin[:, 1] - up, skin[:, 2] - along], axis=1)
        out, rise, run = linprog([1, 0, 0], -rows, -skin[:, 0], bounds=[(None, None), (-self.roll, self.roll), (None, None)]).x
        x = unit([1, -rise, -run])
        y = unit(UP - x * x[1])
        flip = np.diag([self.flank, 1, 1])
        return np.array([out * self.flank, up, along]), flip @ np.stack([x, y, np.cross(x, y)], axis=1) @ flip

    def build(self, b):
        x, _, z = self.hip
        w, under = Placed(self.gear.world, (0, 0, z)), self.seat - 0.075
        tilt, lean, corner = rx(-self.slope), rx(-self.recline), np.array([0, self.seat, -z])
        w.box((0.42, 0.075, 0.36), corner + tilt @ np.array([0, -0.0375, 0.165]), tilt, m='pad', r=0.03, ghost=False)
        w.box((0.40, 0.70, 0.08), corner + lean @ np.array([0, 0.385, -0.04]), lean, m='pad', r=0.03)
        w.box((0.30, 0.014, 0.28), (0, under - 0.004, 0.06), None, m='frame', r=0.004)
        w.beam((0, under - 0.03, -0.11), corner + lean @ np.array([0, 0.60, -0.112]), 0.07, 0.05)
        # Two plates on a pedestal hold the pivots between them.
        for level in (under - 0.018, under - 0.180):
            w.box((0.32, 0.014, 0.22), (0, level, -0.045), None, m='steel', r=0.005)
        for side in (1, -1):
            w.rod((side * x, under - 0.196, 0), (side * x, under - 0.008, 0), 0.014, 'chrome')
            w.beam((side * 0.09, under - 0.18, -0.137), (side * 0.09, under - 0.018, -0.137), 0.035, 0.03)
        w.beam((0, 0.05, -0.04), (0, under - 0.187, -0.04), 0.10, 0.13)
        w.beam((0, 0.035, 0.22), (0, 0.035, self.tower), 0.08, 0.06)
        w.beam((-0.26, 0.03, 0.20), (0.26, 0.03, 0.20), 0.07, 0.05)
        # The lever that sets the range
        w.rod((0, under - 0.035, 0.05), (0, under - 0.035, 0.31), 0.007, 'chrome')
        w.lathe([(0.017 * np.cos(a), 0.017 * np.sin(a)) for a in np.radians(np.arange(-90, 91, 15))], (0, under - 0.035, 0.315), FORWARD, m='brass')
        # Grips beside the hips, where the opening thighs do not reach
        self.grip, self.bar = np.array([0.272, self.seat - 0.035, z - 0.02]), unit([0, 0.25, 0.97])
        for side in (1, -1):
            grip = (self.grip - w.at) * [side, 1, 1]
            w.tube([(side * 0.12, under - 0.03, -0.12), (side * 0.272, under - 0.03, -0.14), grip - self.bar * 0.09, grip + self.bar * 0.07], 0.0155,
                   m='steel', bend=0.05, ghost=False)
            w.rod(grip - self.bar * 0.066, grip + self.bar * 0.078, 0.0172, 'rubber', ghost=False)
        self.levers(b, under)
        self.weights(w, under - 0.150)

    def levers(self, b, under):
        """Built pointing straight ahead, with the pivots at their origins."""
        face, turn = self.rest_pad(b)
        out, sole, level = turn @ LEFT * self.flank, self.ankle[1] - b.ANKLE, under - 0.085
        self.knee = (face + out * self.pad[0] / 2).round(3)
        # Outside the leg the upright stands behind the pad. Between the legs there is no room for that, so the pad sits on top of it.
        behind = self.flank > 0
        post = np.array([face[0] + self.flank * self.pad[0] * (1.64 if behind else 0.6), 0, self.pad_at[1] + 0.01])
        foot = np.array([0.0, sole - 0.008, self.ankle[2] + 0.07])
        for s, sign in SIDES:
            arm, side, flip = self.gear.group(f'lever{s}'), np.array([sign, 1, 1]), np.diag([sign, 1, 1])
            at = lambda height: (post + UP * height) * side  # noqa: E731,B023
            arm.box(self.pad, (face + out * (self.pad[0] / 2 - 0.006)) * side, flip @ turn @ flip, 'pad', min(0.022, self.pad[0] / 2.1), ghost=False)
            arm.rod(at(sole - 0.03), at(face[1] + (0.05 if behind else -0.04)), 0.018 if behind else 0.0125, 'steel')
            if behind:
                back = face + out * (self.pad[0] - 0.001)
                arm.box((0.010, self.pad[1] - 0.05, self.pad[2] - 0.04), back * side, flip @ turn @ flip, 'steel', 0.004)
                arm.beam(at(face[1]), back * side, 0.05, 0.05, m='steel')
            arm.rod((0, under - 0.135, 0), (0, under - 0.03, 0), 0.034, 'iron')
            pulley(arm, (0, under - 0.150, 0), UP, self.cam / 0.9)
            arm.tube([(0, level, 0), (sign * 0.015, level, 0.16), (sign * post[0], level, 0.30), at(level)], 0.021 if behind else 0.018, 'steel', bend=0.07)
            arm.rod(at(level - 0.032), at(level + 0.032), 0.026 if behind else 0.021, 'iron')
            arm.box((0.122, 0.016, 0.31), foot * side, None, 'iron', 0.006)
            arm.beam(at(sole - 0.028), (foot - UP * 0.022) * side, 0.035, 0.025)

    def weights(self, w, level):
        """The stack behind the backrest. Each lever's wheel winds a cable that runs round a low pulley and draws a hanging block down. The
        stack's own cable loops under that block, so the weights rise twice as far."""
        g, r, small, high, tower = self.gear, 0.045, 0.032, 1.24, self.tower
        info = stack(g, w.go((0, 0, tower)), -FORWARD, high, lifted=6)
        near = tower + 2 * r + small                            # the block hangs here, clear of the plates
        top, anchor = w.go((0, high - 0.10, tower + r)), w.go((0, high - 0.02, near + small))
        pulley(g.world, top, LEFT)
        w.beam((0, high, tower), (0, high, near + small + 0.025), 0.05, 0.05)
        block, self.block = g.group('block'), w.go((0, 0.92, near))
        pulley(block, (0, 0, 0), LEFT, 0.035)
        block.rod((-0.032, -0.075, 0), (0.032, -0.075, 0), 0.007, 'chrome')
        for side in (1, -1):
            w.box((0.006, 0.12, 0.05), (side * 0.016, high - 0.075, tower + r), None, m='steel', r=0.002)
            block.box((0.005, 0.125, 0.045), (side * 0.016, -0.025, 0), None, 'steel', 0.002)
        g.cable(('stack', info['head']), *bend_round(top, -FORWARD, UP, r, 180), *[('block', p) for p in bend_round((0, 0, 0), -FORWARD, -UP, small, 180)], anchor)
        for side in (1, -1):
            # A straight run from the wheel's rim, on the side that winds as the weight is lifted, to the low pulley.
            centre, end = np.array([side * self.hip[0], level, 0]), np.array([side * 0.024, level, near])
            off = np.degrees(np.arccos(self.cam / np.linalg.norm(end - centre)))
            rim = min((ry(a) @ unit(end - centre) for a in (off, -off)), key=lambda p: p[0] * side * self.flank)
            run = unit(end - centre - rim * self.cam)
            low, axle = end - run * r + UP * r, np.cross(UP, run)
            pulley(g.world, w.go(low), axle)
            for edge in (1, -1):
                w.box((0.005, 0.10, 0.05), low - UP * 0.028 + axle * edge * 0.016, np.stack([axle, UP, np.cross(axle, UP)], axis=1), m='steel', r=0.002)
            g.cable(('block', (side * 0.024, -0.075, 0)), *[w.go(p) for p in bend_round(low, run, -UP, r, 90)],
                    *[w.go(p) for p in bend_round(centre, rim, -run, self.cam, 150, 14)])
        w.beam((0, 0.05, near + 0.06), (0, level - 0.055, near + 0.06), 0.07, 0.06)
        w.box((0.17, 0.014, 0.08), (0, level - 0.040, near + 0.055), None, m='frame', r=0.004)

    # ---------------------------------------------------------------- the lifter

    def body(self, b, k):
        """Back flat on the pad. `rock` tips the trunk forward, `curl` rounds it forward, `slump` rolls the hips under and slides them out."""
        pelvis = -self.recline + 0.45 * self.arch + 0.5 * k.rock + 5 * k.curl - 13 * k.slump
        chest = -self.recline - 0.55 * self.arch + k.rock + 38 * k.curl + 1.5 * k.slump
        b.trunk(self.hip * [0, 1, 1] + FORWARD * 0.045 * k.slump, rx(pelvis), rx(chest), head=rx(-3 + 0.5 * k.rock + 38 * k.curl + 3 * k.slump))
        b.blades(retract=3 - 14 * k.curl, raise_=-1 + k.shrug)

    def legs(self, b, angle):
        """Each foot stays on its rest and each knee against its pad, even when the hips have slid."""
        for s, sign in SIDES:
            turn, side = ry(sign * angle), np.array([sign, 1, 1])
            hip, ankle = b.position(f'upperleg01.{s}'), self.hip * side * [1, 0, 1] + turn @ (self.ankle * side)
            lo, hi = -1.5, 1.5
            for _ in range(18):
                mid = (lo + hi) / 2
                pole = turn @ np.array([sign * mid, 1, 0.8])
                lo, hi = (mid, hi) if (two_bone(hip, ankle, b.thigh, b.shank, pole) - ankle) @ turn @ LEFT * sign < 0 else (lo, mid)
            b.leg(s, ankle, turn @ ry(sign * (self.toes - b.foot_yaw)), pole)

    def pose(self, b, u, t, k):
        u = u if k.u is None else k.u
        self.angle = mix(self.first, self.last, u) if k.angle is None else k.angle
        self.body(b, k)
        self.legs(b, self.angle)
        self.hold_on(b, k.flare)
        wound = 0.006 + self.cam * max(np.radians(self.angle - k.get('rest', self.first)) * np.sign(self.last - self.first), 0)
        return {**{f'lever{s}': (self.hip * [sign, 0, 1], ry(sign * self.angle)) for s, sign in SIDES},
                'block': (self.block - UP * wound, UPRIGHT), 'stack': (UP * 2 * wound, UPRIGHT)}

    def hold_on(self, b, flare):
        """Hands on the grips. Each fist is closed once and kept, so the fingers do not twitch when the trunk moves."""
        for s, sign in SIDES:
            b.hold(s, self.grip * [sign, 1, 1], self.bar, None, -LEFT * sign, unit([sign * (0.6 + flare), 0.1, -1]), radius=0.0172, fingers=s not in self.fists)
            hand = b.r(f'wrist.{s}')
            if s not in self.fists:
                self.fists[s] = {n: hand.T @ b.r(n) for n in b.names if n.startswith('finger') and n.endswith(s)}
            for n, turn in self.fists[s].items():
                b.set(n, hand @ turn)

    def measure(self, b, u, t):
        return {'open': self.angle - min(self.first, self.last), 'hip': b.hip_angle('L'), 'knee': b.knee_angle('L'), 'lean': b.lean()}


# How far the weight is up at each second when he lets it fall. It bounces off the stack and he kicks off that bounce.
FALLS = timeline((0, 0), (0.2, 0.04), (1.05, 1), (1.25, 1), (1.38, 0.82), (1.66, -0.02), (1.82, 0.19), (1.96, 0.15), (2.7, 1), (2.9, 1), (3.03, 0.82), (3.31, -0.02),
                 (3.47, 0.17), (3.66, 0.0), (3.8, 0.04), (3.95, 0), (4.2, 0))


class HipAbduction(HipMachine):
    id = 'hip-abduction'
    clock = Rep('lift-first', ready=0.7, first=1.0, hold=0.5, second=2.0)
    numbers = [('{open:max}°', 'each leg opens'), ('{hip:start}°', 'hip bend while you sit'), ('1 s', 'pushing out'), ('2 s', 'returning')]
    show = {'rocking': {'mark': ['spine01']}, 'slamming': {'view': 'quarter', 'mark': HipMachine.knees}, 'half-rep': {'view': 'front', 'mark': HipMachine.knees}}
    in_front = {**HipMachine.in_front, 'slamming': 'Weights slam down'}
    back_faults = {'rocking': 'Back leaves the pad'}
    leg_faults = {'slamming': 'Falls shut', 'half-rep': 'Barely opens'}
    ROCK = timeline((0, 0), (0.3, 0), (0.8, 19), (0.95, 18), (1.32, -1.6), (1.5, 0.4), (1.7, 0), (4.2, 0))
    THROWN = timeline((0, 0), (0.78, 0), (0.98, 0.12), (1.34, 0.9), (1.55, 1), (4.2, 1))
    mistakes = {
        'rocking': lambda u, t, ex: {'rock': float(ex.ROCK(t)), 'shrug': 0.5 * max(float(ex.ROCK(t)), 0), 'flare': 0.05 * max(float(ex.ROCK(t)), 0),
                                     'u': float(ex.THROWN(t)) if t < 2.2 else u},
        'slamming': lambda u, t, ex: {'u': float(FALLS(t))},
        'half-rep': lambda u, t, ex: {'u': 0.15 - 0.15 * np.cos(2 * np.pi * 5 * t / ex.clock.duration),
                                      'shrug': 12 * smooth(t / 0.5) * smooth((ex.clock.duration - t) / 0.5),
                                      'flare': smooth(t / 0.5) * smooth((ex.clock.duration - t) / 0.5)},
    }


class HipAdduction(HipMachine):
    id = 'hip-adduction'
    clock = Rep('lift-first', ready=0.7, first=1.0, hold=0.5, second=2.5)
    flank = -1
    first, last = 46.2, 1.2
    pad, pad_at, roll = np.array([0.036, 0.17, 0.12]), np.array([0.020, 0.395]), 0.0
    numbers = [('{open:max}°', 'each leg opens'), ('1 s', 'squeezing in'), ('2.5 s', 'opening')]
    show = {'too-wide': {'view': 'back', 'mark': HipMachine.knees}, 'flying-open': {'view': 'front', 'mark': HipMachine.knees}, 'hunching': {'mark': ['spine01']}}
    back_faults = {'hunching': 'Back off the pad', 'too-wide': 'Hips slide forward'}
    leg_faults = {'too-wide': 'Too wide', 'flying-open': 'Flies open'}
    # The weight drags the legs on past the stretch, into the next rep.
    WIDE = timeline((-1.0, 25), (-0.5, 35.5), (0, 46.2), (0.45, 61.5), (0.8, 62), (1.85, 1.2), (2.2, 1.2), (3.2, 15), (4.2, 35.5), (4.7, 46.2), (5.15, 61.5))
    mistakes = {
        'too-wide': lambda u, t, ex: {'angle': float(ex.WIDE(t)), 'slump': smooth((float(ex.WIDE(t)) - 36) / 24), 'rest': 63.0},
        'flying-open': lambda u, t, ex: {'u': float(FALLS(t * 4.2 / ex.clock.duration))},
        'hunching': lambda u, t, ex: {'curl': smooth(u / 0.8), 'shrug': 7 * smooth(u / 0.8), 'flare': 1.2 * smooth(u / 0.8)},
    }


class StraightArmPulldown(Exercise):
    """A small hinge held still while both arms sweep the bar from head height to the thighs, like one solid piece."""

    id = 'straight-arm-pulldown'
    clock = Rep('lift-first', ready=0.7, first=1.5, hold=0.5, second=2.5)
    first_view = 'side'
    views = {'quarter': {'azimuth': 60, 'polar': 78}}           # from the side of the column, which would hide him at the usual angle
    include = [[0, 2.10, 0.92]]                                 # the pulley
    apart, pulley_at = 0.20, (2.06, 0.85)                       # hands from the middle; the pulley's height and its distance from the ankles
    high = 141.0                                                # arms above the torso's own line at the start
    defaults = dict(lean=20.0, knee=15.0, elbow=15.0, shrug=0.0, hunch=0.0, back=0.0, u=None)
    numbers = [('{sweep:max}°', 'arm sweep'), ('{elbow:max}°', 'elbow bend, held all rep'), ('{lean:start}°', 'forward lean'), ('2.5 s', 'on the way up')]
    show = {'elbows': {'mark': ['lowerarm01.L']}, 'rock': {'mark': ['spine02']}, 'shrug': {'mark': ['shoulder01.L']}}
    LEAN = timeline((0, 20), (0.5, 20), (1.15, 50), (1.6, 49), (2.2, 30), (2.7, 24), (3.5, 6), (4.2, 7), (5.2, 20))
    BACK = timeline((0, 0), (0.5, 0), (1.15, 0.10), (1.6, 0.10), (2.2, 0.03), (2.7, 0.01), (3.5, -0.03), (4.2, -0.025), (5.2, 0))
    # These two go by progress, not by time.
    BEND, DROP = timeline((0, 15), (0.36, 78), (0.55, 74), (0.85, 32), (1, 15)), timeline((0, 0), (0.36, 0.43), (0.6, 0.68), (0.85, 0.89), (1, 1))
    mistakes = {
        'elbows': lambda u, t, ex: {'elbow': float(ex.BEND(u)), 'u': float(ex.DROP(u))},
        'rock': lambda u, t, ex: {'lean': float(ex.LEAN(t)), 'back': float(ex.BACK(t)), 'knee': 15 + 0.25 * (float(ex.LEAN(t)) - 20)},
        'shrug': lambda u, t, ex: {'shrug': 22 * smooth(t / 0.6) * smooth((ex.clock.duration - t) / 0.6), 'hunch': smooth((u - 0.35) / 0.65)},
    }
    guides = [
        {'t': 'path', 'group': 'bar', 'view': 'side'},
        {'t': 'bones', 'ids': ['upperarm01.*', 'lowerarm01.*', 'wrist.*'], 'both': 1, 'fault': ['elbows']},
        {'t': 'bones', 'ids': ['root', 'spine04', 'spine03', 'spine02', 'spine01', 'neck01'], 'view': 'side', 'fault': ['rock', 'shrug']},
        *({'t': 'tag', 'at': {'bone': 'lowerarm01.*', 'p': [0, -0.12, 0], 'world': 1}, 'text': 'Elbow {elbow}°', 'metric': 'elbow', 'good': [10, 20], 'view': 'side',
           'take': take} for take in ('good', 'elbows')),
        {'t': 'tag', 'at': [0, 0.54, 0.16], 'text': 'Torso {lean}°', 'metric': 'lean', 'good': [17, 24], 'view': 'side'},      # there is room in front of the knees
        {'t': 'tag', 'at': {'bone': 'shoulder01.*', 'p': [0, -0.05, 0.26], 'world': 1}, 'text': '', 'view': 'side', 'wrong': {'shrug': 'Shoulders up'}},
    ]

    def setup(self, b):
        g = self.gear = Gear()
        height, z = self.pulley_at
        self.tower = tower(g, (0, 0, z + 0.13), -FORWARD, height)
        straight_handle(g.group('bar'), 0.28)                       # long enough for the little fingers, which reach 27 cm from the middle
        g.cable(self.tower['out'], ('bar', (0, 0.066, 0)))
        self.hips, self.reach, k = -0.1, 0.62, Values(self.defaults)

        def build(at):
            self.hips = at
            self.stand(b, k)
            return self.sweep(b, 80.0, k), []
        b.balance(build, self.hips, over=-0.015, rounds=8)          # he sits back a little against the pull of the cable
        # How far in front of the line from hip to knee the bar is when it meets the thighs.
        self.stand(b, k)
        shorts, low, far = b.mesh['shorts'], 0.0, 60.0
        front = np.concatenate([b.skinned(b.limb('upperleg01.L', 'upperleg02.L', 'upperleg01.R', 'upperleg02.R')),
                                b.skin(shorts['position'], shorts['index'], shorts['weight'])])
        for _ in range(16):
            bar = self.sweep(b, (low + far) / 2, k)
            low, far = (low, (low + far) / 2) if np.linalg.norm((front - bar)[:, 1:], axis=1).min() > 0.0165 else ((low + far) / 2, far)
        hip, down, ahead = self.thigh(b)
        self.thick = (bar - hip) @ ahead

    @staticmethod
    def thigh(b):
        """The left thigh seen from the side: the hip, the way to the knee, and square to that the way forward."""
        hip, knee = b.position('upperleg01.L') * [0, 1, 1], b.position('lowerleg01.L') * [0, 1, 1]
        return hip, unit(knee - hip), np.cross(unit(knee - hip), LEFT)

    def meet(self, b, k):
        """The swing that brings the bar to the thighs, wherever the trunk has gone."""
        hip, down, ahead = self.thigh(b)
        way = -UP
        for _ in range(3):
            gap = hip + ahead * self.thick - b.blade('L', way) * [0, 1, 1]
            along = gap @ down
            way = unit(gap + down * (np.sqrt(max(along ** 2 - gap @ gap + self.reach ** 2, 0)) - along))
        return k.lean + np.degrees(np.arctan2(way[2], -way[1]))

    def stand(self, b, k):
        feet = {s: b.foot(s, 0.14, 0, toes=6) for s, _ in SIDES}
        b.stand(feet, rx(k.lean + 1), rx(k.lean - 2.7 + 16 * k.hunch), head=rx(k.lean * 0.55 + 10 * k.hunch), knee=k.knee, z=self.hips - k.back)
        b.blades(retract=4 - 17 * k.hunch, raise_=-6 + k.shrug)

    def sweep(self, b, swing, k):
        """Both arms `swing` degrees in front of the torso's line, holding the bar with the elbows bent by `k.elbow`. Returns the middle of the bar."""
        turn, tuck = rx(k.lean - swing), smooth((k.elbow - 15) / 62)
        way, palm, out = turn @ -UP, turn @ -FORWARD, np.array([mix(0.8, 0.35, tuck), 0, -mix(0.5, 1, tuck)])      # bent elbows hang, long arms turn them out
        want = np.sqrt(b.upper ** 2 + b.fore ** 2 + 2 * b.upper * b.fore * np.cos(np.radians(k.elbow)))
        for last in (0, 0, 0, 1):
            bar = b.blade('L', way) * [0, 1, 1] + way * self.reach
            for s, sign in SIDES if last else SIDES[:1]:
                b.hold(s, bar + LEFT * sign * self.apart, LEFT, None, palm, turn @ (out * [sign, 1, 1]), fingers=bool(last))
            self.reach += want - np.linalg.norm(b.position('wrist.L') - b.position('upperarm01.L'))
        return bar

    def pose(self, b, u, t, k):
        self.stand(b, k)
        bar = self.sweep(b, mix(self.high, self.meet(b, k), u if k.u is None else k.u), k)
        turn = pointing(bar, self.tower['out'])
        return {'bar': (bar, turn), **self.pulled(self.tower, bar + turn @ np.array([0, 0.066, 0]))}

    def measure(self, b, u, t):
        upper = b.chest.T @ (b.position('lowerarm01.L') - b.position('upperarm01.L'))
        arm = np.degrees(np.arctan2(upper[2], -upper[1]))
        self.first = arm if u == 0 and not hasattr(self, 'first') else getattr(self, 'first', arm)
        return {'arm': arm, 'sweep': self.first - arm, 'elbow': b.elbow_angle('L'), 'lean': b.lean(), 'knee': b.knee_angle('L')}
