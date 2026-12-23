"""Leg machines and calf raises: a seat, a sled or a step holds the body, and one joint or one straight track does the moving."""
import numpy as np
from scipy.interpolate import PchipInterpolator

from body import FORWARD, LEFT, SIDES, UP, UPRIGHT, mix, smooth
from gear import Gear
from gym import Placed, dumbbell, pulley, stack
from moves.base import on_toes
from rig import axis_angle, rx, ry, two_bone, unit
from studio import Exercise, Rep, Values


def curve(*points):
    """A smooth line through (time, value) points, for mistakes that keep their own time."""
    return PchipInterpolator(*np.array(points, float).T)


def middle(b):
    """The point midway between the hip joints."""
    return (b.position('upperleg01.L') + b.position('upperleg01.R')) / 2


def beside(b, a, c, t, toward, slab=0.03):
    """How far the left leg's own skin stands off the line between two joints, towards a direction."""
    p, q = b.position(f'{a}.L'), b.position(f'{c}.L')
    line = unit(q - p)
    toward = unit(toward - line * (toward @ line))
    leg = b.region('leg', [n for n in b.names if n.endswith('.L') and n.startswith(('upperleg', 'lowerleg', 'foot'))])
    rel = b.skinned(leg) - p - (q - p) * t
    near = (np.abs(rel @ line) < slab) & (np.abs(rel @ np.cross(line, toward)) < slab)
    return (rel[near] @ toward).max()


def touching(pivot, spot, at, out, gap, near):
    """The turn about x, in degrees, that brings `spot` (carried round the pivot) to `gap` from the line through `at` facing `out`."""
    aim = np.degrees(np.arctan2(spot[1] * out[2] - spot[2] * out[1], spot[1] * out[1] + spot[2] * out[2]))
    off = np.degrees(np.arccos(np.clip((gap - (pivot - at) @ out) / np.hypot(*spot[1:]), -1, 1)))
    return min(aim + off, aim - off, key=lambda a: abs((a - near + 180) % 360 - 180))


# ---------------------------------------------------------------- leg press

def foot_on(b, s, spot, ahead, facing, toes):
    """A shoe flat on a sloping surface: `spot` lies under the ankle, `ahead` is where the toes point, turned out by `toes`."""
    sign = 1 if s == 'L' else -1
    level = np.stack([np.cross(facing, ahead), facing, ahead], axis=1)
    turn = level @ ry(sign * (toes - b.foot_yaw))
    return {'ankle': spot + facing * b.ANKLE, 'turn': turn, 'toe': turn, 'ahead': level @ ry(sign * toes) @ FORWARD, 'out': level @ ry(sign * toes) @ LEFT * sign}


def over_toes(b, s, foot, bend, inward):
    """Aim the knee so that it travels over the foot's own line, or `inward` of it, whatever way the surface slopes."""
    hip, ankle = b.position(f'upperleg01.{s}'), foot['ankle']
    line = unit(ankle - hip)
    ahead = unit(foot['ahead'] - line * (foot['ahead'] @ line))
    out = unit(foot['out'] - line * (foot['out'] @ line) - ahead * (foot['out'] @ ahead))
    aim = lambda a: ahead * np.cos(np.radians(a)) + out * np.sin(np.radians(a))  # noqa: E731
    lo, hi = -40.0, 24.0 * smooth(bend / 62)             # a straight leg has no room to steer
    for _ in range(18):
        mid = (lo + hi) / 2
        off = (two_bone(hip, ankle, b.thigh, b.shank, aim(mid)) - ankle) @ foot['out'] + inward
        lo, hi = (mid, hi) if off < 0 else (lo, mid)
    return aim(mid)


def past_straight(b, s, foot, pole, bend):
    """Like leg_to, but by knee bend, so that a knee can also be pushed the wrong way (below 0)."""
    line, k = unit(foot['ankle'] - b.position(f'upperleg01.{s}')), np.radians(bend)
    hinge = unit(np.cross(pole, line))
    up = -axis_angle(hinge, -np.degrees(np.arctan2(b.shank * np.sin(k), b.thigh + b.shank * np.cos(k)))) @ line
    b.leg_by(s, knee=bend, frame=np.stack([hinge, up, np.cross(hinge, up)], axis=1))
    b.set(f'foot.{s}', foot['turn'])
    b.set(f'toe3-1.{s}', foot['toe'])


class LegPress(Exercise):
    """A 45-degree sled: the back pad stays still and the foot plate slides along its rails."""

    id = 'leg-press'
    clock = Rep('lower-first', ready=0.8, first=2.0, hold=0.2, second=1.5, dip=0.3)
    views = {'quarter': {'azimuth': 118, 'polar': 72}, 'front': {'azimuth': 0, 'polar': 54}, 'back': {'azimuth': 180, 'polar': 56}}
    planted = ()
    recline = 30.0          # back pad above the floor
    tip = 12.0              # the foot plate leans this far back from square to the rails, or the ankles could not bend enough for flat heels
    fold = 119.0            # hip bend at the bottom, which settles how high on the plate the feet go
    stance, toes = 0.17, 12
    defaults = dict(straight=5.0, deep=100.0, cave=0.0, curl=0.0, jolt=0.0)
    numbers = [('45°', 'sled angle'), ('{knee:far}°', 'knee bend'), ('{knee:start}°', 'knee bend kept at the top'), ('2 s', 'lowering')]
    show = {'hips': {'mark': ['root']}, 'knees': {'view': 'back', 'mark': ['lowerleg01.L', 'lowerleg01.R']}, 'lock': {'mark': ['lowerleg01.L']}}
    snap = curve((3.0, 100), (3.1, 97), (3.5, 24), (3.65, -5), (3.75, -4), (4.2, -4), (4.5, 5))
    rattle = curve((0, 0), (3.6, 0), (3.7, 0.022), (3.85, 0), (3.95, 0.007), (4.05, 0), (4.5, 0))
    mistakes = {
        'hips': lambda u, t, ex: {'curl': 29 * smooth((u - 0.6) / 0.4), 'deep': 117.0},
        'lock': lambda u, t, ex: {'knee': float(ex.snap(t)), 'jolt': float(ex.rattle(t))} if t > 3.0 else {},
        'knees': lambda u, t, ex: {'cave': 0.115 * smooth((t - 2.95) / 0.4) * (1 - smooth((t - 3.75) / 0.55))},
    }
    guides = [
        {'t': 'bones', 'ids': ['upperleg01.*', 'lowerleg01.*', 'foot.*'], 'both': 1, 'fault': ['knees', 'lock']},
        {'t': 'tag', 'at': 'lowerleg01.*', 'text': 'Knee {knee}°', 'view': 'side', 'wrong': {'lock': 'Knees locked'}},
        {'t': 'tag', 'at': 'root', 'text': 'Hips stay down', 'view': 'side', 'side': -1, 'from': 0.5, 'tone': 'brass', 'wrong': {'hips': 'Hips curl off the seat'}},
        {'t': 'tag', 'at': 'lowerleg01.*', 'text': 'Knees over toes', 'view': 'front', 'from': 0.4, 'tone': 'brass', 'wrong': {'knees': 'Knees inside toes'}},
    ]

    def setup(self, b):
        self.gear = Gear()
        self.rail, plate = rx(-45) @ FORWARD, rx(self.tip - 45)                # the rails run up and away from him
        self.up, self.face = plate @ UP, -plate @ FORWARD                      # along the foot plate, and the way it looks
        self.corner, self.lean = np.array([0, 0.30, 0.0]), rx(self.recline - 90)
        self.grip, self.rod = np.array([0.27, 0.40, 0.186]), unit([0, 0.97, 0.24])
        self.body(b, 0)
        self.hip, self.nape = middle(b), b.position('neck01')
        skull = b.region('skull', ('head',), lambda p, n: (n[:, 2] < -0.6) & (np.abs(p[:, 0]) < 0.05))
        headrest = -b.touch(skull, -self.lean @ FORWARD) - self.corner @ self.lean @ FORWARD - 0.004           # room for his hair
        lo, hi = -0.2, 0.3
        for _ in range(24):
            self.high = (lo + hi) / 2
            self.legs(b, self.defaults['deep'])
            lo, hi = (self.high, hi) if b.hip_angle() < self.fold else (lo, self.high)
        self.top = self.legs(b, self.defaults['straight'])
        self.frame(self.gear.world, headrest)
        self.sled(self.gear.group('sled'))

    def on(self, x, off, s):
        """A point s metres up the rails and `off` above the line from hip to foot."""
        return self.hip + LEFT * x + rx(-45) @ UP * off + self.rail * s

    def frame(self, w, headrest):
        on, end = self.on, 1.50
        back = Placed(w, self.corner, self.lean)
        back.box((0.46, 0.66, 0.08), (0, 0.325, -0.04), m='pad', r=0.028)
        back.box((0.28, 0.19, 0.07), (0, 0.745, headrest - 0.035), m='pad', r=0.028)
        back.beam((0, -0.02, -0.105), (0, 0.84, -0.105), 0.08, 0.05)
        back.beam((0, 0.72, -0.08), (0, 0.80, -0.03), 0.06, 0.03)
        w.box((0.44, 0.08, 0.30), self.corner + rx(-25) @ np.array([0, -0.04, 0.14]), rx(-25), 'pad', 0.028)
        w.beam((0, 0.05, 0.10), self.corner + np.array([0, -0.03, 0.10]), 0.07, 0.07)
        for side in (1, -1):
            x, shaft = side * 0.345, side * 0.39
            top = on(x, -0.36, end)
            w.beam(on(x, -0.36, -0.16), top, 0.06, 0.08)
            w.rod(on(x, -0.30, -0.10), on(x, -0.30, end - 0.02), 0.017, 'chrome')
            for s in (-0.10, end - 0.03):
                w.beam(on(x, -0.33, s), on(x, -0.30, s), 0.045, 0.045, 'steel')
            w.beam((x, 0.03, -0.80), (x, 0.03, top[2] + 0.02), 0.07, 0.05)
            w.beam((x, 0.05, top[2] - 0.03), top - self.rail * 0.03, 0.06, 0.06)
            w.beam((x, 0.05, -0.74), back.go((side * 0.03, 0.66, -0.12)), 0.05, 0.05)
            # The handle beside the hip turns a shaft along the rail. Its brass stop is swung out of the sled's way.
            grip = self.grip * [side, 1, 1]
            w.tube([on(shaft, -0.31, 0.10), on(shaft, -0.31, 0.02), grip - self.rod * 0.13, grip + self.rod * 0.085], 0.0155, 'steel', bend=0.05, ghost=False)
            w.rod(grip - self.rod * 0.062, grip + self.rod * 0.075, 0.0172, 'rubber', ghost=False)
            w.rod(on(shaft, -0.31, 0.08), on(shaft, -0.31, 0.62), 0.009, 'chrome')
            w.beam(on(shaft, -0.31, 0.58), on(shaft + side * 0.06, -0.29, 0.58), 0.03, 0.04, 'brass')
        for z in (-0.77, 0.10, top[2] - 0.01):
            w.beam((-0.345, 0.03, z), (0.345, 0.03, z), 0.07, 0.05)
        w.beam(on(-0.345, -0.36, end - 0.05), on(0.345, -0.36, end - 0.05), 0.06, 0.06)

    def sled(self, g):
        """Foot plate in front, wheels on the rails, and the weights well behind the feet so they never hide them."""
        s0 = (self.top - self.hip) @ self.rail
        on, face = lambda x, off, s: self.on(x, off, s0 + s), np.stack([LEFT, self.up, np.cross(LEFT, self.up)], axis=1)
        g.box((0.62, 0.48, 0.022), self.top + self.up * 0.055 - self.face * 0.011, face, 'iron', 0.008)
        for edge in (-0.19, 0.30):
            g.box((0.62, 0.016, 0.030), self.top + self.up * edge - self.face * 0.009, face, 'steel', 0.004)
        g.beam(on(-0.32, -0.01, 0.27), on(0.32, -0.01, 0.27), 0.06, 0.06)
        for side in (1, -1):
            x = side * 0.345
            g.beam(on(x, -0.245, -0.03), on(x, -0.245, 0.46), 0.05, 0.05)
            g.beam(on(side * 0.29, 0.20, 0.09), on(x, -0.23, 0.44), 0.05, 0.05)
            g.beam(on(side * 0.29, -0.16, -0.01), on(x, -0.245, -0.01), 0.05, 0.05)
            for s in (0.02, 0.41):
                g.rod(on(x - 0.016, -0.262, s), on(x + 0.016, -0.262, s), 0.030, 'plastic')
                g.rod(on(x - 0.034, -0.262, s), on(x + 0.034, -0.262, s), 0.010, 'chrome')
            g.rod(on(side * 0.30, -0.01, 0.27), on(side * 0.60, -0.01, 0.27), 0.025, 'chrome')
            g.plate(on(side * 0.412, -0.01, 0.27), (side, 0, 0))
            g.plate(on(side * 0.466, -0.01, 0.27), (side, 0, 0), face=1, text='20 KG')

    def body(self, b, curl):
        tilt = self.recline - 90
        b.trunk((0, 0.5, 0), rx(tilt - 4 - curl), rx(tilt + 3), head=rx(tilt + 13))      # lower back flat on the pad
        for s, _ in SIDES:
            b.leg_by(s, flex=95, knee=80)
        b.settle()
        if curl:
            b.shift(self.nape - b.position('neck01'))                                     # the shoulders stay put while the hips roll up
        else:
            b.press_onto((self.corner, rx(-25) @ UP, b.seat()), (self.corner + self.lean @ UP * 0.4, self.lean @ FORWARD, b.back()), sink=0.020)

    def legs(self, b, bend, cave=0.0):
        """Slide the foot plate until the knees have this bend. Returns the point on it midway between the ankles."""
        reach = np.sqrt(b.thigh ** 2 + b.shank ** 2 + 2 * b.thigh * b.shank * np.cos(np.radians(bend)))
        base, hip, lo, hi = self.hip + self.up * self.high, b.position('upperleg01.L'), 0.1, 1.5
        for _ in range(30):
            x = (lo + hi) / 2
            short = np.linalg.norm(base + self.rail * x + LEFT * self.stance + self.face * b.ANKLE - hip) < reach
            lo, hi = (x, hi) if short else (lo, x)
        at = base + self.rail * x
        for s, sign in SIDES:
            foot = foot_on(b, s, at + LEFT * sign * self.stance, self.up, self.face, self.toes)
            aim = over_toes(b, s, foot, bend, cave)
            if bend < 1:
                past_straight(b, s, foot, aim, bend)
            else:
                b.leg_to(s, foot, knee=aim)
        return at

    def pose(self, b, u, t, k):
        self.body(b, k.curl)
        at = self.legs(b, k.get('knee', mix(k.straight, k.deep, u)), k.cave) + self.rail * k.jolt
        for s, sign in SIDES:
            b.hold(s, self.grip * [sign, 1, 1], self.rod, None, -LEFT * sign, unit([sign * 0.5, -0.8, -0.3]), radius=0.0172)
        return {'sled': (at - self.top, UPRIGHT)}

    def measure(self, b, u, t):
        return {'knee': b.knee_angle('L'), 'hip': b.hip_angle('L')}


# ---------------------------------------------------------------- levers with a weight stack

CRASH = curve((0, 0), (0.15, 0.03), (0.95, 1), (1.15, 1), (1.3, 0.8), (1.55, -0.02), (1.7, 0.13), (1.82, 0.10), (2.5, 1), (2.7, 1),
              (2.85, 0.8), (3.1, -0.02), (3.25, 0.12), (3.42, 0), (3.55, 0.035), (3.7, 0), (4, 0))


def crash(t, ex):
    """Two reps that let the weight fall in about 0.4 s. It bounces off the stack, and the second rep kicks off that bounce."""
    return float(CRASH(t * 4 / ex.clock.duration))


def pump(t, ex, low, high, beats):
    """Quick half reps between two points of the range, with no pause at either end."""
    return mix(low, high, 0.5 - 0.5 * np.cos(2 * np.pi * beats * t / ex.clock.duration))


def swing(b, s, slope, knee, point=0.0, toes=4.0):
    """A leg in its own upright plane, the way a machine holds it. The thigh rises `slope` degrees from straight ahead."""
    b.leg_by(s, flex=90 + slope, knee=knee, frame=UPRIGHT)
    foot = rx(knee - 90 - slope + point) @ ry((1 if s == 'L' else -1) * (toes - b.foot_yaw))
    b.set(f'foot.{s}', foot)
    b.set(f'toe3-1.{s}', foot)


def weights(g, x, z, axle, cam, under, height):
    """A weight stack at the lifter's right. Its cable goes over a top wheel, round a low one and on to a cam that turns about
    `axle` (height, z) in the plane x + 0.09, wound on from below or from above."""
    w, r = g.world, 0.045
    ahead = FORWARD * np.sign(axle[1] - z)                 # the cam may stand in front of the stack or behind it
    info = stack(g, (x, 0, z), LEFT, height, width=0.36)
    arc = lambda at, u, v, size, a, b: [np.array(at) + size * (u * np.cos(t) + v * np.sin(t)) for t in np.radians(np.linspace(a, b, 8))]  # noqa: E731
    top, low = np.array([x + r, height - 0.10, z]), np.array([x + 2 * r, 0.12, z]) + ahead * r
    pulley(w, top, FORWARD)
    pulley(w, low, LEFT)
    for side in (1, -1):
        w.box((0.05, 0.10, 0.006), top + np.array([0, 0.02, side * 0.022]), None, 'steel', 0.002)
    w.box((0.11, 0.05, 0.03), low - np.array([0.05, 0.035, 0]), None, 'steel', 0.004)
    gap = np.array([abs(axle[1] - low[2]), axle[0] - low[1]])
    leave = np.degrees(np.arctan2(gap[1], gap[0]) - np.arccos((r - (cam if under else -cam)) / np.hypot(*gap)))
    meet = leave if under else leave + 180
    g.cable(('stack', info['head']), *arc(top, LEFT, UP, r, 180, 0), *arc(low, ahead, UP, r, 180, 360 + leave),
            *arc((x + 2 * r, *axle), ahead, UP, cam, meet, meet + (110 if under else -110)), r=0.0034)


class KneeLever(Exercise):
    """A lever turns about the knees with its roller against the shins, and a cam on the same axle winds up the weight stack's cable."""

    planted = ()
    cam, roller, along = 0.115, 0.055, 0.35       # radii, and how far down the shin the roller's centre lies
    front = 1                                     # the roller is on the front of the shins, or behind them (-1)
    show = {'hips': {'mark': ['root']}, 'drop': {'mark': ['foot.L']}, 'short': {'mark': ['lowerleg01.L']}}

    def hang(self, b, z, brace, under, height=1.42):
        """Build the lever round the knees as they are now, its bearing on a brace from (height, z), and the weights beside him at z."""
        g, x = self.gear, -0.53
        w = g.world
        self.pivot = b.position('lowerleg01.L') * [0, 1, 1]
        skin = beside(b, 'lowerleg01', 'foot', self.along / b.shank, rx(self.shin(b)[0]) @ FORWARD * self.front)
        self.spot = np.array([0, -self.along, self.front * (skin + self.roller - 0.012)])
        self.zero = self.angle(b)
        arm, end, side = g.group('lever'), self.spot, LEFT * -0.25
        arm.rod(end - LEFT * 0.205, end + LEFT * 0.205, self.roller, 'pad', round_=True, ghost=False)
        arm.rod(end + side, end + LEFT * 0.222, 0.012, 'chrome')
        arm.rod(end + LEFT * 0.205, end + LEFT * 0.222, 0.022, 'plastic')
        arm.beam(side, side + end * 0.72, 0.045, 0.055)
        arm.beam(side + end * 0.5, side + end, 0.034, 0.042, 'steel')
        arm.rod(side + LEFT * 0.03, LEFT * (x + 0.065), 0.021, 'chrome')
        pulley(arm, LEFT * (x + 0.09), LEFT, self.cam / 0.9)
        weights(g, x, z, self.pivot[1:], self.cam, under, height)
        w.beam((0, 0.035, z), (x, 0.035, z), 0.07, 0.05)
        w.tube([(-0.03, *brace), (-0.335, *brace), (-0.335, *self.pivot[1:])], 0.028, 'frame', bend=0.07)
        w.rod((-0.295, *self.pivot[1:]), (-0.375, *self.pivot[1:]), 0.046, 'frame')

    def lines(self, knee, still, side=1):
        """Guides: the roller's arc, the legs, the knee's number at this offset from the knee, and a cue about what keeps still."""
        return [
            {'t': 'path', 'group': 'lever', 'p': self.spot.round(3).tolist(), 'view': 'side'},
            {'t': 'bones', 'ids': ['upperleg01.*', 'lowerleg01.*', 'foot.*'], 'view': 'side', 'fault': ['short', 'drop', 'fly', 'pad']},
            {'t': 'tag', 'at': {'bone': 'lowerleg01.*', 'p': knee, 'world': 1}, 'text': 'Knee {knee}°', 'view': 'side', 'side': side,
             'wrong': {'drop': 'Falls in 0.4 s', 'fly': 'Up in 0.4 s', 'short': 'Half the range'}},
            {'t': 'tag', 'view': 'side', 'tone': 'brass', **still},
        ]

    def shin(self, b):
        """How far the shins have turned from hanging straight down, and the knee they turn about."""
        knee = b.position('lowerleg01.L') * [0, 1, 1]
        line = b.position('foot.L') * [0, 1, 1] - knee
        return np.degrees(np.arctan2(-line[2], -line[1])) % 360, knee

    def angle(self, b):
        """How the lever must stand for the roller to lie on the shins, even when the knees have drifted off the pivot."""
        turn, knee = self.shin(b)
        return touching(self.pivot, self.spot, knee, rx(turn) @ FORWARD, self.spot[2], turn)

    def lever(self, b):
        angle = self.angle(b)
        wound = abs((angle - self.zero + 180) % 360 - 180)
        return {'lever': (self.pivot, rx(angle)), 'stack': (UP * (0.012 + self.cam * np.radians(wound)), UPRIGHT)}

    def measure(self, b, u, t):
        return {'knee': b.knee_angle('L'), 'hip': b.hip_angle('L')}


class Seated(KneeLever):
    """Sitting against a backrest with the knees on the lever's axle. `slope` raises the front of the seat and the thighs with it."""

    include = [[0, 0.7, -0.74]]          # leaves room behind him for the weight stack
    slope, arch = 0.0, -7.0

    def chair(self, b, under):
        """Seat, backrest and floor frame, with the lever at the knees."""
        w, tilt, lean = self.gear.world, rx(-self.slope), rx(-self.recline)
        base, y = np.array([0, self.seat, -0.10]), self.seat - 0.115
        b.sit(self.seat, back=(base + lean @ np.array([0, 0.36, -0.008]), self.recline), arch=self.arch, seat_tilt=self.slope)
        self.hips = middle(b)
        for s, _ in SIDES:
            swing(b, s, self.slope, self.defaults['low'])
        front = b.position('lowerleg01.L')[2] - 0.13                                  # stops short of the calves, which swing back under it
        w.box((0.42, 0.075, front + 0.09), np.array([0, self.seat, 0]) + tilt @ np.array([0, -0.0375, (front - 0.09) / 2]), tilt, 'pad', 0.03)
        w.box((0.42, 0.68, 0.08), base + lean @ np.array([0, 0.37, -0.04]), lean, 'pad', 0.028)
        w.beam((0, y, -0.16), (0, y, front - 0.12), 0.08, 0.08)
        w.beam((0, y, -0.13), base + lean @ np.array([0, 0.56, -0.115]), 0.07, 0.06)
        w.beam((0, 0.05, 0.02), (0, y, 0.02), 0.09, 0.09)
        w.beam((0, 0.035, -0.46), (0, 0.035, 0.40), 0.08, 0.06)
        for z in (-0.45, 0.38):
            w.beam((-0.27, 0.03, z), (0.27, 0.03, z), 0.07, 0.05)
        self.hang(b, -0.30, (y, front - 0.14), under)

    def body(self, b, move=(0, 0, 0), pelvis=0.0, chest=0.0, head=0.0):
        """Hips back and spine on the pad. Mistakes move the hips, and tip the pelvis, chest or head forward (+) from there."""
        tilt = -self.recline
        b.trunk(self.hips + np.array(move), rx(tilt + self.arch * 0.45 + pelvis), rx(tilt - self.arch * 0.55 + chest), head=rx(tilt * 0.25 + head))
        b.blades(retract=4)


class LegExtension(Seated):
    id = 'leg-extension'
    clock = Rep('lift-first', ready=0.6, first=1.0, hold=0.4, second=2.0)
    seat, recline = 0.60, 20.0
    defaults = dict(low=110.0, high=0.3, rise=0.0)
    numbers = [('{knee:start}°', 'knee bend at the start'), ('{knee:far}°', 'knee bend at the top'), ('20°', 'backrest lean'), ('2 s', 'lowering')]
    mistakes = {
        'hips': lambda u, t, ex: {'rise': smooth(u / 0.35)},
        'drop': lambda u, t, ex: {'u': crash(t, ex)},
        'short': lambda u, t, ex: {'u': pump(t, ex, 40 / 110, 90 / 110, 3)},
    }

    def setup(self, b):
        self.gear = Gear()
        self.chair(b, under=True)
        self.body(b)
        self.grip, self.rod = b.position('upperarm01.L') * [0, 1, 1] + np.array([0.27, -0.530, 0.236]), unit([0, 0.4, 0.92])
        w, y = self.gear.world, self.seat - 0.115
        for side in (1, -1):
            grip = self.grip * [side, 1, 1]
            w.tube([(side * 0.03, y, 0.04), (side * 0.27, y, 0.02), grip - self.rod * 0.10, grip + self.rod * 0.085], 0.0155, 'steel', bend=0.045, ghost=False)
            w.rod(grip - self.rod * 0.065, grip + self.rod * 0.078, 0.0172, 'rubber', ghost=False)
        self.guides = self.lines([0, 0.13, 0], {'at': 'root', 'text': 'Hips stay down', 'side': -1, 'wrong': {'hips': 'Hips lift off'}})

    def pose(self, b, u, t, k):
        u = k.get('u', u)
        self.body(b, np.array([0, 0.050, 0.035]) * k.rise, pelvis=9 * k.rise, chest=-8 * k.rise)
        for s, sign in SIDES:
            swing(b, s, 0, mix(k.low, k.high, u))
            b.hold(s, self.grip * [sign, 1, 1], self.rod, None, -LEFT * sign, unit([sign * 0.6, 0.1, -1]), radius=0.0172)
        return self.lever(b)


class SeatedLegCurl(Seated):
    """Legs out in front, a roller behind the ankles, and a pad that clamps the thighs down."""

    id = 'seated-leg-curl'
    clock = Rep('lift-first', ready=0.7, first=1.5, hold=0.3, second=2.0)
    seat, recline, slope, arch = 0.66, 3.0, 4.0, -3.0
    front = -1
    defaults = dict(low=5.0, high=105.0, loose=0.0, slide=0.0, rock=0.0)
    numbers = [('{hip:max}°', 'hip bend, kept still'), ('{knee:far}°', 'knee bend'), ('2 s', 'return')]
    show = {'pad': {'mark': ['lowerleg01.L']}, 'rock': {'mark': ['spine01']}, 'fly': {'mark': ['foot.L']}}
    mistakes = {
        'pad': lambda u, t, ex: {'loose': 1.0, 'slide': smooth(u / 0.4)},
        'rock': lambda u, t, ex: {'rock': smooth((t - 0.5) / 0.4) * (1 - smooth((t - 2.7) / 0.7))},
        'fly': lambda u, t, ex: {'u': crash(t, ex), 'low': 5 - 7 * smooth(t / 0.5) * smooth((4.5 - t) / 0.4)},
    }

    def setup(self, b):
        g = self.gear = Gear()
        self.chair(b, under=False)
        # The thigh pad lies just above the knees. It hangs from a sliding post on the far side and carries a T-shaped handle.
        knee, turn = self.pivot, rx(13)
        skin = knee - rx(-self.slope) @ FORWARD * 0.122 + UP * beside(b, 'upperleg01', 'lowerleg01', 0.72, UP)
        clamp, pad, over = g.group('clamp'), skin + turn @ UP * 0.018, skin + turn @ UP * 0.060
        self.bar = knee + np.array([0, 0.150, -0.005])
        clamp.box((0.40, 0.062, 0.135), pad, turn, 'pad', 0.03, ghost=False)
        clamp.beam(over - LEFT * 0.325, over + LEFT * 0.17, 0.05, 0.034)
        clamp.beam(over + np.array([-0.305, 0.014, 0]), over + np.array([-0.305, -0.24, 0]), 0.032, 0.032, 'steel')
        clamp.beam(over, self.bar, 0.032, 0.028, 'steel')
        clamp.rod(self.bar - LEFT * 0.242, self.bar + LEFT * 0.242, 0.0155, 'steel', ghost=False)
        for side in (1, -1):
            clamp.rod(self.bar + LEFT * side * 0.110, self.bar + LEFT * side * 0.235, 0.0172, 'rubber', ghost=False)
        post = np.array([-0.305, self.seat - 0.115, over[2]])
        g.world.beam(post, post + UP * (over[1] - post[1] - 0.10), 0.046, 0.046)
        self.guides = self.lines([0, 0.29, 0.04], {'at': 'spine03', 'text': 'Back on the pad', 'side': -1, 'wrong': {'pad': 'Hips slide out', 'rock': 'Body rocking'}})

    def pose(self, b, u, t, k):
        u, lift = k.get('u', u), UP * 0.045 * k.loose
        self.body(b, FORWARD * 0.045 * k.slide, pelvis=6 * k.rock - 17 * k.slide, chest=22 * k.rock + 3 * k.slide, head=30 * k.rock + 4 * k.slide)
        for s, sign in SIDES:
            swing(b, s, self.slope + 6 * k.slide, mix(k.low, k.high, u))
            b.hold(s, self.bar + lift + LEFT * sign * 0.170, LEFT, None, -UP, unit([sign * 0.3, -0.8, -0.5]), radius=0.0172)
        return {'clamp': (lift, UPRIGHT), **self.lever(b)}


class LegCurl(KneeLever):
    """Face down on a bench that peaks under the hips, head towards +z, so the shins swing up and over."""

    id = 'leg-curl'
    clock = Rep('lift-first', ready=0.7, first=1.5, hold=0.3, second=2.0)
    views = {'front': {'azimuth': 180, 'polar': 14}, 'quarter': {'azimuth': 130, 'polar': 66}, 'side': {'azimuth': 90, 'polar': 84}, 'back': {'azimuth': 180, 'polar': 64}}
    labels = {'front': 'Top', 'back': 'Feet end'}
    front = -1
    slope, peak = 15.0, 0.70
    defaults = dict(low=5.0, high=115.0, rise=0.0)
    numbers = [('{knee:far}°', 'knee bend at the top'), ('{knee:start}°', 'knee bend kept at the bottom'), ('2 s', 'lowering')]
    mistakes = {
        'hips': lambda u, t, ex: {'rise': smooth((u - 0.3) / 0.6)},
        'drop': lambda u, t, ex: {'u': crash(t, ex)},
        'short': lambda u, t, ex: {'u': pump(t, ex, 25 / 110, 70 / 110, 4)},
    }

    def setup(self, b):
        g = self.gear = Gear()
        w = g.world
        self.chest, self.thighs = Placed(w, (0, self.peak, 0), rx(self.slope)), Placed(w, (0, self.peak, 0), rx(-self.slope))
        self.body(b, 0, self.defaults['low'])
        self.nape, self.knee = b.position('neck01'), b.position('lowerleg01.L')
        edge = np.linalg.norm(self.knee * [0, 1, 1] - UP * self.peak) - 0.07                         # the kneecaps hang just past it
        self.chest.box((0.30, 0.07, 0.54), (0, -0.035, 0.27), m='pad', r=0.03)
        self.thighs.box((0.40, 0.07, edge), (0, -0.035, -edge / 2), m='pad', r=0.03)
        self.chest.beam((0, -0.092, -0.01), (0, -0.092, 0.48), 0.08, 0.045)
        self.thighs.beam((0, -0.092, 0.01), (0, -0.092, 0.05 - edge), 0.08, 0.045)
        # Upright grips on a crossbar under the head end
        self.grip = b.position('upperarm01.L') * [0, 1, 1] + np.array([0.24, -0.27, 0.405])
        reach, low = self.grip[2], self.grip[1] - 0.12
        w.beam((0, 0.05, reach), (0, low, reach), 0.06, 0.06)
        w.tube([(x * 0.24, y, reach) for x, y in ((-1, low + 0.21), (-1, low), (1, low), (1, low + 0.21))], 0.0155, 'steel', bend=0.05, ghost=False)
        for side in (1, -1):
            w.rod(self.grip * [side, 1, 1] - UP * 0.062, self.grip * [side, 1, 1] + UP * 0.08, 0.0172, 'rubber', ghost=False)
        w.beam((0, 0.05, 0.36), self.chest.go((0, -0.10, 0.37)), 0.08, 0.08)
        w.beam((0, 0.05, -0.16), self.thighs.go((0, -0.10, -0.165)), 0.08, 0.08)
        w.beam((0, 0.035, -0.40), (0, 0.035, reach + 0.04), 0.08, 0.06)
        for z in (-0.38, reach + 0.02):
            w.beam((-0.28, 0.03, z), (0.28, 0.03, z), 0.07, 0.05)
        self.hang(b, 0.36, (self.knee[1] - 0.19, -0.17), under=True, height=1.25)
        still = {'at': {'bone': 'root', 'p': [0, 0.20, 0.10], 'world': 1}, 'text': 'Hips stay down', 'wrong': {'hips': 'Hips lift off'}}
        self.guides = self.lines([0, -0.28, 0], still, side=-1)

    def body(self, b, rise, knee):
        """`rise` lifts the hips off the bench with the shoulders and knees still on it."""
        tilt, slope = 90 + self.slope, self.slope
        b.trunk((0, 1, 0), rx(tilt + 21 * rise), rx(tilt + 3 * rise), head=rx(tilt - 8))
        if rise:
            b.shift(self.nape - b.position('neck01'))
            slope = np.degrees(np.arcsin((middle(b)[1] - self.knee[1] - 0.012 * rise) / b.thigh))
        for s, _ in SIDES:
            swing(b, s, slope - 180, knee, point=10)
        if not rise:
            lap = b.region('lap', ('upperleg01.L', 'upperleg02.L', 'upperleg01.R', 'upperleg02.R'), lambda p, n: n[:, 2] > 0.5)
            b.press_onto((self.chest.at, self.chest.R @ UP, b.front()), (self.thighs.at, self.thighs.R @ UP, lap), sink=0.018)
        b.blades(retract=-4, raise_=4)

    def pose(self, b, u, t, k):
        self.body(b, k.rise, mix(k.low, k.high, k.get('u', u)))
        for s, sign in SIDES:
            b.hold(s, self.grip * [sign, 1, 1], UP, None, -LEFT * sign, unit([sign * 0.5, -1, -0.1]), radius=0.0172)
        return self.lever(b)


# ---------------------------------------------------------------- calves

class Calves(Exercise):
    """The balls of the feet stay on an edge while the heels swing from below it to high above it."""

    clock = Rep('lift-first', ready=1.0, first=1.2, hold=0.8, second=2.5)
    planted = ('toe3-1.L', 'toe3-1.R')
    numbers = [('{bend:start}°', 'ankle bend in the stretch'), ('{point:far}°', 'feet pointed at the top'), ('2.5 s', 'lowering')]
    show = {'bounce': {'mark': ['foot.L']}, 'short': {'mark': ['foot.L']}}
    mistakes = {'bounce': lambda u, t, ex: {'u': 0.3 * abs(np.sin(np.pi * 7 * t / 5.5))}, 'short': lambda u, t, ex: ex.cut}

    def feet(self, b, k, u):
        return {s: on_toes(b, s, self.apart, self.ball, self.level, mix(k.low, k.high, u)) for s, _ in SIDES}

    def lines(self, cue):
        """Guides: the height of the edge, the legs, how far the heels are from the edge, and one more cue."""
        return [
            {'t': 'line', 'a': [0.15, self.level, self.ball], 'b': [0.15, self.level, self.ball - 0.36], 'view': 'side'},
            {'t': 'bones', 'ids': ['upperleg01.*', 'lowerleg01.*', 'foot.*', 'toe3-1.*'], 'view': 'side', 'fault': ['bounce', 'short', 'knees']},
            {'t': 'tag', 'at': {'bone': 'foot.*', 'p': [0, -0.15, -0.04], 'world': 1}, 'text': 'Ankle bent {bend}°', 'view': 'side', 'side': -1, 'to': 0.3,
             'wrong': {'short': 'Heels stop level', 'bounce': 'No pause'}},
            {'t': 'tag', 'at': 'foot.*', 'text': 'Feet pointed {point}°', 'view': 'side', 'side': -1, 'from': 0.7,
             'wrong': {'short': 'Stops halfway up', 'bounce': 'No pause'}},
            {'t': 'tag', 'view': 'side', 'tone': 'brass', **cue},
        ]

    def measure(self, b, u, t):
        """The ankle's angle is 0 when the foot is square to the shin."""
        ankle, flat = b.position('foot.L'), b.ball
        ball, shin = b.position('toe3-1.L') - ankle, b.position('lowerleg01.L') - ankle
        angle = np.degrees(np.arctan2(-ball[1], ball[2]) - np.arctan2(-flat[1], np.hypot(flat[0], flat[2])) - np.arctan2(shin[2], shin[1]))
        return {'bend': max(-angle, 0), 'point': max(angle, 0), 'knee': b.knee_angle('L'), 'hip': b.hip_angle('L')}


class CalfRaise(Calves):
    """Standing on a step with the body in one line and a dumbbell in each hand."""

    id = 'calf-raise'
    views = {'quarter': {'azimuth': 134, 'polar': 80}}       # from behind, where the heels and calves are
    level, ball, apart = 0.15, 0.0, 0.085
    include = [[x, 0, z] for x in (0.31, -0.31) for z in (0.33, -0.1)]
    defaults = dict(low=-11.6, high=36.3, knee=3.0, shake=0.0)      # slope of the feet: the lean of the shins adds the rest of the ankles' 20° and 30°
    cut = dict(low=2.0, high=26.0)
    numbers = [*Calves.numbers, ('1 s', 'pause in the stretch')]
    show = {**Calves.show, 'knees': {'mark': ['lowerleg01.L']}}
    dip = curve((0, 0), (0.3, 0), (1.0, 1), (1.7, 0), (4.6, 0), (5.1, 0.7), (5.5, 0))
    mistakes = {
        'bounce': lambda u, t, ex: {**Calves.mistakes['bounce'](u, t, ex), 'shake': 5 * np.sin(2 * np.pi * 7 * t / 5.5)},
        'short': Calves.mistakes['short'],
        'knees': lambda u, t, ex: {'u': ex.clock.u(t - 0.35) if t < 3 else u, 'knee': 3 + 25 * float(ex.dip(t))},
    }

    def setup(self, b):
        g = self.gear = Gear()
        for s, _ in SIDES:
            dumbbell(g.group(f'bell{s}'), 14)
        w, edge = g.world, self.ball - 0.028                # the edge lies just behind the balls of the feet
        w.box((0.62, self.level, 0.36), (0, self.level / 2, edge + 0.18), None, 'wood', 0.008)
        w.box((0.622, 0.034, 0.05), (0, self.level - 0.0165, edge + 0.0235), None, 'rubber', 0.008)
        for side in (1, -1):
            w.box((0.004, 0.028, 0.11), (side * 0.3095, self.level * 0.55, edge + 0.20), None, 'iron', 0.0019)
        self.hips = 0.0
        self.guides = self.lines({'at': 'lowerleg01.*', 'text': 'Knees straight', 'wrong': {'knees': 'Knees bend'}})

    def pose(self, b, u, t, k):
        u = k.get('u', u)
        feet, lean = self.feet(b, k, u), rx(mix(3.5, 1, u))

        def build(z):
            b.stand(feet, lean, lean, head=UPRIGHT, knee=k.knee, z=z)
            b.blades(retract=5, raise_=-2)
            places = {}
            for s, _ in SIDES:
                at, _, turn = b.bend(s, b.way(s, 0.19, -1, 0.02 + np.radians(k.shake), frame=UPRIGHT), FORWARD, 6, turn=0, radius=0.0165)
                places[f'bell{s}'] = (at, turn)
            return places, [(14.0, at) for at, _ in places.values()]
        places = b.balance(build, self.hips, over=mix(-0.018, 0.002, u), rounds=6)       # the weight moves from the edge to the balls of the feet
        self.hips = b.position('upperleg01.L')[2]
        return places


class SeatedCalfRaise(Calves):
    """A padded roll on the lower thighs, on a loaded arm that turns about a post in front."""

    id = 'seated-calf-raise'
    views = {'quarter': {'azimuth': 126, 'polar': 74}}       # from behind, clear of the plates
    level, ball, apart, seat = 0.17, 0.545, 0.12, 0.655
    pivot, roll = np.array([0, 0.85, 1.02]), 0.056
    include = [[0, 0.5, 1.12], [0, 0.5, -0.74]]
    defaults = dict(low=-14.5, high=29.2, rock=0.0, heave=0.0)
    cut = dict(low=0.0, high=14.0)
    numbers = [('{knee:start}°', 'knee bend'), *Calves.numbers]
    show = {**Calves.show, 'pull': {'mark': ['spine01']}}
    mistakes = {
        **Calves.mistakes,
        'pull': lambda u, t, ex: {'u': ex.clock.u(t - 0.3) if t < 3 else u, 'rock': smooth((t - 0.7) / 0.7) * (1 - smooth((t - 3.2) / 1.6)),
                                  'heave': smooth((t - 0.8) / 0.4) * (1 - smooth((t - 1.5) / 0.6))},
    }

    def setup(self, b):
        g = self.gear = Gear()
        b.sit(self.seat, lean=2, arch=6)
        self.hips = middle(b)
        self.gap = 0.0
        at, out = self.thighs(b, Values(self.defaults), 0)
        self.gap = beside(b, 'upperleg01', 'lowerleg01', 0.86, UP) + self.roll - 0.014
        self.spot = at + np.cross(LEFT, out) * 0.86 * b.thigh + out * self.gap - self.pivot
        self.bar = self.spot + UP * 0.108
        self.arm(g.group('arm'))
        self.frame(g.world)
        self.guides = self.lines({'at': 'spine01', 'text': 'Sit still', 'side': -1, 'wrong': {'pull': 'Rocks back'}})

    def arm(self, g):
        """The roll, the bail over it that doubles as a handle, and the beam to the post with the plates on it."""
        end, cross, horn = self.spot, LEFT * 0.262, self.bar * 0.42
        g.rod(end - LEFT * 0.24, end + LEFT * 0.24, self.roll, 'pad', round_=True, ghost=False)
        g.rod(end - cross, end + cross, 0.011, 'chrome')
        g.tube([end - cross, self.bar - cross, self.bar + cross, end + cross], 0.0155, 'steel', bend=0.035, ghost=False)
        g.beam(self.bar + FORWARD * 0.005, FORWARD * 0.03, 0.055, 0.07)
        g.rod(horn - LEFT * 0.27, horn + LEFT * 0.27, 0.025, 'chrome')
        for side in (LEFT, -LEFT):
            g.rod(self.bar + side * 0.105, self.bar + side * 0.222, 0.0172, 'rubber', ghost=False)
            g.rod(horn + side * 0.028, horn + side * 0.115, 0.034, 'frame')
            g.plate(horn + side * 0.143, side, t=0.052, face=1, text='20 KG')

    def frame(self, w):
        _, y, z = self.pivot
        bar = self.ball + 0.037
        w.beam((0, 0.05, z + 0.045), (0, y - 0.06, z + 0.045), 0.08, 0.08)
        w.rod((-0.07, y, z), (0.07, y, z), 0.019, 'chrome')
        # Safety catch, swung aside
        w.tube([(-0.03, y - 0.22, z + 0.03), (-0.084, y - 0.22, z - 0.01), (-0.084, y - 0.08, z - 0.22)], 0.011, 'frame', bend=0.03)
        w.rod((-0.084, y - 0.13, z - 0.145), (-0.084, y - 0.073, z - 0.23), 0.017, 'rubber')
        w.box((0.42, 0.07, 0.34), (0, self.seat - 0.035, 0.01), None, 'pad', 0.028)
        w.box((0.22, 0.012, 0.22), (0, self.seat - 0.075, 0.0), None, 'frame', 0.004)
        w.beam((0, 0.05, 0.0), (0, self.seat - 0.07, 0.0), 0.09, 0.09)
        w.beam((0, 0.035, -0.30), (0, 0.035, z + 0.10), 0.08, 0.06)
        for at, wide in ((-0.28, 0.27), (bar, 0.23), (z + 0.08, 0.30)):
            w.beam((-wide, 0.03, at), (wide, 0.03, at), 0.07, 0.05)
        w.box((0.52, 0.05, 0.13), (0, self.level - 0.025, bar), None, 'rubber', 0.012)
        for side in (1, -1):
            w.box((0.012, 0.16, 0.10), (side * 0.046, y - 0.03, z + 0.02), None, 'steel', 0.004)
            w.beam((side * 0.20, 0.05, bar), (side * 0.20, self.level - 0.045, bar), 0.06, 0.06)

    def thighs(self, b, k, u):
        """Trunk and legs. Returns a point on the line of the thighs and the way their upper side faces."""
        b.trunk(self.hips, rx(4.7 - 10 * k.rock), rx(-1.3 - 18 * k.rock), head=rx(-8 * k.rock))
        for s, foot in self.feet(b, k, u).items():
            b.leg_to(s, foot, knee=unit([0, 1, 0.6]))
        hip = self.hips * [0, 1, 1]
        return hip, unit(np.cross(b.position('lowerleg01.L') * [0, 1, 1] - hip, LEFT))

    def pose(self, b, u, t, k):
        at, out = self.thighs(b, k, k.get('u', u))
        b.blades(raise_=9 * k.heave)
        turn = rx(touching(self.pivot, self.spot, at, out, self.gap + 0.035 * k.heave, 0))
        for s, sign in SIDES:
            b.hold(s, self.pivot + turn @ (self.bar + LEFT * sign * 0.165), LEFT, None, -UP, unit([sign * (0.3 + 0.5 * k.rock), -0.8, -0.5]), radius=0.0172)
        return {'arm': (self.pivot, turn)}
