"""Cardio machines. Every movement repeats, and the feet stay with the part of the machine that carries them."""
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import fsolve

from body import FORWARD, LEFT, SIDES, UP, UPRIGHT, mix, smooth
from gear import Gear, turn_to, vec
from gym import Placed
from rig import axis_angle, rx, ry, rz, unit
from studio import Cycle, Exercise, Values


def loop(*points):
    """A smooth curve that repeats every 1, through (phase, value) points in order."""
    x, y = np.array(points, float).T
    return CubicSpline([*x, x[0] + 1], [*y, y[0]], bc_type='periodic')


def curve(at, values):
    """A steady curve through points that never overshoots, flat where neighbouring points are level."""
    return PchipInterpolator(at, values)


def wave(p, peak=0.0):
    """One even swing per cycle: 1 at `peak`, -1 half a cycle later."""
    return np.cos(2 * np.pi * (p - peak))


# ---------------------------------------------------------------- treadmill

BELT = (-0.86, 0.72)      # back and front end of the belt, from under the hips
PATTERN = 0.45            # the belt's printed marks repeat this often, in metres


def treadmill(g, speed, incline=0.0, top=0.17):
    """A running belt between two foot rails, with a motor hood, uprights, handrails and a console.

    The hips stay above the deck's origin. Returns the deck's frame, origin and rotation, and the middle of the front rail.
    """
    w = g.world
    D = rx(-incline)
    deck = Placed(w, (0, top, 0), D)
    back, front = BELT
    middle, length = (back + front) / 2, front - back
    g.belts.append({'s': [0.50, 0.056, round(length, 3)], 'p': deck.go((0, -0.028, middle)).round(5).tolist(), 'R': D.T.reshape(-1).round(6).tolist(),
                    'v': -round(speed, 6)})
    deck.box((0.50, 0.030, length - 0.16), (0, -0.075, middle), None, m='iron', r=0.006)
    for side in (1, -1):
        deck.box((0.088, 0.066, length + 0.03), (side * 0.298, -0.021, middle), None, m='plastic', r=0.016)
        deck.box((0.058, 0.004, length - 0.14), (side * 0.298, 0.0125, middle), None, m='rubber', r=0.0019)
        deck.box((0.006, 0.014, length - 0.10), (side * 0.3425, -0.018, middle), None, m='brass', r=0.0025)
        deck.beam((side * 0.298, -0.082, back + 0.03), (side * 0.298, -0.082, front + 0.30), 0.06, 0.06)
        # The frame stays level on the floor while the deck tilts about its back end.
        foot = deck.go((side * 0.298, -0.10, back + 0.10))
        w.box((0.07, max(foot[1], 0.02), 0.10), (foot[0], foot[1] / 2, foot[2]), None, 'rubber', 0.012)
    deck.box((0.69, 0.150, 0.36), (0, -0.010, front + 0.205), None, m='plastic', r=0.05)
    deck.box((0.50, 0.005, 0.20), (0, 0.0655, front + 0.205), None, m='iron', r=0.002)
    ahead, high = 0.78, top + 1.16
    for side in (1, -1):
        x = side * 0.395
        w.beam((side * 0.298, 0.05, ahead + 0.30), deck.go((side * 0.298, -0.10, front - 0.06)), 0.045, 0.05)       # lifts the front
        w.beam((x, 0.030, ahead - 0.42), (x, 0.030, ahead + 0.34), 0.07, 0.05)
        w.beam((x, 0.03, ahead + 0.10), (x * 0.93, high, ahead - 0.10), 0.055, 0.10)
        w.tube([(x * 0.94, high - 0.15, ahead - 0.08), (x * 0.97, high - 0.17, ahead - 0.30), (x * 0.99, high - 0.205, ahead - 0.60)], 0.0175, 'rubber', bend=0.08)
        w.rod((x * 0.99, high - 0.205, ahead - 0.60), (x * 0.992, high - 0.2065, ahead - 0.612), 0.0195, 'brass')
    w.beam((-0.395, 0.030, ahead + 0.30), (0.395, 0.030, ahead + 0.30), 0.06, 0.05)
    # Console: a tilted screen above a cross rail
    tilt = rx(32)
    face = Placed(w, (0, high + 0.045, ahead - 0.075), tilt)
    face.box((0.79, 0.235, 0.055), (0, 0, 0), None, m='plastic', r=0.024)
    face.box((0.36, 0.165, 0.006), (0, 0.010, -0.0275), None, m='screen', r=0.0028)
    for i, tall in enumerate((0.028, 0.040, 0.056, 0.072, 0.056, 0.078, 0.062, 0.044, 0.030)):
        face.box((0.018, tall, 0.004), ((i - 4) * 0.030, -0.045 + tall / 2, -0.030), None, m='brass', r=0.0018)
    for side in (1, -1):
        for i in range(3):
            face.rod((side * 0.255, 0.050 - i * 0.046, -0.026), (side * 0.255, 0.050 - i * 0.046, -0.032), 0.014, 'steel')
    rail = vec((0, high - 0.135, ahead - 0.24))
    w.tube([(-0.37, high - 0.13, ahead - 0.10), (-0.33, rail[1], rail[2]), (0.33, rail[1], rail[2]), (0.37, high - 0.13, ahead - 0.10)], 0.0165, 'rubber', bend=0.06)
    return vec((0, top, 0)), D, rail


# ---------------------------------------------------------------- running and walking

# The shoe's pivots beside the ankle's foot point, as (forward, up): back of the heel, ball, tip of the toes.
HEEL, BALL, TIP = (-0.050, 0.004), (0.1455, 0.0454), (0.190, 0.004)


class Gait(Exercise):
    """Running and walking. A planted foot rides back with the belt exactly; between steps the leg swings by joint angles.

    Phase 0 is the left foot landing, because the left leg is the near one in the usual views. The right leg does the
    same half a stride later.
    """

    fps = 30
    planted = ()
    incline, top = 0.0, 0.17

    def setup(self, b):
        self.gear = Gear()
        self.origin, self.deck, self.rail = treadmill(self.gear, self.speed, self.incline, self.top)
        self.known = {}
        self.include = [(0.4, self.top + 1.30, 0.72), (-0.4, self.top + 1.30, 0.72), (0.36, 0, 1.13), (-0.36, 0, 1.13), (0.34, 0, -0.88), (-0.34, 0, -0.88)]
        # The sole's outline as (forward, up) from the point under the ankle: the stiff part, then the toes.
        shoe = b.mesh['shoes']['position']
        sole = (shoe[(shoe[:, 0] > 0) & (shoe[:, 1] < 0.03)] - b['foot.L'] * [1, 0, 1]) @ ry(b.foot_yaw)
        self.sole = [sole[part][:, [2, 1]] for part in (sole[:, 2] < BALL[0], sole[:, 2] >= BALL[0])]

    # The trunk

    def carriage(self, p, k):
        """Hips, pelvis, chest and head at phase p."""
        over = wave(p, k.down / 2)                    # 1 over the left foot, -1 over the right
        hips = np.array([k.sway * over, self.top + k.height + float(k.bounce(2 * p)), k.sit])
        pelvis = ry(-k.hip_turn * wave(p, k.hip_lead)) @ rz(k.drop * over) @ rx(k.lean + k.tuck)
        chest = ry(k.turn * wave(p)) @ rz(-0.5 * k.drop * over) @ rx(k.lean + k.curl)
        return hips, pelvis, chest, rx(k.nod)

    # The legs

    def planted_foot(self, b, s, q, k):
        """The shoe on the belt: heel first, then flat, then up on the ball of the foot. Its lowest point always touches."""
        sign = 1 if s == 'L' else -1
        flat = b.foot(s, k.track, k.reach - self.speed * k.period * q, toes=k.toes)
        ahead, side = flat['ahead'], np.cross(UP, flat['ahead'])
        spot = lambda at: flat['ankle'] + ahead * at[0] + UP * (at[1] - b.ANKLE)  # noqa: E731
        heel = float(k.roll(q / k.down))
        bend = max(heel - 40, 0) * 0.8 if heel > 0 else heel
        tip, curl = axis_angle(side, heel), axis_angle(side, bend)
        if heel < 0:
            ball = spot(HEEL) + tip @ (spot(BALL) - spot(HEEL))
        else:
            ball = spot(TIP) + curl @ (spot(BALL) - spot(TIP))
        ankle = ball + tip @ (flat['ankle'] - spot(BALL))
        low = min((ball[1] + (part[:, 1] - BALL[1]) * np.cos(np.radians(a)) - (part[:, 0] - BALL[0]) * np.sin(np.radians(a))).min()
                  for part, a in zip(self.sole, (heel, bend)))
        D = self.deck
        return {'ankle': self.origin + D @ (ankle - UP * low), 'turn': D @ tip @ flat['turn'], 'toe': D @ curl @ flat['toe'], 'ahead': ahead, 'sign': sign}

    def hip(self, b, s, p, k):
        hips, pelvis, _, _ = self.carriage(p, k)
        return hips + pelvis @ (b[f'upperleg01.{s}'] - (b['upperleg01.L'] + b['upperleg01.R']) / 2)

    def angles(self, b, q, k):
        """Thigh, knee and ankle of the planted left leg. The thigh and ankle are as seen from the side."""
        line = self.planted_foot(b, 'L', q, k)['ankle'] - self.hip(b, 'L', q, k)
        span = np.linalg.norm(line)
        knee = np.arccos(np.clip((span ** 2 - b.thigh ** 2 - b.shank ** 2) / (2 * b.thigh * b.shank), -1, 1))
        thigh = np.arctan2(line[2], -line[1]) + np.arcsin(b.shank * np.sin(knee) / span)
        return np.degrees([thigh, knee, knee - thigh]) - [0, 0, float(k.roll(q / k.down)) - self.incline]

    def swing(self, b, k):
        """Thigh, knee and ankle through the air, joined smoothly to the way the foot leaves the belt and lands on it."""
        key = tuple(id(v) if callable(v) else v for v in k.values())
        if key not in self.known:
            off, on = self.angles(b, k.down, k), self.angles(b, 0.0, k)
            rate = (off - self.angles(b, k.down - 0.01, k)) / 0.01
            q, *rows = zip(*k.air)
            self.known[key] = CubicSpline([k.down, *q, 1.0], np.vstack([off, np.array(rows).T, on]), bc_type=((1, rate), (1, np.array(k.land))))
        return self.known[key]

    def flying_foot(self, b, s, q, k):
        """The swinging leg: the ankle from the joint angles, the toes straightening after they leave the belt."""
        sign = 1 if s == 'L' else -1
        thigh, knee, ankle = np.radians(self.swing(b, k)(q))
        hip = self.hip(b, s, (q + (0.0 if s == 'L' else 0.5)) % 1, k)
        across = sign * (k.track + k.wide * np.sin(np.pi * (q - k.down) / (1 - k.down)) ** 2) - hip[0]
        span = np.sqrt(b.thigh ** 2 + b.shank ** 2 + 2 * b.thigh * b.shank * np.cos(knee))
        line = thigh - np.arcsin(b.shank * np.sin(knee) / span)
        down = np.sqrt(span ** 2 - across ** 2)
        flat = b.foot(s, k.track, 0, toes=k.toes)
        side = np.cross(UP, flat['ahead'])
        pitch = np.degrees(knee - thigh - ankle) + self.incline          # heel up from the belt
        off = float(k.roll(1.0))
        bent = (off - max(off - 40, 0) * 0.8) * (1 - smooth((q - k.down) / k.relax))
        return {'ankle': hip + np.array([across, -down * np.cos(line), down * np.sin(line)]), 'turn': self.deck @ axis_angle(side, pitch) @ flat['turn'],
                'toe': self.deck @ axis_angle(side, pitch - bent) @ flat['toe'], 'ahead': flat['ahead'], 'sign': sign}

    def legs(self, b, p, k):
        for s, sign in SIDES:
            q = (p + (0.0 if s == 'L' else 0.5)) % 1
            foot = self.planted_foot(b, s, q, k) if q <= k.down else self.flying_foot(b, s, q, k)
            b.leg_to(s, foot, knee=unit([sign * k.knee_out, 0, 1]))

    # The arms

    def arms(self, b, p, k):
        frame = ry(k.turn * wave(p))
        for s, _ in SIDES:
            ahead = (1 + wave(p, 0.5 if s == 'L' else 0.0)) / 2          # 1 when the other foot lands
            a, out, inward = np.radians([mix(k.arm_back, k.arm_front, ahead), mix(k.flare_back, k.flare_front, ahead), mix(k.hand_back, k.hand_front, ahead)])
            upper = b.way(s, np.tan(out), -np.cos(a), np.sin(a), frame)
            b.bend(s, upper, b.way(s, -np.sin(inward), 0.25, np.cos(inward), frame), mix(k.elbow_back, k.elbow_front, ahead), turn=8, radius=0.022, thumb='along')

    def pose(self, b, u, t, k):
        p = t / self.clock.duration * k.strides % 1
        b.trunk(*self.carriage(p, k))
        b.blades(retract=2, raise_=-3)
        self.legs(b, p, k)
        self.arms(b, p, k)
        return {}

    def measure(self, b, u, t):
        return {'knee': b.knee_angle('L'), 'lean': b.lean(), 'elbow': (b.elbow_angle('L') + b.elbow_angle('R')) / 2}


class TreadmillRun(Gait):
    id = 'treadmill-run'
    # Eleven strides in 8 s is 165 steps a minute. The captions' shares let each step of the guide stop on the right moment.
    clock = Cycle(('land', 'push', 'swing'), 8 / 11, 11, spans=[n * 8 / 11 for n in (4.1, 2.4, 4.5)])
    speed = 47 * PATTERN / 8
    first_view = 'quarter'
    views = {'quarter': {'azimuth': 58, 'polar': 77}}
    defaults = dict(
        strides=11, period=clock.period, down=0.385, height=0.9464, sway=0.010, sit=0.0, lean=4.3, tuck=0.0, curl=0.0, nod=1.0,
        hip_turn=4.0, hip_lead=0.85, drop=2.5, turn=7.0, track=0.052, toes=5, reach=0.203, wide=0.022, knee_out=0.06, relax=0.16,
        bounce=loop((0, 0), (0.165, -0.032), (0.33, -0.048), (0.49, -0.036), (0.63, -0.007), (0.75, 0.0155), (0.83, 0.0225), (0.92, 0.0175)),
        roll=curve([0, 0.12, 0.32, 0.45, 0.6, 0.78, 1], [-10, 0, 0, 4.5, 14, 33, 61]),
        air=((0.50, -8, 61, -12), (0.655, 9.5, 92.5, -4), (0.825, 33, 69, 2), (0.96, 24.3, 17, 6)), land=(-20, 150, 10),
        arm_back=-40, arm_front=5, elbow_back=92, elbow_front=88, hand_back=4, hand_front=18, flare_back=8, flare_front=6,
    )
    mistakes = {
        # Ten longer strides in the same time: 150 steps a minute.
        'overstride': lambda u, t, ex: dict(
            strides=10, period=0.8, down=0.415, reach=0.372, height=0.923, bounce=ex.heavy, roll=ex.slap,
            air=((0.54, -11, 57, -12), (0.68, 5, 88, -4), (0.87, 37, 50, 4)), land=(-60, 0, 0)),
        'waist': lambda u, t, ex: dict(
            lean=24.3, tuck=-4.0, sit=-0.09, reach=0.19, height=0.925, nod=38.0, air=((0.50, 0, 61, -12), (0.66, 12, 90, -4), (0.86, 36, 66, 2))),
        'arms': lambda u, t, ex: dict(turn=23.0, flare_back=38, flare_front=20, hand_back=30, hand_front=74, arm_back=-32, arm_front=16),
    }
    heavy = loop((0, 0), (0.07, -0.020), (0.17, -0.035), (0.31, -0.043), (0.46, -0.031), (0.60, 0.008), (0.73, 0.045), (0.82, 0.053), (0.91, 0.034))
    slap = curve([0, 0.2, 0.36, 0.48, 0.62, 0.8, 1], [-28, 0, 0, 5, 15, 34, 60])
    numbers = [('165', 'steps a minute'), ('{knee:start}°', 'knee bend at landing'), ('{lean:start}°', 'forward lean'), ('{elbow:start}°', 'elbow bend')]
    show = {'overstride': {'mark': ['foot.L']}, 'waist': {'mark': ['root']}, 'arms': {'view': 'front', 'mark': ['wrist.L', 'wrist.R']}}
    guides = [
        {'t': 'line', 'a': 'upperleg01.*', 'b': {'bone': 'upperleg01.*', 'p': [0, -1.02, 0], 'world': 1}, 'view': 'side'},
        {'t': 'bones', 'ids': ['upperleg01.*', 'lowerleg01.*', 'foot.*'], 'view': 'side', 'fault': ['overstride']},
        {'t': 'bones', 'ids': ['root', 'spine04', 'spine02', 'neck01'], 'view': 'side', 'fault': ['waist']},
        {'t': 'tag', 'at': 'spine02', 'text': 'Lean {lean}°', 'view': 'side', 'side': -1, 'wrong': {'waist': 'Bent at the waist'}},
        {'t': 'tag', 'at': [0, 0.03, 0.02], 'text': 'Land near the line', 'view': 'side', 'side': 1, 'tone': 'brass', 'wrong': {'overstride': 'Foot too far ahead'}},
        {'t': 'line', 'a': [0, 1.10, 0.30], 'b': [0, 1.72, 0.30], 'view': 'front'},
        {'t': 'bones', 'ids': ['upperarm01.*', 'lowerarm01.*', 'wrist.*'], 'view': 'front', 'both': 1, 'fault': ['arms']},
        {'t': 'tag', 'at': [0.34, 1.34, 0], 'text': 'Elbow {elbow}°', 'view': 'front', 'wrong': {'arms': 'Hands cross'}},
    ]


class InclineWalk(Gait):
    id = 'incline-walk'
    # Seven strides in 7.5 s is 112 steps a minute.
    clock = Cycle(('step', 'push', 'swing'), 7.5 / 7, 7, spans=[n * 7.5 / 7 for n in (2.42, 2.20, 2.38)])
    speed = 22 * PATTERN / 7.5
    incline, top = np.degrees(np.arctan(0.12)), 0.25
    first_view = 'quarter'
    views = {'quarter': {'azimuth': 58, 'polar': 77}}
    ROLL = (0, 0.12, 0.46, 0.56, 0.65, 0.74, 0.82, 0.91, 1)
    STEP = (0, 0.14, 0.30, 0.46, 0.62, 0.80)
    # The hips' rise and the shoe's roll were fitted so that the planted knee follows the angles measured on a 10% slope.
    defaults = dict(
        strides=7, period=clock.period, down=0.61, height=0.927, sway=0.018, sit=0.0, lean=6.3, tuck=0.0, curl=0.0, nod=1.0,
        hip_turn=4.0, hip_lead=0.0, drop=2.5, turn=5.0, track=0.050, toes=5, reach=0.386, wide=0.018, knee_out=0.08, relax=0.14,
        bounce=loop(*zip(STEP, (0, 0.003, 0.0145, 0.0245, 0.027, 0.0225))), roll=curve(ROLL, [-8, 0, 0, 5, 9.5, 14, 21, 40, 69]),
        air=((0.71, 20, 68, -5), (0.80, 34, 62, 6), (0.915, 42, 36, 7)), land=(-40, -20, -10),
        arm_back=-30, arm_front=8, elbow_back=15, elbow_front=50, hand_back=2, hand_front=14, flare_back=7, flare_front=4, hang=0.0,
    )
    lazy = loop(*zip(STEP, (0, 0.005, 0.0175, 0.0205, 0.0115, 0.005))), curve(ROLL, [-14, 0, 0, 4, 10.5, 18.5, 29, 48, 72])
    bent = loop(*zip(STEP, (0, 0, 0.0135, 0.026, 0.0275, 0.016))), curve(ROLL, [-8, 0, 0, 0.2, 2.6, 7.7, 17, 39, 69])
    perch = loop(*zip(STEP, (0, -0.005, 0.013, 0.0355, 0.0435, 0.029))), curve(ROLL, [19, 22, 25, 25, 25, 26, 32, 50, 76])
    mistakes = {
        'rails': lambda u, t, ex: dict(
            hang=1.0, lean=-8.0, sit=0.083, nod=-3.0, turn=0.0, height=0.957, reach=0.468, bounce=ex.lazy[0], roll=ex.lazy[1],
            air=((0.71, 13, 64, -4), (0.80, 28, 60, 8), (0.915, 34, 28, 6))),
        'fold': lambda u, t, ex: dict(
            lean=28.0, tuck=-5.0, sit=-0.11, nod=46.0, height=0.8923, reach=0.293, bounce=ex.bent[0], roll=ex.bent[1],
            air=((0.71, 27, 72, -5), (0.80, 41, 66, 5), (0.915, 49, 44, 7)), arm_back=-3, arm_front=15, elbow_back=24, elbow_front=34),
        'toes': lambda u, t, ex: dict(
            height=0.9442, reach=0.378, bounce=ex.perch[0], roll=ex.perch[1], air=((0.71, 23, 74, -18), (0.80, 38, 71, -15), (0.915, 48, 49, -17))),
    }
    numbers = [('12%', 'incline'), ('4.8 km/h', 'belt speed'), ('{loaded:max}°', 'knee bend after landing'), ('{lean:start}°', 'forward lean')]
    show = {'rails': {'mark': ['wrist.L']}, 'fold': {'mark': ['root']}, 'toes': {'mark': ['foot.L']}}
    guides = [
        {'t': 'line', 'a': 'root', 'b': {'bone': 'root', 'p': [0, 0.72, 0], 'world': 1}, 'view': 'side'},
        {'t': 'bones', 'ids': ['root', 'spine04', 'spine02', 'neck01'], 'view': 'side', 'fault': ['rails', 'fold']},
        {'t': 'bones', 'ids': ['upperleg01.*', 'lowerleg01.*', 'foot.*'], 'both': 1, 'fault': ['toes']},
        {'t': 'tag', 'at': 'spine02', 'text': 'Lean {lean}°', 'view': 'side', 'side': -1, 'wrong': {'rails': 'Leaning back', 'fold': 'Folded at the hips'}},
        {'t': 'tag', 'at': [0, 0.03, 0.02], 'text': 'Heel down first', 'view': 'side', 'side': 1, 'tone': 'brass', 'wrong': {'toes': 'Heels never touch'}},
        {'t': 'tag', 'at': [0.34, 1.45, 0], 'text': 'Arms free', 'view': 'front', 'tone': 'brass', 'wrong': {'rails': 'No arm swing'}},
    ]

    def arms(self, b, p, k):
        if not k.hang:
            return super().arms(b, p, k)
        # Hanging off the front rail: the trunk tips back until the arms are straight.
        hips, pelvis, _, head = self.carriage(p, k)
        lo, hi = -25.0, 20.0
        for i in range(15):
            lean = (lo + hi) / 2
            b.trunk(hips, rx(lean), rx(lean), head)
            b.blades(retract=-8, raise_=4)
            for s, sign in SIDES:
                b.hold(s, self.rail + LEFT * sign * 0.21, LEFT, None, -UP, unit([sign * 0.5, -1, 0]), radius=0.0165, fingers=i == 14)
            lo, hi = (lo, lean) if b.elbow_angle('L') > 5 else (lean, hi)
        self.legs(b, p, k)

    def measure(self, b, u, t):
        return {**super().measure(b, u, t), 'loaded': b.knee_angle('L') if u < 0.3 else 0.0}


# ---------------------------------------------------------------- bike

CRANK = 0.17
HUB = np.array([0, 0.40, 0.447])      # middle of the flywheel


def bike(g, axle, saddle, bar):
    """A studio bike seen along x: `axle` is the middle of the cranks, `saddle` the top of the seat, `bar` the middle of the grips.

    Moving groups: crank, pedalL, pedalR, wheel and saddle.
    """
    w, hub = g.world, HUB
    head, rear, front = np.array([0, 0.76, 0.325]), np.array([0, 0.065, -0.60]), np.array([0, 0.065, 0.57])
    for at in (rear, front):
        w.rod(at * [0, 1, 1] - LEFT * 0.25, at + LEFT * 0.25, 0.030, 'frame')
        for side in (1, -1):
            w.rod(at + LEFT * side * 0.25, at + LEFT * side * 0.275, 0.034, 'rubber')
            w.box((0.05, 0.036, 0.07), at + [side * 0.235, -0.047, 0], None, 'rubber', 0.012)
    w.beam(rear, front, 0.07, 0.055)
    w.beam(rear + [0, 0.02, 0.04], axle + [0, -0.01, 0.02], 0.06, 0.075)
    w.beam(axle, head + [0, -0.03, 0], 0.06, 0.085)
    for side in (1, -1):
        w.beam(head + [side * 0.064, 0.01, -0.005], front + [side * 0.064, 0.01, 0], 0.028, 0.055)
        w.rod(hub + LEFT * side * 0.040, hub + LEFT * side * 0.086, 0.021, 'chrome')
    w.box((0.16, 0.07, 0.085), head, None, 'frame', 0.02)
    # The housing over the belt drive, on both sides of the flywheel
    reach = hub - axle
    for side in (1, -1):
        x = LEFT * side * 0.034
        w.lathe([(0.001, -0.011), (0.118, -0.011), (0.126, -0.004), (0.126, 0.004), (0.116, 0.011), (0.001, 0.013)], axle + x, LEFT * side, 'plastic')
        w.lathe([(0.001, -0.011), (0.150, -0.011), (0.158, -0.004), (0.158, 0.004), (0.148, 0.011), (0.001, 0.013)], hub + x, LEFT * side, 'plastic')
        w.box((0.022, 0.215, np.linalg.norm(reach)), (axle + hub) / 2 + x, turn_to(reach), 'plastic', 0.006)
        w.lathe([(0.098, 0), (0.106, 0.0005), (0.106, 0.0035), (0.098, 0.004)], hub + x * 1.30, LEFT * side, 'brass')
    # Posts
    tube = unit(saddle - axle)
    w.beam(axle, axle + tube * 0.46, 0.055, 0.065)
    w.box((0.075, 0.055, 0.085), axle + tube * 0.45, turn_to(tube), 'plastic', 0.012)
    w.rod(axle + tube * 0.43 + LEFT * 0.03, axle + tube * 0.43 + LEFT * 0.075, 0.017, 'brass')
    stem = bar + [0, -0.035, -0.005]
    w.rod(head, stem, 0.0175, 'chrome')
    w.box((0.075, 0.045, 0.075), stem + [0, 0.008, 0.004], None, 'plastic', 0.014)
    w.rod(head + [0, -0.07, -0.115], head + [0, -0.005, -0.150], 0.009, 'chrome')
    w.rod(head + [0, 0.000, -0.1525], head + [0, 0.026, -0.166], 0.021, 'brass')
    # Handlebar: a flat middle to hold, horns running forward
    ends = [(0.305, 0.050, 0.200), (0.300, 0.010, 0.130), (0.292, 0, 0), (0.08, 0, 0)]
    w.tube([bar + p for p in ends] + [bar + [-x, y, z] for x, y, z in ends[::-1]], 0.0155, 'rubber', bend=0.045, ghost=False)
    face = Placed(w, bar + [0, 0.075, 0.075], rx(38))
    face.box((0.17, 0.115, 0.022), (0, 0, 0), None, m='plastic', r=0.010)
    face.box((0.135, 0.080, 0.004), (0, 0, -0.0115), None, m='screen', r=0.0019)
    for i, tall in enumerate((0.014, 0.022, 0.034, 0.026, 0.040)):
        face.box((0.010, tall, 0.003), ((i - 2) * 0.018, -0.025 + tall / 2, -0.0135), None, m='brass', r=0.0014)
    w.beam(bar + [0, 0.005, 0.03], bar + [0, 0.065, 0.078], 0.03, 0.02)
    # Moving parts
    crank = g.group('crank')
    crank.rod((-0.078, 0, 0), (0.078, 0, 0), 0.020, 'chrome')
    for side in (1, -1):
        crank.beam((side * 0.071, -side * 0.012, 0), (side * 0.071, side * (CRANK + 0.012), 0), 0.015, 0.030, 'steel', 0.007)
        crank.rod((side * 0.060, side * CRANK, 0), (side * 0.098, side * CRANK, 0), 0.0085, 'chrome')
        pedal = g.group('pedalL' if side == 1 else 'pedalR')
        pedal.box((0.094, 0.020, 0.088), (0, 0, 0), None, 'plastic', 0.007)
        for z in (-0.036, 0.036):
            pedal.box((0.088, 0.003, 0.012), (0, 0.0105, z), None, 'steel', 0.0014)
        strap = [(-0.052, 0), (-0.060, 0.044), (-0.034, 0.082), (0.026, 0.082), (0.058, 0.044), (0.052, 0)]
        pedal.tube([(x, y, 0.004) for x, y in strap], 0.0055, 'rubber', bend=0.035)
    wheel = g.group('wheel')
    half = [(0.236, 0.013), (0.232, 0.017), (0.196, 0.017), (0.190, 0.010), (0.02, 0.010)]
    wheel.lathe([(r, -h) for r, h in half[::-1]] + half, (0, 0, 0), LEFT, 'iron')
    for side in (1, -1):
        wheel.lathe([(0.201, 0), (0.227, 0), (0.227, 0.0012), (0.201, 0.0012)], LEFT * side * 0.017, LEFT * side, 'chrome')
    for i in range(9):
        spot = rx(i * 40) @ np.array([0, 0.175, 0])
        wheel.rod(spot - LEFT * 0.0115, spot + LEFT * 0.0115, 0.0085, 'brass' if i == 0 else 'chrome')
    seat = g.group('saddle')
    seat.rod(saddle - tube * 0.045, saddle - tube * 0.40, 0.0165, 'chrome')
    seat.box((0.05, 0.022, 0.15), saddle + [0, -0.048, 0.01], None, 'steel', 0.006)
    # A tapering pad: wide under the sit bones, narrow between the thighs
    for z, half, thick in ((-0.070, 0.070, 0.040), (-0.045, 0.074, 0.042), (-0.020, 0.066, 0.042), (0.005, 0.052, 0.040), (0.030, 0.039, 0.038), (0.055, 0.030, 0.036),
                           (0.085, 0.025, 0.034), (0.115, 0.022, 0.032), (0.145, 0.021, 0.030)):
        seat.box((2 * half, thick, 0.052), saddle + [0, -thick / 2, z], None, 'pad', 0.018)


class Cycling(Exercise):
    id = 'cycling'
    # Nine turns in 6.75 s is 80 a minute. Phase 0 is the left pedal at the top.
    clock = Cycle(('push', 'lift'), 0.75, 9, spans=[4.4 * 0.75, 4.6 * 0.75])
    fps = 32
    planted = ()
    first_view = 'quarter'
    views = {'quarter': {'azimuth': 52, 'polar': 78}}
    axle = np.array([0, 0.31, -0.08])
    stance = 0.150
    SOLE = 0.0125                 # from a pedal's axle to the sole standing on it
    defaults = dict(
        raised=0.0, pelvis=22.0, chest=30.0, nod=7.0, rock=1.0, slide=0.0, point=0.0, splay=0.0, shrug=-3.0, wrist=0.0, lock=0.0,
        spread=(0.2, 0.45, 0.7, 0.9, 1.0),
    )
    numbers = [('80', 'turns a minute'), ('{knee:min}°', 'knee bend at the bottom'), ('{knee:max}°', 'knee bend at the top'), ('{lean:max}°', 'forward lean')]
    show = {'low': {'mark': ['lowerleg01.L']}, 'high': {'view': 'back', 'mark': ['upperleg01.L', 'upperleg01.R']}, 'hunch': {'mark': ['shoulder01.L']}}
    mistakes = {
        'low': lambda u, t, ex: dict(raised=-0.08, pelvis=13.0, chest=33.0, splay=0.42),
        'high': lambda u, t, ex: dict(raised=0.068, pelvis=29.0, chest=40.0, nod=3.0, point=20.0, rock=9.0, slide=0.035),      # he leans further to reach the bars
        'hunch': lambda u, t, ex: dict(pelvis=-10.0, chest=58.0, nod=-6.0, shrug=22.0, wrist=38.0, lock=1.0, spread=(0.10, 0.28, 0.55, 0.85, 1.0)),
    }
    guides = [
        {'t': 'path', 'group': 'pedalL', 'view': 'side'},
        {'t': 'bones', 'ids': ['upperleg01.*', 'lowerleg01.*', 'foot.*'], 'view': 'side', 'fault': ['low', 'high']},
        {'t': 'bones', 'ids': ['root', 'spine04', 'spine02', 'neck01'], 'view': 'side', 'fault': ['hunch']},
        {'t': 'tag', 'at': [0, 0.90, 0.14], 'text': 'Knee {knee}°', 'view': 'side', 'side': 1, 'wrong': {'low': 'Knee stays bent', 'high': 'Knee locks out'}},
        {'t': 'tag', 'at': 'spine02', 'text': 'Lean {lean}°', 'view': 'side', 'side': -1, 'wrong': {'hunch': 'Back rounded'}},
        {'t': 'bones', 'ids': ['upperleg01.L', 'upperleg01.R'], 'view': 'front', 'fault': ['high']},
        {'t': 'bones', 'ids': ['upperleg01.*', 'lowerleg01.*', 'foot.*'], 'view': 'front', 'both': 1, 'fault': ['low']},
        {'t': 'tag', 'at': [0.24, 1.06, -0.3], 'text': 'Hips level', 'view': 'front', 'tone': 'brass', 'wrong': {'high': 'Hips rocking'}},
    ]

    def setup(self, b):
        self.gear = Gear()
        self.closed = {}
        self.ball = np.array([0, 0.0454 - b.ANKLE, 0.1455])
        # The saddle goes where the knee never opens past 30 degrees, and sits over the pedal when the cranks are level.
        self.hips = fsolve(lambda h: [self.knee(b, h, 158)[0] - 29.6, self.knee(b, h, 90)[1] * 100], [1.13, -0.31])
        hip = np.array([0, *self.hips])
        self.saddle = hip + [0, -0.073, -0.035]
        self.tube = unit(self.saddle - self.axle)
        # The handlebar goes where relaxed arms meet it.
        self.body(b, Values(self.defaults), 0.0)
        reach = b.stretched('L', [-0.05, -np.cos(np.radians(45)), np.sin(np.radians(45))], 24)
        along = unit([0, -np.cos(np.radians(54)), np.sin(np.radians(54))])
        self.bar = (reach + along * b.HAND + np.cross(LEFT, along) * (b.PALM + 0.0155)) * [0, 1, 1]
        bike(self.gear, self.axle, self.saddle, self.bar)
        self.include = [(0, 0.03, 0.66), (0, 0.03, -0.66), (0.28, 0.03, 0.57), (-0.28, 0.03, 0.57), (0, 0.4, 0.69)]

    def foot(self, b, s, angle, k):
        """The shoe on its pedal at this crank angle: toes lowest at the back of the turn, heel lowest while pushing."""
        sign = 1 if s == 'L' else -1
        a = np.radians(angle)
        tip = rx(18 + 2 * np.cos(a) - 12 * np.sin(a) + k.point * smooth((0.5 - 0.5 * np.cos(a)) ** 2))
        pedal = self.axle + CRANK * np.array([0, np.cos(a), np.sin(a)])
        flat = b.foot(s, self.stance, 0, toes=3)
        ankle = pedal + tip @ (UP * (self.SOLE + 0.0454) - self.ball)
        return {**flat, 'ankle': ankle * [0, 1, 1] + LEFT * sign * self.stance, 'turn': tip @ flat['turn'], 'toe': tip @ flat['toe']}, pedal, tip

    def knee(self, b, hips, angle):
        """Knee bend, and how far the kneecap is ahead of the pedal's axle."""
        foot, pedal, _ = self.foot(b, 'L', angle, Values(self.defaults))
        line = foot['ankle'] - [b['upperleg01.L'][0], *hips]
        span = np.linalg.norm(line)
        bend = np.arccos(np.clip((span ** 2 - b.thigh ** 2 - b.shank ** 2) / (2 * b.thigh * b.shank), -1, 1))
        thigh = np.arctan2(line[2], -line[1]) + np.arcsin(b.shank * np.sin(bend) / span)
        return np.degrees(bend), hips[1] + b.thigh * np.sin(thigh) + 0.05 - pedal[2]

    def body(self, b, k, turn):
        lean = k.rock * np.cos(np.radians(turn))                 # the side whose pedal is down sinks a little
        hips = np.array([0, *self.hips]) + self.tube * k.raised - LEFT * k.slide * np.cos(np.radians(turn))
        b.trunk(hips, rz(lean) @ rx(k.pelvis), rz(-0.4 * lean) @ rx(k.chest), head=rx(k.nod), spread=k.spread)
        b.blades(retract=0, raise_=k.shrug)

    def hands(self, b, k, fingers=True):
        for s, sign in SIDES:
            elbow = unit([sign * 0.75, -1, -0.25])
            b.hold(s, self.bar + LEFT * sign * 0.185, LEFT, None, -UP, elbow, radius=0.0155, wrist=k.wrist, fingers=fingers and s not in self.closed)
            if fingers:
                # The hand never moves on the bar, so every frame uses the same closed fingers.
                hand, names = b.r(f'wrist.{s}'), [f'finger{f}-{i}.{s}' for f in range(1, 6) for i in range(1, 4)]
                self.closed.setdefault(s, [hand.T @ b.r(n) for n in names])
                for n, turn in zip(names, self.closed[s]):
                    b.set(n, hand @ turn)

    def pose(self, b, u, t, k):
        turn = t / self.clock.period * 360
        if k.lock:
            # Locked elbows prop the chest up: find how far it leans when the arms are straight.
            lo, hi = k.chest - 25, k.chest + 25
            for _ in range(12):
                k.chest = (lo + hi) / 2
                self.body(b, k, turn)
                self.hands(b, k, fingers=False)
                lo, hi = (lo, k.chest) if b.elbow_angle('L') > 3 else (k.chest, hi)
        self.body(b, k, turn)
        self.hands(b, k)
        places = {'crank': (self.axle, rx(turn)), 'wheel': (HUB, rx(turn * 3)), 'saddle': (self.tube * k.raised, UPRIGHT)}
        for s, sign in SIDES:
            angle = turn + (0 if s == 'L' else 180)
            foot, pedal, tip = self.foot(b, s, angle, k)
            high = (1 + np.cos(np.radians(angle - 20))) / 2
            b.leg_to(s, foot, knee=unit([sign * k.splay * high, 0, 1]))
            places[f'pedal{s}'] = (pedal + LEFT * sign * (self.stance - 0.006), tip)
        return places

    def measure(self, b, u, t):
        return {'knee': b.knee_angle('L'), 'lean': b.lean(), 'elbow': b.elbow_angle('L')}


# ---------------------------------------------------------------- rower

def ring_points(centre, r, n=30):
    """A circle round an axis along x."""
    return [vec(centre) + [0, r * np.cos(a), r * np.sin(a)] for a in np.linspace(0, 2 * np.pi, n + 1)]


def rower(g, feet, slope, port, seat_top, back=-1.02):
    """A Concept2-style rower pointing along z. `feet` is the sole's point under the ankle, `slope` the footrests' angle from level.

    Moving groups: seat, handle and fan. The chain leaves the housing at `port`. Returns the middle of the fan.
    """
    w = g.world
    fan = port + [0, -0.205, 0.265]
    y = seat_top - 0.085                                            # top of the rail
    w.box((0.048, 0.085, feet[2] - back + 0.10), (0, y - 0.0425, (feet[2] + 0.10 + back) / 2), None, 'steel', 0.008)
    for side in (1, -1):
        w.box((0.010, 0.014, feet[2] - back - 0.10), (side * 0.027, y - 0.018, (feet[2] - 0.10 + back) / 2), None, 'chrome', 0.003)
    w.box((0.066, 0.10, 0.030), (0, y - 0.040, back - 0.008), None, 'plastic', 0.010)
    # Back foot, front foot and the spine between the footrests and the flywheel
    w.beam((0, y - 0.07, back + 0.16), (0, 0.05, back + 0.06), 0.045, 0.055)
    w.rod((-0.20, 0.032, back + 0.05), (0.20, 0.032, back + 0.05), 0.022, 'frame')
    w.beam((0, y - 0.045, feet[2] + 0.06), (0, 0.13, fan[2] + 0.02), 0.07, 0.10)
    w.beam((0, 0.13, fan[2] + 0.02), (0, 0.055, fan[2] + 0.30), 0.06, 0.07)
    w.beam((0, 0.10, fan[2] + 0.20), (0, fan[1] - 0.25, fan[2] + 0.06), 0.06, 0.07)
    w.rod((-0.26, 0.034, fan[2] + 0.30), (0.26, 0.034, fan[2] + 0.30), 0.024, 'frame')
    for side in (1, -1):
        w.rod((side * 0.20, 0.032, back + 0.05), (side * 0.225, 0.032, back + 0.05), 0.026, 'rubber')
        w.rod((side * 0.26, 0.034, fan[2] + 0.30), (side * 0.285, 0.034, fan[2] + 0.30), 0.028, 'rubber')
    # Flywheel housing: a drum with open cages on both sides, the fan turning inside
    half = [(0.285, 0.050), (0.280, 0.066), (0.262, 0.070), (0.256, 0.060)]
    w.lathe([(r, -h) for r, h in half[::-1]] + half + [(0.256, -0.060)], fan, LEFT, 'plastic')
    for side in (1, -1):
        x = LEFT * side * 0.066
        for r in (0.225, 0.190, 0.155, 0.120):
            w.tube(ring_points(fan + x, r), 0.0042, 'frame', bend=0)
        for i in range(12):
            d = rx(i * 30) @ UP
            w.rod(fan + x + d * 0.085, fan + x + d * 0.262, 0.0048, 'frame')
        w.lathe([(0.001, -0.006), (0.086, -0.006), (0.090, 0), (0.084, 0.007), (0.001, 0.009)], fan + x, LEFT * side, 'plastic')
        w.lathe([(0.058, 0), (0.065, 0.0005), (0.065, 0.003), (0.058, 0.0035)], fan + x + LEFT * side * 0.008, LEFT * side, 'brass')
    w.beam(fan + [0.073, 0.02, 0.10], fan + [0.078, 0.075, 0.165], 0.014, 0.022, 'brass')                     # the damper lever
    # The neck that feeds the chain out, and the monitor on its arm
    w.box((0.075, 0.115, 0.20), port + [0, -0.045, 0.105], rx(-6), 'plastic', 0.024)
    w.box((0.046, 0.036, 0.026), port + [0, 0, 0.008], None, 'iron', 0.008)
    w.tube([port + [0, -0.02, 0.19], port + [0, 0.20, 0.20], port + [0, 0.335, 0.060]], 0.0135, 'frame', bend=0.12)
    face = Placed(w, port + [0, 0.350, 0.030], rx(-14))
    face.box((0.185, 0.150, 0.032), (0, 0, 0), None, m='plastic', r=0.014)
    face.box((0.130, 0.100, 0.004), (0, 0.012, -0.0165), None, m='screen', r=0.0019)
    for i, wide in enumerate((0.085, 0.060, 0.074)):
        face.box((wide, 0.009, 0.003), ((wide - 0.100) / 2, 0.040 - i * 0.027, -0.0190), None, m='brass', r=0.0014)
    for i in range(4):
        face.box((0.024, 0.009, 0.004), ((i - 1.5) * 0.033, -0.056, -0.0165), None, m='rubber', r=0.0018)
    # Footrests: sloping plates with a heel cup and a strap
    tilt = rx(-slope)
    for side in (1, -1):
        rest = Placed(w, feet * [side, 1, 1], tilt)
        rest.box((0.122, 0.018, 0.315), (0, -0.011, 0.062), None, m='plastic', r=0.008)
        rest.box((0.112, 0.045, 0.014), (0, 0.016, -0.088), None, m='plastic', r=0.006)
        strap = [(-0.062, -0.010, 0.118), (-0.066, 0.046, 0.112), (-0.036, 0.094, 0.106), (0.026, 0.092, 0.106), (0.058, 0.046, 0.112), (0.056, -0.010, 0.118)]
        rest.tube(strap, 0.0065, m='rope', bend=0.035)
        w.beam((side * 0.02, y - 0.03, feet[2] + 0.05), feet * [side, 1, 1] + tilt @ np.array([0, -0.046, 0.05]), 0.045, 0.04)
    # Moving parts
    seat = g.group('seat')
    for x, half, tall in ((0.070, 0.085, 0.036), (-0.070, 0.085, 0.036), (0, 0.070, 0.030)):
        seat.box((2 * half, tall, 0.235), (x, -tall / 2 - (0.004 if x == 0 else 0), 0), None, 'pad', 0.017)
    seat.box((0.105, 0.020, 0.215), (0, -0.044, 0), None, 'plastic', 0.006)
    for side in (1, -1):
        seat.box((0.014, 0.045, 0.200), (side * 0.046, -0.068, 0), None, 'plastic', 0.005)
        for z in (-0.070, 0.070):
            seat.rod((side * 0.025, -0.0690, z), (side * 0.039, -0.0690, z), 0.0155, 'rubber')
    bar = g.group('handle')
    bar.rod((-0.25, 0, 0), (0.25, 0, 0), 0.0155, 'rubber', round_=True, ghost=False)
    bar.box((0.066, 0.040, 0.034), (0, 0, 0.004), None, 'plastic', 0.010, ghost=False)
    bar.tube([(-0.018, 0, 0.018), (-0.016, 0, 0.040), (0, 0, 0.048), (0.016, 0, 0.040), (0.018, 0, 0.018)], 0.0038, 'chrome', bend=0.008, ghost=False)
    g.cable(port, ('handle', (0, 0, 0.048)), r=0.0042, m='chrome')
    wheel = g.group('fan')
    wheel.rod((-0.058, 0, 0), (0.058, 0, 0), 0.030, 'chrome')
    wheel.lathe([(0.03, -0.004), (0.245, -0.004), (0.245, 0.004), (0.03, 0.004)], (0, 0, 0), LEFT, 'iron')
    for i in range(10):
        wheel.box((0.092, 0.120, 0.004), rx(i * 36) @ np.array([0, 0.176, 0]), rx(i * 36), 'steel', 0.0018)
    return fan


class Stroke(Cycle):
    """One rowing stroke: work and breath out on the drive, rest and breath in on the way back."""

    def effort(self, t):
        return 0.34 + 0.66 * float(np.exp(-((t - 0.42) / 0.27) ** 2)) + 0.2 * float(np.exp(-((t - self.duration - 0.05) / 0.2) ** 2))

    def breath(self, t):
        return float(1 - smooth(t / 0.9)) if t < 0.9 else float(smooth((t - 1.05) / 1.45))


def stroke(drive, back, length=2.7):
    """A curve through (seconds, value) points of the drive and of the way back that repeats every stroke."""
    t, v = np.array([*drive, *back], float).T
    return curve([*(t[-2:] - length), *t, *(t[:2] + length)], [*v[-2:], *v, *v[:2]])


class RowingMachine(Exercise):
    id = 'rowing-machine'
    # 22 strokes a minute, with the way back twice as long as the drive.
    clock = Stroke(('catch', 'drive', 'finish', 'recover'), 2.7, 1, spans=[0.1, 0.8, 0.15, 1.65])
    fps = 30
    planted = ()
    first_view = 'quarter'
    views = {'quarter': {'azimuth': 55, 'polar': 76}}
    SEAT, SLOPE, STANCE, GRIP = 0.385, 38.0, 0.105, 0.200
    ANKLES = np.array([0.105, 0.250, 0.34])
    KNEES = (((0, 130), (0.10, 122), (0.20, 104), (0.30, 84), (0.45, 53), (0.60, 22), (0.75, 10)),
             ((1.05, 9), (1.45, 9), (1.60, 10.5), (1.75, 24), (1.90, 48), (2.10, 79), (2.30, 103), (2.50, 121)))
    LEAN = (((0, 35), (0.10, 35), (0.20, 32.5), (0.32, 26), (0.46, 11), (0.60, -4), (0.75, -13), (0.90, -17)),
            ((1.05, -17), (1.25, -15), (1.45, -2), (1.65, 15), (1.85, 28), (2.15, 32)))
    ELBOWS = (((0, 3), (0.45, 3), (0.54, 14), (0.62, 36), (0.70, 65), (0.78, 92), (0.86, 113), (0.95, 122.4)),
              ((1.02, 122.4), (1.13, 103), (1.24, 65), (1.35, 27), (1.48, 3), (2.60, 3)))
    defaults = dict(knee=stroke(*KNEES), lean=stroke(*LEAN), elbow=stroke(*ELBOWS), lift=None, shrug=0.0)
    early = stroke(((0, 3), (0.10, 22), (0.20, 43), (0.30, 60), (0.42, 90), (0.54, 114), (0.68, 122.4)), ELBOWS[1])
    shoot = (stroke(((0, 130), (0.08, 121), (0.16, 106), (0.25, 86), (0.37, 44), (0.49, 16), (0.62, 9)), KNEES[1]),
             stroke(((0, 35), (0.08, 42), (0.16, 49), (0.26, 55), (0.38, 57), (0.48, 49), (0.62, 18), (0.78, -9), (0.92, -17)), LEAN[1]))
    rush = (stroke(KNEES[0], ((1.02, 9), (1.16, 30), (1.32, 54), (1.50, 64), (1.75, 76), (2.05, 96), (2.40, 119))),
            stroke(LEAN[0], ((1.40, -16), (1.70, 2), (2.00, 24), (2.30, 33))),
            stroke(ELBOWS[0], ((1.12, 121), (1.35, 101), (1.55, 70), (1.75, 34), (1.98, 3), (2.60, 3))),
            stroke(((0, 0), (0.50, 0)), ((1.02, 0), (1.25, 0.055), (1.52, 0.180), (1.72, 0.165), (1.95, 0.055), (2.15, 0), (2.60, 0))))
    mistakes = {
        'arms': lambda u, t, ex: dict(elbow=ex.early, shrug=11 * np.exp(-((t - 0.36) / 0.24) ** 2)),
        'seat': lambda u, t, ex: dict(knee=ex.shoot[0], lean=ex.shoot[1]),
        'knees': lambda u, t, ex: dict(knee=ex.rush[0], lean=ex.rush[1], elbow=ex.rush[2], lift=ex.rush[3]),
    }
    numbers = [('22', 'strokes a minute'), ('1:2', 'drive to recovery time'), ('{knee:max}°', 'knee bend at the catch'), ('{back:max}°', 'lean back at the finish')]
    show = {'arms': {'mark': ['lowerarm01.L']}, 'seat': {'mark': ['root']}, 'knees': {'mark': ['lowerleg01.L']}}
    guides = [
        {'t': 'path', 'group': 'handle', 'view': 'side'},
        {'t': 'bones', 'ids': ['root', 'spine04', 'spine02', 'neck01'], 'view': 'side', 'fault': ['seat']},
        {'t': 'bones', 'ids': ['upperarm01.*', 'lowerarm01.*', 'wrist.*'], 'both': 1, 'fault': ['arms']},
        {'t': 'bones', 'ids': ['upperleg01.*', 'lowerleg01.*', 'foot.*'], 'view': 'side', 'fault': ['knees']},
        {'t': 'tag', 'at': [0, 0.13, 0.10], 'text': 'Knee {knee}°', 'view': 'side', 'side': -1, 'wrong': {'knees': 'Knees up too soon', 'seat': 'Hips race back'}},
        {'t': 'tag', 'at': [0, 1.40, 0.62], 'text': 'Torso {lean}°', 'view': 'side', 'side': -1, 'wrong': {'arms': 'Arms pull too early', 'seat': 'Back tips forward'}},
    ]

    def setup(self, b):
        self.gear = Gear()
        self.sole = self.ANKLES - rx(-self.SLOPE) @ UP * b.ANKLE
        self.patch = b.region('sit', ('root', 'spine05', 'pelvis.L', 'pelvis.R', 'upperleg01.L', 'upperleg01.R'),
                              lambda p, n: (n[:, 2] < -0.2) & (p[:, 1] > 0.87) & (p[:, 1] < 1.0))
        # The chain runs level at the height of the lower ribs at the finish.
        self.body(b, 0.95, Values(self.defaults))
        ribs = b.surface('spine03', 'spine02', 0.35, b.chest @ FORWARD)
        self.handle_y = float(ribs[1])
        self.port = np.array([0, self.handle_y, self.ANKLES[2] + 0.62])
        self.fan = rower(self.gear, self.sole, self.SLOPE, self.port, self.SEAT)
        front = self.port[2] + 0.56
        self.include = [(0, 0.05, -1.04), (0, 0.45, front), (0.28, 0.03, front), (-0.28, 0.03, front), (0, self.handle_y + 0.43, self.port[2])]

    def foot(self, b, s, knee):
        """Strapped at the ball; the heel comes up a little when the knees are fully bent."""
        sign = 1 if s == 'L' else -1
        flat = b.foot(s, self.STANCE, 0, toes=4, heel=8 * smooth((knee - 92) / 36))
        tilt = rx(-self.SLOPE)
        base = np.array([sign * self.STANCE, b.ANKLE, 0])
        at = self.ANKLES * [sign, 1, 1]
        return {**flat, 'ankle': at + tilt @ (flat['ankle'] - base), 'turn': tilt @ flat['turn'], 'toe': tilt @ flat['toe']}

    def body(self, b, t, k):
        """Seat, trunk and legs. The hips sit wherever the knees put them; the seat rolls along underneath."""
        knee, lean = float(k.knee(t)), float(k.lean(t))
        # At the catch the pelvis cannot follow the trunk all the way, because the thighs are already against the belly.
        pelvis = lean * (0.34 if lean > 0 else 0.95)
        chest = lean * (1.18 if lean > 0 else 1.08) - 1.5
        feet = {s: self.foot(b, s, knee) for s, _ in SIDES}
        span = np.sqrt(b.thigh ** 2 + b.shank ** 2 + 2 * b.thigh * b.shank * np.cos(np.radians(knee)))
        y = self.SEAT + 0.06
        for _ in range(3):
            ankle = feet['L']['ankle']
            z = ankle[2] - np.sqrt(span ** 2 - (y - ankle[1]) ** 2 - (b['upperleg01.L'][0] - ankle[0]) ** 2)
            b.trunk((0, y, z), rx(pelvis), rx(chest), head=rx(lean * 0.30 + 1))
            for s, sign in SIDES:
                b.leg_to(s, feet[s], knee=unit([sign * 0.10, 1, 0.15]))
            b.settle()
            y += self.SEAT - 0.010 + b.touch(self.patch, -UP)
        self.seat_z = z + 0.05 * np.sin(np.radians(pelvis)) + 0.004
        return knee, lean

    def arms(self, b, height, elbow, pull):
        """Both hands on the handle at this height, with exactly this bend in the elbows. Returns the middle of the handle."""
        bend = np.radians(elbow)

        def place(s, sign, swing, out):
            upper = np.array([sign * np.sin(out), -np.cos(swing) * np.cos(out), np.sin(swing) * np.cos(out)])
            pole = unit(mix(np.array([sign * 0.5, -1, -0.1]), np.array([sign * 0.42, -0.45, -1]), pull))
            shoulder = b.blade(s, upper)
            joint = shoulder + upper * b.upper
            fore = upper * np.cos(bend) - unit(pole - upper * (pole @ upper)) * np.sin(bend)
            wrist = joint + fore * b.fore
            along = unit(fore * [0, 1, 1])
            palm = np.cross(LEFT, along)
            return wrist + along * b.HAND + palm * (b.PALM + 0.0155), (shoulder, joint, wrist, b.hand_rotation(s, along, palm), pole)

        x = fsolve(lambda x: (place('L', 1, *x)[0] - [self.GRIP, height, 0])[:2], np.radians([mix(76, -8, pull), mix(-2, 14, pull)]))
        for s, sign in SIDES:
            point, joints = place(s, sign, *x)
            b._arm(s, *joints)
            b.wrap(s, point, LEFT, 0.0155)
        return point * [0, 1, 1]

    def pose(self, b, u, t, k):
        self.body(b, t, k)
        elbow = float(k.elbow(t))
        pull = smooth(elbow / 105)
        b.blades(retract=mix(-9, 15, pull), raise_=k.shrug - 4 * pull)
        # The handle keeps its height; the elbows decide how far in front of the shoulders it is.
        handle = self.arms(b, self.handle_y + (float(k.lift(t)) if k.lift else 0.0), elbow, pull)
        turn = 360 * 4 * t / self.clock.duration + 30 * np.sin(2 * np.pi * (t / self.clock.duration - 0.1))
        return {'seat': (np.array([0, self.SEAT, self.seat_z]), UPRIGHT), 'handle': (handle, turn_to(self.port - handle)), 'fan': (self.fan, rx(turn))}

    def measure(self, b, u, t):
        return {'knee': b.knee_angle('L'), 'lean': b.lean(), 'back': max(-b.lean(), 0.0), 'elbow': b.elbow_angle('L')}
