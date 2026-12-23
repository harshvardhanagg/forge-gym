"""Trunk work: hanging from a bar, curling and resisting a cable, rolling out on a wheel."""
import numpy as np
from scipy.interpolate import PchipInterpolator

from body import FORWARD, LEFT, SIDES, UP, UPRIGHT, mix, smooth
from gear import Gear, pointing, turn_to
from gym import floor_mat, pullup_station, ring, tower
from moves.base import FLOOR_VIEWS
from moves.curls import fingers_together
from rig import blend, rx, ry, rz, unit
from studio import Exercise, Rep, Values


def cycle(*points):
    """A smooth repeating curve through (share of the cycle, value) points."""
    x, y = np.array(points, float).T
    curve = PchipInterpolator(np.concatenate([x - 1, x, x + 1]), np.tile(y, 3))
    return lambda p: float(curve(p % 1.0))


def pitch(turn):
    """Forward tilt of a rotation about the x axis."""
    return np.degrees(np.arctan2(turn[2, 1], turn[1, 1]))


# ---------------------------------------------------------------- hanging leg raise

ROPE = 0.0125
KIP = cycle((0, 5), (0.22, -9), (0.40, -6), (0.60, 80), (0.72, 88), (0.88, 42))      # legs whip up as the body swings forward


class HangingLegRaise(Exercise):
    """The body tilts just enough to keep its balance point under the bar as the legs come forward."""

    id = 'hanging-leg-raise'
    clock = Rep('lift-first', ready=0.8, first=1.5, hold=0.5, second=3.5, dip=0.1)
    planted = ()
    first_view = 'side'
    bar, grip, deep = 2.40, 0.275, 0.012
    defaults = dict(low=5.0, high=90.0, curl=20.0, arch=0.0, shrug=9.0, knees=4.0, tilt=None, legs=None)
    numbers = [('{legs:max}°', 'leg lift'), ('{curl:max}°', 'pelvis curl'), ('3.5 s', 'lowering'), ('0°', 'elbow bend')]
    show = {'swing': {'mark': ['root', 'foot.L']}, 'arch': {'mark': ['spine05']}, 'short': {'mark': ['foot.L']}}
    mistakes = {
        'swing': lambda u, t, ex: {'tilt': 15 * np.sin(2 * np.pi * t / 2.1), 'legs': KIP(t / 2.1), 'curl': 0.0, 'arch': 12 * np.sin(2 * np.pi * t / 2.1), 'shrug': 15.0},
        'arch': lambda u, t, ex: {'low': -15.0, 'curl': 7.0, 'arch': 26 * (1 - smooth((u - 0.30) / 0.5)), 'knees': 4 + 12 * (1 - smooth(u / 0.5))},
        'short': lambda u, t, ex: {'high': 48.0, 'curl': 0.0},
    }
    guides = [
        {'t': 'bones', 'ids': ['upperleg01.*', 'lowerleg01.*', 'foot.*'], 'both': 1, 'fault': ['swing', 'short']},
        {'t': 'bones', 'ids': ['root', 'spine04', 'spine03', 'spine02', 'spine01'], 'view': 'side', 'fault': ['arch']},
        {'t': 'arc', 'o': 'upperleg01.*', 'a': {'bone': 'upperleg01.*', 'p': [0, -0.3, 0], 'world': 1}, 'b': 'foot.*', 'metric': 'legs', 'label': 'Legs', 'view': 'side', 'r': 0.34, 'flip': -1},
        {'t': 'tag', 'at': {'bone': 'root', 'p': [0, 0.24, 0.24], 'world': 1}, 'text': 'Hips roll up', 'view': 'side', 'side': 1, 'from': 0.8, 'tone': 'brass',
         'wrong': {'swing': 'Swinging', 'arch': 'Hips stay down', 'short': 'Stopped halfway'}},
        {'t': 'tag', 'at': {'bone': 'spine04', 'p': [0, 0.12, 0.24], 'world': 1}, 'text': '', 'view': 'side', 'side': 1, 'to': 0.6, 'wrong': {'swing': 'Swinging', 'arch': 'Back arched'}},
        {'t': 'tag', 'at': {'bone': 'lowerarm01.*', 'p': [-0.06, 0, 0], 'world': 1}, 'text': 'Arms straight', 'view': 'front', 'tone': 'brass'},
    ]

    def setup(self, b):
        self.gear = Gear()
        pullup_station(self.gear, self.bar)
        self.tilt = 0.0

    def hang(self, b, tilt, legs, curl, k):
        """Everything below the bar, `tilt` degrees off plumb with the hips behind."""
        torso, pelvis = rx(tilt), tilt - curl
        b.trunk((0, 1, 0), rx(pelvis), torso, head=rx(tilt * 0.2 - 2))
        b.blades(retract=2, raise_=k.shrug)
        along, palm = torso @ UP, torso @ FORWARD
        wrist = np.array([self.grip, self.bar, 0]) - along * (b.HAND - self.deep) - palm * (b.PALM + 0.0155)
        reach = np.sqrt(b.upper ** 2 + b.fore ** 2 + 2 * b.upper * b.fore * np.cos(np.radians(1.5)))
        shoulder = b.blade('L', torso @ unit([0.13, 1, 0]))
        below = np.sqrt(reach ** 2 - (wrist[0] - shoulder[0]) ** 2)
        b.shift((wrist - along * below - shoulder) * [0, 1, 1])
        for s, sign in SIDES:
            b.hold(s, np.array([sign * self.grip, self.bar, 0]), LEFT, None, palm, torso @ unit([sign, -0.4, 0.25]), radius=0.0155, deep=self.deep)
            fingers_together(b, s)
            b.leg_by(s, flex=legs + pelvis + k.knees / 2, out=-2.3, knee=k.knees, ankle=-36)

    def pose(self, b, u, t, k):
        legs = mix(k.low, k.high, u) if k.legs is None else k.legs
        curl = 2 + (k.curl - 2) * smooth((u - 0.62) / 0.38) if k.curl else 0.0
        curl -= k.arch
        tilt = self.tilt if k.tilt is None else k.tilt
        self.hang(b, tilt, legs, curl, k)
        for _ in range(5 if k.tilt is None else 0):
            miss = b.centre_of_mass()[2]
            if abs(miss) < 0.0005:
                break
            tilt += np.degrees(miss / 0.95)
            self.hang(b, tilt, legs, curl, k)
        if k.tilt is None:
            self.tilt = tilt
        return {}

    def measure(self, b, u, t):
        leg = b.position('foot.L') - b.position('upperleg01.L')
        return {'legs': np.degrees(np.arctan2(leg[2], -leg[1])), 'curl': pitch(b.chest) - pitch(b.r('root')), 'elbow': b.elbow_angle('L'), 'tilt': pitch(b.chest)}


# ---------------------------------------------------------------- on the knees

def on_knees(b, knee, ankle, apart=0.125):
    """Shins back along the floor, laces down. `knee` and `ankle` are joint heights; the knees are at z = 0 and the hips a thigh's length away."""
    for s, sign in SIDES:
        back = np.sqrt(b.shank ** 2 - (ankle - knee) ** 2 - 0.012 ** 2)
        turn = rx(150) @ ry(-sign * b.foot_yaw)
        hip, joint, end = b.position(f'upperleg01.{s}'), np.array([sign * apart, knee, 0]), np.array([sign * (apart - 0.012), ankle, -back])
        line = unit(end - hip)
        b.leg_to(s, {'ankle': end, 'turn': turn, 'toe': turn, 'ahead': FORWARD, 'sign': sign}, knee=joint - hip - line * ((joint - hip) @ line))


def above_knees(b, knee, lean, apart=0.125):
    """Where the hips are when the thighs lean forward of upright by this much."""
    up = np.sqrt(b.thigh ** 2 - (apart - b['upperleg01.L'][0]) ** 2)
    return np.array([0, knee + up * np.cos(np.radians(lean)), up * np.sin(np.radians(lean))])


def rope_attachment(g, strand):
    """A two-ended rope: a clip on the cable and, in each hand, an end with a rubber stop. It bends where it leaves the fist."""
    top = g.group('clip')
    top.lathe([(0.012, -0.040), (0.021, -0.036), (0.021, 0.004), (0.012, 0.010)], (0, 0, 0), (0, 1, 0), 'iron', ghost=False)
    ring(top, (0, 0.028, 0), (1, 0, 0), 0.018)
    for s, sign in SIDES:
        end = g.group(f'rope{s}')
        end.rod((0, -0.080, 0), (0, 0.046, 0), ROPE, 'rope', ghost=False)
        end.lathe([(ROPE * np.cos(a), ROPE * np.sin(a)) for a in np.radians(np.arange(-89, 90, 12))], (0, 0.046, 0), (0, 1, 0), 'rope', ghost=False)
        end.lathe([(0.0135, -0.073), (0.021, -0.077), (0.0235, -0.089), (0.0225, -0.105), (0.014, -0.112), (0.001, -0.113)], (0, 0, 0), (0, 1, 0), 'rubber', ghost=False)
        g.cable((f'rope{s}', (0, 0.046, 0)), ('clip', (sign * 0.008, -0.034, 0)), r=ROPE, m='rope')


def grip_rope(b, s, point, ahead, inward, elbow, along):
    """Close a fist on a soft rope that runs on towards `ahead`. The hand leans to the rope as far as a wrist can; the rope bends the rest."""
    sign = 1 if s == 'L' else -1
    for _ in range(9):
        palm = unit(inward - along * (inward @ along))
        thumb = np.cross(palm, along) * sign
        off = np.degrees(np.arctan2(ahead @ along, ahead @ thumb))
        wrist = point - along * (b.HAND - 0.012) - palm * (b.PALM + ROPE)
        joint = b.reach(s, wrist, b.hand_rotation(s, along, palm), elbow)
        lean = np.radians(np.clip(off * 0.4, -14, 26))
        held, along = along, unit(unit(wrist - joint) * np.cos(lean) - thumb * np.sin(lean))
    across = lambda slant: thumb * np.cos(np.radians(slant)) + held * np.sin(np.radians(slant))  # noqa: E731
    # Solve the fingers at both ends of the rope's slant and blend, so they never jump between two solutions.
    slant, names, ends = np.clip(off * 0.6, 0, 30), [f'finger{f}-{i}.{s}' for f in range(1, 6) for i in range(1, 4)], []
    for angle in (0, 30):
        b.wrap(s, point, across(angle), ROPE)
        ends.append([b.r(n).copy() for n in names])
    for n, p, q in zip(names, *ends):
        b.set(n, blend(p, q, slant / 30))
    fingers_together(b, s)
    return across(slant)


# ---------------------------------------------------------------- cable crunch

class CableCrunch(Exercise):
    """Kneeling under a high pulley with the rope beside the head. Only the spine bends."""

    id = 'cable-crunch'
    clock = Rep('lift-first', ready=0.7, first=1.5, hold=1.0, second=2.5, dip=0.1)
    views = {**FLOOR_VIEWS, 'quarter': {'azimuth': 52, 'polar': 78}}
    first_view = 'side'
    strand = 0.38
    defaults = dict(lean=35.0, curl=60.0, tuck=14.0, hinge=0.0, sit=0.0, pull=0.0)
    numbers = [('{curl:max}°', 'curl through your back'), ('{drift:max}°', 'movement at the hips'), ('1 s', 'squeeze'), ('2.5 s', 'back up')]
    show = {'hinge': {'mark': ['upperleg01.L']}, 'sit': {'mark': ['root']}, 'arms': {'mark': ['wrist.L', 'lowerarm01.L']}}
    mistakes = {
        'hinge': lambda u, t, ex: {'curl': 8.0, 'tuck': 2.0, 'hinge': 50 * u},
        'sit': lambda u, t, ex: {'curl': 20.0, 'sit': u},
        'arms': lambda u, t, ex: {'curl': 18.0, 'tuck': 8.0, 'pull': u},
    }
    guides = [
        {'t': 'bones', 'ids': ['root', 'spine05', 'spine04', 'spine03', 'spine02', 'spine01', 'neck01'], 'view': 'side', 'fault': ['hinge', 'sit', 'arms']},
        {'t': 'bones', 'ids': ['upperleg01.*', 'lowerleg01.*'], 'view': 'side', 'fault': ['sit']},
        {'t': 'tag', 'at': {'bone': 'spine02', 'p': [0, 0.18, 0], 'world': 1}, 'text': 'Curl {curl}°', 'view': 'side', 'side': -1},
        {'t': 'tag', 'at': {'bone': 'upperleg01.*', 'p': [0, 0.30, 0.12], 'world': 1}, 'text': 'Hips stay put', 'view': 'side', 'side': -1, 'from': 0.4, 'tone': 'brass',
         'wrong': {'hinge': 'Folding at the hips', 'sit': 'Sitting back', 'arms': 'Arms pulling'}},
    ]

    def setup(self, b):
        g = self.gear = Gear()
        self.floor = floor_mat(g, 1.02, 0.66, z=-0.26)
        self.tower = tower(g, (0, 0, 0.82), -FORWARD, 2.05, reach=0.30)
        g.world.beam((0, 2.05, 0.745), (0, 2.05, 0.585), 0.036, 0.05, 'steel')       # the pulley stands clear of the stack and his head
        rope_attachment(g, self.strand)
        g.cable(self.tower['out'], ('clip', (0, 0.048, 0)))

    def pose(self, b, u, t, k):
        pelvis = k.lean + k.hinge
        chest = pelvis + k.curl * u
        b.trunk(above_knees(b, self.floor + 0.040, -17 - 43 * k.sit), rx(pelvis), rx(chest), head=rx(chest + k.tuck * u))
        on_knees(b, self.floor + 0.040, self.floor + 0.062)
        b.blades(retract=5, raise_=-6)
        head, skull, out = b.r('head'), b.position('head'), self.tower['out']
        pull = smooth(k.pull)
        hands, axes = {}, {}
        for s, sign in SIDES:
            beside = skull + head @ np.array([sign * 0.133, 0.044, 0.050])
            low = b.position('spine01') + b.chest @ np.array([sign * 0.140, 0.03, 0.225])
            hands[s] = mix(beside, low, pull)
        ahead = unit(out - (hands['L'] + hands['R']) / 2)
        for s, sign in SIDES:
            towards = unit(ahead - LEFT * sign * 0.30)
            elbow = b.chest @ unit(mix(np.array([sign * 0.15, -0.60, 0.80]), np.array([sign * 0.45, -0.9, -0.25]), pull))
            axes[s] = grip_rope(b, s, hands[s], towards, head @ -LEFT * sign, elbow, b.chest @ unit([-sign * 0.1, 1, -0.2]))
        tops = [hands[s] + axes[s] * 0.046 for s, _ in SIDES]
        middle = (tops[0] + tops[1]) / 2
        clip = middle + unit(out - middle) * np.sqrt(self.strand ** 2 - (tops[0][0] - 0.008) ** 2)
        turn = pointing(clip, out)
        places = {'clip': (clip + turn @ np.array([0, 0.034, 0]), turn), **self.pulled(self.tower, clip)}
        for s, _ in SIDES:
            places[f'rope{s}'] = (hands[s], turn_to(np.cross(LEFT, axes[s]), axes[s]))
        return places

    def measure(self, b, u, t):
        curl = pitch(b.chest) - pitch(b.r('root'))
        hip = b.hip_angle('L')
        self.hip = hip if u == 0 and not hasattr(self, 'hip') else getattr(self, 'hip', hip)
        return {'curl': curl, 'hip': hip, 'drift': abs(hip - self.hip), 'knee': b.knee_angle('L'), 'elbow': b.elbow_angle('L'), 'lean': b.lean()}


# ---------------------------------------------------------------- ab wheel

WHEEL = 0.095


def ab_wheel(g):
    """A treaded wheel that rolls ('wheel') on an axle with two foam grips ('axle'), both centred on the axle."""
    w = g.group('wheel')
    w.lathe([(0.070, -0.022), (0.086, -0.024), (0.0915, -0.016), (0.0915, 0.016), (0.086, 0.024), (0.070, 0.022)], (0, 0, 0), LEFT, 'rubber', ghost=False)
    w.lathe([(0.064, -0.0235), (0.072, -0.0235), (0.072, 0.0235), (0.064, 0.0235), (0.064, -0.0235)], (0, 0, 0), LEFT, 'brass', ghost=False)
    w.lathe([(0.008, -0.026), (0.023, -0.026), (0.025, -0.020), (0.025, 0.020), (0.023, 0.026), (0.008, 0.026)], (0, 0, 0), LEFT, 'plastic', ghost=False)
    for i in range(5):
        turn = rx(72 * i)
        w.box((0.030, 0.046, 0.018), turn @ np.array([0, 0.044, 0]), turn, 'steel', 0.004, ghost=False)
    for i in range(20):
        turn = rx(18 * i)
        w.box((0.040, 0.008, 0.013), turn @ np.array([0, WHEEL - 0.004, 0]), turn, 'rubber', 0.002, ghost=False)
    a = g.group('axle')
    a.rod((-0.19, 0, 0), (0.19, 0, 0), 0.0075, 'chrome', ghost=False)
    for side in (1, -1):
        a.rod((side * 0.062, 0, 0), (side * 0.184, 0, 0), 0.0155, 'plastic', round_=True, ghost=False)
        for x in (0.034, 0.181):
            a.lathe([(0.008, 0), (0.0195, 0.001), (0.0205, 0.005), (0.0195, 0.009), (0.008, 0.010)], (side * x, 0, 0), (side, 0, 0), 'iron', ghost=False)


class AbWheelRollout(Exercise):
    """Pivots on the knees. Hips and shoulders open together, and the wheel goes wherever straight arms put it."""

    id = 'ab-wheel-rollout'
    clock = Rep('lower-first', ready=0.7, first=3.0, hold=0.5, second=2.0, dip=0.2)
    views = FLOOR_VIEWS
    first_view = 'side'
    apart, pad = 0.122, 0.035
    far = (76.0, 70.0)           # thighs and chest at full reach, degrees from upright
    defaults = dict(thigh=None, chest=None, wheel=None, tuck=10.0, nod=0.0)
    show = {'sag': {'mark': ['spine05']}, 'behind': {'mark': ['upperleg01.L']}, 'lead': {'mark': ['root']}}
    mistakes = {
        'sag': lambda u, t, ex: ex.sag(u, smooth((u - 0.58) / 0.38) if t < 4.0 else smooth((u - 0.30) / 0.45)),
        'behind': lambda u, t, ex: {'thigh': 13 * u, 'chest': mix(ex.first, 88, u), 'tuck': 10 - 4 * u},
        'lead': lambda u, t, ex: ex.rock((t - 4.2) / 2.0) if t > 4.2 else {},
    }
    numbers = [('{reach:max}°', 'arms to torso at full reach'), ('{travel:max} cm', 'wheel travel'), ('3 s', 'roll out'), ('2 s', 'pull back')]
    guides = [
        {'t': 'line', 'a': 'lowerleg01.*', 'b': 'upperarm01.*', 'view': 'side', 'from': 0.6},
        {'t': 'bones', 'ids': ['lowerleg01.*', 'upperleg01.*', 'upperarm01.*', 'wrist.*'], 'view': 'side', 'fault': ['sag', 'behind', 'lead']},
        {'t': 'tag', 'at': {'group': 'axle', 'p': [0, 0.86, -0.06]}, 'text': 'Arms {reach}°', 'view': 'side', 'side': -1, 'take': 'good'},
        {'t': 'tag', 'at': {'bone': 'root', 'p': [0, 0.32, 0.12], 'world': 1}, 'text': 'Hips tucked', 'view': 'side', 'side': -1, 'from': 0.45, 'tone': 'brass',
         'wrong': {'sag': 'Back sagging', 'behind': 'Hips left behind', 'lead': 'Hips going first'}},
    ]

    def setup(self, b):
        g = self.gear = Gear()
        g.world.box((0.60, self.pad, 0.28), (0, self.pad / 2, -0.045), None, 'mat', 0.012, ghost=False)
        ab_wheel(g)
        # Start with the arms straight down, so the shoulders are right above the wheel.
        lo, hi = 40.0, 85.0
        for _ in range(24):
            self.first = (lo + hi) / 2
            self.body(b, 0, self.first, 10, 0)
            lo, hi = (self.first, hi) if np.isnan(self.axle(b)) else (lo, self.first)
        self.body(b, 0, hi, 10, 0)
        self.first = hi
        self.home = self.axle(b)
        shares = np.linspace(0, 1, 30)
        way = []
        for x in shares:
            self.body(b, mix(0, self.far[0], x), mix(self.first, self.far[1], x), 10, 0)
            way.append(self.axle(b))
        self.length = way[-1] - way[0]
        self.share = PchipInterpolator((np.array(way) - way[0]) / self.length, shares)

    def angles(self, u):
        """Thigh and chest angle at this much of the wheel's travel."""
        share = float(self.share(u))
        return mix(0, self.far[0], share), mix(self.first, self.far[1], share)

    def sag(self, u, amount):
        thigh, chest = self.angles(u)
        return {'thigh': thigh + 7.5 * amount, 'chest': chest - 24 * amount, 'tuck': 10 - 46 * amount, 'nod': -6 * amount}

    def rock(self, x):
        """The hips shoot back to nearly above the knees, then the arms drag the wheel in."""
        out, middle, early, late = self.home + self.length, self.home + 0.74, smooth(x / 0.27), smooth((x - 0.16) / 0.84)
        return {'thigh': self.far[0] - 59 * early - (self.far[0] - 59) * late, 'wheel': mix(out, middle, early) - (middle - self.home) * late}

    def body(self, b, thigh, chest, tuck, nod):
        knee = self.pad + 0.036 + 0.014 * smooth((thigh - 30) / 46)          # he rolls forward off the kneecaps
        b.trunk(above_knees(b, knee, thigh), rx(chest - tuck), rx(chest), head=rx(chest + 6 - nod - 0.12 * thigh))
        on_knees(b, knee, 0.062)
        b.blades(retract=-10, raise_=-5)

    def hands(self, arm):
        """(along, palm) of a hand pressing down on the handle at the end of an arm that slopes `arm` degrees forward of straight down."""
        turn = rx(-(arm + mix(24, 6, np.clip(arm / 72, 0, 1))))
        return turn @ -UP, turn @ -FORWARD

    def axle(self, b):
        """How far forward the axle is when it sits on the floor at the end of straight arms (nan if they cannot reach the floor)."""
        reach = np.sqrt(b.upper ** 2 + b.fore ** 2 + 2 * b.upper * b.fore * np.cos(np.radians(3)))
        line, self.arm = -UP, 0.0
        for _ in range(16):
            along, palm = self.hands(self.arm)
            wrist = np.array([self.apart, WHEEL, 0]) - along * (b.HAND - 0.012) - palm * (b.PALM + 0.0155)
            shoulder = b.blade('L', line)
            drop, side = shoulder[1] - wrist[1], wrist[0] - shoulder[0]
            left = reach ** 2 - drop ** 2 - side ** 2
            ahead = np.sqrt(max(left, 0))
            line = unit([side, -drop, ahead])
            self.arm = np.degrees(np.arctan2(ahead, drop))
        return shoulder[2] + ahead - wrist[2] if left >= 0 else np.nan

    def pose(self, b, u, t, k):
        thigh, chest = self.angles(u)
        thigh, chest = thigh if k.thigh is None else k.thigh, chest if k.chest is None else k.chest
        if k.wheel is not None:
            lo, hi = self.first - 12, 112.0
            for _ in range(22):
                chest = (lo + hi) / 2
                self.body(b, thigh, chest, k.tuck, k.nod)
                z = self.axle(b)
                lo, hi = (chest, hi) if np.isnan(z) or z < k.wheel else (lo, chest)
            chest = hi
        self.body(b, thigh, chest, k.tuck, k.nod)
        z = self.axle(b)
        at = np.array([0, WHEEL, z])
        along, palm = self.hands(self.arm)
        for s, sign in SIDES:
            b.hold(s, at + LEFT * sign * self.apart, LEFT, along, palm, unit([sign, 0.25, -0.35]), radius=0.0155, deep=0.012)
            fingers_together(b, s)
        return {'wheel': (at, rx(np.degrees((z - self.home) / WHEEL))), 'axle': (at, UPRIGHT)}

    def measure(self, b, u, t):
        z = b.position('wrist.L')[2]
        self.base = z if u == 0 and not hasattr(self, 'base') else getattr(self, 'base', z)
        arm, torso = b.position('wrist.L') - b.position('upperarm01.L'), b.position('upperleg01.L') - b.position('upperarm01.L')
        reach = np.degrees(np.arccos(unit(arm * [0, 1, 1]) @ unit(torso * [0, 1, 1])))
        return {'reach': reach, 'travel': (z - self.base) * 100, 'hip': b.hip_angle('L'), 'knee': b.knee_angle('L')}


# ---------------------------------------------------------------- pallof press

def strap_handle(group, half=0.064, straight=0.085, depth=0.180):
    """A single cable handle: a rubber grip along y and two webbing straps that meet at a ring, (0, 0, depth) towards the cable."""
    group.rod((0, -half, 0), (0, half, 0), 0.0155, 'rubber', ghost=False)
    for side in (1, -1):
        group.rod((0, side * half, 0), (0, side * (half + 0.006), 0), 0.0185, 'iron', ghost=False)
        group.beam((0, side * (half + 0.004), -0.012), (0, side * (half + 0.004), straight), 0.026, 0.0045, 'belt', r=0.002, ghost=False)
        group.beam((0, side * (half + 0.004), straight - 0.002), (0, side * 0.006, depth), 0.026, 0.0045, 'belt', r=0.002, ghost=False)
    ring(group, (0, 0, depth + 0.012), (0, 1, 0), 0.017)


class PallofPress(Exercise):
    """Side-on to a cable. Only the arms move; the trunk's job is to stay exactly where it is."""

    id = 'pallof-press'
    clock = Rep('lift-first', ready=0.8, first=1.5, hold=2.0, second=2.0, dip=0.1)
    first_view = 'quarter'
    height, pulley_x = 1.30, -1.20
    include = [(-1.30, 1.45, 0.6)]
    defaults = dict(turn=0.0, lean=0.0, flare=0.0, knee=18.0)
    numbers = [('{turn:max}°', 'torso turn'), ('{cable:far}°', 'cable to your arms'), ('2 s', 'hold at full reach'), ('{press:max} cm', 'press distance')]
    show = {'turn': {'view': 'front', 'mark': ['wrist.L']}, 'lean': {'view': 'front', 'mark': ['spine01']}, 'flare': {'mark': ['spine04']}}
    mistakes = {
        'turn': lambda u, t, ex: {'turn': 24 * smooth(u * 1.1)},
        'lean': lambda u, t, ex: {'lean': 13 * smooth(u * 1.6)},
        'flare': lambda u, t, ex: {'flare': smooth((u - 0.15) / 0.8)},
    }

    def setup(self, b):
        g = self.gear = Gear()
        strap_handle(g.group('handle'))
        k = Values(self.defaults)
        self.stand(b, k, 0)
        bone = b.region('breastbone', ('spine01', 'spine02', 'spine03'), lambda p, n: (n[:, 2] > 0.5) & (np.abs(p[:, 0]) < 0.05) & (np.abs(p[:, 1] - self.height) < 0.07))
        self.near = b.touch(bone, FORWARD) + 0.039
        # Full reach leaves the elbows just short of locked.
        self.stand(b, k, 1)
        lo, hi = 0.3, 0.9
        for _ in range(20):
            self.out = (lo + hi) / 2
            self.hands(b, np.array([0, self.height, self.out]), 1)
            lo, hi = (lo, self.out) if min(b.elbow_angle('L'), b.elbow_angle('R')) < 3 else (self.out, hi)
        self.tower = tower(g, (self.pulley_x - 0.13, 0, self.out), LEFT, self.height)
        g.cable(self.tower['out'], ('handle', (0, 0, 0.205)))
        self.guides = [
            {'t': 'line', 'a': [0, 0.02, self.near], 'b': [0, 1.78, self.near], 'view': 'front'},
            {'t': 'path', 'group': 'handle', 'view': 'side'},
            {'t': 'bones', 'ids': ['upperarm01.*', 'lowerarm01.*', 'wrist.*'], 'both': 1, 'fault': ['turn']},
            {'t': 'bones', 'ids': ['root', 'spine04', 'spine03', 'spine02', 'spine01', 'neck01'], 'fault': ['lean', 'flare']},
            {'t': 'tag', 'at': {'bone': 'lowerarm01.*', 'p': [0, -0.24, 0.12], 'world': 1}, 'text': 'Elbow {elbow}°', 'view': 'side', 'side': 1},
            {'t': 'tag', 'at': {'bone': 'spine03', 'p': [0, -0.08, 0.14], 'world': 1}, 'text': 'Ribs over hips', 'view': 'side', 'side': 1, 'from': 0.5, 'tone': 'brass', 'wrong': {'flare': 'Back arching'}},
            {'t': 'tag', 'at': {'bone': 'root', 'p': [-0.18, 0, 0], 'world': 1}, 'text': 'Stay square', 'view': 'front', 'side': -1, 'from': 0.5, 'tone': 'brass',
             'wrong': {'turn': 'Turning', 'lean': 'Leaning'}},
        ]

    def stand(self, b, k, u):
        tip, twist = rz(-k.lean), ry(-k.turn)
        feet = {s: b.foot(s, 0.21, 0, toes=3, heel=1.1 * k.lean if s == 'R' else 0) for s, _ in SIDES}
        pelvis = ry(-0.5 * k.turn) @ rz(-0.35 * k.lean) @ rx(5 + 18 * k.flare)
        chest = twist @ tip @ rx(2 - 14 * k.flare)
        b.stand(feet, pelvis, chest, head=ry(-0.5 * k.turn) @ rz(-0.3 * k.lean) @ rx(1), knee=k.knee, z=-0.045 + 0.012 * k.flare, x=0.005 * k.lean)
        b.blades(retract=mix(3, -5, u), raise_=-3 + 13 * k.flare)

    def hands(self, b, at, u):
        """The far hand holds the grip, the near hand wraps over it. Grip and hands tilt and turn together to stay in line with the forearms."""
        tilt = b.chest @ rx(-mix(14, -8, u))
        for s, sign, radius, last in (('L', 1, 0.0155, 23), ('R', -1, 0.037, 12)):
            hand = tilt @ ry(-sign * mix(56, last, smooth(u * 1.15)))
            b.hold(s, at, tilt @ UP, hand @ FORWARD, hand @ -LEFT * sign, b.chest @ unit([sign * 0.42, -1, -0.05]), radius=radius, deep=0.012)
            fingers_together(b, s)
        return tilt @ UP

    def pose(self, b, u, t, k):
        self.stand(b, k, u)
        at = np.array([0, self.height, mix(self.near, self.out - 0.03 * k.flare, u)])       # shrugged shoulders reach less far
        if k.turn or k.lean or k.flare:
            # The hands stay in front of the breastbone wherever the chest has gone.
            here, chest = b.position('spine01'), b.chest
            self.stand(b, Values(self.defaults), u)
            at = here + chest @ b.chest.T @ (at - b.position('spine01'))
            self.stand(b, k, u)
        self.at = at
        turn = turn_to(self.tower['out'] - at, self.hands(b, at, u))
        # The cable runs twice through the column, so the plates move half as far as the handle.
        return {'handle': (at, turn), 'stack': (np.array([0, (np.linalg.norm(at - self.tower['out']) - 0.205) / 2, 0]), UPRIGHT)}

    def measure(self, b, u, t):
        arms, cable = self.at - (b.position('upperarm01.L') + b.position('upperarm01.R')) / 2, self.tower['out'] - self.at
        return {'turn': abs(np.degrees(np.arctan2(b.chest[0, 2], b.chest[2, 2]))), 'cable': np.degrees(np.arccos(unit(arms * [1, 0, 1]) @ unit(cable * [1, 0, 1]))),
                'press': (self.at[2] - self.near) * 100, 'elbow': b.elbow_angle('L'), 'knee': b.knee_angle('L')}
