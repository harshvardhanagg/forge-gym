"""Triceps work with still upper arms: cable pushdowns, skull crushers, overhead extensions and kickbacks."""
import numpy as np
from scipy.interpolate import CubicSpline

from body import FORWARD, LEFT, SIDES, SUPINE, UP, mix, smooth
from gear import Gear, pointing
from gym import bench, dumbbell, ez_bar, ring, straight_handle, tower
from moves.base import LYING, LYING_LABELS, Standing, fault, on_bench
from rig import axis_angle, blend, rx, unit
from studio import Exercise, Rep, Values


class Arm:
    """One arm that bends at the elbow while the upper arm stays exactly where it is.

    The upper arm is swung `ahead` degrees forward from hanging (180 points up, -90 points back) and the forearm bends on in the same direction,
    ending with the wrist `wrist_x` from the midline. `out` slants the upper arm sideways; left alone, it lines up with the wrist so the arm can
    straighten fully. `wing` swings the elbow out to the side without moving the hand.
    """

    def __init__(self, b, s, sign, ahead, bend, wrist_x, out=None, wing=0.0):
        self.b, self.s = b, s
        a = np.radians(ahead)
        aim = lambda out: unit([sign * out, -np.cos(a), np.sin(a)])  # noqa: E731
        if out is None:
            out = 0.0
            for _ in range(3):
                out = (wrist_x - abs(b.blade(s, aim(out))[0])) / (b.upper + b.fore)
        upper = aim(out)
        shoulder = b.blade(s, upper)
        elbow = shoulder + upper * b.upper
        side = (sign * wrist_x - elbow[0]) / b.fore
        flat, across = np.sqrt(1 - side ** 2), np.sqrt(1 - upper[0] ** 2)
        turn = a + np.arccos(np.clip((np.cos(np.radians(bend)) - upper[0] * side) / (flat * across), -1, 1))
        self.fore = np.array([side, -np.cos(turn) * flat, np.sin(turn) * flat])
        wrist = elbow + self.fore * b.fore
        swing = axis_angle(wrist - shoulder, sign * wing)
        self.joints = shoulder, shoulder + swing @ (elbow - shoulder), wrist
        self.back = swing @ [0, -np.sin(a), -np.cos(a)]          # the way the elbow points

    def pose(self, along, palm):
        """Set the arm with the hand pointing `along` and its palm facing `palm`."""
        self.b._arm(self.s, *self.joints, self.b.hand_rotation(self.s, along, palm), self.back)

    def hold(self, axis, along, palm, radius=0.0145, deep=0.0, close=True):
        """Put a handle in the hand and return the middle of the grip. `deep` seats it nearer the wrist; `close` wraps the fingers round it."""
        self.pose(along, palm)
        grip = self.joints[2] + along * (self.b.HAND - deep) + palm * (self.b.PALM + radius)
        if close:
            self.b.wrap(self.s, grip, axis, radius)
        return grip


def beside(ahead, axis):
    """The part of direction `ahead` at right angles to `axis`."""
    return unit(ahead - axis * (ahead @ axis))


# ---------------------------------------------------------------- cable pushdowns

class Pushdown(Standing):
    """Elbows pinned to the ribs under a high pulley, so only the forearms move."""

    clock = Rep('lift-first', ready=0.7, first=1.5, hold=0.5, second=2.0)
    defaults = {**Standing.defaults, 'width': 0.14, 'knee': 10, 'lean': 5.0, 'ahead': 13.0, 'low': 90.0, 'high': 2.0, 'bend': None, 'roll': 0.0, 'hunch': 0.0}
    hips = 0.042
    first_view = 'quarter'
    views = {'quarter': {'azimuth': 60, 'polar': 78}}            # from the side of the column, which would hide him at the usual angle
    reach = 0.30                                                  # toes to the line of the cable

    def setup(self, b):
        self.gear = Gear()
        self.tower = tower(self.gear, (0, 0, 0.208 + self.reach + 0.13), -FORWARD, 2.06)
        self.attach(self.gear)

    def stand(self, b, k):
        feet = {s: b.foot(s, k.width, 0, toes=k.toes) for s, _ in SIDES}
        pelvis, chest, head = rx(k.lean * 0.6 - k.hunch * 0.5), rx(k.lean + k.hunch * 0.5), rx(k.lean * 0.3 + k.hunch * 1.5)
        b.stand(feet, pelvis, chest, head=head, knee=k.knee, z=self.hips - 0.0035 * k.lean)
        b.blades(retract=1 - k.roll, raise_=-4)

    def bend(self, u, k):
        return mix(k.low, k.high, u) if k.bend is None else k.bend

    def pump(self, t):
        """The drifting elbow: forward and up as the weight rises, then swung back to the ribs for the next push."""
        _, start, end = self.clock.phases[3]
        p, pinned = (t - start) / (end - start), self.defaults['ahead']
        if p <= 0:
            return {}
        drift, settle = smooth(p / 0.74), smooth((p - 0.76) / 0.24)
        late = 6 * np.sin(np.pi * min(p / 0.75, 1))           # the elbows follow a little behind, which keeps his hands out of the column
        return {'ahead': mix(mix(pinned, 43, drift) - late, pinned, settle), 'bend': mix(mix(2, 110, drift), 90, settle)}

    def measure(self, b, u, t):
        return {'elbow': b.elbow_angle('L'), 'lean': b.lean()}


UNDER_ELBOW = {'bone': 'lowerarm01.*', 'p': [0, -0.13, -0.15], 'world': 1}
BEHIND_BACK = {'bone': 'spine02', 'p': [0, 0, -0.14], 'world': 1}


class TricepPushdown(Pushdown):
    """His thighs are deep from front to back, so straight arms clear them with the upper arms 13 degrees forward of vertical."""

    id = 'tricep-pushdown'
    defaults = {**Pushdown.defaults, 'wrist': 0.0, 'wing': 0.0}
    first_view = 'side'
    numbers = [('{elbow:start}°', 'elbow bend at the start'), ('1.5 s', 'push down'), ('2 s', 'slow return')]
    show = {'elbows': {'mark': ['lowerarm01.L']}, 'lean': {'mark': ['spine02']}, 'wrists': {'mark': ['wrist.L']}}
    mistakes = {
        'elbows': lambda u, t, ex: ex.pump(t),
        'lean': lambda u, t, ex: {'lean': 5 + 33 * smooth(u), 'ahead': 13 - 37 * smooth(u), 'high': 38.0, 'roll': 14 * smooth(u), 'wing': 70 * smooth(u * 1.3)},
        'wrists': lambda u, t, ex: {'wrist': 45 * smooth(t / 0.6) * (1 - smooth((t - 4.1) / 0.6))},
    }
    guides = [
        {'t': 'bones', 'ids': ['root', 'spine03', 'spine01', 'neck01'], 'view': 'side', 'take': 'lean', 'fault': ['lean']},
        {'t': 'bones', 'ids': ['upperarm01.*', 'lowerarm01.*', 'wrist.*', 'finger3-1.*'], 'both': 1, 'fault': ['elbows', 'wrists']},
        {'t': 'path', 'group': 'bar', 'view': 'side'},
        {'t': 'tag', 'at': {'bone': 'lowerarm01.*', 'p': [0, 0, -0.15], 'world': 1}, 'text': 'Elbow {elbow}°', 'view': 'side', 'side': -1},
        {'t': 'tag', 'at': 'lowerarm01.*', 'text': 'Elbows pinned', 'view': 'front', 'tone': 'brass', 'wrong': {'elbows': 'Elbows drifting', 'lean': 'Elbows wide'}},
        fault('elbows', 'Elbows drift', UNDER_ELBOW, side=-1), fault('lean', 'Leaning over it', BEHIND_BACK, side=-1), fault('wrists', 'Wrists bend', 'finger3-1.*'),
    ]

    def attach(self, g):
        straight_handle(g.group('bar'), 0.225)
        g.cable(self.tower['out'], ('bar', (0, 0.066, 0)))

    def pose(self, b, u, t, k):
        self.stand(b, k)
        for s, sign in SIDES:
            arm = Arm(b, s, sign, k.ahead, self.bend(u, k), 0.162, wing=k.wing)
            along = rx(-k.wrist) @ arm.fore
            grip = arm.hold(LEFT, along, unit(np.cross(LEFT, along)))
        bar = grip * [0, 1, 1]
        turn = pointing(bar, self.tower['out'])
        return {'bar': (bar, turn), **self.pulled(self.tower, bar + turn @ np.array([0, 0.066, 0]))}


def twisted(group, a, b, r, pitch=0.055):
    """A three-strand rope from a to b, with a rounded end at b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    line, length = unit(b - a), np.linalg.norm(b - a)
    side = unit(np.cross(line, [0.3, 0.2, 1]))
    steps = max(4, int(length / pitch * 10))
    for strand in range(3):
        points = [a + line * length * i / steps + axis_angle(line, 120 * strand + 360 * length * i / steps / pitch) @ side * r * 0.48 for i in range(steps + 1)]
        group.tube(points, r * 0.56, 'rope', bend=0.0, ghost=False)
    group.lathe([(r * np.cos(i), r * np.sin(i)) for i in np.radians(np.arange(-90, 91, 30))], b, line, 'rope', ghost=False)


def lie_along(axis, ahead):
    """A rotation whose y axis runs along `axis`, with z as near to `ahead` as possible."""
    y = unit(axis)
    z = beside(ahead, y)
    return np.stack([np.cross(y, z), y, z], axis=1)


class RopePushdown(Pushdown):
    """Each half of the rope runs straight from the clip to the thumb, bends there and passes through the fist to its knob.

    A rope has to clear his thighs as it opens, so it is about 38 cm a side.
    """

    id = 'rope-pushdown'
    defaults = {**Pushdown.defaults, 'ahead': 5.0, 'split': 1.0, 'u': None}
    reach = 0.35
    rope, length = 0.0125, 0.24                          # thickness, and how far it runs from the clip to the thumb
    thumb, knob = 0.046, 0.066                           # from the middle of the grip to the bend at the thumb, and to the knob
    numbers = [('{elbow:start}°', 'elbow bend at the start'), ('{apart:far} cm', 'hands apart at the end'), ('2 s', 'slow return')]
    show = {'elbows': {'mark': ['lowerarm01.L']}, 'hunch': {'mark': ['spine01']}, 'short': {'mark': ['lowerarm01.L']}}
    mistakes = {
        'elbows': lambda u, t, ex: ex.pump(t),
        'hunch': lambda u, t, ex: {'lean': 5 + 20 * smooth((u - 0.35) / 0.65), 'hunch': 22 * smooth((u - 0.35) / 0.65), 'roll': 16 * smooth((u - 0.35) / 0.65)},
        'short': lambda u, t, ex: {'high': 35.0, 'split': 0.0, 'u': ex.bounce(t)},
    }
    guides = [
        {'t': 'bones', 'ids': ['root', 'spine04', 'spine03', 'spine02', 'spine01', 'neck01'], 'view': 'side', 'take': 'hunch', 'fault': ['hunch']},
        {'t': 'bones', 'ids': ['upperarm01.*', 'lowerarm01.*', 'wrist.*'], 'both': 1, 'fault': ['elbows', 'short']},
        {'t': 'path', 'group': 'endL', 'view': 'side'},
        {'t': 'tag', 'at': {'bone': 'lowerarm01.*', 'p': [0, 0, -0.15], 'world': 1}, 'text': 'Elbow {elbow}°', 'view': 'side', 'side': -1},
        {'t': 'tag', 'at': 'wrist.*', 'text': '{apart} cm apart', 'view': 'front', 'from': 0.8, 'tone': 'brass'},
        fault('elbows', 'Elbows drift', UNDER_ELBOW, side=-1), fault('hunch', 'Back rounds', BEHIND_BACK, side=-1), fault('short', 'Stops short', 'wrist.*'),
    ]

    def bounce(self, t):
        """Straight back up from the bottom, with no pause."""
        (_, _, a), (_, _, b), (_, _, c), (_, _, d) = self.clock.phases
        turn = (b + c) / 2
        return smooth((t - a) / (turn - a)) if t < turn else 1 - smooth((t - turn) / (d - turn))

    def setup(self, b):
        super().setup(b)
        # The rope shifts in the hands as they part, so solve the fists at both ends of the rep and blend between them.
        self.fists = []
        self.fists = [self.fist(b, u) for u in (0.0, 1.0)]

    def fist(self, b, u):
        self.pose(b, u, 0.0, Values(self.defaults))
        return {n: b.r(f'wrist.{n[-1]}').T @ b.r(n) for n in b.names if n.startswith('finger')}

    def attach(self, g):
        clip = g.group('clip')
        ring(clip, (0, 0.014, 0), r=0.024)
        clip.lathe([(0.0028, 0), (0.0065, 0.002), (0.0065, 0.020), (0.0028, 0.024)], (0, 0.044, 0), m='chrome', ghost=False)
        g.cable(self.tower['out'], ('clip', (0, 0.05, 0)))
        stopper = [(0.001, -0.034), (0.017, -0.033), (0.023, -0.027), (0.0245, -0.018), (0.023, -0.008), (0.017, -0.001), (0.001, 0)]
        for s, _ in SIDES:
            half, end = g.group(f'rope{s}'), g.group(f'end{s}')                     # y runs up each piece, towards the clip
            twisted(half, (0, 0, 0), (0, self.length, 0), self.rope)
            twisted(end, (0, -self.knob - 0.004, 0), (0, self.thumb, 0), self.rope)
            end.lathe(stopper, (0, -self.knob, 0), m='rubber', ghost=False)

    def pose(self, b, u, t, k):
        u = u if k.u is None else k.u
        self.stand(b, k)
        split = smooth((u - 0.50) / 0.42) * k.split                                  # the hands part as they come down to the thighs
        places, tops = {}, []
        for s, sign in SIDES:
            arm = Arm(b, s, sign, k.ahead, self.bend(u, k), mix(0.108, 0.253, split), mix(-0.02, 0.075, split))
            fore = arm.fore
            palm = axis_angle(fore, sign * 26 * split) @ beside(-LEFT * sign, fore)    # palms face each other, then the thighs
            thumb = np.cross(palm, fore) * sign
            # At the bottom the thumb side tips up towards the clip and the rope settles into the web of the thumb.
            tip, lay = np.radians(16 * split), np.radians(mix(8, -10, split))
            along = fore * np.cos(tip) + thumb * np.sin(tip)
            axis = np.cross(palm, along) * sign * np.cos(lay) + along * np.sin(lay)
            grip = arm.hold(axis, along, palm, self.rope, 0.010 * split, close=not self.fists)
            tops.append(grip + axis * self.thumb)
            places[f'end{s}'] = (grip, lie_along(axis, palm))
        for n, turn in self.fists[0].items() if self.fists else ():
            b.set(n, b.r(f'wrist.{n[-1]}') @ blend(turn, self.fists[1][n], split))
        low, out = (tops[0] + tops[1]) / 2, self.tower['out']
        clip = low + unit(out - low) * np.sqrt(self.length ** 2 - tops[0][0] ** 2)
        for (s, _), top in zip(SIDES, tops):
            places[f'rope{s}'] = (clip, lie_along(top - clip, FORWARD))
        places['clip'] = (clip, pointing(clip, out))
        self.apart = abs(places['endL'][0][0] - places['endR'][0][0]) * 100
        return {**places, **self.pulled(self.tower, clip)}

    def measure(self, b, u, t):
        return {**super().measure(b, u, t), 'apart': self.apart}


# ---------------------------------------------------------------- arms overhead

class Extension(Exercise):
    """Lower first, by bending only the elbows, then straighten them."""

    clock = Rep('lower-first', ready=0.8, first=2.5, hold=0.3, second=1.5, dip=0.3)
    first_view = 'side'

    def rise(self, t):
        """Progress of the press up, 0 to 1."""
        _, a, b = self.clock.phases[3]
        return float(np.clip((t - a) / (b - a), 0, 1))

    def rock(self, u, t, back, over):
        """Upper arms that tip `back` degrees on the way down and swing `over` to the other side on the way up."""
        w = self.rise(t)
        return mix(back * smooth(u), -over * (1 - smooth((w - 0.72) / 0.28)), smooth(w / 0.7))


class SkullCrusher(Extension):
    """Upper arms tipped back a little and still; the bar swings on an arc to just past the top of the head."""

    id = 'skull-crusher'
    views, labels = LYING, LYING_LABELS
    defaults = dict(tilt=10.0, low=3.0, high=115.0, wing=0.0, arch=0.0)              # 115 degrees leaves the bar 5 cm clear of his head
    numbers = [('{elbow:max}°', 'elbow bend at the bottom'), ('{tilt:max}°', 'upper arm tilt'), ('2.5 s', 'lowering')]
    show = {'flare': {'view': 'back', 'mark': ['lowerarm01.L', 'lowerarm01.R']}, 'rock': {'mark': ['lowerarm01.L']}, 'arch': {'mark': ['spine04']}}
    mistakes = {
        'flare': lambda u, t, ex: {'wing': 36 * smooth(u * 1.5)},
        'rock': lambda u, t, ex: {'high': 92.0, 'tilt': 10 + ex.rock(u, t, 35, 20)},
        'arch': lambda u, t, ex: {'arch': smooth(ex.rise(t) / 0.32) * (1 - smooth((ex.rise(t) - 0.64) / 0.36))},
    }
    guides = [
        {'t': 'bones', 'ids': ['root', 'spine04', 'spine03', 'spine02', 'spine01'], 'view': 'side', 'take': 'arch', 'fault': ['arch']},
        {'t': 'bones', 'ids': ['upperarm01.*', 'lowerarm01.*', 'wrist.*'], 'both': 1, 'fault': ['flare', 'rock']},
        {'t': 'path', 'group': 'bar', 'view': 'side'},
        {'t': 'tag', 'at': 'lowerarm01.*', 'text': 'Elbow {elbow}°', 'view': 'side', 'side': 1},
        {'t': 'tag', 'at': 'lowerarm01.*', 'text': 'Elbows in line', 'view': 'front', 'from': 0.4, 'tone': 'brass', 'wrong': {'flare': 'Elbows flare out'}},
        fault('rock', 'Upper arms rock', {'bone': 'lowerarm01.*', 'p': [0, 0.08, 0.1], 'world': 1}), fault('arch', 'Back lifts off', {'bone': 'spine04', 'p': [0, 0.30, 0.05], 'world': 1}),
    ]
    include = [[0, 0.5, -0.92]]                          # room for the bar when the upper arms rock
    spot, slope = np.array([0.19, 0.02, 0]), unit([0.07, -0.04, 0])                  # middle and direction of the bar's angled grip

    def setup(self, b):
        self.gear = Gear()
        bench(self.gear, top=0.44, z=0.02, back_length=0.80, seat_length=0.34)
        ez_bar(self.gear.group('bar'), (5,))

    def lie(self, b, lift):
        """Flat on the bench. `lift` bows the lower back up until the hips leave the pad, with the upper back and head still down."""
        bow = 10 + 30 * lift
        on_bench(b, arch=bow)
        if lift:
            share, tip = b.lying[0], 5.5 * lift
            b.trunk((0, 0.5, 0.10), SUPINE @ rx(bow * share - tip), SUPINE @ rx(-bow * (1 - share) - tip))
            b.settle()
            b.press_onto(((0, 0.44, 0), UP, b.back()), sink=0.012)
            for s, sign in SIDES:
                b.leg_to(s, b.foot(s, 0.27, 0.46, toes=14), knee=unit([sign * 0.30, 1, 0.5]))
        for bone, flat, bowed in (('neck01', -8, 14), ('neck02', -15, 22), ('neck03', -15, 16), ('head', -3, -14), ('jaw', -3, -14)):
            b.set(bone, SUPINE @ rx(mix(flat, bowed, lift)))                         # the back of the head rests on the pad
        b.blades(retract=8, raise_=-4)

    def pose(self, b, u, t, k):
        self.lie(b, k.arch)
        for s, sign in SIDES:
            arm = Arm(b, s, sign, 180 + k.tilt, mix(k.low, k.high, u), 0.204, wing=k.wing)
            up = unit(arm.fore * [0, 1, 1])
            away = np.cross(LEFT, up)
            turn = np.stack([LEFT, -away, up], axis=1)                               # the bar's bends lie across the forearms
            axis = turn @ (self.slope * [sign, 1, 1])
            grip = arm.hold(axis, arm.fore, beside(beside(away, axis), arm.fore))
        return {'bar': ((grip - turn @ (self.spot * [sign, 1, 1])) * [0, 1, 1], turn)}

    def measure(self, b, u, t):
        upper = b.position('lowerarm01.L') - b.position('upperarm01.L')
        return {'elbow': b.elbow_angle('L'), 'tilt': np.degrees(np.arctan2(-upper[2], upper[1]))}


def thumb_to(b, s, *stops):
    """Send the joints of the thumb towards these places in the hand's own frame: (towards the knuckles, out of the palm, towards the thumb side)."""
    hand, (along, palm) = b.r(f'wrist.{s}'), b.hand[s]
    frame = np.stack([along, palm, beside(b[f'finger2-1.{s}'] - b[f'finger5-1.{s}'], along)], axis=1)
    joint = frame.T @ (b[f'finger1-1.{s}'] - b[f'wrist.{s}'])
    for k, stop in enumerate(stops):
        name = f'finger1-{k + 1}.{s}'
        bone = frame.T @ ((b[f'finger1-{k + 2}.{s}'] if k < 2 else b.tails[b.id[name]]) - b[name])
        want = unit(np.array(stop) - joint)
        turn = axis_angle(np.cross(unit(bone), want), np.degrees(np.arccos(np.clip(unit(bone) @ want, -1, 1))))
        b.set(name, hand @ frame @ turn @ frame.T)
        joint = joint + turn @ bone


class OverheadExtension(Extension):
    """Both palms under the top head of one upright dumbbell, which swings down behind the head while the upper arms point at the ceiling."""

    id = 'overhead-tricep-extension'
    limits = {'wrist': 76}                               # the palms stay level under the weight, so upright forearms bend the wrists right back
    defaults = dict(swing=0.0, low=4.0, high=90.0, wing=0.0, arch=0.0)
    recline, seat = 6.0, 0.45
    numbers = [('{elbow:max}°', 'elbow bend at the bottom'), ('{drift:max}°', 'upper arm movement'), ('2.5 s', 'lowering')]
    show = {'flare': {'view': 'front', 'mark': ['lowerarm01.L', 'lowerarm01.R']}, 'arch': {'mark': ['spine04']}, 'swing': {'mark': ['lowerarm01.L']}}
    mistakes = {
        'flare': lambda u, t, ex: {'wing': 44 * smooth(u * 1.5)},
        'arch': lambda u, t, ex: {'arch': smooth(u * 1.2)},
        'swing': lambda u, t, ex: {'swing': ex.rock(u, t, 15, 30)},
    }
    guides = [
        {'t': 'bones', 'ids': ['root', 'spine04', 'spine03', 'spine02', 'spine01', 'neck01'], 'view': 'side', 'take': 'arch', 'fault': ['arch']},
        {'t': 'bones', 'ids': ['upperarm01.*', 'lowerarm01.*', 'wrist.*'], 'both': 1, 'fault': ['flare', 'swing']},
        {'t': 'path', 'group': 'bell', 'view': 'side'},
        {'t': 'tag', 'at': 'lowerarm01.*', 'text': 'Elbow {elbow}°', 'view': 'side', 'side': 1},
        {'t': 'tag', 'at': 'lowerarm01.*', 'text': 'Elbows forward', 'view': 'front', 'tone': 'brass', 'wrong': {'flare': 'Elbows flare out'}},
        fault('arch', 'Back arches', {'bone': 'spine03', 'p': [0, 0, 0.16], 'world': 1}), fault('swing', 'Upper arms swing', {'bone': 'lowerarm01.*', 'p': [0, 0.10, 0], 'world': 1}, side=1),
    ]

    def setup(self, b):
        self.gear = Gear()
        bench(self.gear, top=self.seat, back=90 - self.recline, z=0.0, back_length=0.40)
        dumbbell(self.gear.group('bell'), 14)

    def sit(self, b, bow):
        """Against the low backrest. `bow` bends the lower back away from it with the ribs up."""
        b.trunk((0, 0.55, 0), rx(-self.recline + 3 + 9 * bow), rx(-self.recline - 2 - 19 * bow), head=rx(1 + 4 * bow))
        for s, _ in SIDES:
            b.leg_by(s, flex=86, knee=85)
        b.settle()
        low = b.region('low back', ('spine02', 'spine03', 'spine04', 'spine05'),
                       lambda p, n: (n[:, 2] < -0.5) & (np.abs(p[:, 0]) < 0.13) & (p[:, 1] > 1.06) & (p[:, 1] < 1.25))
        seat = ((0, self.seat, 0), UP, b.seat())
        if bow:
            b.press_onto(seat, sink=0.012)
            b.shift([0, 0, self.hips + 0.02 * bow - b.root_position[2]])
        else:
            b.press_onto(seat, ((0, self.seat, 0), rx(-self.recline) @ FORWARD, low), sink=0.012)
            self.hips = b.root_position[2]
        for s, sign in SIDES:
            b.leg_to(s, b.foot(s, 0.18, 0.47, toes=10), knee=unit([sign * 0.1, 0.5, 1]))
        b.blades(retract=0, raise_=14)

    def pose(self, b, u, t, k):
        self.sit(b, k.arch)
        tip, turn = np.radians(mix(25, 0, u)), np.radians(8)              # fingers raised at the top, level at the bottom; and turned in a little
        for s, sign in SIDES:
            # The elbows open from 25 to 32 cm apart as they bend.
            arm = Arm(b, s, sign, 180 + k.swing, mix(k.low, k.high, u), 0.067, mix(-0.205, -0.05, smooth(u * 1.6)), k.wing)
            along = np.array([-sign * np.sin(turn) * np.cos(tip), np.sin(tip), -np.cos(turn) * np.cos(tip)])
            palm = beside(UP, along)
            arm.pose(along, palm)
            # Fingers curl up round the far edge of the head; the thumbs cross in front of the handle, left over right.
            b.fingers(s, {2: (-6, mix(20, 36, u), 30), 3: (-6, mix(26, 36, u), 32), 4: (-4, 34, 32), 5: (0, 30, 30)}, spread=-3.5)
            down = 0.002 if s == 'L' else -0.017
            thumb_to(b, s, (0.041, down, 0.061), (0.060, down - 0.003, 0.096), (0.088, down - 0.003, 0.100))
        wrist = arm.joints[2]
        handle = wrist + along * 0.070 + np.cross(palm, along) * sign * 0.054
        under = wrist + along * 0.125 + palm * 0.020                                  # the head rests on the base of the fingers
        return {'bell': (np.array([0, under[1] - 0.066, handle[2]]), np.eye(3))}

    def measure(self, b, u, t):
        upper = b.position('lowerarm01.L') - b.position('upperarm01.L')
        return {'elbow': b.elbow_angle('L'), 'drift': round(abs(np.degrees(np.arctan2(upper[2], upper[1]))), 1)}


# ---------------------------------------------------------------- bent over

class TricepKickback(Exercise):
    """Bent over with the upper arms level beside the ribs; only the forearms swing back."""

    id = 'tricep-kickback'
    clock = Rep('lift-first', ready=0.7, first=1.2, hold=1.0, second=2.0)
    first_view = 'side'
    include = [[0, 1.50, 0.20]]                          # room for his head when he stands too upright
    kg = 6
    defaults = dict(lean=75.0, knee=25.0, ahead=-90.0, bend=None, wide=0.0)
    numbers = [('{elbow:start}°', 'elbow bend at the start'), ('1 s', 'hold with arms straight'), ('2 s', 'lowering')]
    show = {'drop': {'mark': ['lowerarm01.L']}, 'swing': {'mark': ['wrist.L']}, 'upright': {'mark': ['spine02']}}
    mistakes = {
        'drop': lambda u, t, ex: ex.sink(u, t),
        'swing': lambda u, t, ex: {'bend': 90 - float(ex.fling(t % ex.beat)), 'lean': 75 - 10 * np.sin(np.pi * (t % ex.beat / ex.beat) ** 0.8) ** 2},
        'upright': lambda u, t, ex: {'lean': 37.0, 'ahead': -40.0, 'bend': mix(76, 2, u), 'wide': 0.05},
    }
    # The swinging fault: three hurried reps in the time of one, given as degrees of the forearm behind vertical.
    beat = clock.duration / 3
    fling = CubicSpline([0, 0.30, 0.74, 1.20, beat], [0, -32, 90, 52, 0], bc_type='periodic')

    def sink(self, u, t):
        """The elbows sag before the lift, rise part of the way with it, drop again and are only reset at the end."""
        sag = smooth(t / 0.65) * (1 - smooth((t - self.clock.duration + 0.5) / 0.5))
        return {'ahead': mix(-90, mix(-45, -74, u), sag), 'bend': mix(mix(90, 2, u), mix(46, 2, u), sag), 'wide': 0.02 * sag}

    def setup(self, b):
        self.gear = Gear()
        for s, _ in SIDES:
            dumbbell(self.gear.group(f'bell{s}'), self.kg)
        self.hips = {}
        self.start(b)
        height, back = b.position('lowerarm01.L')[1:]
        self.guides = [
            {'t': 'line', 'a': [0.225, height, back + 0.34], 'b': [0.225, height, back - 0.46], 'view': 'side'},
            {'t': 'bones', 'ids': ['root', 'spine04', 'spine03', 'spine02', 'spine01', 'neck01'], 'view': 'side', 'fault': ['upright']},
            {'t': 'bones', 'ids': ['upperarm01.*', 'lowerarm01.*', 'wrist.*'], 'both': 1, 'fault': ['drop', 'swing']},
            {'t': 'tag', 'at': [0.2, height + 0.13, back], 'text': 'Elbow {elbow}°', 'view': 'side', 'side': -1, 'wrong': {'drop': 'Elbows sink'}},
            {'t': 'tag', 'at': [0.2, height - 0.36, back + 0.30], 'text': 'Torso {lean}°', 'view': 'side', 'side': 1, 'wrong': {'upright': 'Too upright', 'swing': 'Swinging the weight'}},
            {'t': 'tag', 'at': 'lowerarm01.*', 'text': 'Elbows high', 'view': 'front', 'tone': 'brass', 'wrong': {'drop': 'Elbows sink'}},
        ]

    def bend_over(self, b, k):
        """Flat back, hips pushed back until he and the dumbbells balance over the middle of the feet."""
        feet = {s: b.foot(s, 0.14, 0, toes=7) for s, _ in SIDES}

        def build(z):
            b.stand(feet, rx(k.lean + 3), rx(k.lean - 4), head=rx(k.lean - 15), knee=k.knee, z=z)
            b.blades(retract=6, raise_=-2)
            return z, [(2 * self.kg, b.position('upperarm01.L') * [0, 1, 1] + np.array([0, -0.3, -0.35]))]
        at = round(k.lean, 1)
        if at not in self.hips:
            self.hips[at] = b.balance(build, -0.2, rounds=8)
        build(self.hips[at])

    def pose(self, b, u, t, k):
        self.bend_over(b, k)
        bend = mix(90, 2, u) if k.bend is None else k.bend
        places = {}
        for s, sign in SIDES:
            # Hanging dumbbells have to pass outside the thighs; behind him they can come in again.
            arm = Arm(b, s, sign, k.ahead, bend, mix(0.238, 0.282, smooth(bend / 80)) + k.wide, 0.05 + 1.5 * k.wide)
            arm.pose(arm.fore, beside(-LEFT * sign, arm.fore))
            at, _, turn = b.handle(s, 0.0165)
            places[f'bell{s}'] = (at, turn)
        return places

    def measure(self, b, u, t):
        return {'elbow': b.elbow_angle('L'), 'lean': b.lean()}
