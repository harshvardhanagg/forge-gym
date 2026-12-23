"""Presses on a bench: the torso stays on the pad and the forearms stay upright under the load."""
import numpy as np

from body import FORWARD, LEFT, SIDES, SUPINE, UP, mix, smooth
from gear import Gear, pointing
from gym import PLATES, barbell, bench, uprights
from moves.base import LYING, LYING_LABELS, fault, press_hand
from rig import rx, rz, unit
from studio import Exercise, Rep, Values

PAD = 0.45                                      # height of a flat bench, and of an inclined bench's seat
HINGE = np.array([0, PAD, 0])                   # where an inclined backrest turns
PROP = 0.491                                    # length of the strut behind it: at 30 and at 60 degrees its foot meets a peg of the ladder
UPPER_BACK = np.array([0, 0.09, -0.06])         # where the shoulder blades meet the pad, from the breastbone joint
TRUNK = ('spine01', 'spine02', 'spine03', 'spine04', 'spine05', 'root', 'clavicle.L', 'clavicle.R')


# ---------------------------------------------------------------- equipment

def rack(g, z, hook, chest, x=0.56, reach=0.62):
    """Posts with hooks at the head end, and safety arms just below the height of his chest."""
    uprights(g, z=z, x=x, hook=hook, height=hook + 0.15)
    y = chest - 0.075
    for side in (1, -1):
        g.world.beam((side * x, y, z - 0.035), (side * x, y, z + reach), 0.045, 0.055)
        g.world.box((0.05, 0.05, 0.05), (side * x, y + 0.045, z + reach - 0.025), None, 'steel', 0.006)
        g.world.box((0.075, 0.10, 0.075), (side * x, y, z), None, 'steel', 0.006)


def incline_bench(g, width=0.29, length=0.86, tilt=12.0):
    """A bench with a backrest that swings (group 'back') on a prop that drops into a ladder on the base (group 'prop')."""
    w, back, prop = g.world, g.group('back'), g.group('prop')
    w.box((width, 0.065, 0.36), HINGE + rx(-tilt) @ np.array([0, -0.0325, 0.186]), rx(-tilt), 'pad', 0.022)
    back.box((width, 0.065, length), (0, -0.0325, -length / 2 - 0.006), None, 'pad', 0.022)
    back.beam((0, -0.077, -0.02), (0, -0.077, 0.10 - length), 0.05, 0.024)
    w.beam((0, 0.17, -0.80), (0, 0.17, 0.34), 0.055, 0.075)
    w.beam((0, 0.17, 0.03), (0, PAD - 0.09, 0.03), 0.05, 0.07)
    w.box((0.09, 0.05, 0.12), (0, PAD - 0.095, 0.02), None, 'frame', 0.008)
    for z, half in ((-0.80, 0.27), (0.34, 0.21)):
        w.beam((-half, 0.035, z), (half, 0.035, z), 0.055, 0.055)
        w.beam((0, 0.05, z), (0, 0.17, z), 0.055)
    for z in np.linspace(-0.74, -0.34, 7):
        w.box((0.07, 0.026, 0.012), (0, 0.218, z), None, 'steel', 0.003)
    for side in (1, -1):
        prop.rod((side * 0.036, 0, 0), (side * 0.036, PROP, 0), 0.011, 'frame')
    prop.rod((-0.05, 0, 0), (0.05, 0, 0), 0.010, 'chrome')
    prop.rod((-0.05, PROP, 0), (0.05, PROP, 0), 0.010, 'chrome')


def incline_places(angle):
    """Where the backrest and its prop are with the backrest `angle` degrees up from level."""
    top = HINGE + rx(angle) @ np.array([0, -0.098, -0.34])
    foot = np.array([0, 0.225, top[2] - np.sqrt(PROP ** 2 - (top[1] - 0.225) ** 2)])
    return {'back': (HINGE, rx(angle)), 'prop': (foot, pointing(foot, top))}


# ---------------------------------------------------------------- the lifter on the bench

def lift_hips(b, chest_turn, pelvis_turn):
    """Arch the hips off the bench while the shoulder blades stay where they are."""
    pelvis, chest, head = b.r('root'), b.chest, b.r('head')
    still = b.position('spine01') + chest @ UPPER_BACK
    b.trunk((0, 0, 0), pelvis @ rx(pelvis_turn), chest @ rx(chest_turn), head)
    b.shift(still - b.position('spine01') - b.chest @ UPPER_BACK)


class Flat:
    """Lying on a level bench with the feet flat beside it."""

    posture = dict(arch=30.0, nod=3.0, bridge=0.0)

    def lay(self, b, k):
        b.lie(PAD, 0.10, k.arch, k.nod)
        if k.bridge:
            lift_hips(b, -20 * k.bridge, 0)
        for s, sign in SIDES:
            b.leg_to(s, b.foot(s, 0.27, 0.52, toes=14), knee=unit([sign * 0.30, 1, 0.5]))
        return {}

    def bench(self, b, g):
        bench(g, top=PAD, z=0.02, back_length=0.92, seat_length=0.34)


class Incline:
    """Lying back on a raised backrest with the hips in the seat."""

    posture = dict(back=30.0, arch=16.0, nod=0.0, bridge=0.0)

    def lay(self, b, k):
        b.sit(PAD, back=(HINGE + rx(k.back) @ -FORWARD * 0.45, 90 - k.back), arch=k.arch, nod=k.nod, seat_tilt=12)
        if k.bridge:
            lift_hips(b, -17 * k.bridge, -6 * k.bridge)
        for s, sign in SIDES:
            b.leg_to(s, b.foot(s, 0.25, 0.47, toes=14), knee=unit([sign * 0.25, 1, 0.6]))
        return incline_places(k.back)

    def bench(self, b, g):
        incline_bench(g)


class Decline:
    """Head end lowest, with the knees over one pair of rollers and the ankles hooked behind another."""

    posture = dict(arch=26.0, nod=3.0, sag=0.0)
    slope = 15.0
    top = np.array([0, 0.56, 0.02])

    def lay(self, b, k):
        arch = k.arch * (1 - k.sag)
        b.lie(0, 0.10, arch, k.nod)
        share, y = b.lying
        turn = rx(-self.slope)
        b.trunk(self.top + turn @ np.array([0, y, 0.10]), turn @ SUPINE @ rx(arch * share), turn @ SUPINE @ rx(arch * (share - 1)), head=turn @ SUPINE @ rx(k.nod))
        for s, _ in SIDES:
            b.leg_by(s, flex=-3, out=6, knee=92, ankle=-8, frame=turn @ SUPINE)
        return {}

    def bench(self, b, g, r=0.055):
        """The sloping pad, with foam rollers under the knees and in front of the ankles on an arm from its end."""
        bench(g, top=self.top[1], z=self.top[2], back=-self.slope, seat=self.slope, back_length=0.92, seat_length=0.36)
        w = g.world
        under, behind = b.r('upperleg02.L') @ -FORWARD, b.r('lowerleg01.L') @ -FORWARD
        thigh, calf = b.surface('upperleg01.L', 'lowerleg01.L', 0.78, under), b.surface('lowerleg01.L', 'foot.L', 0.23, behind)
        sides = np.array([under, behind, LEFT])         # the knee roller sits in the crook, against the thigh and the calf
        knee = np.linalg.solve(sides, [thigh @ under + r - 0.012, calf @ behind + r - 0.006, 0])
        ankle = (b.surface('lowerleg01.L', 'foot.L', 0.84, -behind) - behind * (r - 0.012)) * [0, 1, 1]
        base = np.array([0, 0.17, self.top[2] + 0.34])
        for at in (knee, ankle):
            for side in (1, -1):
                w.rod(at + LEFT * side * 0.045, at + LEFT * side * 0.235, r, 'pad', round_=True)
            w.rod(at - LEFT * 0.25, at + LEFT * 0.25, 0.013, 'chrome')
        w.beam(base, knee, 0.055, 0.055)
        w.beam(base + (knee - base) * 0.42, ankle, 0.045, 0.045)


def pin(b, up):
    """Keep the shoulder blades squeezed into the pad. It takes more the higher the arms reach, or the shoulders would follow them up."""
    b.blades(retract=16 + 6 * up, raise_=-6)


def ribs(b, breath=1.0):
    """Skin on the front of the chest, raised as far as the viewer raises it when he breathes in. Returns (points, rest heights)."""
    pick = b.region('ribs', TRUNK, lambda p, n: (n[:, 2] > 0.25) & (np.abs(p[:, 0]) < 0.13) & (p[:, 1] > 1.08))
    p, n = b.flesh['position'][pick], b.flesh['normal'][pick]
    swell = 0.011 * np.exp(-((p[:, 1] - 1.33) / 0.11) ** 2) + 0.008 * np.exp(-((p[:, 1] - 1.13) / 0.08) ** 2)
    return b.skin(p + n * (swell * breath)[:, None], b.flesh['index'][pick], b.flesh['weight'][pick]), p[:, 1]


def held(t, ex):
    """1 from early in the descent until half way up: how long most mistakes in the arms last."""
    (_, _, start), _, (_, _, press), (_, _, end) = ex.clock.phases
    return float(smooth((t - start) / 1.6) * (1 - smooth((t - press - 0.3) / (end - press - 0.7))))


# ---------------------------------------------------------------- barbell

class BarbellPress(Exercise):
    """From over the shoulders down to the chest and back. Subclasses choose the bench and where the bar touches."""

    clock = Rep('lower-first', ready=0.9, first=2.5, hold=0.3, second=1.5, dip=0.35)
    views, labels = LYING, LYING_LABELS
    arms = dict(grip=0.355, touch=1.272, soft=5.5, bend=12.0, deep=0.018, depth=1.0, tip=0.0, at=None, turn=5.0, tilt=0.0)
    plates = (20,)
    curve = 1.35        # above 1 the bar drifts back over the shoulders early in the press

    def setup(self, b):
        g = self.gear = Gear()
        barbell(g.group('bar'), self.plates)
        k = Values(self.defaults)
        self.lay(b, k)
        self.bench(b, g)
        # Where the chest is at every height the bar might touch, measured from the breastbone joint.
        pin(b, 0)
        for s, _ in SIDES:
            b.blade(s, b.way(s, 0.85, -0.45, -0.4))
        b.settle()
        skin, rest = ribs(b)
        out = skin @ (b.chest @ FORWARD)
        self.heights, spots = np.arange(1.12, 1.47, 0.01), []
        for y in self.heights:
            near = np.abs(rest - y) < 0.016
            top = near & (out > out[near].max() - 0.004)
            spots.append(b.chest.T @ (skin[top].mean(axis=0) * [0, 1, 1] - b.position('spine01')))
        self.spots = np.array(spots)
        top = self.lockout(b, k)
        rack(g, b.position('eye.L')[2] - 0.06, top[1] - 0.06, self.chest_at(b, k.touch)[1])
        size = PLATES[self.plates[0]][0]
        self.include = [top + np.array([x, y, z]) for x in (-0.74, 0.74) for y, z in ((size, 0), (0, size), (0, -size))]

    def chest_at(self, b, height):
        """The skin on the midline at a height measured on the standing body (1.28 is the nipple line)."""
        return b.position('spine01') + b.chest @ np.array([np.interp(height, self.heights, self.spots[:, i]) for i in range(3)])

    def lockout(self, b, k):
        """The bar over the shoulders with nearly straight arms."""
        pin(b, 1)
        along, palm = press_hand(k.bend)
        grip = rz(k.turn) @ along * (b.HAND - k.deep) + palm * (b.PALM + 0.0145)      # from the wrist to the bar
        reach = np.sqrt(b.upper ** 2 + b.fore ** 2 + 2 * b.upper * b.fore * np.cos(np.radians(k.soft)))
        arm = UP
        for _ in range(4):
            shoulder = b.blade('L', arm)
            out = k.grip - grip[0] - shoulder[0]
            arm = np.array([out, np.sqrt(reach ** 2 - out ** 2), 0]) / reach
        return (shoulder + arm * reach + grip) * [0, 1, 1]

    def pose(self, b, u, t, k):
        places = self.lay(b, k)
        h = 1 - (u if k.at is None else k.at) * k.depth
        top, low = self.lockout(b, k), self.chest_at(b, k.touch) + b.chest @ FORWARD * 0.012
        pin(b, h)
        bar = np.array([0, mix(low[1], top[1], h), mix(low[2], top[2], 1 - (1 - h) ** self.curve)])
        level = rz(k.tilt)
        for s, sign in SIDES:
            lean = 0.0
            for _ in range(4):          # the hands turn with the bar, so they stay in line with the forearms seen from the side
                along, palm = press_hand(k.bend + lean)
                elbow = b.hold(s, bar + level @ LEFT * sign * k.grip, level @ LEFT, rz(sign * k.turn) @ along, palm, self.elbow(b, s, k, 1 - h), deep=k.deep)
                fore = b.position(f'wrist.{s}') - elbow
                lean = np.clip(np.degrees(np.arctan2(-fore[2], fore[1])), -30, 30)
        return {'bar': (bar, level), **places}

    def elbow(self, b, s, k, u):
        """Where the elbows point: out and down, so that the forearms stay upright seen from the side."""
        return b.square(rx(k.tip) @ FORWARD, unit([1 if s == 'L' else -1, -0.8, 0.25]))

    def measure(self, b, u, t):
        upper = b.chest.T @ (b.position('lowerarm01.L') - b.position('upperarm01.L'))
        return {'elbow': b.elbow_angle('L'), 'out': np.degrees(np.arctan2(upper[0], -upper[1])), 'knee': b.knee_angle('L'), 'wrist': b.wrist_bend('L')}


ARM = {'t': 'bones', 'ids': ['upperarm01.*', 'lowerarm01.*', 'wrist.*'], 'both': 1, 'fault': ['flare', 'wrists', 'low', 'high', 'narrow', 'short']}
SPINE = ['neck01', 'spine01', 'spine03', 'spine05', 'root']
ELBOW_TAG = {'t': 'tag', 'at': 'lowerarm01.*', 'text': 'Elbow {elbow}°', 'view': 'side', 'side': -1}
HIPS = {'bone': 'root', 'p': [0, 0.24, 0], 'world': 1}       # just above them


def arm_arc(low, high, slope=0.0, takes=('good',)):
    """The angle between the upper arm and the body, drawn in the view from above. `slope` is how far the torso rises towards the head."""
    down = rx(slope) @ FORWARD * 0.3
    return [{'t': 'arc', 'o': 'upperarm01.*', 'a': {'bone': 'upperarm01.*', 'p': down.round(3).tolist(), 'world': 1}, 'b': 'lowerarm01.*', 'metric': 'out', 'view': 'front',
             'from': 0.5, 'good': [low, high], 'r': 0.15, 'take': take} for take in takes]


BAR_GUIDES = [{'t': 'path', 'group': 'bar', 'view': 'side'}, ARM, {'t': 'bones', 'ids': SPINE, 'view': 'side', 'take': 'hips', 'fault': ['hips']}, ELBOW_TAG]


class BenchPress(Flat, BarbellPress):
    id = 'bench-press'
    defaults = {**Flat.posture, **BarbellPress.arms}
    numbers = [('{elbow:max}°', 'elbow bend'), ('{out:far}°', 'upper arm to body'), ('1.5×', 'shoulder-width grip'), ('2.5 s', 'lowering')]
    show = {'flare': {'view': 'front', 'mark': ['lowerarm01.L', 'lowerarm01.R']}, 'hips': {'mark': ['root']}, 'wrists': {'mark': ['wrist.L']}}
    mistakes = {
        'flare': lambda u, t, ex: {'touch': 1.272 + 0.135 * held(t, ex)},
        'hips': lambda u, t, ex: {'bridge': smooth((t - 3.6) / 0.45) * (1 - smooth((t - 4.7) / 0.45))},
        'wrists': lambda u, t, ex: {'bend': 55.0, 'deep': -0.008},
    }
    guides = BAR_GUIDES + arm_arc(40, 76, takes=('good', 'flare')) + [
        {'t': 'tag', 'at': 'wrist.*', 'text': 'Wrists over elbows', 'view': 'side', 'from': 0.8, 'tone': 'brass', 'take': 'good'},
        fault('wrists', 'Wrists bent back', 'wrist.*', begin=0.5), fault('flare', 'Elbows too wide', 'lowerarm01.*', 'front', begin=0.5),
        fault('hips', 'Hips lift off', HIPS),
    ]


class InclineBenchPress(Incline, BarbellPress):
    id = 'incline-bench-press'
    defaults = {**Incline.posture, **BarbellPress.arms, 'touch': 1.392, 'grip': 0.36}
    numbers = [('{bench:max}°', 'bench angle'), ('{out:far}°', 'upper arm to body'), ('1.5×', 'shoulder-width grip'), ('2.5 s', 'lowering')]
    show = {'steep': {'mark': ['spine02']}, 'low': {'mark': ['wrist.L']}, 'hips': {'mark': ['root']}}
    mistakes = {
        'steep': lambda u, t, ex: {'back': 60.0, 'touch': 1.42},
        'low': lambda u, t, ex: {'touch': 1.392 - 0.16 * held(t, ex), 'tip': 20 * held(t, ex)},
        'hips': lambda u, t, ex: {'bridge': smooth((t - 3.6) / 0.5) * (1 - smooth((t - 4.6) / 0.55))},
    }
    guides = BAR_GUIDES + arm_arc(30, 60, 24) + [
        {'t': 'line', 'a': HINGE.tolist(), 'b': [0, PAD, -0.72], 'view': 'side'},
        {'t': 'arc', 'o': HINGE.tolist(), 'a': [0, PAD, -1], 'b': {'group': 'back', 'p': [0, 0, -1]}, 'metric': 'bench', 'label': 'Bench', 'view': 'side', 'good': [15, 45], 'r': 0.40},
        fault('low', 'Bar too low', 'wrist.*', begin=0.5), fault('hips', 'Hips lift off', HIPS),
    ]

    def setup(self, b):
        super().setup(b)
        self.include.append(np.array([0, 1.74, -0.25]))         # room for the bar when the bench is too steep

    def pose(self, b, u, t, k):
        self.angle = k.back
        return super().pose(b, u, t, k)

    def measure(self, b, u, t):
        return {**super().measure(b, u, t), 'bench': self.angle}


class DeclineBenchPress(Decline, BarbellPress):
    id = 'decline-bench-press'
    defaults = {**Decline.posture, **BarbellPress.arms, 'touch': 1.205}
    numbers = [('{bench:max}°', 'bench slope'), ('{elbow:max}°', 'elbow bend'), ('{out:far}°', 'upper arm to body'), ('2.5 s', 'lowering')]
    show = {'high': {'mark': ['wrist.L']}, 'bounce': {'mark': ['spine02']}, 'short': {'mark': ['lowerarm01.L']}}
    planted = ()
    mistakes = {
        'high': lambda u, t, ex: {'touch': 1.205 + 0.18 * held(t, ex), 'tip': -15 * held(t, ex)},
        'bounce': lambda u, t, ex: bounce(t),
        'short': lambda u, t, ex: {'depth': 0.66},
    }
    guides = BAR_GUIDES + arm_arc(40, 76, -15) + [
        {'t': 'line', 'a': [0, 0.26, -0.87], 'b': [0, 0.26, 0.10], 'view': 'side'},
        {'t': 'arc', 'o': [0, 0.26, -0.87], 'a': [0, 0.26, 0], 'b': [0, 0.26 + 0.87 * np.tan(np.radians(15)), 0], 'metric': 'bench', 'label': 'Slope', 'view': 'side', 'good': [10, 20], 'r': 0.76},
        fault('high', 'Bar too high', 'wrist.*', begin=0.5), fault('bounce', 'Bouncing off the chest', 'wrist.*', begin=0.6), fault('short', 'Stops too high', 'wrist.*', begin=0.8),
    ]

    def measure(self, b, u, t):
        return {**super().measure(b, u, t), 'bench': self.slope}


def bounce(t):
    """Two careless reps in the time of one good one: dropped, bounced off the ribs, then pressed."""
    s = (t - 0.9) % 1.9 if 0.9 <= t < 4.7 else 0.0
    if s < 0.6:
        return {'at': (s / 0.6) ** 1.7}
    sink = np.sin(np.pi * np.clip((s - 0.55) / 0.3, 0, 1))
    up = 0.24 * smooth((s - 0.65) / 0.22) + 0.76 * smooth((s - 0.80) / 1.1)
    return {'at': 1 - up, 'sag': 0.9 * sink}


class CloseGripBenchPress(Flat, BarbellPress):
    id = 'close-grip-bench-press'
    defaults = {**Flat.posture, **BarbellPress.arms, 'grip': 0.23, 'touch': 1.205, 'turn': 10.0, 'aim': 45.0}
    curve = 1.0
    numbers = [('{elbow:max}°', 'elbow bend'), ('{out:far}°', 'upper arm to body'), ('40 cm', 'between your hands'), ('2.5 s', 'lowering')]
    show = {'narrow': {'view': 'back', 'mark': ['wrist.L', 'wrist.R']}, 'flare': {'view': 'front', 'mark': ['lowerarm01.L', 'lowerarm01.R']}, 'short': {'mark': ['lowerarm01.L']}}
    mistakes = {
        'narrow': lambda u, t, ex: {'grip': 0.095, 'turn': 22.0, 'aim': 80.0, 'touch': 1.205 + 0.08 * held(t, ex), 'tip': 20 * held(t, ex), 'depth': 0.82,       # his hands meet his chest first
                                     'tilt': 3.5 * np.sin(2 * np.pi * (t - 3.7)) * smooth((t - 3.7) / 0.2) * smooth((5.2 - t) / 0.4)},
        'flare': lambda u, t, ex: {'touch': 1.205 + 0.08 * held(t, ex)},
        'short': lambda u, t, ex: {'depth': 0.71},
    }
    guides = BAR_GUIDES + arm_arc(28, 52, takes=('good', 'flare')) + [
        fault('narrow', 'Hands too close', 'wrist.*', 'front'), fault('flare', 'Elbows too wide', 'lowerarm01.*', 'front', begin=0.5),
        fault('short', 'Stops too high', 'wrist.*', begin=0.8),
    ]

    def elbow(self, b, s, k, u):
        """Tucked the whole way: the forearms only come fully upright as the bar nears the chest."""
        out = np.radians(k.aim)
        return b.square(rx(k.tip) @ FORWARD, b.way(s, np.sin(out), -np.cos(out), -0.25), blend=mix(0.25, 1.0, smooth((u - 0.5) / 0.5)))
