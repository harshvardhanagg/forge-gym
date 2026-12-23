"""Overhead presses: forearms stay under the load, which ends above the shoulders."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import fsolve

from body import FORWARD, LEFT, SIDES, UP, UPRIGHT, mix, smooth
from gear import Gear
from gym import barbell, bench, dumbbell, pulley, stack
from rig import axis_angle, rx, ry, rz, unit
from studio import Exercise, Rep, Values


CLEAR = [0.18, 0.69, 0.10]      # a label here sits beside the waist of a seated lifter, off the body
ARM, TRUNK = ['upperarm01.*', 'lowerarm01.*', 'wrist.*'], ['root', 'spine03', 'spine01', 'neck01']


def beside(bone, ahead, up=0.0):
    """A place for a label: level with a joint, in front of the body or (minus) behind it."""
    return {'bone': bone, 'p': [0, up, ahead], 'world': 1}


def fault(at, side=1, view='side', when=None, **words):
    """A label that only shows during the mistakes named in `words`."""
    return {'t': 'tag', 'at': at, 'text': '', 'view': view, 'side': side, 'wrong': words, **(when or {})}


ELBOW = {'t': 'tag', 'at': beside('lowerarm01.*', 0.08), 'text': 'Elbow {elbow}°', 'view': 'side', 'take': 'good'}


def trunk_line(mistake):
    return {'t': 'bones', 'ids': TRUNK, 'view': 'side', 'take': mistake, 'fault': [mistake]}


def through(*points):
    """A smooth curve through (second, value) points, for mistakes with their own timing."""
    return PchipInterpolator(*zip(*points))


# How high the weight is at each second when a rep goes wrong
THROWN = through((0, 0), (0.88, 0), (1.16, 0.42), (1.5, 0.60), (2.1, 0.94), (2.4, 1))         # the legs fling the bar to the forehead, then the arms grind
DROPPED = through((2.8, 1), (3.0, 0.84), (3.26, -0.03), (3.42, 0.08), (3.57, -0.03), (3.69, 0.02), (3.8, -0.03), (4.3, 0), (4.8, 0))   # bounces on the stack
CHOPPY = through((0, 0), (0.5, 0), (1.2, 0.74), (1.9, 0.36), (2.6, 0.74), (3.3, 0.36), (4.0, 0.74), (4.8, 0))


def lasting(ex, t, ease=0.6):
    """0 at both ends of the clip and 1 between, for faults that last the whole rep."""
    return smooth(t / ease) * (1 - smooth((t - ex.clock.duration + ease) / ease))


def raised(b, s, lift, ahead, frame=UPRIGHT):
    """Upper-arm direction: `lift` degrees up from hanging, `ahead` degrees in front of straight out to the side."""
    lift, ahead = np.radians(lift), np.radians(ahead)
    return b.way(s, np.sin(lift) * np.cos(ahead), -np.cos(lift), np.sin(lift) * np.sin(ahead), frame=frame)


def press_grip(b, s, point, elbow, axis=LEFT, radius=0.0145, back=15, share=0.6, deep=0.026):
    """Palm forward with the handle low in the hand, over the forearm bones. The hand follows most of the forearm's sideways lean."""
    a = np.radians(back)
    along, palm = np.array([0, np.cos(a), -np.sin(a)]), np.array([0, np.sin(a), np.cos(a)])
    for _ in range(5):
        fore = b._fore(s, point, along, palm, elbow, radius, deep)
        along = unit([fore[0] / fore[1] * share, np.cos(a), -np.sin(a)])
    b.hold(s, point, axis, along, palm, elbow, radius=radius, deep=deep)


def place_arm(b, s, upper, fore, along, palm, axis, pole, radius=0.0145, deep=0.0):
    """Pose an arm from the directions of its bones and the hand. `pole` is where the elbow points. Returns where the handle sits."""
    shoulder = b.blade(s, upper)
    elbow = shoulder + upper * b.upper
    wrist = elbow + fore * b.fore
    hand = b.hand_rotation(s, along, palm)
    b._arm(s, shoulder, elbow, wrist, hand, pole)
    point = wrist + hand @ b.hand[s][0] * (b.HAND - deep) + hand @ b.hand[s][1] * (b.PALM + radius)
    b.wrap(s, point, axis, radius)
    return point


def free_arm(b, s, upper, fore, palm, axis, back=6):
    """An arm pressing a dumbbell: the handle sits low in the hand, and the wrist bends `back` a few degrees."""
    a = np.radians(back)
    palm = unit(palm - fore * (palm @ fore))
    return place_arm(b, s, upper, fore, fore * np.cos(a) - palm * np.sin(a), palm, axis, upper - fore + 0.1 * unit(upper * [1, 0, 1]), 0.0165, 0.02)


def rest_head(b, back=9, nod=0.0):
    """Slide the head straight back, like a drawer, until it rests on the pad. The eyes stay level unless it nods."""
    for bone, share in (('neck01', 0.85), ('neck02', 1.0), ('neck03', 0.9)):
        b.set(bone, b.chest @ rx(-back * share))
    b.set('head', rx(nod))
    b.set('jaw', rx(nod))


class OverheadPress(Exercise):
    id = 'overhead-press'
    clock = Rep('lift-first', ready=0.9, first=1.5, hold=0.5, second=2.0, dip=0.35)
    defaults = dict(knee=1.0, lean=0.0, arch=0.0, hips=0.0, stray=0.0, behind=0.0, heel=0.0, u=None)
    grip, start_lift, load = 0.297, 36.0, 40.0
    numbers = [('{elbow:max}°', 'elbow bend at the start'), ('{back:max}°', 'lean back, at most'), ('{knee:max}°', 'knee bend, no leg drive'), ('2 s', 'lowering')]
    show = {'lean': {'mark': ['spine04'], 'at': 1.5}, 'knees': {'mark': ['lowerleg01.L'], 'at': 0.8}, 'path': {'mark': ['wrist.L'], 'at': 1.6}}
    mistakes = {
        'lean': lambda u, t, ex: {'lean': 8 * smooth(u / 0.35), 'arch': 13 * smooth(u / 0.35) * (1 - 0.35 * smooth((u - 0.6) / 0.4)),
                                  'hips': 0.085 * smooth(u / 0.35), 'stray': 0.045 * smooth((u - 0.4) / 0.5)},
        'knees': lambda u, t, ex: {'knee': 1 + 35 * smooth((t - 0.42) / 0.34) * (1 - smooth((t - 0.80) / 0.22)), 'u': u if t > 2.4 else float(THROWN(t))},
        'path': lambda u, t, ex: {'stray': 0.135 * smooth(u / 0.32) - 0.035 * smooth((u - 0.5) / 0.5), 'behind': smooth(u / 0.2) * (1 - u),
                                  'heel': 9 * smooth(u / 0.4), 'hips': 0.022 * smooth(u / 0.4)},
    }
    guides = [
        {'t': 'path', 'group': 'bar', 'view': 'side'},
        {'t': 'line', 'a': [0, 0.01, 0.077], 'b': [0, 2.2, 0.077], 'view': 'side'},
        {'t': 'bones', 'ids': ARM, 'both': 1},
        trunk_line('lean'),
        {'t': 'bones', 'ids': ['upperleg01.*', 'lowerleg01.*', 'foot.*'], 'view': 'side', 'take': 'knees', 'fault': ['knees']},
        ELBOW,
        {'t': 'tag', 'at': 'wrist.*', 'text': 'Bar over mid-foot', 'view': 'side', 'from': 0.9, 'tone': 'brass', 'take': 'good'},
        {'t': 'tag', 'at': [0.16, 1.05, 0], 'text': 'Elbows under the bar', 'view': 'front', 'to': 0.2, 'tone': 'brass', 'take': 'good'},
        fault(beside('spine03', -0.16), -1, lean='Leaning back'),
        fault('lowerleg01.*', when={'to': 0.15}, knees='Knees dip'),
        fault('wrist.*', path='Bar drifts out'),
    ]

    def setup(self, b):
        self.gear = Gear()
        barbell(self.gear.group('bar'), (10,))
        self.hip = {0: 0.02, 1: 0.04}
        k = Values(self.defaults)
        for u in (0, 1):
            def build(z, u=u):
                self.hip[u] = z
                self.body(b, k, u)
                bar = self.lockout(b) if u else self.rack(b)
                self.hands(b, bar, u, k)
                return bar, [(self.load, bar)]
            spot = b.balance(build, self.hip[u], rounds=10)
            if u == 0:
                self.low, self.above = spot, spot[1] - b.position('spine01')[1]
            else:
                self.high = spot

    def rack(self, b):
        """The bar over vertical forearms, with the upper arms raised a little and pointing mostly forward."""
        shoulder = b.blade('L', raised(b, 'L', self.start_lift, 56))
        reach = b.upper * np.sin(np.radians(self.start_lift))
        out = self.grip - shoulder[0]
        elbow = shoulder + np.array([out, -b.upper * np.cos(np.radians(self.start_lift)), np.sqrt(reach ** 2 - out ** 2)])
        return (elbow + UP * b.fore + self.palm(b)) * [0, 1, 1]

    def lockout(self, b, z=None):
        """The bar on straight arms, right above the shoulders or at a given depth."""
        way = UP
        for _ in range(5):
            shoulder = b.blade('L', way)
            reach = np.linalg.norm(b.stretched('L', way, 3) - shoulder)
            ahead = 0.002 if z is None else z - self.palm(b)[2] - shoulder[2]
            out = self.grip - shoulder[0]
            way = np.array([out, np.sqrt(reach ** 2 - out ** 2 - ahead ** 2), ahead])
        return (shoulder + way + self.palm(b)) * [0, 1, 1]

    @staticmethod
    def palm(b, back=15, radius=0.0145, deep=0.026):
        """From the wrist to the bar."""
        a = np.radians(back)
        return np.array([0, np.cos(a), -np.sin(a)]) * (b.HAND - deep) + np.array([0, np.sin(a), np.cos(a)]) * (b.PALM + radius)

    def body(self, b, k, u):
        under = smooth((u - 0.40) / 0.45)              # head and chest come through once the bar clears the forehead
        lean = 5 * (1 - under) + k.lean
        feet = {s: b.foot(s, 0.15, 0, toes=10, heel=k.heel) for s, _ in SIDES}
        b.stand(feet, rx(k.arch * 0.2 - lean), rx(-lean - k.arch), head=UPRIGHT, knee=k.knee, z=mix(self.hip[0], self.hip[1], under) + k.hips)
        tuck = 13 * (1 - smooth((u - 0.30) / 0.4))     # the head slides straight back like a drawer to let the bar past
        rest_head(b, tuck)
        b.blades(retract=0, raise_=2 + 2 * smooth((u - 0.6) / 0.4))

    def hands(self, b, bar, u, k):
        for s, sign in SIDES:
            press_grip(b, s, bar + LEFT * sign * self.grip, unit([sign * (u + 0.7 * k.behind), -1 + 0.95 * u, 0.15 * u - 0.9 * k.behind]))

    def pose(self, b, u, t, k):
        u = u if k.u is None else k.u
        self.body(b, k, u)
        clear = 0.012 * np.sin(np.pi * np.clip(u / 0.34, 0, 1)) ** 2
        z = mix(self.low[2], self.high[2], smooth((u - 0.22) / 0.70)) + clear + k.stray
        bar = np.array([0, mix(b.position('spine01')[1] + self.above, self.lockout(b, z)[1], u), z])
        self.hands(b, bar, u, k)
        return {'bar': (bar, UPRIGHT)}

    def measure(self, b, u, t):
        up = b.chest @ UP
        return {'elbow': b.elbow_angle('L'), 'back': np.degrees(np.arctan2(-up[2], up[1])), 'knee': b.knee_angle('L')}


class SeatedPress(Exercise):
    """Back supported, feet flat, one dumbbell in each hand. Upper arms are posed by angle and the forearms stay upright under the weights."""

    recline, kg = 10, 14
    defaults = dict(low=50.0, high=174.0, ahead=30.0, far_ahead=30.0, turn=180.0, far_turn=180.0, lean_in=0.0, tip=0.0, arch=7.0, u=None)
    inward = staticmethod(lambda u: 8 * np.sin(np.pi * u) - 5.5 * u ** 3)     # forearm lean towards the midline

    def setup(self, b):
        self.gear = Gear()
        bench(self.gear, top=0.45, back=90 - self.recline, seat=5, back_length=0.80)
        for s, _ in SIDES:
            dumbbell(self.gear.group(f'bell{s}'), self.kg)
        self.feet = 0.5
        self.seat(b, Values(self.defaults), 0)
        self.feet = b.position('upperleg01.L')[2] + 0.44

    def seat(self, b, k, u):
        drop = k.get('drop', 0.0)
        b.sit(0.45 - drop, back=((0, 0.75 - drop, -0.012 - (0.30 - drop) * np.tan(np.radians(self.recline))), self.recline), arch=k.arch, seat_tilt=5)
        for s, sign in SIDES:
            b.leg_to(s, b.foot(s, 0.20, self.feet, toes=12), knee=unit([sign * 0.2, 0.6, 1]))
        rest_head(b, nod=-k.get('chin', 0.0))
        b.blades(retract=6 * (1 - u), raise_=-9 * k.get('jolt', 0.0))

    def pose(self, b, u, t, k):
        u = u if k.u is None else k.u
        self.seat(b, k, u)
        # The elbows rise at the clock's speed.
        lift = np.degrees(np.arccos(mix(np.cos(np.radians(k.low)), np.cos(np.radians(k.high)), u)))
        ahead, turn = mix(k.ahead, k.far_ahead, u), mix(k.turn, k.far_turn, u)
        self.turned = turn
        places = {}
        for s, sign in SIDES:
            lean = np.radians(self.inward(u) + k.lean_in)
            fore = unit([-sign * np.tan(lean), 1, np.tan(np.radians(k.tip))])
            spin = ry(sign * turn)
            point = free_arm(b, s, raised(b, s, lift, ahead), fore, spin @ -FORWARD, spin @ LEFT)
            places[f'bell{s}'] = (point, spin @ rz(-90))
        return places

    def measure(self, b, u, t):
        upper = b.position('lowerarm01.L') - b.position('upperarm01.L')
        return {'elbow': b.elbow_angle('L'), 'ahead': np.degrees(np.arctan2(upper[2], upper[0])), 'bench': 90 - self.recline, 'turn': self.turned}


class DumbbellShoulderPress(SeatedPress):
    id = 'dumbbell-shoulder-press'
    clock = Rep('lift-first', ready=0.8, first=1.5, hold=0.5, second=2.0, dip=0.3)
    numbers = [('{elbow:max}°', 'elbow bend at the bottom'), ('{ahead:start}°', 'elbows in front of your sides'),
               ('{bench:max}°', 'bench back angle'), ('2 s', 'lowering')]
    show = {'arch': {'mark': ['spine04']}, 'flare': {'mark': ['lowerarm01.L'], 'at': 1.2}, 'short': {'view': 'front', 'mark': ['wrist.L', 'wrist.R'], 'at': 2.6}}
    mistakes = {
        'arch': lambda u, t, ex: {'arch': 7 + 24 * smooth(u / 0.35)},
        'flare': lambda u, t, ex: {'ahead': 30 - 38 * lasting(ex, t), 'far_ahead': 30 - 38 * lasting(ex, t), 'tip': 14 * lasting(ex, t) * (1 - 0.6 * u)},
        'short': lambda u, t, ex: {'u': float(CHOPPY(t))},
    }
    guides = [
        {'t': 'bones', 'ids': ARM, 'both': 1, 'fault': ['flare']},
        trunk_line('arch'),
        {'t': 'path', 'group': 'bellL', 'view': 'front'}, {'t': 'path', 'group': 'bellR', 'view': 'front'},
        ELBOW,
        {'t': 'tag', 'at': CLEAR, 'text': 'Forearms upright', 'view': 'front', 'to': 0.75, 'tone': 'brass', 'take': 'good'},
        fault([0, 0.80, 0.25], arch='Back off the pad'),
        fault([0, 0.90, 0.25], flare='Elbow too far back'),
        fault(CLEAR, view='front', short='Only half the way'),
    ]


class ArnoldPress(SeatedPress):
    id = 'arnold-press'
    kg = 12
    clock = Rep('lift-first', ready=0.8, first=2.0, hold=0.3, second=2.5, dip=0.2)
    defaults = {**SeatedPress.defaults, 'ahead': 85.0, 'turn': 0.0}
    inward = staticmethod(lambda u: 5 - 10.5 * u)
    numbers = [('{turn:max}°', 'palm turn from bottom to top'), ('{elbow:max}°', 'elbow bend at the start'), ('2.5 s', 'lowering')]
    show = {'spin': {'view': 'front', 'mark': ['wrist.L', 'wrist.R']}, 'half': {'view': 'front', 'mark': ['wrist.L', 'wrist.R'], 'at': 5.3},
            'behind': {'mark': ['lowerarm01.L'], 'at': 2.2}}
    guides = [
        {'t': 'bones', 'ids': ARM, 'both': 1, 'fault': ['behind']},
        {'t': 'path', 'group': 'bellL', 'view': 'front'}, {'t': 'path', 'group': 'bellR', 'view': 'front'},
        ELBOW,
        {'t': 'tag', 'at': CLEAR, 'text': 'Palm turn {turn}°', 'view': 'front', 'tone': 'brass', 'take': 'good'},
        fault([0, 0.90, 0.25], behind='Elbow behind you'),
        fault(CLEAR, view='front', when={'to': 0.6}, spin='Turned too early', half='Not turned back'),
    ]

    @staticmethod
    def spun(u, t, ex):
        """All the turning happens at the bottom, before the weights go anywhere."""
        turned = smooth((t - 0.75) / 0.35) * (1 - smooth((t - 5.1) / 0.4))
        return {'turn': 180 * turned, 'far_turn': 180 * turned, 'ahead': 85 - 55 * turned, 'far_ahead': 85 - 55 * turned,
                'u': smooth((t - 1.15) / 1.65) if t < 3 else 1 - smooth((t - 3.1) / 1.95)}

    @staticmethod
    def swept(u, t, ex):
        """The elbows keep going past the line of the shoulders, and the chest pushes out."""
        ahead = 85 - 98 * smooth(u / 0.55) - 27 * smooth((u - 0.6) / 0.4)
        return {'ahead': ahead, 'far_ahead': ahead, 'high': 167.0, 'tip': -12 * smooth((u - 0.3) / 0.7), 'arch': 7 + 15 * smooth(u / 0.5)}

    mistakes = {'spin': spun, 'half': lambda u, t, ex: {'turn': 140.0, 'ahead': 45.0}, 'behind': swept}


def press_station(g, handle, pivot, seat=0.45, recline=10.0):
    """A pin-loaded shoulder press. Each lever turns on a pivot behind the backrest, and its short rear end pulls a cable over a wheel to lift
    the stack. `handle` is where the left hand starts, `pivot` the left pivot. The seat slides on its post (group 'seat')."""
    w = g.world
    top, rear, wide, wheel = 1.78, 0.20, 0.33, 0.048         # frame height, lever behind its pivot, half the frame's width, wheel radius
    stack_z = pivot[2] - rear - 2 * wheel
    info = stack(g, (0, 0, stack_z), FORWARD, top, width=0.42, frame=False)
    # Tower and base
    for side in (1, -1):
        w.beam((side * wide, 0.02, stack_z), (side * wide, top, stack_z), 0.06, 0.075)
        w.beam((side * wide, 0.03, stack_z - 0.24), (side * wide, 0.03, pivot[2] + 0.16), 0.06, 0.05)
        w.beam((side * wide, pivot[1], stack_z), (side * wide, pivot[1], pivot[2] + 0.045), 0.05, 0.07)
        w.beam((side * wide, pivot[1] - 0.30, stack_z + 0.02), (side * wide, pivot[1] - 0.03, pivot[2] + 0.01), 0.04, 0.05)
    w.beam((-wide - 0.03, top, stack_z), (wide + 0.03, top, stack_z), 0.075, 0.07)
    w.beam((-wide, 0.05, stack_z), (wide, 0.05, stack_z), 0.06, 0.05)
    w.beam((0, 0.05, stack_z), (0, 0.05, 0.42), 0.08, 0.07)
    w.beam((-0.27, 0.03, 0.40), (0.27, 0.03, 0.40), 0.07, 0.05)
    # Backrest on an upright that is tied to the tower
    lean, corner = rx(-recline), np.array([0, seat, 0])
    w.box((0.30, 0.78, 0.07), corner + lean @ np.array([0, 0.45, -0.035]), lean, 'pad', 0.028)
    w.beam(corner + lean @ np.array([0, 0.12, -0.085]), corner + lean @ np.array([0, 0.74, -0.085]), 0.06, 0.035)
    w.beam((0, 0.06, -0.31), (0, 1.02, -0.31), 0.07, 0.07)
    for h in (0.22, 0.56):
        at = corner + lean @ np.array([0, h, -0.10])
        w.beam(at, (0, at[1], -0.31), 0.045, 0.045)
    w.beam((0, 0.985, -0.31), (0, 0.985, stack_z), 0.06, 0.06)
    w.beam((-wide, 0.985, stack_z), (wide, 0.985, stack_z), 0.05, 0.05)
    # Seat on a sliding post with a pull pin
    w.beam((0, 0.05, 0.17), (0, 0.25, 0.17), 0.085, 0.085)
    w.rod((0.042, 0.215, 0.17), (0.072, 0.215, 0.17), 0.008, 'chrome')
    w.rod((0.072, 0.215, 0.17), (0.095, 0.215, 0.17), 0.016, 'brass')
    move, tilt = g.group('seat'), rx(-5)
    move.box((0.40, 0.07, 0.40), corner + tilt @ np.array([0, -0.035, 0.215]), tilt, 'pad', 0.028)
    move.box((0.22, 0.014, 0.26), corner + tilt @ np.array([0, -0.077, 0.20]), tilt, 'frame', 0.004)
    move.beam((0, 0.19, 0.17), (0, seat - 0.065, 0.17), 0.062, 0.062)
    # Levers, built at their start angle with the pivot at the origin
    grip = handle - pivot
    for s, sign in SIDES:
        arm, out = g.group(f'lever{s}'), LEFT * sign
        end, tail = grip * [0, 1, 1], np.array([-sign * (pivot[0] - 0.07), 0.03, -rear])
        arm.beam((0, 0, 0), end, 0.045, 0.06)
        arm.beam(-out * 0.01, tail, 0.04, 0.05)
        arm.rod(-out * 0.034, out * 0.034, 0.045, 'iron')
        arm.rod(-out * 0.030, out * (wide - pivot[0] - 0.02), 0.022, 'chrome')
        for way, start, stop in ((out, 0.022, grip[0] + 0.075), (FORWARD, 0.022, 0.150)):      # palms forward on the outer grip, palms in on the inner one
            arm.rod(end, end + way * start, 0.023, 'steel', ghost=False)
            arm.rod(end + way * start, end + way * stop, 0.0165, 'rubber', ghost=False)
            arm.rod(end + way * stop, end + way * (stop + 0.010), 0.021, 'chrome', ghost=False)
        over = np.array([sign * 0.07, top - 0.085, stack_z + wheel])
        pulley(w, over, LEFT, wheel)
        for side in (1, -1):
            w.box((0.006, 0.11, 0.05), over + [side * 0.016, 0.03, 0], None, 'steel', 0.002)
        head = np.array([sign * 0.07, info['head'][1] - 0.045, stack_z])
        g.group('stack').rod(head - UP * 0.01, head + UP * 0.02, 0.009, 'chrome')
        g.cable((f'lever{s}', tail), over + FORWARD * wheel, over + UP * wheel, over - FORWARD * wheel, ('stack', head + UP * 0.02))
    return {**info, 'tail': np.array([pivot[0] - 0.07, 0.03, -rear]) * [-1, 1, 1], 'over': np.array([0.07, top - 0.085, stack_z + 2 * wheel])}


class ShoulderPressMachine(SeatedPress):
    """The handles ride on two levers, so the hands follow the machine's arc."""

    id = 'shoulder-press-machine'
    clock = Rep('lift-first', ready=0.8, first=1.5, hold=0.5, second=2.0, dip=0.3)
    defaults = dict(arch=7.0, drop=0.0, chin=0.0, jolt=0.0, u=None)
    numbers = [('{elbow:max}°', 'elbow bend at the start'), ('{ahead:start}°', 'elbows in front of your sides'), ('2 s', 'lowering')]
    show = {'seat': {'mark': ['lowerarm01.L'], 'at': 0.6}, 'arch': {'mark': ['spine04']}, 'drop': {'mark': ['wrist.L'], 'at': 3.3}}
    mistakes = {
        'seat': lambda u, t, ex: {'drop': 0.13},
        'arch': lambda u, t, ex: {'arch': 7 + 24 * smooth(u / 0.35), 'chin': 11 * smooth(u / 0.35)},
        'drop': lambda u, t, ex: {'u': u if t < 2.8 else float(DROPPED(t)), 'jolt': np.exp(-((t - 3.29) / 0.09) ** 2)},
    }
    guides = [
        {'t': 'bones', 'ids': ARM, 'both': 1, 'fault': ['seat']},
        trunk_line('arch'),
        {'t': 'path', 'group': 'leverL', 'view': 'side'},
        ELBOW,
        {'t': 'tag', 'at': CLEAR, 'text': 'Forearms upright', 'view': 'front', 'to': 0.75, 'tone': 'brass', 'take': 'good'},
        fault([0, 0.90, 0.15], seat='Starts too high', arch='Back off the pad', drop='Dropped too fast'),
    ]

    def setup(self, b):
        self.gear, self.feet = Gear(), 0.5
        k = Values(self.defaults)
        self.seat(b, k, 0)
        self.feet = b.position('upperleg01.L')[2] + 0.44
        upper = raised(b, 'L', 45, 30)
        start = b.blade('L', upper) + upper * b.upper + UP * b.fore + OverheadPress.palm(b, 10, 0.0165)
        self.seat(b, k, 1)
        self.place(start, self.longest(b, 0.300, 0.030))
        self.frame = press_station(self.gear, self.start_grip, self.pivot)
        self.guides = [{**g, 'p': (start - self.pivot).tolist()} if g['t'] == 'path' else g for g in self.guides]

    def longest(self, b, x, ahead, soft=10):
        """Where the handle is with the arm almost straight overhead, `x` out from the middle and `ahead` of the shoulder."""
        way = UP
        for _ in range(5):
            shoulder = b.blade('L', way)
            reach = np.linalg.norm(b.stretched('L', way, soft) - shoulder)
            way = np.array([x - shoulder[0], 0, ahead])
            way[1] = np.sqrt(reach ** 2 - way @ way)
        return shoulder + way + OverheadPress.palm(b, 10, 0.0165)

    def place(self, start, far, behind=0.72):
        """Find the pivot that carries the handle from `start` to `far`: how high it sits, how its axis tilts and how far it turns."""
        def miss(v):
            self.pivot, self.tilt = np.array([start[0] - 0.105, v[0], start[2] - behind]), v[1]
            self.start_grip = start
            return self.handle('L', v[2] * 50)[0] - far
        solved = fsolve(miss, [start[1] + 0.15, 0.12, 0.9])
        miss(solved)
        self.turns = solved[2] * 50

    def handle(self, s, angle):
        """Handle position and the lever's rotation."""
        sign = 1 if s == 'L' else -1
        R = axis_angle(unit([-1, -sign * self.tilt, 0]), angle)
        side = np.array([sign, 1, 1])
        return self.pivot * side + R @ ((self.start_grip - self.pivot) * side), R

    def pose(self, b, u, t, k):
        u = u if k.u is None else k.u
        self.seat(b, k, u)
        angle = self.turns * u
        if k.drop:                                      # sitting lower, his arms run out before the levers do
            angle *= (self.longest(b, 0.31, 0.06)[1] - self.start_grip[1]) / (self.handle('L', self.turns)[0][1] - self.start_grip[1])
        places = {'seat': (np.array([0, -k.drop, 0]), UPRIGHT)}
        for s, sign in SIDES:
            point, R = self.handle(s, angle)
            press_grip(b, s, point, unit([sign * u, -1 + 0.95 * u, 0.15 * u]), axis=R @ LEFT, radius=0.0165, back=10)
            places[f'lever{s}'] = (self.pivot * [sign, 1, 1], R)
        tail = lambda a: np.linalg.norm(self.pivot + self.handle('L', a)[1] @ self.frame['tail'] - self.frame['over'])  # noqa: E731
        places['stack'] = (UP * max(tail(angle) - tail(0) + 0.015, 0), UPRIGHT)
        return places

    def measure(self, b, u, t):
        upper = b.position('lowerarm01.L') - b.position('upperarm01.L')
        return {'elbow': b.elbow_angle('L'), 'ahead': np.degrees(np.arctan2(upper[2], upper[0]))}
