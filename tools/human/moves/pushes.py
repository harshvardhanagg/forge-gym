"""Pressing your own weight: push-ups on the floor, dips between bars and off a bench. The hands stay put and the body moves."""
import numpy as np
from scipy.optimize import brentq

from body import FORWARD, PRONE, SIDES, UP, mix, smooth
from gear import Gear
from gym import dip_station, floor_mat
from moves.base import FLOOR_VIEWS, LYING_LABELS, on_toes
from rig import align, rx, ry, unit
from studio import Exercise, Rep, Values


def span(b, elbow):
    """Shoulder to wrist with the elbow bent this much."""
    return np.sqrt(b.upper ** 2 + b.fore ** 2 + 2 * b.upper * b.fore * np.cos(np.radians(elbow)))


def towards(ex, share, **bad):
    """These values moved part of the way from good form to a fault."""
    return {name: mix(ex.defaults[name], value, share) for name, value in bad.items()}


def label(at, text, wrong=None, view='side', side=1, **more):
    """A label for good form, and the words that take its place in the mistakes it is about. The other mistakes leave it out."""
    tag = {'t': 'tag', 'at': at, 'view': view, 'side': side, **more}
    return [{**tag, 'text': text, 'take': 'good'}, *({**tag, 'text': '', 'take': take, 'wrong': {take: words}} for take, words in (wrong or {}).items())]


SHOULDERS = label('upperarm01.L', 'Shoulders down', {'shrug': 'Shoulders up'}, view='front', tone='brass')


def lay_fingers(b, s, bends, thumb, spread=0.0):
    """Lay an open hand on something. `bends` is how far the three bones of each finger lean out of the palm, in degrees from straight;
    `thumb` gives its bones as directions: (towards the knuckles, out of the palm, towards the thumb side)."""
    hand, (along, palm) = b.r(f'wrist.{s}'), b.hand[s]
    side = b[f'finger2-1.{s}'] - b[f'finger5-1.{s}']
    side = unit(side - along * (side @ along))
    for f in range(1, 6):
        for k in range(3):
            name = f'finger{f}-{k + 1}.{s}'
            rest = (b[f'finger{f}-{k + 2}.{s}'] if k < 2 else b.tails[b.id[name]]) - b[name]
            if f == 1:
                way, keep = thumb[k], palm
            else:
                bend = np.radians(bends[f - 2][k])
                way, keep = (np.cos(bend), np.sin(bend), np.tan(np.radians(spread * (3.5 - f)))), side
            b.set(name, hand @ align(rest, keep, along * way[0] + palm * way[1] + side * way[2], keep))


# ---------------------------------------------------------------- on the floor

class PushUp(Exercise):
    """The body is one board that turns about the balls of the feet. The hands never move and the arms take up the rest."""

    id = 'push-up'
    clock = Rep('lower-first', ready=0.8, first=2.0, hold=0.2, second=1.3, dip=0.3)
    views = {**FLOOR_VIEWS, 'front': {'azimuth': 180, 'polar': 12}, 'back': {'azimuth': 0, 'polar': 74}}
    labels = LYING_LABELS
    include = [(0.1, 0.1, 1.0), (-0.1, 0.1, 1.0)]       # room in front of his hair at the bottom
    planted = ('wrist.L', 'wrist.R', 'toe3-1.L', 'toe3-1.R')
    limits = {'wrist': 100}                             # the palms lie flat on the floor under upright arms
    feet, hands, ball = 0.11, 0.32, -0.86               # ankles and palms from the midline, and how far back the balls of the feet are
    gap = 0.05                                          # chest to floor at the bottom
    upright = -1.8                                      # tilts the standing trunk until neck, hips and heels line up
    # flare: upper arms out from the body. turn: fingers turned in. sag: metres the hips hang below the line. nod: head dropped, 0 to 1.
    defaults = dict(flare=44.0, turn=0.0, shrug=-3.0, sag=0.0, depth=1.0, nod=0.0)
    numbers = [('{flare:far}°', 'upper arm to body'), ('{chest:min} cm', 'chest above the floor'), ('2 s', 'lowering'), ('75%', 'of your body weight')]
    show = {'sag': {'mark': ['root']}, 'flare': {'view': 'front', 'mark': ['lowerarm01.L', 'lowerarm01.R']}, 'head': {'mark': ['head']}}
    mistakes = {
        'sag': lambda u, t, ex: {'sag': ex.sinking(u, t)},
        'flare': lambda u, t, ex: towards(ex, smooth(u / 0.65), flare=92, turn=20, shrug=9),
        'head': lambda u, t, ex: {'depth': 0.71, 'nod': smooth(u / 0.9) if t < 3.0 else 1 - smooth((t - 3.0) / 0.45)},
    }
    guides = [
        {'t': 'line', 'a': 'neck01', 'b': 'foot.*', 'view': 'side'},
        {'t': 'bones', 'ids': ['neck01', 'upperleg01.*', 'lowerleg01.*', 'foot.*'], 'view': 'side', 'fault': ['sag']},
        {'t': 'bones', 'ids': ['head', 'neck01'], 'view': 'side', 'take': 'head', 'fault': ['head']},
        {'t': 'bones', 'ids': ['upperarm01.*', 'lowerarm01.*', 'wrist.*'], 'both': 1, 'fault': ['flare']},
        *label({'bone': 'root', 'p': [0, 0.2, 0.1], 'world': 1}, 'One straight line', {'sag': 'Hips sag', 'head': 'Head drops first'}, side=-1, tone='brass'),
        *label([0, -0.07, 0.42], 'Chest {chest} cm up', {'head': 'Chest still high'}, side=-1, **{'from': 0.9}),
        {'t': 'arc', 'o': 'upperarm01.*', 'a': {'bone': 'upperarm01.*', 'p': [0, 0, -0.3], 'world': 1}, 'b': 'lowerarm01.*', 'metric': 'flare',
         'view': 'front', 'r': 0.17, 'from': 0.5},
        {'t': 'tag', 'at': [0.20, 0.1, 0.15], 'text': '', 'view': 'front', 'wrong': {'flare': 'Elbows flare out'}},
    ]

    def setup(self, b):
        self.gear = Gear()
        self.floor = floor_mat(self.gear, 2.0, 0.80)
        self.leg = np.sqrt(b.thigh ** 2 + b.shank ** 2 + 2 * b.thigh * b.shank * np.cos(np.radians(2)))
        k = Values(self.defaults)
        # Straight arms set the top, the chest's distance from the floor sets the bottom.
        self.high = brentq(lambda slope: self.straight(b, slope, k), 8, 32, xtol=1e-4)
        self.low = brentq(lambda slope: self.chest(b, slope, k) - self.gap, -4, 14, xtol=1e-4)
        self.travel = self.hip_height(b, self.high, k) - self.hip_height(b, self.low, k)

    def straight(self, b, slope, k):
        """Puts the hands under the shoulders, and returns how much further away they are than arms with 5 degrees left in the elbow reach."""
        self.board(b, slope, 0, k)
        shoulder = b.blade('L', -UP)
        self.palm = np.array([self.hands, self.floor - 0.002, shoulder[2] - 0.003])
        wrist = self.palm + [0, 0.030, -0.062]
        for _ in range(3):
            shoulder = b.blade('L', unit(wrist - shoulder))
        return np.linalg.norm(shoulder - wrist) - span(b, 5)

    def chest(self, b, slope, k):
        self.board(b, slope, 1, k)
        self.arms(b, k)
        return -b.touch(b.front(), -UP) - self.floor

    def hip_height(self, b, slope, k):
        self.board(b, slope, 0, k)
        return b.position('upperleg01.L')[1]

    def trunk(self, b, hips, slope, u, k, arch=0.0):
        """Neck, back and hips in line at this slope. `arch` lets the lower back sag."""
        tip = PRONE @ rx(-slope)
        pelvis, chest = tip @ rx(self.upright + 0.28 * arch), tip @ rx(self.upright - 0.72 * arch + 9 * k.nod)
        b.trunk(hips, pelvis, chest, head=PRONE @ rx(mix(-4, -10, u) - slope), spread=(0.25, 0.5, 0.75, 0.95, 1.0))
        if k.nod:
            for name, bend in (('neck01', 36), ('neck02', 50), ('neck03', 50), ('head', 34), ('jaw', 34)):
                b.set(name, b.r(name) @ rx(bend * k.nod))
        b.blades(retract=mix(-4, 8, smooth(u)), raise_=k.shrug)

    def foot(self, b, s, pitch):
        return on_toes(b, s, self.feet, self.ball, self.floor - 0.0055, pitch)

    def board(self, b, slope, u, k):
        """Feet, legs and trunk turned about the balls of the feet as one piece."""
        feet = {s: self.foot(b, s, 91 - slope) for s, _ in SIDES}
        self.trunk(b, feet['L']['ankle'] * [0, 1, 1] + PRONE @ rx(-slope) @ UP * self.leg, slope, u, k)
        for s, _ in SIDES:
            b.leg_to(s, feet[s], knee=b.r('root') @ FORWARD)

    def sink(self, b, slope, u, k):
        """Let the hips hang below the line. The shoulders stay where they are and the feet roll to suit."""
        shoulder, hip = b.blade('L', -UP), b.position('upperleg01.L')

        def droop(arch):
            self.trunk(b, (0, 0.5, 0), slope, u, k, arch)
            b.shift((shoulder - b.blade('L', -UP)) * [0, 1, 1])
            return hip[1] - k.sag - b.position('upperleg01.L')[1]
        droop(brentq(droop, 0, 50, xtol=1e-4))
        for s, _ in SIDES:
            hip = b.position(f'upperleg01.{s}')
            pitch = brentq(lambda p: np.linalg.norm(self.foot(b, s, p)['ankle'] - hip) - self.leg, 50, 125, xtol=1e-4)  # noqa: B023
            b.leg_to(s, self.foot(b, s, pitch), knee=b.r('root') @ FORWARD)

    def arms(self, b, k):
        out, turn = np.radians(k.flare), np.radians(3 - k.turn)
        for s, sign in SIDES:
            b.flat(s, self.palm * [sign, 1, 1], np.array([sign * np.sin(turn), 0, np.cos(turn)]), UP, np.array([sign * np.sin(out), 0, -np.cos(out)]))
            # Each fingertip comes down just far enough to touch the floor.
            lay_fingers(b, s, [np.array([1, 2, 3]) * curl for curl in (5.4, 6.6, 7.2, 7.5)], ((1, 0.18, 1), (1, 0.18, 0.64), (1, 0.18, 0.38)), spread=5)

    def sinking(self, u, t):
        """How far the hips sag: early on the way down, and on the way up they follow the shoulders late."""
        _, start, end = self.clock.phases[3]
        if t < start:
            return mix(0.11 * smooth(u / 0.45), 0.04, smooth((u - 0.5) / 0.5))
        late = smooth(((t - start) / (end - start) - 0.25) / 0.75)
        return self.travel * (1 - u - late) + 0.04 * (1 - late)

    def pose(self, b, u, t, k):
        slope = mix(self.high, self.low, u * k.depth)
        self.board(b, slope, u, k)
        if k.sag > 1e-4:
            self.sink(b, slope, u, k)
        self.arms(b, k)
        return {}

    def measure(self, b, u, t):
        arm = b.position('lowerarm01.L') - b.position('upperarm01.L')
        return {'elbow': b.elbow_angle('L'), 'flare': np.degrees(np.arctan2(arm[0], -arm[2])), 'chest': (-b.touch(b.front(), -UP) - self.floor) * 100}


# ---------------------------------------------------------------- between two bars

class Dips(Exercise):
    """Held up by the hands alone, so at every moment the body hangs where its balance point is right over them."""

    id = 'dips'
    clock = Rep('lower-first', ready=0.8, first=2.0, hold=0.2, second=1.2, dip=0.3)
    views = {'quarter': {'azimuth': 52, 'polar': 79}}        # past the post that would hide his legs
    include = [(0, 0.26, 0), (0, 1.3, 0.70)]                 # shows the floor he is clear of, and leaves room in front of him
    planted = ('wrist.L', 'wrist.R')
    bars, apart, radius = 1.08, 0.29, 0.0175
    tilt, deep = 27, 0.030              # the hand leans out over the bar, which lies low in the palm right under the forearm
    # lean, far_lean: trunk at the top and at the bottom. under: how far the shoulders end below the elbows. ahead: metres from the hands to his
    # balance point at the bottom. curl: upper back rounded.
    defaults = dict(lean=11.0, far_lean=36.0, under=0.035, ahead=0.0, shrug=-8.0, retract=4.0, curl=0.0, go=None)
    numbers = [('{lean:max}°', 'forward lean'), ('{elbow:far}°', 'elbow bend'), ('2 s', 'lowering'), ('1.2 s', 'pushing up')]
    show = {'deep': {'mark': ['upperarm01.L']}, 'shrug': {'view': 'front', 'mark': ['shoulder01.L', 'shoulder01.R']}, 'upright': {'mark': ['spine02', 'lowerarm01.L']}}
    mistakes = {
        'deep': lambda u, t, ex: {'under': 0.15, 'go': ex.plunge(t), **towards(ex, smooth((ex.plunge(t) - 0.6) / 0.4), retract=-8, curl=6)},
        'shrug': lambda u, t, ex: towards(ex, ex.all_along(t), shrug=12 + 9 * u, retract=-9 - 4 * u, curl=9 + 9 * u),
        'upright': lambda u, t, ex: {'far_lean': 8.0, 'under': -0.02, 'ahead': 0.055},
    }
    guides = [
        {'t': 'line', 'a': 'root', 'b': {'bone': 'root', 'p': [0, 0.60, 0], 'world': 1}, 'view': 'side'},
        {'t': 'bones', 'ids': ['root', 'spine03', 'spine01', 'neck01'], 'view': 'side', 'fault': ['upright']},
        {'t': 'bones', 'ids': ['upperarm01.*', 'lowerarm01.*', 'wrist.*'], 'both': 1, 'fault': ['deep', 'upright']},
        *label({'bone': 'spine02', 'p': [0, 0, 0.17], 'world': 1}, 'Lean {lean}°', {'upright': 'Too upright'}),
        *label('lowerarm01.*', 'Elbow {elbow}°', {'deep': 'Too deep'}, side=-1),
        *SHOULDERS,
    ]

    @staticmethod
    def plunge(t):
        """Down past the right depth, half a second at the bottom, then slowly up."""
        return float(smooth((t - 0.8) / 1.9) * (1 - smooth((t - 3.2) / 1.0)))

    @staticmethod
    def all_along(t):
        """0 at both ends of the clip and 1 between, for a fault that is there the whole rep."""
        return float(smooth(t / 0.7) * (1 - smooth((t - 3.7) / 0.5)))

    def setup(self, b):
        self.gear = Gear()
        dip_station(self.gear, self.bars, self.apart, length=-0.56)         # the posts stand in front of him, clear of the bent legs
        self.lows, k = {}, Values(self.defaults)

        def straight(height):
            self.hang(b, height, 0, k)
            return b.elbow_angle('L') - 5
        self.high = brentq(straight, 0.45, 0.59, xtol=1e-5)

    def low(self, b, k):
        """Height of the shoulder joints over the bars that leaves them `k.under` below the elbows."""
        key = k.far_lean, k.under, k.ahead
        if key not in self.lows:
            still = Values({**self.defaults, 'far_lean': k.far_lean, 'under': k.under, 'ahead': k.ahead})

            def above(height):
                self.hang(b, height, 1, still)
                return b.position('lowerarm01.L')[1] - b.position('upperarm01.L')[1] - k.under
            self.lows[key] = brentq(above, 0.14, 0.50, xtol=1e-5)
        return self.lows[key]

    def body(self, b, u, k, shrug, retract, curl):
        lean = mix(k.lean, k.far_lean, u)
        b.trunk((0, 1, 0), rx(lean - 0.5 - 0.35 * curl), rx(lean - 3.5 + 0.65 * curl), head=rx(mix(13, 0.9 * lean, u) + curl))
        b.blades(retract, shrug)
        for s, _ in SIDES:
            b.leg_by(s, flex=3, out=-5.5, turn=12, knee=98 if s == 'R' else 86, ankle=-28)       # one ankle rests on the other

    def hang(self, b, height, u, k):
        """Shoulder joints this far over the bars, with the balance point above the hands. Shoulders that give way hang from the same two joints."""
        sound, now = ([v[name] for name in ('shrug', 'retract', 'curl')] for v in (self.defaults, k))
        self.body(b, u, k, *sound)
        for _ in range(8):
            self.arms(b, fingers=False)
            miss = np.array([0, self.bars + height - b.position('upperarm01.L')[1], k.ahead * u - b.centre_of_mass()[2]])
            b.shift(miss)
            if np.abs(miss).max() < 1e-4:
                break
        if now != sound:
            joint = b.position('upperarm01.L')
            self.body(b, u, k, *now)
            for _ in range(4):
                self.arms(b, fingers=False)
                b.shift((joint - b.position('upperarm01.L')) * [0, 1, 1])

    def arms(self, b, fingers=True):
        a, out = np.radians(self.tilt), np.radians(28)
        for s, sign in SIDES:
            along, palm = np.array([sign * np.sin(a), -np.cos(a), 0]), np.array([-sign * np.cos(a), -np.sin(a), 0])
            b.hold(s, np.array([sign * self.apart, self.bars, 0]), FORWARD, along, palm, np.array([sign * np.sin(out), 0, -np.cos(out)]),
                   radius=self.radius, deep=self.deep, fingers=fingers)

    def pose(self, b, u, t, k):
        u = u if k.go is None else k.go
        self.hang(b, mix(self.high, self.low(b, k), u), u, k)
        self.arms(b)
        return {}

    def measure(self, b, u, t):
        return {'lean': b.lean(), 'elbow': b.elbow_angle('L')}


# ---------------------------------------------------------------- off the edge of a bench

def bench_behind(g, top, edge=0.0, length=1.20, depth=0.30):
    """A flat bench standing crossways behind him, its long edge at z = `edge`. The pad never turns to glass, because his hands rest on it."""
    w, z = g.world, edge - depth / 2
    w.box((length, 0.07, depth), (0, top - 0.035, z), None, 'pad', 0.026, ghost=False)
    w.box((length - 0.12, 0.02, depth - 0.06), (0, top - 0.08, z), None, 'frame', 0.006)
    w.beam((-length * 0.36, 0.17, z), (length * 0.36, 0.17, z), 0.05, 0.06)
    for side in (1, -1):
        x = side * length * 0.36
        w.beam((x, 0.05, z), (x, top - 0.085, z), 0.06, 0.06)
        w.beam((x, 0.033, z - 0.20), (x, 0.033, z + 0.20), 0.06, 0.05)
        for end in (1, -1):
            w.box((0.068, 0.058, 0.045), (x, 0.03, z + end * 0.20), None, 'rubber', 0.008)


class BenchDips(Exercise):
    """The heels of the hands hold the edge of a bench behind him, and the hips slide down close in front of it."""

    id = 'bench-dips'
    clock = Dips.clock
    views = {'quarter': {'azimuth': 55, 'polar': 80}}       # enough from the side to see the elbows go straight back
    include = [(0, 0.45, -0.46)]                    # room behind him for the bench and the elbows
    planted = ('wrist.L', 'wrist.R', 'foot.L', 'foot.R')
    limits = {'wrist': 80}                          # his weight rests on the heels of the hands, so the hands lie back
    top, hips, ankle = 0.45, 0.092, 0.55            # height of the bench; hip joints and ankles in front of its edge
    # lean, far_lean: trunk at the top and at the bottom. away: metres the hips have drifted off. deep: 1 sinks until the elbows are above the shoulders.
    defaults = dict(lean=5.0, far_lean=10.0, shrug=-9.0, retract=6.0, curl=0.0, away=0.0, deep=0.0)
    numbers = [('{elbow:max}°', 'elbow bend at the bottom'), ('{drop:max} cm', 'hip drop'), ('2 s', 'lowering')]
    show = {'deep': {'mark': ['lowerarm01.L', 'upperarm01.L']}, 'hips': {'mark': ['root']}, 'shrug': {'view': 'front', 'mark': ['shoulder01.L', 'shoulder01.R']}}
    mistakes = {
        'deep': lambda u, t, ex: {'deep': 1.0, **towards(ex, smooth((u - 0.5) / 0.5), retract=-9, shrug=2, curl=13)},
        'hips': lambda u, t, ex: towards(ex, ex.drift(t), away=0.17, lean=-15, far_lean=-15),
        'shrug': lambda u, t, ex: towards(ex, ex.creep(t), retract=-10, shrug=14, curl=14),
    }
    guides = [
        {'t': 'line', 'a': 'upperarm01.*', 'b': {'bone': 'upperarm01.*', 'p': [0, 0, -0.34], 'world': 1}, 'view': 'side', 'from': 0.5},
        {'t': 'bones', 'ids': ['root', 'spine03', 'spine01', 'neck01'], 'view': 'side', 'fault': ['hips', 'shrug']},
        {'t': 'bones', 'ids': ['upperarm01.*', 'lowerarm01.*', 'wrist.*'], 'both': 1, 'fault': ['deep', 'hips']},
        *label('lowerarm01.*', 'Elbow {elbow}°', {'deep': 'Too deep'}, side=-1),
        *label([0, 0.19, 0.40], 'Hips stay close', {'hips': 'Hips drift away'}, side=-1, tone='brass'),
        *SHOULDERS,
    ]

    @staticmethod
    def drift(t):
        """The hips creep away from the bench: off at once, further all through the rep, and back for the next loop."""
        return float((0.65 * smooth(t / 0.9) + 0.35 * smooth((t - 0.9) / 2.2)) * (1 - smooth((t - 3.5) / 0.7)))

    @staticmethod
    def creep(t):
        """The shoulders ride up as he starts to lower and stay up when the arms straighten."""
        return float(smooth((t - 0.5) / 0.9) * (1 - smooth((t - 3.85) / 0.35)))

    def setup(self, b):
        self.gear = Gear()
        bench_behind(self.gear, self.top)
        k = Values(self.defaults)

        def depth(rule, least, most):
            def miss(height):
                self.sink(b, height, 1, k)
                return rule()
            return brentq(miss, least, most, xtol=1e-5)
        self.low = depth(lambda: b.elbow_angle('L') - 85, 0.20, 0.48)
        self.deepest = depth(lambda: (b.position('lowerarm01.L') - b.position('upperarm01.L'))[1] - 0.03, 0.12, 0.40)
        self.pose(b, 0, 0, k)
        self.first = b.position('upperleg01.L')[1]

    def sink(self, b, height, u, k):
        """Shoulder joints from as high as nearly straight arms put them (u = 0) down to `height` above the wrists (u = 1)."""
        lean = mix(k.lean, k.far_lean, u)
        b.trunk((0, 0.5, self.hips + k.away), rx(lean - 0.5 - 0.3 * k.curl), rx(lean - 3.5 + 0.7 * k.curl), head=rx(2 + 0.5 * k.curl))
        b.blades(k.retract, k.shrug)
        for _ in range(5):
            self.arms(b)
            gap = b.position('upperarm01.L') - b.position('wrist.L')
            high = np.sqrt(span(b, 5) ** 2 - gap[0] ** 2 - gap[2] ** 2)
            b.shift([0, mix(high, height, u) - gap[1], 0])
        for s, sign in SIDES:
            b.leg_to(s, b.foot(s, 0.14, self.ankle, toes=6), knee=unit([sign * 0.12, 0.5, 1]))

    def arms(self, b):
        a = np.radians(30)                          # how far the hand slopes down over the edge
        for s, sign in SIDES:
            turn, edge = ry(sign * 6), np.array([sign * 0.228, self.top - 0.026, -0.026])          # the middle of the pad's rounded edge
            along, palm = turn @ np.array([0, -np.sin(a), np.cos(a)]), turn @ np.array([0, -np.cos(a), -np.sin(a)])
            b.reach(s, edge - palm * 0.054 - along * 0.046, b.hand_rotation(s, along, palm), unit([sign * 0.12, 0, -1]))

    def pose(self, b, u, t, k):
        self.sink(b, mix(self.low, self.deepest, k.deep), u, k)
        self.arms(b)
        for s, _ in SIDES:
            lay_fingers(b, s, [(62, 91, 107)] * 4, ((0.80, 0.08, 0.60), (0.92, 0.25, 0.30), (0.86, 0.48, 0.15)))       # bent over the edge
        return {}

    def measure(self, b, u, t):
        return {'elbow': b.elbow_angle('L'), 'drop': (self.first - b.position('upperleg01.L')[1]) * 100, 'knee': b.knee_angle('L')}
