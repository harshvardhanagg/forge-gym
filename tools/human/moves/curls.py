"""Curls: the upper arm stays put and the elbow does the work."""
import numpy as np

from body import FORWARD, LEFT, SIDES, UP, UPRIGHT, mix, smooth
from gear import Gear, pointing, turn_to
from gym import bench, dumbbell, ez_bar, fixed_bar, straight_handle, tower
from moves.base import Standing
from rig import axis_angle, rx, ry, rz, unit
from studio import Rep

ARM = ['upperarm01.*', 'lowerarm01.*', 'wrist.*', 'finger3-1.*']
TRUNK = ['root', 'spine03', 'spine01', 'neck01']
BEHIND = {'bone': 'spine02', 'p': [0, 0, -0.13]}


def keyed(t, *keys):
    """Eases from one (time, value) to the next."""
    for (a, x), (b, y) in zip(keys, keys[1:]):
        if t < b:
            return mix(x, y, smooth((t - a) / (b - a)))
    return keys[-1][1]


def fingers_together(b, s, ways=(-4, 5, 11, 15)):
    """The lifter's fingers rest spread apart; this turns the first to the little finger back side by side."""
    for f, way in enumerate(ways, 2):
        for j in (1, 2, 3):
            name = f'finger{f}-{j}.{s}'
            b.set(name, b.r(name) @ axis_angle(b.hand[s][1], way * (1 if s == 'L' else -1)))


def tag(at, text='', side=-1, view='side', span=(0, 1), **more):
    """A label beside a point. In a side view -1 puts it behind him and 1 in front. `span` is the part of the rep that shows it.
    The points stand in clear space: from a moving joint the app would send the label from one side of him to the other during the rep."""
    limits = {k: v for k, v in zip(('from', 'to'), span) if 0 < v < 1}      # no limit at the very ends, where a stored 1 can read back as a little more
    return {'t': 'tag', 'at': at, 'text': text, 'view': view, 'side': side, **limits, **more}


def near(joint, *offset):
    return {'bone': joint, 'p': list(offset), 'world': 1}


def lines(group):
    """The guide lines every curl shares: the upper arm's plumb line, the weight's path, the arm, and the trunk when he leans."""
    leaning = [{'t': 'bones', 'ids': TRUNK, 'view': 'side', 'take': k, 'fault': [k]} for k in ('swing', 'lean', 'arch')]
    return [
        {'t': 'line', 'a': 'upperarm01.*', 'b': near('upperarm01.*', 0, -0.36, 0), 'view': 'side'},
        {'t': 'path', 'group': group, 'view': 'side'}, *leaning,
        {'t': 'bones', 'ids': ARM, 'both': 1, 'fault': ['elbows', 'short', 'turn', 'flare', 'wrists']},
    ]


def notes(**wrong):
    """The labels of a standing curl, just behind his back at elbow height, where no arm ever crosses them. `wrong` names each mistake."""
    return [
        tag(BEHIND, 'Elbow {elbow}°'),
        tag(BEHIND, wrong={'swing': 'Leaning back', 'lean': 'Leaning back', 'elbows': 'Elbows drift', **wrong}),
        tag('lowerarm01.*', 'Elbows still', 1, 'front', tone='brass', wrong=wrong),
    ]


def forearm(upper, bend, side):
    """The forearm's direction and its angle from straight down, for this elbow bend and sideways lean."""
    level = np.sqrt(1 - side ** 2)
    size = np.hypot(upper[1], upper[2]) * level
    turn = np.arctan2(upper[2], -upper[1]) + np.arccos(np.clip((np.cos(np.radians(bend)) - upper[0] * side) / size, -1, 1))
    return np.array([side, -level * np.cos(turn), level * np.sin(turn)]), turn


def elbow_hint(shoulder, elbow, wrist):
    """Which way the elbow points from the line between shoulder and wrist."""
    line = unit(wrist - shoulder)
    return unit(elbow - shoulder - line * ((elbow - shoulder) @ line))


def swing(u, t, ex):
    """Dip, throw the weight up with the hips, let it drop and rock forward."""
    return {'lean': keyed(t, (0.3, 0), (0.75, 6), (1.25, -25), (2.0, -9), (2.6, -8), (3.45, 7), (4.3, 0)), 'knee': keyed(t, (0.3, 6), (0.75, 17), (1.2, 4), (2.0, 6)),
            'drift': keyed(t, (0.3, 0), (0.75, -7), (1.3, 12), (2.0, 6), (2.6, 6), (3.5, -9), (4.3, 0)), 'at': keyed(t, (0.75, 0), (1.42, 1), (2.6, 1), (3.5, 0))}


class Curl(Standing):
    """Standing still with the upper arms hanging `out` from the body. They point `hang` degrees forward at the bottom and `settle` from halfway
    up; `drift` carries the elbows forward on top of that."""

    clock = Rep('lift-first', ready=0.7, first=1.5, hold=0.3, second=2.0)
    defaults = {**Standing.defaults, 'width': 0.14, 'toes': 8, 'lean': 0.0, 'low': 5, 'high': 130, 'out': 8.0, 'hang': 0.0, 'settle': 4.0, 'drift': 0.0, 'at': None}
    show = {'swing': {'mark': ['spine02']}, 'elbows': {'mark': ['lowerarm01.L']}, 'short': {'mark': ['lowerarm01.L'], 'at': 4.3}}       # `at`: the app starts 1.4 s before it

    def body(self, b, k, bend):
        """The whole body gives a little as the weight moves out in front."""
        self.stand(b, type(k)(k, lean=k.lean - 0.8 * np.sin(np.radians(bend))))

    def upper(self, b, s, k, u):
        out, ahead = np.radians(k.out), np.radians(mix(k.hang, k.settle, smooth(u * 1.5)) + k.drift)
        return b.way(s, np.sin(out), -np.cos(out) * np.cos(ahead), np.cos(out) * np.sin(ahead), frame=UPRIGHT)

    def measure(self, b, u, t):
        elbow = b.elbow_angle('L')
        self.straight = getattr(self, 'straight', elbow)
        return {'elbow': elbow, 'travel': elbow - self.straight, 'lean': b.lean(), 'turn': round(abs(b.forearm_turn('L')), 1), 'wrist': round(b.wrist_bend('L'), 1)}


class DumbbellCurl(Curl):
    """A dumbbell in each hand. `turn` is how far the palms face up: 0 thumbs up, 90 palms up. `splay` swings the forearms outwards."""

    defaults = {**Curl.defaults, 'turn': 0.0, 'splay': 0.0}
    load = 12
    guides = lines('bellL') + notes(short='Stops short', turn='Palms turn up')

    def setup(self, b):
        self.gear = Gear()
        for s, _ in SIDES:
            dumbbell(self.gear.group(f'bell{s}'), self.load)

    def pose(self, b, u, t, k):
        u = u if k.at is None else k.at
        bend = mix(k.low, k.high, u)
        self.body(b, k, bend)
        places = {}
        for s, _ in SIDES:
            ahead = b.way(s, np.tan(np.radians(k.splay)), 0, 1, frame=UPRIGHT)
            point, _, frame = b.bend(s, self.upper(b, s, k, u), ahead, bend, turn=self.palms(bend, k), radius=0.0165)
            fingers_together(b, s)
            places[f'bell{s}'] = (point, frame @ ry(30))       # a flat side towards the leg
        return places

    def palms(self, bend, k):
        return k.turn


class BicepCurl(DumbbellCurl):
    id = 'bicep-curl'
    level = 90.0        # elbow bend by which the palms have turned up
    defaults = {**DumbbellCurl.defaults, 'high': 135, 'turn': None}
    numbers = [('{travel:max}°', 'elbow travel'), ('{level:max}°', 'palms up by this bend'), ('1.5 s', 'lifting'), ('2 s', 'lowering')]
    mistakes = {
        'swing': lambda u, t, ex: {**swing(u, t, ex), 'turn': keyed(t, (0.9, 0), (1.5, 90), (2.7, 90), (3.35, 0))},
        'elbows': lambda u, t, ex: {'drift': 38 * smooth((u - 0.5) / 0.5), 'high': 139},
        'short': lambda u, t, ex: {'low': 60, 'turn': 90},
    }

    def palms(self, bend, k):
        return 90 * smooth((bend - 30) / (self.level - 30)) if k.turn is None else k.turn

    def measure(self, b, u, t):
        return {**super().measure(b, u, t), 'level': self.level}


class HammerCurl(DumbbellCurl):
    id = 'hammer-curl'
    numbers = [('{elbow:max}°', 'elbow bend at the top'), ('{turn:max}°', 'palm turn'), ('1.5 s', 'lifting'), ('2 s', 'lowering')]
    show = {**Curl.show, 'turn': {'view': 'quarter', 'mark': ['wrist.L', 'wrist.R'], 'at': 1.8}}
    mistakes = {
        'turn': lambda u, t, ex: {'turn': 78 * smooth((mix(5, 130, u) - 40) / 60)},
        'swing': swing,
        'elbows': lambda u, t, ex: {'drift': 38 * smooth((u - 0.5) / 0.5), 'high': 138},
    }


class BarCurl(Curl):
    """Both hands on one bar. `grip` is where the left hand holds it and which way the bar runs there, in the bar's own frame.

    The bar's y axis points away from the palms, so an EZ bar meets either grip with the thumb side higher. The bar hangs in front of
    the thighs, so straight arms point a little forward there and settle beside the ribs as it lifts off.
    """

    defaults = {**Curl.defaults, 'lean': 1.0, 'out': 2.0, 'hang': 4.0, 'wrist': 0.0}
    guides = lines('bar') + notes(wrists='Wrists bend', flare='Elbows out')
    under = True                                # palms up
    grip = ((0.225, 0, 0), (1, 0, 0))

    def setup(self, b):
        self.gear = Gear()
        self.build(b, self.gear)
        # The bar starts against the thighs: find the elbow bend where it meets them.
        cloth = b.mesh['shorts']
        lo, hi = 5.0, 40.0
        for _ in range(12):
            low = (lo + hi) / 2
            self.defaults = {**self.defaults, 'low': low}
            bar, _ = self.start(b)['bar']
            gap = np.linalg.norm((b.skin(cloth['position'], cloth['index'], cloth['weight']) - bar)[:, 1:], axis=1).min() - 0.0145
            lo, hi = (low, hi) if gap < self.gap else (lo, low)

    gap = 0.002

    def pose(self, b, u, t, k):
        u = u if k.at is None else k.at
        bend = mix(k.low, k.high, u)
        self.body(b, k, bend)
        return {'bar': self.hands(b, self.upper(b, 'L', k, u), bend, k.wrist)}

    def hands(self, b, upper, bend, wrist=0.0):
        """Plans the left arm from its angles, then closes both hands on the bar that follows from it."""
        point, axis = np.array(self.grip[0]), unit(self.grip[1])
        shoulder, flip, side = b.blade('L', upper), 1 if self.under else -1, 0.0
        elbow = shoulder + upper * b.upper
        for _ in range(8):
            fore, turn = forearm(upper, bend, side)
            turn += np.radians(wrist) * flip
            face = np.array([0, np.sin(turn), np.cos(turn)]) * flip
            along = rx(-wrist * flip) @ fore
            R = np.stack([LEFT, -face, np.cross(LEFT, -face)], axis=1)
            palm = unit(np.cross(R @ axis, along))
            palm = palm * np.sign(palm @ face)
            hand = along * b.HAND + palm * (b.PALM + 0.0145)
            side = ((R @ point)[0] - hand[0] - elbow[0]) / b.fore
        bar = (elbow + fore * b.fore + hand - R @ point) * [0, 1, 1]
        bent, _ = forearm(upper, max(bend, 5), side)        # a straight arm does not show which way its elbow points
        back = elbow_hint(shoulder, elbow, elbow + bent * b.fore)
        for s, sign in SIDES:
            m = np.array([sign, 1, 1])
            b.hold(s, bar + R @ point * m, R @ axis * m, along * m, palm * m, back * m)
            fingers_together(b, s)
        return bar, R


class BarbellCurl(BarCurl):
    id = 'barbell-curl'
    clock = Rep('lift-first', ready=0.7, first=1.5, hold=0.5, second=2.0)
    defaults = {**BarCurl.defaults, 'width': 0.19, 'knee': 10, 'high': 132}
    numbers = [('{travel:max}°', 'elbow travel'), ('{elbow:max}°', 'elbow bend at the top'), ('1.5 s', 'lifting'), ('2 s', 'lowering')]
    show = {**Curl.show, 'wrists': {'mark': ['wrist.L']}}
    mistakes = {
        'swing': swing,
        'elbows': lambda u, t, ex: {'drift': 38 * smooth((u - 0.45) / 0.55), 'high': 137},
        'wrists': lambda u, t, ex: {'wrist': -40 * np.sin(np.pi * u ** 0.75)},
    }

    def build(self, b, g):
        fixed_bar(g.group('bar'), (10,))


class ReverseCurl(BarCurl):
    id = 'reverse-curl'
    defaults = {**BarCurl.defaults, 'high': 130, 'hang': 9.0}
    under = False
    grip = ((0.19, 0.02, 0), (0.07, -0.04, 0))
    numbers = [('{elbow:max}°', 'elbow bend at the top'), ('{wrist:max}°', 'wrist bend'), ('1.5 s', 'lifting'), ('2 s', 'lowering')]
    show = {**Curl.show, 'wrists': {'mark': ['wrist.L']}, 'flare': {'view': 'front', 'mark': ['lowerarm01.L', 'lowerarm01.R'], 'at': 2.1}}
    mistakes = {
        'wrists': lambda u, t, ex: {'wrist': 40 * np.sin(np.pi * u ** 0.75)},
        'flare': lambda u, t, ex: {'out': 2 + 32 * smooth(u / 0.8), 'drift': 18 * smooth(u / 0.8), 'shrug': 12 * smooth(u / 0.8)},
        'swing': swing,
    }

    def build(self, b, g):
        ez_bar(g.group('bar'), (5,))


class CableCurl(BarCurl):
    id = 'cable-curl'
    clock = Rep('lift-first', ready=0.7, first=1.5, hold=0.5, second=2.0)
    defaults = {**BarCurl.defaults, 'width': 0.16, 'knee': 10, 'high': 130, 'out': 0.5, 'hang': 7.0, 'near': 0.0}
    grip = ((0.19, 0, 0), (1, 0, 0))
    first_view = 'side'
    numbers = [('{elbow:max}°', 'elbow bend at the top'), ('50 cm', 'from the pulley'), ('1.5 s', 'lifting'), ('2 s', 'lowering')]
    show = {**Curl.show, 'lean': {'mark': ['spine02']}, 'close': {'mark': ['foot.L'], 'at': 4.5}}
    mistakes = {
        'lean': lambda u, t, ex: {'lean': 1 - 26 * smooth((u - 0.25) / 0.6)},
        'elbows': lambda u, t, ex: {'drift': 38 * smooth((u - 0.45) / 0.55), 'high': 137},
        'close': lambda u, t, ex: {'near': 0.38, 'width': 0.12},
    }
    guides = lines('bar') + notes() + [
        {'t': 'line', 'a': near('foot.*', 0, -0.08, 0), 'b': [0, 0.012, 0.50], 'view': 'side'},
        *(tag([0, 0.03, 0.25], '50 cm', 1, tone='brass', take=k) for k in ('good', 'lean', 'elbows')),
        tag(near('foot.*', 0, -0.02, -0.07), wrong={'close': 'Too close'}), tag(near('lowerleg01.*', 0, -0.05, -0.05), span=(0, 0.15), wrong={'close': 'Cable hangs slack'}),
    ]
    kinks = 7           # points along the cable, so it can sag

    def build(self, b, g):
        # The pulley sits on an arm in front of the column, so there is room to curl even when standing right over it.
        self.tower = tower(g, (0, 0, 0.88), -FORWARD, 0.15, reach=0.38)
        frame = self.tower['frame']
        frame.beam((0, 0.115, 0.06), (0, 0.115, 0.37), 0.05, 0.04)
        frame.beam((0, 0.0, 0.31), (0, 0.10, 0.31), 0.05, 0.05)
        frame.box((0.20, 0.025, 0.06), (0, 0.0125, 0.31), m='rubber', r=0.006)
        straight_handle(g.group('bar'), 0.25)
        for i in range(self.kinks):
            g.group(f'cable{i}').rod((0, -0.002, 0), (0, 0.002, 0), 0.0028, 'cable', ghost=False)
        g.cable(self.tower['out'], *[(f'cable{i}', (0, 0, 0)) for i in range(self.kinks)], ('bar', (0, 0.066, 0)))

    def pose(self, b, u, t, k):
        bar = super().pose(b, u, t, k)['bar'][0] + FORWARD * k.near
        b.shift(FORWARD * k.near)
        out = self.tower['out']
        turn = pointing(bar, out)
        end = bar + turn @ np.array([0, 0.066, 0])
        places = {'bar': (bar, turn), **self.pulled(self.tower, end)}
        # With the stack down, the spare length bows out towards the machine.
        long, gap = self.rest['stack'], np.linalg.norm(end - out)
        bow = np.sqrt(max(long - gap, 0) * gap * 0.375)
        for i in range(self.kinks):
            x = (i + 1) / (self.kinks + 1)
            places[f'cable{i}'] = (mix(out, end, x) + np.array([0.7, 0, 0.7]) * bow * np.sin(np.pi * x), UPRIGHT)
        return places


def flat_bell(group, radius, thick=0.060):
    """A round dumbbell with flat ends, standing upright: handle along y through the origin."""
    group.rod((0, -0.068, 0), (0, 0.068, 0), 0.0165, 'chrome', ghost=False)
    for side in (1, -1):
        edge = [(0.001, 0), (radius - 0.006, 0), (radius, 0.006), (radius, thick - 0.006), (radius - 0.006, thick), (0.001, thick)]
        group.lathe(edge, (0, side * 0.066, 0), (0, side, 0), 'rubber', ghost=False)
        group.rod((0, side * (0.066 + thick), 0), (0, side * (0.0675 + thick), 0), radius * 0.62, 'iron', ghost=False)
        group.rod((0, side * (0.066 + thick), 0), (0, side * (0.0682 + thick), 0), radius * 0.16, 'brass', ghost=False)


class WaiterCurl(Curl):
    """One dumbbell stands on both palms. The hands take the place its head needs, so it stays upright whatever the forearms do."""

    id = 'waiter-curl'
    clock = Rep('lift-first', ready=0.7, first=1.5, hold=0.5, second=2.0)
    defaults = {**Curl.defaults, 'out': 0.0, 'hang': 3.0, 'low': 45, 'tip': 0.0, 'hook': 5.0}
    head = 0.078                    # radius of the dumbbell's ends
    palm = np.array([0.072, 0.066 + 0.0065, -0.014])        # middle of the left palm, from the middle of the handle: pressed on the head's underside
    fingers = ry(-10) @ FORWARD
    limits = {'wrist': 55}          # the wrists do bend this far at both ends: that is what keeps the dumbbell upright
    numbers = [('{travel:max}°', 'elbow travel'), ('{elbow:max}°', 'elbow bend at the top'), ('1.5 s', 'lifting'), ('2 s', 'lowering')]
    show = {**Curl.show, 'tip': {'mark': ['wrist.L']}, 'lean': {'mark': ['spine02']}}
    mistakes = {
        'tip': lambda u, t, ex: {'tip': 37 * (1 - smooth((u - 0.2) / 0.55)), 'low': 62, 'drift': 13 * (1 - smooth(u / 0.7)), 'hook': 5 + 24 * (1 - smooth((u - 0.2) / 0.55))},
        'elbows': lambda u, t, ex: {'drift': 34 * smooth((u - 0.35) / 0.65), 'high': 118},
        'lean': lambda u, t, ex: {'lean': -24 * smooth((u - 0.12) / 0.5), 'drift': 18 * smooth((u - 0.12) / 0.5), 'high': 120},
    }
    guides = lines('bell') + notes() + [
        {'t': 'line', 'a': {'group': 'level', 'p': [0, 0.13, 0]}, 'b': {'group': 'level', 'p': [0, -0.30, 0]}},
        {'t': 'bones', 'ids': [{'group': 'bell', 'p': [0, 0.13, 0]}, {'group': 'bell', 'p': [0, -0.13, 0]}], 'take': 'tip', 'fault': ['tip']},
        tag({'group': 'bell', 'p': [0, 0.10, 0.08]}, 'Level like a tray', 1, tone='brass', take='good'),
        tag({'group': 'bell', 'p': [0, 0.10, 0.08]}, side=1, wrong={'tip': 'Plate tips'}),
    ]

    def setup(self, b):
        self.gear = Gear()
        flat_bell(self.gear.group('bell'), self.head)
        self.gear.group('level').rod((0, -0.001, 0), (0, 0.001, 0), 0.001, 'iron')         # carries the plumb line, inside the handle

    def pose(self, b, u, t, k):
        bend = mix(k.low, k.high, u)
        self.body(b, k, bend)
        upper = self.upper(b, 'L', k, u)
        shoulder = b.blade('L', upper)
        elbow, tilt = shoulder + upper * b.upper, rx(k.tip)
        hand = tilt @ (self.palm - self.fingers * 0.062 - UP * 0.030)       # the wrist, from the middle of the handle
        fore, _ = forearm(upper, bend, (hand[0] - elbow[0]) / b.fore)
        wrist = elbow + fore * b.fore
        bell = (wrist - hand) * [0, 1, 1]
        back = elbow_hint(shoulder, elbow, wrist)
        for s, sign in SIDES:
            m = np.array([sign, 1, 1])
            b.flat(s, bell + tilt @ self.palm * m, tilt @ self.fingers * m, tilt @ -UP, back * m, 9)
            self.cup(b, s, k.hook, bell, tilt)
        return {'bell': (bell, tilt), 'level': (bell, UPRIGHT)}

    def cup(self, b, s, hook, bell, tilt):
        """The first two fingers pass beside the head and curl up past it; the thumb lies along its rim."""
        hand, (along, palm) = b.r(f'wrist.{s}'), b.hand[s]
        fingers_together(b, s, (-7, 3, 11, 17))
        for f, share in ((2, 1.0), (3, 0.9), (4, 0.3), (5, 0.0)):
            for j in (1, 2, 3):
                name = f'finger{f}-{j}.{s}'
                b.set(name, b.r(name) @ axis_angle(np.cross(along, palm), hook * share * j))
        # Where each bone of the thumb ends: degrees round the head from its side to its front, gap to the rim, height above the underside.
        for j, (turn, gap, up) in enumerate(((2, 0.022, 0.006), (24, 0.015, 0.024), (43, 0.013, 0.031)), 1):
            name = f'finger1-{j}.{s}'
            out = ry(-turn) @ LEFT * (self.head + gap) * [1 if s == 'L' else -1, 1, 1]
            want = hand.T @ unit(bell + tilt @ (out + UP * (0.066 + up)) - b.position(name))
            rest = unit((b[f'finger1-{j + 1}.{s}'] if j < 3 else b.tails[b.id[name]]) - b[name])
            b.set(name, hand @ axis_angle(np.cross(rest, want), np.degrees(np.arccos(rest @ want))))


class PreacherCurl(BarCurl):
    """Seated with the backs of the upper arms on a sloping pad. The bench is measured from the lifter, so armpits, arms and chest meet it."""

    id = 'preacher-curl'
    clock = Rep('lift-first', ready=0.7, first=1.5, hold=0.3, second=2.5)
    slope = 45.0
    defaults = {**BarCurl.defaults, 'lean': 7.0, 'lift': 0.0, 'nod': 0.0}
    grip = ((0.19, 0.02, 0), (0.07, -0.04, 0))
    numbers = [('{slope:max}°', 'pad slope'), ('{elbow:max}°', 'elbow bend at the top'), ('1.5 s', 'lifting'), ('2.5 s', 'lowering')]
    show = {**Curl.show, 'bounce': {'mark': ['lowerarm01.L'], 'at': 4.9}, 'lift': {'mark': ['lowerarm01.L', 'spine01']}, 'short': {'mark': ['lowerarm01.L'], 'at': 4.8}}
    mistakes = {
        'bounce': lambda u, t, ex: {'at': keyed(t, (0, -0.04), (0.22, 0.12), (0.45, 0.07), (1.5, 1), (2.5, 1), (4.5, 0.55), (4.95, -0.04)),
                                    'nod': keyed(t, (0, 7), (0.3, -2), (0.7, 0), (4.7, 0), (4.95, 7))},
        'lift': lambda u, t, ex: {'lift': 26 * smooth((u - 0.4) / 0.5), 'lean': 7 - 13 * smooth((u - 0.4) / 0.5), 'shrug': 8 * smooth((u - 0.4) / 0.5)},
        'short': lambda u, t, ex: {'low': 60},
    }
    guides = [
        {'t': 'path', 'group': 'bar', 'view': 'side'},
        {'t': 'bones', 'ids': ARM, 'both': 1, 'fault': ['bounce', 'lift', 'short']},
        # In front of the elbow: above the forearm while it slopes down, under it once it has passed level.
        tag(near('lowerarm01.*', 0, 0.10, 0), 'Elbow {elbow}°', 1, span=(0, 0.3)), tag(near('lowerarm01.*', 0, -0.11, 0), 'Elbow {elbow}°', 1, span=(0.301, 1)),
        tag(near('lowerarm01.*', 0, -0.02, 0.03), 'Arms pinned', 1, span=(0.7, 1), tone='brass', wrong={'lift': 'Elbows lift off'}),
        tag(near('lowerarm01.*', 0, 0.22, 0), side=1, span=(0, 0.5), wrong={'bounce': 'Bar bounces', 'short': 'Stops short'}),
    ]

    def body(self, b, k, bend):
        b.sit(0.46, lean=k.lean, arch=5, z=0.0, nod=k.nod - 0.75 * k.lean)
        for s, sign in SIDES:
            b.leg_to(s, b.foot(s, 0.20, b.position(f'upperleg01.{s}')[2] + 0.42, toes=10), knee=unit([sign * 0.2, 0.6, 1]))
        b.blades(retract=-10, raise_=2 + k.shrug)

    def upper(self, b, s, k, u):
        return unit(rx(self.slope - k.lift) @ FORWARD + [-0.02, 0, 0])

    def setup(self, b):
        g = self.gear = Gear()
        ez_bar(g.group('bar'), (10,))
        low = self.start(b)['bar'][0]
        turn = rx(self.slope)
        face, down = turn @ UP, turn @ FORWARD
        shoulder, elbow = b.position('upperarm01.L') @ down, b.position('lowerarm01.L') @ down
        surface = b.surface('upperarm01.L', 'lowerarm01.L', 0.8, -face) @ face + 0.008
        at = lambda along, deep=0.0, x=0.0: face * (surface - deep) + down * along + LEFT * x  # noqa: E731
        top, end = shoulder + 0.49 * b.upper, elbow + 0.095
        w = g.world
        w.box((0.62, 0.07, end - top), at((top + end) / 2, 0.035), turn, 'pad', 0.034, ghost=False)
        w.box((0.44, 0.016, end - top - 0.10), at((top + end) / 2 + 0.01, 0.078), turn, 'frame', 0.005)
        post = at((top + end) / 2, 0.085)
        w.beam((0, 0.06, post[2]), post, 0.06, 0.06)
        w.box((0.36, 0.075, 0.31), (0, 0.46 - 0.0375, -0.035), None, 'pad', 0.028)
        w.beam((0, 0.06, -0.035), (0, 0.385, -0.035), 0.06, 0.06)
        front = low[2] + 0.085
        w.beam((0, 0.06, -0.24), (0, 0.06, front), 0.06, 0.06)
        w.beam((-0.26, 0.03, -0.24), (0.26, 0.03, -0.24), 0.06, 0.05)
        w.beam((-0.33, 0.03, front), (0.33, 0.03, front), 0.06, 0.05)
        for side in (1, -1):        # a cradle for the bar, just beyond the bottom of the rep
            x = side * 0.30
            w.beam((x, 0.05, front), (x, low[1] - 0.055, front), 0.04, 0.04)
            hook = [(x, low[1] - 0.025, low[2] + 0.030), (x, low[1] - 0.055, low[2] + 0.040), (x, low[1] - 0.055, front), (x, low[1] + 0.005, front + 0.022)]
            w.tube(hook, 0.008, 'steel', bend=0.012)

    def measure(self, b, u, t):
        out = super().measure(b, u, t)      # `u` is replaced so that the labels keep clear of the forearm in every take
        return {**out, 'slope': self.slope, 'u': np.clip((out['elbow'] - 5) / 125, 0, 1)}


class InclineCurl(DumbbellCurl):
    """Lying back on an incline bench, arms hanging straight down behind the body. `back` is the backrest's angle from the floor."""

    id = 'incline-dumbbell-curl'
    defaults = {**DumbbellCurl.defaults, 'out': 9.0, 'settle': 0.0, 'splay': 17.0, 'turn': 90.0, 'back': 60.0, 'heave': 0.0, 'press': 6.0}
    load = 10
    numbers = [('{back:max}°', 'bench angle'), ('{elbow:max}°', 'elbow bend at the top'), ('1.5 s', 'lifting'), ('2 s', 'lowering')]
    show = {'elbows': {'mark': ['lowerarm01.L'], 'at': 2.3}, 'flat': {'mark': ['upperarm01.L']}, 'arch': {'mark': ['spine03', 'spine01']}}
    mistakes = {
        'elbows': lambda u, t, ex: {'drift': 36 * smooth((u - 0.35) / 0.6), 'high': 134},
        'flat': lambda u, t, ex: {'back': 30.0, 'press': -12.0, 'shrug': 8.0},
        'arch': lambda u, t, ex: {'heave': keyed(t, (0.4, 0), (0.95, 1), (2.2, 0.8), (3.3, 0)), 'at': keyed(t, (0.6, 0), (1.6, 1), (2.5, 1), (4.4, 0))},
    }
    guides = lines('bellL') + [
        # Behind the hanging elbow.
        *(tag([0, 0.66, -0.23], 'Elbow {elbow}°', take=k) for k in ('good', 'elbows', 'arch')), tag([0, 0.66, -0.23], wrong={'elbows': 'Elbows forward'}),
        tag([0, 1.0, 0.10], side=1, wrong={'flat': 'Bench too flat', 'arch': 'Back lifts off'}), tag([0, 1.0, 0.10], 'Bench {back}°', 1, take='flat'),
        # Above the shoulder: the dumbbells pass lower down.
        tag(near('upperarm01.*', 0.12, 0.13, 0), 'Elbows still', 1, 'front', tone='brass', wrong={'flat': 'Bench too flat', 'arch': 'Back lifts off'}),
        {'t': 'arc', 'o': [0.14, 0.44, 0], 'a': [0.14, 0.44, -0.3], 'b': {'group': 'back', 'p': [0.14, 0, -0.3]}, 'metric': 'back', 'label': 'Bench',
         'view': 'side', 'r': 0.2, 'take': 'good'},
    ]
    include = [(0, 0.95, -0.70)]        # his head when the bench is too flat: the picture keeps room for it
    hinge = np.array([0, 0.44, 0])
    strut = 0.56

    def setup(self, b):
        super().setup(b)
        g = self.gear
        w, back = g.world, g.group('back')
        back.box((0.28, 0.065, 0.84), (0, -0.0325, -0.43), None, 'pad', 0.022)        # built lying flat towards -z
        back.beam((0, -0.077, -0.05), (0, -0.077, -0.76), 0.05, 0.024)
        for side in (1, -1):
            g.group('strut').beam((side * 0.035, 0, 0), (side * 0.035, 0, self.strut), 0.022, 0.034)
        tilt = rx(-10)
        w.box((0.30, 0.065, 0.35), self.hinge + tilt @ np.array([0, -0.0325, 0.185]), tilt, 'pad', 0.022)
        w.beam((0, 0.17, -0.90), (0, 0.17, 0.36), 0.055, 0.07)
        w.beam((0, 0.17, 0.05), (0, 0.40, 0.05), 0.05, 0.07)
        for z, half in ((-0.90, 0.27), (0.36, 0.20)):
            w.beam((-half, 0.03, z), (half, 0.03, z), 0.055, 0.055)
            w.beam((0, 0.05, z), (0, 0.17, z), 0.055)
        for z in np.linspace(-0.40, -0.84, 6):
            w.rod((-0.05, 0.214, z), (0.05, 0.214, z), 0.008, 'chrome')

    def body(self, b, k, bend):
        lean = 90 - k.back
        b.sit(self.hinge[1], back=(self.hinge + rx(-lean) @ UP * 0.45, lean), arch=6, nod=2, seat_tilt=10)
        if k.heave:         # the chest pops up and the back arches while the hips stay put
            hips = (b.position('upperleg01.L') + b.position('upperleg01.R')) / 2
            tilt, arch = 10 * k.heave - lean, 6 + 32 * k.heave
            b.trunk(hips, rx(tilt + arch * 0.45), rx(tilt - arch * 0.55), head=rx(2 - lean - 8 * k.heave))
        for s, sign in SIDES:
            b.leg_to(s, b.foot(s, 0.17, 0.46, toes=8), knee=unit([sign * 0.12, 0.6, 1]))
        b.blades(retract=k.press, raise_=k.shrug)

    def pose(self, b, u, t, k):
        places = super().pose(b, u, t, k)
        self.back = k.back
        turn = rx(k.back)
        top = self.hinge + turn @ np.array([0, -0.085, -0.40])
        foot = np.array([0, 0.205, top[2] - np.sqrt(self.strut ** 2 - (top[1] - 0.205) ** 2)])
        return {**places, 'back': (self.hinge, turn), 'strut': (top, turn_to(foot - top))}

    def measure(self, b, u, t):
        return {**super().measure(b, u, t), 'back': self.back}


class ConcentrationCurl(Curl):
    """Seated and folded forward, the back of the right upper arm against the inside of the right thigh. The lean, twist and knee opening were
    solved for this body so that the arm hangs vertical, touches the thigh 6 cm above the elbow and leaves the elbow itself free."""

    id = 'concentration-curl'
    clock = Rep('lift-first', ready=0.7, first=1.5, hold=0.5, second=2.0)
    defaults = {'lean': 43.5, 'low': 5, 'high': 125, 'away': 0.0, 'prop': 0.0}
    include = [(-0.07, 1.17, 0.26)]             # he sits taller in two of the mistakes: the picture keeps room for his head
    inward = unit([0.842, 0, 0.539])            # from the right thigh towards the arm, and the way the forearm swings
    views = {'side': {'azimuth': -62, 'polar': 80}}         # from his right, where the braced arm is not behind a leg
    wrong = {'lean': 'Torso rises', 'prop': 'Elbow propped', 'high': 'Arm lifts off'}
    guides = [
        {'t': 'line', 'a': 'upperarm01.R', 'b': {'bone': 'upperarm01.R', 'p': [0, -0.36, 0], 'world': 1}},
        {'t': 'path', 'group': 'bell'},
        {'t': 'bones', 'ids': [name.replace('*', 'R') for name in ARM], 'fault': ['lean', 'prop', 'high']},
        # Above his back from the side, beside his shoulder from in front: the only places no arm or leg reaches.
        tag(near('spine02', 0, 0.22, 0.01), 'Elbow {elbow}°'), tag(near('spine02', 0, 0.32, 0.10), 'Arm still', tone='brass', wrong=wrong),
        tag(near('upperarm01.R', -0.05, 0.13, 0), 'Elbow {elbow}°', 1, 'front'), tag(near('upperarm01.R', -0.05, 0.04, 0), 'Arm still', 1, 'front', tone='brass', wrong=wrong),
    ]
    numbers = [('{elbow:max}°', 'elbow bend at the top'), ('{sway:max}°', 'upper arm movement'), ('1.5 s', 'lifting'), ('2 s', 'lowering')]
    show = {'lean': {'view': 'quarter', 'mark': ['upperarm01.R'], 'at': 1.9}, 'prop': {'view': 'quarter', 'mark': ['lowerarm01.R']},
            'high': {'view': 'quarter', 'mark': ['lowerarm01.R']}}
    mistakes = {
        'lean': lambda u, t, ex: {'lean': 43.5 - 24 * smooth(u / 0.6), 'away': 20 * smooth(u / 0.6)},
        'prop': lambda u, t, ex: {'prop': 1.0, 'lean': 20.0, 'low': 45},
        'high': lambda u, t, ex: {'away': 31 * smooth((u - 0.55) / 0.45), 'high': 119},
    }

    def setup(self, b):
        self.gear = Gear()
        bench(self.gear, top=0.45, z=-0.26)
        dumbbell(self.gear.group('bell'), 12)

    def pose(self, b, u, t, k):
        b.trunk((0, 0.55, 0), rx(k.lean * 0.62), rx(k.lean) @ ry(14) @ rz(10), head=rx(k.lean * 0.62) @ ry(-8))
        for s, _ in SIDES:
            b.leg_by(s, flex=88 + k.lean * 0.62, out=20, knee=90)
        b.settle()
        b.press_onto(((0, 0.45, 0), UP, b.seat()), sink=0.016)
        for s, _ in SIDES:
            b.leg_to(s, b.foot(s, 0.364, 0.40, toes=30), track=0)
        rest, ledge = b.surface('upperleg01.L', 'lowerleg01.L', 0.80, UP), b.surface('upperleg01.R', 'lowerleg01.R', 0.86, UP)
        b.blades(retract=-12)
        # The free hand rests on the other thigh.
        b.flat('L', rest, unit([0.45, 0.04, 0.9]), UP, unit([0.15, -0.3, -1]), 14)
        fingers_together(b, 'L', (-6, 3, 9, 14))
        hang, away = unit([0.07, -1, 0]), np.radians(k.away)
        upper = hang * np.cos(away) + self.inward * np.sin(away)
        if k.prop:
            upper = unit(ledge + UP * 0.045 - b.blade('R', upper))
        point, _, frame = b.bend('R', upper, self.inward, mix(k.low, k.high, u), turn=90, radius=0.0165)
        fingers_together(b, 'R')
        return {'bell': (point, frame @ ry(30))}

    def measure(self, b, u, t):
        upper = unit(b.position('lowerarm01.R') - b.position('upperarm01.R'))
        self.hung = getattr(self, 'hung', upper)
        return {'elbow': b.elbow_angle('R'), 'lean': b.lean(), 'sway': round(np.degrees(np.arccos(np.clip(upper @ self.hung, -1, 1))), 1)}


class WristCurl(Curl):
    """Seated with the forearms lying on the thighs and the wrists just past the knees. Only the hands turn: minus is bent back, plus is curled up."""

    id = 'wrist-curl'
    clock = Rep('lift-first', ready=0.7, first=1.2, hold=0.5, second=2.0)
    defaults = {'low': -50, 'high': 55, 'raise_': 0.0, 'slip': 0.0, 'at': None}
    limits = {'wrist': 60}                      # the wrist is the joint that works here
    numbers = [('{travel:max}°', 'wrist travel'), ('{elbow:max}°', 'elbow bend'), ('1.2 s', 'lifting'), ('2 s', 'lowering')]
    show = {'lift': {'mark': ['wrist.L']}, 'tiny': {'mark': ['wrist.L']}, 'drop': {'mark': ['wrist.L'], 'at': 2.75}}
    mistakes = {
        'lift': lambda u, t, ex: {'raise_': 21 * smooth((u - 0.35) / 0.5)},
        'tiny': lambda u, t, ex: {'at': 0.475 - 0.145 * np.cos(2 * np.pi * 5 * t / ex.clock.duration)},
        'drop': lambda u, t, ex: {'at': keyed(t, (0, 0), (0.7, 0), (1.9, 1), (2.4, 1), (2.7, -0.14), (2.85, -0.05), (3.0, -0.13), (3.3, -0.10), (4.3, 0)),
                                  'slip': keyed(t, (2.5, 0), (2.75, 0.040), (3.4, 0.040), (4.3, 0))},
    }
    guides = [
        {'t': 'path', 'group': 'bar', 'view': 'side'},
        {'t': 'bones', 'ids': ARM[1:], 'both': 1, 'fault': ['lift', 'tiny', 'drop']},
        tag([0, 0.95, 0.46], 'Bent back {wrist}°', 1, span=(0, 0.475)), tag([0, 0.95, 0.46], 'Curled up {wrist}°', 1, span=(0.476, 1)),
        tag([0, 1.035, 0.46], 'Forearms down', 1, tone='brass', wrong={'lift': 'Forearms lift', 'tiny': 'Barely moves', 'drop': 'Bar drops'}),
    ]

    def seat(self, b, lean, shrug=0.0):
        b.trunk((0, 0.55, 0), rx(lean * 0.7), rx(lean), head=rx(lean * 0.8))
        for s, _ in SIDES:
            b.leg_by(s, flex=88 + lean * 0.7, out=6, knee=90)
        b.settle()
        b.press_onto(((0, 0.45, 0), UP, b.seat()), sink=0.016)
        for s, _ in SIDES:
            b.leg_to(s, b.foot(s, 0.155, 0.41, toes=5), track=0)
        b.blades(retract=-4, raise_=shrug)

    def setup(self, b):
        self.gear = Gear()
        bench(self.gear, top=0.45, z=-0.26)
        fixed_bar(self.gear.group('bar'), (5,))
        lo, hi = 15.0, 60.0
        for _ in range(12):         # lean until the elbows rest on the thighs
            self.lean = (lo + hi) / 2
            self.seat(b, self.lean)
            thigh = lambda t: b.surface('upperleg01.L', 'lowerleg01.L', t, UP)[1]  # noqa: E731
            self.wrist = np.array([0.172, thigh(0.97) + 0.012, b.position('lowerleg01.L')[2] + 0.092])
            self.elbow = np.array([0.158, thigh(0.56) + 0.041, 0])
            self.elbow[2] = self.wrist[2] - np.sqrt(b.fore ** 2 - ((self.wrist - self.elbow)[:2] ** 2).sum())
            short = np.linalg.norm(b.blade('L', self.elbow - b.position('upperarm01.L')) - self.elbow) > b.upper
            lo, hi = (self.lean, hi) if short else (lo, self.lean)

    def pose(self, b, u, t, k):
        self.seat(b, self.lean, k.raise_ * 0.35)
        fore = rx(-k.raise_) @ unit(self.wrist - self.elbow)
        wrist, self.turn = self.elbow + fore * b.fore, mix(k.low, k.high, u if k.at is None else k.at)
        along = rx(-self.turn) @ fore
        palm = unit(np.cross(-LEFT, along))
        bar = wrist + along * (b.HAND + k.slip) + palm * (b.PALM + 0.0145)
        back = elbow_hint(b.blade('L', unit(self.elbow - b.position('upperarm01.L'))), self.elbow, wrist)
        for s, sign in SIDES:
            m = np.array([sign, 1, 1])
            b.hold(s, bar * m, LEFT, along * m, palm * m, back * m, deep=-k.slip)
            fingers_together(b, s)
        return {'bar': (bar * [0, 1, 1], UPRIGHT)}

    def measure(self, b, u, t):
        low, high = self.defaults['low'], self.defaults['high']         # `u` is replaced so that the labels follow the wrist in every take
        return {'elbow': b.elbow_angle('L'), 'lean': b.lean(), 'wrist': abs(self.turn), 'travel': self.turn - low, 'u': np.clip((self.turn - low) / (high - low), 0, 1)}
