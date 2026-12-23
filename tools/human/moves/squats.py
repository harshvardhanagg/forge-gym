"""Squats, built on the balance solver in squat.py: every pose keeps the load over the middle of the feet."""
import numpy as np
from scipy.interpolate import PchipInterpolator

from animate import ramp, speed_curve
from body import FORWARD, LEFT, SIDES, UP, UPRIGHT, mix, smooth
from gear import Gear
from gym import Placed, barbell, dumbbell
from rig import rx, ry, unit
from squat import BAR_RADIUS, MID_FOOT, TOES_OUT, Squat
from studio import Exercise, Rep, Values


class SquatRep(Rep):
    """Brace, lower, depth, drive, finish: the last phase is a moment standing tall. With four names the rep ends at the top."""

    def __init__(self, brace=1.6, down=2.6, pause=0.25, up=1.25, finish=0.9, names=('brace', 'down', 'depth', 'drive', 'finish')):
        edges = np.cumsum([0, brace, down, pause, up, finish])
        self.phases = [(n, round(float(a), 3), round(float(b), 3)) for n, a, b in zip(names, edges, edges[1:])]
        self.duration = self.phases[-1][2]
        self.down, self.up = speed_curve(0.24, 0.32), speed_curve(0.17, 0.26, dip=0.38)
        self.lift_first = False

    def u(self, t):
        b, d, p, r = [e for _, _, e in self.phases[:4]]
        if t <= b:
            return 0.0
        if t < d:
            return float(self.down((t - b) / (d - b)))
        if t <= p:
            return 1.0
        return float(1 - self.up((t - p) / (r - p))) if t < r else 0.0

    def rise(self, t):
        """Progress of the way up, 0 to 1."""
        return float(np.clip((t - self.phases[2][2]) / (self.phases[3][2] - self.phases[2][2]), 0, 1))

    def effort(self, t):
        u, rising = self.u(t), self.phases[2][1] < t < self.phases[3][2]
        hard = float(np.exp(-((u - 0.68) / 0.34) ** 2))
        return 0.26 + (0.74 * max(hard, 0.8 * u) if rising else 0.34 * u)

    def breath(self, t):
        out = self.phases[3][1] + 0.7
        return float(ramp((t - 0.25) / 1.1) * (1 - ramp((t - out) / min(1.0, self.duration - out))))


def surge(ex, t):
    """Swells and fades during the first three quarters of the way up."""
    up = ex.clock.rise(t)
    return np.sin(np.pi * np.clip(up / 0.78, 0, 1)) ** 1.4 if up > 0 else 0.0


class SquatBase(Exercise):
    """Subclasses set where the load sits (`solver`), how they hold it (`arms`) and the gear (`build`)."""

    solver = {}
    knobs = ('knee_in', 'round_back')       # values a mistake hands straight to the solver
    nudges = ('shin',)                      # and values it adds to the solver's own
    defaults = dict(knee_in=0.0, heel=0.0, shin=0.0, extra=0.0, rise=0.0, round_back=0.0)

    def setup(self, b):
        self.gear = Gear()
        self.build(b, self.gear)
        self.top, self.bottom = Squat(b, **self.solver).range()
        self.near = (0.02, 9.0)

    def build(self, b, g):
        barbell(g.group('bar'), (20, 20))

    def arms(self, b, squat, chest, u, t, k):
        """Holds the load. Returns where each piece of moving gear is."""
        return {'bar': (squat.arms(chest), UPRIGHT)}

    def pose(self, b, u, t, k):
        squat = Squat(b, **self.solver)
        squat.p.update({name: k[name] for name in self.knobs})
        for name in self.nudges:
            squat.p[name] += k[name]
        squat.near = self.near if u > 0.02 else (0.02, 9.0)
        chest = squat.solve(self.top + (self.bottom - self.top) * u + k.rise, extra_lean=k.extra, heel=k.heel)
        self.near = squat.near
        b.chest, b.hinges, b.missed, b.bias = chest, {}, {}, {s: [0, 0] for s, _ in SIDES}
        self.squat = squat
        return self.arms(b, squat, chest, u, t, k)

    def measure(self, b, u, t):
        hip, knee = b.position('upperleg01.L'), b.position('lowerleg01.L')
        drop = np.degrees(np.arcsin((knee[1] - hip[1]) / np.linalg.norm(knee - hip)))
        return {'knee': b.knee_angle('L'), 'trunk': b.lean(), 'thigh': drop}


class BackSquat(SquatBase):
    id = 'squat'
    clock = SquatRep()
    fps = 24
    numbers = [('{knee:max}°', 'knee bend'), ('{trunk:far}°', 'torso lean'), ('2.6 s', 'down'), ('1.3 s', 'up')]
    guides = [
        {'t': 'line', 'a': [0, 0.01, MID_FOOT * np.cos(np.radians(TOES_OUT))], 'b': [0, 1.75, MID_FOOT * np.cos(np.radians(TOES_OUT))], 'view': 'side'},
        {'t': 'path', 'group': 'bar', 'view': 'side', 'take': 'hips'}, {'t': 'path', 'group': 'bar', 'view': 'side', 'take': 'heels'}, {'t': 'path', 'group': 'bar', 'view': 'side', 'take': 'back'},
        {'t': 'bones', 'ids': ['root', 'spine04', 'spine03', 'spine02', 'spine01', 'neck01'], 'view': 'side', 'fault': ['back']},
        {'t': 'line', 'a': [0.271, 0.01, 0.204], 'b': [0.271, 0.66, 0.204], 'view': 'front', 'both': 1},
        {'t': 'bones', 'ids': ['foot.*', 'lowerleg01.*', 'upperleg01.*'], 'both': 1, 'fault': ['knees']},
        {'t': 'tag', 'at': 'lowerleg01.*', 'text': 'Knee {knee}°', 'view': 'side', 'side': 1},
        {'t': 'tag', 'at': 'lowerarm01.*', 'text': 'Torso {trunk}°', 'view': 'side', 'side': -1},
        {'t': 'tag', 'at': 'upperleg01.*', 'text': 'Below parallel', 'view': 'side', 'side': -1, 'metric': 'thigh', 'good': [-0.5, 90], 'from': 0.9},
        {'t': 'tag', 'at': 'lowerleg01.*', 'text': 'Knees over toes', 'view': 'front', 'from': 0.45, 'tone': 'brass', 'wrong': {'knees': 'Knees inside toes'}},
    ]
    show = {'knees': {'view': 'front', 'mark': ['lowerleg01.L', 'lowerleg01.R']}, 'heels': {'mark': ['foot.L']}, 'hips': {'mark': ['upperleg01.L']}, 'back': {'mark': ['spine04']}}
    mistakes = {
        'knees': lambda u, t, ex: {'knee_in': 0.085 * ramp((u - 0.35) / 0.4) * (1.0 if t > ex.clock.phases[2][1] else 0.55)},
        'heels': lambda u, t, ex: {'heel': 13.0 * ramp((u - 0.45) / 0.45), 'shin': 5 * ramp((u - 0.4) / 0.5)},
        'hips': lambda u, t, ex: {'extra': 24 * surge(ex, t), 'rise': 0.085 * surge(ex, t)},
        'back': lambda u, t, ex: {'round_back': 34 * ramp((u - 0.30) / 0.5)},
    }


def note(at, good=None, side=-1, view='side', start=0.0, end=9.0, **wrong):
    """Labels at one place: brass words while the form is good, and red words for each mistake named."""
    place = {'t': 'tag', 'at': at, 'view': view, 'side': side}
    tags = [{**place, 'text': good, 'take': 'good', 'tone': 'brass', 'from': start, 'to': end}] if good else []
    return tags + [{**place, 'text': '', 'take': name, 'wrong': {name: words}} for name, words in wrong.items()]


class SquatVariant(SquatBase):
    """The other squats share their phase names, the knee mistake and most guide lines."""

    knobs = ('knee_in', 'round_back', 'tuck', 'hunch')
    nudges = ('shin', 'shin_top', 'line')
    defaults = dict(SquatBase.defaults, tuck=0.0, hunch=0.0, shin_top=0.0, line=0.0)
    names = ('ready', 'lower', 'bottom', 'lift')
    knees = {'knees': lambda u, t, ex: {'knee_in': 0.080 * surge(ex, t)}}
    knees_show = {'knees': {'view': 'front', 'mark': ['lowerleg01.L', 'lowerleg01.R']}}

    def lines(self, back, *extra, knees_at='lowerleg01.*'):
        """Guides: the load's line, the back, the legs, and the toes' line from the front."""
        p = {'line': 0.0, **self.solver}
        turn = np.radians(p['toes'])
        toe = [p['stance'] + 0.2145 * np.sin(turn), 0.01, 0.2145 * np.cos(turn)]
        z = MID_FOOT * np.cos(turn) + p['line']
        return [
            {'t': 'line', 'a': [0, 0.01, z], 'b': [0, 1.75, z], 'view': 'side'},
            {'t': 'bones', 'ids': ['root', 'spine04', 'spine03', 'spine02', 'spine01', 'neck01'], 'view': 'side', 'fault': back},
            {'t': 'line', 'a': toe, 'b': [toe[0], 0.66, toe[2]], 'view': 'front', 'both': 1},
            {'t': 'bones', 'ids': ['foot.*', 'lowerleg01.*', 'upperleg01.*'], 'both': 1, 'fault': ['knees']},
            {'t': 'tag', 'at': 'lowerleg01.*', 'text': 'Knee {knee}°', 'view': 'side', 'side': 1},
            *note(knees_at, 'Knees over toes', 1, 'front', 0.45, knees='Knees cave in'),
            *extra,
        ]

    def pose(self, b, u, t, k):
        places = super().pose(b, u, t, k)
        if k.heel:
            for s, _ in SIDES:
                b.set(f'toe3-1.{s}', self.squat.foot(s)[1])      # the toes stay flat while the heel lifts
        return places


# The clean grip for each height of the elbows (degrees above level, seen from the chest): wrist, hand direction and palm in the rest pose.
# These are the least bent wrists that still hook the fingers under the bar with forearms this long.
RACK = PchipInterpolator([-45, -30, -15, 0, 12, 22], [
    [0.2895, 1.5128, 0.2090, 0.679, 0.055, -0.732, 0.090, 0.983, 0.158],
    [0.2845, 1.5539, 0.2078, 0.703, -0.243, -0.669, 0.173, 0.970, -0.171],
    [0.2823, 1.5893, 0.1943, 0.707, -0.478, -0.521, 0.238, 0.855, -0.461],
    [0.2821, 1.6185, 0.1687, 0.696, -0.654, -0.296, 0.307, 0.644, -0.701],
    [0.2797, 1.6392, 0.1393, 0.704, -0.707, -0.072, 0.344, 0.428, -0.836],
    [0.2820, 1.6489, 0.1140, 0.688, -0.720, 0.098, 0.358, 0.218, -0.908]])
RACK_BAR = np.array([0, 1.543, 0.112])


def rack(b, bar, elbows):
    """Bar on the front of the shoulders, fingers hooked under it. `elbows` is how high they point, in degrees above level with the chest."""
    b.blades(retract=-10, raise_=3 - 0.25 * max(elbows, 0))
    spot, along, palm = RACK(elbows).reshape(3, 3)
    e = np.radians(elbows)
    aim = np.array([-0.174 * np.cos(e), np.sin(e), 0.985 * np.cos(e)])
    for s, sign in SIDES:
        side = b.chest * [sign, 1, 1]
        b.reach(s, bar + side @ (spot - RACK_BAR), b.hand_rotation(s, side @ along, side @ palm), side @ aim)
        b.wrap(s, bar + LEFT * sign * 0.385, LEFT, BAR_RADIUS, thumb='along')


class FrontSquat(SquatVariant):
    id = 'front-squat'
    clock = SquatRep(1.3, 2.5, 0.3, 1.4, names=SquatVariant.names)
    solver = dict(stance=0.19, toes=18, shin=27.0, deep=120.0, tall=4.0, bar=RACK_BAR, line=0.055, shin_top=0.5, early=0.8)
    limits = {'wrist': 90}      # the clean grip bends the wrists back: the hands only hook the bar, the shoulders carry it
    defaults = dict(SquatVariant.defaults, drop=0.0, roll=0.0)
    numbers = [('{knee:max}°', 'knee bend'), ('{trunk:far}°', 'torso lean'), ('2.5 s', 'lowering'), ('1.4 s', 'lifting')]
    show = {'elbows': {'mark': ['lowerarm01.L']}, 'heels': {'mark': ['foot.L']}, **SquatVariant.knees_show}
    mistakes = {
        'elbows': lambda u, t, ex: {'drop': surge(ex, t), 'extra': 15 * surge(ex, t), 'hunch': 20 * surge(ex, t), 'roll': 0.05 * surge(ex, t)},
        'heels': lambda u, t, ex: {'heel': 11.0 * ramp((u - 0.6) / 0.35), 'shin': 6 * ramp((u - 0.55) / 0.4), 'line': 0.04 * ramp((u - 0.6) / 0.35)},
        **SquatVariant.knees,
    }

    def build(self, b, g):
        barbell(g.group('bar'), (20, 10))

    def setup(self, b):
        super().setup(b)
        self.guides = self.lines(
            ['elbows'], {'t': 'path', 'group': 'bar', 'view': 'side', 'take': 'elbows'}, {'t': 'path', 'group': 'bar', 'view': 'side', 'take': 'heels'},
            {'t': 'bones', 'ids': ['upperarm01.*', 'lowerarm01.*'], 'view': 'side', 'fault': ['elbows']},
            *note('lowerarm01.*', 'Elbows high', 1, elbows='Elbows drop'), *note('foot.*', heels='Heels lift'))

    def arms(self, b, squat, chest, u, t, k):
        bar = squat.bar(chest) + chest @ np.array([0, -0.3, 1]) * k.roll
        rack(b, bar, mix(-6, 18, u) - 22 * k.drop)
        return {'bar': (bar, UPRIGHT)}


class GobletSquat(SquatVariant):
    id = 'goblet-squat'
    clock = SquatRep(1.2, 2.5, 0.4, 1.4, names=SquatVariant.names)
    # The point kept over the feet lies between the dumbbell and his own upper body.
    solver = dict(stance=0.205, toes=23, shin=35.0, deep=125.0, tall=4.0, bar=np.array([0, 1.40, 0.06]), line=0.01, shin_top=-1.0, early=0.75)
    bell = np.array([0, 1.345, 0.200])
    limits = {'wrist': 65}      # the palms cup the dumbbell's head from below
    defaults = dict(SquatVariant.defaults, drift=0.0)
    numbers = [('{knee:max}°', 'knee bend'), ('{trunk:far}°', 'torso lean'), ('2.5 s', 'lowering')]
    show = {'drift': {'mark': ['wrist.L']}, 'back': {'mark': ['spine05']}, **SquatVariant.knees_show}
    mistakes = {
        'drift': lambda u, t, ex: {'drift': ramp(u / 0.6), 'extra': 15 * ramp(u / 0.7), 'hunch': 20 * ramp(u / 0.7)},
        'knees': lambda u, t, ex: {'knee_in': 0.075 * ramp((u - 0.45) / 0.4)},
        'back': lambda u, t, ex: {'tuck': 32 * ramp((u - 0.70) / 0.30), 'rise': -0.04 * ramp((u - 0.70) / 0.30)},
    }

    def build(self, b, g):
        dumbbell(g.group('bell'), 22)

    def setup(self, b):
        super().setup(b)
        self.guides = self.lines(
            ['drift', 'back'], *note({'group': 'bell', 'p': [0, 0.02, 0.07]}, 'Held close', 1, drift='Drifts away'), *note('spine05', back='Back rounds'), knees_at='foot.*')

    def arms(self, b, squat, chest, u, t, k):
        at = b.position('spine01') + chest @ (self.bell + np.array([0, -0.05, 0.14]) * k.drift - b['spine01'])
        along, palm = unit([0.42, 0.66, 0.62]), unit([-0.62, 0.74, -0.25])
        for s, sign in SIDES:
            side = chest * [sign, 1, 1]
            b.reach(s, at + side @ np.array([0.059, 0.012, -0.036]), b.hand_rotation(s, side @ along, side @ palm), side @ unit([0.2, -1, -0.2]))
            b.fingers(s, {2: (57, 0, 0), 3: (42, 0, 0), 4: (32, 0, 1), 5: (26, 1, 1)}, spread=4, thumb=((20, 20), (10, 0), (10, 0)))
        return {'bell': (at, chest @ ry(30))}      # a flat side of the hexagon rests on the chest


def smith_machine(g, z, stop):
    """Two guide rods in a standing frame. The bar group carries its own sliding blocks and hooks; `stop` is the height of the safety stops."""
    w, bar = g.world, g.group('bar')
    back = z - 0.12
    for side in (1, -1):
        x = side * 0.60
        w.rod((x, 0.10, z), (x, 2.12, z), 0.0155, 'chrome')
        w.beam((x, 0.03, back), (x, 2.17, back), 0.07, 0.07)
        w.beam((x, 2.11, back), (x, 2.11, z + 0.03), 0.055, 0.05)
        w.beam((x, 0.10, back), (x, 0.10, z + 0.03), 0.055, 0.05)
        w.beam((x, 0.03, z - 0.70), (x, 0.03, z + 0.62), 0.07, 0.055)
        w.beam((x, 0.05, z - 0.66), (x, 0.95, back - 0.02), 0.05, 0.05)
        w.box((0.076, 0.02, 0.076), (x, 2.18, back), None, 'brass', 0.006)
        for y in np.arange(0.62, 1.75, 0.14):       # pegs for the hooks
            w.rod((x - side * 0.03, y, back + 0.02), (x - side * 0.062, y, back + 0.02), 0.009, 'steel')
        w.box((0.06, 0.055, 0.07), (x, stop, z), None, 'iron', 0.01)
        w.rod((x, stop, z + 0.03), (x, stop, z + 0.06), 0.011, 'brass')
        bar.box((0.066, 0.17, 0.078), (x, 0, 0), None, 'iron', 0.012)
        for y in (-0.088, 0.088):
            bar.rod((x, y - 0.006, 0), (x, y + 0.006, 0), 0.026, 'steel')
        bar.beam((x - side * 0.045, 0, 0), (x - side * 0.045, -0.02, -0.088), 0.014, 0.03, 'steel')
        bar.beam((x - side * 0.045, -0.005, -0.088), (x - side * 0.045, 0.035, -0.088), 0.014, 0.02, 'steel')
    w.beam((-0.60, 2.13, back), (0.60, 2.13, back), 0.06, 0.07)
    w.beam((-0.60, 0.06, z - 0.66), (0.60, 0.06, z - 0.66), 0.06, 0.06)
    barbell(bar, (20,))


class SmithMachineSquat(SquatVariant):
    """The bar keeps to its rails, so the feet and the lean have to fit around that line."""

    id = 'smith-machine-squat'
    clock = SquatRep(1.2, 2.0, 0.2, 1.2, names=SquatVariant.names)
    ahead = 0.10            # middle of the foot in front of the bar
    solver = dict(stance=0.185, toes=13, shin=26.0, deep=116.0, tall=4.0, line=-ahead, shin_top=1.5, early=1.0)      # 116 brings the thighs level
    rail = MID_FOOT * np.cos(np.radians(13)) - ahead
    numbers = [('{knee:max}°', 'knee bend'), ('10 cm', 'feet in front of the bar'), ('2 s', 'lowering'), ('1.2 s', 'lifting')]
    defaults = dict(SquatVariant.defaults, step=0.0)
    show = {'under': {'mark': ['foot.L']}, 'far': {'mark': ['spine05']}, **SquatVariant.knees_show}
    mistakes = {
        'under': lambda u, t, ex: {'step': -0.15, 'line': 0.15, 'shin': 23, 'shin_top': 8.0, 'heel': 11.0 * ramp((u - 0.62) / 0.33)},
        'far': lambda u, t, ex: {'step': 0.275, 'line': -0.275, 'shin': -36, 'shin_top': -17.0, 'tuck': 25 * ramp((u - 0.55) / 0.45)},
        **SquatVariant.knees,
    }

    def build(self, b, g):
        smith_machine(g, self.rail, 0.82)

    def setup(self, b):
        super().setup(b)
        self.guides = self.lines(
            ['far'], {'t': 'path', 'group': 'bar', 'view': 'side'}, *note([0, 0.03, 0.10], 'Feet a bit forward', 1, under='Feet under the bar'), *note('foot.*', far='Feet too far out'))

    def arms(self, b, squat, chest, u, t, k):
        b.shift([0, 0, k.step])
        return super().arms(b, squat, chest, u, t, k)


HANDLE, GRIP = np.array([0.275, 0.52, 0.38]), np.array([0, -0.643, 0.766])       # on the sled, measured from the hips on its pad


class HackSquat(Exercise):
    """A squat against a sliding back pad, built upright and then tipped back with the whole machine."""

    id = 'hack-squat'
    clock = SquatRep(1.1, 2.5, 0.3, 1.5, names=SquatVariant.names)
    views = {'front': {'azimuth': 0, 'polar': 52}, 'quarter': {'azimuth': 48, 'polar': 72}, 'back': {'azimuth': 180, 'polar': 58}}
    tilt = 45.0
    out = 0.28              # the ankles stand this far in front of the hips, square to the pad
    origin = np.array([0, 0.20, 0.62])
    include = [(0.3, 0.35, 1.00)]       # the picture also takes in the foot platform
    defaults = dict(tuck=0.0, heel=0.0, cave=0.0)
    numbers = [('45°', 'sled angle'), ('{knee:max}°', 'knee bend'), ('{hip:max}°', 'hip bend'), ('2.5 s', 'lowering')]
    show = {'hips': {'mark': ['root']}, 'heels': {'mark': ['foot.L']}, **SquatVariant.knees_show}
    mistakes = {
        'hips': lambda u, t, ex: {'tuck': 24 * ramp((u - 0.70) / 0.30)},
        'heels': lambda u, t, ex: {'heel': 14.0 * ramp((u - 0.5) / 0.4)},
        'knees': lambda u, t, ex: {'cave': 0.080 * surge(ex, t)},
    }
    guides = [
        {'t': 'bones', 'ids': ['upperleg01.*', 'lowerleg01.*', 'foot.*'], 'both': 1, 'fault': ['knees', 'heels']},
        {'t': 'bones', 'ids': ['root', 'spine04', 'spine03', 'spine02', 'spine01'], 'view': 'side', 'fault': ['hips']},
        {'t': 'tag', 'at': 'lowerleg01.*', 'text': 'Knee {knee}°', 'view': 'side', 'side': 1},
        *note('root', 'Hips stay on the pad', start=0.5, hips='Hips peel off'),
        *note('foot.*', heels='Heels lift'),
        *note('lowerleg01.*', 'Knees over toes', 1, 'front', 0.45, knees='Knees cave in'),
    ]

    def setup(self, b):
        self.turn = rx(-self.tilt)
        self.back(b, np.array([0, 1, 0]))
        self.pad = -self.out - b.touch(b.back(), -FORWARD) + 0.010       # the pad's face, in front of which the hips sit
        self.high, self.low = [self.height(b, knee) for knee in (5, 110)]
        self.gear = Gear()
        hack_machine(self.gear, Placed(self.gear.world, self.origin, self.turn), self.pad)

    def height(self, b, knee):
        reach = b.thigh ** 2 + b.shank ** 2 + 2 * b.thigh * b.shank * np.cos(np.radians(knee))
        return b.ANKLE + np.sqrt(reach - self.out ** 2 - (0.20 - b['upperleg01.L'][0]) ** 2)

    def back(self, b, hips, tuck=0.0):
        """Chest flat on the pad. `tuck` rolls the hips forwards off it while the chest stays where it was."""
        b.trunk(hips, rx(5), UPRIGHT)
        chest = b.position('spine01')
        if tuck:
            b.trunk(hips, rx(5 - tuck), UPRIGHT)
            b.shift(chest - b.position('spine01'))

    def pose(self, b, u, t, k):
        hips = np.array([0, mix(self.high, self.low, u), -self.out])
        self.back(b, hips, k.tuck)
        b.blades(retract=6, raise_=2)
        for s, sign in SIDES:
            b.leg_to(s, b.foot(s, 0.20, 0, toes=12, heel=k.heel), track=k.cave)
            b.hold(s, HANDLE * [sign, 1, 1] + [0, hips[1], self.pad], GRIP, None, -LEFT * sign, unit([sign * 0.35, -1, 0.1]), radius=0.0155)
        # Tip him back together with the machine.
        b.settle()
        b.rot, b.chest = self.turn @ b.rot, self.turn @ b.chest
        b.root_position = self.origin + self.turn @ b.root_position
        b.hinges = {s: self.turn @ h for s, h in b.hinges.items()}
        return {'sled': (self.origin + self.turn @ np.array([0, hips[1], self.pad]), self.turn)}

    def measure(self, b, u, t):
        return {'knee': b.knee_angle('L'), 'hip': b.hip_angle('L')}


def hack_machine(g, m, pad):
    """The fixed frame goes into `m`, which is already tipped back; the sled's parts are measured from the hips on its pad."""
    w, sled = g.world, g.group('sled')
    rail = pad - 0.19
    m.box((0.74, 0.035, 0.56), (0, -0.0175, 0.10), None, m='iron', r=0.008)
    for z in np.arange(-0.10, 0.34, 0.085):
        m.box((0.66, 0.004, 0.022), (0, 0.0015, z), None, m='rubber', r=0.0015)
    for side in (1, -1):
        x = side * 0.30
        m.rod((x, 0.44, rail), (x, 2.14, rail), 0.019, 'chrome')
        low, high = m.go((x, 0.46, rail)), m.go((x, 2.12, rail))
        w.beam((x, 0.03, low[2]), low, 0.06, 0.06)
        w.beam((x, 0.03, high[2]), high + UP * 0.02, 0.07, 0.07)
        toe = m.go((x, -0.05, 0.34))
        w.beam((x, 0.03, toe[2]), toe, 0.06, 0.06)
        w.beam((x, 0.03, toe[2] + 0.06), (x, 0.03, high[2] - 0.12), 0.07, 0.055)
        m.beam((x, -0.055, -0.14), (x, -0.055, 0.36), 0.05, 0.04)
        w.box((0.076, 0.02, 0.076), (x, high[1] + 0.03, high[2]), None, 'brass', 0.006)
        for y in (0.04, 0.50):
            sled.rod((x, y - 0.06, rail - pad), (x, y + 0.06, rail - pad), 0.034, 'iron')
        # Plates on the carriage
        sled.rod((side * 0.32, 0.12, rail - pad), (side * 0.62, 0.12, rail - pad), 0.025, 'chrome')
        for i, px in enumerate((0.435, 0.487)):
            sled.plate((side * px, 0.12, rail - pad), (side, 0, 0), r=0.225, t=0.05, face=1 if i else None, text='20 KG' if i else None)
        # Shoulder pads and handles
        sled.box((0.13, 0.085, 0.25), (side * 0.135, 0.574, 0.115), None, 'pad', 0.026)
        sled.beam((side * 0.135, 0.626, -0.12), (side * 0.135, 0.626, 0.23), 0.045, 0.025)
        sled.tube([(side * 0.135, 0.626, 0.20), (side * 0.275, 0.615, 0.267), HANDLE * [side, 1, 1] + GRIP * 0.075], 0.0155, 'steel', bend=0.05, ghost=False)
    for z in (m.go((0, -0.05, 0.34))[2], m.go((0, 2.12, rail))[2]):
        w.beam((-0.30, 0.03, z), (0.30, 0.03, z), 0.06, 0.055)
    w.beam(m.go((-0.30, 2.12, rail)) + UP * 0.02, m.go((0.30, 2.12, rail)) + UP * 0.02, 0.06, 0.06)
    sled.box((0.40, 0.70, 0.08), (0, 0.21, -0.04), None, 'pad', 0.026)
    sled.box((0.24, 0.20, 0.09), (0, 0.745, -0.006), None, 'pad', 0.026)
    sled.beam((0, -0.14, -0.105), (0, 0.84, -0.105), 0.10, 0.05)
    for y in (0.04, 0.50):
        sled.beam((-0.30, y, -0.13), (0.30, y, -0.13), 0.05, 0.04)
        for side in (1, -1):
            sled.beam((side * 0.30, y, -0.12), (side * 0.30, y, rail - pad), 0.04, 0.05)


class ThrusterRep(SquatRep):
    """The legs drive for the first part of the lift, the arms carry on without a pause, and the bar comes back to the shoulders."""

    drive, push, back = map(staticmethod, (speed_curve(0.45, 0.12), speed_curve(0.16, 0.45), speed_curve(0.35, 0.40)))

    def since(self, t):
        return t - self.phases[3][1]

    def u(self, t):
        return super().u(t) if self.since(t) <= 0 else float(1 - self.drive(self.since(t) / 0.75))

    def press(self, t):
        """How far the arms have pressed: 0 on the shoulders, 1 overhead."""
        s = self.since(t)
        return float(self.push((s - 0.665) / 0.66) if s < 1.5 else 1 - self.back((s - 1.5) / 0.75))

    def clearing(self, t):
        """1 while the head has to be out of the bar's way: from just before it leaves the shoulders until it has settled there again."""
        s = self.since(t)
        return smooth((s - 0.40) / 0.28) if s < 1.5 else 1 - smooth((s - 2.20) / 0.20)

    def effort(self, t):
        v = self.press(t)
        return max(super().effort(t), (0.62 if self.since(t) < 1.3 else 0.34) + 0.30 * np.sin(np.pi * v) if v > 0 else 0)


class Thruster(SquatVariant):
    """A front squat that flows into an overhead press."""

    id = 'thruster'
    clock = ThrusterRep(0.9, 1.7, 0.2, 2.4, names=SquatVariant.names)
    fps = 30
    grip, deep = 0.315, 0.016
    solver = dict(stance=0.19, toes=18, shin=32.0, deep=127.0, tall=3.0, bar=np.array([0, 1.540, 0.120]), line=0.050, shin_top=0.5, early=0.8)
    defaults = dict(SquatVariant.defaults, u=None, press=None, stray=0.0, drop=0.0, roll=0.0)
    numbers = [('{knee:max}°', 'knee bend'), ('{trunk:far}°', 'torso lean'), ('1.7 s', 'lowering'), ('1.3 s', 'drive and press')]
    show = {'early': {'mark': ['wrist.L']}, 'elbows': {'mark': ['lowerarm01.L']}, 'rush': {'mark': ['lowerleg01.L'], 'at': 1.1}}
    mistakes = {
        'early': lambda u, t, ex: {'press': float(EARLY(max(ex.clock.since(t), 0))),
                                   'stray': 0.09 * smooth((ex.clock.since(t) - 0.32) / 0.35) * (1 - smooth((ex.clock.since(t) - 0.9) / 0.42))},
        'elbows': lambda u, t, ex: {'drop': ramp((u - 0.4) / 0.35), 'extra': 15 * ramp((u - 0.4) / 0.4), 'hunch': 20 * ramp((u - 0.4) / 0.4),
                                    'roll': 0.06 * ramp((u - 0.4) / 0.4), 'heel': 7.0 * ramp((u - 0.6) / 0.3)},
        'rush': lambda u, t, ex: {'press': float(RUSH_BAR(t)), 'u': float(RUSH_LEGS(t)) if t < 2.8 else u,
                                  'extra': 14 * np.exp(-((t - 1.46) / 0.24) ** 2), 'drop': 0.8 * np.exp(-((t - 1.50) / 0.26) ** 2)},
    }

    def build(self, b, g):
        barbell(g.group('bar'), (10,))

    def setup(self, b):
        super().setup(b)
        self.guides = self.lines(
            ['elbows'], {'t': 'path', 'group': 'bar', 'view': 'side'},
            {'t': 'bones', 'ids': ['upperarm01.*', 'lowerarm01.*', 'wrist.*'], 'view': 'side', 'fault': ['elbows', 'early']},
            *note('lowerarm01.*', 'Elbows forward', 1, start=0.2, early='Arms too soon', elbows='Elbows drop'), *note('wrist.*', None, 1, rush='Bar not back yet'))

    def pose(self, b, u, t, k):
        self.press = self.clock.press(t) if k.press is None else k.press
        v = self.press
        # He leans back a touch while the bar passes his face.
        return super().pose(b, u if k.u is None else k.u, t, Values(k, extra=k.extra - 4 * np.sin(np.pi * np.clip(v / 0.7, 0, 1)) ** 1.5))

    def arms(self, b, squat, chest, u, t, k):
        v = self.press
        b.blades(retract=mix(-6, 0, v), raise_=mix(3, 11, smooth((v - 0.5) / 0.5)))
        low = squat.bar(chest) + chest @ np.array([0, -0.3, 1]) * k.roll
        tilt = np.radians(mix(mix(50, 74, k.drop), 13, smooth(v / 0.45)))
        along, palm = np.array([0, np.cos(tilt), -np.sin(tilt)]), np.array([0, np.sin(tilt), np.cos(tilt)])
        offset = along * (b.HAND - self.deep) + palm * (b.PALM + BAR_RADIUS)
        bar = low
        if v:
            # Straight up from the squat's own line, a little forwards to clear the chin and nose, then back over the middle of the feet.
            front = MID_FOOT * np.cos(np.radians(self.solver['toes'])) + self.solver['line']
            z = mix(front, MID_FOOT, smooth((v - 0.25) / 0.65)) + 0.024 * smooth(v / 0.18) * (1 - smooth((v - 0.25) / 0.50)) + k.stray
            bar = np.array([0, mix(low[1], self.lockout(b, z - offset[2]) + offset[1], v), z])
        self.tuck(b, 19 * max(smooth(v / 0.10) * (1 - smooth((v - 0.42) / 0.30)), self.clock.clearing(t) if v < 0.4 else 0))
        for s, sign in SIDES:
            pole = mix(np.array([0.1, mix(-0.8, -2.2, k.drop), 1.0]), np.array([1.0, -0.35, 0.10]), smooth(v / 0.8)) * [sign, 1, 1]
            b.hold(s, bar + LEFT * sign * self.grip, LEFT, chest @ along, chest @ palm, chest @ unit(pole), deep=self.deep)
        return {'bar': (bar, UPRIGHT)}

    def lockout(self, b, z):
        """Height of the wrists above the shoulders on straight arms, at depth z."""
        way = UP
        for _ in range(4):
            shoulder = b.blade('L', way)
            x, ahead = self.grip - shoulder[0], z - shoulder[2]
            way = np.array([x, np.sqrt(np.linalg.norm(b.stretched('L', way, 4) - shoulder) ** 2 - x ** 2 - ahead ** 2), ahead])
        return shoulder[1] + way[1]

    @staticmethod
    def tuck(b, back):
        """Draws the head straight back and the chin in."""
        for bone, share in (('neck01', -0.85), ('neck02', -1.0), ('neck03', -0.9), ('head', 0.45), ('jaw', 0.45)):
            b.set(bone, b.r(bone) @ rx(back * share))

    def measure(self, b, u, t):
        return {**super().measure(b, u, t), 'elbow': b.elbow_angle('L'), 'press': self.press}


# How far the arms have pressed, by second: too soon in the drive, and too late coming back down
EARLY = PchipInterpolator([0, 0.32, 0.62, 0.86, 1.32, 1.5, 2.32, 2.4], [0, 0, 0.30, 0.43, 1, 1, 0, 0])
RUSH_BAR = PchipInterpolator([0, 0.62, 1.00, 1.36, 2.80, 3.48, 4.12, 5.2], [1, 1, 0.55, 0, 0, 0, 1, 1])
RUSH_LEGS = PchipInterpolator([0, 0.45, 0.80, 1.00, 1.36, 1.90, 2.50, 2.80], [0, 0, 0.03, 0.06, 0.16, 0.86, 1, 1])
