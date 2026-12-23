"""Hip hinges and floor pulls: straight back, arms hanging, bar close, weight over the middle of the feet."""
import numpy as np
from scipy.interpolate import PchipInterpolator

from body import FORWARD, LEFT, SIDES, UP, UPRIGHT, smooth
from gear import Gear
from gym import Placed, barbell
from moves.base import Hinge
from rig import rx, ry, unit
from studio import Exercise, Rep, Values


def part(amount, **changes):
    """A mistake's changes, scaled by how far it has set in."""
    return {key: value * amount for key, value in changes.items()}


def fault(take, at, text, side=-1, start=0, end=2):
    """A red label that shows only during this mistake, at the spot it is about, between these points of the rep."""
    return {'t': 'tag', 'take': take, 'at': at, 'text': '', 'view': 'side', 'side': side, 'from': start, 'to': end, 'wrong': {take: text}}


class BarHinge(Hinge):
    """Follows a table of key positions, worked out so the bar brushes the legs and the load stays over the feet."""

    keys = []            # (progress, trunk lean, knee bend, hips front to back, bar front to back)
    plates = (20, 20)
    hollow = 12          # the lower back keeps its arch once he leans, so the back stays flat
    include = [[0.0, 1.0, -0.60]]        # room for the labels behind him
    floor_pull = [*include, [0.77, 0.0, 0.085], [-0.77, 0.0, 0.085]]      # and for the foot of the plates when they start on the floor
    # Changes a mistake can make. With `level` the bar keeps its height and the trunk tips to suit; without it the bar goes where the arms take it.
    defaults = dict(round_back=0.0, knees=0.0, shift=0.0, drift=0.0, tilt=0.0, heel=0.0, knee_in=0.0, nod=0.0, level=True)

    def setup(self, b):
        self.gear = Gear()
        barbell(self.gear.group('bar'), self.plates)
        table = np.array(self.keys)
        self.path = PchipInterpolator(table[:, 0], table[:, 1:])

    def body(self, b, lean, knee, z, k):
        feet = {s: b.foot(s, self.stance, 0, toes=self.toes, heel=k.heel) for s, _ in SIDES}
        brace = self.hollow * min(abs(lean) / 30, 1)
        pelvis, chest = lean + 0.6 * brace - 0.75 * k.round_back, lean - 0.4 * brace + 0.55 * k.round_back
        b.stand(feet, rx(pelvis), rx(chest), head=rx(0.8 * lean - 2 + k.nod), knee=knee, z=z, track=k.knee_in)
        b.blades(retract=1, raise_=-5)

    def hang(self, b, bar_z):
        """Straight arms meet the bar's vertical line with the hands in line with the forearms. Returns the bar and (along, palm)."""
        reach = np.sqrt(b.upper ** 2 + b.fore ** 2 + 2 * b.upper * b.fore * np.cos(np.radians(2)))
        under = b.PALM + 0.0145
        upper = unit([0.1, -1, 0])
        for _ in range(3):
            shoulder = b.blade('L', upper)
            span = np.sqrt(reach ** 2 - (self.grip - shoulder[0]) ** 2) + b.HAND
            back = np.arcsin(np.clip((shoulder[2] - bar_z) / np.hypot(span, under), -1, 1)) - np.arctan2(under, span)
            along, palm = np.array([0, -np.cos(back), -np.sin(back)]), np.array([0, np.sin(back), -np.cos(back)])
            bar = shoulder * [0, 1, 1] + along * span + palm * under
            upper = unit(bar + LEFT * self.grip - along * b.HAND - palm * under - shoulder)
        return bar, (along, palm)

    def pose(self, b, u, t, k):
        lean, knee, hips, bar_z = self.path(u)
        self.body(b, lean, knee, hips, Values(self.defaults))
        bar, hands = self.hang(b, bar_z)
        if k != self.defaults:
            height, knee, hips, bar_z = bar[1], knee + k.knees, hips + k.shift, bar_z + k.drift
            lo, hi = (lean - 40, lean + 35) if k.level else (lean + k.tilt, lean + k.tilt)
            for _ in range(14 if k.level else 1):
                mid = (lo + hi) / 2
                self.body(b, mid, knee, hips, k)
                bar, hands = self.hang(b, bar_z)
                lo, hi = (mid, hi) if bar[1] > height else (lo, mid)
        for s, sign in SIDES:
            b.hold(s, bar + LEFT * sign * self.grip, LEFT, *hands, unit([sign * 0.6, 0.1, -1]))
        return {'bar': (bar, UPRIGHT)}


class Deadlift(BarHinge):
    id = 'deadlift'
    clock = Rep('lift-first', ready=1.0, first=1.5, hold=0.5, second=2.0, dip=0.3)
    stance, toes, grip = 0.15, 10, 0.30
    include = BarHinge.floor_pull
    # From the floor to the knees the back hardly changes its angle: hips and chest rise together.
    keys = [(0, 72, 75, -0.288, 0.080), (0.1, 70.5, 65, -0.281, 0.081), (0.21, 66.9, 54.8, -0.261, 0.083), (0.33, 61.9, 44.4, -0.237, 0.085),
            (0.46, 53.9, 34.8, -0.217, 0.085), (0.59, 40.7, 29.5, -0.177, 0.085), (0.73, 24, 23.6, -0.133, 0.094), (0.87, 10.4, 14, -0.09, 0.1035),
            (1, 0, 2.5, -0.049, 0.106)]
    numbers = [('30 cm', 'between your feet'), ('{knee:start}°', 'knee bend at the start'), ('{lean:start}°', 'torso lean at the start'), ('2 s', 'lowering')]
    show = {'round-back': {'mark': ['spine04']}, 'hips-first': {'mark': ['upperleg01.L']}, 'bar-drift': {'mark': ['wrist.L']}}
    mistakes = {
        'round-back': lambda u, t, ex: part(smooth((t - 0.35) / 0.65) * smooth((ex.clock.duration - t) / 0.5) * (1 - smooth((u - 0.5) / 0.4)), round_back=50),
        'hips-first': lambda u, t, ex: part(smooth((t - 0.6) / 0.7) * (1 - smooth((u - 0.25) / 0.65)) * (t < 2.75), knees=-44, shift=-0.02),
        'bar-drift': lambda u, t, ex: part(smooth(u / 0.1) * (1 - smooth((u - 0.6) / 0.35)), drift=0.10, heel=4, shift=0.02),
    }
    guides = [
        {'t': 'path', 'group': 'bar', 'view': 'side'},
        {'t': 'bones', 'ids': ['root', 'spine04', 'spine03', 'spine02', 'spine01', 'neck01'], 'view': 'side', 'fault': ['round-back', 'hips-first']},
        {'t': 'bones', 'ids': ['foot.*', 'lowerleg01.*', 'upperleg01.*'], 'both': 1, 'fault': ['hips-first']},
        {'t': 'tag', 'at': 'spine03', 'text': 'Back {lean}°', 'view': 'side', 'side': -1, 'wrong': {'round-back': 'Back rounds'}},
        {'t': 'tag', 'take': 'good', 'at': 'lowerleg01.*', 'text': 'Knee {knee}°', 'view': 'side', 'side': 1},
        fault('hips-first', 'root', 'Hips too high'), fault('bar-drift', {'group': 'bar'}, 'Bar drifts out', 1),
    ]


class SumoDeadlift(BarHinge):
    id = 'sumo-deadlift'
    clock = Rep('lift-first', ready=1.0, first=1.5, hold=0.5, second=2.0, dip=0.35)
    stance, toes, grip = 0.35, 42, 0.215
    include = BarHinge.floor_pull
    keys = [(0, 58.1, 88.5, -0.246, 0.06), (0.12, 58.4, 77.4, -0.237, 0.06), (0.26, 56.2, 65.5, -0.228, 0.06), (0.42, 49.1, 52.9, -0.207, 0.062),
            (0.58, 36.8, 41.4, -0.173, 0.07), (0.74, 21.2, 30.3, -0.133, 0.081), (0.88, 9.5, 17.2, -0.104, 0.096), (1, 0, 2.5, -0.053, 0.108)]
    numbers = [('70 cm', 'between your feet'), ('42°', 'toes turned out'), ('{lean:start}°', 'torso lean at the start'), ('2 s', 'lowering')]
    show = {'knees-in': {'view': 'front', 'mark': ['lowerleg01.L', 'lowerleg01.R']}, 'hips-high': {'mark': ['upperleg01.L']}, 'lean-back': {'mark': ['spine04']}}
    mistakes = {
        'knees-in': lambda u, t, ex: part(smooth((t - 0.8) / 0.6) * (1 - smooth((u - 0.4) / 0.55)) * (t < 2.75), knee_in=0.14),
        'hips-high': lambda u, t, ex: part(smooth((t - 0.2) / 0.7) * smooth((ex.clock.duration - t) / 0.5) * (1 - smooth((u - 0.1) / 0.6)), knees=-40),
        'lean-back': lambda u, t, ex: dict(part(smooth((u - 0.8) / 0.2), tilt=-16, round_back=-14, knees=9, shift=0.09, drift=0.06), level=False),
    }
    guides = [
        {'t': 'path', 'group': 'bar', 'view': 'side'},
        {'t': 'bones', 'ids': ['root', 'spine04', 'spine03', 'spine02', 'spine01', 'neck01'], 'view': 'side', 'fault': ['hips-high', 'lean-back']},
        {'t': 'bones', 'ids': ['foot.*', 'lowerleg01.*', 'upperleg01.*'], 'both': 1, 'fault': ['knees-in', 'hips-high']},
        {'t': 'tag', 'at': 'spine03', 'text': 'Back {lean}°', 'view': 'side', 'side': -1, 'wrong': {'lean-back': 'Leaning back'}},
        {'t': 'tag', 'take': 'good', 'at': 'lowerleg01.*', 'text': 'Knee {knee}°', 'view': 'side', 'side': 1},
        {'t': 'tag', 'at': 'lowerleg01.*', 'text': 'Knees out', 'view': 'front', 'to': 0.7, 'tone': 'brass', 'wrong': {'knees-in': 'Knees cave in'}},
        fault('hips-high', 'root', 'Hips too high'),
    ]


class RomanianDeadlift(BarHinge):
    id = 'romanian-deadlift'
    clock = Rep('lower-first', ready=0.8, first=2.0, hold=0.5, second=2.0)
    stance, toes, grip = 0.14, 8, 0.262
    first_view = 'side'
    keys = [(0, 0, 15, -0.0525, 0.1223), (0.15, 11.2, 15.9, -0.077, 0.1055), (0.3, 22.5, 16.8, -0.099, 0.0925), (0.5, 37.5, 18, -0.1231, 0.0755),
            (0.7, 52.5, 19.2, -0.143, 0.066), (0.85, 63.7, 20.1, -0.155, 0.063), (1, 75, 21, -0.1594, 0.048)]
    numbers = [('{knee:start} to {knee:far}°', 'knee bend'), ('{lean:far}°', 'torso lean at the bottom'), ('2 s', 'lowering'), ('2 s', 'standing up')]
    show = {'round-back': {'mark': ['spine03']}, 'squat-it': {'mark': ['lowerleg01.L']}, 'bar-drift': {'mark': ['wrist.L']}}
    mistakes = {
        'round-back': lambda u, t, ex: dict(part(smooth((u - 0.6) / 0.4), round_back=46, nod=14), level=False),
        'squat-it': lambda u, t, ex: dict(part(smooth(u / 0.9), tilt=-30, knees=42, shift=0.08, drift=0.135), level=False),
        'bar-drift': lambda u, t, ex: dict(part(smooth((u - 0.35) / 0.5), drift=0.17, heel=6, shift=0.03), level=False),
    }
    guides = [
        {'t': 'path', 'group': 'bar', 'view': 'side'},
        {'t': 'bones', 'ids': ['root', 'spine04', 'spine03', 'spine02', 'spine01', 'neck01'], 'view': 'side', 'fault': ['round-back']},
        {'t': 'bones', 'ids': ['foot.*', 'lowerleg01.*', 'upperleg01.*'], 'both': 1, 'fault': ['squat-it']},
        {'t': 'tag', 'at': 'spine03', 'text': 'Back {lean}°', 'view': 'side', 'side': -1, 'wrong': {'round-back': 'Back rounds'}},
        {'t': 'tag', 'take': 'good', 'at': 'lowerleg01.*', 'text': 'Knee {knee}°', 'view': 'side', 'side': 1},
        fault('squat-it', 'lowerleg01.*', 'Knees too bent', 1), fault('bar-drift', {'group': 'bar'}, 'Bar off your legs', 1),
    ]


class GoodMorning(BarHinge):
    """The bar lies on the upper back and the hips travel further back to balance it."""

    id = 'good-morning'
    clock = Rep('lower-first', ready=0.8, first=2.5, hold=0.3, second=1.5)
    stance, toes, grip = 0.14, 8, 0.345
    plates = (10,)
    first_view = 'side'
    keys = [(0, 0, 15, 0.038), (0.15, 11.2, 15.9, -0.018), (0.3, 22.5, 16.8, -0.072), (0.5, 37.5, 18, -0.138), (0.7, 52.5, 19.2, -0.192),
            (0.85, 63.7, 20.1, -0.224), (1, 75, 21, -0.246)]
    defaults = {**BarHinge.defaults, 'roll': 0.0, 'flare': 0.0}
    numbers = [('{knee:far}°', 'knee bend at the bottom'), ('{lean:far}°', 'torso lean at the bottom'), ('2.5 s', 'lowering'), ('1.5 s', 'standing up')]
    show = {'round-back': {'mark': ['spine04']}, 'squat-it': {'mark': ['lowerleg01.L']}, 'bar-on-neck': {'mark': ['neck01']}}
    mistakes = {
        'round-back': lambda u, t, ex: part(smooth((u - 0.45) / 0.5), round_back=46, nod=8, shift=0.03, roll=0.3),
        'squat-it': lambda u, t, ex: part(smooth(u / 0.9), tilt=-30, knees=38, shift=0.10),
        'bar-on-neck': lambda u, t, ex: {'roll': 0.65 + 0.35 * smooth((u - 0.5) / 0.3), 'nod': -14 * smooth(u / 0.7), 'flare': 0.35 + 0.65 * smooth(u / 0.8)},
    }
    guides = [
        {'t': 'path', 'group': 'bar', 'view': 'side'},
        {'t': 'bones', 'ids': ['root', 'spine04', 'spine03', 'spine02', 'spine01', 'neck01'], 'view': 'side', 'fault': ['round-back']},
        {'t': 'bones', 'ids': ['foot.*', 'lowerleg01.*', 'upperleg01.*'], 'both': 1, 'fault': ['squat-it']},
        {'t': 'tag', 'at': 'spine03', 'text': 'Back {lean}°', 'view': 'side', 'side': -1, 'wrong': {'round-back': 'Back rounds'}},
        {'t': 'tag', 'take': 'good', 'at': 'lowerleg01.*', 'text': 'Knee {knee}°', 'view': 'side', 'side': 1},
        fault('squat-it', 'lowerleg01.*', 'Knees too bent', 1), fault('bar-on-neck', 'neck01', 'Bar on your neck'),
    ]

    def pose(self, b, u, t, k):
        lean, knee, hips = self.path(u)
        self.body(b, lean + k.tilt, knee + k.knees, hips + k.shift, k)
        b.blades(retract=13, raise_=1)
        # The bar sits on the muscle below the neck; `roll` moves it up on to the neck.
        rest = np.array([0, 1.497, -0.068]) + k.roll * np.array([0, 0.07, 0.033])
        bar = b.position('spine01') + b.chest @ (rest - b['spine01'])
        hands = b.chest @ rx(62 * k.flare)          # they turn round the bar with the elbows
        for s, sign in SIDES:
            along, palm = hands @ unit([sign * 0.10, 1, -0.2]), hands @ unit([-sign * 0.12, 0.2, 1])
            b.hold(s, bar + LEFT * sign * self.grip, LEFT, along, palm, b.chest @ unit([sign * 0.5, -1 + k.flare, -0.42 - k.flare]))
        return {'bar': (bar, UPRIGHT)}


def back_extension_bench(g, at, slope, face, pad_top, heel):
    """A 45-degree bench: split thigh pads on a sliding post, a foot plate square to the legs and two rollers behind the ankles.

    Measured along the legs from `at`, midway between the ankles: `face` is how far in front of them the pads sit, `pad_top` how far up
    they end, and `heel` is (up, behind) for the rollers. The pads are their own group so a mistake can set them too high.
    """
    w = g.world
    legs = Placed(w, at, slope)                       # x across, y up the legs, z out of the front of the thighs
    pads = Placed(g.group('pads'), (0, 0, 0), slope)
    for side in (1, -1):
        pads.box((0.165, 0.25, 0.075), (side * 0.112, pad_top - 0.125, face + 0.0375), None, m='pad', r=0.032)
        handle = [(side * 0.15, pad_top - 0.19, face + 0.088), (side * 0.275, pad_top - 0.19, face + 0.088), (side * 0.275, pad_top - 0.02, face + 0.088)]
        pads.tube(handle, 0.0145, 'steel', bend=0.04, ghost=False)
        pads.rod((side * 0.275, pad_top - 0.13, face + 0.088), (side * 0.275, pad_top - 0.015, face + 0.088), 0.019, 'rubber', ghost=False)
    pads.box((0.35, 0.17, 0.014), (0, pad_top - 0.13, face + 0.082), None, m='frame', r=0.005)
    beam = face + 0.165
    pads.beam((0, pad_top - 0.15, face + 0.085), (0, pad_top - 0.15, beam), 0.06, 0.07)
    pads.beam((0, pad_top - 0.42, beam), (0, pad_top - 0.115, beam), 0.045, 0.045, m='steel')
    legs.beam((0, -0.03, beam), (0, pad_top - 0.24, beam), 0.065, 0.065)
    legs.rod((0.03, pad_top - 0.28, beam), (0.062, pad_top - 0.28, beam), 0.009, 'chrome')
    legs.rod((0.062, pad_top - 0.28, beam), (0.088, pad_top - 0.28, beam), 0.018, 'brass')
    # Foot plate and rollers
    legs.box((0.44, 0.014, 0.31), (0, -0.102, 0.078), None, m='iron', r=0.005)
    legs.box((0.42, 0.004, 0.29), (0, -0.093, 0.078), None, m='rubber', r=0.0019)
    legs.beam((0, -0.10, 0.0), (0, heel[0], -heel[1]), 0.045, 0.05)
    legs.rod((-0.255, heel[0], -heel[1]), (0.255, heel[0], -heel[1]), 0.012, 'chrome')
    for side in (1, -1):
        legs.rod((side * 0.034, heel[0], -heel[1]), (side * 0.24, heel[0], -heel[1]), 0.052, 'pad', round_=True)
    # Base
    w.beam((0, 0.035, -0.88), (0, 0.035, 0.44), 0.07, 0.06)
    for z in (-0.85, 0.41):
        w.beam((-0.30, 0.028, z), (0.30, 0.028, z), 0.065, 0.055)
        for side in (1, -1):
            w.rod((side * 0.30, 0.026, z), (side * 0.318, 0.026, z), 0.025, 'rubber')
    w.beam((0, 0.05, 0.13), legs.go((0, pad_top - 0.34, beam)), 0.055, 0.06)
    w.beam((0, 0.05, -0.74), legs.go((0, -0.105, -0.03)), 0.055, 0.055)


def folded_arms(b):
    """Arms crossed on the chest with each hand by the opposite shoulder, the right forearm lying over the left."""
    b.blades(retract=-8, raise_=-3)
    under = ('L', 1, (-0.036, 1.362, 0.188), (-0.76, 0.6, -0.38), (0.4, -0.2, -1), 11)
    over = ('R', -1, (0.03, 1.34, 0.235), (0.76, 0.55, -0.57), (-0.4, -0.1, -1), 18)
    for s, sign, wrist, along, palm, curl in (under, over):
        spot = b.position('spine01') + b.chest @ (np.array(wrist) - b['spine01'])
        b.reach(s, spot, b.hand_rotation(s, b.chest @ unit(along), b.chest @ unit(palm)), b.chest @ unit([sign * 0.3, -1, 0.2]))
        b.open(s, curl, spread=-3.5)


def near_top(t, end, rise=0.7, leave=0.5, gone=1.1):
    """1 while he is at the top of a rep that starts and ends there, 0 for the rest of the loop."""
    return smooth((t - end + rise) / rise) if t > end / 2 else 1 - smooth((t - leave) / (gone - leave))


class BackExtension(Exercise):
    """Legs held at 45 degrees by the bench; the trunk folds over the top of the pads and comes back up to one straight line."""

    id = 'back-extension'
    clock = Rep('lower-first', ready=0.8, first=2.0, hold=0.2, second=1.5)
    first_view = 'side'
    defaults = dict(fold=88.0, arch=0.0, curl=0.0, nod=0.0, high=0.0, pace=None)
    include = [[0.3, 0.0, -0.88], [-0.3, 0.0, -0.88], [0.3, 0.0, 0.45], [-0.3, 0.0, 0.45], [0.0, 1.62, 0.45]]
    numbers = [('45°', 'bench angle'), ('{bend:max}°', 'deepest hip bend'), ('2 s', 'lowering'), ('1.5 s', 'rising')]
    show = {'over-arch': {'mark': ['spine04']}, 'pad-too-high': {'mark': ['spine04']}, 'bouncing': {'mark': ['spine01']}}
    # Two hurried reps in the time of one good one: drop, bounce off the stretch, swing up.
    hurried = PchipInterpolator([0, 0.2, 0.65, 0.85, 1.02, 1.75, 2.25, 2.45, 2.9, 3.1, 3.27, 4.0, 4.5], [0, 0, 1.05, 0.87, 1, 0, 0, 0, 1.05, 0.87, 1, 0, 0])
    mistakes = {
        'over-arch': lambda u, t, ex: {'arch': 26 * near_top(t, ex.clock.duration)},
        'pad-too-high': lambda u, t, ex: {'high': 0.10, 'fold': 26.0, 'curl': 56 * u},
        'bouncing': lambda u, t, ex: {'pace': float(ex.hurried(t)), 'nod': 90 * float(ex.hurried(t) - ex.hurried(max(t - 0.05, 0)))},
    }
    slope = rx(45)
    ankles = np.array([0, 0.27, -0.55])

    def setup(self, b):
        self.gear = Gear()
        along, out = self.slope @ UP, self.slope @ FORWARD
        leg = np.sqrt(b.thigh ** 2 + b.shank ** 2 + 2 * b.thigh * b.shank * np.cos(np.radians(3)))
        self.hips = self.ankles + along * leg
        self.place(b, 0, Values(self.defaults))
        self.level = b.lean()
        up = 0.112
        behind = (b.surface('lowerleg01.L', 'foot.L', 1 - up / b.shank, -out) - self.ankles) @ -out
        back_extension_bench(self.gear, self.ankles, self.slope, face=0.114, pad_top=leg - 0.09, heel=(up, behind + 0.042))
        self.guides = [
            {'t': 'line', 'a': (self.hips - along * 0.2).tolist(), 'b': (self.hips + along * 0.86).tolist(), 'view': 'side'},
            {'t': 'bones', 'ids': ['foot.*', 'lowerleg01.*', 'upperleg01.*'], 'view': 'side'},
            {'t': 'bones', 'ids': ['root', 'spine04', 'spine03', 'spine02', 'spine01', 'neck01'], 'view': 'side', 'fault': ['over-arch', 'pad-too-high', 'bouncing']},
            {'t': 'tag', 'take': 'good', 'at': 'root', 'text': 'Hip bend {bend}°', 'view': 'side', 'side': -1},
            {'t': 'tag', 'take': 'good', 'at': 'spine01', 'text': 'One straight line', 'view': 'side', 'side': -1, 'to': 0.06, 'tone': 'brass'},
            fault('over-arch', 'spine04', 'Back arches', end=0.5), fault('bouncing', 'spine01', 'Dropping fast'),
            fault('pad-too-high', 'root', 'Pad too high'), fault('pad-too-high', 'spine03', 'Back curls', start=0.4),
        ]

    def place(self, b, bend, k):
        flat = min(bend / 40, 1)            # he holds his lower back hollow against the weight of his trunk
        chest = 45 + bend - 7 * flat - k.arch + k.curl
        b.trunk(self.hips, rx(45 + bend + 3 * flat), rx(chest), head=rx(chest + 3 - 0.8 * k.arch - k.nod))
        for s, sign in SIDES:
            turn = self.slope @ ry(sign * (3 - b.foot_yaw))
            foot = {'ankle': self.ankles + LEFT * sign * 0.12, 'turn': turn, 'toe': turn, 'ahead': self.slope @ FORWARD, 'sign': sign}
            b.leg_to(s, foot, knee=self.slope @ unit([0, 0.2, 1]))

    def pose(self, b, u, t, k):
        self.place(b, k.fold * (u if k.pace is None else k.pace), k)
        folded_arms(b)
        return {'pads': (self.ankles + self.slope @ UP * k.high, UPRIGHT)}

    def measure(self, b, u, t):
        return {'bend': b.lean() - self.level, 'lean': b.lean()}
