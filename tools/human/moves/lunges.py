"""One-leg work: the front leg carries the weight, the back one only steadies it, and the dumbbells hang straight down."""
import numpy as np
from scipy.interpolate import PchipInterpolator

from body import FORWARD, LEFT, SIDES, UP, UPRIGHT, mix, smooth
from gear import Gear
from gym import dumbbell, plyo_box
from moves.base import on_toes
from moves.squats import note
from rig import blend, rx, ry, unit
from studio import Exercise, Hold, Rep


def hang(b, out=8.5, ahead=0.0):
    """Arms straight down with a dumbbell in each hand, palms facing the thighs. Returns where the dumbbells are."""
    places = {}
    for s, sign in SIDES:
        upper = unit([sign * np.tan(np.radians(out)), -1, ahead - 0.05])
        point, _, frame = b.bend(s, upper, FORWARD, 6, turn=0, wrist=(0, 12), radius=0.0165)
        places[f'bell{s}'] = (point, frame)
    return places


def bump(x, a, b):
    """0 outside a..b, rising smoothly to 1 in the middle."""
    return float(np.sin(np.pi * np.clip((x - a) / (b - a), 0, 1)) ** 1.5)


def on_ball(b, s, x, z, y, pitch, flat=1.0):
    """A foot whose ball is at height y above the sole's own: `pitch` lifts the heel, `flat` keeps the toes level (1) or in line with the foot (0)."""
    foot = on_toes(b, s, x, z, y, pitch)
    return {**foot, 'toe': blend(foot['turn'], foot['toe'], flat)}


class Lunge(Exercise):
    """The left leg works; the right one is behind. Subclasses say where the hips and the back foot are."""

    wide = 0.13             # ankles from the midline: feet hip width apart
    bells = 14
    defaults = dict(lean=0.0, round_back=0.0, cave=0.0, heel=0.0, near=0.0, hip_x=0.0, hip_y=0.0, hip_z=0.0, turn=0.0)

    def setup(self, b):
        self.gear = Gear()
        for s, _ in SIDES:
            dumbbell(self.gear.group(f'bell{s}'), self.bells)

    def height(self, b, z, knee, y=0.0):
        """Hip height that gives this front knee bend with the hips at z and the front foot at 0 on a surface at height y."""
        reach = b.thigh ** 2 + b.shank ** 2 + 2 * b.thigh * b.shank * np.cos(np.radians(knee))
        return y + b.ANKLE + np.sqrt(reach - z ** 2 - (self.wide - b['upperleg01.L'][0]) ** 2)

    def body(self, b, x, y, z, lean, k):
        lean = lean + k.lean
        turn = ry(k.turn)
        b.trunk((x + k.hip_x, y + k.hip_y, z + k.hip_z), turn @ rx(lean * 0.75 - k.round_back * 0.2), turn @ rx(lean + k.round_back), head=rx((lean + k.round_back) * 0.35))
        b.blades(retract=6, raise_=-3)

    def measure(self, b, u, t):
        return {'knee': b.knee_angle('L'), 'lean': b.lean(), 'hip': b.hip_angle('L'), 'back': b.knee_angle('R')}


def flat_bench(g, z, top=0.44, length=1.15, width=0.29):
    """A bench lying across behind the lifter; `z` is the edge nearest to him."""
    w = g.world
    middle = z - width / 2
    w.box((length, 0.075, width), (0, top - 0.0375, middle), None, 'pad', 0.026)
    w.beam((-length / 2 + 0.10, top - 0.095, middle), (length / 2 - 0.10, top - 0.095, middle), 0.05, 0.04)
    for side in (1, -1):
        x = side * (length / 2 - 0.16)
        w.beam((x, 0.03, middle), (x, top - 0.08, middle), 0.055, 0.055)
        w.beam((x, 0.028, middle - 0.21), (x, 0.028, middle + 0.21), 0.055, 0.05)
        for end in (-0.21, 0.21):
            w.box((0.06, 0.05, 0.03), (x, 0.026, middle + end), None, 'rubber', 0.01)
    w.beam((-length / 2 + 0.16, 0.16, middle), (length / 2 - 0.16, 0.16, middle), 0.045, 0.045)


class BulgarianSplitSquat(Lunge):
    id = 'bulgarian-split-squat'
    include = [(0.13, 0.5, 0.42)]       # room for the knee label in front of him
    clock = Rep('lower-first', ready=0.8, first=2.5, hold=0.2, second=1.5, dip=0.3)
    planted = ('foot.L',)           # the back foot rolls over its toes
    numbers = [('{knee:max}°', 'front knee bend'), ('{lean:max}°', 'torso lean'), ('44 cm', 'bench height'), ('2.5 s', 'lowering')]
    show = {'close': {'mark': ['lowerleg01.L']}, 'knee': {'view': 'front', 'mark': ['lowerleg01.L']}, 'fold': {'mark': ['spine02']}}
    mistakes = {
        'close': lambda u, t, ex: {'near': 0.27, 'heel': 11 * smooth((u - 0.35) / 0.5), 'hip_z': -0.02 * u - 0.10, 'hip_y': 0.06 * u,
                                   'hip_x': 0.025 * np.sin(2 * np.pi * t / 2.5)},
        'knee': lambda u, t, ex: {'cave': 0.080 * late(ex, t), 'hip_x': 0.03 * late(ex, t)},
        'fold': lambda u, t, ex: {'lean': 32 * smooth(u / 0.8) + 10 * late(ex, t), 'round_back': 15 * smooth(u / 0.8)},
    }
    guides = [
        {'t': 'bones', 'ids': ['upperleg01.L', 'lowerleg01.L', 'foot.L'], 'fault': ['close', 'knee']},
        {'t': 'bones', 'ids': ['root', 'spine04', 'spine03', 'spine02', 'spine01', 'neck01'], 'view': 'side', 'fault': ['fold']},
        {'t': 'line', 'a': [0.13, 0.01, 0.205], 'b': [0.13, 0.62, 0.205]},
        *[{'t': 'tag', 'at': 'lowerleg01.L', 'text': 'Knee {knee}°', 'view': 'side', 'side': 1, 'take': take} for take in ('good', 'close')],
        {'t': 'tag', 'at': 'spine02', 'text': 'Torso {lean}°', 'view': 'side', 'side': -1, 'wrong': {'fold': 'Chest drops'}},
        *note('foot.L', side=1, close='Foot too close'),
        *note('foot.L', 'Knee over toes', 1, 'front', 0.4, knee='Knee caves in'),
    ]

    def setup(self, b):
        super().setup(b)
        self.edge = 0.2075 - 0.80           # toe tips 80 cm in front of the bench
        flat_bench(self.gear, self.edge)
        self.high, self.low = self.height(b, -0.15, 8), self.height(b, -0.28, 112)

    def rear(self, b, u):
        """The back foot lies on its laces, upside down with the ankle just off the edge. It rolls up onto the toes as he stands."""
        turn = rx(180 - mix(46, 24, smooth(u)))
        ball = np.array([-0.125, 0.44 + np.interp(u, (0, 0.25, 0.5, 0.75, 1), (0.036, 0.033, 0.028, 0.022, 0.025)), self.edge - 0.110])
        return {'ankle': ball - turn @ (b.ball * [-1, 1, 1]), 'turn': turn, 'toe': turn, 'ahead': FORWARD, 'sign': -1}

    def pose(self, b, u, t, k):
        self.body(b, 0.012, mix(self.high, self.low, u), mix(-0.15, -0.28, u), mix(3, 11, u), k)
        b.leg_to('L', b.foot('L', self.wide, -k.near, heel=k.heel), track=k.cave)
        b.leg_to('R', self.rear(b, u), knee=unit([-0.05, -0.6, 1]))
        return hang(b)


def late(ex, t):
    """Swells and fades during the first two thirds of the way up."""
    name, a, b = ex.clock.phases[3]
    return bump((t - a) / (b - a), 0, 0.7)


class ReverseLunge(Lunge):
    id = 'reverse-lunge'
    include = [(0.13, 0.5, 0.50)]
    clock = Rep('lower-first', ready=0.7, first=2.5, hold=0.2, second=1.5, dip=0.3)
    planted = ('foot.L',)
    reach = -0.830          # where the ball of the back foot lands
    first_view = 'side'
    numbers = [('{knee:max}°', 'front knee bend'), ('{hip:max}°', 'front hip bend'), ('70 cm', 'back toes to front heel'), ('2.5 s', 'step back and lower')]
    defaults = dict(Lunge.defaults, reach=0.0, cross=0.0, drop=0.0)
    show = {'push': {'mark': ['foot.R']}, 'short': {'mark': ['lowerleg01.L']}, 'line': {'view': 'front', 'mark': ['foot.R']}}
    mistakes = {
        'push': lambda u, t, ex: {'hip_z': 0.13 * late(ex, t), 'lean': 15 * late(ex, t), 'heel': 5 * late(ex, t)},
        'short': lambda u, t, ex: {'reach': 0.34, 'hip_z': 0.15 * u, 'heel': 8 * smooth((u - 0.5) / 0.4)},
        'line': lambda u, t, ex: {'cross': smooth(u / 0.35), 'turn': -10 * smooth(u / 0.5),
                                  'hip_x': 0.045 * smooth(u / 0.3) * np.sin(2 * np.pi * t / 1.2), 'cave': 0.035 * smooth(u / 0.3) * np.sin(2 * np.pi * t / 1.2 + 0.6)},
    }
    guides = [
        {'t': 'bones', 'ids': ['upperleg01.L', 'lowerleg01.L', 'foot.L'], 'fault': ['short']},
        {'t': 'bones', 'ids': ['upperleg01.R', 'lowerleg01.R', 'foot.R'], 'fault': ['push', 'line']},
        {'t': 'tag', 'at': 'lowerleg01.L', 'text': 'Knee {knee}°', 'view': 'side', 'side': 1, 'take': 'good'},
        *note({'bone': 'lowerleg01.R', 'p': [0, -0.13, 0], 'world': 1}, 'Off the floor', start=0.9),
        *note('lowerleg01.R', short='Step too short', push='Back leg pushes'),
        *note('foot.L', 'Feet hip width apart', 1, 'front', 0.4, line='Feet on one line'),
    ]

    def setup(self, b):
        super().setup(b)
        #             u     hips z  hips x  lean
        rows = [(0.00, 0.000, 0.000, 2.0), (0.18, -0.130, 0.034, 7.0), (0.40, -0.220, 0.030, 9.0), (0.70, -0.250, 0.014, 7.0), (1.00, -0.267, 0.010, 5.0)]
        self.path = PchipInterpolator([r[0] for r in rows], np.array([r[1:] for r in rows]))
        self.high, self.low = self.height(b, 0.0, 4), self.height(b, -0.267, 115)

    def rear(self, b, u, t, k):
        """The back foot swings back low over the floor and lands on its ball. On the way up it leaves the floor sooner, as the front leg lifts him."""
        go = smooth(u / (0.40 if t < self.clock.phases[3][1] else 0.62))
        start = b.ball[2]
        ball = mix(start, self.reach + k.reach, go)
        return on_toes(b, 'R', mix(self.wide, -0.17, k.cross), ball, 0.045 * np.sin(np.pi * go), 62 * smooth(go * 1.5))

    def pose(self, b, u, t, k):
        z, x, lean = self.path(u)
        self.body(b, x, mix(self.high, self.low, u), z, lean, k)
        b.leg_to('L', b.foot('L', self.wide, 0, heel=k.heel), track=k.cave)
        b.leg_to('R', self.rear(b, u, t, k), track=0)
        return hang(b)


class StepUp(Lunge):
    """The left foot stays on the box the whole time and its leg does all the lifting."""

    id = 'step-up'
    clock = Rep('lift-first', ready=0.7, first=1.5, hold=0.5, second=2.5, dip=0.2)
    planted = ('foot.L',)
    box = 0.45
    wide = 0.115
    numbers = [('45 cm', 'box height'), ('{knee:start}°', 'knee bend at the start'), ('2.5 s', 'stepping down')]
    defaults = dict(Lunge.defaults, lag=0.0, spring=0.0, at=None)
    show = {'push': {'mark': ['foot.R']}, 'knee': {'view': 'front', 'mark': ['lowerleg01.L'], 'at': 1.35}, 'drop': {'mark': ['lowerleg01.L']}}
    mistakes = {
        # The back knee dips, then the back foot springs him up while the front knee hardly opens.
        'push': lambda u, t, ex: {'hip_y': 0.10 * bump(t, 0.80, 1.60) - 0.045 * bump(t, 0.30, 0.95), 'hip_z': -0.15 * bump(t, 0.70, 1.65), 'lag': 0.17 * bump(t, 0.65, 1.75),
                                  'spring': 26 * bump(t, 0.60, 1.50) + 22 * bump(t, 0.25, 0.95), 'lean': -5 * bump(t, 0.7, 1.6)},
        'knee': lambda u, t, ex: {'cave': 0.080 * bump(u, 0.02, 0.85), 'hip_x': -0.02 * bump(u, 0.02, 0.85)},
        'drop': lambda u, t, ex: ex.fall(u, t),
    }
    guides = [
        {'t': 'bones', 'ids': ['upperleg01.L', 'lowerleg01.L', 'foot.L'], 'fault': ['knee', 'drop']},
        {'t': 'bones', 'ids': ['upperleg01.R', 'lowerleg01.R', 'foot.R'], 'view': 'side', 'fault': ['push']},
        {'t': 'tag', 'at': 'lowerleg01.L', 'text': 'Knee {knee}°', 'view': 'side', 'side': 1},
        *note('foot.R', 'No push-off', end=0.5, push='Pushing off', drop='Drops down'),
        *note('foot.L', 'Knee over toes', 1, 'front', end=0.7, knee='Knee caves in'),
    ]

    def setup(self, b):
        super().setup(b)
        plyo_box(self.gear, self.box, z=-0.070 + 0.25, width=0.62, depth=0.5)
        tall = self.height(b, 0.0, 3, self.box)
        #        u     hips z  height  hips x  lean
        rows = [(0.00, -0.385, 0.958, -0.010, 9.0), (0.12, -0.300, 0.962, 0.020, 15.0), (0.26, -0.165, 0.995, 0.045, 19.0), (0.42, -0.090, 1.085, 0.055, 16.0),
                (0.62, -0.040, 1.225, 0.052, 9.5), (0.82, -0.010, 1.355, 0.036, 4.5), (1.00, 0.000, tall, 0.004, 2.0)]
        self.path = PchipInterpolator([r[0] for r in rows], np.array([r[1:] for r in rows]))
        #        u     ball z  height  heel above toes, degrees  toes level
        foot = [(0.00, -0.232, 0.000, 0.0, 1.0), (0.14, -0.232, 0.000, 22.0, 1.0), (0.26, -0.232, 0.004, 56.0, 1.0), (0.38, -0.250, 0.120, 60.0, 0.5), (0.52, -0.235, 0.330, 50.0, 0.2),
                (0.68, -0.080, 0.520, 34.0, 0.3), (0.84, 0.085, 0.515, 14.0, 0.7), (0.95, 0.142, 0.463, 3.0, 1.0), (1.00, 0.1457, 0.450, 0.0, 1.0)]
        self.trail = PchipInterpolator([r[0] for r in foot], np.array([r[1:] for r in foot]))

    def fall(self, u, t):
        """He waits at the top, then drops to the floor in under half a second."""
        a = self.clock.phases[3][1]
        if t < a:
            return {}
        return {'at': 1 - smooth((t - a - 0.15) / 0.45), 'lean': 22 * bump(t, a + 0.25, a + 1.5)}

    def pose(self, b, u, t, k):
        u = u if k.at is None else k.at
        z, y, x, lean = self.path(u)
        self.body(b, x, y, z, lean, k)
        b.leg_to('L', b.foot('L', self.wide, 0, y=self.box), track=k.cave)
        z, y, pitch, flat = self.trail(max(u - k.lag, 0))
        b.leg_to('R', on_ball(b, 'R', self.wide, z, y, pitch + k.spring, flat), track=0)
        return hang(b)


class WallSit(Exercise):
    """The back slides down the wall, holds, and pushes up again just before the loop starts over."""

    id = 'wall-sit'
    clock = Hold(9.0, ready=2.6)
    wall = -0.545           # the wall's face; the ankles stand at 0
    views = {'back': {'azimuth': 117, 'polar': 80}}         # looks past the edge of the wall
    first_view = 'side'
    numbers = [('{knee:max}°', 'knee bend'), ('48 cm', 'heels from the wall'), ('20 to 30 s', 'first holds')]
    defaults = dict(knee=90.0, near=0.0, heel=0.0, press=0.0)
    show = {'high': {'mark': ['lowerleg01.L']}, 'feet': {'mark': ['foot.L']}, 'hands': {'mark': ['wrist.L']}}
    mistakes = {
        'high': lambda u, t, ex: {'knee': 50.0},
        'feet': lambda u, t, ex: {'near': 0.26, 'knee': 118.0, 'heel': 5 * ex.down(t)},
        'hands': lambda u, t, ex: {'press': smooth((t - 4.2) / 1.2) * (1 - smooth((t - 7.3) / 0.7))},
    }
    guides = [
        {'t': 'bones', 'ids': ['upperleg01.*', 'lowerleg01.*', 'foot.*'], 'both': 1, 'fault': ['high', 'feet']},
        {'t': 'bones', 'ids': ['root', 'spine03', 'spine01', 'neck01'], 'view': 'side', 'fault': ['hands']},
        {'t': 'tag', 'at': 'lowerleg01.*', 'text': 'Knee {knee}°', 'view': 'side', 'side': 1},
        *note('spine02', 'Back flat', high='Too high'),
        *note({'bone': 'toe3-1.*', 'p': [0, 0, 0.08], 'world': 1}, side=1, feet='Feet too close'),
        *note({'bone': 'wrist.*', 'p': [0, 0.07, 0.19], 'world': 1}, side=1, hands='Hands push'),
    ]

    def setup(self, b):
        self.gear = Gear()
        w = self.gear.world
        w.box((1.30, 2.10, 0.10), (0, 1.05, self.wall - 0.05), None, 'plastic', 0.006)
        w.box((1.30, 0.09, 0.012), (0, 0.045, self.wall + 0.004), None, 'frame', 0.004)
        b.trunk((0, 1, 0), UPRIGHT)
        self.hips = self.wall - b.touch(b.back(), -FORWARD) * -1 - 0.004

    def down(self, t):
        return smooth((t - 0.3) / 2.1) * (1 - smooth((t - 7.8) / 1.15))

    def pose(self, b, u, t, k):
        down = self.down(t)
        z = self.hips
        ankle = -k.near
        reach = b.thigh ** 2 + b.shank ** 2 + 2 * b.thigh * b.shank * np.cos(np.radians(mix(4.0, k.knee, down)))
        y = b.ANKLE + np.sqrt(reach - (ankle - z) ** 2 - (0.17 - b['upperleg01.L'][0]) ** 2)
        b.trunk((0, y, z), UPRIGHT, rx(9 * k.press), head=rx(mix(-3, 22, k.press)))
        for bone, share in zip(('neck01', 'neck02', 'neck03'), (1.0, 1.0, 0.6)):
            b.set(bone, rx(mix(-17 * share, 14, k.press)))       # the back of the head touches the wall too
        b.blades(retract=0, raise_=9 * k.press)
        for s, sign in SIDES:
            b.leg_to(s, b.foot(s, 0.17, ankle, toes=5, heel=k.heel), track=0)
            self.arm(b, s, sign, k.press)
        return {}

    def arm(self, b, s, sign, press):
        """Hanging loosely, or with `press` moved onto the thigh just above the knee."""
        b.bend(s, unit([sign * 0.13, -1, 0.02]), FORWARD, 8, turn=0, grip=False)
        if press:
            wrist, hand = b.position(f'wrist.{s}'), b.r(f'wrist.{s}')
            hip, knee = b.position(f'upperleg01.{s}'), b.position(f'lowerleg01.{s}')
            thigh = unit(knee - hip)
            top = b.surface(f'upperleg01.{s}', f'lowerleg01.{s}', 0.72, UP)
            along = unit(thigh + LEFT * sign * 0.25)
            over = top - along * 0.062 + UP * 0.030
            way = mix(wrist, over, press) + (LEFT * sign * 0.10 + UP * 0.05) * np.sin(np.pi * press)
            b.reach(s, way, blend(hand, b.hand_rotation(s, along, -UP), press), unit([sign * 0.7, 0.1, -1]))
        b.fingers(s, (mix(14, 4, press), mix(20, 8, press), mix(12, 6, press)))
        b._thumb(s, b.r(f'wrist.{s}'), *b.hand[s], b.position(f'wrist.{s}'), UP, 0.01, 'along')

    def measure(self, b, u, t):
        return {'knee': b.knee_angle('L'), 'hip': b.hip_angle('L')}
