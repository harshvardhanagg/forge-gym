"""Loaded movement that never stops: swinging a kettlebell and walking with heavy dumbbells."""
import numpy as np
from scipy.interpolate import CubicSpline

from body import FORWARD, LEFT, SIDES, UP, UPRIGHT, mix, smooth
from gear import Gear
from gym import dumbbell, kettlebell
from moves.cardio import PATTERN, Gait, wave
from moves.cardio import curve as rolling
from moves.cardio import loop as step
from moves.curls import fingers_together
from rig import rx, rz, unit
from studio import Cycle, Exercise


def loop(*points, period=1.0):
    """A smooth curve that repeats, through (time, value) points in order."""
    x, y = np.array(points, float).T
    curve = CubicSpline([*x, x[0] + period], [*y, y[0]], bc_type='periodic')
    return lambda t: float(curve(t % period))


def bump(x, centre, width):
    """A soft hump on a cycle that runs 0 to 1."""
    away = (x - centre + 0.5) % 1.0 - 0.5
    return float(np.exp(-(away / width) ** 2))


# ---------------------------------------------------------------- kettlebell swing

# One swing in seconds from the bottom. The hips snap open, the arms leave the ribs near 0.42 and swing as a free pendulum to the top at 0.86,
# fall back to the ribs by 1.25, and only then the hips fold. The bell trails the hands a little, as a weight on a loose grip does. The hips are
# still bent while the bell passes between the thighs: there is no room for it between straight legs.
LEAN = loop((0, 55), (0.06, 54.1), (0.12, 52), (0.18, 48.4), (0.24, 43.2), (0.30, 36), (0.36, 26.6), (0.42, 15.5), (0.48, 6), (0.54, 1), (0.62, -1), (0.90, -1), (1.06, -0.6),
            (1.12, 1), (1.17, 5), (1.22, 14), (1.27, 26.5), (1.32, 38.5), (1.38, 48.5), (1.44, 53.8), period=1.5)
ARM = loop((0, -35), (0.06, -34), (0.12, -31.2), (0.18, -26.6), (0.24, -20.6), (0.30, -12.8), (0.36, -2.6), (0.42, 10.5), (0.48, 25.5), (0.54, 40), (0.60, 52.3), (0.66, 62),
           (0.72, 69), (0.79, 73.7), (0.86, 75), (0.93, 73), (1.00, 66.8), (1.07, 55.5), (1.13, 41.5), (1.19, 24), (1.25, 5), (1.31, -10), (1.37, -22.5), (1.43, -32), period=1.5)
BELL = loop((0, -58), (0.08, -50), (0.16, -37), (0.24, -24), (0.32, -11), (0.40, 2), (0.48, 15), (0.56, 31), (0.64, 49), (0.72, 64), (0.80, 73), (0.88, 77.5), (0.96, 76.5), (1.04, 68),
            (1.12, 51), (1.20, 25), (1.28, -9), (1.36, -41), (1.44, -56), period=1.5)


def fold(t):
    """How far the hips are folded: 0 standing, 1 at the bottom of the swing."""
    return max(LEAN(t) + 1, 0) / 56


class Swinging(Cycle):
    """Hardest as the hips snap, nearly nothing while the bell floats. In as it falls, sharply out on the snap.

    The loop starts with the bell on its way up, so that the middle of each caption lands on the moment it describes.
    """

    def u(self, t):
        return ((t + 0.64) / self.period) % 1.0

    def effort(self, t):
        return 0.36 + 0.64 * max(bump(self.u(t), 0.17, 0.13), 0.7 * bump(self.u(t), 0.90, 0.08))

    def breath(self, t):
        u = self.u(t)
        return float(smooth((u - 0.76) / 0.2) if u > 0.5 else 1 - smooth((u - 0.10) / 0.16))


class KettlebellSwing(Exercise):
    id = 'kettlebell-swing'
    clock = Swinging(('ready', 'lift', 'top', 'lower'), 1.5, 5, spans=(1.72, 2.0, 2.0, 1.78))
    fps = 30
    first_view = 'side'
    hard = 0.02                 # the check takes the round bell for a drum with corners; the ball itself just clears the thighs
    stance, apart, deep = 0.215, 0.037, 0.012
    defaults = dict(lean=None, arm=None, bell=None, knee=None, back=None, elbow=5.0, shrug=-6.0, round_=0.0)
    mistakes = {
        'squat-it': lambda u, t, ex: ex.squatting(1.5 * u),
        'arm-raise': lambda u, t, ex: ex.lifting(1.5 * u),
        'round-back': lambda u, t, ex: {'round_': 30 * fold(1.5 * u), 'arm': ARM(1.5 * u) + 6 * fold(1.5 * u), 'bell': BELL(1.5 * u) + 4 * fold(1.5 * u)},
    }
    numbers = [('{hip:max}°', 'hip bend at the bottom'), ('{knee:max}°', 'knee bend at the bottom'), ('0.9 s', 'swing up'), ('0.6 s', 'swing down')]
    show = {'squat-it': {'mark': ['lowerleg01.L']}, 'arm-raise': {'mark': ['lowerarm01.L']}, 'round-back': {'mark': ['spine03']}}
    guides = [
        {'t': 'path', 'group': 'bell', 'p': [0, -0.164, 0], 'view': 'side'},
        {'t': 'bones', 'ids': ['root', 'spine04', 'spine03', 'spine02', 'spine01', 'neck01'], 'view': 'side', 'fault': ['round-back', 'arm-raise']},
        {'t': 'bones', 'ids': ['foot.*', 'lowerleg01.*', 'upperleg01.*'], 'both': 1, 'fault': ['squat-it']},
        {'t': 'tag', 'at': {'bone': 'upperleg01.*', 'p': [0, 0.12, 0], 'world': 1}, 'text': 'Hips {hip}°', 'view': 'side', 'side': -1, 'take': 'good'},
        {'t': 'tag', 'at': {'bone': 'upperleg01.*', 'p': [0, 0.20, 0.06], 'world': 1}, 'text': '', 'view': 'side', 'side': -1, 'wrong': {'arm-raise': 'Hips bent'}},
        {'t': 'tag', 'at': {'bone': 'spine03', 'p': [0, 0.20, 0.06], 'world': 1}, 'text': '', 'view': 'side', 'side': -1, 'wrong': {'round-back': 'Back rounding'}},
        {'t': 'tag', 'at': 'lowerleg01.*', 'text': 'Knee {knee}°', 'view': 'side', 'side': 1, 'wrong': {'squat-it': 'Squatting'}},
    ]

    def setup(self, b):
        self.gear = Gear()
        kettlebell(self.gear.group('bell'))

    @staticmethod
    def squatting(t):
        """Knees and hips bend together, so he drops instead of folding and the bell hangs between the shins."""
        x = fold(t)
        return {'lean': 30 * x - 1, 'knee': 2.5 + 84 * x, 'back': 0.004 + 0.098 * x, 'arm': ARM(t) + 22 * x, 'bell': BELL(t) + 38 * x}

    @staticmethod
    def lifting(t):
        """The hips open slowly and only part of the way; bent arms haul the bell up and it droops from the hands."""
        x = min(smooth(t / 0.84), 1 - fold(t) if t > 0.9 else 1.0)
        return {'lean': mix(50, 17, x), 'knee': mix(25, 13, x), 'arm': ARM(t) + 8 * fold(t) - 4, 'elbow': mix(5, 38, x), 'bell': mix(BELL(t), 12, 0.92 * x), 'shrug': mix(-6, 20, x)}

    def pose(self, b, u, t, k):
        t = 1.5 * u
        lean, arm, bell = (k[key] if k[key] is not None else curve(t) for key, curve in (('lean', LEAN), ('arm', ARM), ('bell', BELL)))
        knee = 2.5 + 22.5 * fold(t) if k.knee is None else k.knee
        back = 0.004 + 0.181 * max(lean, 0) / 55 if k.back is None else k.back
        feet = {s: b.foot(s, self.stance, 0, toes=14) for s, _ in SIDES}
        b.stand(feet, rx(lean + 5 * fold(t) - 2 - 0.6 * k.round_), rx(lean - 2 + 0.7 * k.round_), head=rx(lean * 0.76 + 1.5 * k.round_), knee=knee, z=-back, track=-0.025)
        b.blades(retract=2, raise_=k.shrug)
        # The hands hang from the shoulders at the arm's angle; the bell hangs from the hands at its own.
        # They sit square on the handle and the wrists take up the angle of the arms coming together.
        turn = rx(-arm)
        palm, square = turn @ -FORWARD, turn @ unit([-0.06, -1, 0])
        reach = np.sqrt(b.upper ** 2 + b.fore ** 2 + 2 * b.upper * b.fore * np.cos(np.radians(k.elbow)))
        line = turn @ unit([-0.3, -1, 0])
        for _ in range(3):
            shoulder = b.blade('L', line)
            across = (self.apart + 0.005 - shoulder[0]) / reach
            line = turn @ np.array([across, -np.sqrt(1 - across ** 2), 0])
        at = (shoulder + line * reach + square * (b.HAND - self.deep) + palm * (b.PALM + 0.0165)) * [0, 1, 1]
        for s, sign in SIDES:
            b.hold(s, at + LEFT * sign * self.apart, LEFT, square * [sign, 1, 1], palm, turn @ unit([sign * 0.6, 0, -1]), radius=0.0165, deep=self.deep)
            fingers_together(b, s, (-8, 10, 20, 35))       # two hands only just fit, so the little fingers close over the corners of the handle
        return {'bell': (at, rx(-bell))}

    def measure(self, b, u, t):
        # Bend at the hips seen from the side: the trunk's lean plus how far the thigh slopes back.
        hip, knee = b.position('upperleg01.L'), b.position('lowerleg01.L')
        return {'hip': max(b.lean() + np.degrees(np.arctan2(knee[2] - hip[2], hip[1] - knee[1])), 0), 'knee': b.knee_angle('L'), 'lean': b.lean()}


# ---------------------------------------------------------------- farmer's carry

class FarmersCarry(Gait):
    """A steady walk with a heavy dumbbell in each hand. The floor runs back under him, so every planted foot stays where it lands."""

    id = 'farmers-carry'
    # Seven strides in 7 s is 120 steps a minute. The captions' shares let each step of the guide stop on the right moment.
    clock = Cycle(('land', 'stand', 'swing'), 1.0, 7, spans=(2.08, 2.48, 2.44))
    speed = 17 * PATTERN / 7
    top = 0.010
    first_view = 'quarter'
    kg, deep = 30, 0.012
    # The hips' rise and the shoe's roll were fitted so that the planted knee follows the angles measured in loaded carries.
    defaults = dict(
        strides=7, period=1.0, down=0.62, height=0.9396, sway=0.018, sit=0.0, lean=3.2, tuck=0.0, curl=0.0, nod=0.0, hip_turn=4.0, hip_lead=0.0, drop=2.0, turn=1.5,
        track=0.055, toes=5, reach=0.2318, wide=0.012, knee_out=0.07, relax=0.12,
        bounce=step((0, 0), (0.12, 0.0049), (0.26, 0.013), (0.44, 0.0241), (0.62, 0.0226), (0.82, 0.0117)),
        roll=rolling([0, 0.14, 0.46, 0.64, 0.80, 0.89, 0.95, 1], [-10, 0, 0, 3.4, 11.5, 30, 46, 57]),
        air=((0.70, 18, 65, -11), (0.80, 29, 61, 3), (0.91, 32, 37, 5)), land=(-35, 20, -20),
        tip=0.0, round_=0.0, back=6.0, sink=-3.0, out=12.0, swing=1.6, ahead=0.0,
    )
    far = dict(
        strides=5, period=1.4, down=0.60, reach=0.369, height=0.9290, sway=0.022, drop=3.0, hip_turn=8.0,
        bounce=step((0, 0), (0.12, 0.001), (0.26, 0.022), (0.44, 0.045), (0.62, 0.053), (0.80, 0.043), (0.92, 0.018)),
        roll=rolling([0, 0.12, 0.34, 0.56, 0.76, 0.90, 0.95, 1], [-25, 0, 0, 12, 27, 45, 53, 59]),
        air=((0.70, 6, 58, -12), (0.80, 24, 56, 0), (0.92, 36, 18, 6)), land=(-60, -30, 0), swing=9.0)
    mistakes = {
        'slump': lambda u, t, ex: ex.tiring(smooth(t / 2.6) * (1 - smooth((t - 6.3) / 0.7))),
        'sway': lambda u, t, ex: {'tip': 9.0, 'drop': 7.0, 'sway': 0.030},
        'long': lambda u, t, ex: ex.far,
    }
    numbers = [('120', 'steps a minute'), ('{step:max} cm', 'step length'), ('{knee:start}°', 'knee bend at landing'), ('{lean:start}°', 'forward lean')]
    show = {'slump': {'mark': ['shoulder01.L', 'head']}, 'sway': {'view': 'front', 'mark': ['spine01']}, 'long': {'mark': ['foot.L', 'wrist.L']}}
    guides = [
        {'t': 'bones', 'ids': ['upperleg01.*', 'lowerleg01.*', 'foot.*'], 'view': 'side', 'fault': ['long']},
        {'t': 'bones', 'ids': ['root', 'spine04', 'spine02', 'spine01', 'neck01', 'head'], 'view': 'side', 'fault': ['slump']},
        {'t': 'path', 'group': 'bellL', 'view': 'side'},
        {'t': 'tag', 'at': 'spine02', 'text': 'Lean {lean}°', 'view': 'side', 'side': -1, 'wrong': {'slump': 'Shoulders forward'}},
        {'t': 'tag', 'at': [0, 0.42, 0.28], 'text': 'Short steps', 'view': 'side', 'side': 1, 'tone': 'brass', 'wrong': {'long': 'Step too long'}},
        {'t': 'line', 'a': [0, 0.02, 0], 'b': [0, 1.85, 0], 'view': 'front'},
        {'t': 'bones', 'ids': ['upperarm01.L', 'upperarm01.R'], 'view': 'front', 'fault': ['sway']},
        {'t': 'bones', 'ids': ['upperleg01.L', 'upperleg01.R'], 'view': 'front', 'fault': ['sway']},
        {'t': 'tag', 'at': [0.28, 1.52, 0], 'text': 'Stay level', 'view': 'front', 'tone': 'brass', 'wrong': {'sway': 'Tipping over'}},
    ]

    def setup(self, b):
        super().setup(b)
        g, self.include = Gear(), []
        g.belts.append({'s': [0.92, self.top, 2.9], 'p': [0, self.top / 2, 0], 'v': -round(self.speed, 6)})
        for s, _ in SIDES:
            dumbbell(g.group(f'bell{s}'), self.kg, FORWARD)
        self.gear = g

    @staticmethod
    def tiring(x):
        """The weights drag the shoulders forward and down, and the head follows."""
        return {'lean': mix(3.2, 11, x), 'round_': 22 * x, 'back': mix(6, -24, x), 'sink': mix(-3, -9, x), 'nod': 4 * x, 'ahead': 2 * x}

    def carriage(self, p, k):
        hips, pelvis, chest, head = super().carriage(p, k)
        return hips, pelvis, rz(-k.tip * wave(p, k.down / 2)) @ chest @ rx(k.round_), head

    def pose(self, b, u, t, k):
        p = t / self.clock.duration * k.strides % 1
        b.trunk(*self.carriage(p, k), spread=mix(np.array([0.2, 0.45, 0.7, 0.9, 1.0]), np.array([0.05, 0.2, 0.45, 0.75, 1.0]), min(k.round_ / 22, 1)))
        b.blades(retract=k.back, raise_=k.sink)
        self.legs(b, p, k)
        return self.carry(b, p, k)

    def carry(self, b, p, k):
        """Straight arms hang plumb from the shoulders; the weights lag a little behind each step."""
        places = {}
        reach = np.sqrt(b.upper ** 2 + b.fore ** 2 + 2 * b.upper * b.fore * np.cos(np.radians(3)))
        for s, sign in SIDES:
            drift = k.ahead + k.swing * wave(p, 0.62 if s == 'L' else 0.12)
            out = k.out + k.tip * max(-sign * wave(p, k.down / 2), 0)           # tipped over, the weight on the high side rides up against the thigh
            line = rx(-drift) @ unit([sign * np.tan(np.radians(out)), -1, 0])
            tilt, shoulder = rx(-drift) @ rz(sign * 3), b.blade(s, line)
            along, palm = tilt @ -UP, tilt @ -LEFT * sign
            for _ in range(2):          # the blade settles a little once the arm is on it
                at = shoulder + line * reach + along * (b.HAND - self.deep) + palm * (b.PALM + 0.0165)
                b.hold(s, at, rx(-drift) @ FORWARD, along, palm, unit([sign * 0.3, 0, -1]), radius=0.0165, deep=self.deep)
                shoulder = b.position(f'upperarm01.{s}')
            fingers_together(b, s)
            places[f'bell{s}'] = (at, rx(-drift))
        return places

    def measure(self, b, u, t):
        return {'knee': b.knee_angle('L'), 'lean': b.lean(), 'elbow': b.elbow_angle('L'), 'step': self.speed * self.clock.period * 50}
