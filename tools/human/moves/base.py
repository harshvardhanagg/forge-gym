"""Set-ups shared by several families: standing, hinging, lying on a bench, working on the floor."""
import numpy as np
from scipy.interpolate import PchipInterpolator

from body import FORWARD, LEFT, SIDES, UP, UPRIGHT, mix
from rig import rx, unit
from studio import Exercise, Values

# Camera angles when the lifter lies down: "front" becomes a view from above, "back" looks from beyond his head.
LYING = {'front': {'azimuth': 0, 'polar': 12}, 'quarter': {'azimuth': 50, 'polar': 66}, 'side': {'azimuth': 90, 'polar': 84}, 'back': {'azimuth': 180, 'polar': 58}}
LYING_LABELS = {'front': 'Top', 'back': 'Head end'}

FLOOR_VIEWS = {'front': {'azimuth': 0, 'polar': 72}, 'quarter': {'azimuth': 42, 'polar': 72}, 'side': {'azimuth': 90, 'polar': 84}, 'back': {'azimuth': 180, 'polar': 72}}


class Standing(Exercise):
    """Feet planted, soft knees, trunk tall. `lean` tips the whole trunk forward (+) or back (-)."""

    defaults = dict(width=0.165, toes=7, knee=6, lean=2.0, shrug=0.0)
    hips = -0.004

    def stand(self, b, k):
        feet = {s: b.foot(s, k.width, 0, toes=k.toes) for s, _ in SIDES}
        b.stand(feet, rx(k.lean * 0.6), rx(k.lean), head=rx(k.lean * 0.3), knee=k.knee, z=self.hips - 0.0035 * k.lean)
        b.blades(retract=5, raise_=k.shrug)


class Hinge(Exercise):
    """Solves the hips so the lifter and the bar balance, for any trunk lean and knee bend."""

    stance, toes, grip = 0.15, 10, 0.235
    bar_z = 0.082
    load = 60.0
    defaults = dict(round_back=0.0, extra=0.0, drift=0.0, hips=0.0)
    guides = [
        {'t': 'path', 'group': 'bar', 'view': 'side'},
        {'t': 'bones', 'ids': ['root', 'spine04', 'spine03', 'spine02', 'spine01', 'neck01'], 'view': 'side', 'fault': ['round']},
        {'t': 'bones', 'ids': ['foot.*', 'lowerleg01.*', 'upperleg01.*'], 'both': 1},
        {'t': 'tag', 'at': 'spine02', 'text': 'Back {lean}°', 'view': 'side', 'side': -1},
        {'t': 'tag', 'at': 'lowerleg01.*', 'text': 'Knee {knee}°', 'view': 'side', 'side': 1},
    ]

    def hands(self):
        """Overhand, thumbs around: (along, palm)."""
        return -UP, -FORWARD

    def body(self, b, lean, knee, z, k):
        feet = {s: b.foot(s, self.stance, 0, toes=self.toes) for s, _ in SIDES}
        pelvis = rx(lean + 4 - k.round_back * 0.75)
        chest = rx(lean - 3 + k.round_back * 0.55)
        b.stand(feet, pelvis, chest, head=rx(max(lean - 3, 0) * 0.62 - 2), knee=knee, z=z)
        b.blades(retract=3, raise_=-4)

    def grab(self, b, bar_z, soft=2.0):
        """Where straight arms meet the bar's vertical line."""
        along, palm = self.hands()
        for s, _ in SIDES:
            b.blade(s, unit([0, -1, 0.05]))
        shoulder = b.position('upperarm01.L')
        reach = np.sqrt(b.upper ** 2 + b.fore ** 2 + 2 * b.upper * b.fore * np.cos(np.radians(soft)))
        wrist_z = bar_z - along[2] * b.HAND - palm[2] * (b.PALM + 0.0145)
        drop = np.sqrt(max(reach ** 2 - (self.grip - shoulder[0]) ** 2 - (wrist_z - shoulder[2]) ** 2, 0.01))
        return np.array([0, shoulder[1] - drop + along[1] * b.HAND, bar_z])

    def solve(self, b, lean, knee, z=-0.1, k=None):
        """Balanced hip position for this lean and knee bend. Returns (hip z, bar position)."""
        k = k or Values(self.defaults)

        def build(at):
            self.body(b, lean, knee, at, k)
            bar = self.grab(b, self.bar_z)
            return bar, [(self.load, bar)]
        bar = b.balance(build, z, over=0.062)
        return b.root_position[2], bar

    def table(self, b, rows):
        """rows: (u, lean, knee). Solves the balance at each and returns a smooth function of u giving (lean, knee, hip z)."""
        out, z = [], -0.1
        for u, lean, knee in rows:
            def build(at, lean=lean, knee=knee):
                self.body(b, lean, knee, at, Values(self.defaults))
                bar = self.grab(b, self.bar_z)
                return at, [(self.load, bar)]
            z = b.balance(build, z, over=0.062, rounds=8)
            out.append((lean, knee, z))
        return PchipInterpolator([r[0] for r in rows], np.array(out))

    def carry(self, b, bar):
        along, palm = self.hands()
        for s, sign in SIDES:
            b.hold(s, bar + LEFT * sign * self.grip, LEFT, along, palm, unit([sign * 0.6, 0.1, -1]))

    def measure(self, b, u, t):
        return {'lean': b.lean(), 'knee': b.knee_angle('L'), 'hip': b.hip_angle('L')}


def on_bench(b, z=0.10, arch=14, nod=6, feet=0.27, back=0.36, toes=14, heel=0.0):
    """Lie on a flat bench with the feet flat on the floor."""
    b.lie(0.44, z, arch, nod)
    for s, sign in SIDES:
        b.leg_to(s, b.foot(s, feet, z + back, toes=toes, heel=heel), knee=unit([sign * 0.30, 1, 0.5]))


def press_hand(lean=24):
    """Palm towards the feet with the bar over the heel of the hand: (along, palm)."""
    a = np.radians(lean)
    return np.array([0, np.cos(a), -np.sin(a)]), np.array([0, np.sin(a), np.cos(a)])


def on_toes(b, s, ankle_x, ball_z, floor, pitch):
    """A foot balanced on its ball with the toes bent flat on the floor. `pitch` is how far the foot stands up (90 = vertical)."""
    sign = 1 if s == 'L' else -1
    foot = b.foot(s, ankle_x, 0, toes=0, y=floor)
    pivot = foot['ankle'] + foot['turn'] @ (b.ball * [sign, 1, 1])
    tip = rx(pitch)
    ankle = pivot + tip @ (foot['ankle'] - pivot)
    shift = np.array([0, 0, ball_z - pivot[2]])
    return {**foot, 'ankle': ankle + shift, 'turn': tip @ foot['turn'], 'toe': foot['toe'], 'ahead': FORWARD}


def fault(take, words, at, view='side', side=1, begin=0.0):
    """A red label that only appears during one mistake."""
    return {'t': 'tag', 'at': at, 'text': '', 'view': view, 'side': side, 'from': begin, 'take': take, 'wrong': {take: words}}
