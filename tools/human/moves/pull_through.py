"""Cable pull-through: a hip hinge against a low cable that runs back between the legs."""
import numpy as np
from scipy.interpolate import PchipInterpolator

from body import FORWARD, LEFT, SIDES, UP, mix, smooth
from gear import Gear, pointing
from gym import ring, tower
from rig import axis_angle, blend, rx, two_bone, unit
from studio import Exercise, Rep, Values

ROPE = 0.0125
FINGERS = [f'finger{f}-{k}' for f in range(1, 6) for k in range(1, 4)]


def strand(group, length, r=ROPE, pitch=0.055):
    """A three-strand rope up the group's y axis from its origin, with rounded ends."""
    up = np.linspace(0, length, max(4, int(length / pitch * 10)) + 1)
    for start in (0, 120, 240):
        turn = np.radians(start + 360 * up / pitch)
        group.tube(np.stack([r * 0.48 * np.cos(turn), up, r * 0.48 * np.sin(turn)], axis=1), r * 0.56, 'rope', bend=0.0, ghost=False)
    for y in (0, length):
        group.lathe([(r * np.cos(a), r * np.sin(a)) for a in np.radians(np.arange(-90, 91, 30))], (0, y, 0), m='rope', ghost=False)


def along_y(axis, ahead):
    """A rotation whose y axis runs along `axis`, with z as near to `ahead` as possible."""
    y = unit(axis)
    z = unit(ahead - y * (ahead @ y))
    return np.stack([np.cross(y, z), y, z], axis=1)


class CablePullThrough(Exercise):
    """Facing away from a low pulley. The cable draws the straight arms back against the body, so the hips carry the hands to and fro.

    Each half of the rope runs from the clip to the little-finger side of a fist, bends there and passes through it to the stopper.
    """

    id = 'cable-pull-through'
    clock = Rep('lower-first', ready=0.8, first=2.0, hold=0.2, second=2.0)
    first_view = 'side'
    views = {'back': {'azimuth': 148, 'polar': 78}}         # past the side of the machine, which stands right behind him
    include = [(0, 0.15, -1.18)]                             # room for the machine
    stance, toes = 0.25, 15
    hollow = 12                                 # the lower back keeps its arch once he leans, so the back stays flat
    reach = 1.05                                # from his ankles back to the pulley
    pull = 11.0                                 # what the cable weighs, in kilograms
    apart = 0.040                               # each rope from the midline, in the fists
    half = 0.25                                 # rope from the fist to the clip
    keys = [(0, 3, 10, -9), (0.15, 11, 11, -3), (0.3, 20, 13, 7), (0.6, 40, 19, 22), (1, 65, 25, 40)]      # progress, lean, knee bend, arms behind plumb
    defaults = dict(lean=0.0, knee=0.0, shift=0.0, arms=0.0, arch=0.0, haul=0.0)
    numbers = [('{lean:far}°', 'torso lean at the bottom'), ('{knee:far}°', 'knee bend at the bottom'), ('2 s', 'hips back'), ('2 s', 'hips forward')]
    show = {'squat-it': {'mark': ['lowerleg01.L']}, 'arm-pull': {'mark': ['lowerarm01.L']}, 'lean-back': {'mark': ['spine04']}}
    mistakes = {
        'squat-it': lambda u, t, ex: {key: v * smooth(u / 0.9) for key, v in dict(lean=-35, knee=53, shift=0.055, arms=-29).items()},
        'arm-pull': lambda u, t, ex: {'haul': smooth((t - 3.1) / 0.9) * (1 - smooth((t - 4.35) / 0.65))},
        'lean-back': lambda u, t, ex: {key: v * ex.at_top(t) for key, v in dict(lean=-13, arch=22, knee=8, shift=0.06, arms=-25).items()},
    }
    guides = [
        {'t': 'line', 'a': [0.25, 0.01, 0], 'b': [0.25, 1.2, 0], 'view': 'side'},
        {'t': 'bones', 'ids': ['root', 'spine04', 'spine03', 'spine02', 'spine01', 'neck01'], 'view': 'side', 'fault': ['lean-back']},
        {'t': 'bones', 'ids': ['foot.*', 'lowerleg01.*', 'upperleg01.*'], 'view': 'side', 'fault': ['squat-it']},
        {'t': 'bones', 'ids': ['upperarm01.*', 'lowerarm01.*', 'wrist.*'], 'view': 'side', 'take': 'arm-pull', 'fault': ['arm-pull']},
        {'t': 'bones', 'ids': ['upperarm01.*', 'lowerarm01.*', 'wrist.*'], 'view': 'front', 'both': 1, 'fault': ['arm-pull']},
        {'t': 'tag', 'at': 'spine02', 'text': 'Back {lean}°', 'view': 'side', 'side': -1, 'wrong': {'lean-back': 'Leaning back', 'arm-pull': 'Arms pulling'}},
        {'t': 'tag', 'at': 'lowerleg01.*', 'text': 'Knee {knee}°', 'view': 'side', 'side': 1, 'wrong': {'squat-it': 'Knees bend too much'}},
        {'t': 'tag', 'at': {'bone': 'lowerarm01.*', 'p': [0.16, 0, 0], 'world': 1}, 'text': 'Arms straight', 'view': 'front', 'tone': 'brass',
         'wrong': {'arm-pull': 'Arms pulling'}},
    ]

    def at_top(self, t):
        """1 while he stands at the top, which is where the loop starts and ends, and 0 for the rest of it."""
        end = self.clock.duration
        return smooth((t - end + 1.1) / 0.9) if t > end / 2 else 1 - smooth((t - 0.4) / 0.8)

    def setup(self, b):
        g = self.gear = Gear()
        self.tower = tower(g, (0, 0, -self.reach - 0.13), FORWARD, 0.17, 2.06)
        clip = g.group('clip')
        ring(clip, (0, 0.014, 0), r=0.024)
        clip.lathe([(0.0028, 0), (0.0065, 0.002), (0.0065, 0.020), (0.0028, 0.024)], (0, 0.044, 0), m='chrome', ghost=False)
        g.cable(self.tower['out'], ('clip', (0, 0.05, 0)))
        stopper = [(0.001, 0), (0.017, 0.001), (0.023, 0.008), (0.0245, 0.018), (0.023, 0.027), (0.017, 0.033), (0.001, 0.034)]
        for s, _ in SIDES:
            strand(g.group(f'rope{s}'), self.half)
            fist = g.group(f'fist{s}')                        # y runs from the little finger to the thumb and the stopper
            strand(fist, 0.108)
            fist.lathe(stopper, (0, 0.100, 0), m='rubber', ghost=False)
        k, z, rows = Values(self.defaults), 0.0, []
        for u, lean, knee, back in self.keys:
            z = self.balanced(b, u, lean, knee, back, z, k)
            rows.append((lean, knee, z, back))
        self.path = PchipInterpolator([key[0] for key in self.keys], np.array(rows))
        self.rest = {'stack': 0.0}
        far = self.pose(b, 1.0, 0.0, k)['clip'][0]
        self.rest['stack'] = np.linalg.norm(far - self.tower['out']) - 0.035

    def balanced(self, b, u, lean, knee, back, z, k):
        """The hips' place front to back. The cable tips him backwards, so he leans into it with his weight near the heels."""
        def build(at):
            self.body(b, u, lean, knee, at, k)
            for s, sign in SIDES:
                grip, _, _ = self.straight_arm(b, s, sign, back)
            line = self.tower['out'] - grip * [0, 1, 1]
            # A slanted pull counts like its downward share acting where its line meets the floor.
            return at, [(-self.pull * unit(line)[1], grip - line * grip[1] / line[1])]
        return b.balance(build, z, over=-0.015, rounds=10)

    def body(self, b, u, lean, knee, z, k):
        feet = {s: b.foot(s, self.stance, 0, toes=self.toes) for s, _ in SIDES}
        brace = self.hollow * min(abs(lean) / 30, 1)
        b.stand(feet, rx(lean + 0.6 * brace + 0.4 * k.arch), rx(lean - 0.4 * brace - 0.6 * k.arch), head=rx(0.8 * lean - 2 - 0.2 * k.arch), knee=knee, z=z)
        for s, sign in SIDES:                                  # knees out over the toes, which makes room for the hands
            b.leg_to(s, feet[s], knee=axis_angle(UP, sign * 24 * min(knee / 25, 1)) @ feet[s]['ahead'])
        b.blades(retract=mix(-4, -12, u), raise_=-4 + 15 * k.haul)

    def straight_arm(self, b, s, sign, back, soft=4.0):
        """A straight arm drawn back by the cable, `back` degrees behind plumb, with its fist beside the other one."""
        a, inward = np.radians(back), 0.2
        for _ in range(6):
            fore = unit([-sign * inward, -np.cos(a), -np.sin(a)])
            wrist = b.stretched(s, fore, soft)
            along, palm, slant = self.fist(sign, wrist, fore)
            grip = wrist + along * b.HAND + palm * (b.PALM + ROPE)
            inward += (abs(grip[0]) - self.apart) / (b.upper + b.fore + b.HAND)
        return self.grasp(b, s, sign, wrist, along, palm, slant, np.array([0, np.sin(a), -np.cos(a)]))

    def bent_arm(self, b, s, sign, grip, pole):
        """The same fist brought to a place by a bent arm."""
        shoulder = b.position(f'upperarm01.{s}')
        fore = unit(grip - shoulder)
        for _ in range(8):
            along, palm, slant = self.fist(sign, grip, fore)
            wrist = grip - along * b.HAND - palm * (b.PALM + ROPE)
            elbow = two_bone(shoulder, wrist, b.upper, b.fore, pole)
            shoulder, fore = b.blade(s, unit(elbow - shoulder)), unit(wrist - elbow)
        return self.grasp(b, s, sign, wrist, along, palm, slant, pole)

    def fist(self, sign, wrist, fore):
        """How a hand holds the rope: the palms face each other and the cable pulls the rope out past the little finger.

        The hand tips after it as far as a wrist likes, the rope lies slanted across the palm, and it bends the rest of the way.
        """
        palm = unit(-LEFT * sign + fore * (LEFT * sign @ fore))
        thumb, away = np.cross(palm, fore) * sign, unit(self.tower['out'] - wrist)
        gap = np.degrees(np.arctan2(away @ fore, -away @ thumb))
        tip = np.radians(np.clip(gap * 0.27, 0, 20))
        return fore * np.cos(tip) + thumb * np.sin(tip), palm, float(np.clip(gap * 0.35, 0, 27))

    def grasp(self, b, s, sign, wrist, along, palm, slant, pole):
        """Set the arm and close the hand. Returns the middle of the grip, the rope's direction towards the thumb, and the palm's."""
        b.reach(s, wrist, b.hand_rotation(s, along, palm), pole)
        grip = wrist + along * b.HAND + palm * (b.PALM + ROPE)
        across = lambda a: np.cross(palm, along) * sign * np.cos(np.radians(a)) - along * np.sin(np.radians(a))  # noqa: E731
        ends = []                            # solve the fingers at both ends of the slant and blend, so they never jump between two solutions
        for a in (0, 27):
            b.wrap(s, grip, across(a), ROPE)
            ends.append([b.r(f'{n}.{s}').copy() for n in FINGERS])
        for n, p, q in zip(FINGERS, *ends):
            b.set(f'{n}.{s}', blend(p, q, slant / 27))
        return grip, across(slant), palm

    def pose(self, b, u, t, k):
        lean, knee, hips, back = self.path(u)
        self.body(b, u, lean + k.lean, knee + k.knee, hips + k.shift, k)
        places, ends, out = {}, [], self.tower['out']
        for s, sign in SIDES:
            grip, axis, palm = self.straight_arm(b, s, sign, back + k.arms)
            if k.haul:
                belly = b.position('spine03') + b.chest @ np.array([sign * 0.055, -0.035, 0.27])
                over = b.chest @ FORWARD * 0.10 * np.sin(np.pi * k.haul)                 # forward round the hips, then up
                grip, axis, palm = self.bent_arm(b, s, sign, mix(grip, belly, k.haul) + over, b.chest @ unit([sign * 0.7, -0.2, -0.8]))
            ends.append(grip - axis * 0.046)
            places[f'fist{s}'] = (ends[-1], along_y(axis, palm))
        low = (ends[0] + ends[1]) / 2
        clip = low + unit(out - low) * np.sqrt(self.half ** 2 - ends[0][0] ** 2)
        for (s, _), end in zip(SIDES, ends):
            places[f'rope{s}'] = (end, along_y(clip - end, FORWARD))
        places['clip'] = (clip, pointing(clip, out))
        return {**places, **self.pulled(self.tower, clip)}

    def measure(self, b, u, t):
        return {'lean': b.lean(), 'knee': b.knee_angle('L'), 'hip': b.hip_angle('L')}
