"""Rows: the trunk holds still while the elbows travel back past the ribs."""
import numpy as np

from body import FORWARD, LEFT, SIDES, UP, UPRIGHT, mix, slerp_dir, smooth
from gear import Gear
from gym import PLATES, Placed, barbell, dumbbell, pulley, stack, v_handle
from moves.base import Hinge
from rig import align, rx, ry, unit
from studio import Exercise, Rep, Values

FRONT = ('root', 'spine05', 'spine04', 'spine03', 'spine02', 'spine01', 'clavicle.L', 'clavicle.R')


def front_skin(b, down, half=0.15):
    """The point of the chest or belly that stands out furthest, `down` metres below the shoulder joints along the trunk."""
    patch = b.region(f'front {half}', FRONT, lambda p, n: (n[:, 2] > 0.2) & (np.abs(p[:, 0]) < half))
    middle = (b.position('upperarm01.L') + b.position('upperarm01.R')) / 2
    local = (b.skinned(patch) - middle) @ b.chest
    return middle + b.chest @ np.array([0, -down, local[np.abs(local[:, 1] + down) < 0.018, 2].max()])


def reach_until(b, soft, grab, near=0.3, far=0.75, side='L'):
    """Move a handle away, `grab(x)` holding it x metres out, until `soft` degrees are left in the elbow."""
    for _ in range(14):
        x = (near + far) / 2
        grab(x)
        near, far = (x, far) if b.elbow_angle(side) > soft else (near, x)
    return x


def lay_thumb(b, s):
    """Rest the thumb of an open palm on the surface beside it, instead of pointing down into the padding."""
    along, palm = b.hand[s]
    outer = np.cross(palm, along) * (1 if s == 'L' else -1)
    for k, (a, p, r) in enumerate(((0.50, 0.22, 0.84), (0.78, 0.12, 0.61), (0.90, 0.08, 0.42)), 1):
        name = f'finger1-{k}.{s}'
        rest = (b[f'finger1-{k + 1}.{s}'] if k < 3 else b.tails[b.id[name]]) - b[name]
        b.set(name, b.r(f'wrist.{s}') @ align(rest, palm, a * along + p * palm + r * outer, palm))


class BentRow(Hinge):
    """Bent over and holding still while the arms row. `rise` stands up out of the hinge, `hump` lets the back go."""

    clock = Rep('lift-first', ready=0.8, first=1.2, hold=0.5, second=2.0)
    slope = 10.0                    # how far the straight arms angle back from vertical, which keeps the bar over the feet
    hinge = (65.0, 30.0)            # torso lean and knee bend
    risen = (42.0, 15.0)            # the same after jerking upright
    defaults = dict(rise=0.0, hump=0.0, squeeze=1.0, shrug=0.0)

    def body(self, b, lean, knee, z, k):
        feet = {s: b.foot(s, self.stance, 0, toes=self.toes) for s, _ in SIDES}
        pelvis, chest = rx(lean + 2 - 20 * k.hump), rx(lean - 3 + 22 * k.hump)
        b.stand(feet, pelvis, chest, head=rx(lean - 13 + 46 * k.hump), knee=knee, z=z)

    def blades(self, b, k, u=0.0):
        """Let out at the bottom, together at the top."""
        b.blades(retract=mix(-4, 14, smooth(u * 1.25) * k.squeeze) - 10 * k.hump, raise_=-3 + k.shrug)

    def lean_over(self, b, k):
        """The hinge for this moment, including any mistake."""
        lean, knee = (mix(a, c, k.rise) for a, c in zip(self.hinge, self.risen))
        self.body(b, lean, knee, mix(mix(self.z, self.risen_z, k.rise), self.hump_z, k.hump), k)

    def setup(self, b):
        self.gear = Gear()
        self.z, self.low = self.solve(b, *self.hinge)
        self.risen_z, _ = self.solve(b, *self.risen)
        self.hump_z, _ = self.solve(b, *self.hinge, k=Values({**self.defaults, 'hump': 1.0}))

    def solve(self, b, lean, knee, z=-0.2, k=None):
        """Balanced hip position for this hinge, and where the bar hangs."""
        k = k or Values(self.defaults)

        def build(at):
            self.body(b, lean, knee, at, k)
            bar = self.hang(b, k)
            return (at, bar), [(self.load, bar)]
        return b.balance(build, z, over=0.062, rounds=8)

    def hang(self, b, k):
        """Where the load hangs at arm's length, sloping back towards the shins. Rounding the back lets it drift forward."""
        self.blades(b, k)
        shoulder = b.blade('L', unit([0.2, -1, 0]))
        line = rx(self.slope * (1 - k.hump) + 2 * k.hump) @ -UP
        at = lambda x: shoulder * [0, 1, 1] + line * x  # noqa: E731
        return at(reach_until(b, 5.0, lambda x: self.grab(b, at(x), k, fingers=False)))


class BarbellRow(BentRow):
    id = 'barbell-row'
    stance, toes, grip = 0.15, 8, 0.335
    load = 60.0
    touch = 0.265                   # where the bar meets the lower ribs, below the shoulder joints
    include = [(0, 1.60, 0.36)]     # headroom for jerking upright
    defaults = {**BentRow.defaults, 'high': 0.0}
    numbers = [('{lean:max}°', 'forward lean'), ('{elbow:far}°', 'elbow bend'), ('60 cm', 'between hands'), ('2 s', 'lowering')]
    show = {'stand': {'mark': ['spine02'], 'at': 2.2}, 'round': {'mark': ['spine03']}, 'high': {'mark': ['lowerarm01.L']}}
    mistakes = {
        'stand': lambda u, t, ex: {'rise': smooth(u / 0.7)},
        'round': lambda u, t, ex: {'hump': smooth(t / 0.7) * (1 - smooth((t - 3.9) / 0.6))},
        'high': lambda u, t, ex: {'high': smooth(u / 0.9), 'shrug': 14 * smooth(u / 0.9)},
    }
    guides = [
        {'t': 'bones', 'ids': ['root', 'spine04', 'spine03', 'spine02', 'spine01', 'neck01'], 'view': 'side', 'fault': ['stand', 'round']},
        {'t': 'path', 'group': 'bar', 'view': 'side'},
        {'t': 'bones', 'ids': ['upperarm01.*', 'lowerarm01.*', 'wrist.*'], 'both': 1, 'fault': ['high']},
        {'t': 'tag', 'at': 'spine03', 'text': 'Torso {lean}°', 'view': 'side', 'side': -1, 'wrong': {'round': 'Back rounds'}},
        {'t': 'tag', 'at': {'group': 'bar', 'p': [0, 0, 0]}, 'text': 'Bar to your lower ribs', 'view': 'side', 'from': 0.6, 'tone': 'brass',
         'wrong': {'high': 'Bar too high', 'stand': 'Hips throw the bar'}},
    ]

    def setup(self, b):
        super().setup(b)
        barbell(self.gear.group('bar'), (20,))

    def grab(self, b, bar, k, fingers=True):
        for s, sign in SIDES:
            elbow = b.chest @ unit([sign * mix(0.6, 2.2, k.high), 0, -1])
            b.hold(s, bar + LEFT * sign * self.grip, LEFT, None, -FORWARD, elbow, wrist=-28 * k.high, fingers=fingers)

    def pose(self, b, u, t, k):
        self.lean_over(b, k)
        low = self.hang(b, k) if k.rise or k.hump else self.low
        self.blades(b, k, u)
        high = front_skin(b, self.touch - 0.15 * k.high) + b.chest @ FORWARD * 0.0145
        bar = np.array([0, mix(low[1], high[1], u), mix(low[2], high[2], smooth(u) * 0.5 + u * 0.5)])
        self.grab(b, bar, k)
        return {'bar': (bar, UPRIGHT)}

    def measure(self, b, u, t):
        return {'lean': b.lean(), 'elbow': b.elbow_angle('L'), 'knee': b.knee_angle('L')}


def landmine(g, bar, at):
    """A swivel bolted to the floor with a sleeve for the end of a bar. The bar group's origin is the swivel pin."""
    w = g.world
    y, z = at[1], at[2]
    w.box((0.42, 0.014, 0.34), (0, 0.007, z), None, 'iron', 0.006)
    w.lathe([(0, 0), (0.078, 0), (0.078, 0.012), (0.066, 0.022), (0, 0.022)], (0, 0.014, z), m='frame')
    for side in (1, -1):
        w.box((0.014, y + 0.01, 0.075), (side * 0.048, (y + 0.07) / 2, z), None, 'steel', 0.006)
        for end in (1, -1):
            w.rod((side * 0.17, 0.014, z + end * 0.13), (side * 0.17, 0.024, z + end * 0.13), 0.012, 'brass', sides=6)
    w.rod((-0.066, y, z), (0.066, y, z), 0.011, 'chrome')
    bar.rod((0, 0, -0.05), (0, 0, 0.26), 0.034, 'frame')


class TBarRow(BentRow):
    """One end of the bar turns in a floor swivel behind the lifter, so the handle travels on an arc."""

    id = 't-bar-row'
    stance, toes = 0.25, 10
    hinge, risen = (55.0, 30.0), (30.0, 10.0)
    load = 45.0
    slope = 3.0
    apart, along, above = 0.060, 1.66, 0.081        # where the grips sit: off the middle, from the pivot, and over the bar
    pin = 0.078                                     # height of the swivel
    gap = 0.055                                     # hands to belly at the top
    include = [(0, 1.69, 0.25)]                     # headroom for jerking upright
    defaults = {**BentRow.defaults, 'pull': 1.0}
    numbers = [('{lean:max}°', 'forward lean'), ('{elbow:far}°', 'elbow bend'), ('12 cm', 'between hands'), ('2 s', 'lowering')]
    show = {'stand': {'mark': ['spine02'], 'at': 2.2}, 'round': {'mark': ['spine03']}, 'short': {'mark': ['lowerarm01.L']}}
    mistakes = {
        'stand': lambda u, t, ex: {'rise': smooth(u / 0.7)},
        # Folded this far, the plates meet his chest before the handle reaches his belly.
        'round': lambda u, t, ex: {'hump': smooth(t / 0.7) * (1 - smooth((t - 3.9) / 0.6)), 'pull': 0.62},
        'short': lambda u, t, ex: {'pull': 0.5, 'squeeze': 0.0},
    }
    guides = [
        {'t': 'bones', 'ids': ['root', 'spine04', 'spine03', 'spine02', 'spine01', 'neck01'], 'view': 'side', 'fault': ['stand', 'round']},
        {'t': 'path', 'group': 'bar', 'p': [0, above, along], 'view': 'side'},
        {'t': 'bones', 'ids': ['upperarm01.*', 'lowerarm01.*', 'wrist.*'], 'both': 1, 'fault': ['short']},
        {'t': 'tag', 'at': 'spine05', 'text': 'Torso {lean}°', 'view': 'side', 'side': -1, 'wrong': {'round': 'Back rounds'}},
        {'t': 'tag', 'at': 'lowerarm01.*', 'text': 'Elbows past your ribs', 'view': 'side', 'side': -1, 'from': 0.6, 'tone': 'brass',
         'wrong': {'short': 'Elbows stop short', 'stand': 'Hips throw the bar'}},
    ]

    def setup(self, b):
        super().setup(b)
        bar, low = self.gear.group('bar'), self.low
        # The bar's angle that brings the grips to the hanging hands, then the place on the floor this needs.
        self.start_angle = np.degrees(np.arcsin((low[1] - self.pin) / np.hypot(self.along, self.above)) - np.arctan2(self.above, self.along))
        self.pivot = np.array([0, self.pin, low[2] - (rx(-self.start_angle) @ [0, self.above, self.along])[2]])
        landmine(self.gear, bar, self.pivot)
        bar.rod((0, 0, 0.0), (0, 0, 0.41), 0.025, 'chrome')
        bar.rod((0, 0, 0.41), (0, 0, 0.432), 0.034, 'chrome')
        bar.rod((0, 0, 0.432), (0, 0, 1.768), 0.0145, 'steel', ghost=False)
        bar.rod((0, 0, 1.768), (0, 0, 1.79), 0.034, 'chrome')
        bar.rod((0, 0, 1.79), (0, 0, 2.20), 0.025, 'chrome')
        r, thick = PLATES[10]
        for i in range(3):
            bar.plate((0, 0, 1.797 + thick / 2 + i * (thick + 0.002)), (0, 0, 1), r=r, t=thick, face=1 if i == 2 else None, text='10 KG' if i == 2 else None)
        bar.lathe([(0.026, 0), (0.037, 0.002), (0.038, 0.03), (0.026, 0.034)], (0, 0, 1.797 + 3 * (thick + 0.002)), (0, 0, 1), 'chrome')
        v_handle(Placed(bar, (0, self.above, self.along), rx(90)), self.apart)
        good = Values(self.defaults)
        self.lean_over(b, good)
        self.blades(b, good, 1.0)
        self.top_angle = self.meet(b)

    def grips(self, angle):
        return self.pivot + rx(-angle) @ [0, self.above, self.along]

    def grab(self, b, middle, k, angle=None, fingers=True):
        axis = rx(-(getattr(self, 'start_angle', 15.0) if angle is None else angle)) @ FORWARD
        for s, sign in SIDES:
            b.hold(s, middle + LEFT * sign * self.apart, axis, None, -LEFT * sign, b.chest @ unit([sign * 0.5, 0, -1]), fingers=fingers)

    def meet(self, b):
        """The bar's angle when the hands arrive in front of the belly."""
        low, high = self.start_angle, 60.0
        for _ in range(16):
            angle = (low + high) / 2
            middle = (b.position('upperarm01.L') + b.position('upperarm01.R')) / 2
            at = (self.grips(angle) - middle) @ b.chest
            skin = (front_skin(b, -at[1]) - middle) @ b.chest
            low, high = (angle, high) if at[2] > skin[2] + self.gap else (low, angle)
        return angle

    def pose(self, b, u, t, k):
        self.lean_over(b, k)
        self.blades(b, k, u)
        top = self.top_angle if not (k.rise or k.hump) else self.meet(b)
        angle = mix(self.start_angle, top, u * k.pull)
        self.grab(b, self.grips(angle), k, angle)
        return {'bar': (self.pivot, rx(-angle))}

    def measure(self, b, u, t):
        return {'lean': b.lean(), 'elbow': b.elbow_angle('L'), 'knee': b.knee_angle('L')}


def flat_bench(g, x=0.0, z=0.0, top=0.44, length=1.22, width=0.30):
    """A plain flat bench: one long pad on two legs."""
    w = g.world
    w.box((width, 0.07, length), (x, top - 0.035, z), None, 'pad', 0.026, ghost=False)
    w.box((width - 0.06, 0.02, length - 0.12), (x, top - 0.08, z), None, 'frame', 0.006)
    w.beam((x, 0.17, z - length * 0.36), (x, 0.17, z + length * 0.36), 0.05, 0.06)
    for end in (1, -1):
        at = z + end * length * 0.36
        w.beam((x, 0.05, at), (x, top - 0.085, at), 0.06, 0.06)
        w.beam((x - 0.20, 0.033, at), (x + 0.20, 0.033, at), 0.06, 0.05)
        for side in (1, -1):
            w.box((0.045, 0.058, 0.068), (x + side * 0.20, 0.03, at), None, 'rubber', 0.008)


class DumbbellRow(Exercise):
    """Left hand and knee on the bench, right foot on the floor, and only the right arm working."""

    id = 'dumbbell-row'
    clock = Rep('lift-first', ready=0.8, first=1.2, hold=0.5, second=2.0)
    views = {'front': {'azimuth': -8, 'polar': 80}, 'quarter': {'azimuth': -42, 'polar': 76}, 'side': {'azimuth': -90, 'polar': 84},
             'back': {'azimuth': 214, 'polar': 56}}
    planted = ('foot.R', 'wrist.L', 'lowerleg01.L')
    limits = {'wrist': 95}          # the supporting palm lies flat under a straight arm
    top, kg = 0.44, 24
    include = [(-0.02, 1.37, 0.64), (-0.42, 1.10, 0.35)]        # room for the twist and the flared elbow
    defaults = dict(twist=0.0, hump=0.0, armpit=0.0)
    numbers = [('{lean:max}°', 'forward lean'), ('{elbow:far}°', 'elbow bend'), ('2 s', 'lowering')]
    show = {'twist': {'view': 'front', 'mark': ['upperarm01.R']}, 'round': {'mark': ['spine03']}, 'armpit': {'mark': ['lowerarm01.R'], 'at': 2.2}}
    mistakes = {
        'twist': lambda u, t, ex: {'twist': smooth((u - 0.25) / 0.7)},
        'round': lambda u, t, ex: {'hump': smooth(t / 0.7) * (1 - smooth((t - 3.9) / 0.6))},
        'armpit': lambda u, t, ex: {'armpit': smooth(u / 0.9)},
    }
    guides = [
        {'t': 'bones', 'ids': ['root', 'spine04', 'spine03', 'spine02', 'spine01', 'neck01'], 'view': 'side', 'fault': ['round']},
        {'t': 'bones', 'ids': ['upperarm01.R', 'lowerarm01.R', 'wrist.R'], 'fault': ['armpit']},
        {'t': 'bones', 'ids': [{'bone': 'spine01', 'p': [side * 0.25, 0.15, 0.02]} for side in (-1, 1)], 'view': 'front', 'fault': ['twist']},
        {'t': 'path', 'group': 'bell', 'view': 'side'},
        {'t': 'tag', 'at': 'spine04', 'text': 'Torso {lean}°', 'view': 'side', 'side': -1, 'wrong': {'round': 'Back rounds'}},
        {'t': 'tag', 'at': 'lowerarm01.R', 'text': 'Elbow to your hip', 'view': 'side', 'side': -1, 'from': 0.6, 'tone': 'brass',
         'wrong': {'armpit': 'Elbow flares up'}},
        # The viewer mirrors this point for the right side, so it is the end of the line over the supporting shoulder.
        {'t': 'tag', 'at': {'bone': 'spine01', 'p': [-0.25, 0.15, 0.02]}, 'text': 'Chest level', 'view': 'front', 'from': 0.6, 'tone': 'brass',
         'wrong': {'twist': 'Chest turns'}},
    ]

    def setup(self, b):
        self.gear = Gear()
        dumbbell(self.gear.group('bell'), self.kg)
        good = Values(self.defaults)
        self.knee = None
        # Lower the chest until the supporting arm is all but straight with the hand under the shoulder.
        low, high = 60.0, 95.0
        for _ in range(14):
            self.lean = (low + high) / 2
            self.body(b, good)
            shoulder = b.blade('L', -UP)
            reach = np.linalg.norm(b.stretched('L', -UP, 7.0) - shoulder)
            low, high = (self.lean, high) if shoulder[1] - reach > self.top + 0.030 else (low, self.lean)
        self.body(b, good)
        self.knee = b.position('lowerleg01.L')
        self.palm = np.array([shoulder[0], self.top, shoulder[2] + 0.055])
        self.shoe = b.position('upperleg01.R') + np.array([-0.20, 0, -0.27])
        flat_bench(self.gear, (self.knee[0] + self.palm[0]) / 2, 0.13)

    def body(self, b, k):
        lean = self.lean - 5 * k.twist
        b.trunk((0, 1.0, 0), rx(lean + 2 - 17 * k.hump) @ ry(-10 * k.twist), rx(lean - 3 + 16 * k.hump) @ ry(-27 * k.twist),
                head=rx(lean - 12 + 36 * k.hump) @ ry(-12 * k.twist))
        # The knee stays where it is on the bench whatever the hips do.
        b.leg_by('L', flex=self.lean + 2, knee=91, ankle=-42, toes=-8, frame=rx(self.lean + 2))
        if self.knee is None:
            b.press_onto(((0, self.top, 0), UP, b.limb('upperleg02.L', 'lowerleg01.L')))
            b.shift([0, 0, -b.position('lowerleg01.L')[2]])
        else:
            b.shift(self.knee - b.position('lowerleg01.L'))
        b.bias = {'L': [-3 - 6 * k.hump, 6 * k.hump], 'R': [0, 0]}

    def pose(self, b, u, t, k):
        self.body(b, k)
        b.leg_to('R', b.foot('R', -self.shoe[0], self.shoe[2], toes=8, heel=20 * k.twist), track=0)
        b.flat('L', self.palm, unit([0.12, 0, 1]), UP, unit([0.5, 0, -1]))
        lay_thumb(b, 'L')
        b.bias['R'] = [mix(0, 5, smooth(u * 1.25)) - 6 * k.hump, 15 * k.armpit]
        # The elbow leads and the forearm hangs from it, trailing a little while it moves.
        end = b.way('R', np.sin(np.radians(14)), -np.cos(np.radians(36)), -np.sin(np.radians(36)))
        if k.twist:
            end = slerp_dir(end, unit([-0.52, 0.32, -0.66]), k.twist)       # the elbow swings out with the turning chest
        upper = slerp_dir(unit([-0.03, -1, -0.03]), end, u)
        fore = unit([0, -1, np.tan(np.radians(3 + 7 * np.sin(np.pi * u)))])
        if k.armpit:
            upper = slerp_dir(upper, b.way('R', 0.95, -0.12, -0.30), k.armpit)
            fore = slerp_dir(fore, unit([0.37, -0.88, 0.22]), k.armpit)
        bend = np.degrees(np.arccos(np.clip(upper @ fore, -1, 1)))
        point, _, frame = b.bend('R', upper, fore, bend, turn=0, wrist=(26 * k.armpit, 7), radius=0.0165)
        return {'bell': (point, frame)}

    def measure(self, b, u, t):
        return {'lean': b.lean(), 'elbow': b.elbow_angle('R')}


def cable_run(g, info, tower_z, low, r=0.046):
    """The cable goes up from the stack, over a top wheel and down to a low wheel. Returns the point where it leaves towards the lifter."""
    w = g.world
    low, top = np.array(low), np.array([0, info['top'][1] - 0.07, tower_z - r])
    for side in (1, -1):
        w.box((0.008, 0.15, 0.075), (side * 0.021, low[1] - 0.035, low[2]), None, 'steel', 0.003)
    w.beam(top, top + [0, 0.10, 0], 0.036, 0.04)
    pulley(w, low, LEFT)
    pulley(w, top, LEFT)
    g.cable(('stack', info['head']), top + [0, 0, r], top + [0, r, 0], top - [0, 0, r], low + [0, 0, r], low - [0, r * 0.7, -r * 0.7], low - [0, r, 0])
    return low + [0, -r * 0.88, -r * 0.48]


def row_station(g, seat, plates, pulley_at=(0, 0.25, 1.36), tower_z=1.56):
    """A long seat, two tilted foot plates and a low pulley in front of a weight stack. `plates` is (foot x, middle of a plate, tilt)."""
    w = g.world
    info = stack(g, (0, 0, tower_z), -FORWARD, 1.72)
    w.box((0.34, 0.075, 0.66), (0, seat - 0.0375, -0.05), None, 'pad', 0.028, ghost=False)
    w.beam((0, 0.11, -0.34), (0, 0.11, tower_z - 0.04), 0.08, 0.08)
    for z in (-0.32, 0.70):
        w.beam((-0.27, 0.03, z), (0.27, 0.03, z), 0.06, 0.05)
    for z in (-0.24, 0.12):
        w.beam((0, 0.14, z), (0, seat - 0.075, z), 0.07, 0.06)
    w.beam((0, seat - 0.09, -0.34), (0, seat - 0.09, 0.24), 0.09, 0.03)
    x, middle, tilt = plates
    lean = rx(tilt)
    for side in (1, -1):
        at = np.array([side * x, *middle])
        w.box((0.135, 0.29, 0.016), at, lean, 'iron', 0.006)
        for rib in range(5):
            w.box((0.11, 0.008, 0.005), at + lean @ [0, -0.10 + rib * 0.05, -0.008], lean, 'rubber', 0.002)
        w.beam(at + lean @ [0, -0.02, 0.022], (side * 0.03, 0.12, middle[1] + 0.15), 0.045, 0.045)
    info.update(out=cable_run(g, info, tower_z, pulley_at))
    return info


class SeatedCableRow(Exercise):
    """Sitting tall as a post: only the shoulder blades and arms move the handle."""

    id = 'seated-cable-row'
    clock = Rep('lift-first', ready=0.8, first=1.5, hold=0.5, second=2.5)
    views = {'quarter': {'azimuth': 48, 'polar': 78}, 'back': {'azimuth': 158, 'polar': 76}}
    # Room for the weight stack in front, for leaning back and for flared elbows.
    include = [(0, 1.25, 1.60), (0, 0.05, 1.60), (0, 1.2, -0.62), (0.58, 0.9, 0.05), (-0.58, 0.9, 0.05)]
    seat, apart = 0.42, 0.060
    feet = 0.15
    plate_tilt = 20.0
    aim = np.array([0, 0.41, 1.30])                     # straight arms point here, about 25 degrees below level
    defaults = dict(lean=0.0, fold=0.0, flare=0.0)
    numbers = [('{sweep:far}°', 'arm sweep'), ('{elbow:far}°', 'elbow bend'), ('{lean:max}°', 'torso lean'), ('2.5 s', 'letting it out')]
    show = {'lean': {'mark': ['spine01']}, 'round': {'mark': ['spine03']}, 'flare': {'view': 'back', 'mark': ['lowerarm01.L', 'lowerarm01.R']}}
    mistakes = {
        'lean': lambda u, t, ex: {'lean': mix(10 * smooth(t / 0.8) * (1 - smooth((t - 4.6) / 0.7)), -28, smooth(u * 1.1))},
        'round': lambda u, t, ex: {'fold': 1 - smooth(u / 0.6)},
        'flare': lambda u, t, ex: {'flare': smooth(u / 0.9)},
    }
    guides = [
        {'t': 'bones', 'ids': ['root', 'spine04', 'spine03', 'spine02', 'spine01', 'neck01'], 'view': 'side', 'fault': ['lean', 'round']},
        {'t': 'path', 'group': 'handle', 'view': 'side'},
        {'t': 'bones', 'ids': ['upperarm01.*', 'lowerarm01.*', 'wrist.*'], 'both': 1, 'fault': ['flare']},
        {'t': 'tag', 'at': {'bone': 'root', 'p': [0, 0.78, 0.25], 'world': 1}, 'text': 'Torso {lean}°', 'view': 'side', 'wrong': {'round': 'Back folds'}},
        {'t': 'tag', 'at': {'group': 'handle', 'p': [0, 0.17, 0.12]}, 'text': 'Handle to your stomach', 'view': 'side', 'from': 0.8, 'tone': 'brass',
         'wrong': {'flare': 'Handle too high', 'lean': 'Body pulls the weight'}},
        {'t': 'tag', 'at': {'mid': ['upperarm01.*', 'lowerarm01.*']}, 'text': 'Elbows close', 'view': 'front', 'from': 0.5, 'tone': 'brass',
         'wrong': {'flare': 'Elbows flare'}},
    ]

    def setup(self, b):
        self.gear = Gear()
        good = Values(self.defaults)
        self.body(b, good)
        # Soles flat on the tilted plates with the knees bent 30 degrees.
        hip = b.position('upperleg01.L')
        reach = np.sqrt(b.thigh ** 2 + b.shank ** 2 + 2 * b.thigh * b.shank * np.cos(np.radians(30)))
        height = 0.285
        self.ankle = np.array([self.feet, height, hip[2] + np.sqrt(reach ** 2 - (hip[1] - height) ** 2 - (self.feet - hip[0]) ** 2)])
        sole = rx(self.plate_tilt - 90)
        middle = self.ankle + sole @ [0, -b.ANKLE - 0.008, 0.075]
        self.tower = row_station(self.gear, self.seat, (self.feet, middle[1:], self.plate_tilt))
        v_handle(self.gear.group('handle'), self.apart)
        self.gear.cable(self.tower['out'], ('handle', (0, 0, 0.165)))
        self.start(b)
        self.arm = self.ahead(b)

    def body(self, b, k):
        """Seated with the hips held in place. `fold` rounds the back over the legs, `lean` tips the whole trunk."""
        b.trunk((0, 0.6, -0.02), rx(k.lean * 0.9 + 2 + 5 * k.fold), rx(k.lean - 3 + 43 * k.fold), head=rx(k.lean * (0.35 if k.lean > 0 else 1.15) + 58 * k.fold))
        for s, _ in SIDES:
            b.leg_by(s, flex=88 + k.lean * 0.9, knee=30)
        b.settle()
        b.press_onto(((0, self.seat, 0), UP, b.seat()))

    def turn(self, handle):
        """The handle swivels on its ring: half in line with the cable, half level with the forearms."""
        z = unit(unit(self.tower['out'] - handle) + FORWARD)
        return np.stack([LEFT, np.cross(z, LEFT), z], axis=1)

    def grab(self, b, handle, k, fingers=True):
        turn = self.turn(handle)
        for s, sign in SIDES:
            elbow = b.chest @ unit([sign * mix(0.45, 2.4, k.flare), -0.2 + 0.4 * k.flare, -1])
            b.hold(s, handle + turn @ [sign * self.apart, 0, 0], turn @ UP, None, -LEFT * sign, elbow, wrist=-24 * k.flare, fingers=fingers)
        return turn

    def pose(self, b, u, t, k):
        self.body(b, k)
        sole = rx(self.plate_tilt - 90)
        for s, sign in SIDES:
            foot = b.foot(s, self.feet, 0, toes=4)
            foot = {**foot, 'ankle': self.ankle * [sign, 1, 1], 'turn': sole @ foot['turn'], 'toe': sole @ foot['toe']}
            b.leg_to(s, foot, knee=unit([sign * 0.10, 1, 0.1]))
        b.blades(retract=-3, raise_=-3)
        shoulder = b.blade('L', unit([-0.15, -0.4, 1])) * [0, 1, 1]
        line = unit(self.aim - shoulder)
        far = shoulder + line * reach_until(b, 5.0, lambda x: self.grab(b, shoulder + line * x, Values({**k, 'flare': 0.0}), fingers=False))
        b.blades(retract=mix(-3, 9, smooth(u * 1.5)), raise_=-3 - 3 * smooth(u * 1.5) + 18 * k.flare)
        near = front_skin(b, 0.285 - 0.13 * k.flare) + b.chest @ FORWARD * 0.062
        handle = mix(far, near, u)
        turn = self.grab(b, handle, k)
        return {'handle': (handle, turn), **self.pulled(self.tower, handle + turn @ [0, 0, 0.165])}

    @staticmethod
    def ahead(b):
        """How far the upper arm points in front of the trunk, in degrees."""
        upper = b.chest.T @ (b.position('lowerarm01.L') - b.position('upperarm01.L'))
        return np.degrees(np.arctan2(upper[2], -upper[1]))

    def measure(self, b, u, t):
        up = b.chest @ UP
        return {'elbow': b.elbow_angle('L'), 'sweep': self.arm - self.ahead(b), 'lean': abs(np.degrees(np.arctan2(up[2], up[1])) + 3)}


class SeatedRowMachine(Exercise):
    """Chest against a pad while two levers, welded to one axle under the foot rests, swing the handles back past the ribs."""

    id = 'seated-row-machine'
    clock = Rep('lift-first', ready=0.8, first=1.5, hold=0.5, second=2.5)
    views = {'quarter': {'azimuth': 52, 'polar': 78}, 'back': {'azimuth': 150, 'polar': 74}}
    include = [(0, 1.2, 1.18), (0, 1.2, -0.78)]     # room for the weight stack in front and for leaning back
    seat, axle = 0.52, 0.08
    ankle = np.array([0.155, 0.19, 0.49])
    tilt = 15.0                     # foot rests
    apart, arm_x, lean_in = 0.225, 0.325, 20.0      # grips and levers off the middle; grips lean forward on the levers to suit the wrists
    crank = 0.24
    defaults = dict(away=0.0, shrug=0.0, pull=-1.0, yank=0.0)
    numbers = [('{elbow:far}°', 'elbow bend'), ('{lean:max}°', 'torso lean'), ('2.5 s', 'letting it out')]
    show = {'leave': {'mark': ['spine01']}, 'shrug': {'view': 'back', 'mark': ['shoulder01.L', 'shoulder01.R']}, 'rush': {'mark': ['upperarm01.L']}}
    mistakes = {
        'leave': lambda u, t, ex: {'away': smooth((u - 0.30) / 0.6)},
        'shrug': lambda u, t, ex: {'shrug': smooth(u / 0.35)},
        # The weight snaps back in 0.6 s, drags the shoulders forward, and he gathers himself before the next pull.
        'rush': lambda u, t, ex: {'pull': u if t < 2.8 else 1 - min((t - 2.8) / 0.6, 1) ** 1.8, 'yank': smooth((t - 3.1) / 0.35) * (1 - smooth((t - 4.1) / 1.1))},
    }

    def setup(self, b):
        self.gear = Gear()
        good = Values(self.defaults)
        self.body(b, good, first=True)
        self.shoulders(b, good, 0.0)
        shoulder = b.blade('L', unit([0.03, -0.25, 1])) * [0, 1, 1]
        line = rx(15) @ FORWARD                                     # straight arms reach 15 degrees below level
        start = shoulder + line * reach_until(b, 5.0, lambda x: self.grab(b, shoulder + line * x, rx(13), good, fingers=False))
        self.body(b, good)
        self.shoulders(b, good, 1.0)
        chest = front_skin(b, 0.20)
        end = np.array([0, b.position('upperarm01.L')[1] - 0.245, chest[2] + 0.065])
        # The axle sits where both ends of the pull are equally far from it.
        high, low = start[1] - self.axle, end[1] - self.axle
        self.pivot = np.array([0, self.axle, (start[2] ** 2 - end[2] ** 2 + high ** 2 - low ** 2) / (2 * (start[2] - end[2]))])
        self.radius = np.hypot(high, start[2] - self.pivot[2])
        self.swing = [np.degrees(np.arctan2(p[2] - self.pivot[2], p[1] - self.axle)) for p in (start, end)]
        self.body(b, good)
        self.shoulders(b, good, 0.0)
        self.swing[0] = self.straight(b, good)
        self.build(chest)
        self.guides = [
            {'t': 'bones', 'ids': ['root', 'spine04', 'spine03', 'spine02', 'spine01', 'neck01'], 'view': 'side', 'fault': ['leave', 'rush']},
            {'t': 'path', 'group': 'lever', 'p': [self.apart, self.radius, 0], 'view': 'side'},
            {'t': 'bones', 'ids': ['upperarm01.*', 'lowerarm01.*', 'wrist.*'], 'both': 1, 'fault': ['shrug']},
            {'t': 'tag', 'at': {'bone': 'root', 'p': [0, 0.66, 0.36], 'world': 1}, 'text': 'Chest on the pad', 'view': 'side', 'tone': 'brass',
             'wrong': {'leave': 'Chest off the pad', 'rush': 'Dragged forward'}},
            {'t': 'tag', 'at': 'lowerarm01.*', 'text': 'Elbow {elbow}°', 'view': 'side', 'side': -1, 'from': 0.5, 'take': 'good'},
            {'t': 'tag', 'at': 'shoulder01.*', 'text': 'Shoulders low', 'view': 'front', 'from': 0.3, 'tone': 'brass',
             'wrong': {'shrug': 'Shoulders up'}},
        ]

    def build(self, chest):
        g = self.gear
        w, tower_z = g.world, 1.16
        info = stack(g, (0, 0, tower_z), -FORWARD, 1.62)
        z = self.pivot[2]
        # Base, seat on a telescoping post, and the chest pad on its own post between the knees.
        w.beam((0, 0.03, -0.30), (0, 0.03, tower_z), 0.08, 0.05)
        w.beam((-0.27, 0.03, -0.28), (0.27, 0.03, -0.28), 0.06, 0.05)
        w.beam((-0.39, 0.03, z), (0.39, 0.03, z), 0.07, 0.05)
        w.box((0.38, 0.08, 0.36), (0, self.seat - 0.04, -0.045), None, 'pad', 0.03, ghost=False)
        w.box((0.24, 0.018, 0.24), (0, self.seat - 0.088, -0.045), None, 'frame', 0.006)
        w.beam((0, 0.05, -0.05), (0, 0.27, -0.05), 0.08, 0.08)
        w.beam((0, 0.25, -0.05), (0, self.seat - 0.09, -0.05), 0.055, 0.055, m='chrome')
        face, post = chest[2] - 0.012, 0.36
        high = chest[1] + 0.040
        w.box((0.27, 0.32, 0.075), (0, high, face + 0.0375), None, 'pad', 0.03, ghost=False)     # solid: it sets this apart from a cable row
        w.box((0.17, 0.21, 0.014), (0, high, face + 0.081), None, 'frame', 0.005)
        w.beam((0, 0.05, post), (0, high + 0.05, post), 0.06, 0.07)
        w.beam((0, high, face + 0.085), (0, high, post + 0.085), 0.045, 0.045, m='chrome')
        w.beam((0, high, post - 0.052), (0, high, post + 0.052), 0.07, 0.07)
        for at, way in (((0.04, 0.23, -0.05), 1), ((0.035, high, post), 1)):
            w.rod(at, np.array(at) + [0.035 * way, 0, 0], 0.007, 'chrome')
            w.rod(np.array(at) + [0.030 * way, 0, 0], np.array(at) + [0.058 * way, 0, 0], 0.017, 'brass')
        # Foot rests over the axle, and a bearing at each end of it.
        sole = rx(-self.tilt)
        for side in (1, -1):
            at = self.ankle * [side, 1, 1] + sole @ [0, -0.091 - 0.009, 0.055]
            w.box((0.15, 0.018, 0.29), at, sole, 'iron', 0.006)
            for rib in range(5):
                w.box((0.12, 0.005, 0.010), at + sole @ [0, 0.009, -0.10 + rib * 0.05], sole, 'rubber', 0.002)
            w.beam(at + sole @ [0, -0.02, 0.10], (side * 0.03, 0.05, at[2] + 0.12), 0.04, 0.04)
            w.beam(at + sole @ [0, -0.02, -0.10], (side * 0.03, 0.04, at[2] - 0.10), 0.04, 0.03)
            w.box((0.05, 0.085, 0.10), (side * 0.275, 0.085, z), None, 'steel', 0.012)
        lever = g.group('lever')
        lever.rod((-0.36, 0, 0), (0.36, 0, 0), 0.016, 'chrome')
        lean = rx(self.lean_in)
        for side in (1, -1):
            # The arm ends below the hand, and the grip turns in and up from it so nothing hides the fingers.
            head = lambda x, y: np.array([side * x, self.radius, 0]) + lean @ [0, y, 0]  # noqa: E731,B023
            lever.rod((side * 0.293, 0, 0), (side * 0.357, 0, 0), 0.047, 'steel')
            lever.beam((side * self.arm_x, 0, 0), head(self.arm_x, -0.092), 0.044, 0.06, up=(0, 0, 1))
            lever.box((0.05, 0.05, 0.066), head(self.arm_x, -0.100), lean, 'steel', 0.008)
            lever.tube([head(self.arm_x, -0.100), head(self.apart, -0.100), head(self.apart, 0.078)], 0.0145, 'steel', bend=0.035)
            lever.rod(head(self.apart, -0.060), head(self.apart, 0.068), 0.0165, 'rubber')
            lever.rod(head(self.apart, 0.068), head(self.apart, 0.078), 0.022, 'chrome')
            lever.rod((side * 0.357, 0, 0), (side * 0.364, 0, 0), 0.020, 'brass')
        lever.beam((0, 0, 0), (0, self.crank + 0.012, 0), 0.018, 0.045, m='steel', up=(0, 0, 1))
        for part in lever.parts:
            part['g'] = False       # never see-through: the swinging arms are what this machine is, and they only cross his legs
        info.update(out=cable_run(g, info, tower_z, (0, 0.27, 0.98)))
        w.beam((0, 0.05, 0.99), (0, 0.17, 0.99), 0.05, 0.05)
        self.tower = info
        g.cable(info['out'], ('lever', (0, self.crank, 0)))

    def body(self, b, k, first=False):
        """Seated with the chest on the pad. `away` tips the trunk back off it, `yank` drags the upper back round."""
        tip = 18 * k.away
        # The pad stops the chest, so a yank bends the spine high up, over the pad, instead of all along.
        bend = np.array([0.2, 0.45, 0.7, 0.9, 1.0]) - np.array([0.2, 0.45, 0.7, 0.4, 0.0]) * smooth(2.5 * k.yank)
        b.trunk((0, 0.65, 0), rx(3 - tip * 0.55 + 4 * k.away - 8 * k.yank), rx(-2 - tip - 7 * k.away + 20 * k.yank), head=rx(-tip * 0.9 + 16 * k.yank), spread=bend)
        for s, _ in SIDES:
            b.leg_by(s, flex=92, knee=90)
        b.settle()
        if first:
            b.press_onto(((0, self.seat, 0), UP, b.seat()))
            self.root = b.root_position.copy()
        b.root_position = self.root.copy()

    def shoulders(self, b, k, u):
        b.blades(retract=mix(-2, 9, smooth(u * 1.5)) - 20 * k.yank, raise_=-3 - 3 * smooth(u * 1.5) + 23 * k.shrug)

    def grab(self, b, middle, turn, k, fingers=True):
        """Both hands on their grips. `middle` lies between them and `turn` is how the grips lean."""
        for s, sign in SIDES:
            elbow = b.chest @ unit([sign * mix(0.16, 2.6, k.shrug), mix(-0.14, 0.4, k.shrug), -1])
            b.hold(s, middle + LEFT * sign * self.apart, turn @ UP, None, -LEFT * sign, elbow, radius=0.0165, fingers=fingers)

    def at(self, angle):
        return self.pivot + rx(angle) @ [0, self.radius, 0]

    def straight(self, b, k):
        """The lever's angle when the arms are all but straight."""
        return reach_until(b, 5.0, lambda a: self.grab(b, self.at(a), rx(a + self.lean_in), k, fingers=False), -5, 20)

    def pose(self, b, u, t, k):
        u = k.pull if k.pull >= 0 else u
        self.body(b, k)
        for s, sign in SIDES:
            foot = b.foot(s, self.ankle[0], 0, toes=6, pitch=self.tilt)
            foot['ankle'] = self.ankle * [sign, 1, 1]
            b.leg_to(s, foot, knee=unit([sign * 0.10, 1, 0.5]))
        self.shoulders(b, k, u)
        angle = mix(self.straight(b, k) if k.yank else self.swing[0], self.swing[1], u)
        self.grab(b, self.at(angle), rx(angle + self.lean_in), k)
        return {'lever': (self.pivot, rx(angle)), **self.pulled(self.tower, self.pivot + rx(angle) @ [0, self.crank, 0])}

    def measure(self, b, u, t):
        up = b.chest @ UP
        return {'elbow': b.elbow_angle('L'), 'lean': abs(np.degrees(np.arctan2(up[2], up[1])) + 2)}
