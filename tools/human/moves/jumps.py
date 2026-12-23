"""Jumps: skipping, burpees and box jumps. Feet and hands stay where they touch the ground, and in the air the balance point falls freely."""
import numpy as np
from scipy.interpolate import BPoly, CubicHermiteSpline, CubicSpline, PchipInterpolator
from scipy.optimize import fsolve

from body import SIDES, UP, mix, smooth
from gear import Gear
from rig import axis_angle, blend, rx, two_bone, unit
from studio import Cycle, Exercise

FALL = 9.81
STEP = 0.002        # a moment just before or after contact, for reading how fast the joints turn


def course(*keys, loop=None):
    """A smooth curve through (time, value) points that levels off at each peak; a third entry sets the slope there. `loop` makes it repeat."""
    if loop:
        keys = [(t + n * loop, *rest) for n in (-1, 0, 1) for t, *rest in keys]
    t, v = [key[0] for key in keys], np.array([key[1] for key in keys], float)
    slope = PchipInterpolator(t, v).derivative()(t)
    for i, key in enumerate(keys):
        if len(key) > 2:
            slope[i] = key[2]
    return CubicHermiteSpline(t, v, slope)


def zero(f, lo, hi, rounds=26):
    """Where a steadily rising or falling function crosses zero, or the nearer end if it does not."""
    rising = f(hi) > f(lo)
    for _ in range(rounds):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if (f(mid) > 0) == rising else (mid, hi)
    return (lo + hi) / 2


def bent(b, knee):
    """Hip to ankle distance for a knee bend."""
    return np.sqrt(b.thigh ** 2 + b.shank ** 2 + 2 * b.thigh * b.shank * np.cos(np.radians(knee)))


def at_hip(b, span):
    """Angle between the thigh and the straight line from hip to ankle."""
    return np.arccos(np.clip((span ** 2 + b.thigh ** 2 - b.shank ** 2) / (2 * b.thigh * span), -1, 1))


def place_leg(b, s, foot, splay):
    """Reach a foot placement with the knee in front of the line from hip to ankle, turned outwards by `splay` to stay over the toes."""
    line = unit(foot['ankle'] - b.position(f'upperleg01.{s}'))
    a = np.radians(splay)
    b.leg_to(s, foot, knee=np.array([foot['sign'] * np.sin(a), line[2] * np.cos(a), -line[1] * np.cos(a)]))


def read_leg(b, s, tilt, toe, yaw, splay, ankle=None):
    """A leg in numbers: thigh and knee as seen from the side, tilt of the foot and of its toes, how far out the ankle is, toes out, knee out.

    It is the leg as posed, or the one that would reach `ankle`.
    """
    ankle = b.position(f'foot.{s}') if ankle is None else ankle
    line = ankle - b.position(f'upperleg01.{s}')
    span = np.linalg.norm(line)
    knee = np.arccos(np.clip((span ** 2 - b.thigh ** 2 - b.shank ** 2) / (2 * b.thigh * b.shank), -1, 1))
    return np.array([np.degrees(np.arctan2(line[2], -line[1]) + at_hip(b, span)), np.degrees(knee), tilt, toe, abs(ankle[0]), yaw, splay])


def pose_leg(b, s, numbers):
    """The reverse of `read_leg`, for a leg in the air."""
    thigh, knee, tilt, toe, out, yaw, splay = numbers
    hip, span, flat = b.position(f'upperleg01.{s}'), bent(b, knee), b.foot(s, out, 0, toes=yaw)
    line, across, side = np.radians(thigh) - at_hip(b, span), flat['sign'] * out - hip[0], np.cross(UP, flat['ahead'])
    down = np.sqrt(span ** 2 - across ** 2)
    place_leg(b, s, {**flat, 'ankle': hip + np.array([across, -down * np.cos(line), down * np.sin(line)]),
                     'turn': axis_angle(side, tilt) @ flat['turn'], 'toe': axis_angle(side, toe) @ flat['toe']}, splay)


def arm_axes(swing, out):
    """For an arm swung forward and out by these angles, seen from the chest: along the upper arm, and the two ways its forearm can bend."""
    a, o = np.radians(swing), np.radians(out)
    upper, ahead = np.array([np.sin(o), -np.cos(a) * np.cos(o), np.sin(a) * np.cos(o)]), np.array([0, np.sin(a), np.cos(a)])
    return upper, ahead, np.cross(upper, ahead)


def read_arm(b, s):
    """A posed arm in numbers: swung forward and out from hanging, forearm turned inwards, elbow bend."""
    shoulder, elbow, wrist = (b.position(f'{name}.{s}') for name in ('upperarm01', 'lowerarm01', 'wrist'))
    upper, fore = (b.chest.T @ unit(v) * [1 if s == 'L' else -1, 1, 1] for v in (elbow - shoulder, wrist - elbow))
    swing, out = np.degrees(np.arctan2(upper[2], -upper[1])), np.degrees(np.arcsin(upper[0]))
    _, ahead, inward = arm_axes(swing, out)
    return np.array([swing, out, np.degrees(np.arctan2(fore @ inward, fore @ ahead)), b.elbow_angle(s)])


def pose_arm(b, s, numbers, turn, hand=None, held=0.0):
    """The reverse of `read_arm`, for a free arm. `turn` is 0 with the thumb forward; `held` eases the hand into the orientation `hand`."""
    swing, out, twist, elbow = numbers
    upper, ahead, inward = arm_axes(swing, out)
    side, a = np.array([1 if s == 'L' else -1, 1, 1]), np.radians(twist)
    toward = b.chest @ ((ahead * np.cos(a) + inward * np.sin(a)) * side)
    b.bend(s, b.chest @ (upper * side), toward, elbow, turn=turn, grip=False)
    if held:
        b.reach(s, b.position(f'wrist.{s}'), blend(b.r(f'wrist.{s}'), hand, held), -toward)


class Jump(Exercise):
    """Shared by all three. Subclasses give `body`: the trunk and arms at a moment, with the hips at a given place."""

    planted = ()
    splay = 8.0

    def crouch(self, b, t, k, knee, heel, z, spot=(0.0, 0.0)):
        """Both feet planted with this knee bend and heel lift, hips at z. `spot` is the floor's height and where the ankles stand.

        Returns the balance point: its height and how far forward it is.
        """
        feet = {s: b.foot(s, self.wide, spot[1], toes=self.toes, heel=heel, y=spot[0]) for s, _ in SIDES}
        ankle = feet['L']['ankle']
        rise = np.sqrt(max(bent(b, knee) ** 2 - (ankle[0] - b['upperleg01.L'][0]) ** 2 - (z - ankle[2]) ** 2, 1e-4))
        self.body(b, t, (0, ankle[1] + rise, z), k)
        for s, _ in SIDES:
            place_leg(b, s, feet[s], self.splay)
        return b.centre_of_mass()[1:]

    def height(self, b, t, k, knee, heel, over, spot=(0.0, 0.0)):
        """How high the balance point is in this crouch once it sits `over` that far forward."""
        z = fsolve(lambda z: (self.crouch(b, t, k, knee, heel, z[0], spot)[1] - over) * 100, over - 0.02)[0]
        return self.crouch(b, t, k, knee, heel, z, spot)[0]

    def settle(self, b, t, k, point, heel, spot=(0.0, 0.0)):
        """Feet planted: bend the knees and shift the hips until the balance point is at `point`. heel(knee) is the lift that goes with a bend."""
        key = round(float(t), 5), *k.values()
        if key not in self.solved:
            knee = 2 * np.degrees(np.arccos(np.clip((point[0] - spot[0] - 0.2) / 0.85, 0.2, 0.99)))
            guess = knee, point[1] - 0.02 - 0.24 * smooth(knee / 120)
            knee, z = fsolve(lambda x: (self.crouch(b, t, k, abs(x[0]), heel(abs(x[0])), x[1], spot) - point) * 100, guess, xtol=1e-7)
            self.solved[key] = abs(knee), z
        knee, z = self.solved[key]
        self.crouch(b, t, k, knee, heel(knee), z, spot)
        return read_leg(b, 'L', heel(knee), 0, self.toes, self.splay)

    @staticmethod
    def through_air(off, on, start, end, *middle, fastest=600):
        """Leg numbers from take-off to touchdown, at the speed the joints already have at both ends. start and end read them on the ground."""
        a, z = start(off), end(on)
        leave, meet = (np.clip(gap / STEP, -fastest, fastest) for gap in (a - start(off - STEP), end(on + STEP) - z))
        return CubicSpline([off, *[t for t, _ in middle], on], [a, *[row for _, row in middle], z], bc_type=((1, leave), (1, meet)))

    def fly(self, b, t, k, point, legs):
        """In the air: legs by their angles, everything carried by the balance point."""
        self.body(b, t, (0, 1, 0), k)
        for s, _ in SIDES:
            pose_leg(b, s, legs)
        b.shift(np.array([0, *point]) - b.centre_of_mass())


# ---------------------------------------------------------------- jump rope

GRIP = 0.0135


def skipping_handle(group):
    """A slim grip along y with the hand at the origin. The rope leaves from a brass collar at the top."""
    group.rod((0, -0.062, 0), (0, 0.092, 0), GRIP, 'rubber', round_=True, ghost=False)
    group.lathe([(0.001, 0.089), (0.0098, 0.089), (0.0098, 0.098), (0.0066, 0.104), (0.001, 0.1045)], (0, 0, 0), m='brass', ghost=False)


def aim_thumb(b, s, ways):
    """Point the three bones of the thumb along these directions."""
    hand, names = b.r(f'wrist.{s}'), [f'finger1-{i}.{s}' for i in (1, 2, 3)]
    ends = [b[names[1]], b[names[2]], b.tails[b.id[names[2]]]]
    for name, end, way in zip(names, ends, ways):
        bone = hand @ (end - b[name])
        turn = np.cross(bone, way)
        b.set(name, axis_angle(turn, np.degrees(np.arctan2(np.linalg.norm(turn), bone @ way))) @ hand)


def lay_thumb(b, s, point, frame):
    """The thumb along the top of a handle, pointing to its end. `frame` holds the handle's axis (y) and where the palm faces (z)."""
    base, sign = b.position(f'finger1-1.{s}'), 1 if s == 'L' else -1
    first, second = (np.linalg.norm(b[f'finger1-{i + 1}.{s}'] - b[f'finger1-{i}.{s}']) for i in (1, 2))
    knuckle, end = (point + frame @ np.array(p) for p in ((-0.0160 * sign, 0.043, 0.0180), (-0.0040 * sign, 0.073, 0.0225)))
    middle = two_bone(base, knuckle, first, second, frame @ np.array([-0.7 * sign, 0.6, 0.0]))
    aim_thumb(b, s, (middle - base, knuckle - middle, end - knuckle))


class JumpRope(Jump):
    """Every hop starts at its lowest moment with the rope overhead. Half a turn later he is at the top and the rope is under his feet."""

    id = 'jump-rope'
    # Thirteen hops in 6 s is 130 a minute, 24 frames each. The captions' shares let each step of the guide stop on the right moment.
    clock = Cycle(('push', 'air', 'land'), 6 / 13, 13, spans=[n * 6 / 13 for n in (4.65, 3.83, 4.52)])
    fps = 52
    first_view = 'quarter'
    wide, toes, over = 0.082, 4, 0.095       # ankles from the midline, toes out, and how far ahead of them he balances
    tip = np.array([0, 0.104, 0])            # where the rope leaves the handle
    length, lead = 2.83, -0.03              # the rope, and how far it runs ahead so that it meets the feet and not the toes
    # touch, low, off: knee bend and heel lift at touchdown, at the lowest moment and at take-off.
    # fly: knee bend, foot tilt and how much the thighs come forward in the air. wild: arms swinging. jolt: how hard the landing jars him.
    defaults = dict(hops=13, air=0.21, touch=(20, 22), low=(45, 1.5), off=(14, 19), fly=(19, 22, 0.5), wild=0.0, jolt=0.0)
    mistakes = {
        'high': lambda u, t, ex: dict(hops=10, air=0.35, low=(60, 0), off=(12, 24), fly=(70, 66, 0.08)),
        'arms': lambda u, t, ex: dict(wild=1.0),
        'stiff': lambda u, t, ex: dict(touch=(3, 0), low=(13, 0), off=(5, 22), fly=(8, 8, 0.5), jolt=1.0),
    }
    show = {'high': {'mark': ['foot.L'], 'at': 2.69}, 'arms': {'view': 'front', 'mark': ['wrist.L', 'wrist.R']}, 'stiff': {'mark': ['lowerleg01.L']}}
    numbers = [('130', 'hops a minute'), ('{hop:max} cm', 'hop height'), ('{knee:max}°', 'deepest knee bend'), ('{elbow:max}°', 'elbow bend')]

    guides = [
        {'t': 'bones', 'ids': ['upperleg01.*', 'lowerleg01.*', 'foot.*'], 'view': 'side', 'fault': ['high', 'stiff']},
        {'t': 'tag', 'at': 'lowerleg01.*', 'text': 'Knee {knee}°', 'view': 'side', 'side': 1},
        {'t': 'tag', 'at': [0, 0.03, 0.2], 'text': 'Balls of the feet', 'view': 'side', 'side': 1, 'tone': 'brass',
         'wrong': {'high': 'Hopping too high', 'stiff': 'Flat feet slap down'}},
        {'t': 'bones', 'ids': ['upperarm01.*', 'lowerarm01.*', 'wrist.*'], 'view': 'front', 'both': 1, 'fault': ['arms']},
        {'t': 'tag', 'at': 'lowerarm01.*', 'text': 'Elbows in close', 'view': 'front', 'tone': 'brass', 'wrong': {'arms': 'Arms swing wide'}},
    ]

    def setup(self, b):
        g = self.gear = Gear()
        for s, _ in SIDES:
            skipping_handle(g.group(f'handle{s}'))
        self.plans, self.solved, self.before = {}, {}, 0.0
        g.ropes.append({'a': ['handleL', self.tip.tolist()], 'b': ['handleR', self.tip.tolist()], 'length': self.length, 'spin': 'turns', 'floor': 0.005, 'r': 0.0048})
        self.include = [(0, 2.12, 0.3), (0, 1.0, 1.35), (0, 1.0, -0.8), (0, 0, 0.3)]

    def body(self, b, p, hips, k, closed=False):
        """Trunk and arms at phase p. Returns where the handles are."""
        low = (1 + np.cos(2 * np.pi * p)) / 2             # 1 at the lowest moment
        jar = k.jolt * float(self.jar(p))
        b.trunk(hips, rx(2 + 5 * low + 3 * jar), rx(3 + 3 * low + 9 * jar), head=rx(1 + 1.5 * low + 21 * jar))
        b.blades(retract=2, raise_=-3 - low - 8 * jar + k.wild * (7 + 6 * np.cos(2 * np.pi * (p + 0.09))))
        return {f'handle{s}': self.arm(b, s, p, k, closed) for s, _ in SIDES}

    WILD = np.array([0.29, -0.208, 0.13])     # where a wildly swinging wrist circles, from the shoulder
    # Knee bend and heel lift through a stiff landing, from touchdown to take-off: the knees hardly give and the ankles do the push.
    LOCKED = course((0, (3, 0)), (0.2, (15, 0)), (0.5, (13, 0)), (1, (5, 22), (-20, 85)))
    # How its jolt runs up the body: touchdown is at phase -0.27.
    jar = course((-0.27, 0, 0), (-0.13, 1), (0.04, 0.25), (0.27, 0), loop=1)

    def arm(self, b, s, p, k, closed):
        """Elbow by the ribs, palm up, handle pointing out. The hand turns about the wrist so the handle's end circles just ahead of the rope."""
        a = 2 * np.pi * (0.41 + self.lead - p)
        ring = np.array([0, -np.cos(a), np.sin(a)])
        upper = b.way(s, np.tan(np.radians(mix(12, 40, k.wild))), -1, -0.18)
        shoulder = b.blade(s, upper)
        middle = mix(upper * b.upper + b.way(s, 0.62, -0.43, 0.64) * b.fore, b.way(s, *self.WILD) * np.linalg.norm(self.WILD), k.wild)
        wrist = shoulder + middle + ring * mix(0.008, 0.115, k.wild)
        fore = unit(wrist - two_bone(shoulder, wrist, b.upper, b.fore, upper))
        palm = b.way(s, -0.30, 0.85, 0.35)
        palm = unit(palm - fore * (palm @ fore))
        thumb = np.cross(palm, fore) * (1 if s == 'L' else -1)
        tilt, slant = np.radians(12), np.radians(30)
        along, thumb = fore * np.cos(tilt) - thumb * np.sin(tilt), thumb * np.cos(tilt) + fore * np.sin(tilt)
        axis = thumb * np.cos(slant) + along * np.sin(slant)
        reach = along * b.HAND + palm * (b.PALM + GRIP) + axis * self.tip[1]
        turn = axis_angle(np.cross(reach, ring), np.degrees(0.042 / np.linalg.norm(reach)))
        along, palm, axis = turn @ along, turn @ palm, turn @ axis
        b.reach(s, wrist, b.hand_rotation(s, along, palm), upper)
        point, frame = wrist + along * b.HAND + palm * (b.PALM + GRIP), np.stack([np.cross(axis, palm), axis, palm], axis=1)
        if closed:
            b.wrap(s, point, axis, GRIP)
            lay_thumb(b, s, point, frame)
        return point, frame

    def plan(self, b, k):
        """One hop of a take: how high the balance point is at each moment, and how the legs move in the air."""
        period = self.clock.duration / k.hops
        down = (period - k.air) / 2                       # he is on the floor this long before and after phase 0
        heights = [self.height(b, t / period, k, *legs, self.over) for t, legs in ((-down, k.touch), (0, k.low), (down, k.off))]
        up = (heights[0] - heights[2]) / k.air + FALL * k.air / 2
        landing = [heights[0], up - FALL * k.air, -FALL]
        # The floor pushes from touchdown to take-off; the last piece is a free fall.
        plan = dict(period=period, down=down, rise=BPoly.from_derivatives([-down, 0, down, period - down], [landing, [heights[1], 0], [heights[2], up, -FALL], landing]))
        start, end = lambda t: self.ground(b, t, plan, k), lambda t: self.ground(b, t - period, plan, k)
        middle = (start(down) + end(period - down)) / 2
        middle[:4] += [(k.fly[0] - middle[1]) * k.fly[2], k.fly[0] - middle[1], k.fly[1] - middle[2], 0.7 * k.fly[1]]
        plan['legs'] = self.through_air(down, period - down, start, end, (period / 2, middle), fastest=600 * (1 - k.jolt))      # stiff legs are held still
        return plan

    def ground(self, b, t, plan, k):
        """On the floor, t seconds from the lowest moment."""
        if k.jolt:
            knee, heel = self.LOCKED((t / plan['down'] + 1) / 2)
            self.height(b, t / plan['period'], k, knee, heel, self.over)
            return read_leg(b, 'L', heel, 0, self.toes, self.splay)
        knee, heel = k.touch if t < 0 else k.off
        return self.settle(b, t / plan['period'], k, (plan['rise'](t), self.over), lambda bend: max(mix(k.low[1], heel, (k.low[0] - bend) / (k.low[0] - knee)), 0))

    def pose(self, b, u, t, k):
        key = tuple(k.values())
        if key not in self.plans:
            self.plans[key] = self.plan(b, k)
        plan = self.plans[key]
        period, down = plan['period'], plan['down']
        turns = t / period
        self.spin, self.hops, t = 0.5 + self.lead - turns, k.hops, (turns + 1e-9) % 1 * period
        if down < t < period - down:
            self.fly(b, t / period, k, (plan['rise'](t), self.over), plan['legs'](t))
        else:
            self.ground(b, t - period * (t > down), plan, k)
        return {f'handle{s}': self.arm(b, s, t / period, k, True) for s, _ in SIDES}

    def measure(self, b, u, t):
        # The closing frame repeats the first pose, but by then the rope has gone all the way round.
        turns = self.spin if t or not self.before else self.spin - self.hops
        self.before = t
        hop = (b.position('toe3-1.L')[1] - b['toe3-1.L'][1]) * 100
        return {'turns': turns, 'knee': b.knee_angle('L'), 'elbow': b.elbow_angle('L'), 'wrist': b.wrist_bend('L'), 'hop': hop}


# ---------------------------------------------------------------- burpees

class Burpees(Jump):
    """Hands and feet take turns holding him up. The arms place the trunk while the hands are down, the balance point does when they are not."""

    id = 'burpees'
    clock = Cycle(('down', 'pushup', 'in', 'jump'), 4.8, spans=(1.25, 1.5, 0.5, 1.55))
    fps = 50
    first_view = 'quarter'
    views = {'front': {'azimuth': 0, 'polar': 74}, 'quarter': {'azimuth': 52, 'polar': 77}, 'side': {'azimuth': 90, 'polar': 86}, 'back': {'azimuth': 180, 'polar': 74}}
    limits = {'wrist': 100}                   # palms flat on the floor under the shoulders
    wide, toes, apart = 0.175, 10, 0.125      # feet from the midline in the squat, toes out, and feet from the midline in the plank
    spot = 0.0, 0.30                          # the floor, and where the ankles stand
    palm = np.array([0.27, -0.002, 0.597])    # under the middle of the left hand
    # When the hands land, the feet leave, the toes land, the chest is lowest, the arms are straight, the toes leave, the feet land, the hands
    # leave, the feet leave the floor for the jump, touch down again, and the knees bend most.
    HANDS, KICK, PLANK, LOW, TOP, TUCK, FEET, RISE, OFF, ON, SOFT = 0.62, 0.76, 1.12, 2.08, 2.75, 2.87, 3.19, 3.30, 3.78, 4.13, 4.37
    include = [(0.2, 2.53, 0.42), (-0.2, 2.53, 0.42)]      # the raised hands at the top of the jump
    defaults = dict(sag=0.0, heels=0.0, stiff=0.0)
    mistakes = {key: lambda u, t, ex, key=key: {key: 1.0} for key in ('sag', 'heels', 'stiff')}
    show = {'sag': {'mark': ['root']}, 'heels': {'mark': ['foot.L']}, 'stiff': {'mark': ['lowerleg01.L']}}
    numbers = [('4.8 s', 'per burpee'), ('{squat:max}°', 'knee bend in the squat'), ('{chest:min} cm', 'chest above the floor'), ('{line:max}°', 'hip bend in the plank')]
    LEGS = {'t': 'bones', 'ids': ['upperleg01.*', 'lowerleg01.*', 'foot.*'], 'view': 'side', 'fault': ['heels', 'stiff']}
    HEEL = {'t': 'tag', 'at': [0, 0.02, 0.23], 'text': 'Heels down', 'view': 'side', 'side': -1, 'tone': 'brass', 'wrong': {'heels': 'Heels off the floor'}}
    guides = [
        {**LEGS, 'to': KICK / 4.8}, {**LEGS, 'from': FEET / 4.8},
        {**HEEL, 'from': 0.09, 'to': KICK / 4.8}, {**HEEL, 'from': FEET / 4.8, 'to': 0.73},
        {'t': 'bones', 'ids': ['neck01', 'upperleg01.*', 'lowerleg01.*', 'foot.*'], 'view': 'side', 'from': PLANK / 4.8, 'to': TUCK / 4.8, 'fault': ['sag']},
        {'t': 'tag', 'at': {'bone': 'root', 'p': [0, 0.30, 0], 'world': 1}, 'text': 'One straight line', 'view': 'side', 'side': -1,
         'from': PLANK / 4.8, 'to': TUCK / 4.8, 'tone': 'brass', 'wrong': {'sag': 'Hips sagging'}},
        {'t': 'tag', 'at': 'lowerleg01.*', 'text': 'Knee {knee}°', 'view': 'side', 'side': 1, 'from': ON / 4.8, 'to': 0.97, 'wrong': {'stiff': 'Knees locked'}},
        {'t': 'bones', 'ids': ['upperarm01.*', 'lowerarm01.*', 'wrist.*'], 'view': 'front', 'both': 1},
        {'t': 'tag', 'at': [0.05, 0.98, 0.5], 'text': 'Hands under shoulders', 'view': 'front', 'from': HANDS / 4.8, 'to': RISE / 4.8, 'tone': 'brass'},
    ]

    def setup(self, b):
        self.gear = Gear()
        self.plans, self.solved, self.flat = {}, {}, {}
        b.trunk((0, 0.5, 0.1), rx(70), rx(72))
        for s, sign in SIDES:
            ahead = unit([sign * 0.06, 0, 1])
            wrist, hand = self.palm * [sign, 1, 1] - ahead * 0.062 + UP * 0.030, b.hand_rotation(s, ahead, -UP)
            b.reach(s, wrist, hand, self.elbow(s))
            fingers, inward = [], np.cross(ahead, UP) * sign
            for curl, spread in ((2.5, 6), (16, 3)):
                b.open(s, curl, spread)
                if spread == 6:
                    aim_thumb(b, s, [unit(ahead + inward * out - UP * 0.10) for out in (1.0, 0.64, 0.38)])
                fingers.append({n: hand.T @ b.r(n) for n in b.names if n.startswith('finger') and n.endswith(s)})
            self.flat[s] = wrist, hand, *fingers

    @staticmethod
    def elbow(s):
        """Where the elbows point with the hands on the floor: half back, half out."""
        return unit([0.72 if s == 'L' else -0.72, 0.15, -0.69])

    def lay_fingers(self, b, s, flat):
        """Fingers between relaxed (0) and spread flat on the floor (1)."""
        hand, (_, _, down, loose) = b.r(f'wrist.{s}'), self.flat[s]
        for n in down:
            b.set(n, hand @ blend(loose[n], down[n], flat))

    def over_hands(self, b, lean, elbow):
        """Where the shoulders are (height, forward) above planted hands, with the arms leaning this far ahead of upright."""
        wrist = self.flat['L'][0]
        reach = np.sqrt(b.upper ** 2 + b.fore ** 2 + 2 * b.upper * b.fore * np.cos(np.radians(elbow)) - (wrist[0] - 0.203) ** 2)
        return np.array([wrist[1] + reach * np.cos(np.radians(lean)), wrist[2] + reach * np.sin(np.radians(lean))])

    def on_hands(self, b, shoulder, bend, low=0.0):
        """Palms flat on the floor: the trunk hangs from shoulders at this point. bend: forward tilt of pelvis, chest and head."""
        b.trunk((0, 0.5, shoulder[1] - 0.5), *(rx(angle) for angle in bend), spread=(0.25, 0.5, 0.75, 0.95, 1.0))
        b.blades(retract=mix(-5, 14, low), raise_=-2)
        for i in range(5):
            for s, _ in SIDES[:1 if i < 4 else 2]:
                b.reach(s, *self.flat[s][:2], self.elbow(s))
            if i < 4:
                b.shift(np.array([0, *shoulder]) - b.position('upperarm01.L') * [0, 1, 1])
        for s, _ in SIDES:
            self.lay_fingers(b, s, 1)

    def body(self, b, t, hips, k):
        """Hands off the floor: trunk and arms at a moment, from the hands leaving to the next time they land."""
        plan = self.plans[tuple(k.values())]
        b.trunk(hips, *(rx(angle) for angle in plan['bend'](t)), spread=(0.25, 0.5, 0.75, 0.95, 1.0))
        b.blades(retract=0, raise_=float(plan['shrug'](t)))
        for s, _ in SIDES:
            pose_arm(b, s, plan['arms'](t), float(plan['turn'](t)))
            # The nearer the wrist is to the floor, the flatter the hand, so the fingertips always clear it.
            held = smooth(1 - (b.position(f'wrist.{s}')[1] - self.flat[s][0][1]) / 0.45)
            pose_arm(b, s, plan['arms'](t), float(plan['turn'](t)), self.flat[s][1], held)
            self.lay_fingers(b, s, held)

    @staticmethod
    def along(slope, arch=0.0):
        """Pelvis, chest and head of a body sloping up towards the head; `arch` lets the lower back sag and the head hang."""
        return np.array([90 - slope, 92 - slope - arch, 76 - slope + arch * 0.5])

    def plank(self, b, t, plan, slope=None):
        """Hands and toes down with the body sloping this much: the feet tilt on their toes until the legs are straight. Returns the bend at the hips."""
        slope = plan['slope'](t) if slope is None else slope
        self.on_hands(b, plan['shoulder'](t), self.along(slope, plan['arch'](t)), plan['low'](t))
        hip, foot = b.position('upperleg01.L'), lambda tilt: b.foot('L', self.apart, plan['far'], toes=0, heel=tilt)
        self.tilt = zero(lambda tilt: np.linalg.norm(foot(tilt)['ankle'] - hip) - bent(b, 2), 30, 120)
        for s, _ in SIDES:
            place_leg(b, s, b.foot(s, self.apart, plan['far'], toes=0, heel=self.tilt), 2)
        leg = foot(self.tilt)['ankle'] - hip
        self.fold = np.degrees(np.arctan2(leg[2], -leg[1]) + at_hip(b, bent(b, 2))) + 90 - slope
        return self.fold

    def planking(self, b, t, plan):
        self.plank(b, t, plan)
        return read_leg(b, 'L', self.tilt, 0, 0, 2)

    def squatting(self, b, t, plan):
        """Hands and feet both down, in the squat."""
        heel = float(plan['heel'](t))
        self.on_hands(b, plan['shoulder'](t), plan['bend'](t))
        for s, _ in SIDES:
            place_leg(b, s, b.foot(s, self.wide, self.spot[1], toes=self.toes, heel=heel), self.splay)
        return read_leg(b, 'L', heel, 0, self.toes, self.splay)

    def on_feet(self, b, t, plan, k):
        """Only the feet down: driving up to the jump, landing from it, standing, and sinking into the next squat."""
        if k.stiff and self.ON <= t <= self.clock.duration:        # locked legs hardly give; the trunk takes the jolt
            self.height(b, t, k, float(plan['give'](t)), 0, plan['ahead'](t), self.spot)
            return read_leg(b, 'L', 0, 0, self.toes, self.splay)
        if t <= self.OFF:
            heel = lambda knee: 22 * k.heels + (42 - 22 * k.heels) * max((72 - knee) / 66, 0) ** 2  # noqa: E731
        elif t < self.SOFT:
            heel = lambda knee: 26 * max((48 - knee) / 26, 0)  # noqa: E731
        else:
            heel = lambda knee: 22 * k.heels * smooth((knee - 60) / 50) * (t > self.clock.duration)  # noqa: E731
        return self.settle(b, t, k, (plan['rise'](t), plan['ahead'](t)), heel, self.spot)

    def plan(self, b, k):
        """Every curve of a take, worked out once. Each stage hands over at the speed the next one starts with."""
        H, K, P, L, T, U, F, R, O, N, S = self.HANDS, self.KICK, self.PLANK, self.LOW, self.TOP, self.TUCK, self.FEET, self.RISE, self.OFF, self.ON, self.SOFT
        end = self.clock.duration
        over = lambda lean, elbow: self.over_hands(b, lean, elbow)  # noqa: E731
        plan = self.plans[tuple(k.values())] = {}

        # The shoulders while the hands are down. With the heels up he rocks forward onto his hands.
        rock = 6 * k.heels
        deep = np.array([0.224 + 0.03 * k.sag, self.flat['L'][0][2] + 0.085])
        plan['shoulder'] = course(
            (H, over(6 + rock, 9)), (K, over(9, 6)), ((K + P) / 2, over(7, 5)), (P, over(2, 8)), (P + 0.09, over(1.5, 13)), (P + 0.24, over(2, 7)), (L, deep), (L + 0.07, deep),
            (T, over(2, 7)), (U, over(2.5, 8)), ((U + F) / 2, over(9, 7)), (F, over(8 + rock, 9)), (F + 0.06, over(6 + rock, 13)), (R, over(6 + rock, 12), 0))
        plan['low'] = course((P, 0), (P + 0.24, 0), (L, 1), (L + 0.07, 1), (T, 0), (U, 0))
        plan['arch'] = course(*((t, k.sag * arch) for t, arch in ((P, 0), (P + 0.28, 26), (L - 0.35, 22), (L, 13), (L + 0.34, 32), (T, 22), (U, 0))))
        plan['fold'] = course((P, 3), (P + 0.10, -2.5), (P + 0.25, 0), (T, 0), (U, 4))
        plan['heel'] = course((H, 22 * k.heels), (H + 0.03, 22 * k.heels), (K, 34), (F, mix(14, 24, k.heels)), (F + 0.07, 22 * k.heels), (R, 22 * k.heels))

        # The toes go where a straight body reaches the floor with the feet standing on them.
        def ankle(slope):
            self.on_hands(b, over(2, 5), self.along(slope))
            line = np.radians(slope - 90) - at_hip(b, bent(b, 2))
            return b.position('upperleg01.L') + bent(b, 2) * np.array([0, -np.cos(line), np.sin(line)])
        stood = b.foot('L', self.apart, 0, toes=0, heel=74)['ankle']
        plan['far'] = ankle(zero(lambda slope: ankle(slope)[1] - stood[1], 5, 40))[2] - stood[2]
        when = np.array([P, P + 0.05, P + 0.11, P + 0.18, *np.linspace(P + 0.25, L, 6), L + 0.07, *np.linspace(L + 0.15, T, 5), (T + U) / 2, U])
        plan['slope'] = CubicSpline(when, [zero(lambda slope: self.plank(b, t, plan, slope) - plan['fold'](t), -4, 32, 16) for t in when])  # noqa: B023
        ends = [(t, self.along(plan['slope'](t)), -np.ones(3) * plan['slope'](t, 1)) for t in (P, U)]

        squat = mix(np.array([45, 88, 52]), np.array([36, 78, 40]), k.heels)
        jolt = [(N + 0.09, (9, 21, 30)), (N + 0.24, (5, 9, 4))] if k.stiff else [(S, (21, 24, 10))]
        touch = mix(np.array([7, 8, 2]), np.array([1, 0, -4]), k.stiff)
        plan['bend'] = course(
            (0, (2, 2, 1)), (0.30, (34, 42, 22)), (H, squat), (K, (50, 90, 56)), ((K + P) / 2, (66, 92, 62)), *ends, ((U + F) / 2, (62, 96, 64)), (F, squat), (F + 0.07, squat),
            (R, squat), ((R + O) / 2, (30, 50, 20)), (O, (3, 3, -4)), ((O + N) / 2, (-1, -3, -6)), (N, touch), *jolt, loop=end)

        # Legs while the hands hold him up: shot back low over the floor, and pulled in again under raised hips.
        squatting, planking = lambda t: self.squatting(b, t, plan), lambda t: self.planking(b, t, plan)

        def swept(start, stop, *path):
            """The ankle's way through the air: share of the time, height, forward, tilt of the foot and of the toes, distance from the midline."""
            for share, high, z, tilt, toe, out in path:
                t = mix(start, stop, share)
                self.on_hands(b, plan['shoulder'](t), plan['bend'](t))
                yield t, read_leg(b, 'L', tilt, toe, 4, 4, np.array([out, high, z]))
        back = swept(K, P, (0.30, 0.25, 0.10, 58, 34, 0.16), (0.58, 0.295, -0.40, 98, 66, 0.14), (0.82, 0.275, -0.72, 94, 44, 0.13))
        plan['kick'] = self.through_air(K, P, squatting, planking, *back)
        forward = swept(U, F, (0.28, 0.265, -0.62, 100, 56, 0.13), (0.57, 0.28, -0.08, 80, 54, 0.15), (0.83, 0.19, 0.26, 30, 18, 0.17))
        plan['tuck'] = self.through_air(U, F, planking, squatting, *forward)

        # Arms from the moment the hands leave the floor until they land again, in the next round.
        def touching(t):
            self.squatting(b, t, plan)
            return np.array([*read_arm(b, 'L'), *b.centre_of_mass()[1:]])
        (gone, left), (here, meet) = ((touching(t), (touching(t + STEP) - touching(t)) / STEP) for t in (R, H))
        plan['arms'] = course(
            (R, gone[:4], left[:4]), (R + 0.20, (100, 8, 20, 25)), (O, (150, 8, 15, 20)), ((O + N) / 2, (172, 6, 10, 6)), (N, (140, 12, 10, 12)), (S, (58, 14, 20, 30)),
            (end, (4, 7, 12, 10)), (end + 0.25, (28, 8, 20, 14)), (end + 0.45, (66, 10, 35, 12)), (end + H, here[:4], meet[:4]))
        plan['turn'] = course((R, -60), (R + 0.25, -20), (O, 0), (end, 0), (end + 0.25, -20), (end + H - 0.1, -60), (end + H, -60))
        plan['shrug'] = course((R, -2), (O, 8), (N, 6), (S, -2 - 6 * k.stiff), (end, -2), (end + H, -2))

        # The balance point: pushed up by the legs, thrown, caught, and let down into the squat.
        z = self.spot[1] + 0.085
        plan['give'] = course((N, 4), (N + 0.04, 15), (N + 0.16, 12), (end, 4))
        off, on, soft, tall = (self.height(b, t, k, *crouch, self.spot)
                               for t, *crouch in ((O, 6, 42, z), (N, mix(22, 4, k.stiff), 26 * (1 - k.stiff), z), (S, 58, 0, z - 0.02), (end, 4, 0, z - 0.035)))
        up = (on - off) / (N - O) + FALL * (N - O) / 2
        stages = [gone[4], left[4]], [off, up, -FALL], [on, up - FALL * (N - O), -FALL], [soft, 0], [tall, 0, 0], [here[4], meet[4]]
        plan['rise'] = BPoly.from_derivatives([R, O, N, S, end, end + H], stages)
        plan['ahead'] = course((R, gone[5], left[5]), (O, z, 0), (N, z, 0), (S, z - 0.02), (end, z - 0.035), (end + H, here[5], meet[5]))
        grounded = lambda t: self.on_feet(b, t, plan, k)  # noqa: E731
        top = 1, 6, mix(36, 20, k.stiff), 26 * (1 - k.stiff), self.wide, self.toes, self.splay
        plan['jump'] = self.through_air(O, N, grounded, grounded, ((O + N) / 2, top), fastest=mix(300, 0, k.stiff))

    def pose(self, b, u, t, k):
        key = tuple(k.values())
        if key not in self.plans:
            self.plan(b, k)
        plan = self.plans[key]
        if t < self.HANDS:
            self.on_feet(b, t + self.clock.duration, plan, k)
        elif t <= self.KICK or self.FEET <= t <= self.RISE:
            self.squatting(b, t, plan)
        elif self.PLANK <= t <= self.TUCK:
            self.planking(b, t, plan)
        elif t < self.FEET:
            self.on_hands(b, plan['shoulder'](t), plan['bend'](t))
            for s, _ in SIDES:
                pose_leg(b, s, plan['kick' if t < self.PLANK else 'tuck'](t))
        elif self.OFF < t < self.ON:
            self.fly(b, t, k, (plan['rise'](t), plan['ahead'](t)), plan['jump'](t))
        else:
            self.on_feet(b, t, plan, k)
        return {}

    def measure(self, b, u, t):
        down, flat = abs(t - self.LOW) < 0.04, self.PLANK + 0.3 <= t <= self.TOP
        return {'knee': b.knee_angle('L'), 'elbow': b.elbow_angle('L'), 'squat': b.knee_angle('L') if abs(t - self.HANDS) < 0.011 else 0.0,
                'chest': -b.touch(b.front(), -UP) * 100 if down else 50.0, 'line': abs(self.fold) if flat else 0.0}
