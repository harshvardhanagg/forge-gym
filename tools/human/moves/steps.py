"""Walking lunges. The camera walks along: his hips stay in the middle of the picture and the floor moves back by exactly as much as he moves
forward, so a planted foot never slips on it."""
import numpy as np
from scipy.interpolate import BPoly, CubicSpline

from body import SIDES, UPRIGHT, mix, smooth
from gear import Gear
from gym import dumbbell
from moves.lunges import hang
from rig import rx, ry, rz
from studio import Cycle, Exercise


def joined(*moments):
    """A curve through (time, value, speed) moments without a jolt at any of them."""
    return BPoly.from_derivatives([t for t, *_ in moments], [[value, speed, 0] for _, value, speed in moments])


class Lane(Gear):
    """A rubber lane with a painted line every 45 cm. The lines ride back with the floor, slip under the edging at the far end and come out again
    in front. They are only markings, so they neither count towards the picture's frame nor as something to bump into."""

    wide, long, space = 1.0, 3.6, 0.45

    def __init__(self):
        super().__init__()
        w, end = self.world, self.long / 2
        w.box((self.wide, 0.012, self.long), (0, -0.004, 0), None, 'mat', 0.002, ghost=False)
        for side in (1, -1):
            w.box((0.014, 0.014, self.long), (side * (self.wide / 2 - 0.045), -0.004, 0), None, 'wood', 0.001, ghost=False)
            w.box((self.wide + 0.03, 0.022, 0.16), (0, -0.002, side * (end - 0.02)), None, 'rubber', 0.008, ghost=False)
        self.names = [f'line{i}' for i in range(round(self.long / self.space))]
        for name in self.names:
            self.group(name).box((self.wide - 0.104, 0.014, 0.014), (0, -0.004, 0), None, 'wood', 0.001, ghost=False)

    def lines(self, gone):
        """Where the lines are once the floor has moved back this far. Under the edging they drop out of sight for the trip to the front."""
        spots = (np.arange(len(self.names)) * self.space - gone) % self.long - self.long / 2
        return {name: (np.array([0, -0.02 if abs(z) > self.long / 2 - 0.07 else 0, z]), UPRIGHT) for name, z in zip(self.names, spots)}

    def solids(self, places, materials=None):
        return [part for part in super().solids(places, materials) if part[4] not in self.names]


class Walk(Cycle):
    """One lunge with each leg, timed from the touchdown of each front heel. The left one lands 0.6 s into the loop.

    Every caption can only appear once, so the first three follow the left leg's lunge and "switch" runs on through the same lunge on the right.
    """

    step, side = 0.6, 4.3           # touchdown of the left heel, and the time from there to the right one
    down, up = 2.0, 2.2             # reaches the bottom, and starts to rise
    # How deep he is, from 0 standing to 1 at the bottom
    deep = joined((0, 0.345, 0.85), (0.45, 0.60, 0.34), (1.4, 0.895, 0.27), (down, 1, 0), (up, 1, 0), (2.7, 0.65, -1.12), (3.48, 0, 0), (side, 0.345, 0.85))

    def __init__(self):
        super().__init__(('step', 'lower', 'drive', 'switch'), 2 * self.side, spans=(self.step, self.up, 1.1, 2 * self.side - self.step - self.up - 1.1))

    def since(self, t):
        """Time since the last touchdown, and which leg that put in front."""
        t = (t - self.step) % self.duration
        return t % self.side, 'L' if t < self.side else 'R'

    def u(self, t):
        return float(self.deep(self.since(t)[0]))

    def effort(self, t):
        return (0.45 + 0.55 * self.u(t)) if self.since(t)[0] > self.up else (0.35 + 0.40 * self.u(t))

    def breath(self, t):
        """In on the way down, out on the way up."""
        return 0.15 + 0.85 * self.u(t)

    def during(self, t, start, full, fade, end):
        """0 to 1 and back within each lunge, for faults that come and go with it."""
        since = self.since(t)[0]
        return float(smooth((since - start) / (full - start)) * (1 - smooth((since - fade) / (end - fade))))


class WalkingLunge(Exercise):
    """The hips' way forward was fitted so that his weight stays over a planted foot until he falls into the next step: a push off the back
    toes, an unhurried pass over the standing foot, then a long stride that the front leg catches."""

    id = 'walking-lunge'
    clock = Walk()
    fps = 30
    planted = ()                    # the feet ride back with the lane
    first_view = 'side'
    kg, apart, tall = 14, 0.105, 0.970      # dumbbell, each foot from the midline, height of the hips standing on one leg
    # land: hips from the front ankle at touchdown. shin, knee, heel: the front leg at the bottom.
    defaults = dict(stride=1.125, land=-0.56, shin=3.5, knee=101.0, heel=0.0, cave=0.0, tip=0.0)
    numbers = [('{knee:max}°', 'front knee bend'), ('85 cm', 'back toes to front heel'), ('{lean:far}°', 'torso lean'), ('2 s', 'lowering')]
    show = {'short': {'mark': ['lowerleg01.L']}, 'knee': {'view': 'front', 'mark': ['lowerleg01.L', 'lowerleg01.R']}, 'tip': {'mark': ['spine02']}}
    mistakes = {
        'short': lambda u, t, ex: dict(stride=0.675, land=-0.34, shin=40.0, knee=124.0, heel=9.0),
        'knee': lambda u, t, ex: {'cave': 0.075 * ex.clock.during(t, 0.05, 0.9, 2.6, 3.3)},
        'tip': lambda u, t, ex: {'tip': 31 * ex.clock.during(t, 0.0, 1.8, 2.7, 3.6)},
    }
    guides = [
        *[{'t': 'bones', 'ids': [f'upperleg01.{s}', f'lowerleg01.{s}', f'foot.{s}'], 'fault': ['short', 'knee']} for s, _ in SIDES],
        {'t': 'bones', 'ids': ['root', 'spine04', 'spine03', 'spine02', 'spine01', 'neck01'], 'view': 'side', 'fault': ['tip']},
        {'t': 'line', 'a': {'group': 'toes', 'p': [0, 0, 0]}, 'b': {'group': 'toes', 'p': [0, 0.62, 0]}, 'view': 'side', 'from': 0.5},
        {'t': 'tag', 'at': [0, 0.78, 0.34], 'text': 'Knee {knee}°', 'view': 'side', 'side': 1, 'from': 0.5, 'take': 'good'},
        {'t': 'tag', 'at': {'bone': 'spine02', 'p': [0, 0.08, -0.09], 'world': 1}, 'text': 'Torso {lean}°', 'view': 'side', 'side': -1,
         'wrong': {'tip': 'Chest tips forward', 'short': 'Knee past your toes'}},
        {'t': 'line', 'a': [apart, 0.01, -1.2], 'b': [apart, 0.01, 1.2], 'view': 'front', 'both': 1},
        {'t': 'tag', 'at': {'group': 'toes', 'p': [0.13, 0.75, 0]}, 'text': 'Knee over toes', 'view': 'front', 'from': 0.5, 'tone': 'brass',
         'wrong': {'knee': 'Knee caves in'}},
    ]

    # By the time since the front heel landed; `sway` is towards the front leg and `turn` brings its hip forward.
    lean = joined((0, 6, 6), (2.0, 10, 0), (2.2, 10, 0), (2.7, 16, 0), (3.7, 2.5, 0), (4.3, 6, 6))
    sway = joined((0, -0.031, 0.09), (2.0, 0.027, 0.01), (3.2, 0.062, 0), (4.3, 0.031, -0.09))
    turn = joined((0, 4, 2), (2.2, 4, 0), (3.45, 0, -4), (4.3, -4, -2))
    # By the time since a leg's own heel landed: how far the planted shoe is tipped (toes up, flat, then up on the ball), and the joints of
    # the swinging leg (thigh, knee, ankle) between leaving the floor and the next touchdown.
    roll = joined((0, -16, 60), (0.2, 0, 0), (3.72, 0, 0), (4.3, 42, 50), (6.3, 73, 0), (6.5, 73, 0), (7.1, 82, 20))
    off = 6.94
    air = ((7.35, -17, 58, -13), (7.75, 14, 66, -15), (8.15, 44, 53, -7))
    catch = -40, -60, 0             # how fast those joints move as the heel comes down

    def setup(self, b):
        self.gear = Lane()
        for s, _ in SIDES:
            dumbbell(self.gear.group(f'bell{s}'), self.kg)
        self.gear.group('toes').rod((0, -0.001, 0), (0, 0.001, 0), 0.001, 'iron')       # carries the guide lines, under the front shoe
        self.known, self.last = {}, 0.0

    # ---------------------------------------------------------------- the plan: everything measured from the front foot's ankle

    def walk(self, b, k):
        """How far the hips are ahead of the front ankle through one side, and how low they go."""
        key = k.stride, k.land, k.shin, k.knee, k.heel
        if key not in self.known:
            ankle, shin, thigh = b.foot('L', self.apart, 0, toes=3, heel=k.heel)['ankle'], np.radians(k.shin), np.radians(k.knee - k.shin)
            low, c = ankle[2] + b.shank * np.sin(shin) - b.thigh * np.sin(thigh), self.clock
            ahead = joined((0, k.land, k.stride), (0.36, low - 0.008, 0.035), (c.down, low, 0), (c.up, low, 0), (2.7, 0.65 * low, -1.37 * low), (3.1, 0.2 * low, -0.95 * low),
                           (3.6, 0.1 * k.stride, 0.38 * k.stride), (c.side, k.land + k.stride, k.stride))
            self.known[key] = ahead, ankle[1] + b.shank * np.cos(shin) + b.thigh * np.cos(thigh)
        return self.known[key]

    def hips(self, b, since, front, k):
        ahead, low = self.walk(b, k)
        return np.array([self.sway(since) * (1 if front == 'L' else -1), mix(self.tall, low, self.clock.deep(since)), ahead(since)])

    def shoe(self, b, s, q, k):
        """The shoe on the floor: heel first, then flat, then up on the ball with the toes flat. `q` is the time since its heel landed."""
        tip, side = float(self.roll(q)), self.clock.side
        heel = k.heel * smooth((self.clock.deep(q) - 0.5) / 0.45) if q < side else 0.0
        return b.foot(s, self.apart, 0 if q < side else -k.stride, toes=3, heel=max(tip, heel), pitch=max(-tip, 0), y=-0.004 * min(abs(tip) / 8, 1))

    def joints(self, b, q, k):
        """Thigh, knee and ankle of the planted left leg, seen from the side."""
        since, side = q % self.clock.side, self.clock.side
        line = self.shoe(b, 'L', q, k)['ankle'] - self.hips(b, since, 'L' if q < side else 'R', k) - [b['upperleg01.L'][0], 0, 0]
        span = np.linalg.norm(line)
        knee = np.arccos((span ** 2 - b.thigh ** 2 - b.shank ** 2) / (2 * b.thigh * b.shank))
        thigh = np.arctan2(line[2], -line[1]) + np.arcsin(b.shank * np.sin(knee) / span)
        return np.degrees([thigh, knee, knee - thigh]) - [0, 0, self.roll(q)]

    def swing(self, b, k):
        key = 'swing', k.stride, k.land, k.shin, k.knee, k.heel
        if key not in self.known:
            leaving, (times, *rows) = self.joints(b, self.off, k), zip(*self.air)
            speed = (leaving - self.joints(b, self.off - 0.004, k)) / 0.004
            angles = np.vstack([leaving, np.array(rows).T, self.joints(b, 0, k)])
            self.known[key] = CubicSpline([self.off, *times, self.clock.duration], angles, bc_type=((1, speed), (1, self.catch)))
        return self.known[key]

    def flying(self, b, s, q, k):
        """The leg swinging through to the next step. The toes straighten as they leave the floor."""
        sign, since = (1 if s == 'L' else -1), q - self.clock.side
        thigh, knee, ankle = np.radians(self.swing(b, k)(q))
        hip = self.hips(b, since, 'R' if s == 'L' else 'L', k) + [sign * b['upperleg01.L'][0], 0, 0]
        across = sign * (self.apart - 0.025 * np.sin(np.pi * (q - self.off) / (self.clock.duration - self.off)) ** 2) - hip[0]       # the feet pass close to each other
        span = np.sqrt(b.thigh ** 2 + b.shank ** 2 + 2 * b.thigh * b.shank * np.cos(knee))
        line, down = thigh - np.arcsin(b.shank * np.sin(knee) / span), np.sqrt(span ** 2 - across ** 2)
        tip, flat = np.degrees(knee - thigh - ankle), b.foot(s, self.apart, 0, toes=3)
        bent = self.roll(self.off) * (1 - smooth((q - self.off) / 0.35))
        return {**flat, 'ankle': hip + [across, -down * np.cos(line), down * np.sin(line)], 'turn': rx(tip) @ flat['turn'], 'toe': rx(tip - bent) @ flat['toe']}

    # ---------------------------------------------------------------- the picture: the hips stay at z = 0

    def pose(self, b, u, t, k):
        since, front = self.clock.since(t)
        sign, lean = (1 if front == 'L' else -1), float(self.lean(since)) + k.tip
        hips, turn, drop = self.hips(b, since, front, k), -sign * float(self.turn(since)), sign * 100 * k.cave
        here = np.array([0, 0, hips[2]])
        pelvis, chest = ry(turn) @ rz(drop) @ rx(lean * 0.7), rz(-0.3 * drop) @ rx(lean * 1.1 - 2 + 0.2 * k.tip)
        b.trunk(hips - here + [sign * 0.2 * k.cave, 0, -0.002 * k.tip], pelvis, chest, head=rx(lean * 0.35))
        b.blades(retract=6, raise_=-3)
        for s, _ in SIDES:
            q = since + (0 if s == front else self.clock.side)
            foot = self.shoe(b, s, q, k) if q < self.off else self.flying(b, s, q, k)
            b.leg_to(s, {**foot, 'ankle': foot['ankle'] - here}, track=k.cave if s == front else 0)
        places = {**hang(b, out=10.5), 'toes': (b.foot(front, self.apart, 0.2, y=-b.ANKLE + 0.002)['ankle'] - here, ry(0 if front == 'L' else 180))}     # x points outwards
        return {**places, **self.gear.lines(self.walked(b, t, k))}

    def walked(self, b, t, k):
        """How far he has come since the loop began. The recorder takes its last frame from t = 0, but by then the floor is two steps further on."""
        ahead, (since, front) = self.walk(b, k)[0], self.clock.since(t)
        closing = t == 0 and self.last > self.clock.duration - 1.5 / self.fps
        steps = 2 if closing or t >= self.clock.step + self.clock.side else 1 if t >= self.clock.step else 0
        self.last = t
        return float(ahead(since)) - float(ahead(self.clock.side - self.clock.step)) + k.stride * steps

    def measure(self, b, u, t):
        return {'knee': b.knee_angle(self.clock.since(t)[1]), 'lean': b.lean()}
