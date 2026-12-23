"""Box jump: a dip, a free flight on to a plyo box, a soft landing, and a step back down one foot at a time."""
import numpy as np
from scipy.interpolate import BPoly, CubicHermiteSpline, PchipInterpolator

from body import FORWARD, SIDES, UP, mix, smooth
from gear import Gear
from rig import axis_angle, rx, rz, unit
from studio import Cycle, Exercise

FALL = 9.81
HIGH, FRONT, DEEP, WIDE = 0.50, 0.354, 0.60, 0.60       # the box: height, front face (15 cm from his toes), depth and width
STEP = 0.002                                            # a moment just before or after contact, to read how fast the joints turn


def course(*keys):
    """A smooth curve through (time, value) points that levels off at each peak. A third entry sets the slope there."""
    t, v = [key[0] for key in keys], np.array([key[1] for key in keys], float)
    slope = PchipInterpolator(t, v).derivative()(t)
    for i, key in enumerate(keys):
        if len(key) > 2:
            slope[i] = key[2]
    return CubicHermiteSpline(t, v, slope)


def plyo_box(g):
    """A plywood box with finger joints at its corners, a top sheet screwed down on it, and a hand hole in each side."""
    w, middle = g.world, FRONT + DEEP / 2
    w.box((WIDE, HIGH, DEEP), (0, HIGH / 2, middle), None, 'wood', 0.005)
    sheet, line, fingers = 0.018, 0.0022, 7
    for side in (1, -1):
        for turn, half, off in ((0, WIDE / 2, DEEP / 2), (90, DEEP / 2, WIDE / 2)):             # front and back, then left and right
            R = axis_angle(UP, turn + (0 if side > 0 else 180))
            at = lambda x, y: np.array([0, 0, middle]) + R @ np.array([x, y, off + 0.0002])      # noqa: E731,B023
            mark = lambda x, y, wide, tall: w.box((wide, tall, 0.0012), at(x, y), R, 'iron', 0.0005)  # noqa: E731,B023
            mark(0, HIGH - sheet, 2 * half - 0.012, line)
            tall = (HIGH - sheet) / fingers
            for edge in (1, -1):
                for i in range(fingers):                    # the joint's outline steps in and out by the thickness of the sheet
                    if (i + (turn > 0)) % 2:
                        mark(edge * (half - sheet), (i + 0.5) * tall, line, tall + line)
                    if i:
                        mark(edge * (half - sheet / 2), i * tall, sheet, line)
            if turn:
                w.box((0.090, 0.036, 0.0012), at(0, HIGH * 0.70), R, 'plastic', 0.0005)
                for x in (-0.045, 0.045):
                    w.rod(at(x, HIGH * 0.70) - R @ FORWARD * 0.004, at(x, HIGH * 0.70) + R @ FORWARD * 0.0006, 0.018, 'plastic')
    for x in (-1, 0, 1):
        for z in (-1, 1):
            screw = np.array([x * (WIDE / 2 - 0.05), HIGH, middle + z * (DEEP / 2 - 0.009)])
            w.rod(screw - UP * 0.001, screw + UP * 0.0006, 0.005, 'brass')


class JumpClock(Cycle):
    """Breath goes in before the dip and out as the feet land. The muscles work hardest in the drive."""

    effort_curve = PchipInterpolator([0, 0.5, 1.0, 1.13, 1.26, 1.46, 1.78, 2.1, 2.6, 3.0, 3.9, 4.3, 5.0, 5.6],
                                     [0.25, 0.3, 0.85, 1, 0.95, 0.5, 0.9, 0.7, 0.3, 0.35, 0.8, 0.5, 0.25, 0.25])
    breath_curve = PchipInterpolator([0, 0.5, 1.65, 2.3, 3.0, 3.9, 4.7, 5.6], [0.55, 1, 1, 0.15, 0.75, 0.2, 0.1, 0.55])

    def effort(self, t):
        return float(self.effort_curve(t))

    def breath(self, t):
        return float(self.breath_curve(t))


class BoxJump(Exercise):
    """Feet stay exactly where they stand, and in the air the balance point falls freely: legs, trunk and arms are hung around it."""

    id = 'box-jump'
    clock = JumpClock(('dip', 'jump', 'land', 'down'), 5.6, spans=(1.0, 0.65, 1.35, 2.6))
    fps = 60                                  # the arms, shins and ankles swing too fast for 20 frames a second
    planted = ()                              # the feet leave the floor; `grounded` below holds them still whenever they are down
    first_view = 'side'
    views = {'quarter': {'azimuth': 58, 'polar': 77}}         # from far enough round that the box does not cover his feet
    apart, toes = 0.135, 5                    # ankles from the midline, toes out
    box = FRONT + 0.05 + 0.063                # where the ankles stand on the box, heels 5 cm in from its edge
    # He starts to dip, is lowest, takes off, touches the box, sinks in, stands tall, starts to step down. The right foot leaves the box,
    # touches the floor, the left foot leaves the box and touches the floor. The clip starts again half a second before the next dip.
    READY, LOW, OFF, ON, SOFT, TALL, DOWN = 0.5, 1.0, 1.25, 1.65, 1.83, 2.45, 3.0
    RIGHT, TOUCH, LEAVE, BOTH = 3.28, 4.08, 4.22, 4.6
    LATE = 0.25                               # getting up from a deep squat delays the step down by this much
    defaults = dict(take='good')
    mistakes = {name: lambda u, t, ex, name=name: {'take': name} for name in ('deep', 'straight', 'jumpdown')}
    show = {'deep': {'mark': ['root']}, 'straight': {'mark': ['lowerleg01.L']}, 'jumpdown': {'mark': ['foot.L']}}
    numbers = [('50 cm', 'box height'), ('{dip:max}°', 'knee bend in the dip'), ('{touch:max}°', 'knee bend as you land'), ('1.5 s', 'to step down')]
    guides = [
        {'t': 'bones', 'ids': ['foot.*', 'lowerleg01.*', 'upperleg01.*', 'spine03', 'neck01'], 'view': 'side', 'fault': ['deep', 'straight', 'jumpdown']},
        {'t': 'bones', 'ids': ['foot.*', 'lowerleg01.*', 'upperleg01.*'], 'view': 'front', 'both': 1},
        {'t': 'tag', 'at': 'lowerleg01.*', 'text': 'Knee {knee}°', 'view': 'side', 'side': 1},
        {'t': 'tag', 'at': 'root', 'text': 'Soft, quiet landing', 'view': 'side', 'side': -1, 'from': 0.29, 'to': 0.42, 'tone': 'brass', 'take': 'good'},
        {'t': 'tag', 'at': 'root', 'text': 'One foot at a time', 'view': 'side', 'side': -1, 'from': 0.55, 'to': 0.83, 'tone': 'brass', 'take': 'good'},
        *({'t': 'tag', 'at': at, 'text': words, 'view': 'side', 'side': side, 'from': start, 'to': stop, 'take': name, 'wrong': {name: words}}
          for name, words, at, side, start, stop in (('deep', 'Far too deep', 'root', -1, 0.29, 0.54), ('straight', 'Legs nearly locked', 'root', -1, 0.29, 0.52),
                                                     ('jumpdown', 'Both feet drop at once', [0, 0.74, 0.42], 1, 0.53, 0.68))),
        {'t': 'tag', 'at': {'bone': 'lowerleg01.*', 'p': [0.10, 0, 0], 'world': 1}, 'text': 'Knees over toes', 'view': 'front', 'from': 0.10, 'to': 0.42, 'tone': 'brass'},
    ]

    def setup(self, b):
        self.gear = Gear()
        plyo_box(self.gear)
        self.plans = {}
        self.include = [(WIDE / 2, 0, FRONT + DEEP), (-WIDE / 2, 0, FRONT + DEEP), (0, 1.1, 1.33), (0, 0.9, -0.59)]       # the box, and room for the arms of the mistakes

    # ---------------------------------------------------------------- posing

    def body(self, b, t, hips, plan):
        """Trunk and arms at a moment, with the hips at a given place."""
        pelvis, chest, head, roll = plan['trunk'](t)
        b.trunk(hips, rz(roll) @ rx(pelvis), rx(chest), head=rx(head))
        swing, out, elbow, raise_ = plan['arms'](t)
        b.blades(retract=0, raise_=raise_)
        a, o = np.radians(swing), np.radians(out)
        for s, sign in SIDES:
            upper = np.array([sign * np.sin(o), -np.cos(a) * np.cos(o), np.sin(a) * np.cos(o)])
            fold = np.array([-sign * 0.30, np.sin(a), np.cos(a)])                    # elbows fold forwards and a little across
            b.bend(s, b.chest @ upper, b.chest @ fold, elbow, turn=0, grip=False)
            b.open(s, 20, spread=-3.5)

    def place(self, b, s, foot, splay=6.0):
        """Reach a foot with the knee in front of the line from hip to ankle, turned out a little to stay over the toes."""
        line, a = unit(foot['ankle'] - b.position(f'upperleg01.{s}')), np.radians(splay)
        b.leg_to(s, foot, knee=np.array([foot['sign'] * np.sin(a), line[2] * np.cos(a), -line[1] * np.cos(a)]))

    def grounded(self, b, t, plan, centre):
        """Feet where the plan puts them; the hips move until the balance point is at `centre`."""
        feet = {s: plan['foot'](s, t) for s, _ in SIDES}
        hips = np.array(plan.get('hips', centre - [0, 0.05, 0.03]))
        for _ in range(12):
            self.body(b, t, hips, plan)
            for s, _ in SIDES:
                self.place(b, s, feet[s])
            miss = centre - b.centre_of_mass()
            if np.abs(miss).max() < 5e-5:
                break
            hips = hips + miss * 1.12
        plan['hips'] = hips

    @staticmethod
    def span(b, knee):
        """Hip to ankle distance for a knee bend."""
        return np.sqrt(b.thigh ** 2 + b.shank ** 2 + 2 * b.thigh * b.shank * np.cos(np.radians(knee)))

    def crouch(self, b, t, plan, knee, heel, over, spot):
        """How high the balance point is with both feet at `spot` (height, ankle), this knee bend and heel lift, and the weight `over` ahead of the ankles."""
        feet = {s: b.foot(s, self.apart, spot[1], toes=self.toes, heel=heel, y=spot[0]) for s, _ in SIDES}
        ankle, z = feet['L']['ankle'], spot[1] + over - 0.03
        reach = self.span(b, knee)
        for _ in range(12):
            self.body(b, t, (0, ankle[1] + np.sqrt(reach ** 2 - (ankle[0] - b['upperleg01.L'][0]) ** 2 - (z - ankle[2]) ** 2), z), plan)
            for s, _ in SIDES:
                self.place(b, s, feet[s])
            centre = b.centre_of_mass()
            z += (spot[1] + over - centre[2]) * 1.12
        return centre[1]

    @staticmethod
    def read_leg(b, tilt):
        """The left leg on the ground in numbers: which way it points from hip to ankle, knee bend, and the tilt of the foot and of its toes."""
        line = b.position('foot.L') - b.position('upperleg01.L')
        return np.array([np.degrees(np.arctan2(line[2], -line[1])), b.knee_angle('L'), tilt, 0])

    def fly(self, b, t, plan, legs, centre):
        """In the air: the legs by their numbers, and everything carried by the balance point."""
        self.body(b, t, (0, 1, 0), plan)
        way, knee, tilt, toe = legs(t)
        span = self.span(b, max(knee, 2))
        for s, sign in SIDES:
            hip, flat = b.position(f'upperleg01.{s}'), b.foot(s, self.apart, 0, toes=self.toes)
            across = sign * self.apart - hip[0]
            down, side = np.sqrt(span ** 2 - across ** 2), np.cross(UP, flat['ahead'])
            ankle = hip + np.array([across, -down * np.cos(np.radians(way)), down * np.sin(np.radians(way))])
            self.place(b, s, {**flat, 'ankle': ankle, 'turn': axis_angle(side, tilt) @ flat['turn'], 'toe': axis_angle(side, toe) @ flat['toe']})
        b.shift(centre - b.centre_of_mass())

    def pose(self, b, u, t, k):
        if k.take not in self.plans:
            self.plans[k.take] = self.plan(b, k.take)
        plan = self.plans[k.take]
        if t < self.READY:                                   # the clip opens with the end of the last rep
            t += self.clock.duration
        centre = plan['centre'](t)
        flight = next((f for f in plan['flights'] if f[0] < t < f[1]), None)
        if flight:
            self.fly(b, t, plan, flight[2], centre)
        else:
            self.grounded(b, t, plan, centre)
        return {}

    def measure(self, b, u, t):
        knee = b.knee_angle('L')
        return {'knee': knee, 'hip': b.hip_angle('L'), 'lean': b.lean(), 'dip': knee if t < self.OFF else 0.0, 'touch': knee if abs(t - self.ON) < 0.4 / self.fps else 0.0}

    # ---------------------------------------------------------------- planning a take

    STOOD = 3, 0, 0.045                     # knee bend, heel lift, and how far the weight is ahead of the ankles
    TUCK = (0.035, (-14, 5, 52, 10)), (0.12, (-17, 66, 40, 22)), (0.21, (6, 99, 20, 12)), (0.30, (26, 78, 12, 8))     # after take-off: way, knee, foot, toes

    def script(self, take):
        """What one take does: moments with both feet down (time, place, knee bend, heel lift, weight ahead of the ankles), the legs of each flight,
        the tilt of pelvis, chest and head with the drop of the right hip, and the arms (forward, out, elbow bend, shoulders raised)."""
        R, L, O, N, S, T, D = self.READY, self.LOW, self.OFF, self.ON, self.SOFT, self.TALL, self.DOWN
        floor, top, end = (0.0, -0.15 if take == 'jumpdown' else 0.0), (HIGH, self.box), R + self.clock.duration
        moments = [(R, floor, *self.STOOD), (L, floor, 80, 0, 0.065), (O, floor, 20, 40, 0.175)]
        trunk = [(R, (1, 1, 1, 0)), (L, (50, 40, 22, 0)), (L + 0.15, (34, 27, 10, 0)), (O, (9, 10, 4, 0))]
        arms = [(R, (3, 7, 9, -2)), (L - 0.06, (-50, 10, 15, 0)), (O, (100, 8, 18, 5)), (O + 0.08, (114, 9, 22, 5))]
        legs = [self.TUCK]
        if take == 'deep':
            moments += [(N, top, 104, 9, 0.0), (N + 0.15, top, 122, 12, 0.050), (N + 0.50, top, 121, 12, 0.055),
                        (D + self.LATE - 0.05, top, *self.STOOD), (D + self.LATE, top, *self.STOOD)]
            legs = [[(0.035, (-14, 6, 50, 10)), (0.12, (-14, 88, 38, 20)), (0.21, (10, 126, 16, 10)), (0.30, (24, 126, 10, 6))]]
            trunk += [((O + N) / 2, (24, 34, 26, 0)), (N, (34, 50, 26, 0)), (N + 0.15, (35, 57, 24, 0)), (N + 0.50, (38, 56, 22, 0)), (D + self.LATE - 0.05, (1, 1, 2, 0))]
            arms += [(N, (112, 13, 32, 2)), (N + 0.25, (120, 15, 38, 3)), (N + 0.65, (112, 14, 36, 2)), (D + self.LATE - 0.05, (4, 9, 12, -2))]
        elif take == 'straight':
            moments += [(N, top, 8, 0, -0.015), (N + 0.04, top, 14, 0, 0.010), (N + 0.12, top, 13, 0, 0.060), (2.02, top, 9, 9, 0.135),
                        (2.38, top, 6, 0, -0.025), (2.72, top, 7, 3, 0.080), (D, top, *self.STOOD)]
            legs = [[(0.035, (-14, 5, 52, 10)), (0.12, (-17, 74, 40, 22)), (0.20, (8, 90, 20, 12)), (0.31, (16, 34, 4, 2))]]
            trunk += [((O + N) / 2, (6, 8, 10, 0)), (N, (-3, -4, 2, 0)), (N + 0.12, (6, 15, 22, 0)), (2.02, (10, 11, 6, 0)), (2.38, (-4, -9, -4, 0)), (2.72, (3, 4, 2, 0))]
            arms += [(N, (84, 34, 24, 4)), (N + 0.18, (70, 74, 22, 9)), (2.10, (28, 66, 26, 6)), (2.42, (92, 50, 22, 6)), (2.76, (30, 30, 20, 0))]
        else:
            moments += [(N, top, 50, 9, 0.0), (S, top, 73, 0, 0.065), (T, top, *self.STOOD), (D, top, *self.STOOD)]
            trunk += [((O + N) / 2, (14, 18, 16, 0)), (N, (30, 30, 22, 0)), (S, (40, 35, 20, 0)), (T, (1, 1, 2, 0))]
            arms += [(N, (62, 12, 30, 0)), (S, (48, 13, 38, -2)), (T, (4, 9, 12, -2))]
        if take == 'jumpdown':
            # He hops off backwards, bounces straight into another jump, and hops off again.
            later = lambda keys, by: [(round(t + by, 3), *rest) for t, *rest in keys]      # noqa: E731
            hop = [(2.82, top, 36, 0, 0.030), (2.98, top, 22, 16, -0.075), (3.34, floor, 28, 20, 0.125), (3.52, floor, 80, 0, 0.055)]
            fall = [(2.82, (20, 16, 22, 0)), (2.98, (12, 11, 22, 0)), (3.16, (19, 17, 26, 0)), (3.34, (31, 29, 24, 0)), (3.52, (50, 40, 22, 0))]
            wave = [(2.82, (-22, 14, 16, 0)), (2.98, (34, 22, 24, 4)), (3.20, (66, 36, 26, 6)), (3.36, (16, 20, 22, 0)), (3.50, (-50, 12, 30, 0))]
            moments, trunk, arms = (
                keys + turn + later(keys[2:-1], 2.50) + [(4.70, *keys[-1][1:])] + later(turn, 2.16) + [(end, *keys[0][1:])]
                for keys, turn in ((moments[:-1], hop), (trunk, fall), (arms, wave)))
            drop = [(0.05, (-8, 40, 4, 0)), (0.10, (-16, 62, 8, 4)), (0.19, (-20, 78, 16, 8)), (0.28, (-6, 46, 22, 10))]
            legs = [self.TUCK, drop, self.TUCK, drop]
        return moments, legs, trunk, arms

    def plan(self, b, take):
        moments, legs, trunk, arms = self.script(take)
        end = self.READY + self.clock.duration
        steps = None
        if take != 'jumpdown':
            D, right, touch, left, both = steps = [t + (self.LATE if take == 'deep' else 0) for t in (self.DOWN, self.RIGHT, self.TOUCH, self.LEAVE, self.BOTH)]
            trunk += [(D, (1, 1, 4, 0)), (right, (10, 9, 20, 1)), (touch, (26, 21, 30, 5)), (left, (18, 14, 20, 3)),
                      (both, (5, 5, 6, 0)), (both + 0.45, (1, 1, 1, 0)), (end, (1, 1, 1, 0))]
            arms += [(D, (4, 10, 12, -2)), (right + 0.1, (10, 24, 22, -2)), (touch, (16, 27, 24, -2)),
                     (both, (6, 15, 16, -2)), (both + 0.5, (3, 7, 9, -2)), (end, (3, 7, 9, -2))]
        plan = {'trunk': course(*trunk), 'arms': course(*arms), 'flights': []}

        # The balance point is pushed from one moment to the next, and falls freely from each take-off to the next touchdown.
        times, spots = [m[0] for m in moments], [m[1] for m in moments]
        at = np.array([[self.crouch(b, t, plan, *how, spot), spot[1] + how[2]] for t, spot, *how in moments])
        speed, push, heel, gaps = np.zeros_like(at), [[] for _ in moments], [], []
        for i, (t, lift) in enumerate(zip(times, [m[3] for m in moments])):
            if i + 1 < len(moments) and spots[i + 1] != spots[i]:
                air = times[i + 1] - t
                gaps.append((t, times[i + 1]))
                speed[i] = (at[i + 1] - at[i]) / air + [FALL * air / 2, 0]
                speed[i + 1] = speed[i] - [FALL * air, 0]
                push[i] = push[i + 1] = [(-FALL, 0)]
                if take == 'straight':
                    push[i + 1] = []                                    # locked legs stop him dead, while bent ones take the load up gradually
                push[i - 1] = [(0.85 * speed[i][0] / (t - times[i - 1]), 0)]                # already driving up at the bottom of the dip
                heel += [(t - 0.12, lift * 0.06), (t, lift, lift * 20), (t + 0.001, 0), (times[i + 1] - 0.001, 0)]
            elif i and spots[i - 1] != spots[i]:
                heel += [(t, lift, -90 if lift else 0)] + ([(t + 0.08, 0)] if not moments[i + 1][3] and times[i + 1] > t + 0.1 else [])
            else:
                heel.append((t, lift))
        heel = course(*heel, *([(end, 0)] if steps else []))
        plan['jump'] = BPoly.from_derivatives(times, [[at[i], speed[i], *push[i]] for i in range(len(moments))])
        plan['centre'] = lambda t: np.array([0, *plan['jump'](t)])
        if steps:
            # Stepping down: sideways, up and forward, first over the left foot on the box and then over the right one on the floor.
            tall, stood, z = at[0][0], at[-1][0], at[-1][1]
            down = course((D, (0, stood, z), (0, 0, 0)), (right, (0.100, stood - 0.012, z - 0.005)),
                          (right + 0.24, (0.108, 1.452, z - 0.015)), (right + 0.52, (0.100, 1.255, z - 0.055)),
                          (touch, (0.070, 1.090, z - 0.12)), (left, (-0.02, 1.062, 0.225)), (left + 0.18, (-0.085, 1.058, 0.075)), (both, (-0.070, 1.019, 0.045)),
                          (both + 0.45, (0, tall, 0.045), (0, 0, 0)), (end, (0, tall, 0.045), (0, 0, 0)))
            plan['centre'] = lambda t: np.array([0, *plan['jump'](t)]) if t < D else down(t)
        swings = {'R': self.swing(b, 'R', right, touch), 'L': self.swing(b, 'L', left, both)} if steps else {}
        plan['foot'] = lambda s, t: self.foot(b, s, t, float(heel(t)), spots[np.searchsorted(times, t + 1e-6) - 1], swings.get(s))

        def reading(t):
            self.grounded(b, t, plan, plan['centre'](t))
            return self.read_leg(b, float(heel(t)))
        for (off, on), keys in zip(gaps, legs):
            a, z = reading(off), reading(on)
            leave, meet = (np.clip(v, -700, 700) for v in ((a - reading(off - STEP)) / STEP, (reading(on + STEP) - z) / STEP))
            plan['flights'].append((off, on, course((off, a, leave), *((off + t, row) for t, row in keys), (on, z, meet))))
        return plan

    def foot(self, b, s, t, heel, spot, swing):
        """Where a foot is while at least one of them is down. `swing` is its way back to the floor in the step down."""
        if swing:
            start, stop, path = swing
            if start < t < stop:
                return path(t)
            if t >= stop:
                spot, heel = (0.0, 0.0), 38 * (1 - smooth((t - stop) / 0.13))
            elif t > start - 0.16:
                heel = 18 * smooth((t - start + 0.16) / 0.16)
        return b.foot(s, self.apart, spot[1], toes=self.toes, heel=heel, y=spot[0])

    def swing(self, b, s, start, stop):
        """A foot's way back over the edge of the box and down to the floor, toes first."""
        a, z = b.foot(s, self.apart, self.box, toes=self.toes, heel=18, y=HIGH), b.foot(s, self.apart, 0.0, toes=self.toes, heel=38)
        keys = {'R': ((0.14, (HIGH + 0.165, self.box - 0.15, 20, 10)), (0.31, (HIGH + 0.145, 0.095, 22, 14)), (0.62, (0.42, 0.04, 40, 28))),
                'L': ((0.26, (HIGH + 0.165, self.box - 0.16, 16, 8)), (0.50, (HIGH + 0.145, 0.095, 16, 10)), (0.76, (0.42, 0.01, 34, 20)))}[s]
        line = course((start, (*a['ankle'][1:], 18, 0)), *((mix(start, stop, share), key) for share, key in keys), (stop, (*z['ankle'][1:], 38, 0)))
        flat = b.foot(s, self.apart, 0, toes=self.toes)
        side = np.cross(UP, flat['ahead'])

        def path(t):
            y, ahead, tilt, toe = line(t)
            return {**flat, 'ankle': np.array([flat['ankle'][0], y, ahead]), 'turn': axis_angle(side, tilt) @ flat['turn'], 'toe': axis_angle(side, toe) @ flat['toe']}
        return start, stop, path
