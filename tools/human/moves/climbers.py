"""The revolving staircase: real steps come down at a steady pace and the lifter climbs to stay where he is."""
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from body import FORWARD, SIDES, UP, UPRIGHT, smooth
from gear import Gear
from gym import Placed
from moves.cardio import loop, wave
from rig import axis_angle, rx, ry, rz, unit
from studio import Cycle, Exercise

RISE, RUN = 0.20, 0.23            # height and depth of one step
SLOPE = np.degrees(np.arctan2(RISE, RUN))
STEPS = 8                         # steps in the loop
MOUTH = (0.60, 1.00)              # where a step's edge comes out from under the hood, as (forward, up)

# A step's way round the machine, one place every second: straight down the stairs, in under the platform behind him, then
# forward along the floor and up inside the housing, out of sight. Rows are (places, forward, up) of its edge.
WAY = np.array([(0, *MOUTH), (4.03, MOUTH[0] - 4.03 * RUN, MOUTH[1] - 4.03 * RISE), (4.775, -0.498, 0.20), (5.0, -0.02, 0.20),
                (5.7, 0.74, 0.20), (7.4, MOUTH[0] + 0.6 * RUN, MOUTH[1] + 0.6 * RISE), (STEPS, *MOUTH)]).T


def step_at(places):
    """The top of a step's front edge after it has moved on by this many places from the hood."""
    places = places % STEPS
    return np.array([0, np.interp(places, WAY[0], WAY[2]), np.interp(places, WAY[0], WAY[1])])


def stepmill(g, rail, hand, tray):
    """A revolving staircase between two side walls, with a housing and console in front. Moving groups: step0 to step7.

    `rail` is the height of the handrails, `hand` their distance from the midline and `tray` the height of the shelf under the console.
    """
    w = g.world
    for n in range(STEPS):
        step = g.group(f'step{n}')
        step.box((0.56, 0.028, 0.26), (0, -0.016, 0.13), None, 'rubber', 0.006)
        for z in np.arange(0.034, 0.24, 0.024):
            step.box((0.52, 0.004, 0.010), (0, -0.002, z), None, 'iron', 0.0015)
        step.box((0.562, 0.016, 0.014), (0, -0.0095, 0.005), None, 'brass', 0.004)
        # The closed front and sides under the tread, stepped back where the side wall hides them
        for top, low, far in ((-0.028, -0.085, 0.230), (-0.085, -0.140, 0.165), (-0.140, -0.190, 0.100)):
            step.box((0.556, top - low, far - 0.03), (0, (top + low) / 2, (far + 0.03) / 2), None, 'iron', 0.0004)
    # Side walls: a plinth on the floor, a panel that follows the slope of the stairs, and the housing in front
    lie = rx(-SLOPE)
    for side in (1, -1):
        x = side * 0.305
        w.box((0.044, 0.262, 1.56), (x, 0.159, 0.25), None, 'plastic', 0.014)
        top = np.array([x, MOUTH[1] - 2 * RISE, MOUTH[0] - 2 * RUN + 0.26])            # where a tread meets the next step
        middle = top - lie @ FORWARD * 0.09
        w.box((0.036, 0.36, 0.80), middle - lie @ UP * 0.18, lie, 'plastic', 0.012)
        w.box((0.012, 0.014, 0.80), middle + lie @ np.array([side * 0.014, -0.022, 0]), lie, 'brass', 0.004)
        w.box((0.040, 1.12, 0.45), (x, 0.60, 0.815), None, 'plastic', 0.014)
        for z in (-0.40, 0.86):
            w.box((0.08, 0.03, 0.12), (x, 0.015, z), None, 'rubber', 0.010)
    w.box((0.60, 0.24, 0.03), (0, 0.15, -0.520), None, 'plastic', 0.010)
    w.box((0.654, 0.040, 0.268), (0, 0.272, -0.406), None, 'plastic', 0.016)
    for z in np.arange(-0.50, -0.30, 0.030):
        w.box((0.54, 0.005, 0.014), (0, 0.2925, z), None, 'rubber', 0.002)
    w.box((0.60, 1.10, 0.03), (0, 0.59, 1.020), None, 'plastic', 0.010)
    w.box((0.46, 0.74, 0.012), (0, 0.60, 1.035), None, 'iron', 0.005)
    for i in range(7):
        w.box((0.34, 0.010, 0.006), (0, 0.32 + i * 0.032, 1.042), None, 'rubber', 0.0025)
    w.box((0.20, 0.012, 0.006), (0, 0.86, 1.042), None, 'brass', 0.0025)
    w.box((0.67, 0.17, 0.47), (0, 1.115, 0.825), None, 'plastic', 0.050)
    # Posts, console and the tray under it
    for side in (1, -1):
        w.beam((side * 0.285, 1.14, 0.90), (side * 0.262, 1.84, 0.760), 0.048, 0.095)
    face = Placed(w, (0, 1.800, 0.700), rx(26))              # leans back to face his eyes
    face.box((0.60, 0.315, 0.055), (0, 0, 0), None, m='plastic', r=0.026)
    face.box((0.34, 0.190, 0.006), (0, 0.040, -0.0275), None, m='screen', r=0.0028)
    for i, tall in enumerate((0.030, 0.044, 0.058, 0.074, 0.090, 0.074, 0.090, 0.062, 0.044)):
        face.box((0.020, tall, 0.004), ((i - 4) * 0.032, -0.036 + tall / 2, -0.030), None, m='brass', r=0.0018)
    for side in (1, -1):
        for i in range(4):
            face.rod((side * 0.235, 0.105 - i * 0.048, -0.026), (side * 0.235, 0.105 - i * 0.048, -0.032), 0.014, 'steel')
    for i in range(5):
        face.rod(((i - 2) * 0.055, -0.100, -0.026), ((i - 2) * 0.055, -0.100, -0.032), 0.013, 'steel')
    w.box((0.54, 0.034, 0.24), (0, tray - 0.017, 0.60), None, 'plastic', 0.016)
    w.beam((0, tray - 0.02, 0.69), (0, 1.70, 0.69), 0.10, 0.05)
    # Handrails: level beside the hips, up to the posts in front and down to the plinth behind
    for side in (1, -1):
        w.tube([(side * 0.280, rail + 0.09, 0.832), (side * hand, rail, 0.740), (side * hand, rail, -0.250), (side * hand, rail - 0.14, -0.345),
                (side * hand, 0.20, -0.390)], 0.019, 'rubber', bend=0.11, ghost=False)
        w.rod((side * hand, 0.296, -0.386), (side * hand, 0.310, -0.3855), 0.027, 'brass')


class Climb(Cycle):
    """Two steps every cycle. It starts just after the left foot lands, so that each step of the guide stops on its own moment."""

    def u(self, t):
        return (t / self.period + 0.15) % 1.0


def rolling(*points):
    """How far the heel is up at each phase while the toes stay on the step, through (phase, degrees) points."""
    return PchipInterpolator(*np.array(points, float).T)


class StairClimber(Exercise):
    """Phase 0 is the left foot landing, because the left leg is the near one in the usual views. The right leg is half a cycle behind."""

    id = 'stair-climber'
    # Four cycles in 8 s is 60 steps a minute, and eight steps take exactly one turn of the staircase.
    clock = Climb(('plant', 'push', 'lift'), 2.0, 4, spans=[2.4, 4.0, 1.6])
    fps = 30
    planted = ()
    first_view = 'quarter'
    views = {'quarter': {'azimuth': 118, 'polar': 76}}
    RAIL, HAND, TRAY = 1.40, 0.335, 1.515      # height of the handrails, how far they are from the midline, height of the shelf
    DOWN = 0.60                                # a foot is on its step for this much of the cycle
    # The ankle through the air, from the place where it lands, and how far the heel is up: (phase, forward, up, heel).
    # Fitted for the smoothest joints that still clear both edges by 2 cm.
    AIR = ((0.68, -0.259, -0.061, 48.8), (0.76, -0.241, 0.082, 37.2), (0.84, -0.105, 0.143, 16.8), (0.92, -0.010, 0.079, 4.9))
    defaults = dict(
        ahead=0.18, height=1.3763, sit=0.010, sway=0.012, lean=6.2, tuck=0.0, nod=2.0, hike=1.5, hip_turn=3.0, turn=1.5, track=0.078, toes=5, wide=0.014,
        knee_out=0.05, shrug=-3.0, grip=0.325, lie=False,
        bounce=loop((0, 0), (0.25, -0.010), (0.5, -0.002), (0.78, 0.011)), roll=rolling((0, 0), (0.48, 0), (0.50, 0.3), (0.53, 5), (0.565, 19), (0.60, 38)),
    )
    still = loop((0, 0), (0.25, -0.003), (0.5, -0.001), (0.78, 0.003))
    bob = loop((0, 0.004), (0.25, -0.024), (0.5, -0.006), (0.78, 0.026))
    sink = rolling((0, 14), (0.04, 12), (0.17, -10), (0.24, -10), (0.40, 16), (0.50, 22), (0.60, 40))
    mistakes = {
        'rails': lambda u, t, ex: dict(lean=18.0, shrug=7.0, turn=0.0, height=1.357, grip=0.612, nod=4.0, bounce=ex.still),
        'fold': lambda u, t, ex: dict(lie=True, lean=40.0, tuck=-12.0, sit=-0.15, height=1.362, nod=48.0, shrug=4.0, bounce=ex.still),
        'toes': lambda u, t, ex: dict(ahead=0.05, sit=-0.11, grip=0.245, bounce=ex.bob, roll=ex.sink),
    }
    numbers = [('60', 'steps a minute'), ('{plant:max}°', 'knee bend as you plant'), ('{knee:min}°', 'knee bend, leg long'), ('{lean:start}°', 'forward lean')]
    show = {'rails': {'mark': ['wrist.L']}, 'fold': {'mark': ['spine02']}, 'toes': {'mark': ['foot.L']}}
    guides = [
        {'t': 'line', 'a': 'root', 'b': {'bone': 'root', 'p': [0, 0.72, 0], 'world': 1}, 'view': 'side'},
        {'t': 'bones', 'ids': ['root', 'spine04', 'spine02', 'neck01'], 'view': 'side', 'fault': ['rails', 'fold']},
        {'t': 'bones', 'ids': ['upperleg01.*', 'lowerleg01.*', 'foot.*'], 'both': 1, 'fault': ['toes']},
        {'t': 'tag', 'at': 'spine02', 'text': 'Lean {lean}°', 'view': 'side', 'side': -1, 'wrong': {'rails': 'Arms take weight', 'fold': 'Bent over'}},
        {'t': 'tag', 'at': [0, 0.15, 0.62], 'text': 'Whole foot on the step', 'view': 'side', 'side': -1, 'tone': 'brass', 'wrong': {'toes': 'Only toes on the step'}},
        {'t': 'tag', 'at': {'bone': 'lowerleg01.*', 'p': [0.07, 0, 0], 'world': 1}, 'text': 'Knees over toes', 'view': 'front', 'tone': 'brass'},
    ]

    def setup(self, b):
        self.gear = Gear()
        stepmill(self.gear, self.RAIL, self.HAND, self.TRAY)
        self.include = [(x, y, z) for x in (0.34, -0.34) for y, z in ((0, -0.53), (0, 1.04), (1.95, 0.75))]

    def riding(self, b, s, q, k):
        """The shoe on its step, which carries it down and back."""
        return b.foot(s, k.track, k.ahead - 2 * RUN * q, toes=k.toes, heel=float(k.roll(q)), y=MOUTH[1] - 2 * RISE * (1 + q))

    def rising(self, b, s, q, k):
        """The shoe on its way up to the next step but one, leaving and landing at the speed of the stairs."""
        before, off, on = (self.riding(b, s, p, k) for p in (self.DOWN - 0.001, self.DOWN, 0.0))
        heel, leave = float(k.roll(self.DOWN)), (off['ankle'] - before['ankle'])[[2, 1]] / 0.001
        rows = np.array([(*(off['ankle'] - on['ankle'])[[2, 1]], heel), *(r[1:] for r in self.AIR), (0, 0, float(k.roll(0)))])
        rates = (1, (*leave, (heel - float(k.roll(self.DOWN - 0.001))) / 0.001)), (1, (0.10 - 2 * RUN, -0.24 - 2 * RISE, 0))
        ahead, up, heel = CubicSpline([self.DOWN, *(r[0] for r in self.AIR), 1.0], rows, bc_type=rates)(q)
        flat = b.foot(s, k.track, 0, toes=k.toes)
        side, air = np.cross(UP, flat['ahead']), (q - self.DOWN) / (1 - self.DOWN)
        bent = heel * (1 - smooth((q - self.DOWN) / 0.07))                  # the toes straighten once they are off the step
        return {**flat, 'ankle': on['ankle'] + [flat['sign'] * k.wide * np.sin(np.pi * air) ** 2, up, ahead],
                'turn': axis_angle(side, heel) @ flat['turn'], 'toe': axis_angle(side, heel - bent) @ flat['toe']}

    def pose(self, b, u, t, k):
        hips = np.array([k.sway * wave(u, 0.28), k.height + float(k.bounce(2 * u)), k.sit])
        pelvis = ry(-k.hip_turn * wave(u, 0.95)) @ rz(k.hike * wave(u, 0.85)) @ rx(k.lean + k.tuck)
        chest = ry(k.turn * wave(u, 0.95)) @ rz(-0.4 * k.hike * wave(u, 0.85)) @ rx(k.lean)
        b.trunk(hips, pelvis, chest, rx(k.nod))
        b.blades(retract=0, raise_=k.shrug)
        for s, sign in SIDES:
            q = (u + (0.0 if s == 'L' else 0.5)) % 1
            b.leg_to(s, (self.riding if q <= self.DOWN else self.rising)(b, s, q, k), knee=unit([sign * k.knee_out, 0, 1]))
            (self.lie if k.lie else self.rest)(b, s, sign, k)
        gone = 2 * (t / self.clock.period + self.clock.u(0))
        return {f'step{n}': (step_at(gone + n), UPRIGHT) for n in range(STEPS)}

    def rest(self, b, s, sign, k):
        """Open palms on top of the handrails, fingers draped over the outer side."""
        b.hold(s, np.array([sign * self.HAND, self.RAIL, k.grip]), FORWARD, unit([sign * 0.46, -0.04, 0.89]), -UP, unit([sign * 0.6, -0.4, -1]),
               radius=0.025, fingers=False, deep=0.05)
        b.open(s, 14, spread=2)

    def lie(self, b, s, sign, k):
        """The forearms on the tray."""
        hand = b.hand_rotation(s, unit([-sign * 0.25, 0, 0.97]), unit([-sign * 0.7, -0.7, 0]))
        b.reach(s, np.array([sign * 0.165, self.TRAY + 0.041, 0.60]), hand, unit([sign * 0.5, -1, 0]))
        b.open(s, 14)

    def measure(self, b, u, t):
        return {'knee': b.knee_angle('L'), 'lean': b.lean(), 'elbow': b.elbow_angle('L'), 'plant': b.knee_angle('L') if u < 0.01 else 0.0}
