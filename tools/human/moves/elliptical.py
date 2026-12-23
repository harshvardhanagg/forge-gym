"""The cross trainer: shoes flat on pedals that travel a flattened oval, hands on handles driven by the same linkage."""
import numpy as np

from body import LEFT, SIDES, UP
from gear import Gear
from gym import Placed
from moves.cardio import wave
from rig import rx, ry, rz, unit
from studio import Cycle, Exercise

# The linkage, seen from the side as (height, forward). A long arm under each shoe is carried by the crank behind and by a wheel on a
# rail in front, so the pedal between them follows an oval. A short link joins the wheel's axle to the foot of a handle that turns on
# the column, which sends each handle forward as the pedal on its own side goes back.
CRANK, AXLE = 0.225, np.array([0, 0.33, -0.78])
ARM, RAIL = 1.15, 0.135                     # length of the arm, height of the wheel's middle
PEDAL, RISE, SLOPE = 0.34, 0.045, 7.0       # the pedal's place along the arm from the wheel, its height above the arm, and its average tilt
PIVOT, LOWER, LINK = np.array([0, 0.93, 0.59]), 0.76, 0.24
LEVEL = np.degrees(np.arcsin((AXLE[1] - RAIL) / ARM))
STANCE, SIDE = 0.100, 0.215                 # shoes and handles, from the middle of the machine
BAR = np.array([0, 1.05, 0.50])             # the fixed handles
HANDLE = ((0, 0), (0.14, 0), (0.40, -0.085), (0.66, -0.085), (0.88, -0.035))        # (up, forward) from the pivot


def linkage(phase):
    """Where one side's parts are: arm, pedal, link and handle as (position, rotation). Phase 0 is the pedal furthest forward, then it goes down."""
    a = 2 * np.pi * phase
    pin = AXLE + CRANK * np.array([0, -np.sin(a), np.cos(a)])
    tilt = np.arcsin((pin[1] - RAIL) / ARM)
    wheel = np.array([0, RAIL, pin[2] + ARM * np.cos(tilt)])
    arm = rx(np.degrees(tilt))
    # The handle's foot is one link ahead of the wheel and one lower arm below the pivot.
    line = wheel - PIVOT
    far = np.linalg.norm(line)
    swing = np.arctan2(line[2], -line[1]) + np.arccos((LOWER ** 2 + far ** 2 - LINK ** 2) / (2 * LOWER * far))
    handle = rx(-np.degrees(swing))
    foot = PIVOT + handle @ np.array([0, -LOWER, 0])
    link = rx(-np.degrees(np.arctan2(foot[1] - wheel[1], foot[2] - wheel[2])))
    pedal = wheel + arm @ np.array([0, RISE, -PEDAL * ARM]), arm @ rx(SLOPE - LEVEL)
    return {'arm': (wheel, arm), 'pedal': pedal, 'link': (wheel, link), 'handle': (PIVOT, handle)}


def grip_at(height):
    """A point on the handle's middle line this far above the pivot, and the direction the handle runs there."""
    ups, aheads = np.array(HANDLE).T
    i = np.clip(np.searchsorted(ups, height) - 1, 0, len(ups) - 2)
    return np.array([0, height, np.interp(height, ups, aheads)]), unit([0, ups[i + 1] - ups[i], aheads[i + 1] - aheads[i]])


def trainer(g):
    """A rear-drive cross trainer. Moving groups: crank, and for each side arm, link and handle."""
    w = g.world
    # Base: one long beam, a foot across each end, and the rails the wheels run on
    w.beam((0, 0.062, -1.00), (0, 0.062, 0.78), 0.075, 0.055)
    for z in (-0.98, 0.76):
        w.rod((-0.30, 0.036, z), (0.30, 0.036, z), 0.030, 'frame')
        for side in (1, -1):
            w.rod((side * 0.30, 0.036, z), (side * 0.325, 0.036, z), 0.034, 'rubber')
    for z in (0.10, 0.60):
        w.beam((-0.135, 0.062, z), (0.135, 0.062, z), 0.05, 0.035)
    for side in (1, -1):
        w.box((0.052, 0.022, 0.60), (side * STANCE, 0.089, 0.35), None, 'steel', 0.005)
        for z in (0.055, 0.645):
            w.box((0.056, 0.060, 0.016), (side * STANCE, 0.108, z), None, 'rubber', 0.006)
    # Drive housing between the two crank discs
    w.lathe([(0.001, -0.046), (0.262, -0.046), (0.284, -0.030), (0.284, 0.030), (0.262, 0.046), (0.001, 0.046)], AXLE, LEFT, 'plastic')
    w.box((0.086, 0.20, 0.34), AXLE + [0, -0.165, 0.02], None, 'plastic', 0.03)
    w.rod(AXLE - LEFT * 0.070, AXLE + LEFT * 0.070, 0.030, 'chrome')
    # Column, pivot and console
    top = np.array([0, 1.36, 0.545])
    w.beam((0, 0.06, 0.70), top, 0.07, 0.095)
    w.box((0.115, 0.13, 0.14), (0, 0.10, 0.695), None, 'plastic', 0.03)
    w.rod(PIVOT - LEFT * (SIDE + 0.02), PIVOT + LEFT * (SIDE + 0.02), 0.014, 'chrome')
    w.rod(PIVOT - LEFT * 0.075, PIVOT + LEFT * 0.075, 0.036, 'plastic')
    w.beam(BAR + [0, -0.01, 0.10], BAR, 0.045, 0.035)
    w.rod(BAR - LEFT * 0.185, BAR + LEFT * 0.185, 0.0155, 'rubber', ghost=False)
    for side in (1, -1):
        w.rod(BAR + LEFT * side * 0.185, BAR + LEFT * side * 0.194, 0.0175, 'brass', ghost=False)
    face = Placed(w, top + [0, 0.075, -0.010], rx(30))              # leans back to face his eyes
    face.box((0.30, 0.225, 0.045), (0, 0, 0), None, m='plastic', r=0.020)
    face.box((0.225, 0.130, 0.005), (0, 0.022, -0.0225), None, m='screen', r=0.0024)
    for i, tall in enumerate((0.026, 0.044, 0.060, 0.040, 0.068, 0.052, 0.030)):
        face.box((0.015, tall, 0.004), ((i - 3) * 0.026, -0.022 + tall / 2, -0.0250), None, m='brass', r=0.0018)
    for i in range(3):
        face.rod(((i - 1) * 0.062, -0.078, -0.0215), ((i - 1) * 0.062, -0.078, -0.0265), 0.0125, 'steel')
    # Crank: a disc on each side of the housing with its pin half a turn from the other's
    crank = g.group('crank')
    for side in (1, -1):
        x = LEFT * side * 0.058
        crank.lathe([(0.001, -0.006), (0.250, -0.006), (0.258, -0.002), (0.258, 0.002), (0.250, 0.006), (0.001, 0.007)], x, LEFT * side, 'iron')
        crank.lathe([(0.240, 0), (0.250, 0.0005), (0.250, 0.0025), (0.240, 0.003)], x * 1.11, LEFT * side, 'brass')
        pin = np.array([0, 0, side * CRANK])
        crank.rod(pin + x, pin + LEFT * side * 0.134, 0.014, 'chrome')
        crank.rod(x * 1.05, x * 1.36, 0.045, 'plastic')
        for turn in (60, 120, 180, 240, 300):
            spot = rx(turn) @ pin * 0.68
            crank.rod(spot + x * 1.05, spot + x * 1.14, 0.026, 'plastic')
    for s, side in SIDES:
        arm = g.group(f'arm{s}')
        arm.beam((0, 0, 0.012), (0, 0, -ARM - 0.02), 0.042, 0.055)
        arm.rod((-0.029, 0, -ARM), (0.029, 0, -ARM), 0.040, 'plastic')
        arm.rod((-0.024, 0, 0), (0.024, 0, 0), 0.0345, 'rubber')
        arm.rod((-0.032, 0, 0), (side * (SIDE + 0.040 - STANCE), 0, 0), 0.011, 'chrome')
        pedal = Placed(arm, (0, RISE, -PEDAL * ARM), rx(SLOPE - LEVEL))
        pedal.box((0.158, 0.020, 0.370), (0, -0.012, 0), None, m='plastic', r=0.008)
        pedal.box((0.138, 0.004, 0.345), (0, -0.0025, 0), None, m='rubber', r=0.0018)
        for edge in (1, -1):
            pedal.box((0.010, 0.030, 0.350), (edge * 0.077, 0.002, 0), None, m='plastic', r=0.0045)
        pedal.box((0.158, 0.046, 0.012), (0, 0.010, 0.180), None, m='plastic', r=0.005)
        pedal.box((0.050, 0.030, 0.20), (0, -0.032, 0), None, m='frame', r=0.006)
        link = g.group(f'link{s}')
        link.beam((0, 0, -0.016), (0, 0, LINK + 0.016), 0.012, 0.036, 'steel', 0.005)
        handle = g.group(f'handle{s}')
        handle.rod((-0.022, 0, 0), (0.022, 0, 0), 0.032, 'plastic', ghost=False)
        handle.tube([(0, 0, 0), (0, -LOWER, 0)], 0.0185, 'frame')
        handle.rod((-0.020, -LOWER, 0), (side * 0.040, -LOWER, 0), 0.013, 'chrome')
        handle.tube([(0, up, ahead) for up, ahead in HANDLE], 0.0155, 'steel', bend=0.07, ghost=False)
        for low, high in ((0.420, 0.640), (0.695, 0.865)):
            handle.tube([grip_at(low)[0], grip_at(high)[0]], 0.0172, 'rubber', bend=0, ghost=False)
        end, run = grip_at(0.88)
        handle.rod(end, end + run * 0.010, 0.0185, 'brass', ghost=False)


class Elliptical(Exercise):
    id = 'elliptical'
    # Five turns in 5.5 s is 110 steps a minute. Phase 0 is the left pedal furthest forward, because the left side is the near one.
    clock = Cycle(('press', 'return'), 1.1, 5)
    fps = 30
    planted = ()                # the pedals carry the feet
    first_view = 'quarter'
    views = {'quarter': {'azimuth': 52, 'polar': 78}}
    GRIP = 0.0172
    # The hips' small rise and fall were fitted so the knee opens steadily through the press and never locks.
    defaults = dict(
        height=1.1497, rise=0.021, late=0.008, back=0.0315, drift=0.025, sway=0.010, pelvis=5.0, chest=8.3, nod=1.0, twist=4.0, yaw=3.0, rock=0.0,
        heel=0.0, knee_out=0.06, hand=0.51, flare=0.30, shrug=-3.0, fixed=0.0, spread=(0.2, 0.45, 0.7, 0.9, 1.0),
    )
    mistakes = {
        'lean': lambda u, t, ex: dict(
            fixed=1.0, back=0.122, height=1.135, rise=0.010, drift=0.010, pelvis=14.0, chest=34.0, nod=36.0, twist=0.0, shrug=10.0, spread=(0.08, 0.25, 0.5, 0.82, 1.0)),
        'toes': lambda u, t, ex: dict(heel=17.0, back=-0.035, height=1.170, rise=0.036, late=0.012),
        'grip': lambda u, t, ex: dict(hand=0.755, flare=1.25, shrug=21.0, rock=10.0, twist=16.0),
    }
    numbers = [('110', 'steps a minute'), ('{knee:start}°', 'knee bend, foot in front'), ('{knee:min}°', 'knee bend, foot behind'), ('{lean:start}°', 'forward lean')]

    show = {'lean': {'mark': ['root']}, 'toes': {'mark': ['foot.L']}, 'grip': {'view': 'front', 'mark': ['shoulder01.L', 'shoulder01.R']}}
    guides = [
        {'t': 'path', 'group': 'armL', 'p': [0, RISE, -PEDAL * ARM], 'view': 'side'},
        {'t': 'bones', 'ids': ['root', 'spine04', 'spine02', 'neck01'], 'view': 'side', 'fault': ['lean']},
        {'t': 'bones', 'ids': ['upperleg01.*', 'lowerleg01.*', 'foot.*'], 'view': 'side', 'fault': ['toes']},
        {'t': 'tag', 'at': [0, 0.84, 0.37], 'text': 'Knee {knee}°', 'view': 'side', 'side': 1, 'wrong': {'toes': 'Heels up'}},
        {'t': 'tag', 'at': 'spine02', 'text': 'Lean {lean}°', 'view': 'side', 'side': -1, 'wrong': {'lean': 'Leaning on the arms'}},
        {'t': 'bones', 'ids': ['upperarm01.*', 'lowerarm01.*', 'wrist.*'], 'view': 'front', 'both': 1, 'fault': ['grip']},
        {'t': 'tag', 'at': [0.36, 1.66, 0], 'text': 'Shoulders low', 'view': 'front', 'tone': 'brass', 'wrong': {'grip': 'Shoulders up'}},
    ]

    def setup(self, b):
        self.gear = Gear()
        trainer(self.gear)
        self.include = [(0.3, 0, -1.0), (-0.3, 0, -1.0), (0.3, 0, 0.8), (-0.3, 0, 0.8), (0, 0.62, -0.80), (0, 1.50, 0.60)]

    def carriage(self, p, k):
        """Hips, pelvis, chest and head. Both legs share the hips, so they rise and fall twice a turn."""
        a = 4 * np.pi * p
        hips = np.array([k.sway * wave(p, 0.25), k.height + k.rise * np.cos(a) + k.late * np.sin(a), -k.back + k.drift * np.sin(a)])
        lean = k.rock * wave(p)
        return hips, ry(-k.yaw * wave(p)) @ rx(k.pelvis), rz(lean) @ ry(k.twist * wave(p)) @ rx(k.chest), rz(0.4 * lean) @ rx(k.nod)

    def shoe(self, b, s, pedal, k):
        """The shoe on its pedal: flat, or up on the ball of the foot with the toes still flat."""
        sign = 1 if s == 'L' else -1
        at, turn = pedal
        flat = b.foot(s, STANCE, -0.060, toes=2, heel=k.heel)
        ankle = at * [0, 1, 1] + turn @ (flat['ankle'] * [0, 1, 1]) + LEFT * sign * STANCE
        return {**flat, 'ankle': ankle, 'turn': turn @ flat['turn'], 'toe': turn @ flat['toe']}

    def hands(self, b, parts, k):
        for s, sign in SIDES:
            elbow = unit([sign * k.flare, -1, -0.30])
            if k.fixed:
                b.hold(s, BAR + LEFT * sign * 0.135, LEFT, None, -UP, unit([sign * 0.5, -1, 0]), radius=0.0155)
                continue
            (at, turn), (spot, run) = parts[s]['handle'], grip_at(k.hand)
            b.hold(s, at + turn @ spot + LEFT * sign * SIDE, turn @ run, None, -LEFT * sign, elbow, radius=self.GRIP)

    def pose(self, b, u, t, k):
        p = t / self.clock.period
        parts = {s: linkage(p + (0.0 if s == 'L' else 0.5)) for s, _ in SIDES}
        hips, pelvis, chest, head = self.carriage(p, k)
        b.trunk(hips, pelvis, chest, head, spread=k.spread)
        b.blades(retract=2, raise_=k.shrug)
        places = {'crank': (AXLE, rx(360 * p))}
        for s, sign in SIDES:
            b.leg_to(s, self.shoe(b, s, parts[s]['pedal'], k), knee=unit([sign * k.knee_out, 0, 1]))
            for name, x in (('arm', STANCE), ('link', SIDE + 0.033), ('handle', SIDE)):
                at, turn = parts[s][name]
                places[name + s] = (at + LEFT * sign * x, turn)
        self.hands(b, parts, k)
        return places

    def measure(self, b, u, t):
        return {'knee': b.knee_angle('L'), 'lean': b.lean(), 'elbow': b.elbow_angle('L')}
