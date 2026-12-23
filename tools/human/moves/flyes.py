"""Flyes: the arms open and close like a hug. Only the shoulders move, and the small bend in the elbows stays the same."""
import numpy as np

from body import FORWARD, LEFT, SIDES, UP, UPRIGHT, mix, smooth
from gear import Gear
from gym import d_handle, dumbbell, pulley, stack, tower
from moves.overhead import lasting, rest_head, through
from moves.presses import Flat, pin
from rig import axis_angle, rx, ry, unit
from studio import Exercise, Rep, Values


def hug(closed, wide, degrees):
    """Swing an arm this far from `closed` towards `wide`. Returns the upper arm's direction and the way it moves as it closes, which is also
    the way the elbow bends."""
    hinge = np.cross(wide, closed)
    arm = axis_angle(hinge, -degrees) @ unit(closed)
    return arm, unit(np.cross(hinge, arm))


class DumbbellFly(Flat, Exercise):
    """The upper arms swing from over the shoulders to level with them, a little nearer the hips than straight out."""

    id = 'dumbbell-fly'
    clock = Rep('lower-first', ready=0.8, first=2.5, hold=0.3, second=1.5, dip=0.25)
    views = {'front': {'azimuth': 0, 'polar': 58}, 'quarter': {'azimuth': 32, 'polar': 64}, 'side': {'azimuth': 90, 'polar': 80}, 'back': {'azimuth': 0, 'polar': 12}}
    labels = {'front': 'Feet end', 'back': 'Top'}
    defaults = {**Flat.posture, 'elbow': 25.0, 'close': 5.0, 'open': 90.0, 'roll': 0.0}
    numbers = [('{elbow:max}°', 'elbow bend, fixed'), ('{swing:max}°', 'arm swing'), ('2.5 s', 'opening'), ('1.5 s', 'closing')]
    show = {'press': {'view': 'front', 'mark': ['lowerarm01.L', 'lowerarm01.R']}, 'deep': {'view': 'front', 'mark': ['upperarm01.L', 'upperarm01.R']},
            'straight': {'view': 'front', 'mark': ['lowerarm01.L', 'lowerarm01.R']}}
    mistakes = {
        'press': lambda u, t, ex: {'elbow': mix(25, 88, u)},
        'deep': lambda u, t, ex: {'open': 90 + 29 * ex.held(t), 'roll': 15 * ex.held(t), 'arch': 30 + 10 * ex.held(t)},
        'straight': lambda u, t, ex: {'elbow': mix(25, 2 + 1.8 * np.sin(10 * np.pi * t) * smooth((u - 0.7) / 0.3), lasting(ex, t)), 'close': mix(5, -9, lasting(ex, t))},
    }

    @staticmethod
    def held(t):
        """Sinks past the bottom, stays there for half a second and comes back."""
        return float(smooth((t - 2.0) / 1.15) * (1 - smooth((t - 3.65) / 0.7)))

    def setup(self, b):
        self.gear = Gear()
        self.bench(b, self.gear)
        for s, _ in SIDES:
            dumbbell(self.gear.group(f'bell{s}'), 10)
        self.pose(b, 1.0, 0.0, Values(self.defaults))
        level = b.position('upperarm01.L')
        height = {'t': 'tag', 'at': [-0.80, 0.70, -0.65], 'view': 'front', 'side': -1, 'from': 0.85}
        self.guides = [
            {'t': 'line', 'a': [0.30, *level[1:]], 'b': [0.62, *level[1:]], 'view': 'front', 'both': 1, 'from': 0.5},
            {'t': 'path', 'group': 'bellL', 'view': 'front'}, {'t': 'path', 'group': 'bellR', 'view': 'front'},
            {'t': 'path', 'group': 'bellL', 'view': 'side'},
            {'t': 'bones', 'ids': ['upperarm01.*', 'lowerarm01.*', 'wrist.*'], 'both': 1, 'fault': ['press', 'deep', 'straight']},
            # From the side the elbow crosses his chest, so there its label stands still above his hips.
            *[{'t': 'tag', 'at': at, 'text': 'Elbow {elbow}°', 'view': view, 'wrong': {'press': 'Elbows fold', 'straight': 'Elbows locked'}}
              for view, at in (('side', [0, 0.80, -0.20]), ('front', 'lowerarm01.*'))],
            {**height, 'text': 'Arms level', 'tone': 'brass', 'take': 'good'}, {**height, 'text': '', 'wrong': {'deep': 'Arms too low'}},
        ]

    def pose(self, b, u, t, k):
        places = self.lay(b, k)
        pin(b, 1 - u)
        for s, sign in SIDES:
            b.bias[s][0] -= k.roll
            upper, toward = hug(UP, np.array([sign * np.cos(np.radians(10)), 0, np.sin(np.radians(10))]), mix(k.close, k.open, u))
            # The turn, the wrist and the slant across the palm keep the handles in line with the body.
            b.bend(s, upper, toward, k.elbow, turn=mix(80, 90, u), wrist=(0, mix(4, 8, u)), grip=False)
            point, _, frame = b.handle(s, 0.0165, slant=5)
            places[f'bell{s}'] = (point, frame @ ry(30))
        return places

    def measure(self, b, u, t):
        upper = unit(b.position('lowerarm01.L') - b.position('upperarm01.L'))
        out = np.degrees(np.arctan2(np.hypot(upper[0], upper[2]), upper[1]))
        self.home = getattr(self, 'home', out)
        return {'elbow': b.elbow_angle('L'), 'swing': out - self.home, 'knee': b.knee_angle('L')}


def beside(b, s, out, ahead, frame=None):
    """Where an upper arm points in the chest's frame: degrees out from hanging, then degrees in front of the line of the shoulders."""
    out, ahead = np.radians(out), np.radians(ahead)
    return b.way(s, np.sin(out) * np.cos(ahead), -np.cos(out), np.sin(out) * np.sin(ahead), frame=frame)


class CableCrossover(Exercise):
    """Leaning a little into two high cables. Each handle turns in the hand until its strap lines up with the cable."""

    id = 'cable-crossover'
    clock = Rep('lift-first', ready=0.8, first=1.5, hold=0.5, second=2.5)
    views = {'quarter': {'azimuth': 24, 'polar': 78}}
    first_view = 'front'
    lean = 20.0
    # ahead, meet: how far in front of the shoulders the upper arms point at either end. tilt: forearms raised off the sweep.
    defaults = dict(lean=lean, elbow=20.0, ahead=10.0, meet=91.5, tilt=0.0, hips=0.0, arch=0.0)
    numbers = [('{lean:max}°', 'forward lean'), ('{elbow:max}°', 'elbow bend, fixed'), ('0.5 s', 'squeeze'), ('2.5 s', 'opening')]
    show = {'press': {'view': 'front', 'mark': ['lowerarm01.L', 'lowerarm01.R']}, 'rock': {'mark': ['spine02']}, 'behind': {'mark': ['lowerarm01.L']}}
    ROCK = through((0, 20), (0.75, 11), (1.1, 13), (2.2, 42), (2.8, 42), (4.5, 10), (5.3, 20))
    mistakes = {
        'press': lambda u, t, ex: {'elbow': mix(80, 10, smooth(u)), 'tilt': 30 * (1 - u), 'meet': 98.0},
        'rock': lambda u, t, ex: {'lean': float(ex.ROCK(t)), 'hips': -0.0025 * (float(ex.ROCK(t)) - 20)},
        'behind': lambda u, t, ex: {'ahead': 10 - 36 * (1 - smooth(u / 0.7)), 'arch': 12 * (1 - smooth(u / 0.7))},
    }
    guides = [
        {'t': 'path', 'group': 'handleL', 'view': 'front'}, {'t': 'path', 'group': 'handleR', 'view': 'front'},
        {'t': 'path', 'group': 'handleL', 'view': 'side'},
        {'t': 'bones', 'ids': ['upperarm01.*', 'lowerarm01.*', 'wrist.*'], 'both': 1, 'fault': ['press', 'behind']},
        {'t': 'bones', 'ids': ['root', 'spine04', 'spine03', 'spine02', 'spine01', 'neck01'], 'view': 'side', 'fault': ['rock']},
        {'t': 'tag', 'at': 'lowerarm01.*', 'text': 'Elbow {elbow}°', 'view': 'front', 'wrong': {'press': 'Elbows fold'}},
        {'t': 'tag', 'at': 'wrist.*', 'text': 'Hip height', 'view': 'front', 'from': 0.9, 'tone': 'brass', 'take': 'good'},
        {'t': 'tag', 'at': 'spine04', 'text': 'Lean {lean}°', 'view': 'side', 'side': -1, 'wrong': {'rock': 'Body tips forward'}},
        {'t': 'tag', 'at': 'wrist.*', 'text': '', 'view': 'side', 'side': -1, 'to': 0.08, 'wrong': {'behind': 'Hands behind you'}},
    ]
    apart, behind, height, strap = 1.42, 0.40, 2.05, 0.15

    def setup(self, b):
        g = self.gear = Gear()
        self.towers = {}
        for s, sign in SIDES:
            self.towers[s] = tower(g, (sign * self.apart, 0, -self.behind), -LEFT * sign, self.height, name=f'stack{s}')
            d_handle(g.group(f'handle{s}'), width=0.13, depth=self.strap)
            g.cable(self.towers[s]['out'], (f'handle{s}', (0, 0, self.strap + 0.04)))
        g.world.beam((-self.apart, 2.24, -self.behind), (self.apart, 2.24, -self.behind), 0.07, 0.08)
        # The weights hang free even when the arms go too far back, so that is where the cables are measured from.
        self.pose(b, 0.0, 0.0, Values({**self.defaults, **self.mistakes['behind'](0.0, 0.0, self)}))

    def pose(self, b, u, t, k):
        feet = {s: b.foot(s, 0.12, ahead, toes=6) for s, ahead in (('L', 0.225), ('R', -0.225))}
        b.stand(feet, rx(k.lean + k.arch * 0.5), rx(k.lean - k.arch * 0.5), head=rx(k.lean * 0.6), knee=15, z=k.hips)
        b.blades(retract=5, raise_=-4)
        places, frame = {}, rx(self.lean)                 # the arms keep their path in space when the body rocks
        for s, sign in SIDES:
            closed, wide = beside(b, s, 57, k.meet, frame), beside(b, s, 87, k.ahead, frame)
            upper, toward = hug(closed, wide, np.degrees(np.arccos(closed @ wide)) * (1 - u))
            toward = axis_angle(upper, -sign * k.tilt) @ toward
            fore = upper * np.cos(np.radians(k.elbow)) + toward * np.sin(np.radians(k.elbow))
            hinge = np.cross(upper, toward)
            grip = b.blade(s, upper) + upper * b.upper + fore * (b.fore + b.HAND)
            cable = self.towers[s]['out'] - grip
            palm = unit(fore * (fore @ cable) - cable)                # pushes straight against the pull of the cable
            turn = np.degrees(np.arctan2(palm @ np.cross(hinge, fore), palm @ hinge * sign))
            b.bend(s, upper, toward, k.elbow, turn=turn, grip=False)
            point, axis, _ = b.handle(s, 0.0155, slant=0)
            line = self.towers[s]['out'] - point
            z = unit(line - axis * (line @ axis))
            places[f'handle{s}'] = (point, np.stack([np.cross(axis, z), axis, z], axis=1))
            places.update(self.pulled(self.towers[s], point + z * (self.strap + 0.04), f'stack{s}'))
        return places

    def measure(self, b, u, t):
        up = b.chest @ UP
        return {'elbow': b.elbow_angle('L'), 'lean': np.degrees(np.arctan2(up[2], up[1])), 'knee': b.knee_angle('L')}


# ---------------------------------------------------------------- the fly machine, used both ways round

HANDLE = 0.98                                   # height of the middle of the handles
PIVOT = np.array([0.20, 0.06])                  # the arms' shafts: out from the middle, and in front of the pad
ARM, CRANK, CAM = 0.59, 0.13, 0.115             # lengths from shaft to tube and from tube to handle, and the radius the cable winds on
ARM_Y, CAM_Y, BOOM_Y = 1.51, 1.565, 1.63


def fly_station(g, face, seat, head=True):
    """A pin-loaded fly machine. `face` is 1 when the lifter sits with his back to the pad, and -1 when he turns round to face it.

    Each arm turns on an upright shaft above the shoulder (groups armL and armR), where a cam winds in the cable that lifts the stack. The
    handle hangs from the arm's end on a tube that swivels (gripL and gripR), so it lines itself up with arms of any length. The seat slides
    on its post (group seat). The upper pad is for the head and comes off when he faces the machine.
    """
    w, back, wheel = g.world, -0.86, 0.045
    at = lambda x, y, z: np.array([x, y, face * z])  # noqa: E731
    info = stack(g, at(0, 0, back), FORWARD * face, 1.58, width=0.40, lifted=5, frame=False)
    # Tower, boom and base
    for side in (1, -1):
        x = side * PIVOT[0]
        w.beam(at(x, 0.02, back), at(x, BOOM_Y + 0.04, back), 0.06, 0.08)
        w.beam(at(x, 0.03, back - 0.24), at(x, 0.03, back + 0.27), 0.06, 0.05)
        w.beam(at(x, BOOM_Y, back), at(x, BOOM_Y, PIVOT[1] + 0.05), 0.06, 0.08)
        w.beam(at(x, 1.30, back + 0.02), at(x, BOOM_Y - 0.02, back + 0.30), 0.045, 0.05)
        w.rod(at(x, BOOM_Y + 0.035, PIVOT[1]), at(x, BOOM_Y + 0.056, PIVOT[1]), 0.030, 'chrome')
        w.rod(at(x, BOOM_Y + 0.056, PIVOT[1]), at(x, BOOM_Y + 0.062, PIVOT[1]), 0.018, 'brass')
    for y, z in ((BOOM_Y, back), (0.06, back), (BOOM_Y, -0.42), (BOOM_Y, PIVOT[1])):
        w.beam(at(-PIVOT[0], y, z), at(PIVOT[0], y, z), 0.06, 0.06)
    w.beam(at(0, 0.05, back), at(0, 0.05, 0.38), 0.08, 0.06)
    w.beam(at(-0.28, 0.03, 0.38), at(0.28, 0.03, 0.38), 0.07, 0.05)
    # Pads on their upright
    lean = rx(-3 * face)
    pads = [(0.62, 1.00)] + ([(1.015, 1.385)] if head else [])
    w.beam(at(0, 0.05, -0.20), at(0, pads[-1][1] - 0.10, -0.20), 0.07, 0.07)
    for low, high in pads:
        middle = at(0, 0.46, 0) + lean @ np.array([0, (low + high) / 2 - 0.46, 0])
        w.box((0.30, high - low, 0.075), middle + lean @ at(0, 0, -0.0375), lean, 'pad', 0.030)
        w.box((0.18, high - low - 0.08, 0.014), middle + lean @ at(0, 0, -0.080), lean, 'frame', 0.005)
        w.beam(middle + lean @ at(0, 0, -0.085), at(0, middle[1], -0.20), 0.05, 0.05)
    # Seat
    w.beam(at(0, 0.05, 0.18), at(0, 0.15, 0.18), 0.085, 0.085)
    w.rod(at(0.042, 0.118, 0.18), at(0.068, 0.118, 0.18), 0.008, 'chrome')
    w.rod(at(0.068, 0.118, 0.18), at(0.092, 0.118, 0.18), 0.016, 'brass')
    move = g.group('seat')
    move.box((0.38, 0.07, 0.37), at(0, seat - 0.035, 0.18), None, 'pad', 0.028)
    move.box((0.22, 0.014, 0.24), at(0, seat - 0.077, 0.18), None, 'frame', 0.004)
    move.beam(at(0, 0.10, 0.18), at(0, seat - 0.075, 0.18), 0.062, 0.062)
    for s, sign in SIDES:
        arm, grip, end = g.group(f'arm{s}'), g.group(f'grip{s}'), LEFT * sign * ARM
        arm.beam((0, 0, 0), end, 0.05, 0.05)
        arm.rod((0, -0.040, 0), (0, BOOM_Y - 0.04 - ARM_Y, 0), 0.034, 'iron')
        pulley(arm, (0, CAM_Y - ARM_Y, 0), UP, CAM / 0.9)
        arm.rod(end - UP * 0.036, end + UP * 0.036, 0.033, 'iron')
        arm.rod(end + UP * 0.036, end + UP * 0.042, 0.018, 'brass')
        tube = -LEFT * sign * CRANK
        grip.rod(tube - UP * 0.125, tube + UP * (ARM_Y - 0.03 - HANDLE), 0.019, 'steel', ghost=False)
        grip.tube([tube + UP * 0.095, UP * 0.095, -UP * 0.095, tube - UP * 0.095], 0.0115, 'steel', bend=0.028, ghost=False)
        grip.rod(-UP * 0.066, UP * 0.066, 0.0165, 'rubber', ghost=False)
        # The cable: from the stack over a wheel, forward to the outer side of the cam and round it
        top, shaft = at(sign * 0.07, CAM_Y, back), at(sign * PIVOT[0], CAM_Y, PIVOT[1])
        line = shaft - top
        far = np.linalg.norm(line)
        way = axis_angle(UP, sign * face * np.degrees(np.arcsin(CAM / far))) @ line / far
        meet = top + way * np.sqrt(far ** 2 - CAM ** 2)
        hub = top + way * wheel - UP * wheel
        pulley(w, hub, np.cross(UP, way), wheel)
        g.group('stack').rod(info['head'] * [0, 1, 1] + LEFT * sign * 0.07 - UP * 0.085, info['head'] * [0, 1, 1] + LEFT * sign * 0.07, 0.009, 'chrome')
        over = [hub + wheel * (UP * np.sin(a) - way * np.cos(a)) for a in np.radians((0, 22, 45, 68, 90))]
        wound = [shaft + axis_angle(UP, -sign * face * a) @ (meet - shaft) for a in range(0, 121, 15)]
        g.cable(('stack', info['head'] * [0, 1, 1] + LEFT * sign * 0.07), *over, *wound)


def linkage(hand, face):
    """How the machine's arm and its handle stand for a hand at (out from the middle, forward): both angles run from straight out to the side
    (0) to straight ahead (90)."""
    line = np.asarray(hand) - PIVOT * [1, face]
    far = np.clip(np.linalg.norm(line), ARM - CRANK + 1e-4, ARM + CRANK - 1e-4)
    arm = np.arctan2(line[1], line[0]) - face * np.arccos((ARM ** 2 + far ** 2 - CRANK ** 2) / (2 * ARM * far))
    tube = PIVOT * [1, face] + ARM * np.array([np.cos(arm), np.sin(arm)])
    return np.degrees(arm), np.degrees(np.arctan2(hand[1] - tube[1], hand[0] - tube[0]))


class FlyMachine(Exercise):
    """Seated with level arms. The arms are posed by angle, so the elbow bend holds, and the machine follows the hands."""

    face, seat = 1, 0.52
    # wide, shut: how far forward of straight out the upper arms are at either end. drop: how much too low the seat is. rock: how far the trunk tips
    # off the pad. notch: how much further back the machine's arms are set to rest.
    defaults = dict(elbow=20.0, wide=0.0, shut=90.0, drop=0.0, shrug=0.0, rock=0.0, arch=0.0, roll=0.0, notch=0.0)

    def setup(self, b):
        self.gear = Gear()
        fly_station(self.gear, self.face, self.seat, self.face > 0)
        self.include = [[0, 1.66, -0.95 * self.face], [0, 0, -1.08 * self.face]]          # room for the weight stack
        self.rest = 0.0
        self.pose(b, 0.0, 0.0, Values(self.defaults))
        self.rest = self.turned

    def arm(self, b, s, sign, ahead, elbow):
        """A level arm holding its handle, with the upper arm this many degrees forward of straight out. Returns where the handle is."""
        a, slope = np.radians(ahead), 0.0
        toward = np.array([-sign * np.sin(a), 0, np.cos(a)])
        for _ in range(5):
            upper = np.array([sign * np.cos(a) * np.cos(slope), np.sin(slope), np.sin(a) * np.cos(slope)])
            tip = np.degrees(-slope * np.cos(np.radians(elbow)))
            point, _, _ = b.bend(s, upper, toward, elbow, turn=90, wrist=(0, tip), radius=0.0165, grip=False)
            slope += (HANDLE - point[1]) / (b.upper + b.fore + b.HAND)
        b.wrap(s, point, UP, 0.0165)
        return point

    def machine(self, hands, k):
        """The moving parts for hands at these places."""
        places = {'seat': (-UP * k.drop, UPRIGHT)}
        for s, sign in SIDES:
            x, z = hands[s][0] * sign, hands[s][2]
            arm, grip = linkage((x, z), self.face)
            places[f'arm{s}'] = (np.array([sign * PIVOT[0], ARM_Y, self.face * PIVOT[1]]), ry(-sign * arm))
            places[f'grip{s}'] = (np.array([hands[s][0], HANDLE, z]), ry(-sign * grip))
        self.turned = arm
        places['stack'] = (UP * max(0.015 + CAM * np.radians(self.face * (arm - self.rest) + k.notch), 0.0), UPRIGHT)
        return places

    def measure(self, b, u, t):
        upper = b.position('lowerarm01.L') - b.position('upperarm01.L')
        ahead = np.degrees(np.arctan2(upper[2], upper[0]))
        self.home = getattr(self, 'home', ahead)
        return {'elbow': b.elbow_angle('L'), 'sweep': abs(ahead - self.home), 'knee': b.knee_angle('L')}


LEVEL = {'t': 'line', 'a': 'upperarm01.*', 'b': {'bone': 'upperarm01.*', 'p': [0.62, 0, 0], 'world': 1}, 'view': 'front', 'both': 1}
PATHS = [{'t': 'path', 'group': f'grip{s}', 'view': view} for s, view in (('L', 'front'), ('R', 'front'), ('L', 'side'))]
TRUNK = ['root', 'spine04', 'spine03', 'spine02', 'spine01', 'neck01']
ARMS = ['upperarm01.*', 'lowerarm01.*', 'wrist.*']


class PecDeck(FlyMachine):
    id = 'pec-deck'
    clock = Rep('lift-first', ready=0.8, first=1.5, hold=0.5, second=2.5)
    views, labels = {'back': {'azimuth': 0, 'polar': 40}}, {'back': 'Top'}
    numbers = [('{elbow:max}°', 'elbow bend, fixed'), ('{sweep:max}°', 'arm sweep'), ('0.5 s', 'squeeze'), ('2.5 s', 'opening')]
    show = {'lean': {'mark': ['spine02']}, 'far': {'view': 'back', 'mark': ['upperarm01.L', 'upperarm01.R']},
            'high': {'view': 'front', 'mark': ['shoulder01.L', 'shoulder01.R']}}
    mistakes = {
        'lean': lambda u, t, ex: {'rock': 17 * smooth((u - 0.5) / 0.5)},
        'far': lambda u, t, ex: {'wide': -30 * (1 - smooth(u / 0.7)), 'arch': 12 * (1 - smooth(u / 0.7)), 'roll': 12 * (1 - smooth(u / 0.7)), 'notch': 30.0},
        'high': lambda u, t, ex: {'drop': 0.24, 'shrug': 9.0},
    }
    guides = [
        *PATHS, {**LEVEL, 'to': 0.5},
        {'t': 'bones', 'ids': ARMS, 'both': 1, 'fault': ['far', 'high']},
        {'t': 'bones', 'ids': TRUNK, 'view': 'side', 'fault': ['lean']},
        {'t': 'tag', 'at': 'lowerarm01.*', 'text': 'Elbow {elbow}°', 'view': 'front', 'wrong': {'far': 'Too far back', 'high': 'Arms slope up'}},
        {'t': 'tag', 'at': [0, 0.80, -0.24], 'text': 'Back on the pad', 'view': 'side', 'side': -1, 'tone': 'brass', 'wrong': {'lean': 'Back off the pad'}},
    ]

    def sit(self, b, k):
        b.sit(self.seat - k.drop, back=(np.array([0, 0.46, 0]), 3), arch=5 + k.arch)
        if k.rock:
            hips = (b.position('upperleg01.L') + b.position('upperleg01.R')) / 2
            b.trunk(hips, rx(0.8 * k.rock - 0.75), rx(k.rock - 5.75))
        for s, sign in SIDES:
            b.leg_to(s, b.foot(s, 0.20, 0.51, toes=10), knee=unit([sign * 0.15, 0.6, 1]))
        rest_head(b, 8 - 1.2 * k.rock - 0.8 * k.arch, nod=0.3 * k.rock)

    def pose(self, b, u, t, k):
        self.sit(b, Values({**k, 'rock': 0.0}))
        b.blades(retract=mix(9, 14, u) - k.roll, raise_=k.shrug - 6)
        hands = {s: self.arm(b, s, sign, mix(k.wide, k.shut, u), k.elbow) for s, sign in SIDES}
        if k.rock:                          # the machine stays where it was, so his elbows fold as his chest comes forward
            self.sit(b, k)
            b.blades(retract=mix(9, 14, u) - 0.6 * k.rock, raise_=-6)
            for s, sign in SIDES:
                b.hold(s, hands[s], UP, None, -LEFT * sign, unit([sign, -0.02 * k.rock, 0]), radius=0.0165)
        return self.machine(hands, k)


class ReversePecDeck(FlyMachine):
    """The same machine turned round: he sits facing the pad, and the stack is in front of him."""

    id = 'reverse-pec-deck'
    clock = Rep('lift-first', ready=0.8, first=1.2, hold=0.5, second=2.0)
    views = {'quarter': {'azimuth': 145, 'polar': 72}, 'front': {'azimuth': 180, 'polar': 30}}
    order, labels = ('back', 'quarter', 'side', 'front'), {'front': 'Top'}
    face, seat = -1, 0.42
    defaults = {**FlyMachine.defaults, 'elbow': 12.0, 'wide': -5.0, 'shut': 85.0}
    numbers = [('{sweep:max}°', 'arm sweep, front to side'), ('{elbow:max}°', 'elbow bend, held all rep'), ('2 s', 'return')]
    show = {'seat': {'view': 'back', 'mark': ['shoulder01.L', 'shoulder01.R']}, 'chest': {'mark': ['spine02']},
            'bend': {'view': 'front', 'mark': ['lowerarm01.L', 'lowerarm01.R']}}
    mistakes = {
        'seat': lambda u, t, ex: {'drop': 0.19, 'shrug': 9.0},
        'chest': lambda u, t, ex: {'rock': 15 * smooth((u - 0.35) / 0.55)},
        'bend': lambda u, t, ex: {'elbow': mix(12, 72, smooth(u / 0.9)), 'wide': -14.0},
    }
    guides = [
        *PATHS, {**LEVEL, 'from': 0.5},
        {'t': 'bones', 'ids': ARMS, 'both': 1, 'fault': ['seat', 'bend']},
        {'t': 'bones', 'ids': TRUNK, 'view': 'side', 'fault': ['chest']},
        {'t': 'tag', 'at': 'lowerarm01.*', 'text': 'Elbow {elbow}°', 'view': 'front', 'wrong': {'bend': 'Elbows fold', 'seat': 'Arms slope up'}},
        {'t': 'tag', 'at': [0, 0.76, 0.27], 'text': 'Chest on the pad', 'view': 'side', 'tone': 'brass', 'wrong': {'chest': 'Chest off the pad'}},
    ]

    def sit(self, b, k):
        pelvis, chest = rx(7.5), rx(-2.5)
        b.trunk((0, 0.5, 0), pelvis, chest, head=UPRIGHT)
        for s, _ in SIDES:
            b.leg_by(s, flex=88, knee=88, out=16, frame=UPRIGHT)
        b.settle()
        b.press_onto(((0, self.seat - k.drop, 0), UP, b.seat()), ((0, 0.46, 0), rx(3) @ -FORWARD, b.front()), sink=0.014)
        if k.rock:
            hips = (b.position('upperleg01.L') + b.position('upperleg01.R')) / 2
            b.trunk(hips, pelvis @ rx(-0.8 * k.rock), chest @ rx(-k.rock), head=rx(-0.5 * k.rock))
        for s, sign in SIDES:
            b.leg_to(s, b.foot(s, 0.25, 0.30, toes=14), knee=unit([sign * 0.3, 0.6, 1]))

    def pose(self, b, u, t, k):
        self.sit(b, k)
        b.blades(retract=mix(2, 5, smooth((u - 0.6) / 0.4)), raise_=k.shrug - 6)          # the shoulder blades follow the arms, and only at the end
        return self.machine({s: self.arm(b, s, sign, mix(k.shut, k.wide, u), k.elbow) for s, sign in SIDES}, k)
