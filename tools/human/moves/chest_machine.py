"""The seated chest press: two levers that turn on a low shaft carry the handles straight ahead, and a crank on the shaft lifts the weights behind him."""
import numpy as np
from scipy.interpolate import PchipInterpolator

from body import FORWARD, LEFT, SIDES, UP, UPRIGHT, mix, smooth
from gear import Gear
from gym import Placed, pulley, stack
from rig import axis_angle, rx, ry, unit
from studio import Exercise, Rep, Values

SEAT, RECLINE = 0.46, 8.0                       # height of the seat, and how far the back pad leans back
PIVOT = np.array([0, 0.22, 0.405])              # the shaft behind his calves, under the middle of the handles' path
LEVER, CRANK = 0.283, np.array([0.245, 0, -0.34])       # how far out the levers stand, and where the crank pulls the cable when they are upright
GRIP, RADIUS = 0.352, 0.0172                    # how far out the hands hold, and the handles' thickness


def curve(*points):
    """A smooth line through (time, value) points."""
    return PchipInterpolator(*np.array(points, float).T)


def rest_head(b, back):
    """Slide the head straight back, like a drawer, towards the pad. The eyes stay level."""
    for bone, share in (('neck01', 0.85), ('neck02', 1.0), ('neck03', 0.9)):
        b.set(bone, b.chest @ rx(-back * share))
    b.set('head', UPRIGHT)
    b.set('jaw', UPRIGHT)


def fingers_together(b, s, ways=(-4, 5, 11, 15)):
    """The lifter's fingers rest spread apart; this turns the first to the little finger back side by side."""
    for f, way in enumerate(ways, 2):
        for j in (1, 2, 3):
            name = f'finger{f}-{j}.{s}'
            b.set(name, b.r(name) @ axis_angle(b.hand[s][1], way * (1 if s == 'L' else -1)))


def push_grip(b, s, point, elbow, back=8, share=0.6, deep=0.022):
    """Palm down on a level handle, which lies on the heel of the hand in line with the forearm. The hand follows the forearm's slope and most
    of its sideways lean."""
    fore = FORWARD
    for _ in range(6):
        up = np.arctan2(fore[1], fore[2]) + np.radians(back)
        along, palm = unit([fore[0] / fore[2] * share, np.sin(up), np.cos(up)]), np.array([0, -np.cos(up), np.sin(up)])
        fore = b._fore(s, point, along, palm, elbow, RADIUS, deep)
    b.hold(s, point, LEFT, along, palm, elbow, radius=RADIUS, deep=deep)
    fingers_together(b, s)


def press_station(g, handle, headrest=0.92):
    """The machine, all in one line: stack, back pad, seat and shaft on one base beam. The levers (group 'arms') are built upright, with the
    handles `handle` above the shaft. The seat slides on its post (group 'seat')."""
    w, front, middle, rear, top, r = g.world, -0.275, -0.475, -0.675, 1.50, 0.04
    info = stack(g, (0, 0, middle), LEFT, top, width=0.40, lifted=5, frame=False)
    w.beam((0, 0.03, rear), (0, 0.03, 0.36), 0.08, 0.06)
    for z, half in ((rear, 0.28), (0.355, 0.34)):
        w.beam((-half, 0.03, z), (half, 0.03, z), 0.07, 0.06)
        w.rod((-half - 0.012, 0.03, z), (half + 0.012, 0.03, z), 0.026, 'rubber')
    for z in (front, rear):
        w.beam((0, 0.05, z), (0, top, z), 0.07, 0.07)
    w.beam((0, top, rear - 0.035), (0, top, front + 0.035), 0.085, 0.07)
    # Back pad on two brackets from the tower
    back = Placed(w, (0, SEAT, 0), rx(-RECLINE))
    back.box((0.30, headrest - 0.03, 0.075), (0, (headrest + 0.03) / 2, -0.0375), m='pad', r=0.030)
    back.box((0.19, headrest - 0.14, 0.014), (0, (headrest + 0.03) / 2, -0.081), m='frame', r=0.005)
    for h in (0.17, 0.70):
        at = back.go((0, h, -0.085))
        w.beam(at, (0, at[1], front), 0.055, 0.055)
    # Seat on a sliding post with a pull pin
    w.beam((0, 0.05, 0.17), (0, 0.19, 0.17), 0.085, 0.085)
    w.rod((0.042, 0.155, 0.17), (0.070, 0.155, 0.17), 0.008, 'chrome')
    w.rod((0.070, 0.155, 0.17), (0.094, 0.155, 0.17), 0.016, 'brass')
    seat = g.group('seat')
    seat.box((0.40, 0.07, 0.38), (0, SEAT - 0.035, 0.175), None, 'pad', 0.030)
    seat.box((0.22, 0.014, 0.25), (0, SEAT - 0.077, 0.17), None, 'frame', 0.004)
    seat.beam((0, 0.16, 0.17), (0, SEAT - 0.075, 0.17), 0.062, 0.062)
    # Shaft in two bearings, with a lever at each end
    arms = g.group('arms')
    for sign in (1, -1):
        out = LEFT * sign
        w.beam(out * 0.12 + [0, 0.05, 0.355], out * 0.12 + PIVOT, 0.045, 0.075)
        w.rod(out * 0.088 + PIVOT, out * 0.152 + PIVOT, 0.040, 'iron')
        arms.rod(out * (LEVER - 0.030), out * (LEVER + 0.030), 0.046, 'iron')
        arms.rod(out * (LEVER + 0.030), out * (LEVER + 0.036), 0.026, 'brass')
        at = lambda x, y: np.array([sign * x, y * handle, 0])  # noqa: E731,B023
        arms.beam(at(LEVER, 0), at(LEVER, 0.60), 0.042, 0.065)
        arms.beam(at(LEVER, 0.585), at(LEVER, 0.62), 0.048, 0.071, 'steel')
        arms.rod(at(LEVER, 0.55), at(LEVER, 1.04), 0.0165, 'steel', ghost=False)
        arms.rod(at(LEVER, 0.71), at(LEVER, 0.92), 0.0185, 'rubber', ghost=False)
        arms.rod(at(LEVER, 1), at(GRIP + 0.060, 1), 0.0150, 'steel', ghost=False)
        arms.rod(at(LEVER + 0.020, 1), at(GRIP + 0.060, 1), RADIUS, 'rubber', ghost=False)
        arms.rod(at(GRIP + 0.060, 1), at(GRIP + 0.070, 1), 0.0215, 'chrome', ghost=False)
    arms.rod(-LEFT * LEVER, LEFT * LEVER, 0.021, 'chrome')
    arms.rod(CRANK * [1, 0, 0] - LEFT * 0.022, CRANK * [1, 0, 0] + LEFT * 0.010, 0.032, 'iron')
    arms.beam(CRANK * [1, 0, 0], CRANK - FORWARD * 0.012, 0.022, 0.050)
    arms.rod(CRANK - LEFT * 0.018, CRANK + LEFT * 0.018, 0.010, 'chrome')
    # The cable: from the crank down to the floor, back to the tower, up over the top wheel and down to the weights
    pull, drop = np.array([CRANK[0], 0.066, PIVOT[2] + CRANK[2]]), np.array([0.09, 0.066, middle])
    way = unit((pull - drop) * [1, 0, 1])
    arc = lambda at, side, a, b: [np.array(at) + r * (side * np.cos(t) + UP * np.sin(t)) for t in np.radians(np.linspace(a, b, 8))]  # noqa: E731
    over = np.array([0.045, top - 0.10, middle])
    for at in (pull - way * r, drop + way * r):
        pulley(w, at, np.cross(UP, way), r)
        w.box((0.034, 0.05, 0.05), at - [0, 0.040, 0], ry(np.degrees(np.arctan2(way[0], way[2]))), 'steel', 0.004)
    pulley(w, over, FORWARD, 0.045)
    for side in (1, -1):
        w.box((0.05, 0.10, 0.006), over + [0, 0.02, side * 0.022], None, 'steel', 0.002)
    g.cable(('stack', info['head']), *[over + 0.045 * (LEFT * np.cos(t) + UP * np.sin(t)) for t in np.radians(np.linspace(180, 0, 8))],
            *arc(drop + way * r, way, 180, 270), *arc(pull - way * r, way, 270, 360), ('arms', CRANK), r=0.0034)
    return pull


class ChestPressMachine(Exercise):
    """His back stays on the pad. The levers give the handles' height, so the forearms only have to stay level behind them."""

    id = 'chest-press-machine'
    clock = Rep('lift-first', ready=0.7, first=1.5, hold=0.3, second=2.5, dip=0.25)
    # drop: how much too low the seat is. shrug, roll: shoulder blades up and forward. slump: how far the upper back has rounded off the pad.
    defaults = dict(u=None, drop=0.0, shrug=0.0, roll=0.0, slump=0.0, bounce=0.0)
    straight, arch, rest = 10.0, 9.0, -0.30      # elbow bend at the end, hollow of the lower back, and where on the path the weights touch down
    include = [[0, 1.53, -0.71], [0, 0, -0.71]]
    numbers = [('{out:start}°', 'upper arm to body'), ('{elbow:far}°', 'elbow bend at the end'), ('1.5 s', 'pressing'), ('2.5 s', 'return')]
    show = {'seat': {'view': 'front', 'mark': ['lowerarm01.L', 'lowerarm01.R'], 'at': 0.6}, 'round': {'mark': ['upperarm01.L'], 'at': 2.35},
            'crash': {'mark': ['lowerarm01.L'], 'at': 3.0}}
    # The crash: where the handles are, and how far the weights bounce. Each press starts from the dead stop.
    CRASH = curve((0, -0.30), (0.7, -0.30), (1.0, -0.13), (1.85, 0.90), (2.2, 1), (2.5, 1), (2.68, 0.80), (2.98, -0.37), (3.12, -0.27), (3.28, -0.31),
                  (3.42, -0.30), (5.0, -0.30))
    BOUNCE = curve((0, 0), (2.94, 0), (3.04, 0.022), (3.14, 0), (3.21, 0.007), (3.28, 0), (5.0, 0))
    mistakes = {
        'seat': lambda u, t, ex: {'drop': 0.15, 'shrug': 3.0},
        'round': lambda u, t, ex: {'slump': smooth((u - 0.74) / 0.26)},
        'crash': lambda u, t, ex: {'u': float(ex.CRASH(t)), 'roll': 14 * smooth((0.12 - float(ex.CRASH(t))) / 0.4), 'bounce': float(ex.BOUNCE(t))},
    }

    def setup(self, b):
        self.gear = Gear()
        self.settle(b)
        k = Values(self.defaults)
        self.body(b, k, 0)
        self.low = self.begin(b)
        self.body(b, k, 1)
        self.high = self.furthest(b)
        self.pull = press_station(self.gear, self.height)
        self.down = self.wound(mix(self.low, self.high, self.rest))
        self.guides = [
            {'t': 'path', 'group': 'arms', 'p': [GRIP, round(self.height, 3), 0], 'view': 'side'},
            {'t': 'bones', 'ids': ['upperarm01.*', 'lowerarm01.*', 'wrist.*'], 'both': 1, 'fault': ['seat', 'crash']},
            {'t': 'bones', 'ids': ['root', 'spine04', 'spine03', 'spine02', 'spine01', 'neck01'], 'view': 'side', 'take': 'round', 'fault': ['round']},
            {'t': 'tag', 'at': [0, 1.10, 0.19], 'text': 'Elbow {elbow}°', 'view': 'side', 'wrong': {'crash': 'Falls in 0.5 s'}},
            {'t': 'tag', 'at': [0, 0.98, -0.20], 'text': 'Back on the pad', 'view': 'side', 'side': -1, 'tone': 'brass',
             'wrong': {'round': 'Off the pad', 'crash': 'Yanked back'}},
            {'t': 'tag', 'at': [-0.26, 1.06, 0], 'text': 'Arms {out}° out', 'view': 'front', 'wrong': {'seat': 'Arms too high'}},
        ]

    # ---------------------------------------------------------------- the lifter

    def settle(self, b):
        """Find how he sits: the seat, the backs of the hips and the upper back all touch their pads, and so does the head."""
        self.tilt, self.hips, self.head = 0.0, np.array([0, SEAT + 0.07, 0.08]), 6.0
        self.feet = {s: b.foot(s, 0.19, 0.51, toes=9) for s, _ in SIDES}
        face = rx(-RECLINE) @ FORWARD
        off = lambda pick: -b.touch(pick, -face) - np.array([0, SEAT, 0]) @ face  # noqa: E731
        behind = b.region('behind', ('root', 'pelvis.L', 'pelvis.R', 'upperleg01.L', 'upperleg01.R', 'spine05'),
                          lambda p, n: (n[:, 2] < -0.7) & (p[:, 1] > 0.88) & (p[:, 1] < 1.02))
        skull = b.region('skull', ('head',), lambda p, n: (n[:, 2] < -0.5) & (np.abs(p[:, 0]) < 0.06))
        for _ in range(12):
            self.body(b, Values(self.defaults), 0)
            b.settle()
            self.tilt += 96 * (off(behind) - off(b.back()) - 0.004)           # degrees for every metre still to go
            self.head += 180 * (off(skull) + 0.004)
            self.hips = self.hips + UP * (SEAT - 0.016 + b.touch(b.seat(), -UP)) - FORWARD * (off(b.back()) + 0.012)

    def body(self, b, k, u):
        """Seated with the shoulder blades held back. They would follow the arms forward, so it takes more the further he presses."""
        at, tilt = self.hips - UP * k.drop + FORWARD * k.drop * np.tan(np.radians(RECLINE)), self.tilt - RECLINE
        still, bent = np.array([0.2, 0.45, 0.7, 0.9, 1.0]), np.array([-0.10, -0.10, -0.10, 0.12, 1.0])       # only the upper back rounds
        b.trunk(at, rx(tilt + self.arch * 0.45), rx(tilt - self.arch * 0.55 + 15 * k.slump), spread=mix(still, bent, k.slump))
        for s, sign in SIDES:
            b.leg_to(s, self.feet[s], knee=unit([sign * 0.15, 0.6, 1]))
        rest_head(b, self.head - 2 * k.slump)
        b.blades(retract=mix(8, 24, np.clip(u, 0, 1)) - 3 * k.slump - k.roll, raise_=k.shrug - mix(6, 10, np.clip(u, 0, 1)))

    def begin(self, b):
        """The levers' angle at the start, and the height of the handles above the shaft: level with his nipples, which puts the upper arms about
        57 degrees out from his sides and a little behind the shoulders, forearms level."""
        upper = rx(-RECLINE) @ unit([1, -0.66, -0.46])
        elbow = b.blade('L', upper) + upper * b.upper
        up, ahead = (elbow + [0, -0.018, 0.076 + np.sqrt(b.fore ** 2 - (elbow[0] - GRIP) ** 2)] - PIVOT)[1:]
        self.height = np.hypot(up, ahead)
        return np.degrees(np.arctan2(ahead, up))

    def handle(self, s, angle):
        return PIVOT + rx(angle) @ np.array([GRIP if s == 'L' else -GRIP, self.height, 0])

    def arm(self, b, s, angle, u):
        """The elbow stays level with the hand. It turns out to the side as the arm straightens, and gets dragged back and out when the stack falls."""
        sign = 1 if s == 'L' else -1
        aim, ease = ([sign, -0.55, 0], smooth((u - 0.30) / 0.70)) if u > 0 else ([sign * 0.5, -0.15, -1], 0.8 * smooth(-u / 0.3))
        push_grip(b, s, self.handle(s, angle), b.square(UP, unit(aim), blend=1 - ease))

    def furthest(self, b):
        """The levers' angle when the elbows have this little bend left."""
        lo, hi = self.low, self.low + 60
        for _ in range(18):
            mid = (lo + hi) / 2
            self.arm(b, 'L', mid, 1.0)
            lo, hi = (mid, hi) if b.elbow_angle('L') > self.straight else (lo, mid)
        return mid

    # ---------------------------------------------------------------- the rep

    def wound(self, angle):
        """Length of cable between the crank and the wheel on the floor."""
        return np.linalg.norm(PIVOT + rx(angle) @ CRANK - self.pull)

    def pose(self, b, u, t, k):
        u = u if k.u is None else k.u
        high = self.high
        if k.drop or k.slump:
            self.body(b, k, 1)
            high = self.furthest(b)
        self.body(b, k, u)
        angle = mix(self.low, high, u)
        for s, _ in SIDES:
            self.arm(b, s, angle, u)
        lift = max(self.wound(angle) - self.down, 0.0) + k.bounce
        return {'arms': (PIVOT, rx(angle)), 'stack': (UP * lift, UPRIGHT), 'seat': (-UP * k.drop, UPRIGHT)}

    def measure(self, b, u, t):
        upper = rx(RECLINE) @ (b.position('lowerarm01.L') - b.position('upperarm01.L'))
        return {'elbow': b.elbow_angle('L'), 'out': np.degrees(np.arctan2(upper[0], -upper[1])), 'knee': b.knee_angle('L'), 'wrist': b.wrist_bend('L')}
