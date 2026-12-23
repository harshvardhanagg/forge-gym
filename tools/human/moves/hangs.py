"""Hanging from a bar, and pulling one down: the shoulder blades move first, then the elbows drive to the ribs."""
import numpy as np
from scipy.interpolate import PchipInterpolator

from body import FORWARD, LEFT, SIDES, UP, UPRIGHT, mix, slerp_dir, smooth
from gear import Gear, pointing
from gym import plyo_box, pulley, pullup_station, ring, stack, v_handle
from rig import blend, rx, unit
from studio import Exercise, Hold, Rep, Values

BAR = 2.43                              # height of the pull-up bar: his feet hang clear of the floor
BLADES = np.linspace(-12, 18, 13)       # shoulder blade heights to measure straight arms at
SLANT = 7.0, 12.0                       # how far the knuckles lean towards the thumb on a fixed bar
FINGERS = {s: [f'finger{f}-{k}.{s}' for f in range(1, 6) for k in range(1, 4)] for s, _ in SIDES}
MIRROR = np.diag([-1.0, 1.0, 1.0])


def ease(x, a, b):
    """0 before a, 1 after b, smooth in between."""
    return float(smooth((x - a) / (b - a)))


def pulse(x, a, b):
    """Rises from 0 at a to 1 halfway and back to 0 at b."""
    return float(np.sin(np.pi * np.clip((x - a) / (b - a), 0, 1)) ** 2)


def beside(out, front):
    """Where an upper arm points, in the chest's frame: degrees out from the ribs and in front of them."""
    o, f = np.radians(out), np.radians(front)
    return np.array([np.sin(o), -np.cos(o) * np.cos(f), np.cos(o) * np.sin(f)])


def span(b, bend):
    """Shoulder to wrist with the elbow bent this much."""
    return np.sqrt(b.upper ** 2 + b.fore ** 2 + 2 * b.upper * b.fore * np.cos(np.radians(bend)))


def settled(clock, u, t):
    """How far the shoulder blades are pulled down: they move before the elbows bend, and let go last."""
    start = clock.phases[0][2]
    return ease(t, 0.1, start) if t < start else 1.0 if t < clock.phases[3][1] else ease(u, 0, 0.14)


def fault(take, at, words, view='side', side=-1):
    """A red label that only shows during one mistake."""
    return {'t': 'tag', 'at': at, 'text': words, 'view': view, 'side': side, 'take': take, 'wrong': {take: words}}


def elbow_label(at, side, *faults):
    """The elbow angle, kept where it never covers the body: in the good rep and in the mistakes it explains."""
    return [{'t': 'tag', 'at': at, 'text': 'Elbow {elbow}°', 'view': 'side', 'side': side, 'take': take} for take in ('good', *faults)]


def grasp(b, s, point, axis, palm, elbow, radius, fingers=True, cock=0.0):
    """Grip a handle that cannot turn. The hand rolls round it to stay in line with the forearm, and the knuckles slant towards the
    thumb, as they do in a real fist: a little when the arm is square to the handle, more when the forearm leans that way."""
    b.hold(s, point, axis, None, palm, elbow, radius=radius, fingers=False, wrist=cock)
    hand = b.r(f'wrist.{s}')
    along, palm = hand @ b.hand[s][0], hand @ b.hand[s][1]
    thumb = np.cross(palm, along) * (1 if s == 'L' else -1)
    fore = unit(b.position(f'wrist.{s}') - b.position(f'lowerarm01.{s}'))

    def hold(slant, closed):
        a = np.radians(slant)
        b.hold(s, point, axis, along * np.cos(a) + thumb * np.sin(a), palm, elbow, radius=radius, fingers=closed)

    lean = smooth((np.degrees(np.arcsin(fore @ thumb)) + 2) / 24)
    if fingers:
        # Close the fist at both ends of the slant once, then blend, so the fingers never twitch.
        key = 'fist', s, round(radius, 4)
        if key not in b.grips:
            b.grips[key] = []
            for slant in SLANT:
                hold(slant, True)
                b.grips[key].append({n: b.r(f'wrist.{s}').T @ b.r(n) for n in FINGERS[s]})
    hold(mix(*SLANT, lean), False)
    if fingers:
        hand, (little, more) = b.r(f'wrist.{s}'), b.grips[key]
        for n in FINGERS[s]:
            b.set(n, hand @ blend(little[n], more[n], lean))


def mirror(b):
    """Give the right arm the left arm's pose."""
    for name in ('clavicle', 'shoulder01', 'upperarm01', 'upperarm02', 'lowerarm01', 'lowerarm02', 'wrist'):
        b.set(f'{name}.R', MIRROR @ b.r(f'{name}.L') @ MIRROR)


def crane(b, out, back):
    """Reach with the chin: the neck tips `out` degrees forward while the head tips `back`."""
    if out or back:
        for name, share in (('neck01', 0.6), ('neck02', 1.0), ('neck03', 0.8)):
            b.set(name, b.chest @ rx(out * share))
        head = b.r('head') @ rx(-back)
        b.set('head', head)
        b.set('jaw', head)


# Places for labels: close to what they are about, but clear of the body on a phone screen.
FOREARM = {'mid': ['lowerarm01.*', 'wrist.*'], 'k': 0.3}
AT_BAR = [0, BAR, 0.06]                 # in front of the hands
SHOULDER = {'bone': 'shoulder01.*', 'p': [0.08, 0, 0], 'world': 1}
ARMS = {'t': 'bones', 'ids': ['upperarm01.*', 'lowerarm01.*', 'wrist.*'], 'both': 1, 'fault': ['half', 'short', 'bend', 'bounce']}
LEGS = {'t': 'bones', 'ids': ['spine01', 'root', 'lowerleg01.*', 'foot.*'], 'view': 'side', 'fault': ['swing', 'kick']}
PLUMB = {'t': 'line', 'a': [0, 0.25, -0.01], 'b': [0, BAR, -0.01], 'view': 'side'}
TO_RIBS = {'t': 'tag', 'at': {'bone': 'spine03', 'p': [0.28, 0, 0], 'world': 1}, 'text': 'Elbows to ribs', 'view': 'front', 'from': 0.6, 'tone': 'brass', 'take': 'good'}
CHIN = {'t': 'tag', 'at': AT_BAR, 'text': 'Chin at bar height', 'view': 'side', 'side': 1, 'from': 0.9, 'tone': 'brass', 'take': 'good'}


# ---------------------------------------------------------------- hanging

class Hang(Exercise):
    """Hands fixed overhead. The body's weight hangs under them, and the arms decide how high the chest is."""

    planted = ()
    bar, radius = BAR, 0.0155
    grip = 0.275                        # half the distance between the middle fingers
    palm = FORWARD
    weight = -0.01                      # where the body's weight hangs, forward of the hands
    elbows = np.array([0.75, 0, 0.66]), beside(24, 40)          # where the elbows point in the hang and at the top
    # soft: elbow bend in the hang. chin: chin above the middle of the bar at the top. loose, set: how high the shoulder blades
    # ride before and after they are pulled down. behind: how far the weight drifts back so the face clears the bar.
    # swing: the whole body's angle under the bar. out, back: reaching with the chin. go, calm: a mistake's own progress and blades.
    defaults = dict(soft=5.0, chin=0.006, loose=2.0, set=-9.0, squeeze=18.0, lean=0.0, top_lean=14.0, nod=9.0, hip=2.0, knee=20.0, behind=0.055,
                    swing=0.0, out=0.0, back=0.0, go=None, calm=None)

    def setup(self, b):
        self.gear = Gear()
        self.lows, self.highs, self.spot = [], {}, (0, 1.2, 0)
        self.equip(self.gear)

    def equip(self, g):
        pullup_station(g, BAR)

    def body(self, b, u, calm, k):
        away = ease(u, 0, 0.68)         # most of the lean comes before the forehead reaches the bar
        lean = mix(k.lean, k.top_lean, away) + k.swing
        b.trunk(self.spot, rx(-lean * 0.8 - k.swing * 0.2), rx(-lean - 2 * u), head=rx(-mix(0, k.nod, away) - k.swing * 0.5))
        b.blades(retract=mix(0, k.squeeze, smooth(u)), raise_=mix(k.loose, k.set, calm))

    def legs(self, b, k):
        """Ankles crossed just behind the body, so the legs stay quiet."""
        b.leg_by('L', flex=k.hip + 2, knee=k.knee - 6, out=-5.5, turn=9, ankle=-22)
        b.leg_by('R', flex=k.hip - 2, knee=k.knee + 7, out=-5.5, turn=9, ankle=-22)

    def grab(self, b, s, sign, u, fingers=True):
        pole = slerp_dir(*self.elbows, smooth(u)) * [sign, 1, 1]
        grasp(b, s, np.array([sign * self.grip, self.bar, 0]), LEFT, self.palm, b.chest @ pole, self.radius, fingers)

    def hang(self, b, u, k, height=None):
        """Slide the body until its weight is under the hands and the neck is at `height`, or the elbows have only `soft` left."""
        under = self.weight - k.behind * ease(u, 0, 0.68)
        gain, fine = (0.55, 1e-5) if height is None else (1.0, 2e-4)        # a nearly straight arm needs small, careful steps
        reach = -np.inf                 # the lowest the neck can go before the hands would leave the bar
        for _ in range(30):
            self.legs(b, k)
            self.grab(b, 'L', 1, u, fingers=False)
            mirror(b)
            if height is None:
                gap = b.position('wrist.L') - b.position('upperarm01.L')
                rise = gap[1] + b.missed['hand.L'] - np.sqrt(max(span(b, k.soft) ** 2 - gap[0] ** 2 - gap[2] ** 2, 0.001))
            else:
                neck = b.position('neck01')[1]
                if b.missed['hand.L']:
                    reach = neck + b.missed['hand.L']
                rise = max(height, reach) - neck
            mass = b.centre_of_mass()
            miss = np.array([0, rise, under + np.tan(np.radians(k.swing)) * (self.bar - mass[1]) - mass[2]]) * gain
            b.shift(miss)
            if np.abs(miss).max() < fine:
                break
        self.spot = (b.position('upperleg01.L') + b.position('upperleg01.R')) / 2
        self.legs(b, k)
        for s, sign in SIDES:
            self.grab(b, s, sign, u)

    def low(self, b, height):
        """Neck height in the hang with the shoulder blades this high."""
        if not self.lows:
            for loose in BLADES:
                still = Values({**self.defaults, 'loose': loose})
                self.body(b, 0.0, 0.0, still)
                self.hang(b, 0.0, still)
                self.lows.append(b.position('neck01')[1])
        return np.interp(height, BLADES, self.lows)

    def high(self, b, k):
        """Neck height that brings the chin to the bar."""
        key = round(k.top_lean, 3), round(k.nod, 3)
        if key not in self.highs:
            self.body(b, 1.0, 1.0, Values({**k, 'swing': 0.0}))
            chin = b.region('chin', ('jaw',), lambda p, n: (np.abs(p[:, 0]) < 0.012) & (p[:, 1] < 1.575))
            self.highs[key] = b.position('neck01')[1] + b.touch(chin, -UP, 3)
        return self.bar + k.chin + self.highs[key]

    def pose(self, b, u, t, k):
        calm = settled(self.clock, u, t) if k.calm is None else k.calm
        u = u if k.go is None else k.go
        height = mix(self.low(b, mix(k.loose, k.set, calm)), self.high(b, k), u) if u else None
        self.body(b, u, calm, k)
        crane(b, k.out, k.back)
        self.hang(b, u, k, height)
        return {}

    def measure(self, b, u, t):
        y = b.position('spine01')[1]
        self.base = getattr(self, 'base', y)
        return {'elbow': b.elbow_angle('L'), 'climb': (y - self.base) * 100, 'lean': b.lean()}


class PullUp(Hang):
    id = 'pull-up'
    clock = Rep('lift-first', ready=0.8, first=1.5, hold=0.3, second=2.5, dip=0.35)
    first_view = 'back'
    numbers = [('{elbow:far}°', 'elbow bend'), ('2.5 s', 'lowering'), ('55 cm', 'between hands'), ('{climb:max} cm', 'body travel')]
    show = {'swing': {'mark': ['lowerleg01.L']}, 'half': {'mark': ['head', 'lowerarm01.L']}, 'shrug': {'view': 'back', 'mark': ['shoulder01.L', 'shoulder01.R']}}
    mistakes = {
        'swing': lambda u, t, ex: ex.kip(t),
        'half': lambda u, t, ex: {'go': mix(0.37, 0.82, u), 'calm': 1.0},
        'shrug': lambda u, t, ex: {'loose': 15.0, 'set': mix(15.0, 2.0, ease(u, 0.5, 1)), 'squeeze': mix(18.0, -14.0, ease(u, 0.4, 1)), 'chin': -0.055,
                                   'out': 30 * ease(u, 0.6, 1), 'back': 14 * ease(u, 0.6, 1)},
    }
    guides = [
        PLUMB, ARMS, LEGS, *elbow_label(FOREARM, 1, 'half'), CHIN, TO_RIBS, fault('swing', 'lowerleg01.*', 'Legs swing', side=1),
        fault('half', AT_BAR, 'Chin below the bar', side=1), fault('shrug', {**SHOULDER, 'p': [0.16, 0, 0]}, 'Shoulders up', 'front', 1),
        {'t': 'tag', 'at': SHOULDER, 'text': 'Shoulders down', 'view': 'front', 'to': 0.35, 'tone': 'brass', 'take': 'good'},
    ]

    @staticmethod
    def kip(t):
        """Legs back, then snapped forward to throw the body up; a fast drop with the legs trailing, and another swing."""
        back, snap, trail, again = pulse(t, 0.2, 1.1), pulse(t, 0.8, 2.2), pulse(t, 2.7, 4.2), pulse(t, 3.6, 5.1)
        return {
            'hip': 2 - 17 * back + 48 * snap - 22 * trail + 14 * again, 'knee': 20 + 14 * back + 42 * snap + 26 * trail + 8 * again,
            'lean': 16 * snap - 4 * back, 'top_lean': 14 + 8 * snap, 'swing': 5 * back - 5 * snap + 8 * trail - 5 * again,
            'go': ease(t, 0.85, 2.05) * (1 - ease(t, 2.6, 3.5)),
        }


class ChinUp(PullUp):
    id = 'chin-up'
    first_view = 'quarter'
    grip = 0.20
    palm = -FORWARD
    elbows = np.array([0.0, 0, 1.0]), beside(6, 45)
    defaults = {**Hang.defaults, 'top_lean': 16.0, 'nod': 10.0, 'squeeze': 14.0, 'behind': 0.035}
    numbers = [('{elbow:far}°', 'elbow bend'), ('2.5 s', 'lowering'), ('40 cm', 'between hands'), ('{climb:max} cm', 'body travel')]
    show = {'half': {'mark': ['head', 'lowerarm01.L']}, 'neck': {'mark': ['head']}, 'kick': {'mark': ['lowerleg01.L']}}
    mistakes = {
        'half': lambda u, t, ex: {'go': mix(0.43, 0.82, u), 'calm': 1.0},
        'neck': lambda u, t, ex: {'chin': -0.08, 'out': 32 * ease(u, 0.68, 1), 'back': 36 * ease(u, 0.68, 1), 'set': mix(-9.0, -1.0, ease(u, 0.68, 1))},
        'kick': lambda u, t, ex: {'hip': 2 + 58 * pulse(t, 0.6, 2.3), 'knee': 20 + 70 * pulse(t, 0.6, 2.3), 'lean': 15 * pulse(t, 0.6, 2.1),
                                  'swing': 4 * np.sin(2 * np.pi * (t - 2.6) / 1.25) * (1 - ease(t, 3.4, 5.1)) if t > 2.6 else 0.0},
    }
    guides = [
        PLUMB, ARMS, LEGS, *elbow_label(FOREARM, 1, 'half', 'neck'), CHIN, fault('half', AT_BAR, 'Chin below the bar', side=1),
        fault('neck', AT_BAR, 'Neck stretched', side=1), fault('kick', 'lowerleg01.*', 'Knees kick up', side=1),
        {'t': 'tag', 'at': 'lowerarm01.*', 'text': 'Elbows in front', 'view': 'front', 'from': 0.3, 'tone': 'brass', 'take': 'good'},
    ]


class ActiveHang(Hold):
    """Hang loose, pull the shoulder blades down, hold, then let them rise again. u is how far down they are."""

    def __init__(self, ready=1.5, down=1.0, hold=5.0, up=1.5):
        super().__init__(ready + down + hold + up, ready)
        self.edges = ready, ready + down, ready + down + hold

    def u(self, t):
        a, b, c = self.edges
        return ease(t, a, b) * (1 - ease(t, c, self.duration))


class DeadHang(Hang):
    id = 'dead-hang'
    clock = ActiveHang()
    grip = 0.225
    defaults = {**Hang.defaults, 'soft': 1.0, 'loose': 13.0, 'set': -3.0, 'hip': 1.0, 'knee': 8.0}
    numbers = [('5 s', 'first holds'), ('30 s', 'good target'), ('0°', 'elbow bend'), ('{climb:max} cm', 'rise when you set')]
    show = {'sink': {'view': 'front', 'mark': ['shoulder01.L', 'shoulder01.R']}, 'bend': {'view': 'front', 'mark': ['lowerarm01.L', 'lowerarm01.R']},
            'swing': {'mark': ['foot.L']}}
    mistakes = {
        'sink': lambda u, t, ex: {'calm': u - (0.5 * ease(t, 3.6, 5.2) + 0.65 * ease(t, 5.2, 7.4)) * (1 - ease(t, 7.5, 9))},
        'bend': lambda u, t, ex: {'soft': 1 + 37 * u + 1.2 * u * np.sin(2 * np.pi * 5 * t)},
        'swing': lambda u, t, ex: ex.sway(2 * np.pi * t / 2.25),
    }
    guides = [
        PLUMB, ARMS, LEGS, fault('sink', SHOULDER, 'Shoulders rise', 'front', 1), fault('bend', 'lowerarm01.*', 'Elbows bent', 'front', 1),
        fault('swing', 'lowerleg01.*', 'Body swinging', side=1),
        {'t': 'tag', 'at': 'lowerarm01.*', 'text': 'Elbows straight', 'view': 'side', 'side': -1, 'take': 'good'},
        {'t': 'tag', 'at': SHOULDER, 'text': 'Shoulders down', 'view': 'front', 'from': 0.6, 'tone': 'brass', 'take': 'good'},
    ]

    @staticmethod
    def sway(a):
        """A slow pendulum from the hands. The back arches as the feet reach the front."""
        return {'swing': 11.5 * np.sin(a) + 1.5 * np.sin(a) ** 2, 'hip': 1 - 9 * np.sin(a)}

    def equip(self, g):
        pullup_station(g, BAR, back=1.0)
        plyo_box(g, 0.45, -0.66, width=0.5, depth=0.4)

    def legs(self, b, k):
        for s, _ in SIDES:
            b.leg_by(s, flex=k.hip, knee=k.knee, out=-3.5, ankle=-22)

    def pose(self, b, u, t, k):
        k = Values({**k, 'swing': k.swing + 0.25 * np.sin(4 * np.pi * t / self.clock.duration)})       # nobody hangs perfectly still
        self.body(b, 0.0, u if k.calm is None else k.calm, k)
        self.hang(b, 0.0, k)
        return {}


def assist_machine(g, height, rail=0.50, half=0.40, off=0.14):
    """A tall frame with two wide handles overhead. The knee pad rides up and down two guide rods; a cable over the top joins it to
    the weight stack, which sinks as the pad lifts the knees. The stack sits `off` to one side so no cable runs in front of the face."""
    w, top, back, far = g.world, height + 0.13, rail + 0.42, rail + 0.25
    for side in (1, -1):
        x = side * half
        for z in (rail, back):
            w.beam((x, 0.03, z), (x, top, z), 0.065, 0.075)
            w.box((0.07, 0.02, 0.08), (x, top + 0.045, z), None, 'brass', 0.006)
        w.beam((x, 0.03, -0.58), (x, 0.03, back + 0.10), 0.07, 0.05)
        w.beam((x, top, back), (x, top, -0.04), 0.055, 0.07)
        w.box((0.05, 0.15, 0.06), (x, top - 0.07, 0), None, 'frame', 0.01)
        w.tube([(side * 0.165, height, 0), (side * half, height, 0), (side * 0.56, height - 0.085, 0)], 0.0145, 'steel', bend=0.05, ghost=False)
        w.rod((side * 0.18, height, 0), (side * 0.365, height, 0), 0.0175, 'rubber', ghost=False)
        w.rod((side * 0.16, height, 0), (side * 0.172, height, 0), 0.019, 'brass', ghost=False)
        w.rod((side * 0.25, 0.09, rail), (side * 0.25, top - 0.03, rail), 0.014, 'chrome')
        # Two small steps beside the pad for climbing on and off.
        for y, z in ((0.17, -0.40), (0.36, -0.13)):
            w.beam((x, 0.05, z), (x, y - 0.02, z), 0.05, 0.05)
            w.box((0.17, 0.018, 0.20), (side * (half - 0.055), y - 0.009, z), None, 'frame', 0.005)
            w.box((0.15, 0.006, 0.18), (side * (half - 0.055), y + 0.002, z), None, 'rubber', 0.002)
    for z in (rail, back):
        w.beam((-half, top, z), (half, top, z), 0.07, 0.06)
        w.beam((-half, 0.06, z), (half, 0.06, z), 0.06, 0.06)
    info = stack(g, (off, 0, far), -FORWARD, top - 0.02, width=0.38, lifted=5, frame=False)
    y = top - 0.10
    for z in (rail + 0.045, far - 0.045):
        pulley(w, (off, y, z), LEFT)
        for side in (1, -1):
            w.box((0.008, 0.13, 0.06), (off + side * 0.022, y + 0.035, z), None, 'steel', 0.003)
    w.beam((off, top, rail), (off, top, back), 0.05, 0.05)
    pad = g.group('pad')                # its origin is the middle of the pad's top, under the knees
    pad.box((0.46, 0.07, 0.38), (0, -0.035, -0.07), None, 'pad', 0.026)
    pad.box((0.40, 0.014, 0.32), (0, -0.077, -0.07), None, 'steel', 0.004)
    pad.beam((0, -0.115, -0.20), (0, -0.115, rail - 0.03), 0.07, 0.06)
    pad.beam((0, -0.30, rail - 0.04), (0, -0.14, 0.10), 0.05, 0.05)
    pad.box((0.56, 0.34, 0.022), (0, -0.15, rail - 0.035), None, 'frame', 0.008)
    for side in (1, -1):
        for low in (-0.045, -0.325):
            pad.rod((side * 0.25, low, rail), (side * 0.25, low + 0.07, rail), 0.026, 'iron')
    pad.box((0.05, 0.05, 0.05), (off, 0, rail - 0.01), None, 'steel', 0.008)
    g.cable(('stack', info['head']), (off, y, far), (off, y + 0.032, far - 0.013), (off, y + 0.045, far - 0.045), (off, y + 0.045, rail + 0.045),
            (off, y + 0.032, rail + 0.013), (off, y, rail), ('pad', (off, 0.02, rail)))


ABOVE_SHINS = {'group': 'pad', 'p': [0, 0.26, -0.10]}


class AssistedPullUp(Hang):
    """A pull-up with the knees on a pad that pushes up. The knees stay put on the pad, so the hips swing over them."""

    id = 'assisted-pull-up'
    bar, radius = 2.30, 0.0175
    clock = PullUp.clock
    views = {'quarter': {'azimuth': 140, 'polar': 80}}          # from behind, where neither the frame nor the stack is in the way
    weight = -0.035
    kneel = -0.02                       # where the knees rest, forward of the hands
    defaults = {**Hang.defaults, 'top_lean': 9.0, 'nod': 5.0, 'behind': 0.07}
    numbers = [('{elbow:far}°', 'elbow bend'), ('2.5 s', 'lowering'), ('90°', 'knee bend'), ('55 cm', 'between hands')]
    show = {'bounce': {'mark': ['lowerleg01.L']}, 'fold': {'mark': ['root']}, 'half': {'mark': ['lowerarm01.L', 'head']}}
    mistakes = {
        'bounce': lambda u, t, ex: ex.rebound(t % 2.55),
        'fold': lambda u, t, ex: {'top_lean': mix(9.0, -20.0, ease(u, 0, 0.6)), 'behind': mix(0.07, 0.19, ease(u, 0, 0.6)), 'nod': -4.0},
        'half': PullUp.mistakes['half'],
    }
    guides = [
        ARMS, *elbow_label(FOREARM, 1, 'half'), TO_RIBS, {'t': 'path', 'group': 'pad', 'view': 'side'},
        {'t': 'bones', 'ids': ['spine01', 'upperleg01.*', 'lowerleg01.*'], 'view': 'side', 'fault': ['fold']},
        fault('fold', 'upperleg01.*', 'Hips folded'), fault('bounce', ABOVE_SHINS, 'Pad bounces'), fault('half', ABOVE_SHINS, 'Pad stops short'),
        {'t': 'tag', 'at': 'upperleg01.*', 'text': 'Hips straight', 'view': 'side', 'side': -1, 'tone': 'brass', 'take': 'good'},
    ]
    # Two hurried reps in one loop: a free fall, a rebound off the pad, and straight into the next pull.
    bouncing = PchipInterpolator([0, 0.2, 1.15, 1.35, 1.5, 2.1, 2.2, 2.42, 2.55], [0.07, 0.10, 0.97, 1.0, 0.99, 0.004, 0.0, 0.13, 0.07])

    def rebound(self, t):
        up = float(self.bouncing(t))
        return {'go': up, 'calm': ease(up, 0, 0.3)}

    def equip(self, g):
        assist_machine(g, self.bar)

    def setup(self, b):
        super().setup(b)
        self.landing = 0.0              # the pad height that would rest the stack: a hand's width above the top of the rep
        self.landing = self.pose(b, 1.0, self.clock.phases[2][1], Values(self.defaults))['pad'][0][1] + 0.20

    def legs(self, b, k):
        for s, _ in SIDES:
            tip = np.degrees(np.arcsin(np.clip((self.kneel - b.position(f'upperleg01.{s}')[2]) / b.thigh, -1, 1)))
            b.leg_by(s, flex=tip, out=3.5, knee=90 + tip, ankle=-38, frame=UPRIGHT)

    def pose(self, b, u, t, k):
        super().pose(b, u, t, k)
        pad = 0.012 - b.touch(b.limb('lowerleg01.L', 'lowerleg01.R'), -UP)
        return {'pad': (np.array([0, pad, 0]), UPRIGHT), 'stack': (np.array([0, max(self.landing - pad, 0), 0]), UPRIGHT)}

    def measure(self, b, u, t):
        return {**super().measure(b, u, t), 'knee': b.knee_angle('L'), 'hip': b.hip_angle('L')}


# ---------------------------------------------------------------- pulling down

ROLLER = 0.056      # radius of the thigh rollers


def pulldown_station(g, out, thighs, seat=0.46, tower=1.06):
    """A seat facing a weight stack, with two rollers that hold the thighs down. The cable runs up the stack, along the top beam and
    down from a pulley above the knees. out: where it leaves that pulley. thighs: (height, z) of the rollers' axle."""
    w, r = g.world, 0.048
    info = stack(g, (0, 0, tower), -FORWARD, 2.24)
    w.beam((0, 2.28, tower + 0.02), (0, 2.28, out[2] - 0.06), 0.07, 0.08)
    w.box((0.078, 0.088, 0.02), (0, 2.28, out[2] - 0.068), None, 'brass', 0.006)
    for z in (out[2] + r, tower - r):
        pulley(w, (0, out[1], z), LEFT)
        for side in (1, -1):
            w.box((0.008, 0.14, 0.07), (side * 0.022, out[1] + 0.045, z), None, 'steel', 0.003)
    g.cable(('stack', info['head']), (0, out[1], tower), (0, out[1] + r * 0.7, tower - r * 0.3), (0, out[1] + r, tower - r), (0, out[1] + r, out[2] + r),
            (0, out[1] + r * 0.7, out[2] + r * 0.3), out)
    w.box((0.36, 0.075, 0.34), (0, seat - 0.0375, -0.02), None, 'pad', 0.026)
    w.box((0.28, 0.012, 0.26), (0, seat - 0.081, -0.02), None, 'steel', 0.004)
    w.beam((0, 0.05, 0.0), (0, seat - 0.085, 0.0), 0.07, 0.07)
    w.beam((0, 0.035, -0.22), (0, 0.035, tower), 0.075, 0.055)
    w.beam((-0.24, 0.03, -0.22), (0.24, 0.03, -0.22), 0.06, 0.05)
    # The post stands between the shins; its arm reaches back over the knees.
    high, z = thighs
    w.beam((0, 0.05, z + 0.27), (0, high + 0.06, z + 0.27), 0.055, 0.055)
    w.box((0.07, 0.11, 0.07), (0, high - 0.01, z + 0.27), None, 'steel', 0.008)
    w.rod((0.035, high - 0.01, z + 0.27), (0.075, high - 0.01, z + 0.27), 0.015, 'brass')
    w.beam((0, high + 0.015, z + 0.25), (0, high + 0.015, z - 0.02), 0.045, 0.045)
    w.rod((-0.27, high, z), (0.27, high, z), 0.012, 'chrome')
    for side in (1, -1):
        w.rod((side * 0.032, high, z), (side * 0.255, high, z), ROLLER, 'pad', round_=True)
    info.update(out=out)
    return info


def lat_bar(group, half=0.58):
    """A long bar with angled ends, hanging from a ring."""
    group.tube([(-half, -0.095, 0), (-half + 0.15, 0, 0), (half - 0.15, 0, 0), (half, -0.095, 0)], 0.0145, 'steel', bend=0.05, ghost=False)
    for side in (1, -1):
        tip, way = np.array([side * half, -0.095, 0]), unit([side * 0.15, -0.095, 0])
        group.rod(tip - way * 0.13, tip + way * 0.006, 0.0175, 'rubber', ghost=False)
        group.rod(tip + way * 0.006, tip + way * 0.014, 0.019, 'brass', ghost=False)
    group.box((0.055, 0.04, 0.03), (0, 0.016, 0), None, 'chrome', 0.008, ghost=False)
    ring(group, (0, 0.052, 0))


class Pulldown(Exercise):
    """Seated under a high pulley, thighs locked down. The trunk keeps one small lean and the handle comes straight down past the face."""

    clock = Rep('lift-first', ready=0.8, first=1.5, hold=0.5, second=2.5, dip=0.3)
    seat = 0.46
    pulley = np.array([0, 2.16, 0.16])
    cable = np.array([0, 0.072, 0])     # where the cable joins the handle
    grip, gap = 0.31, 0.040             # half the hand spacing, and the air left between handle and chest: any closer forces the elbows back
    elbows = (0.75, 0, 0.66), (0.50, -0.30, 0.80), (38, 16)         # where the elbows point at the top and on the way, and (out, front) at the end
    # end: how far above the shoulder joints the handle stops. tuck: how much further back the elbows go. slide, lift: the hips on
    # the seat. cock: wrists bent back. tip: extra forward tilt of the handle. The rest as in Hang.
    defaults = dict(lean=-14.4, arch=8.0, loose=8.0, set=-8.0, squeeze=13.0, end=0.03, tuck=0.0, slide=0.0, lift=0.0, cock=0.0, tip=0.0, go=None, calm=None)

    def setup(self, b):
        self.gear = Gear()
        self.body(b, Values(self.defaults))
        skin, z = b.skinned(b.limb('upperleg01.L', 'upperleg02.L', 'lowerleg01.L')), 0.325
        near = skin[np.abs(skin[:, 2] - z) < ROLLER]
        high = (near[:, 1] + np.sqrt(ROLLER ** 2 - (near[:, 2] - z) ** 2)).max() - 0.012
        self.tower = pulldown_station(self.gear, self.pulley, (high, z), self.seat)
        self.handle(self.gear.group('bar'))
        self.gear.cable(self.pulley, ('bar', self.cable))
        self.reaches = [self.straight(b, Values(self.defaults), raised) for raised in BLADES]

    def body(self, b, k):
        b.sit(self.seat, lean=k.lean, arch=k.arch, z=k.slide)
        b.shift([0, k.lift, 0])
        for s, sign in SIDES:
            b.leg_to(s, b.foot(s, 0.14, 0.43, toes=6), knee=unit([sign * 0.05, 0.4, 1]))

    def straight(self, b, k, raised, soft=5.0):
        """How far the handle is from the shoulder joint with the arms reaching up the line of the cable."""
        self.body(b, k)
        b.blades(retract=-2, raise_=raised)
        joint = b.blade('L', OVERHEAD)
        self.start = joint[2] + (self.pulley[2] - joint[2]) * 0.62 / (self.pulley[1] - joint[1])
        y = joint[1] + 0.60
        for _ in range(40):
            self.grab(b, np.array([0, y, self.start]), 'L', 1, 0.0, k, fingers=False)
            miss = span(b, soft) - np.linalg.norm(b.position('wrist.L') - b.position('upperarm01.L')) - b.missed['hand.L']
            y += miss * 0.6
            if abs(miss) < 1e-5:
                break
        return np.hypot(y - joint[1], self.start - joint[2])

    def front(self, b, y):
        """How far forward a handle at this height must stay to clear the trunk."""
        skin = b.skinned(b.region('trunk', ('spine01', 'spine02', 'spine03', 'spine04', 'spine05', 'clavicle.L', 'clavicle.R'),
                                  lambda p, n: (n[:, 2] > 0.2) & (np.abs(p[:, 0]) < 0.2)))
        r = 0.0145 + self.gap
        near = skin[np.abs(skin[:, 1] - y) < r]
        return (near[:, 2] + np.sqrt(r ** 2 - (near[:, 1] - y) ** 2)).max()

    def pose(self, b, u, t, k):
        calm = settled(self.clock, u, t) if k.calm is None else k.calm
        u = u if k.go is None else k.go
        self.body(b, k)
        raised = mix(k.loose, k.set, calm)
        b.blades(retract=mix(-2, k.squeeze, smooth(u)), raise_=raised)
        joint = b.blade('L', OVERHEAD)
        high = joint[1] + np.sqrt(np.interp(raised, BLADES, self.reaches) ** 2 - (self.start - joint[2]) ** 2)
        chest = b.blade('L', b.chest @ beside(*self.elbows[2]))[1]
        y = mix(high, chest + k.end, u)
        bar = np.array([0, y, mix(self.start, self.front(b, min(y, chest + self.defaults['end'])), ease(u, 0, 0.6)) + 0.016 * pulse(u, 0.25, 1)])     # bowed round the face
        for s, sign in SIDES:
            self.grab(b, bar, s, sign, u, k)
        turn = self.hung(bar, u, k)
        return {'bar': (bar, turn), **self.pulled(self.tower, bar + turn @ self.cable)}

    def pole(self, b, sign, u, k):
        top, way, (out, front) = self.elbows
        x = smooth(u)
        return b.chest @ (((1 - x) ** 2 * np.array(top) + 2 * x * (1 - x) * np.array(way) + x ** 2 * beside(out, front - k.tuck)) * [sign, 1, 1])

    def grab(self, b, bar, s, sign, u, k, fingers=True):
        grasp(b, s, bar + LEFT * sign * self.grip, LEFT, FORWARD - UP, self.pole(b, sign, u, k), 0.0145, fingers, k.cock)

    def hung(self, bar, u, k):
        """The handle's rotation: it hangs in line with the cable."""
        return pointing(bar, self.pulley)

    def measure(self, b, u, t):
        return {'elbow': b.elbow_angle('L'), 'back': -b.lean()}


OVERHEAD = unit([0.15, 1, 0.25])        # an arm reaching up, to find the shoulder joint with
TRUNK = {'t': 'bones', 'ids': ['root', 'spine04', 'spine03', 'spine02', 'spine01', 'neck01'], 'view': 'side', 'fault': ['lean', 'rock', 'low', 'roll', 'drop']}
PATH = {'t': 'path', 'group': 'bar', 'view': 'side'}
UPPER_BACK = {'bone': 'spine01', 'p': [0, 0.12, -0.02], 'world': 1}
LEAN = {'t': 'tag', 'at': [0, 0.38, -0.19], 'text': 'Lean {back}°', 'view': 'side', 'side': -1, 'metric': 'back', 'good': [5, 30]}


class LatPulldown(Pulldown):
    id = 'lat-pulldown'
    numbers = [('{elbow:far}°', 'elbow bend'), ('{back:max}°', 'lean back'), ('60 cm', 'between hands'), ('2.5 s', 'on the way up')]
    show = {'lean': {'mark': ['spine02']}, 'low': {'mark': ['lowerarm01.L', 'wrist.L']}, 'short': {'mark': ['lowerarm01.L']}}
    mistakes = {
        'lean': lambda u, t, ex: {'lean': -14.4 - 32 * ease(u, 0, 0.6), 'slide': 0.05 * ease(u, 0, 0.6)},
        'low': lambda u, t, ex: {'end': -0.24, 'tuck': 72 * ease(u, 0.5, 1), 'arch': 8 - 24 * ease(u, 0.6, 1), 'squeeze': 13 - 26 * ease(u, 0.6, 1), 'cock': 28 * ease(u, 0.6, 1)},
        'short': lambda u, t, ex: {'go': mix(0.34, 1.0, 0.5 - 0.5 * np.cos(2 * np.pi * t / 2.65)), 'calm': 1.0},        # two hurried reps in one loop
    }
    guides = [
        PATH, TRUNK, ARMS, *elbow_label(UPPER_BACK, -1, 'short'), {**LEAN, 'take': 'good'}, {**LEAN, 'take': 'lean'}, TO_RIBS,
        fault('low', {'group': 'bar', 'p': [0, 0.10, 0.05]}, 'Bar too low', side=1),
        fault('short', [0, 1.56, 0.09], 'Arms stay bent', side=1),          # beside the stretch he skips, in front of the cable
    ]

    def handle(self, group):
        lat_bar(group)


class CloseGripPulldown(Pulldown):
    id = 'close-grip-lat-pulldown'
    cable = np.array([0, 0, 0.165])
    grip, gap = 0.06, 0.048             # the back of the grips just touches the breastbone
    elbows = (0.30, 0, 0.95), (0.85, -0.30, 0.45), (10, -10)
    defaults = {**Pulldown.defaults, 'end': 0.015}
    numbers = [('{elbow:far}°', 'elbow bend'), ('{back:max}°', 'lean back'), ('12 cm', 'between hands'), ('2.5 s', 'on the way up')]
    show = {'rock': {'mark': ['spine02']}, 'roll': {'mark': ['shoulder01.L', 'lowerarm01.L']}, 'drop': {'mark': ['shoulder01.L', 'root']}}
    mistakes = {
        'rock': LatPulldown.mistakes['lean'],
        'roll': lambda u, t, ex: {'end': -0.18, 'tuck': 26 * ease(u, 0.6, 1), 'arch': 8 - 27 * ease(u, 0.6, 1), 'squeeze': 13 - 28 * ease(u, 0.6, 1), 'set': -8 + 12 * ease(u, 0.6, 1),
                                  'tip': 28 * ease(u, 0.6, 1)},
        'drop': lambda u, t, ex: ex.fly(u, t),
    }
    guides = [
        PATH, TRUNK, ARMS, *elbow_label(UPPER_BACK, -1), {**LEAN, 'take': 'good'}, {**LEAN, 'take': 'rock'},
        fault('roll', {'group': 'bar', 'p': [0, -0.12, 0.06]}, 'Handle too low', side=1), fault('drop', {'group': 'bar', 'p': [0, -0.09, 0]}, 'Weight flies up', side=1),
        {'t': 'tag', 'at': 'lowerarm01.*', 'text': 'Elbows close', 'view': 'front', 'from': 0.4, 'tone': 'brass', 'take': 'good'},
    ]

    def fly(self, u, t):
        """Lets go of the weight at the bottom: the stack yanks the arms, shoulders and hips up, then he sits back down."""
        start = self.clock.phases[3][1]
        yank = ease(t, start + 0.25, start + 0.65) * (1 - ease(t, start + 1.2, start + 2.3))
        return {'go': u if t < start else 1 - ease(t, start, start + 0.62), 'calm': settled(self.clock, u, t) if t < start else 1 - ease(t, start, start + 0.5),
                'loose': 8 + 9 * yank, 'lean': -14.4 + 19.4 * yank, 'lift': 0.04 * yank}

    def handle(self, group):
        v_handle(group, self.grip)

    def grab(self, b, bar, s, sign, u, k, fingers=True):
        turn = self.hung(bar, u, k)
        b.hold(s, bar + LEFT * sign * self.grip, turn @ UP, None, -LEFT * sign, self.pole(b, sign, u, k), fingers=fingers)

    def hung(self, bar, u, k):
        """In line with the cable, but tipped a little by the forearms: back on the way down, forward at the chest."""
        z = rx(18 * ease(u, 0.5, 1) - 9 * pulse(u, 0, 0.95) + k.tip) @ unit(self.pulley - bar)
        return np.stack([LEFT, np.cross(z, LEFT), z], axis=1)
